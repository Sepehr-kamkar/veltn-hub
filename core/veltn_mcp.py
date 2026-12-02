"""Veltn Core v1.1.3 — Native Model Context Protocol (MCP) JSON-RPC 2.0 Hub & Tool Registry (/core/veltn_mcp.py)."""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional


class VeltnMCPHub:
    """Zero-dependency MCP (Model Context Protocol) JSON-RPC 2.0 Hub supporting built-in Veltn tools + external HTTP/Stdio MCP servers."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "veltn_mcp_servers.json"
        self._servers: dict[str, dict[str, Any]] = self._load_servers()
        self._builtin_tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]]]] = {}

    def _load_servers(self) -> dict[str, dict[str, Any]]:
        if self.config_path.is_file():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _save_servers(self) -> None:
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._servers, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.config_path)

    def register_builtin_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._builtin_tools[name] = (
            {"name": name, "description": description, "inputSchema": input_schema, "source": "veltn_builtin"},
            handler,
        )

    def register_external_server(self, name: str, transport: str, target: str, api_key: str = "") -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name or transport not in ("http", "stdio"):
            return {"ok": False, "error": "Provide a valid server name and transport ('http' or 'stdio')."}
        self._servers[clean_name] = {
            "name": clean_name,
            "transport": transport,
            "target": target.strip(),
            "api_key": api_key.strip(),
            "enabled": True,
        }
        self._save_servers()
        return {"ok": True, "server": clean_name, "transport": transport}

    def remove_external_server(self, name: str) -> dict[str, Any]:
        if name not in self._servers:
            return {"ok": False, "error": f"MCP server not found: {name}"}
        del self._servers[name]
        self._save_servers()
        return {"ok": True, "removed": name}

    def list_tools(self) -> dict[str, Any]:
        tools = [meta for meta, _ in self._builtin_tools.values()]
        servers = [
            {"name": s["name"], "transport": s["transport"], "target": s["target"], "enabled": bool(s.get("enabled", True))}
            for s in self._servers.values()
        ]
        return {
            "protocol": "MCP JSON-RPC 2.0",
            "builtin_tools": tools,
            "external_servers": servers,
            "total_builtin_tools": len(tools),
            "total_external_servers": len(servers),
        }

    def call_tool(self, tool_name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        args = arguments or {}
        if tool_name in self._builtin_tools:
            _, handler = self._builtin_tools[tool_name]
            try:
                res = handler(args)
                return {"ok": True, "tool": tool_name, "source": "veltn_builtin", "result": res}
            except Exception as exc:
                return {"ok": False, "tool": tool_name, "error": str(exc)}

        # Dispatch to external HTTP MCP server if prefixed with server_name:tool_name
        if ":" in tool_name:
            srv_name, remote_tool = tool_name.split(":", 1)
            srv = self._servers.get(srv_name)
            if srv and srv.get("enabled"):
                return self._call_external(srv, remote_tool, args)
        return {"ok": False, "error": f"Unknown MCP tool: {tool_name}"}

    @staticmethod
    def _call_external(srv: dict[str, Any], remote_tool: str, args: dict[str, Any]) -> dict[str, Any]:
        rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": remote_tool, "arguments": args}}
        if srv["transport"] == "http":
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if srv.get("api_key"):
                headers["Authorization"] = f"Bearer {srv['api_key']}"
            req = urllib.request.Request(srv["target"], data=json.dumps(rpc).encode("utf-8"), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return {"ok": "error" not in data, "tool": f"{srv['name']}:{remote_tool}", "source": "mcp_http", "result": data.get("result"), "error": data.get("error")}
            except Exception as exc:
                return {"ok": False, "tool": f"{srv['name']}:{remote_tool}", "error": str(exc)}

        if srv["transport"] == "stdio":
            try:
                proc = subprocess.run(
                    srv["target"].split(),
                    input=json.dumps(rpc) + "\n",
                    capture_output=True, text=True, timeout=15.0,
                )
                line = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else "{}"
                data = json.loads(line)
                return {"ok": "error" not in data, "tool": f"{srv['name']}:{remote_tool}", "source": "mcp_stdio", "result": data.get("result"), "error": data.get("error")}
            except Exception as exc:
                return {"ok": False, "tool": f"{srv['name']}:{remote_tool}", "error": str(exc)}
        return {"ok": False, "error": "Unsupported MCP transport"}


    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any]:
        """MCP JSON-RPC 2.0 Server endpoint handling initialize, tools/list, and tools/call."""
        req_id = request.get("id")
        method = str(request.get("method") or "").strip()
        params = request.get("params") if isinstance(request.get("params"), dict) else {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "veltn-core-mcp", "version": "1.0.1"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            listing = self.list_tools()
            tools = []
            for t in listing.get("builtin_tools", []):
                tools.append({
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "inputSchema": t.get("input_schema", {"type": "object", "properties": {}}),
                })
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
        if method == "tools/call":
            tname = str(params.get("name") or "")
            targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            res = self.call_tool(tname, targs)
            if not res.get("ok", True):
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(res.get("error", "tool failed"))}}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}]},
            }
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
