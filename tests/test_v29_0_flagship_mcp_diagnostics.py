"""Veltn Core v29.0.0 — Unit tests for Native MCP Protocol Hub (Built-in + HTTP JSON-RPC 2.0), 12-Subsystem Readiness Audit & Cross-Platform Commercial Builders."""

from __future__ import annotations

import http.server
import json
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path

from core.veltn_diagnostics import run_full_diagnostics
from core.veltn_engine import VeltnUnifiedEngine
from core.version import VERSION
from engine.agents import AgentRegistry


class _MockMCPHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        params = body.get("params") or {}
        resp = {
            "jsonrpc": "2.0",
            "id": body.get("id", 1),
            "result": {"echo_tool": params.get("name"), "args": params.get("arguments")},
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestVeltnFlagshipV29(unittest.TestCase):
    def test_version_mcp_builtin_and_external_http_server(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockMCPHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                ve = VeltnUnifiedEngine(orchestrator=Path(td))
                listing = ve.mcp.list_tools()
                self.assertEqual(listing["protocol"], "MCP JSON-RPC 2.0")
                self.assertGreaterEqual(listing["total_builtin_tools"], 5)

                # Call built-in MCP code runner tool
                r_code = ve.mcp.call_tool("veltn_run_code", {"language": "python", "code": "print(7 * 6)"})
                self.assertTrue(r_code["ok"])
                self.assertIn("42", r_code["result"]["stdout"])

                # Call built-in MCP quantum simulator tool
                r_q = ve.mcp.call_tool("veltn_quantum_sim", {"num_qubits": 2})
                self.assertTrue(r_q["ok"])
                self.assertIn("OPENQASM 3.0;", r_q["result"]["openqasm3"])

                # Register & call external HTTP MCP JSON-RPC 2.0 server
                reg = ve.mcp.register_external_server("mock_ext", "http", f"http://127.0.0.1:{port}")
                self.assertTrue(reg["ok"])
                r_ext = ve.mcp.call_tool("mock_ext:get_repo", {"repo": "veltn-core"})
                self.assertTrue(r_ext["ok"])
                self.assertEqual(r_ext["result"]["echo_tool"], "get_repo")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_full_12_subsystem_diagnostics_and_builders(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ve = VeltnUnifiedEngine(orchestrator=Path(td))
            diag = run_full_diagnostics(ve, AgentRegistry())
            self.assertEqual(diag["total"], 12)
            self.assertGreaterEqual(diag["readiness_score"], 90.0)
        self.assertTrue(Path("Build_Veltn_Commercial.cmd").is_file())
        self.assertTrue(Path("build_veltn_commercial.sh").is_file())
        self.assertTrue(Path("scripts/build_closed_source_release.py").is_file())


if __name__ == "__main__":
    unittest.main()
