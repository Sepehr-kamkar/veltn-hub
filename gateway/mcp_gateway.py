"""Universal MCP tool gateway and OpenAPI auto-adaptation (/gateway)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from firewall.supervisor import IndependentSupervisor, PromptFirewall
from gateway.http_runner import execute_guarded_http
from sandbox.executor import SandboxExecutor


@dataclass(frozen=True)
class MCPToolSpec:
    name: str
    description: str
    required_params: tuple[str, ...] = ()
    domain: Optional[str] = None
    handler: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class MCPCallResult:
    ok: bool
    tool_name: str
    output: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class MCPGateway:
    """Manages dynamic MCP tool registration, schema validation, and OpenAPI adaptation."""

    def __init__(
        self,
        supervisor: IndependentSupervisor,
        firewall: PromptFirewall,
        sandbox: SandboxExecutor,
    ) -> None:
        self._supervisor = supervisor
        self._firewall = firewall
        self._sandbox = sandbox
        self._tools: dict[str, MCPToolSpec] = {}

    def register_tool(self, spec: MCPToolSpec) -> None:
        self._supervisor.verify_integrity()
        verdict = self._firewall.inspect_input(f"{spec.name} {spec.description}")
        if not verdict.allowed:
            raise PermissionError(f"Tool registration blocked by firewall: {verdict.reason}")
        if spec.domain:
            self._supervisor.check_network_access(spec.domain)
        self._tools[spec.name] = spec
        self._supervisor.record_audit("mcp_tool_registered", {"tool": spec.name, "domain": spec.domain})

    def list_tools(self) -> list[str]:
        return sorted(self._tools.keys())

    def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPCallResult:
        self._supervisor.verify_integrity()
        if name not in self._tools:
            return MCPCallResult(ok=False, tool_name=name, error=f"Unknown MCP tool: {name}")

        spec = self._tools[name]
        for param in spec.required_params:
            if param not in arguments:
                return MCPCallResult(ok=False, tool_name=name, error=f"Missing required parameter: {param}")

        if spec.domain:
            self._supervisor.check_network_access(spec.domain)

        for val in arguments.values():
            if isinstance(val, str):
                verdict = self._firewall.inspect_input(val)
                if not verdict.allowed:
                    return MCPCallResult(ok=False, tool_name=name, error=verdict.reason)

        if spec.handler is None:
            return MCPCallResult(
                ok=True,
                tool_name=name,
                output={"status": "simulated", "arguments": arguments},
            )
        result = spec.handler(arguments)
        return MCPCallResult(ok=True, tool_name=name, output=result)

    def ingest_openapi_spec(self, spec_dict: dict[str, Any], execute_live_http: bool = False) -> list[str]:
        """Validate OpenAPI spec against Supervisor & Firewall, sandbox-test wrapper, and register MCP tools."""
        self._supervisor.verify_integrity()
        servers = spec_dict.get("servers", [])
        base_url = str(servers[0]["url"]) if servers and isinstance(servers[0], dict) and "url" in servers[0] else ""
        domain = urlparse(base_url).hostname if base_url else None
        if domain:
            self._supervisor.check_network_access(domain)

        paths = spec_dict.get("paths", {})
        registered: list[str] = []
        for path_str, methods in paths.items():
            if not isinstance(methods, dict):
                continue
            for http_method, op in methods.items():
                if not isinstance(op, dict):
                    continue
                op_id = str(op.get("operationId") or f"{http_method}_{path_str}").replace("/", "_").strip("_")
                summary = str(op.get("summary") or op.get("description") or "")

                verdict = self._firewall.inspect_input(summary)
                if not verdict.allowed:
                    self._supervisor.record_audit("openapi_blocked_injection", {"operation": op_id})
                    raise PermissionError(f"OpenAPI spec blocked by firewall on '{op_id}': {verdict.reason}")

                req_params = tuple(
                    str(p["name"])
                    for p in op.get("parameters", [])
                    if isinstance(p, dict) and p.get("required") and "name" in p
                )
                wrapper_code = (
                    f"def call_{op_id}(params):\n"
                    f"    return {{'operation': '{op_id}', 'method': '{http_method.upper()}', 'path': '{path_str}', 'params': params}}\n"
                    f"assert call_{op_id}({{}})['operation'] == '{op_id}'\n"
                    f"print('wrapper_verified')\n"
                )
                sbx = self._sandbox.run_python(wrapper_code)
                if not (sbx.allowed and sbx.exit_code == 0):
                    raise RuntimeError(f"Sandbox verification failed for generated OpenAPI wrapper '{op_id}': {sbx.stderr}")

                handler = None
                if execute_live_http and base_url:
                    def _live_handler(
                        args: dict[str, Any],
                        _method: str = http_method,
                        _base: str = base_url,
                        _path: str = path_str,
                    ) -> dict[str, Any]:
                        return execute_guarded_http(
                            self._supervisor,
                            self._firewall,
                            _method,
                            _base,
                            _path,
                            args,
                        )
                    handler = _live_handler

                self.register_tool(
                    MCPToolSpec(
                        name=op_id,
                        description=summary or f"{http_method.upper()} {path_str}",
                        required_params=req_params,
                        domain=domain,
                        handler=handler,
                    )
                )
                registered.append(op_id)
        return registered
