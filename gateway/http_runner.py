"""Guarded HTTP runner for live MCP / OpenAPI tool calls (/gateway/http_runner.py)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from firewall.supervisor import IndependentSupervisor, PromptFirewall


def execute_guarded_http(
    supervisor: IndependentSupervisor,
    firewall: PromptFirewall,
    method: str,
    base_url: str,
    path: str,
    params: dict[str, Any],
    timeout_seconds: int = 10,
    max_bytes: int = 65536,
) -> dict[str, Any]:
    """Execute an HTTP API call strictly after Supervisor domain & Firewall payload checks."""
    parsed = urllib.parse.urlparse(base_url)
    domain = parsed.hostname
    supervisor.check_network_access(domain)

    for k, v in params.items():
        if isinstance(v, str):
            verdict = firewall.inspect_input(f"{k}={v}")
            if not verdict.allowed:
                raise PermissionError(verdict.reason)

    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    upper_method = method.upper()
    data_bytes: bytes | None = None
    headers = {"Accept": "application/json"}

    if upper_method == "GET" and params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    elif upper_method in ("POST", "PUT", "PATCH"):
        data_bytes = json.dumps(params).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=upper_method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read(max_bytes).decode("utf-8", errors="replace")
            try:
                parsed_body = json.loads(raw)
            except json.JSONDecodeError:
                parsed_body = {"raw_text": raw}
            supervisor.record_audit("mcp_http_call", {"domain": domain, "method": upper_method, "status": resp.status})
            return {"status": resp.status, "body": parsed_body}
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        supervisor.record_audit("mcp_http_error", {"domain": domain, "error": str(exc)})
        return {"status": -1, "error": str(exc)}
