"""Tests for Phases 5-7: Hybrid Vector Memory, Guarded Live HTTP MCP, UI Admin & Policy Controls."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from firewall.supervisor import IndependentSupervisor, PromptFirewall
from gateway.mcp_gateway import MCPGateway
from memory.sqlite_memory import SQLiteMemoryEngine
from sandbox.executor import SandboxExecutor
from ui.server import create_server


class TestCompletePhases5To7(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(
            workspace_root=str(self.base),
            allow_network=True,
            allowed_domains=("generativelanguage.googleapis.com",),
        )
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)
        self.audit_path = self.base / "audit.jsonl"
        self.db_path = self.base / "memory.db"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_hybrid_vector_memory_retrieves_persian_and_english_records(self) -> None:
        mem = SQLiteMemoryEngine(self.db_path)
        try:
            mem.add("skill", "معماری لبه‌ای کم‌مصرف", "بهینه‌سازی حافظه SQLite و روتر هیبرید", importance=0.8)
            mem.add("episodic", "Unrelated weather note", "Sunny day in Toronto", importance=0.5)
            hits = mem.search("بهینه‌سازی حافظه لبه‌ای", limit=2)
            self.assertGreaterEqual(len(hits), 1)
            self.assertIn("لبه‌ای", hits[0].title)
        finally:
            mem.close()

    def test_guarded_live_http_mcp_tool_execution(self) -> None:
        sup = IndependentSupervisor(self.policy, self.audit_path)
        fw = PromptFirewall()
        sbx = SandboxExecutor(sup, fw)
        gw = MCPGateway(sup, fw, sbx)

        spec = {
            "servers": [{"url": "https://generativelanguage.googleapis.com/v1beta"}],
            "paths": {
                "/models": {
                    "get": {
                        "operationId": "get_models_live",
                        "summary": "Fetch Gemini model list",
                        "parameters": [],
                    }
                }
            },
        }
        gw.ingest_openapi_spec(spec, execute_live_http=True)

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps({"models": ["gemini-2.5-flash"]}).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = gw.call_tool("get_models_live", {})
            self.assertTrue(res.ok)
            self.assertEqual(res.output["status"], 200)
            self.assertEqual(res.output["body"]["models"], ["gemini-2.5-flash"])

    def test_ui_admin_endpoints_and_operator_policy_control(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        orch.memory.add("skill", "Admin UI Test", "Skill content", importance=0.9)
        orch.auth.create_user("master", "MasterPass#2026", role="master_admin")
        token, _ = orch.auth.login("master", "MasterPass#2026")
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for ep in ("/api/hal", "/api/policy", "/api/audit", "/api/memory/list?tier=skill"):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{ep}",
                    headers={"Authorization": f"Bearer {token}"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)

            # Updating policy without auth token must be rejected (401)
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/admin/policy",
                data=json.dumps({"allow_network": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 401)

            # Updating policy as master_admin succeeds
            ok_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/admin/policy",
                data=json.dumps(
                    {
                        "max_memory_mb": 4096,
                        "max_cpu_seconds_per_task": 20,
                        "max_daily_spend_usd": 25.0,
                        "allow_network": True,
                        "allowed_domains": ["generativelanguage.googleapis.com", "api.openai.com"],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
                method="POST",
            )
            with urllib.request.urlopen(ok_req, timeout=5) as ok_resp:
                res_data = json.loads(ok_resp.read().decode("utf-8"))
                self.assertTrue(res_data["updated"])
                self.assertEqual(orch.supervisor.policy.max_memory_mb, 4096)
                self.assertIn("api.openai.com", orch.supervisor.policy.allowed_domains)
        finally:
            server.shutdown()
            server.server_close()
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
