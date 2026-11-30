"""Integration tests for Phase 3 Local Web UI & API (/ui) with RBAC."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.backends import ModelResponse
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from ui.server import create_server


class _FakeLocalModel:
    model_id = "gemma3:4b"

    def generate(self, prompt: str, context: str = "") -> ModelResponse:
        if "سلام" in prompt:
            txt = "پاسخ فارسی آماده است."
        elif "Bonjour" in prompt:
            txt = "Réponse en français prête."
        else:
            txt = "Local response ready."
        return ModelResponse(backend="local_quantized", model_id=self.model_id, text=txt, tokens_used=0, cost_usd=0.0)


class TestPhase3LocalUI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)
        self.orch = OmniEdgeOrchestrator(
            self.base,
            self.policy_path,
            self.base / "memory.db",
            self.base / "audit.jsonl",
        )
        self.orch.router._local = _FakeLocalModel()  # noqa: SLF001
        self.orch.auth.create_user("master", "MasterPass#2026", role="master_admin")
        self.token, _ = self.orch.auth.login("master", "MasterPass#2026")
        self.server = create_server(self.orch, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.orch.close()
        self.tmpdir.cleanup()

    def _get(self, path: str) -> tuple[int, str]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            headers={"Authorization": f"Bearer {self.token}"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post(self, path: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_serves_modern_english_responsive_html_and_status(self) -> None:
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn('lang="en" dir="ltr"', html)
        self.assertIn('id="authOverlay"', html)
        self.assertIn("Veltn", html)

        st_code, st_json = self._get("/api/status")
        self.assertEqual(st_code, 200)
        data = json.loads(st_json)
        self.assertFalse(data["halted"])

    def test_query_replies_in_user_language_and_handles_stop_resume(self) -> None:
        code_fa, res_fa = self._post("/api/query", {"prompt": "سلام، وضعیت سیستم چطور است؟", "is_offline": True})
        self.assertEqual(code_fa, 200)
        self.assertTrue(res_fa["accepted"])
        self.assertEqual(res_fa["language"]["code"], "fa")
        self.assertIn("پاسخ فارسی", res_fa["response"])

        code_fr, res_fr = self._post("/api/query", {"prompt": "Bonjour, comment ça va?", "is_offline": True})
        self.assertEqual(code_fr, 200)
        self.assertEqual(res_fr["language"]["code"], "fr")

        code_p, res_p = self._post("/api/plan", {"objective": "Calculate the sum of the first 100 positive integers"})
        self.assertEqual(code_p, 200)
        self.assertTrue(res_p["completed"])
        self.assertIn("5050", res_p["result_output"])

        code_stop, res_stop = self._post("/api/supervisor/stop", {"reason": "test_halt"})
        self.assertEqual(code_stop, 200)
        self.assertTrue(res_stop["halted"])

        code_blocked, res_blocked = self._post("/api/query", {"prompt": "hello"})
        self.assertEqual(code_blocked, 403)
        self.assertTrue(res_blocked["halted"])

        code_res, res_res = self._post("/api/supervisor/resume", {})
        self.assertEqual(code_res, 200)
        self.assertFalse(res_res["halted"])

    def test_refuses_non_localhost_bind(self) -> None:
        with self.assertRaises(ValueError):
            create_server(self.orch, host="0.0.0.0", port=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
