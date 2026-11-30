"""Regression & acceptance tests for OmniEdge-Nexus v2.1.0 (B04-B12)."""

from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cli.main import main as cli_main
from core.backends import BackendUnavailableError
from core.contracts import ErrorCode, TaskStatus
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from core.router import ModelResponse, RoutingDecision
from core.runtime_paths import initialize_runtime
from engine.math_engine import MathEngine
from ui.server import create_server


class TestV21ReleaseGates(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)
        self.db_path = self.base / "memory.db"
        self.audit_path = self.base / "audit.jsonl"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_b04_b05_b06_math_engine_fixes(self) -> None:
        me = MathEngine()
        # B04: chained follow-up operation
        sol4 = me.solve("Calculate the sum of the first 100 positive integers, then multiply by 2")
        self.assertTrue(sol4.ok)
        self.assertEqual(sol4.solutions, ("10100",))
        self.assertIn("10100", sol4.result_text)
        self.assertTrue(sol4.verification)
        self.assertFalse(me.verify_candidate_answer("Calculate the sum of the first 100 positive integers, then multiply by 2", "5050"))
        self.assertTrue(me.verify_candidate_answer("Calculate the sum of the first 100 positive integers, then multiply by 2", "10100"))

        # B05: domain-aware real vs complex solving
        sol5_real = me.solve("Solve x^2 + 1 = 0 over the reals")
        self.assertTrue(sol5_real.ok)
        self.assertEqual(sol5_real.domain, "real")
        self.assertEqual(sol5_real.solutions, ())
        self.assertIn("Empty set", sol5_real.result_text)
        self.assertTrue(sol5_real.verification)

        sol5_complex = me.solve("Solve x^2 + 1 = 0")
        self.assertTrue(sol5_complex.ok)
        self.assertEqual(set(sol5_complex.solutions), {"-I", "I"})

        # B06: arbitrary variable support
        sol6 = me.solve("Solve y^2 - 1 = 0")
        self.assertTrue(sol6.ok)
        self.assertEqual(set(sol6.solutions), {"-1", "1"})
        self.assertIn("y = -1", sol6.result_text)
        self.assertTrue(sol6.verification)

    def test_b07_b09_cli_runtime_and_model_unavailable(self) -> None:
        # B09: initialize_runtime works with no CWD policy using packaged default_policy.json
        import os
        data_dir = self.base / "app_data"
        old_cwd = os.getcwd()
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
            os.chdir(data_dir)
            paths = initialize_runtime(cli_data_dir=str(data_dir))
        finally:
            os.chdir(old_cwd)
        self.assertTrue(paths.policy_path.exists())
        self.assertTrue(paths.policy_source.startswith("data_dir:"))

        # Invalid explicit policy fails loudly
        bad_pol = self.base / "bad_policy.json"
        bad_pol.write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(ValueError):
            initialize_runtime(cli_data_dir=str(data_dir), cli_policy_path=str(bad_pol))

        # B07: CLI offline non-math prompt without local model returns non-zero exit code & MODEL_UNAVAILABLE
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--query", "Explain gravity", "--offline", "--data-dir", str(data_dir)])
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], TaskStatus.MODEL_UNAVAILABLE)
        self.assertEqual(out["error_code"], ErrorCode.MODEL_UNAVAILABLE)

    def test_b08_planner_to_coding_engine_end_to_end(self) -> None:
        proj = self.base / "sample_proj"
        (proj / "tests").mkdir(parents=True)
        (proj / "util.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (proj / "tests" / "test_util.py").write_text(
            "import unittest\nfrom util import add\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )

        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            # Without patch_generator/code_generator -> honest MODEL_UNAVAILABLE
            unavail = orch.run_autonomous_goal("Fix add() in util.py", project_dir=proj)
            self.assertFalse(unavail.completed)
            self.assertEqual(unavail.status, TaskStatus.MODEL_UNAVAILABLE)
            self.assertEqual(unavail.error_code, ErrorCode.MODEL_UNAVAILABLE)

            # With bounded repair loop patch_generator -> fails attempt 1, succeeds attempt 2
            def patch_gen(step, attempt, last_err):
                if attempt == 1:
                    return ("util.py", "def add(a, b):\n    return a * b\n", None)
                return ("util.py", "def add(a, b):\n    return a + b\n", None)

            plan = orch.run_autonomous_goal("Fix add() in util.py", patch_generator=patch_gen, project_dir=proj)
            self.assertTrue(plan.completed)
            self.assertEqual(plan.status, TaskStatus.COMPLETED)
            self.assertTrue(plan.verification)
            self.assertEqual(plan.verification.method, "independent_tests")
            self.assertIn("return a + b", (proj / "util.py").read_text(encoding="utf-8"))
        finally:
            orch.close()

    def test_b10_b11_sse_streaming_and_workspace_membership(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            _, _ = orch.auth.bootstrap_master_admin("admin1", "AdminPass123!")
            orch.auth.create_user("alice", "AlicePass123!", role="user")
            orch.auth.create_user("bob", "BobPass123!", role="user")
            tok_alice, _ = orch.auth.login("alice", "AlicePass123!")
            tok_bob, _ = orch.auth.login("bob", "BobPass123!")

            # B11: shared=1 in ws_alpha must NOT leak to ws_beta
            orch.memory.create_workspace("ws_alpha", "alice")
            orch.memory.create_workspace("ws_beta", "bob")
            orch.memory.add("skill", "Alpha Secret", "Alpha only", owner_id="alice", workspace_id="ws_alpha", shared=True)
            hits_beta = orch.memory.search("Alpha", owner_id="bob", workspace_id="ws_beta", include_shared=True)
            self.assertEqual(len(hits_beta), 0)

            # B11: bob cannot access ws_alpha via HTTP
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/history?workspace_id=ws_alpha", headers={"Authorization": f"Bearer {tok_bob}"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 403)
            resp.read()

            # B10: Mock router.stream to yield chunks cleanly and verify assistant response persisted once
            def fake_stream(req, context=""):
                return RoutingDecision("local", "qwen2.5:14b-instruct-q4_K_M", "ok", False), iter(["Hello ", "world!"])

            orch.router.stream = fake_stream  # type: ignore[method-assign]
            body = json.dumps({"prompt": "Say hello", "workspace_id": "ws_alpha"}).encode("utf-8")
            conn.request(
                "POST",
                "/api/query/stream",
                body=body,
                headers={"Authorization": f"Bearer {tok_alice}", "Content-Type": "application/json"},
            )
            s_resp = conn.getresponse()
            self.assertEqual(s_resp.status, 200)
            sse_raw = s_resp.read().decode("utf-8")
            self.assertIn("event: delta", sse_raw)
            self.assertIn("Hello ", sse_raw)
            hist = orch.memory.get_history(user_id="alice", workspace_id="ws_alpha")
            self.assertEqual([h.role for h in hist], ["user", "assistant"])
            self.assertEqual(hist[1].message, "Hello world!")

            # B10: Mid-stream BackendUnavailableError emits event: error and does NOT persist partial response
            def failing_stream(req, context=""):
                def _gen():
                    yield "Partial "
                    raise BackendUnavailableError("Ollama disconnected")
                return RoutingDecision("local", "qwen2.5:14b-instruct-q4_K_M", "ok", False), _gen()

            orch.router.stream = failing_stream  # type: ignore[method-assign]
            body2 = json.dumps({"prompt": "Fail mid-stream", "workspace_id": "ws_alpha"}).encode("utf-8")
            conn.request(
                "POST",
                "/api/query/stream",
                body=body2,
                headers={"Authorization": f"Bearer {tok_alice}", "Content-Type": "application/json"},
            )
            f_resp = conn.getresponse()
            f_raw = f_resp.read().decode("utf-8")
            self.assertIn("event: error", f_raw)
            self.assertIn(ErrorCode.MODEL_UNAVAILABLE, f_raw)
            hist2 = orch.memory.get_history(user_id="alice", workspace_id="ws_alpha")
            # Only user message from 2nd query added; no partial assistant message stored
            self.assertEqual(len(hist2), 3)
            self.assertEqual(hist2[-1].role, "user")
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            orch.close()

    def test_b12_durable_activation_recovery_and_skill_scope(self) -> None:
        proj = self.base / "upgrade_proj"
        (proj / "skills").mkdir(parents=True)
        (proj / "tests").mkdir(parents=True)
        target = proj / "skills" / "helper.py"
        target.write_text("VAL = 1\n", encoding="utf-8")
        (proj / "tests" / "test_helper.py").write_text(
            "import unittest\nfrom skills.helper import VAL\nclass T(unittest.TestCase):\n    def test_v(self):\n        self.assertGreaterEqual(VAL, 1)\n",
            encoding="utf-8",
        )

        orch = OmniEdgeOrchestrator(proj, self.policy_path, self.db_path, self.audit_path)
        try:
            # Out-of-scope target rejected when enforce_skill_scope=True
            denied = orch.self_upgrader.propose_and_apply_upgrade(
                relative_target="core/policy.py",
                new_code="X = 1\n",
                upgrade_note="unauthorized",
                enforce_skill_scope=True,
            )
            self.assertFalse(denied.success)
            self.assertIn("outside preauthorized skill scope", denied.patch_result.reason)

            # Simulate interrupted activation during Stage 2
            backup = orch.cicd._backup_dir / "skills__helper.py.bak"  # noqa: SLF001
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_text("VAL = 1\n", encoding="utf-8")
            target.write_text("VAL = 999  # half-written\n", encoding="utf-8")
            orch.cicd._record_state({  # noqa: SLF001
                "target": "skills/helper.py",
                "status": "activating",
                "existed": True,
                "backup_path": str(backup),
            })

            recovered = orch.cicd.recover_interrupted_activations()
            self.assertEqual(recovered, ["skills/helper.py"])
            self.assertEqual(target.read_text(encoding="utf-8"), "VAL = 1\n")
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
