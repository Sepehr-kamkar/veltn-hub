"""Release Acceptance Gates (Gates 1-12) verifying all reproduced issues and core engineering guarantees."""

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

from core.contracts import ErrorCode, TaskStatus
from core.model_registry import ModelRegistry
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from ui.server import create_server


class TestReleaseAcceptanceGates(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)
        self.orch = OmniEdgeOrchestrator(
            self.base, self.policy_path, self.base / "mem.db", self.base / "audit.jsonl"
        )

    def tearDown(self) -> None:
        self.orch.close()
        self.tmpdir.cleanup()

    def test_gate2_no_runtime_returns_model_unavailable_not_echo(self) -> None:
        out = self.orch.handle_query("Explain quantum entanglement", is_offline=True, user_id="u1")
        self.assertEqual(out.status, TaskStatus.MODEL_UNAVAILABLE)
        self.assertEqual(out.error_code, ErrorCode.MODEL_UNAVAILABLE)
        self.assertIsNone(out.response)

    def test_gate3_quadratic_equation_solved_and_verified_by_substitution(self) -> None:
        out = self.orch.handle_query("Solve x² − 5x + 6 = 0", is_offline=True, user_id="u1")
        self.assertEqual(out.status, TaskStatus.COMPLETED)
        self.assertTrue(out.verification.verified)
        self.assertEqual(out.verification.method, "sympy_substitution")
        self.assertIn("x = 2", out.response.text)
        self.assertIn("x = 3", out.response.text)

    def test_gate4_integer_sum_goal_returns_5050_and_no_placeholder(self) -> None:
        plan = self.orch.run_autonomous_goal(
            "Calculate the sum of the first 100 positive integers and return the result",
            owner_id="u1",
        )
        self.assertTrue(plan.completed)
        self.assertEqual(plan.status, TaskStatus.COMPLETED)
        self.assertIn("5050", plan.result_output)
        self.assertNotIn("phase2_step_ok", plan.result_output)
        self.assertTrue(plan.verification.verified)

    def test_gate5_coding_workflow_produces_diff_and_recovers_on_test_failure(self) -> None:
        proj = self.base / "sample_proj"
        (proj / "tests").mkdir(parents=True)
        (proj / "calc.py").write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")
        (proj / "tests" / "test_calc.py").write_text(
            "import unittest\nfrom calc import mul\nclass T(unittest.TestCase):\n"
            "    def test_mul(self): self.assertEqual(mul(3, 4), 12)\n",
            encoding="utf-8",
        )

        # Intentionally broken change -> independent test fails & original untouched
        bad = self.orch.coding_engine.apply_scoped_change(
            proj, "calc.py", "def mul(a, b):\n    return a + b\n"
        )
        self.assertFalse(bad.ok)
        self.assertIn("-    return a * b", bad.diff)
        self.assertIn("return a * b", (proj / "calc.py").read_text(encoding="utf-8"))

        # Valid change -> independent test passes & diff generated
        good = self.orch.coding_engine.apply_scoped_change(
            proj, "calc.py", "def mul(a: int, b: int) -> int:\n    return a * b\n"
        )
        self.assertTrue(good.ok)
        self.assertTrue(good.verification.verified)
        self.assertIn("a: int", (proj / "calc.py").read_text(encoding="utf-8"))

    def test_gate6_strict_cross_user_isolation(self) -> None:
        self.orch.auth.create_user("alice", "AlicePass#2026", role="user")
        self.orch.auth.create_user("bob", "BobPass#2026", role="user")
        tok_a, _ = self.orch.auth.login("alice", "AlicePass#2026")
        tok_b, _ = self.orch.auth.login("bob", "BobPass#2026")

        # Alice stores a private memory
        self.orch.memory.add(
            "episodic", "Project Orion Secret", "Alice private key details",
            owner_id="alice", workspace_id="ws:alice", shared=False,
        )
        self.orch.memory.append_history("alice", "user", "Orion budget is 50k", workspace_id="ws:alice")

        server = create_server(self.orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def get_json(path: str, tok: str) -> dict:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    headers={"Authorization": f"Bearer {tok}"},
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    return json.loads(r.read().decode("utf-8"))

            bob_mems = get_json("/api/memory/list?q=Orion", tok_b)
            bob_hist = get_json("/api/history", tok_b)
            self.assertEqual(bob_mems["records"], [])
            self.assertEqual(bob_hist["history"], [])

            alice_mems = get_json("/api/memory/list?q=Orion", tok_a)
            alice_hist = get_json("/api/history", tok_a)
            self.assertEqual(len(alice_mems["records"]), 1)
            self.assertEqual(len(alice_hist["history"]), 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_gate8_model_selection_controls_backend_and_memory_estimator(self) -> None:
        self.orch.model_registry.select_active("qwen2.5:14b-instruct-q4_K_M")
        req_dec = self.orch.router.decide(
            __import__("core.router", fromlist=["RoutingRequest"]).RoutingRequest(prompt="hi", is_offline=True)
        )
        self.assertEqual(req_dec.requested_model, "qwen2.5:14b-instruct-q4_K_M")

        spec_14b = self.orch.model_registry.get("qwen2.5:14b-instruct-q4_K_M")
        est_14b = ModelRegistry.estimate_runtime_memory_mb(spec_14b, context_tokens=8192, vram_mb=16384, system_ram_mb=49152)
        self.assertTrue(est_14b.fits_vram)

        spec_32b = self.orch.model_registry.get("qwen2.5:32b-instruct-q4_K_M")
        est_32b = ModelRegistry.estimate_runtime_memory_mb(spec_32b, context_tokens=8192, vram_mb=16384, system_ram_mb=49152)
        self.assertFalse(est_32b.fits_vram)
        self.assertTrue(est_32b.fits_system_ram)

    def test_gate10_staged_upgrade_timeout_and_post_activation_health_rollback(self) -> None:
        proj = self.base / "upg_proj"
        (proj / "tests").mkdir(parents=True)
        (proj / "mod.py").write_text("VER = 1\n", encoding="utf-8")
        (proj / "tests" / "test_mod.py").write_text(
            "import unittest\nfrom mod import VER\nclass T(unittest.TestCase):\n    def test_v(self): self.assertEqual(VER, 1)\n",
            encoding="utf-8",
        )
        cicd = __import__("engine.self_healing", fromlist=["SelfHealingCICD"]).SelfHealingCICD(
            proj, self.orch.supervisor, self.orch.firewall
        )

        # Startup failure of test command -> active source untouched!
        bad_cmd = cicd.apply_and_verify("mod.py", "VER = 2\n", test_command=["nonexistent_test_runner_xyz"])
        self.assertFalse(bad_cmd.promoted)
        self.assertEqual((proj / "mod.py").read_text(encoding="utf-8"), "VER = 1\n")

        # Post-activation health check failure -> restored to VER = 1
        hc_fail = cicd.apply_and_verify("mod.py", "# healthy comment\nVER = 1\n", health_check=lambda: False)
        self.assertFalse(hc_fail.promoted)
        self.assertTrue(hc_fail.rolled_back)
        self.assertEqual((proj / "mod.py").read_text(encoding="utf-8"), "VER = 1\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
