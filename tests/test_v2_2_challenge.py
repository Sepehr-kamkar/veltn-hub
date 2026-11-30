"""Comprehensive v2.2 acceptance & regression tests (100x Useful Work Challenge)."""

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

from core.contracts import ErrorCode, TaskStatus
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from engine.math_engine import MathEngine
from ui.server import create_server


class TestV22Challenge(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False, max_cpu_seconds_per_task=6)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)
        self.db_path = self.base / "memory.db"
        self.audit_path = self.base / "audit.jsonl"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_math_chained_square_definite_integral_inequality_system_matrix_and_partial(self) -> None:
        me = MathEngine()
        # 1. Sum 1..100 * 2 ^ 2 = 102010000, and 10100 is rejected
        q_chain = "Calculate the sum of the first 100 positive integers, multiply by 2, then square it"
        sol_chain = me.solve(q_chain)
        self.assertTrue(sol_chain.ok)
        self.assertEqual(sol_chain.solutions, ("102010000",))
        self.assertFalse(me.verify_candidate_answer(q_chain, "10100"))
        self.assertTrue(me.verify_candidate_answer(q_chain, "102010000"))

        # 2. Definite integral x^2 from 0 to 2 -> 8/3
        sol_int = me.solve("Integrate x^2 from 0 to 2")
        self.assertTrue(sol_int.ok)
        self.assertEqual(sol_int.solutions, ("8/3",))
        self.assertTrue(sol_int.verification.verified)

        # 3. Excluded root: (x^2 - 1)/(x - 1) = 0 -> only x = -1
        sol_excl = me.solve("Solve (x^2 - 1)/(x - 1) = 0")
        self.assertTrue(sol_excl.ok)
        self.assertEqual(sol_excl.solutions, ("-1",))

        # 4. Inequality & System & Matrix
        sol_ineq = me.solve("Solve inequality x^2 - 4 < 0")
        self.assertTrue(sol_ineq.ok)
        self.assertIn("-2", sol_ineq.result_text)

        sol_sys = me.solve("Solve system x + y = 5, x - y = 1")
        self.assertTrue(sol_sys.ok)
        self.assertEqual(sol_sys.solutions, ("3", "2"))

        sol_mat = me.solve("det([[1, 2], [3, 4]])")
        self.assertTrue(sol_mat.ok)
        self.assertEqual(sol_mat.solutions, ("-2",))

        # 5. Unsupported clause cannot be silently dropped as completed
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            out = orch.handle_query("Solve x^2 - 9 = 0 and write a poem about it", is_offline=True, user_id="u1")
            self.assertEqual(out.status, TaskStatus.PARTIALLY_COMPLETED)
            self.assertEqual(out.error_code, ErrorCode.UNSUPPORTED)
            self.assertIn("-3", out.response.text)
        finally:
            orch.close()

    def test_symbolic_worker_timeout_and_isolation_boundary(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            # Worker blocks network module imports
            net_res = orch.sandbox.run_python("import socket\nprint('net')")
            self.assertFalse(net_res.allowed)
            self.assertIn("network boundary", net_res.blocked_reason)

            # Long-running calculation times out cleanly without hanging service
            t_res = orch.sandbox.run_python("while True:\n    pass\n", timeout_seconds=1)
            self.assertTrue(t_res.timed_out)

            # MathEngine.solve_in_worker works inside isolated worker
            w_sol = orch.math_engine.solve_in_worker("Integrate x^2 from 0 to 2", orch.sandbox, timeout_seconds=5)
            self.assertTrue(w_sol.ok)
            self.assertEqual(w_sol.solutions, ("8/3",))
        finally:
            orch.close()

    def test_model_driven_coding_bugfix_and_feature_with_repair(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            proj = self.base / "code_proj"
            (proj / "tests").mkdir(parents=True)
            (proj / "slug.py").write_text("def slugify(text):\n    return text\n", encoding="utf-8")
            (proj / "tests" / "test_slug.py").write_text(
                "import unittest\nfrom slug import slugify\n"
                "class T(unittest.TestCase):\n"
                "    def test_slug(self): self.assertEqual(slugify('Hello World!'), 'hello-world')\n",
                encoding="utf-8",
            )

            # Missing model returns MODEL_UNAVAILABLE honestly
            no_model = orch.coding_engine.run_model_driven_task(proj, "Implement slugify", model_fn=None)
            self.assertFalse(no_model.ok)
            self.assertEqual(no_model.error, "MODEL_UNAVAILABLE")

            # Model-driven bounded repair: attempt 1 fails test, attempt 2 passes
            def model_fn(prompt: str, attempt: int, err: str | None):
                if attempt == 1:
                    return ("slug.py", "def slugify(text):\n    return text.lower().replace(' ', '-')\n", None)
                return ("slug.py", "import re\ndef slugify(text):\n    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n", None)

            res = orch.coding_engine.run_model_driven_task(proj, "Implement slugify", model_fn=model_fn, max_repairs=2)
            self.assertTrue(res.ok)
            self.assertEqual(len(res.attempts), 2)
            self.assertFalse(res.attempts[0].passed)
            self.assertTrue(res.attempts[1].passed)
            self.assertTrue(res.verification.verified)
        finally:
            orch.close()

    def test_shared_task_engine_jobs_csv_and_bounded_skill_improvement(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            # CSV analysis tool
            csv_res = orch.analyze_csv("dept,spend\neng,100\neng,200\nsales,50\n", group_by="dept", value_col="spend")
            self.assertTrue(csv_res["ok"])
            self.assertEqual(csv_res["groups"]["eng"]["sum"], 300.0)
            self.assertEqual(csv_res["groups"]["eng"]["avg"], 150.0)

            # SharedTaskEngine persistence & recovery
            job_id, plan = orch.task_engine.submit_and_run("Integrate x^2 from 0 to 2", owner_id="alice", workspace_id="ws:alice")
            self.assertTrue(plan.completed)
            job = orch.task_engine.get_job(job_id, owner_id="alice")
            self.assertIsNotNone(job)
            self.assertEqual(job["status"], TaskStatus.COMPLETED)

            # Simulate crashed running job recovered on startup
            orch.memory.upsert_job("job_crashed", "alice", "ws:alice", "Long task", TaskStatus.RUNNING)
            recovered = orch.task_engine.recover_on_startup()
            self.assertEqual(recovered, 1)
            self.assertEqual(orch.task_engine.get_job("job_crashed", "alice")["error_code"], "INTERRUPTED_RECOVERY")

            # Bounded skill improvement with held-out test
            s_proj = self.base / "skill_proj"
            (s_proj / "skills").mkdir(parents=True)
            (s_proj / "tests").mkdir(parents=True)
            (s_proj / "skills" / "norm.py").write_text("def norm(s):\n    return s\n", encoding="utf-8")
            (s_proj / "tests" / "test_norm.py").write_text(
                "import unittest\nfrom skills.norm import norm\n"
                "class T(unittest.TestCase):\n"
                "    def test_n(self): self.assertEqual(norm('  ABC '), 'abc')\n",
                encoding="utf-8",
            )
            from engine.self_healing import SelfHealingCICD
            from engine.self_upgrade import SafeSelfUpgradeEngine
            cicd = SelfHealingCICD(s_proj, orch.supervisor, orch.firewall, state_file=self.base / "rel_state.json")
            upg = SafeSelfUpgradeEngine(orch.supervisor, cicd, orch.memory)
            out = upg.run_bounded_improvement(
                relative_target="skills/norm.py",
                candidate_code="def norm(s):\n    return s.strip().lower()\n",
                upgrade_note="Trim and lowercase",
                heldout_test_cmd=[sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            )
            self.assertTrue(out.success)
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
