"""End-to-end acceptance tests for OmniEdge-Nexus v2.3.0 (Gates 2-11)."""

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

from core.contracts import TaskStatus
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from engine.agents import PlannedStep, validate_step_dag
from ui.server import create_server


class TestV23Acceptance(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False, max_cpu_seconds_per_task=3)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)
        self.db_path = self.base / "memory.db"
        self.audit_path = self.base / "audit.jsonl"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_gate2_gate3_gate5_gate7_http_work_projects_events_steering_and_revocation(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            orch.auth.bootstrap_master_admin("admin", "AdminPass123!")
            orch.auth.create_user("alice", "AlicePass123!", role="user")
            orch.auth.create_user("bob", "BobPass123!", role="user")
            tok_admin, _ = orch.auth.login("admin", "AdminPass123!")
            tok_alice, _ = orch.auth.login("alice", "AlicePass123!")
            tok_bob, _ = orch.auth.login("bob", "BobPass123!")

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

            # Gate 2: Create project & task via HTTP UI
            conn.request(
                "POST", "/api/projects",
                body=json.dumps({"name": "MathProj"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok_alice}", "Content-Type": "application/json"},
            )
            p_resp = json.loads(conn.getresponse().read().decode("utf-8"))
            self.assertEqual(p_resp["project"]["name"], "MathProj")

            conn.request(
                "POST", "/api/plan",
                body=json.dumps({"objective": "Integrate x^2 from 0 to 2"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok_alice}", "Content-Type": "application/json"},
            )
            plan_resp = json.loads(conn.getresponse().read().decode("utf-8"))
            job_id = plan_resp["job_id"]
            self.assertTrue(plan_resp["completed"])

            # Reconnect & resume events with cursor after_seq=0, then after_seq=last_seq
            conn.request("GET", f"/api/jobs/{job_id}/events?after_seq=0", headers={"Authorization": f"Bearer {tok_alice}"})
            ev1 = json.loads(conn.getresponse().read().decode("utf-8"))
            self.assertGreaterEqual(len(ev1["events"]), 2)
            last_seq = ev1["events"][-1]["event_seq"]

            # Gate 5: User steering increments revision & emits new event
            conn.request(
                "POST", "/api/jobs/steer",
                body=json.dumps({"job_id": job_id, "instruction": "Verify over reals"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok_alice}", "Content-Type": "application/json"},
            )
            steer_resp = json.loads(conn.getresponse().read().decode("utf-8"))
            self.assertEqual(steer_resp["revision"], 2)
            self.assertEqual(steer_resp["status"], TaskStatus.QUEUED)

            conn.request("GET", f"/api/jobs/{job_id}/events?after_seq={last_seq}", headers={"Authorization": f"Bearer {tok_alice}"})
            ev2 = json.loads(conn.getresponse().read().decode("utf-8"))
            self.assertEqual(len(ev2["events"]), 1)
            self.assertEqual(ev2["events"][0]["event_type"], "user_steering")

            # Gate 7: Grant then revoke workspace membership for bob
            conn.request(
                "POST", "/api/admin/workspaces/members",
                body=json.dumps({"workspace_id": "ws:shared_lab", "username": "bob", "action": "grant"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok_admin}", "Content-Type": "application/json"},
            )
            conn.getresponse().read()
            conn.request("GET", "/api/projects?workspace_id=ws:shared_lab", headers={"Authorization": f"Bearer {tok_bob}"})
            self.assertEqual(conn.getresponse().status, 200)

            conn.request(
                "POST", "/api/admin/workspaces/members",
                body=json.dumps({"workspace_id": "ws:shared_lab", "username": "bob", "action": "revoke"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok_admin}", "Content-Type": "application/json"},
            )
            conn.getresponse().read()
            conn.request("GET", "/api/projects?workspace_id=ws:shared_lab", headers={"Authorization": f"Bearer {tok_bob}"})
            self.assertEqual(conn.getresponse().status, 403)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            orch.close()

    def test_gate3_gate4_gate6_multi_agent_dag_delegation_and_cancel_cascade(self) -> None:
        # Gate 4: Circular dependency detection
        with self.assertRaises(ValueError):
            validate_step_dag([
                PlannedStep("a", "coordinator", "A", "plan", depends_on=("b",)),
                PlannedStep("b", "coding", "B", "coding", depends_on=("a",)),
            ])

        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            proj = self.base / "app"
            (proj / "tests").mkdir(parents=True)
            (proj / "math_mod.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
            (proj / "tests" / "test_mul.py").write_text(
                "import unittest\nfrom math_mod import mul\n"
                "class T(unittest.TestCase):\n"
                "    def test_m(self): self.assertEqual(mul(3, 4), 12)\n",
                encoding="utf-8",
            )

            # Gate 3: Multi-agent coding task with Coordinator, Coding, Test, Review + downloadable diff artifact
            def patch_gen(step, attempt, err):
                return ("math_mod.py", "def mul(a, b):\n    return a * b\n", None)

            job_id, plan = orch.task_engine.submit_and_run(
                "Fix mul() bug in math_mod.py",
                owner_id="alice",
                workspace_id="ws:alice",
                patch_generator=patch_gen,
                project_dir=proj,
                idempotency_key="idem_fix_mul_1",
            )
            self.assertTrue(plan.completed)
            attempts = orch.memory.get_task_attempts(job_id)
            self.assertGreaterEqual(len(attempts), 1)
            arts = orch.memory.list_artifacts("ws:alice", job_id=job_id)
            self.assertEqual(len(arts), 1)
            self.assertEqual(arts[0]["artifact_type"], "diff")

            # Idempotency check: re-submitting same idempotency_key reuses completed job
            job_id_2, _ = orch.task_engine.submit_and_run(
                "Fix mul() bug in math_mod.py",
                owner_id="alice",
                workspace_id="ws:alice",
                idempotency_key="idem_fix_mul_1",
            )
            self.assertEqual(job_id_2, job_id)

            # Gate 4 & 6: Budget enforcement & parent cancellation cascading to child
            with self.assertRaises(ValueError):
                orch.task_engine.delegate_child_task(
                    job_id, "Subtask", owner_id="alice", workspace_id="ws:alice", budget_tokens=999999
                )

            orch.memory.upsert_job_v2("parent_p", "alice", "ws:alice", "Parent", TaskStatus.RUNNING)
            orch.memory.upsert_job_v2("child_c", "alice", "ws:alice", "Child", TaskStatus.RUNNING, parent_job_id="parent_p")
            orch.task_engine.cancel_job("parent_p", owner_id="alice")
            self.assertEqual(orch.task_engine.get_job("parent_p", "alice")["status"], TaskStatus.CANCELLED)
            self.assertEqual(orch.task_engine.get_job("child_c", "alice")["status"], TaskStatus.CANCELLED)
        finally:
            orch.close()

    def test_gate9_system_work_skill_improvement_dedup_and_rollback(self) -> None:
        proj = self.base / "sys_proj"
        (proj / "skills").mkdir(parents=True)
        (proj / "tests").mkdir(parents=True)
        (proj / "skills" / "clean.py").write_text("def clean(s):\n    return s\n", encoding="utf-8")
        (proj / "tests" / "test_clean.py").write_text(
            "import unittest\nfrom skills.clean import clean\n"
            "class T(unittest.TestCase):\n"
            "    def test_c(self): self.assertEqual(clean(' Hi '), 'hi')\n",
            encoding="utf-8",
        )
        orch = OmniEdgeOrchestrator(proj, self.policy_path, self.db_path, self.audit_path)
        try:
            cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
            # Out-of-scope target blocked
            blocked = orch.system_work.run_skill_improvement_task(
                actor_username="admin",
                affected_skill="core/policy.py",
                issue_signature="sig_blocked",
                candidate_code="X=1\n",
                heldout_test_cmd=cmd,
                project_dir=proj,
            )
            self.assertEqual(blocked.status, TaskStatus.BLOCKED)

            # Approved skill target: baseline fails, candidate passes & promotes
            rep = orch.system_work.run_skill_improvement_task(
                actor_username="admin",
                affected_skill="skills/clean.py",
                issue_signature="whitespace_bug",
                candidate_code="def clean(s):\n    return s.strip().lower()\n",
                heldout_test_cmd=cmd,
                project_dir=proj,
            )
            self.assertFalse(rep.baseline_passed)
            self.assertTrue(rep.candidate_promoted)
            self.assertEqual(rep.status, TaskStatus.COMPLETED)

            # Deduplication on same signature
            dup = orch.system_work.run_skill_improvement_task(
                actor_username="admin",
                affected_skill="skills/clean.py",
                issue_signature="whitespace_bug",
                candidate_code="def clean(s):\n    return s.strip().lower()\n",
                heldout_test_cmd=cmd,
                project_dir=proj,
            )
            self.assertTrue(dup.deduplicated)

            # Failed activation health check triggers automatic rollback
            rb = orch.system_work.run_skill_improvement_task(
                actor_username="admin",
                affected_skill="skills/clean.py",
                issue_signature="bad_health",
                candidate_code="def clean(s):\n    return s.strip().lower() # v2\n",
                heldout_test_cmd=cmd,
                project_dir=proj,
                health_check=lambda: False,
            )
            self.assertFalse(rb.candidate_promoted)
            self.assertTrue(rb.rolled_back)
            self.assertEqual((proj / "skills" / "clean.py").read_text(encoding="utf-8"), "def clean(s):\n    return s.strip().lower()\n")
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
