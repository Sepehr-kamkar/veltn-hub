"""Acceptance & integration repair tests for OmniEdge-Nexus v2.8.0 (WORK-01..TEST-01)."""

from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from compute.adaptive_admission import PROFILE_IDLE_ONLY, AdaptiveAdmissionController, SystemSignals
from compute.coordinator import DATA_CLASS_PUBLIC_SHAREABLE, ComputeCoordinator
from compute.runner import create_coordinator_server
from compute.worker import HttpWorkerClient
from core.contracts import TaskStatus
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from ui.server import create_server


class TestV28Acceptance(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False, max_cpu_seconds_per_task=4)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)
        self.db_path = self.base / "memory.db"
        self.audit_path = self.base / "audit.jsonl"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_work01_ui_submits_to_work_api_and_blocks_private_public_pool(self) -> None:
        html = (ROOT_DIR / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("/api/work/submit", html)
        self.assertIn("omniedge_active_job_id", html)
        self.assertIn("workExecMode", html)

        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            orch.auth.bootstrap_master_admin("admin", "AdminPass123!")
            tok, _ = orch.auth.login("admin", "AdminPass123!")
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

            # Private coding request cannot be sent to public_pool
            conn.request(
                "POST", "/api/work/submit",
                body=json.dumps({"objective": "Fix bug in app.py", "execution_mode": "public_pool"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 403)
            resp.read()
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            orch.close()

    def test_rec01_full_context_recovery_and_revoked_project_failure(self) -> None:
        orch1 = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        orch1.memory.create_workspace("ws:team", "alice")
        orch1.memory.create_project("p_rec", "ws:team", "alice", "RecProj", repo_path=str(self.base))
        # Persist queued job with project_id and is_offline=True, then revoke alice's membership before restart!
        orch1.memory.upsert_job_v2(
            "job_rec_fail", "alice", "ws:team", "Fix x", TaskStatus.QUEUED,
            project_id="p_rec", is_offline=True, execution_mode="local",
        )
        orch1.memory.revoke_workspace_member("ws:team", "alice")
        # Also persist a valid math queued job for alice in her private workspace
        orch1.memory.upsert_job_v2(
            "job_rec_ok", "alice", "ws:alice", "Solve x^2 - 36 = 0", TaskStatus.QUEUED,
            is_offline=True, execution_mode="local",
        )
        orch1.close()

        orch2 = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            for _ in range(40):
                j_ok = orch2.task_engine.get_job("job_rec_ok", "alice")
                j_fail = orch2.task_engine.get_job("job_rec_fail", "alice")
                if j_ok["status"] == TaskStatus.COMPLETED and j_fail["status"] == TaskStatus.FAILED:
                    break
                time.sleep(0.05)
            self.assertEqual(orch2.task_engine.get_job("job_rec_ok", "alice")["status"], TaskStatus.COMPLETED)
            self.assertEqual(orch2.task_engine.get_job("job_rec_fail", "alice")["status"], TaskStatus.FAILED)
        finally:
            orch2.close()

    def test_net01_standalone_coordinator_server_and_iso01_fixtures(self) -> None:
        coord = ComputeCoordinator(db_path=self.base / "standalone_coord.db")
        tok = coord.enroll_worker("standalone_wk", owner_id="alice", pool_type="public", capabilities=("math_eval",), opted_in=True)
        coord.submit_task("t_sa", owner_id="alice", data_class=DATA_CLASS_PUBLIC_SHAREABLE, workload_type="math_eval", payload={"prompt": "Integrate x^2 from 0 to 2"})

        srv = create_coordinator_server(coord, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            adm = AdaptiveAdmissionController(profile=PROFILE_IDLE_ONLY, os_ram_headroom_mb=512)
            wk = HttpWorkerClient(f"http://127.0.0.1:{port}", "standalone_wk", tok, admission=adm)
            idle_sig = SystemSignals(user_idle_seconds=300.0, cpu_load_pct=10.0, available_ram_mb=4096, on_battery=False, thermal_throttled=False, metered_network=False)
            self.assertEqual(wk.poll_once(signals=idle_sig), "t_sa")
            self.assertEqual(coord.get_task("t_sa").result["solutions"], ["8/3"])
        finally:
            srv.shutdown()
            srv.server_close()

        # ISO-01 fixture verification
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            fx = orch.sandbox.verify_isolation_fixture()
            self.assertTrue(fx["allowed_exec"])
            self.assertTrue(fx["blocked_network"])
            self.assertTrue(fx["timeout_cleanup"])
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
