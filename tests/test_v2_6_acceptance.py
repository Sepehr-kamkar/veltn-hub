"""Regression & acceptance tests for OmniEdge-Nexus v2.6.0 (closing v2.5 review findings)."""

from __future__ import annotations

import hashlib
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
from compute.worker import HttpWorkerClient, VolunteerWorker
from core.desktop_launcher import DesktopInstanceManager
from core.model_manager import ModelReadinessManager
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from core.router import ModelResponse, RoutingDecision
from ui.server import create_server


class TestV26Acceptance(unittest.TestCase):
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

    def test_real_quit_stops_http_listener_and_identity_check_rejects_wrong_server(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            orch.auth.bootstrap_master_admin("admin", "AdminPass123!")
            tok, _ = orch.auth.login("admin", "AdminPass123!")

            # Identity check recognizes live OmniEdge server
            self.assertTrue(DesktopInstanceManager._verify_service_identity(port))  # noqa: SLF001

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/api/lifecycle/quit", body=b"{}", headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
            resp = json.loads(conn.getresponse().read().decode("utf-8"))
            self.assertTrue(resp["shutting_down"])
            conn.close()

            # Wait briefly for shutdown_callback to close socket
            time.sleep(0.15)
            self.assertFalse(DesktopInstanceManager._verify_service_identity(port))  # noqa: SLF001
        finally:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass
            orch.close()

    def test_coordinator_sqlite_persistence_independent_verify_and_real_embeddings(self) -> None:
        coord_db = self.base / "coord.db"
        c1 = ComputeCoordinator(lease_ttl_seconds=10.0, db_path=coord_db)
        tok = c1.enroll_worker("wk1", owner_id="alice", pool_type="public", capabilities=("math_eval", "embedding_batch"), opted_in=True)
        c1.submit_task("t_math", owner_id="alice", data_class=DATA_CLASS_PUBLIC_SHAREABLE, workload_type="math_eval", payload={"prompt": "Solve x^2 - 16 = 0"})
        c1.submit_task("t_emb", owner_id="alice", data_class=DATA_CLASS_PUBLIC_SHAREABLE, workload_type="embedding_batch", payload={"texts": ["hello", "world"]})

        # Lying worker claims verified=True with wrong math answer -> Coordinator rejects!
        claimed = c1.claim_next_task("wk1", tok)
        self.assertIsNotNone(claimed)
        ok_bad = c1.submit_result("wk1", tok, claimed.task_id, claimed.lease_generation, {"solutions": ["999"]}, verified=True)
        self.assertFalse(ok_bad)
        self.assertEqual(c1.metrics()["rejected_unverified"], 1)

        # Restart Coordinator from same SQLite DB -> t_emb survives and VolunteerWorker returns real 256-dim vectors
        c2 = ComputeCoordinator(lease_ttl_seconds=10.0, db_path=coord_db)
        adm = AdaptiveAdmissionController(profile=PROFILE_IDLE_ONLY, os_ram_headroom_mb=1024)
        wk = VolunteerWorker("wk1", tok, c2, admission=adm)

        # Foreground active -> worker refuses to claim!
        fg_sig = SystemSignals(user_idle_seconds=300.0, cpu_load_pct=10.0, available_ram_mb=8192, on_battery=False, thermal_throttled=False, metered_network=False, owner_local_task_active=True)
        self.assertIsNone(wk.poll_once(signals=fg_sig))

        # Idle & healthy -> worker claims t_emb and returns real 256-dim vectors
        idle_sig = SystemSignals(user_idle_seconds=300.0, cpu_load_pct=10.0, available_ram_mb=8192, on_battery=False, thermal_throttled=False, metered_network=False, owner_local_task_active=False)
        done_id = wk.poll_once(signals=idle_sig)
        self.assertEqual(done_id, "t_emb")
        res = c2.get_task("t_emb").result
        self.assertEqual(len(res["vectors"]), 2)
        self.assertEqual(len(res["vectors"][0]), 256)

    def test_http_outbound_worker_and_queued_job_restart_recovery(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            tok_w = orch.coordinator.enroll_worker("http_wk", owner_id="alice", pool_type="public", capabilities=("math_eval",), opted_in=True)
            orch.coordinator.submit_task("t_http", owner_id="alice", data_class=DATA_CLASS_PUBLIC_SHAREABLE, workload_type="math_eval", payload={"prompt": "Integrate x^2 from 0 to 2"})

            client = HttpWorkerClient(f"http://127.0.0.1:{port}", "http_wk", tok_w)
            self.assertEqual(client.poll_once(), "t_http")
            self.assertEqual(orch.coordinator.get_task("t_http").result["solutions"], ["8/3"])

            # Durable queued job recovery after restart
            orch.memory.upsert_job_v2("job_q1", "alice", "ws:alice", "Solve x^2 - 25 = 0", "queued")
            resumed = orch.task_engine.recover_and_resume_queued_jobs("alice")
            self.assertEqual(resumed, ["job_q1"])
            for _ in range(30):
                if orch.task_engine.get_job("job_q1", "alice")["status"] == "completed":
                    break
                time.sleep(0.05)
            self.assertEqual(orch.task_engine.get_job("job_q1", "alice")["status"], "completed")
        finally:
            server.shutdown()
            server.server_close()
            orch.close()

    def test_sha256_file_verification_and_router_patch_generator(self) -> None:
        art = self.base / "model.bin"
        art.write_bytes(b"omniedge-weights-v26")
        digest = hashlib.sha256(b"omniedge-weights-v26").hexdigest()
        ok, _ = ModelReadinessManager.verify_downloaded_artifact(art, expected_sha256=digest, min_bytes=10)
        self.assertTrue(ok)
        bad_ok, _ = ModelReadinessManager.verify_downloaded_artifact(art, expected_sha256="0" * 64, min_bytes=10)
        self.assertFalse(bad_ok)

        # Test build_router_patch_generator with mocked router.execute
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            proj = self.base / "proj"
            (proj / "tests").mkdir(parents=True)
            (proj / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            (proj / "tests" / "test_m.py").write_text(
                "import unittest\nfrom m import f\nclass T(unittest.TestCase):\n    def test_f(self): self.assertEqual(f(), 42)\n",
                encoding="utf-8",
            )
            orch.router.execute = lambda req, context="": (  # type: ignore[method-assign]
                RoutingDecision("local_quantized", "qwen2.5-coder:14b", "ok", False),
                ModelResponse("local_quantized", "qwen2.5-coder:14b", json.dumps({"relative_file": "m.py", "new_content": "def f():\n    return 42\n"}), 10, 0.0),
            )
            pgen = orch.build_router_patch_generator(proj)
            _, plan = orch.task_engine.submit_and_run("Fix f() in m.py", patch_generator=pgen, project_dir=proj)
            self.assertTrue(plan.completed)
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
