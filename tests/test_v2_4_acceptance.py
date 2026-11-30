"""Acceptance & 100-worker load tests for OmniEdge-Nexus v2.4.0 (Gates 2-8)."""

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

from compute.coordinator import (
    DATA_CLASS_LOCAL_ONLY,
    DATA_CLASS_PUBLIC_SHAREABLE,
    DATA_CLASS_TRUSTED_PRIVATE,
    ComputeCoordinator,
)
from compute.worker import VolunteerWorker
from core.hal import discover_hardware
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from ui.server import create_server


class TestV24Acceptance(unittest.TestCase):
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

    def test_gate2_per_device_hal_discovery(self) -> None:
        hw = discover_hardware()
        self.assertGreaterEqual(hw.cpu_cores, 1)
        self.assertGreaterEqual(len(hw.accelerators), 1)
        self.assertTrue(hw.isolation_ready)
        self.assertGreaterEqual(hw.probe_latency_ms, 0.0)

    def test_gate3_gate5_gate6_gate7_coordinator_workers_fencing_and_isolation(self) -> None:
        coord = ComputeCoordinator(lease_ttl_seconds=5.0)
        # Gate 6: Worker defaults to opted_in=False until owner opts in
        tok_a = coord.enroll_worker("wk_a", owner_id="alice", pool_type="private", capabilities=("math_eval",), opted_in=False)
        tok_b = coord.enroll_worker("wk_b", owner_id="alice", pool_type="private", capabilities=("math_eval",), opted_in=True)
        tok_pub = coord.enroll_worker("wk_pub", owner_id="bob", pool_type="public", capabilities=("math_eval",), opted_in=True)

        # Gate 7: Data class & workload guards
        with self.assertRaises(PermissionError):
            coord.submit_task("bad_pub", owner_id="alice", data_class=DATA_CLASS_PUBLIC_SHAREABLE, workload_type="coding_task", payload={})

        # local_only must never be claimed by any remote worker
        coord.submit_task("t_local", owner_id="alice", data_class=DATA_CLASS_LOCAL_ONLY, workload_type="math_eval", payload={"prompt": "Solve x^2 - 4 = 0"})
        self.assertIsNone(coord.claim_next_task("wk_b", tok_b))

        # trusted_private must never be claimed by public worker wk_pub
        coord.submit_task("t_priv", owner_id="alice", data_class=DATA_CLASS_TRUSTED_PRIVATE, workload_type="math_eval", payload={"prompt": "Solve x^2 - 9 = 0"})
        self.assertIsNone(coord.claim_next_task("wk_pub", tok_pub))

        # wk_a is not opted_in yet -> cannot claim
        self.assertIsNone(coord.claim_next_task("wk_a", tok_a))
        # Opt in wk_a -> claims t_priv with lease_generation=1
        coord.set_participation("wk_a", owner_id="alice", opted_in=True)
        claimed_a = coord.claim_next_task("wk_a", tok_a)
        self.assertIsNotNone(claimed_a)
        self.assertEqual(claimed_a.lease_generation, 1)

        # Gate 5: Simulate wk_a disconnect -> lease expires -> reap_expired_leases -> wk_b claims gen=2 -> late wk_a result rejected!
        requeued = coord.reap_expired_leases(now=time.time() + 100.0)
        self.assertEqual(requeued, 1)

        wk_b = VolunteerWorker("wk_b", tok_b, coord)
        done_id = wk_b.poll_once()
        self.assertEqual(done_id, "t_priv")
        self.assertEqual(coord.get_task("t_priv").result["solutions"], ["-3", "3"])

        # Late submission from wk_a with stale lease_generation=1 must be rejected
        late_ok = coord.submit_result("wk_a", tok_a, "t_priv", lease_generation=1, result_payload={"solutions": ["999"]}, verified=True)
        self.assertFalse(late_ok)
        self.assertEqual(coord.metrics()["rejected_late_or_dup"], 1)
        self.assertEqual(coord.get_task("t_priv").result["solutions"], ["-3", "3"])

        # Revoking wk_pub immediately blocks subsequent heartbeat/claims
        self.assertTrue(coord.revoke_worker("wk_pub"))
        with self.assertRaises(PermissionError):
            coord.heartbeat("wk_pub", tok_pub)

    def test_gate4_async_background_plan_and_devices_api(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            orch.auth.bootstrap_master_admin("admin", "AdminPass123!")
            tok, _ = orch.auth.login("admin", "AdminPass123!")
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

            # Submit async task -> returns HTTP 202 promptly
            conn.request(
                "POST", "/api/plan",
                body=json.dumps({"objective": "Integrate x^2 from 0 to 2", "async": True}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 202)
            data = json.loads(resp.read().decode("utf-8"))
            job_id = data["job_id"]

            # Poll until background worker completes
            for _ in range(30):
                conn.request("GET", f"/api/jobs/{job_id}/events?after_seq=0", headers={"Authorization": f"Bearer {tok}"})
                ev = json.loads(conn.getresponse().read().decode("utf-8"))
                if ev["status"] == "completed":
                    break
                time.sleep(0.05)
            self.assertEqual(ev["status"], "completed")

            # Check /api/devices
            conn.request("GET", "/api/devices", headers={"Authorization": f"Bearer {tok}"})
            dev = json.loads(conn.getresponse().read().decode("utf-8"))
            self.assertGreaterEqual(len(dev["hardware"]["accelerators"]), 1)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            orch.close()

    def test_gate8_100_simulated_workers_load_and_churn(self) -> None:
        coord = ComputeCoordinator(lease_ttl_seconds=10.0)
        workers: list[VolunteerWorker] = []
        for i in range(100):
            caps = ("math_eval", "csv_summary") if i % 2 == 0 else ("math_eval", "embedding_batch")
            tok = coord.enroll_worker(f"sim_wk_{i}", owner_id=f"user_{i % 10}", pool_type="public", capabilities=caps, opted_in=True)
            workers.append(VolunteerWorker(f"sim_wk_{i}", tok, coord))

        for j in range(200):
            coord.submit_task(
                f"sim_task_{j}",
                owner_id=f"user_{j % 10}",
                data_class=DATA_CLASS_PUBLIC_SHAREABLE,
                workload_type="math_eval",
                payload={"prompt": f"Solve x^2 - {(j % 5 + 1)**2} = 0"},
            )

        # Simulate churn: revoke 10 workers mid-run
        for r in range(10):
            coord.revoke_worker(f"sim_wk_{r}")

        completed = 0
        for wk in workers[10:]:
            for _ in range(3):
                if wk.poll_once():
                    completed += 1
        self.assertEqual(completed, 200)
        self.assertEqual(coord.metrics()["completed"], 200)
        self.assertEqual(coord.metrics()["rejected_late_or_dup"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
