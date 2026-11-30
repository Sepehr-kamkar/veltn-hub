"""End-to-end regression & acceptance tests for OmniEdge-Nexus v2.7.0 (WIN-01..MODEL-01)."""

from __future__ import annotations

import hashlib
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from compute.adaptive_admission import PROFILE_IDLE_ONLY, AdaptiveAdmissionController, SystemSignals, collect_local_signals
from compute.worker import HttpWorkerClient
from core.contracts import ErrorCode, TaskStatus
from core.desktop_launcher import DesktopInstanceManager
from core.lifecycle import ComponentLifecycleManager
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from core.router import ModelResponse, RoutingDecision
from ui.server import create_server


class TestV27Acceptance(unittest.TestCase):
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

    def test_win01_dynamic_version_and_iso01_coding_uses_sandbox_rlimit(self) -> None:
        ver = DesktopInstanceManager.resolve_app_version()
        self.assertNotEqual(ver, "2.5.0")

        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            proj = self.base / "iso_proj"
            (proj / "tests").mkdir(parents=True)
            (proj / "slow.py").write_text("def x():\n    return 1\n", encoding="utf-8")
            (proj / "tests" / "test_slow.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_loop(self):\n        while True: pass\n",
                encoding="utf-8",
            )
            # CodingEngine runs tests through SandboxExecutor.run_command (catches timeout cleanly!)
            res = orch.coding_engine.apply_scoped_change(
                project_dir=proj,
                relative_file="slow.py",
                new_content="def x():\n    return 2\n",
                independent_test_cmd=[sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            )
            self.assertFalse(res.ok)
        finally:
            orch.close()

    def test_job01_auto_startup_recovery_and_code01_public_api_work_submit(self) -> None:
        # JOB-01: Write a queued job directly to SQLite, then boot a fresh OmniEdgeOrchestrator -> auto-resumes!
        orch1 = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        orch1.memory.upsert_job_v2("job_boot_1", "alice", "ws:alice", "Integrate x^2 from 0 to 2", TaskStatus.QUEUED)
        orch1.close()

        orch2 = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            for _ in range(40):
                j = orch2.task_engine.get_job("job_boot_1", "alice")
                if j and j["status"] == TaskStatus.COMPLETED:
                    break
                time.sleep(0.05)
            self.assertEqual(orch2.task_engine.get_job("job_boot_1", "alice")["status"], TaskStatus.COMPLETED)

            # CODE-01: Public /api/work/submit with project_id -> uses router patch generator (returns MODEL_UNAVAILABLE if no model, COMPLETED if model active)
            server = create_server(orch2, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                orch2.auth.bootstrap_master_admin("admin", "AdminPass123!")
                tok, _ = orch2.auth.login("admin", "AdminPass123!")

                proj = self.base / "web_proj"
                (proj / "tests").mkdir(parents=True)
                (proj / "app.py").write_text("def greet():\n    return 'no'\n", encoding="utf-8")
                (proj / "tests" / "test_app.py").write_text(
                    "import unittest\nfrom app import greet\nclass T(unittest.TestCase):\n    def test_g(self): self.assertEqual(greet(), 'hi')\n",
                    encoding="utf-8",
                )
                orch2.memory.create_project("p_web", "ws:admin", "admin", "WebProj", repo_path=str(proj))

                # Mock live model on router
                orch2.router.execute = lambda req, context="": (  # type: ignore[method-assign]
                    RoutingDecision("local_quantized", "qwen2.5-coder:14b", "ok", False),
                    ModelResponse("local_quantized", "qwen2.5-coder:14b", json.dumps({"relative_file": "app.py", "new_content": "def greet():\n    return 'hi'\n"}), 10, 0.0),
                )

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST", "/api/work/submit",
                    body=json.dumps({"objective": "Fix greet() in app.py", "project_id": "p_web"}).encode("utf-8"),
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 202)
                jid = json.loads(resp.read().decode("utf-8"))["job_id"]
                for _ in range(120):
                    conn.request("GET", f"/api/jobs/{jid}/events?after_seq=0", headers={"Authorization": f"Bearer {tok}"})
                    ev = json.loads(conn.getresponse().read().decode("utf-8"))
                    if ev["status"] == TaskStatus.COMPLETED:
                        break
                    time.sleep(0.05)
                self.assertEqual(ev["status"], TaskStatus.COMPLETED)
                conn.close()
            finally:
                server.shutdown()
                server.server_close()
        finally:
            orch2.close()

    def test_net01_net02_res01_work_to_http_worker_with_admission(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            orch.auth.bootstrap_master_admin("admin", "AdminPass123!")
            tok_admin, _ = orch.auth.login("admin", "AdminPass123!")
            tok_wk = orch.coordinator.enroll_worker("remote_b", owner_id="admin", pool_type="private", capabilities=("math_eval", "embedding_batch"), opted_in=True)

            # Submit Work task in private_pool mode via /api/work/submit
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST", "/api/work/submit",
                body=json.dumps({"objective": "Solve x^2 - 49 = 0", "execution_mode": "private_pool"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok_admin}", "Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 202)
            jid = json.loads(resp.read().decode("utf-8"))["job_id"]

            # RES-01: HttpWorkerClient with Idle Only refuses when foreground local task is active
            adm = AdaptiveAdmissionController(profile=PROFILE_IDLE_ONLY, os_ram_headroom_mb=512, cooldown_seconds=0.0)
            client = HttpWorkerClient(f"http://127.0.0.1:{port}", "remote_b", tok_wk, admission=adm)
            fg_sig = collect_local_signals(owner_local_task_active=True, user_idle_seconds=300.0)
            self.assertIsNone(client.poll_once(signals=fg_sig))

            # Idle -> HttpWorkerClient claims via outbound HTTP, solves, and Work task completes!
            idle_sig = SystemSignals(user_idle_seconds=300.0, cpu_load_pct=10.0, available_ram_mb=4096, on_battery=False, thermal_throttled=False, metered_network=False)
            claimed_id = None
            for _ in range(30):
                claimed_id = client.poll_once(signals=idle_sig)
                if claimed_id is not None:
                    break
                time.sleep(0.05)
            self.assertEqual(claimed_id, jid)

            for _ in range(40):
                conn.request("GET", f"/api/jobs/{jid}/events?after_seq=0", headers={"Authorization": f"Bearer {tok_admin}"})
                ev = json.loads(conn.getresponse().read().decode("utf-8"))
                if ev["status"] == TaskStatus.COMPLETED:
                    break
                time.sleep(0.05)
            self.assertEqual(ev["status"], TaskStatus.COMPLETED)
            self.assertGreater(ComponentLifecycleManager.measure_process_rss_mb(), 0.0)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            orch.close()

    def test_model01_real_http_range_resumable_download_and_sha256(self) -> None:
        payload = b"OMNIEDGE_MODEL_WEIGHTS_" * 500
        expected_sha = hashlib.sha256(payload).hexdigest()

        class _RangeHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return
            def do_GET(self):
                rng = self.headers.get("Range", "")
                start = int(rng.replace("bytes=", "").split("-")[0]) if rng.startswith("bytes=") else 0
                part = payload[start:]
                self.send_response(206 if start > 0 else 200)
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                self.wfile.write(part)

        srv = HTTPServer(("127.0.0.1", 0), _RangeHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
            dest = self.base / "weights.bin"
            # Simulate interrupted partial file (first 100 bytes already on disk)
            dest.write_bytes(payload[:100])
            prog = orch.model_manager.download_model_from_url(
                "gemma3:4b", f"http://127.0.0.1:{port}/weights.bin", dest, expected_sha256=expected_sha, resume=True
            )
            self.assertTrue(prog.completed)
            self.assertTrue(prog.verified)
            self.assertEqual(dest.read_bytes(), payload)
            orch.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
