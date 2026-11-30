"""Acceptance tests for OmniEdge-Nexus v2.5.0 (desktop launch, lifecycle, adaptive admission, model readiness)."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from compute.adaptive_admission import (
    PROFILE_IDLE_ONLY,
    PROFILE_LIMITED_ACTIVE,
    PROFILE_OFF,
    AdaptiveAdmissionController,
    SystemSignals,
)
from core.desktop_launcher import DesktopInstanceManager, find_available_port
from core.hal import discover_hardware
from core.lifecycle import ComponentLifecycleManager
from core.model_manager import STATE_APP_READY, STATE_MODEL_DOWNLOADING, STATE_MODEL_READY
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from ui.server import create_server


class TestV25Acceptance(unittest.TestCase):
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

    def test_desktop_single_instance_stale_lock_and_port_conflict(self) -> None:
        mgr = DesktopInstanceManager(self.base, app_version="2.5.0")
        # Write stale lock with dead PID
        (self.base / "app_instance.json").write_text(
            json.dumps({"pid": 999999, "port": 8787, "version": "2.4.0", "started_at": 1.0}),
            encoding="utf-8",
        )
        # Occupy a port and verify find_available_port skips it
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen(1)
            busy_port = int(busy.getsockname()[1])
            free_port = find_available_port(preferred_port=busy_port)
            self.assertNotEqual(free_port, busy_port)

        inst = mgr.acquire_or_reconnect(preferred_port=0)
        self.assertFalse(inst.reused_existing)
        self.assertTrue(bool(inst.handoff_token))
        mgr.release()

    def test_on_demand_lifecycle_and_quit_preserves_user_managed(self) -> None:
        lc = ComponentLifecycleManager(idle_unload_seconds=60.0)
        lc.mark_active("ui_server", "UI open", ownership="app_owned")
        lc.mark_active("ollama_external", "User-managed", ownership="user_managed")
        lc.mark_model_loaded("qwen2.5:14b-instruct-q4_K_M")
        self.assertEqual(len(lc.snapshot()["loaded_models"]), 1)

        # Memory pressure unloads app-owned model immediately
        unloaded = lc.sweep_idle_models(now=time.time() + 10.0, memory_pressure=True)
        self.assertEqual(unloaded, ["qwen2.5:14b-instruct-q4_K_M"])

        stopped = lc.quit_and_stop_all()
        self.assertIn("ui_server", stopped)
        self.assertNotIn("ollama_external", stopped)

    def test_adaptive_admission_hysteresis_unknown_signals_and_foreground_yield(self) -> None:
        ctrl = AdaptiveAdmissionController(profile=PROFILE_OFF, os_ram_headroom_mb=2048)
        sig_idle = SystemSignals(
            user_idle_seconds=300.0, cpu_load_pct=15.0, available_ram_mb=8192,
            on_battery=False, thermal_throttled=False, metered_network=False,
        )
        self.assertFalse(ctrl.evaluate(sig_idle).admitted)

        ctrl.set_profile(PROFILE_IDLE_ONLY)
        self.assertTrue(ctrl.evaluate(sig_idle, est_ram_mb=1024).admitted)

        # Foreground local AI task forces immediate yield
        fg = SystemSignals(
            user_idle_seconds=300.0, cpu_load_pct=20.0, available_ram_mb=8192,
            on_battery=False, thermal_throttled=False, metered_network=False, owner_local_task_active=True,
        )
        dec_fg = ctrl.evaluate(fg, est_ram_mb=512, now=100.0)
        self.assertFalse(dec_fg.admitted)
        self.assertEqual(dec_fg.action, "drain_and_yield")

        # Battery & thermal & unknown RAM safety
        self.assertEqual(ctrl.evaluate(SystemSignals(user_idle_seconds=300.0, available_ram_mb=8192, on_battery=True)).action, "drain_and_yield")
        self.assertEqual(ctrl.evaluate(SystemSignals(user_idle_seconds=300.0, available_ram_mb=None)).action, "defer")

        # Limited while active accepts when CPU is low
        ctrl.set_profile(PROFILE_LIMITED_ACTIVE)
        self.assertTrue(ctrl.evaluate(SystemSignals(user_idle_seconds=5.0, cpu_load_pct=20.0, available_ram_mb=8192, on_battery=False, thermal_throttled=False, metered_network=False), now=200.0).admitted)

    def test_model_readiness_resumable_download_and_http_lifecycle(self) -> None:
        orch = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            hw = discover_hardware()
            plan = orch.model_manager.plan_download("qwen2.5:14b-instruct-q4_K_M", hw)
            self.assertGreater(plan["download_size_mb"], 1000)

            orch.model_manager.cache_probe(hw, runtime_healthy=False)
            self.assertIsNotNone(orch.model_manager.get_cached_probe(hw))

            # Resumable download: chunk 1 -> downloading, chunk 2 -> verified
            p1 = orch.model_manager.record_download_chunk("gemma3:4b", 500, 1000, sha256_expected="abc")
            self.assertFalse(p1.completed)
            self.assertEqual(orch.model_manager.get_readiness(False, "gemma3:4b")["state"], STATE_MODEL_DOWNLOADING)
            p2 = orch.model_manager.record_download_chunk("gemma3:4b", 500, 1000, sha256_expected="abc", actual_sha256="abc")
            self.assertTrue(p2.verified)
            self.assertEqual(orch.model_manager.get_readiness(True, "gemma3:4b")["state"], STATE_MODEL_READY)
            self.assertEqual(orch.model_manager.get_readiness(False, "gemma3:4b")["state"], STATE_APP_READY)

            orch.auth.bootstrap_master_admin("admin", "AdminPass123!")
            tok, _ = orch.auth.login("admin", "AdminPass123!")
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/api/admission/profile", body=json.dumps({"profile": "idle_only"}).encode("utf-8"), headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
            self.assertEqual(json.loads(conn.getresponse().read().decode("utf-8"))["profile"], "idle_only")

            conn.request("POST", "/api/lifecycle/quit", body=b"{}", headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
            q_resp = json.loads(conn.getresponse().read().decode("utf-8"))
            self.assertEqual(q_resp["contribution_profile"], "off")
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
