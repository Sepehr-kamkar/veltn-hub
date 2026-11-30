"""HTTP-level E2E integration test for live policy_mode enforcement & persistence across restarts (v1.0.1)."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from core.orchestrator import OmniEdgeOrchestrator
from ui.server import create_server


class TestPolicyModeLiveHTTP(unittest.TestCase):
    def _post_json(self, url: str, payload: dict, token: str = "") -> tuple[int, dict]:
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def _start_instance(self, data_dir: Path, policy_file: Path):
        orch = OmniEdgeOrchestrator(
            root_dir=Path(".").resolve(),
            policy_path=policy_file,
            db_path=data_dir / "memory.db",
            audit_log_path=data_dir / "audit.log",
        )
        srv = create_server(orch, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return orch, srv, f"http://127.0.0.1:{port}"

    def test_policy_mode_live_switch_and_persistence_across_server_restart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            data_dir = td_path / "data"
            data_dir.mkdir()
            policy_file = td_path / "deployment_policy.json"
            policy_file.write_text(Path("deployment_policy.json").read_text(encoding="utf-8"), encoding="utf-8")
            orig_policy_bytes = policy_file.read_bytes()

            prev_env = os.environ.get("VELTN_DATA_DIR")
            os.environ["VELTN_DATA_DIR"] = str(data_dir)
            try:
                # 1. Fresh start: default "open" must be active immediately
                orch1, srv1, base1 = self._start_instance(data_dir, policy_file)
                try:
                    self.assertEqual(orch1.supervisor.policy.max_memory_mb, 0)
                    self.assertEqual(orch1.supervisor.policy.max_cpu_seconds_per_task, 0)
                    self.assertEqual(orch1.supervisor.policy.allowed_domains, ("*",))
                    self.assertTrue(orch1.firewall.warn_only)
                    self.assertTrue(orch1.shield.warn_only)
                    self.assertTrue(orch1.sandbox.open_mode)
                    self.assertTrue(orch1.admission.open_mode)

                    # Bootstrap master_admin to authenticate
                    st, boot = self._post_json(
                        f"{base1}/api/auth/bootstrap",
                        {"username": "admin_test", "password": "StrongPassword123!"},
                    )
                    self.assertEqual(st, 200)
                    token = boot["token"]

                    # 2. POST policy_mode=standard -> live limits immediately tighten
                    st, res_std = self._post_json(
                        f"{base1}/api/veltn/settings",
                        {"policy_mode": "standard"},
                        token=token,
                    )
                    self.assertEqual(st, 200)
                    self.assertTrue(res_std["ok"])
                    self.assertEqual(res_std["applied_policy"]["policy_mode"], "standard")
                    self.assertGreater(orch1.supervisor.policy.max_memory_mb, 0)
                    self.assertGreater(orch1.supervisor.policy.max_cpu_seconds_per_task, 0)
                    self.assertNotIn("*", orch1.supervisor.policy.allowed_domains)
                    self.assertFalse(orch1.firewall.warn_only)
                    self.assertFalse(orch1.shield.warn_only)
                    self.assertFalse(orch1.sandbox.open_mode)
                    self.assertFalse(orch1.admission.open_mode)
                    # Must NOT rewrite deployment_policy.json on disk
                    self.assertEqual(policy_file.read_bytes(), orig_policy_bytes)

                    # 3. POST policy_mode=open -> live limits immediately switch back to unrestricted
                    st, res_open = self._post_json(
                        f"{base1}/api/veltn/settings",
                        {"policy_mode": "open"},
                        token=token,
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(res_open["applied_policy"]["policy_mode"], "open")
                    self.assertEqual(orch1.supervisor.policy.max_memory_mb, 0)
                    self.assertEqual(orch1.supervisor.policy.allowed_domains, ("*",))
                    self.assertTrue(orch1.firewall.warn_only)
                    self.assertTrue(orch1.shield.warn_only)
                    self.assertTrue(orch1.sandbox.open_mode)
                    self.assertTrue(orch1.admission.open_mode)

                    # 4. Switch to "standard" via preset=safe_mode, then restart server and verify persistence
                    st, res_pre = self._post_json(
                        f"{base1}/api/veltn/permissions/preset",
                        {"preset": "safe_mode"},
                        token=token,
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(res_pre["applied_policy"]["policy_mode"], "standard")
                finally:
                    srv1.shutdown()
                    srv1.server_close()

                # 5. Restart fresh orchestrator + server against same data_dir -> persisted "standard" active!
                orch2, srv2, _base2 = self._start_instance(data_dir, policy_file)
                try:
                    self.assertGreater(orch2.supervisor.policy.max_memory_mb, 0)
                    self.assertFalse(orch2.firewall.warn_only)
                    self.assertFalse(orch2.shield.warn_only)
                    self.assertFalse(orch2.sandbox.open_mode)
                    self.assertFalse(orch2.admission.open_mode)
                finally:
                    srv2.shutdown()
                    srv2.server_close()
            finally:
                if prev_env is None:
                    os.environ.pop("VELTN_DATA_DIR", None)
                else:
                    os.environ["VELTN_DATA_DIR"] = prev_env


if __name__ == "__main__":
    unittest.main()
