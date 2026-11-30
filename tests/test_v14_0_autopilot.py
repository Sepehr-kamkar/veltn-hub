"""Automated test suite for Veltn Core v14.0.0 Autonomous Free-Run Autopilot & Library Auto-Installer."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_autopilot import VeltnAutopilot
from core.version import VERSION
from ui.server import create_server


class TestVeltnAutopilotV14(unittest.TestCase):
    def test_version_and_library_check(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        # Built-in stdlib 'json' is always present
        res = VeltnAutopilot.ensure_python_library("json", is_offline=True)
        self.assertTrue(res["ok"])
        self.assertTrue(res["already_installed"])
        # Invalid package name rejected safely
        bad = VeltnAutopilot.ensure_python_library("foo; rm -rf /", is_offline=True)
        self.assertFalse(bad["ok"])

    def test_autopilot_background_free_run_and_status_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_p = Path(__file__).resolve().parents[1] / "deployment_policy.json"
            orch = OmniEdgeOrchestrator(root / "ws", policy_p, root / "m.db", root / "a.jsonl")
            srv = create_server(orch, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with patch.object(
                    orch.veltn.evolution,
                    "evolve",
                    return_value={"ok": True, "code_upgrade": {"ok": True, "file": "core/veltn_engine.py"}},
                ):
                    started = orch.veltn.autopilot.start(
                        objective="Optimize search and build helper library",
                        max_cycles=2,
                        required_packages=["json"],
                        is_offline=True,
                    )
                    self.assertTrue(started["ok"])
                    for _ in range(30):
                        st = orch.veltn.autopilot.status()
                        if st["status"] != "running":
                            break
                        time.sleep(0.05)
                    final_st = orch.veltn.autopilot.status()
                    self.assertEqual(final_st["status"], "completed")
                    self.assertEqual(final_st["cycle"], 1)

                with urllib.request.urlopen(f"{base}/api/veltn/autopilot/status", timeout=4) as resp:
                    api_st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(api_st["status"], "completed")
            finally:
                srv.shutdown()
                srv.server_close()
                orch.close()


if __name__ == "__main__":
    unittest.main()
