"""Verification tests for v1.0.0 Visual Workflow Builder, Chat Agent Picker, Export MD/PDF, Live Telemetry, LTM UI & GGUF Tuning."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from core.orchestrator import OmniEdgeOrchestrator
from core.runtime_paths import initialize_runtime
from ui.server import create_server


class TestVeltnV42ProductivityUpgrades(unittest.TestCase):
    def test_live_telemetry_and_runtime_tuning_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old_env = os.environ.get("VELTN_DATA_DIR")
            os.environ["VELTN_DATA_DIR"] = td
            try:
                rt = initialize_runtime()
                orch = OmniEdgeOrchestrator(rt.policy.workspace_root, rt.policy_path, rt.db_path, rt.audit_log_path)
                srv = create_server(orch, port=0)
                port = srv.server_address[1]
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                try:
                    # 1. GET /api/system/telemetry
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/system/telemetry", timeout=5) as r:
                        self.assertEqual(r.status, 200)
                        tel = json.loads(r.read().decode("utf-8"))
                        self.assertTrue(tel["ok"])
                        self.assertGreaterEqual(tel["cpu_cores"], 1)

                    # 2. POST & GET /api/veltn/runtime/tuning
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/veltn/runtime/tuning",
                        data=json.dumps({"gguf_n_gpu_layers": 32, "gguf_n_ctx": 16384, "gguf_n_threads": 6, "speculative_lookahead": 6}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as r2:
                        self.assertEqual(r2.status, 200)
                        t_post = json.loads(r2.read().decode("utf-8"))
                        self.assertEqual(t_post["gguf_n_gpu_layers"], 32)
                        self.assertEqual(t_post["gguf_n_ctx"], 16384)
                        self.assertEqual(t_post["speculative_lookahead"], 6)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    orch.close()
            finally:
                if old_env is None:
                    os.environ.pop("VELTN_DATA_DIR", None)
                else:
                    os.environ["VELTN_DATA_DIR"] = old_env

    def test_ui_contains_all_productivity_controls(self) -> None:
        html = Path("ui/index.html").read_text(encoding="utf-8")
        for token in (
            "veltnLiveTelemetryPill",
            "chatActiveAgentSelect",
            "exportActiveChatMarkdown",
            "printActiveChatPdf",
            "ecoWfVisualList",
            "ecoAddVisualWfStep",
            "ltmFactsList",
            "addLongTermFactUI",
            "tuneGpuLayers",
            "saveRuntimeTuningUI",
        ):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
