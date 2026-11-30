from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from core.backends import LocalQuantizedBackend
from core.hal import AcceleratorDevice, HardwareProfile
from core.model_fit import BandwidthProfile, plan_model_placement, probe_bandwidth
from core.orchestrator import OmniEdgeOrchestrator
from core.system_one import SystemOneEngine
from ui.server import create_server


class TestV39ColibriUpgrades(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_root = Path(__file__).resolve().parents[1]
        self.policy_path = self.repo_root / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_bandwidth_probe_and_three_tier_placement_planner(self) -> None:
        bw_live = probe_bandwidth(quick=True)
        self.assertGreater(bw_live.ram_gb_s, 0.0)
        self.assertGreater(bw_live.measured_ms, 0.0)

        # Target Windows 11 RTX 5070 Ti 16GB + 48GB RAM
        rtx_bw = BandwidthProfile(
            ram_gb_s=58.0, vram_gb_s=896.0, disk_gb_s=5.0, disk_kind="nvme",
            vram_mb=16384, ram_mb=49152, available_ram_mb=42000,
            gpu_name="NVIDIA GeForce RTX 5070 Ti", measured_ms=12.0,
        )
        p14 = plan_model_placement("qwen2.5:14b-instruct-q4_K_M", 14.0, 14.0, 4.5, 8192, 48, bw=rtx_bw)
        self.assertEqual(p14.placement_mode, "full_gpu")
        self.assertEqual(p14.gpu_layers, -1)
        self.assertGreater(p14.estimated_tok_s, 30.0)

        p32 = plan_model_placement("qwen2.5:32b-instruct-q4_K_M", 32.0, 32.0, 4.5, 8192, 64, bw=rtx_bw)
        self.assertEqual(p32.placement_mode, "hybrid_gpu_ram")
        self.assertGreater(p32.gpu_layers, 0)
        self.assertGreater(p32.estimated_tok_s, 3.0)

        p744 = plan_model_placement("glm-5.2-744b-moe", 744.0, 40.0, 4.0, 8192, 61, bw=rtx_bw)
        self.assertEqual(p744.placement_mode, "disk_stream_moe")
        self.assertGreater(p744.disk_stream_mb, 0)

    def test_system_one_decision_scoring_and_http_endpoints(self) -> None:
        engine = SystemOneEngine()
        out = engine.evaluate(
            state="340 lines, 8 files, no tests. CI is green but nothing covers that path and it breaks cache.",
            questions={
                "review": {
                    "type": "choice",
                    "instructions": "What should the reviewer do?",
                    "criteria": {"merge": None, "request changes": None, "close": None},
                },
                "risky": {"type": "noul", "instructions": "Is this change risky?"},
            },
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["decisions"]["review"]["chosen"], "request changes")
        self.assertEqual(out["decisions"]["risky"]["chosen"], "yes")
        self.assertGreater(out["decisions"]["risky"]["probabilities"]["yes"], 0.6)

        # HTTP integration: GET /api/setup/fit-plan & POST /v1/systemone
        orch = OmniEdgeOrchestrator(self.root / "ws", self.policy_path, self.root / "m.db", self.root / "a.jsonl")
        tok, _ = orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        srv = create_server(orch, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(f"{base}/api/setup/fit-plan", timeout=4) as resp:
                fit = json.loads(resp.read().decode("utf-8"))
            self.assertIn("bandwidth", fit)
            self.assertGreaterEqual(len(fit["plans"]), 4)

            req_s1 = urllib.request.Request(
                f"{base}/v1/systemone",
                data=json.dumps({
                    "state": "All tests passed and verified clean.",
                    "questions": {"verdict": {"type": "choice", "criteria": {"approve": None, "reject": None}}},
                }).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_s1, timeout=4) as resp:
                s1 = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(s1["decisions"]["verdict"]["chosen"], "approve")
        finally:
            srv.shutdown()
            srv.server_close()
            orch.close()

    def test_openai_chat_completions_compatible_colibri_server_path(self) -> None:
        class _ColibriMock(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps({
                    "id": "chatcmpl-colibri",
                    "model": "glm-5.2-colibri",
                    "choices": [{"message": {"role": "assistant", "content": "پاسخ سریع از سرور ماندگار"}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), _ColibriMock)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            backend = LocalQuantizedBackend(local_url=f"http://127.0.0.1:{port}/v1/chat/completions")
            resp = backend.generate("سلام")
            self.assertEqual(resp.model_id, "glm-5.2-colibri")
            self.assertIn("پاسخ سریع", resp.text)
        finally:
            srv.shutdown()
            srv.server_close()
