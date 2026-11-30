"""End-to-End Product Integration Tests for Gated VKModel (v1.0.8 Section 3).

Starts the real Veltn HTTP server and verifies:
  1. Chat completion served by VKModel on a tiny GGUF via /v1/chat/completions (JSON + SSE streaming)
  2. Explicit user override (/api/veltn/vk/override: "vk" <-> "llama.cpp" <-> "auto")
  3. 1-token cancellation during VK generation
  4. Automatic mid-request fallback to llama.cpp when VK fails mid-request
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_vk_engine import get_vk_lib
from core.vk_runtime_bridge import VKRuntimeBridge
from tests.test_v1_6_vk_real_model_runtime import _write_full_gguf_v3
from ui.server import create_server


class TestV18VKProductE2E(unittest.TestCase):
    def test_vk_chat_completion_streaming_override_cancel_and_midrequest_fallback(self) -> None:
        vk = get_vk_lib()
        if not vk.available:
            self.skipTest("No C compiler available")

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            gp = data_dir / "tiny_qwen2.gguf"
            _write_full_gguf_v3(
                gp, arch="qwen2", n_layer=2, n_head=4, n_kv_head=2,
                n_embd=64, n_ff=128, vocab=64, weight_type=8, tied_output=True, with_qkv_bias=True,
            )

            bridge = VKRuntimeBridge.get_global()
            bridge.unload_model()
            bridge.load_model("tiny-qwen2-vk", gp)
            try:
                with mock.patch.dict(os.environ, {"VELTN_DATA_DIR": str(data_dir)}):
                    orch = OmniEdgeOrchestrator(data_dir, Path("deployment_policy.json"), data_dir / "mem.db", data_dir / "audit.jsonl")
                    srv = create_server(orch, host="127.0.0.1", port=0)
                    port = srv.server_address[1]
                    base = f"http://127.0.0.1:{port}"
                    th = threading.Thread(target=srv.serve_forever, daemon=True)
                    th.start()
                    try:
                        # 1. Explicit override to VK via /api/veltn/vk/override
                        req_ov = urllib.request.Request(
                            f"{base}/api/veltn/vk/override",
                            data=json.dumps({"mode": "vk"}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_ov, timeout=8) as r:
                            ov = json.loads(r.read().decode("utf-8"))
                            self.assertTrue(ov["ok"])
                            self.assertEqual(ov["chosen_backend"], "vk")

                        # 2. Non-streaming /v1/chat/completions served by VKModel
                        req_c = urllib.request.Request(
                            f"{base}/v1/chat/completions",
                            data=json.dumps({
                                "model": "tiny-qwen2-vk",
                                "messages": [{"role": "user", "content": "Hello"}],
                                "max_tokens": 5,
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_c, timeout=8) as r:
                            comp = json.loads(r.read().decode("utf-8"))
                            self.assertEqual(comp["backend"], "vk")
                            self.assertFalse(comp["fallback_used"])
                            self.assertGreater(comp["usage"]["completion_tokens"], 0)

                        # 3. Streaming SSE /v1/chat/completions served by VKModel
                        req_s = urllib.request.Request(
                            f"{base}/v1/chat/completions",
                            data=json.dumps({
                                "model": "tiny-qwen2-vk",
                                "messages": [{"role": "user", "content": "Hello"}],
                                "max_tokens": 4,
                                "stream": True,
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_s, timeout=8) as r:
                            sse_txt = r.read().decode("utf-8")
                            self.assertIn("data: [DONE]", sse_txt)

                        # 4. 1-token cancellation
                        ev = threading.Event()
                        ev.set()
                        res_c = bridge.chat_completion(
                            [{"role": "user", "content": "Hi"}],
                            model_id="tiny-qwen2-vk",
                            max_tokens=10,
                            cancel_event=ev,
                        )
                        self.assertTrue(res_c["vk_metrics"]["cancelled"])
                        self.assertEqual(res_c["usage"]["completion_tokens"], 0)

                        # 5. Mid-request fallback to llama.cpp when VK raises an error
                        with mock.patch.object(bridge._models["tiny-qwen2-vk"], "generate", side_effect=RuntimeError("simulated VK fault")):
                            req_fb = urllib.request.Request(
                                f"{base}/v1/chat/completions",
                                data=json.dumps({
                                    "model": "tiny-qwen2-vk",
                                    "messages": [{"role": "user", "content": "Hello"}],
                                    "max_tokens": 4,
                                }).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with urllib.request.urlopen(req_fb, timeout=8) as r:
                                fb = json.loads(r.read().decode("utf-8"))
                                self.assertTrue(fb["fallback_used"])
                                self.assertEqual(fb["backend"], "llama.cpp")
                                self.assertIn("simulated VK fault", fb.get("vk_fallback_reason", ""))
                    finally:
                        srv.shutdown()
                        srv.server_close()
            finally:
                bridge.set_override("auto")
                bridge.unload_model()


if __name__ == "__main__":
    unittest.main()
