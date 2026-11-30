"""Live HTTP Socket E2E Integration Tests for Veltn-Core v1.0.0 OpenAI v1 Proxy & Flagship Assets."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from core.veltn_context_compressor import VeltnPrefixSafeContextCompressor
from core.veltn_native import VeltnNativeCore
from core.veltn_rtk_compressor import VeltnRTKCompressor
from core.veltn_settings import VeltnGlobalSettings
from ui.routes_v1_proxy import handle_v1_get, handle_v1_options, handle_v1_post


class _DummyRelay:
    def relay_and_merge(self, prompt: str, system_context: str = "", is_offline: bool = False, include_local: bool = True):
        return {"ok": True, "text": f"OK:{prompt[:30]}"}


class TestVeltnLiveHttpOpenAIE2E(unittest.TestCase):
    def test_live_http_cors_models_embeddings_chat_json_and_sse(self) -> None:
        native = VeltnNativeCore()
        with tempfile.TemporaryDirectory() as td:
            settings = VeltnGlobalSettings(data_dir=Path(td))
            rtk = VeltnRTKCompressor(data_dir=Path(td), settings=settings)
            comp = VeltnPrefixSafeContextCompressor(native_core=native, rtk_compressor=rtk)
            orch = SimpleNamespace(
                veltn=SimpleNamespace(native=native, rtk=rtk, context_compressor=comp, relay=_DummyRelay(), semantic_cache=None),
                agent_ecosystem=None,
            )

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_OPTIONS(self):
                    handle_v1_options(self, self.path)

                def do_GET(self):
                    handle_v1_get(self, self.path, orch)

                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0") or "0")
                    body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                    handle_v1_post(self, self.path, body, orch)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. CORS OPTIONS preflight
                req_opt = urllib.request.Request(f"{base}/v1/chat/completions", method="OPTIONS")
                with urllib.request.urlopen(req_opt, timeout=5) as r:
                    self.assertEqual(r.status, 204)
                    self.assertEqual(r.headers.get("Access-Control-Allow-Origin"), "*")

                # 2. GET /v1/models
                with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    data = json.loads(r.read().decode("utf-8"))
                    self.assertIn("veltn-auto", [m["id"] for m in data["data"]])

                # 3. POST /v1/embeddings
                req_emb = urllib.request.Request(
                    f"{base}/v1/embeddings",
                    data=json.dumps({"model": "veltn-embed-v1", "input": "Veltn sovereign AI kernel"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_emb, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    emb = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(len(emb["data"][0]["embedding"]), 128)

                # 4. POST /v1/chat/completions (JSON)
                payload = {
                    "model": "veltn-auto",
                    "messages": [
                        {"role": "system", "content": "You are Veltn."},
                        {"role": "assistant", "content": ("Verbose filler text.\n" * 80) + "IMPORTANT: error=42\n"},
                        {"role": "user", "content": "Explain"},
                    ],
                }
                req_chat = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_chat, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    res = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(res["object"], "chat.completion")
                    self.assertTrue(res["x_veltn"]["applied"])
                    self.assertTrue(res["x_veltn"]["prefix_preserved"])

                # 5. POST /v1/chat/completions (SSE stream=True)
                payload["stream"] = True
                req_sse = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_sse, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
                    body_sse = r.read().decode("utf-8")
                    self.assertIn("chat.completion.chunk", body_sse)
                    self.assertIn("data: [DONE]", body_sse)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_flagship_github_assets_and_ui_proxy_card(self) -> None:
        for rel in ("docs/veltn_architecture_bench.svg", "CONTRIBUTING.md", "SECURITY.md", "README.md"):
            self.assertTrue(Path(rel).is_file(), f"Missing {rel}")
        self.assertIn("veltn_architecture_bench.svg", Path("README.md").read_text(encoding="utf-8"))
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("veltnOpenAiProxyCard", html)
        self.assertIn("veltnProxyBaseUrl", html)


if __name__ == "__main__":
    unittest.main()
