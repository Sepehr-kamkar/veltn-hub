"""Veltn Core v34.0.0 — Unit tests for Universal 38-Model Catalog & Zero-Download Online Cloud Inference."""

from __future__ import annotations

import http.server
import json
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path

from core.veltn_model_catalog import ONLINE_PROVIDERS, UNIVERSAL_MODEL_CATALOG, VeltnOnlineInferenceManager
from core.version import VERSION


class _MockOnlineCloudLLMHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        model = body.get("model", "unknown")
        resp = {"choices": [{"message": {"role": "assistant", "content": f"Online Zero-Download reply from {model}!"}}]}
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestVeltnOnlineModelsV34(unittest.TestCase):
    def test_version_catalog_size_and_providers(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        self.assertGreaterEqual(len(UNIVERSAL_MODEL_CATALOG), 35)
        families = {m["family"] for m in UNIVERSAL_MODEL_CATALOG}
        self.assertTrue({"Qwen", "DeepSeek", "Llama", "Google", "Claude", "OpenAI", "Mistral", "BitNet"}.issubset(families))
        self.assertTrue({"openrouter", "huggingface", "groq", "gemini", "deepseek", "openai", "together", "custom"}.issubset(set(ONLINE_PROVIDERS.keys())))

    def test_zero_download_online_inference_end_to_end(self) -> None:
        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockOnlineCloudLLMHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                mgr = VeltnOnlineInferenceManager(Path(td))
                self.assertFalse(mgr.is_ready())
                mgr.update_config({
                    "enabled": True,
                    "provider": "custom",
                    "base_url": f"http://127.0.0.1:{port}/v1/chat/completions",
                    "model_id": "Qwen/Qwen3-32B",
                    "api_key": "test-key",
                })
                self.assertTrue(mgr.is_ready())
                res = mgr.chat_complete("Hello Veltn!")
                self.assertTrue(res["ok"])
                self.assertIn("Qwen/Qwen3-32B", res["text"])

                # Persistence check
                mgr2 = VeltnOnlineInferenceManager(Path(td))
                self.assertTrue(mgr2.is_ready())
                self.assertEqual(mgr2.get_public_status()["model_id"], "Qwen/Qwen3-32B")
        finally:
            httpd.shutdown()
            httpd.server_close()



    def test_retired_model_404_auto_heals_via_live_models(self) -> None:
        class _HealHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args): return
            def do_GET(self):
                raw = json.dumps({"data": [{"id": "meta-llama/llama-3.3-70b:free"}]}).encode("utf-8")
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                if body.get("model") == "retired/old:free":
                    raw = b'{"error":{"message":"retired"}}'
                    self.send_response(404); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
                    return
                raw = json.dumps({"choices": [{"message": {"content": "Auto-healed reply!"}}]}).encode("utf-8")
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

        httpd = socketserver.TCPServer(("127.0.0.1", 0), _HealHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                mgr = VeltnOnlineInferenceManager(Path(td))
                mgr.update_config({"enabled": True, "provider": "custom", "base_url": f"http://127.0.0.1:{port}/v1/chat/completions", "model_id": "retired/old:free", "api_key": "k"})
                res = mgr.chat_complete("Hi")
                self.assertTrue(res["ok"])
                self.assertEqual(res["model_id"], "meta-llama/llama-3.3-70b:free")
                self.assertEqual(res["auto_healed_from"], "retired/old:free")
                # Config was auto-healed to live model
                self.assertEqual(mgr.get_public_status()["model_id"], "meta-llama/llama-3.3-70b:free")
        finally:
            httpd.shutdown(); httpd.server_close()


if __name__ == "__main__":
    unittest.main()
