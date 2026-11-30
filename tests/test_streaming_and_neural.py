"""Tests for SSE streaming chat, Ollama neural embeddings, offline Piper TTS & Ollama Vision."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.multimodal import MultimodalEngine
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from memory.vector_index import embed_text
from ui.server import create_server


class _StreamLocalStub:
    model_id = "gemma3:4b"

    def stream_generate(self, prompt: str, context: str = ""):
        yield "سلام! "
        yield "همه چیز آماده است."


class TestStreamingAndNeural(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_sse_streaming_query_endpoint(self) -> None:
        orch = OmniEdgeOrchestrator(
            self.base, self.policy_path, self.base / "mem.db", self.base / "audit.jsonl"
        )
        orch.router._local = _StreamLocalStub()  # noqa: SLF001
        orch.auth.create_user("user1", "UserPass#2026", role="user")
        token, _ = orch.auth.login("user1", "UserPass#2026")
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/query/stream",
                data=json.dumps({"prompt": "سلام خوبی؟", "is_offline": True}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                body = resp.read().decode("utf-8")
                self.assertIn("event: meta", body)
                self.assertIn("event: delta", body)
                self.assertIn("event: done", body)
        finally:
            server.shutdown()
            server.server_close()
            orch.close()

    def test_ollama_neural_embeddings_and_fallback(self) -> None:
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({"embedding": [3.0, 4.0]}).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        with patch("urllib.request.urlopen", return_value=mock_resp):
            vec = embed_text("hello", embed_url="http://127.0.0.1:11434/api/embeddings")
            self.assertEqual(vec, [0.6, 0.8])

        fallback_vec = embed_text("hello", dims=64, embed_url="")
        self.assertEqual(len(fallback_vec), 64)

    def test_offline_ollama_vision_and_piper_tts_fallback(self) -> None:
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({"response": "A blue circle diagram."}).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        engine = MultimodalEngine()
        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = engine.analyze_media(
                b"fake-png-bytes",
                "image/png",
                "Describe image",
                allow_cloud=False,
                local_vision_url="http://127.0.0.1:11434/api/generate",
            )
            self.assertEqual(res.backend, "local_ollama_vision")
            self.assertIn("blue circle", res.summary)

        tts = MultimodalEngine.speak_text_offline("Hello", model_path="")
        self.assertTrue(tts.ok)
        self.assertEqual(tts.mime_type, "audio/wav")


if __name__ == "__main__":
    unittest.main(verbosity=2)
