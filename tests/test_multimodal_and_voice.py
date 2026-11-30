"""Tests for multilingual script detection, multimodal audio/video analysis & generation, and voice UI."""

from __future__ import annotations

import base64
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

from core.backends import CloudGeminiBackend
from core.multilingual import detect_language
from core.multimodal import MultimodalEngine
from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from ui.server import create_server


class TestMultimodalAndVoice(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(
            workspace_root=str(self.base),
            allow_network=True,
            allowed_domains=("generativelanguage.googleapis.com",),
        )
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_multilingual_script_detection(self) -> None:
        self.assertEqual(detect_language("سلام، سیستم را بررسی کن").code, "fa")
        self.assertEqual(detect_language("Hello world").code, "en")
        self.assertEqual(detect_language("Привет мир").code, "ru")
        self.assertEqual(detect_language("你好世界").code, "zh")
        self.assertEqual(detect_language("こんにちは").code, "ja")

    def test_gemini_multimodal_audio_video_payload(self) -> None:
        fake_payload = {
            "candidates": [{"content": {"parts": [{"text": "Audio contains 440Hz tone."}]}}],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12, "totalTokenCount": 62},
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(fake_payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        backend = CloudGeminiBackend(api_key="dummy-key")
        wav_gen = MultimodalEngine.generate_audio_wav(duration_seconds=0.3, frequency_hz=440.0)
        self.assertTrue(wav_gen.ok)
        raw_wav = base64.b64decode(wav_gen.base64_data)
        self.assertTrue(raw_wav.startswith(b"RIFF"))

        engine = MultimodalEngine(cloud_backend=backend)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = engine.analyze_media(raw_wav, "audio/wav", "Describe this audio", allow_cloud=True)
            self.assertTrue(res.ok)
            self.assertEqual(res.backend, "cloud_gemini")
            self.assertIn("440Hz", res.summary)

    def test_ui_multimodal_endpoints(self) -> None:
        orch = OmniEdgeOrchestrator(
            ROOT_DIR,
            self.policy_path,
            self.base / "memory.db",
            self.base / "audit.jsonl",
        )
        orch.auth.create_user("user1", "UserPass#2026", role="user")
        token, _ = orch.auth.login("user1", "UserPass#2026")
        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            gen_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/multimodal/generate",
                data=json.dumps({"media_type": "audio", "duration_seconds": 0.4, "frequency_hz": 520}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
                method="POST",
            )
            with urllib.request.urlopen(gen_req, timeout=5) as resp:
                gen_data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(gen_data["ok"])
                self.assertEqual(gen_data["mime_type"], "audio/wav")

            an_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/multimodal/analyze",
                data=json.dumps(
                    {
                        "base64_data": gen_data["base64_data"],
                        "mime_type": "audio/wav",
                        "prompt": "تحلیل صدا",
                        "is_offline": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
                method="POST",
            )
            with urllib.request.urlopen(an_req, timeout=5) as an_resp:
                an_data = json.loads(an_resp.read().decode("utf-8"))
                self.assertTrue(an_data["ok"])
                self.assertEqual(an_data["mime_type"], "audio/wav")
        finally:
            server.shutdown()
            server.server_close()
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
