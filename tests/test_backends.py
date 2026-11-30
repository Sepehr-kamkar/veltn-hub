"""Tests for real CloudGeminiBackend and LocalQuantizedBackend adapters."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.backends import BackendUnavailableError, CloudGeminiBackend, LocalQuantizedBackend, ModelResponse
from core.policy import DeploymentPolicy
from core.router import HybridRouter, RoutingRequest
from firewall.supervisor import IndependentSupervisor


class _WorkingLocalStub:
    model_id = "gemma3:4b"

    def generate(self, prompt: str, context: str = "") -> ModelResponse:
        return ModelResponse(backend="local_quantized", model_id=self.model_id, text="Local OK", tokens_used=0, cost_usd=0.0)


class TestLiveBackends(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(
            workspace_root=str(self.base),
            allow_network=True,
            allowed_domains=("generativelanguage.googleapis.com",),
        )
        self.sup = IndependentSupervisor(self.policy, self.base / "audit.jsonl")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_cloud_gemini_parses_real_rest_response(self) -> None:
        fake_payload = {
            "candidates": [{"content": {"parts": [{"text": "Verified Gemini output"}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 50, "totalTokenCount": 150},
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(fake_payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        backend = CloudGeminiBackend(api_key="dummy-test-key", model="gemini-2.5-flash")
        with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
            res = backend.generate("Explain edge routing", context="Memory line 1")
            self.assertEqual(res.backend, "cloud_gemini")
            self.assertEqual(res.text, "Verified Gemini output")
            self.assertEqual(res.tokens_used, 150)
            self.assertGreater(res.cost_usd, 0.0)
            called_req = mock_open.call_args[0][0]
            self.assertIn("generativelanguage.googleapis.com", called_req.full_url)

    def test_router_falls_back_when_api_key_missing(self) -> None:
        router = HybridRouter(
            self.sup,
            cloud_backend=CloudGeminiBackend(api_key=""),
            local_backend=_WorkingLocalStub(),
        )
        decision, resp = router.execute(RoutingRequest(prompt="Design architecture", complexity="high"))
        self.assertEqual(decision.target_backend, "local_quantized")
        self.assertTrue(decision.fallback_used)
        self.assertEqual(resp.backend, "local_quantized")

    def test_local_http_ollama_adapter_and_localhost_guard(self) -> None:
        remote_local = LocalQuantizedBackend(local_url="http://192.168.1.50:11434/api/generate")
        with self.assertRaises(BackendUnavailableError):
            remote_local.generate("hello")

        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({"response": "Local Qwen 3B answer"}).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        local = LocalQuantizedBackend(local_url="http://127.0.0.1:11434/api/generate")
        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = local.generate("hello")
            self.assertEqual(res.backend, "local_quantized")
            self.assertEqual(res.text, "Local Qwen 3B answer")

    def test_local_cli_subprocess_adapter(self) -> None:
        local = LocalQuantizedBackend(local_bin="llama-cli", model_path="/models/qwen.gguf")
        fake_proc = MagicMock(returncode=0, stdout="Local llama-cli output\n", stderr="")
        with patch("shutil.which", return_value="/usr/local/bin/llama-cli"), patch(
            "subprocess.run", return_value=fake_proc
        ):
            res = local.generate("hello")
            self.assertEqual(res.text, "Local llama-cli output")


if __name__ == "__main__":
    unittest.main(verbosity=2)
