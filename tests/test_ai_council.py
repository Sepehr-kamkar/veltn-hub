"""Tests for Multi-Provider AI Council parallel querying and sandbox code selection."""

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

from core.ai_council import AICouncil
from core.policy import DeploymentPolicy
from firewall.hallucination_shield import HallucinationShield
from firewall.supervisor import IndependentSupervisor, PromptFirewall
from sandbox.executor import SandboxExecutor


class TestAICouncil(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(
            workspace_root=str(self.base),
            allow_network=True,
            allowed_domains=(
                "generativelanguage.googleapis.com",
                "api.openai.com",
                "api.anthropic.com",
                "api.groq.com",
                "openrouter.ai",
                "api.deepseek.com",
            ),
        )
        self.sup = IndependentSupervisor(self.policy, self.base / "audit.jsonl")
        self.fw = PromptFirewall()
        self.shield = HallucinationShield()
        self.sbx = SandboxExecutor(self.sup, self.fw)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_council_queries_multiple_agents_and_picks_sandbox_verified_code(self) -> None:
        def broken_coder(role: str, prompt: str) -> str:
            return "```python\nraise RuntimeError('buggy code')\n```"

        def working_coder(role: str, prompt: str) -> str:
            return "```python\nprint(sum(range(1, 6)))\n```"

        council = AICouncil(
            self.sup,
            self.shield,
            self.sbx,
            custom_callers={"openai": broken_coder, "anthropic": working_coder, "gemini": broken_coder},
        )
        verdict = council.ask_council(
            "Write Python code to sum 1..5",
            provider_ids=["openai", "anthropic", "gemini"],
            verify_code=True,
        )
        self.assertEqual(verdict.best_provider, "anthropic")
        self.assertEqual(len(verdict.opinions), 3)
        winning = next(o for o in verdict.opinions if o.provider_id == "anthropic")
        self.assertTrue(winning.code_verified)

    def test_lists_all_7_providers_with_official_sources(self) -> None:
        council = AICouncil(self.sup, self.shield, self.sbx)
        providers = council.list_providers()
        self.assertEqual(len(providers), 7)
        for p in providers:
            self.assertTrue(p["source_url"].startswith("https://"))

    def test_openai_and_anthropic_protocols_parse_responses(self) -> None:
        council = AICouncil(self.sup, self.shield, self.sbx)
        mock_openai = MagicMock()
        mock_openai.read.return_value = json.dumps(
            {"choices": [{"message": {"content": "OpenAI verified reply"}}]}
        ).encode("utf-8")
        mock_openai.__enter__.return_value = mock_openai

        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-test"}), patch(
            "urllib.request.urlopen", return_value=mock_openai
        ):
            verdict = council.ask_council("Say hello", provider_ids=["openai"], verify_code=False)
            self.assertEqual(verdict.best_provider, "openai")
            self.assertEqual(verdict.best_response, "OpenAI verified reply")


if __name__ == "__main__":
    unittest.main(verbosity=2)
