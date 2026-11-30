"""Verification suite for v1.0.0 architectural hardening, extended voice listening, chat stop, and centralized self-repair."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.backends import BackendUnavailableError
from core.contracts import RoutingDecision as ContractRoutingDecision, RoutingReason
from core.policy import DeploymentPolicy
from core.router import HybridRouter, RoutingDecision as RouterRoutingDecision, RoutingRequest
from core.veltn_long_term_memory import VeltnLongTermMemory
from core.veltn_memory_facade import MemoryFacade
from core.veltn_model_catalog import ONLINE_PROVIDERS, load_online_providers
from core.veltn_settings import DEFAULT_SETTINGS, VeltnGlobalSettings
from core.veltn_voice_pipeline import VADConfig
from core.version import VERSION
from engine.source_repair import apply_verified_edit, stage_edit
from firewall.supervisor import IndependentSupervisor
from scripts.check_version_drift import find_version_drift


class _UnavailableBackend:
    model_id = "missing-test-model"

    def generate(self, prompt: str, context: str = ""):
        raise BackendUnavailableError("Test backend intentionally offline")


class TestVeltnV41ArchitectureAndVoiceRepair(unittest.TestCase):
    def test_router_truthfulness_and_canonical_contract(self) -> None:
        self.assertIs(RouterRoutingDecision, ContractRoutingDecision)
        with tempfile.TemporaryDirectory() as td:
            sup = IndependentSupervisor(DeploymentPolicy(workspace_root=str(td), allow_network=False), audit_log_path=Path(td) / "audit.log")
            router = HybridRouter(
                supervisor=sup,
                local_backend=_UnavailableBackend(),
                cloud_backend=_UnavailableBackend(),
            )
            decision = router.decide(RoutingRequest(prompt="hello", is_offline=True))
            self.assertEqual(decision.target_backend, "local_quantized")
            self.assertEqual(decision.reason_code, RoutingReason.OFFLINE_OR_POLICY)
            self.assertTrue(len(decision.request_id) >= 8)
            with self.assertRaises(BackendUnavailableError):
                router.execute(RoutingRequest(prompt="hello", is_offline=True))

    def test_zero_version_drift_across_core(self) -> None:
        drifts = find_version_drift()
        self.assertEqual(drifts, [], f"Unexpected version drift in core/*.py: {drifts}")

    def test_json_provider_catalog_and_config_version(self) -> None:
        self.assertEqual(DEFAULT_SETTINGS.get("config_version"), VERSION)
        loaded = load_online_providers()
        self.assertIn("openrouter", loaded)
        self.assertIn("gemini", loaded)
        self.assertEqual(ONLINE_PROVIDERS.get("openrouter", {}).get("default_model"), loaded["openrouter"]["default_model"])

    def test_memory_facade_three_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ltm = VeltnLongTermMemory(data_dir=Path(td))
            facade = MemoryFacade(long_term_memory=ltm)
            res = facade.remember(
                user_id="tester",
                conversation_id="c1",
                user_text="My name is Reza and I work on Veltn Core.",
                assistant_text="Nice to meet you, Reza!",
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["tiers_written"]["long_term"])
            recalled = facade.recall("Who am I?", user_id="tester", conversation_id="c1")
            self.assertIn("Reza", recalled["long_term"])
            self.assertTrue(facade.stats()["long_term_connected"])

    def test_source_repair_flexible_json_indentation_and_policy_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mod = root / "sample.py"
            mod.write_text("def greet():\n    return 'old'\n", encoding="utf-8")

            # Markdown-fenced JSON with alias keys (path/search/replace) and shifted indentation
            raw_llm = "```json\n{\"path\": \"sample.py\", \"search\": \"return 'old'\", \"replace\": \"return 'new'\"}\n```"
            name, patch, candidate = stage_edit(root, {"sample.py": mod.read_text(encoding="utf-8")}, raw_llm)
            self.assertEqual(name, "sample.py")
            self.assertIn("return 'new'", candidate)
            self.assertIn(b"-    return 'old'", patch)

            # Centralized apply_verified_edit succeeds and writes .bak
            res_ok = apply_verified_edit(root, name, candidate, actor_username="admin")
            self.assertTrue(res_ok["ok"])
            self.assertTrue((root / "sample.py.bak").is_file())
            self.assertIn("return 'new'", mod.read_text(encoding="utf-8"))

            # Automatic rollback on syntax error
            res_bad = apply_verified_edit(root, "sample.py", "def broken(:\n    pass\n", actor_username="admin")
            self.assertFalse(res_bad["ok"])
            self.assertTrue(res_bad.get("rolled_back"))
            self.assertIn("return 'new'", mod.read_text(encoding="utf-8"))

            # Policy gate denies when allow_self_edit is False
            gs = VeltnGlobalSettings(root / ".veltn_data")
            gs.update({"allow_auto_self_upgrade": False}, actor="admin")
            res_denied = apply_verified_edit(root, "sample.py", "def greet():\n    return 'x'\n", actor_username="admin", settings=gs)
            self.assertFalse(res_denied["ok"])
            self.assertIn("allow_auto_self_upgrade", res_denied["error"])

    def test_voice_extended_listening_barge_in_and_chat_stop_ui(self) -> None:
        cfg = VADConfig()
        self.assertGreaterEqual(cfg.end_silence_ms, 1800)
        html = Path("ui/index.html").read_text(encoding="utf-8")
        for token in (
            "veltnVoicePatienceSelect",
            "getVoiceSilencePatienceMs",
            "startAcousticBargeInMonitor",
            "stopQueryBtn",
            "stopActiveGeneration",
            "activeChatAbortController",
        ):
            self.assertIn(token, html)

    def test_unrestricted_web_search_and_site_scanner(self) -> None:
        import gzip
        from unittest.mock import patch
        from core.veltn_web_research import VeltnDeepWebResearch, _extract_structured_page, parse_search_intent
        from gateway.web_research import WebSearchResult

        # 1. Bare domain + Persian scan/summarize prompt promoted to direct URL
        intent = parse_search_intent("سایت example.com/news را اسکن کن و خلاصه کن")
        self.assertEqual(intent["target_site"], "example.com")
        self.assertIn("https://example.com/news", intent["direct_urls"])

        # 2. Gzip decompression + structured title/meta/headings extraction
        sample_html = (
            "<html><head><title>Veltn News</title>"
            "<meta name='description' content='Latest AI breakthroughs'>"
            "</head><body><h1>Main Headline</h1><p>" + ("Important article body content. " * 12) + "</p></body></html>"
        )
        gz = gzip.compress(sample_html.encode("utf-8"))
        decoded = VeltnDeepWebResearch._decode_response_bytes(gz, "gzip")
        parsed = _extract_structured_page(decoded, max_chars=2000)
        self.assertEqual(parsed["title"], "Veltn News")
        self.assertEqual(parsed["description"], "Latest AI breakthroughs")
        self.assertIn("Main Headline", parsed["headings"])
        self.assertIn("Important article body content.", parsed["content"])

        # 3. Bing RSS XML parser + WebSearchResult fallback handling
        fake_rss = (
            "<?xml version='1.0' encoding='utf-8'?><rss><channel>"
            "<item><title>AI Update</title><link>https://example.org/ai</link>"
            "<description>Fresh summary from Bing RSS.</description></item>"
            "</channel></rss>"
        )
        with patch.object(VeltnDeepWebResearch, "_http_get", return_value=(200, fake_rss)):
            rss_hits = VeltnDeepWebResearch._search_bing_rss("AI update", max_results=3)
            self.assertEqual(len(rss_hits), 1)
            self.assertEqual(rss_hits[0]["url"], "https://example.org/ai")

        fake_fallback = lambda q: WebSearchResult(ok=True, query=q, source_url="https://en.wikipedia.org/wiki/AI", summary="AI overview")
        with (
            patch.object(VeltnDeepWebResearch, "_search_bing_rss", return_value=[]),
            patch.object(VeltnDeepWebResearch, "_search_ddg_html", return_value=[]),
            patch.object(VeltnDeepWebResearch, "_search_wikipedia", return_value=[]),
            patch.object(VeltnDeepWebResearch, "_search_google_news_rss", return_value=[]),
            patch.object(VeltnDeepWebResearch, "read_page_resilient", return_value="Full scanned page content for summary."),
        ):
            out = VeltnDeepWebResearch.research(
                "سایت example.com را بخوان و خلاصه کن",
                max_results=4,
                deep_read_pages=2,
                fallback_research_fn=fake_fallback,
            )
            urls = [c["url"] for c in out["cards"]]
            self.assertIn("https://example.com", urls)
            self.assertIn("https://en.wikipedia.org/wiki/AI", urls)
            self.assertEqual(out["cards"][0].get("page_excerpt"), "Full scanned page content for summary.")


if __name__ == "__main__":
    unittest.main()
