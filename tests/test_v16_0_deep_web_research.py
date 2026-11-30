"""Automated test suite for Veltn Core v16.0.0 Site-Scoped Deep Web Research & Resilient Reader."""

from __future__ import annotations

import unittest

from core.veltn_web_research import VeltnDeepWebResearch, parse_search_intent
from core.version import VERSION


class TestVeltnDeepWebResearchV16(unittest.TestCase):
    def test_version_and_site_scoped_persian_english_intent_parsing(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)

        # Persian alias ("آمازون کانادا")
        p1 = parse_search_intent("سرچ کن کفش زنانه چرمی سایز 6.5 در آمازون کانادا و جواب بده")
        self.assertEqual(p1["target_site"], "amazon.ca")
        self.assertTrue(p1["scoped_query"].startswith("site:amazon.ca "))

        # Explicit domain in Persian ("در سایت digikala.com")
        p2 = parse_search_intent("قیمت گوشی در سایت digikala.com پیدا کن")
        self.assertEqual(p2["target_site"], "digikala.com")
        self.assertTrue(p2["scoped_query"].startswith("site:digikala.com "))

        # Direct URL pasted by user
        p3 = parse_search_intent("بررسی کن https://github.com/ggml-org/llama.cpp")
        self.assertEqual(p3["direct_urls"], ["https://github.com/ggml-org/llama.cpp"])

    def test_research_pipeline_reads_direct_url_and_updates_memory(self) -> None:
        stored: list[dict] = []

        class _FakeMem:
            def add(self, **kwargs):
                stored.append(kwargs)

        res = VeltnDeepWebResearch.research(
            "بررسی کن https://example.com/product-123",
            max_results=3,
            deep_read_pages=1,
            memory_engine=_FakeMem(),
            page_reader_fn=lambda url: f"Extracted full verified product details from {url}: Leather Wide 6.5 CAD $89.",
        )
        self.assertGreaterEqual(len(res["cards"]), 1)
        self.assertIn("CAD $89", res["cards"][0]["page_excerpt"])
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["tier"], "episodic")


if __name__ == "__main__":
    unittest.main()
