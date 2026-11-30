"""Automated test suite for Veltn Core v10.0.0 Compound AI & Multi-X Speed Engine."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_compound import (
    DeepWebReader,
    MultiAIDebateSynthesizer,
    SandboxCodeVerifier,
    SemanticResponseCache,
    SkillDistiller,
)
from core.veltn_engine import HybridSemanticRanker
from core.veltn_native import VeltnNativeCore
from core.version import VERSION
from ui.server import create_server


class TestVeltnCompoundV10(unittest.TestCase):
    def test_sandbox_execute_observe_fix_loop_repairs_runtime_bug(self) -> None:
        verifier = SandboxCodeVerifier(timeout_sec=3.0)
        buggy = "Here is the code:\n```python\nx = 10 / 0\nprint(x)\n```"

        def _repair(fix_prompt: str) -> str:
            self.assertIn("ZeroDivisionError", fix_prompt)
            return "Fixed code:\n```python\nx = 10 / 2\nprint(x)\n```"

        res = verifier.verify_and_fix_answer("Compute 10 divided by 2", buggy, repair_fn=_repair, max_rounds=2)
        self.assertTrue(res["verified"])
        self.assertTrue(res["repaired"])
        self.assertEqual(res["rounds"], 1)
        self.assertEqual(res["runs"][0]["stdout"].strip(), "5.0")

    def test_parallel_deep_web_reader_and_html_cleaning(self) -> None:
        cards = [
            {"title": "Site 1", "url": "https://example.com/1", "snippet": "short"},
            {"title": "Site 2", "url": "https://example.com/2", "snippet": "short"},
            {"title": "Site 3", "url": "https://example.com/3", "snippet": "short"},
        ]

        def _fake_fetch(url: str) -> str:
            time.sleep(0.05)
            return DeepWebReader._clean_html_to_text(
                f"<html><script>alert(1)</script><body><h1>Article {url}</h1><p>Detailed verified content from {url}.</p></body></html>"
            )

        t0 = time.perf_counter()
        enriched = DeepWebReader.enrich_web_cards_parallel(cards, max_pages=3, fetch_fn=_fake_fetch)
        dt = time.perf_counter() - t0
        # 3 pages sleeping 50ms each run in parallel -> should finish well under 0.14s
        self.assertLess(dt, 0.14)
        for item in enriched:
            self.assertIn("Detailed verified content", item.get("page_excerpt", ""))
            self.assertNotIn("alert(1)", item.get("page_excerpt", ""))

    def test_multi_ai_debate_prompt_and_semantic_cache_sub_ms_hit(self) -> None:
        prompt = MultiAIDebateSynthesizer.build_critique_synthesis_prompt(
            "Explain Raft consensus",
            [{"provider": "Claude", "text": "Leader election..."}, {"provider": "Gemini", "text": "Log replication..."}],
        )
        self.assertIn("Internal Critique", prompt)
        self.assertIn("Claude", prompt)
        self.assertIn("Gemini", prompt)

        core = VeltnNativeCore()
        cache = SemanticResponseCache(similarity_threshold=0.95)
        vec = HybridSemanticRanker._cached_embed("How does Raft leader election work?")
        cache.put("k1", vec, "Raft elects a leader via randomized election timeouts.", "veltn-14b", scope_key="ws:auto")

        t0 = time.perf_counter()
        hit = cache.lookup(vec, core, scope_key="ws:auto")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertIn("Raft elects", hit["text"])
        self.assertLess(dt_ms, 5.0)
        self.assertEqual(cache.stats()["hits"], 1)

    def test_skill_distiller_and_v10_status_endpoint(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_p = Path(__file__).resolve().parents[1] / "deployment_policy.json"
            orch = OmniEdgeOrchestrator(root / "ws", policy_p, root / "m.db", root / "a.jsonl")
            srv = create_server(orch, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                saved = SkillDistiller.maybe_distill(
                    orch.memory,
                    "Write a fast binary search in Python",
                    "```python\ndef bsearch(a, x):\n    lo, hi = 0, len(a)-1\n    while lo <= hi:\n        m = (lo+hi)//2\n        if a[m] == x: return m\n        elif a[m] < x: lo = m+1\n        else: hi = m-1\n    return -1\n```" + " " * 20,
                    quality_score=0.92,
                    code_verified=True,
                    user_id="admin",
                    workspace_id="ws:admin",
                )
                self.assertTrue(saved)

                with urllib.request.urlopen(f"{base}/api/veltn/engine-status", timeout=4) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["version"], VERSION)
                self.assertIn("semantic_response_cache", st)
                self.assertTrue(st["compound_ai"]["sandbox_code_exec"])
                self.assertTrue(st["compound_ai"]["parallel_deep_web_reader"])
            finally:
                srv.shutdown()
                srv.server_close()
                orch.close()


if __name__ == "__main__":
    unittest.main()
