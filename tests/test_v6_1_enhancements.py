"""Automated test suite for Veltn Edge v6.1.0 enhancements (cache_prompt, live PagedKV, persistent vector cache, cross-platform runtime catalog, UI badge, self-refinement)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.backends import ModelResponse
from core.first_launch_setup import RUNTIME_CATALOG, select_runtime_for_platform
from core.orchestrator import OmniEdgeOrchestrator
from core.router import RoutingDecision
from core.veltn_engine import HybridSemanticRanker
from core.version import VERSION


class TestVeltnV61Enhancements(unittest.TestCase):
    def test_version_and_cross_platform_runtime_catalog(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        self.assertIn("llama_cpp_macos_arm64", RUNTIME_CATALOG)
        self.assertIn("llama_cpp_linux_vulkan", RUNTIME_CATALOG)
        self.assertIn("llama_cpp_linux_cpu", RUNTIME_CATALOG)
        self.assertEqual(select_runtime_for_platform("darwin", "arm64", True).runtime_id, "llama_cpp_macos_arm64")
        self.assertEqual(select_runtime_for_platform("linux", "x86_64", True).runtime_id, "llama_cpp_linux_vulkan")
        self.assertEqual(select_runtime_for_platform("linux", "x86_64", False).runtime_id, "llama_cpp_linux_cpu")
        self.assertEqual(select_runtime_for_platform("windows", "x86_64", True).runtime_id, "llama_cpp_win_cuda")

    def test_persistent_vector_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_file = Path(td) / "veltn_embed_cache.bin"
            HybridSemanticRanker._EMBED_CACHE.clear()
            vec = HybridSemanticRanker._cached_embed("veltn sovereign persistence test")
            HybridSemanticRanker.save_cache(cache_file)
            self.assertTrue(cache_file.is_file())

            HybridSemanticRanker._EMBED_CACHE.clear()
            loaded = HybridSemanticRanker.load_cache(cache_file)
            self.assertGreaterEqual(loaded, 1)
            vec2 = HybridSemanticRanker._EMBED_CACHE.get("veltn sovereign persistence test")
            self.assertIsNotNone(vec2)
            assert vec2 is not None
            self.assertAlmostEqual(vec[0], vec2[0], places=5)

    def test_live_paged_kv_allocation_and_self_refinement_in_deep_route(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_p = Path(__file__).resolve().parents[1] / "deployment_policy.json"
            orch = OmniEdgeOrchestrator(root / "ws", policy_p, root / "m.db", root / "a.jsonl")
            try:
                # Stub stream_query to return an incomplete/short answer on deep route, and router.execute to refine it
                fake_dec = RoutingDecision(target_backend="local", requested_model="veltn-local", fallback_used=False, reason="test")
                with patch.object(orch, "stream_query", return_value=(fake_dec, type("L", (), {"__dict__": {}, "code": "en"})(), iter(["short"]))):
                    with patch.object(orch, "verify_and_repair_code_answer", side_effect=lambda p, t, is_offline=False: (t, False)):
                        with patch.object(
                            orch.router,
                            "execute",
                            return_value=(fake_dec, ModelResponse(backend="local", model_id="veltn-local", text="Refined comprehensive architectural answer with complete details and verified implementation.", tokens_used=12, cost_usd=0.0)),
                        ):
                            res = orch.veltn.execute_unified(
                                prompt="Analyze and optimize the distributed cache architecture in detail",
                                user_id="u1",
                                workspace_id="w1",
                                conversation_id="conv_live_kv",
                                requested_mode="deep",
                                is_offline=True,
                            )
                self.assertTrue(res["ok"])
                self.assertTrue(res["self_refined"])
                self.assertIn("Refined comprehensive", res["text"])
                self.assertGreater(orch.veltn.paged_kv.stats()["used_blocks"], 0)
            finally:
                orch.close()

    def test_backends_cache_prompt_and_ui_native_badge_present(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        backends_txt = (repo / "core" / "backends.py").read_text(encoding="utf-8")
        ui_txt = (repo / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('"cache_prompt": True', backends_txt)
        self.assertIn('id="veltnEngineBadge"', ui_txt)
        self.assertIn('/api/veltn/engine-status', ui_txt)


if __name__ == "__main__":
    unittest.main()
