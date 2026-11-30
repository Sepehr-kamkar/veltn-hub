"""Veltn Core v31.0.0 — Rigorous tests for HippoRAG 2 Multi-Hop PPR, TurboQuant 3-Bit Compression, Titans Test-Time Surprise Memory & MTP Speculative Decoding."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from core.inference_daemon import LocalInferenceDaemon
from core.veltn_engine import HybridSemanticRanker
from core.veltn_hipporag import VeltnHippoGraphRAG
from core.veltn_knowledge import VeltnKnowledgeBase
from core.veltn_native import VeltnNativeCore
from core.veltn_turboquant import VeltnTitansSurpriseMemory, VeltnTurboQuant
from core.version import VERSION


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class TestVeltnFrontierV31(unittest.TestCase):
    def test_version_and_hipporag2_true_multihop_ppr_bridge(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            graph = VeltnHippoGraphRAG(d / "hippo.db")
            # Doc A links "Project Apollo" -> "Titan Engine"
            graph.index_document_chunks("doc_a", "apollo_spec.txt", [(0, "Project Apollo is powered by Titan Engine.")])
            # Doc B links "Titan Engine" -> "Liquid Methane" (ZERO mention of Project Apollo!)
            graph.index_document_chunks("doc_b", "engine_fuel.txt", [(0, "Titan Engine burns ultra-cold Liquid Methane propellant.")])
            # Unrelated Doc C
            graph.index_document_chunks("doc_c", "cooking.txt", [(0, "Saffron rice recipe uses butter and warm water.")])

            # Multi-hop query mentioning ONLY Project Apollo must traverse bridge "Titan Engine" to retrieve engine_fuel.txt!
            hits = graph.search_multihop("Project Apollo propellant details", top_k=3)
            filenames = [h["filename"] for h in hits]
            self.assertIn("apollo_spec.txt", filenames)
            self.assertIn("engine_fuel.txt", filenames)
            self.assertNotEqual(filenames[0], "cooking.txt")

            # Integrated inside VeltnKnowledgeBase
            native = VeltnNativeCore()
            kb = VeltnKnowledgeBase(d, HybridSemanticRanker._cached_embed)
            kb.ingest_bytes("apollo_spec.txt", b"Project Apollo is powered by Titan Engine.")
            kb.ingest_bytes("engine_fuel.txt", b"Titan Engine burns ultra-cold Liquid Methane propellant.")
            kb_hits = kb.search("Project Apollo", native, top_k=3)
            self.assertIn("engine_fuel.txt", [h["filename"] for h in kb_hits])

    def test_turboquant_3bit_orthogonal_compression_fidelity(self) -> None:
        vec = [math.sin(i * 0.27) + 0.5 * math.cos(i * 0.11) for i in range(128)]
        blob = VeltnTurboQuant.compress_3bit(vec)
        # 128 * 4 bytes = 512 bytes float32 -> 48 bytes at 3-bit = 10.67x compression!
        self.assertEqual(len(blob["packed"]), 48)
        self.assertGreaterEqual(blob["compression_ratio"], 10.0)

        restored = VeltnTurboQuant.decompress_3bit(blob)
        fidelity = _cosine(vec, restored)
        self.assertGreater(fidelity, 0.94, f"Expected >0.94 cosine fidelity, got {fidelity}")

    def test_titans_test_time_surprise_memory(self) -> None:
        titans = VeltnTitansSurpriseMemory(dim=32, lr=0.45, momentum=0.5, decay=0.01)
        k = [math.sin(i * 0.3) for i in range(32)]
        v = [math.cos(i * 0.2) for i in range(32)]

        # Initial exposure has high surprise and triggers test-time memorization
        u1 = titans.memorize_at_test_time(k, v)
        self.assertTrue(u1["updated"])
        s1 = u1["surprise"]

        # Repeated test-time updates drive surprise down and improve recall cosine
        for _ in range(5):
            titans.memorize_at_test_time(k, v)
        u_last = titans.memorize_at_test_time(k, v)
        self.assertLess(u_last["surprise"], s1)
        recalled = titans.recall(k)
        self.assertGreater(_cosine(recalled, v), 0.85)

    def test_mtp_speculative_decoding_auto_flag(self) -> None:
        # Single-user Qwen3 -> enables --spec-type draft-mtp automatically
        a1 = LocalInferenceDaemon.build_server_args("veltn-engine", 8080, "Qwen3-14B-Q4_K_M.gguf", kv_slots=1)
        self.assertIn("--spec-type", a1)
        self.assertIn("draft-mtp", a1)

        # Batched serving (kv_slots=4) -> auto-disables MTP to avoid batched slowdown
        a2 = LocalInferenceDaemon.build_server_args("veltn-engine", 8080, "Qwen3-14B-Q4_K_M.gguf", kv_slots=4)
        self.assertNotIn("--spec-type", a2)


if __name__ == "__main__":
    unittest.main()
