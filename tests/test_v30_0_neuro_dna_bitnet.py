"""Veltn Core v30.0.0 — Unit tests for Neuro-DNA Hyperdimensional Computing (32x), Predictive Coding Gate, Sleep Consolidation & BitNet 1.58-Bit Ternary Engine."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from core.veltn_neuro_dna import (
    HV_BYTES,
    VeltnNeuroDNAEngine,
    bind_hypervectors,
    encode_hypervector_1024,
    hamming_similarity,
    ternary_dot_no_mul,
    ternary_quantize_158,
)
from core.version import VERSION


class TestVeltnNeuroDNAv30(unittest.TestCase):
    def test_version_hdc_32x_compression_and_xor_binding(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        self.assertEqual(HV_BYTES, 128)  # 128 bytes vs 4096 bytes float32 = 32x smaller

        hv_a = encode_hypervector_1024("معماری مغز انسان و حافظه تداعی‌گر")
        hv_b = encode_hypervector_1024("DNA symbolic gene compression")
        bound = bind_hypervectors(hv_a, hv_b)
        # Self-inverse XOR unbinding recovers exact original hypervector
        self.assertEqual(bind_hypervectors(bound, hv_b), hv_a)
        self.assertAlmostEqual(hamming_similarity(hv_a, hv_a), 1.0, places=4)
        self.assertLess(abs(hamming_similarity(hv_a, hv_b)), 0.35)

    def test_predictive_coding_gate_and_sleep_consolidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = VeltnNeuroDNAEngine(Path(td), novelty_threshold=0.25)

            r1 = eng.ingest_with_predictive_gate("Veltn uses hyperdimensional binary vectors for 32x RAM reduction.")
            self.assertTrue(r1["stored"])

            # Near-identical redundant input must be gated by Predictive Coding (0 SSD write!)
            r2 = eng.ingest_with_predictive_gate("Veltn uses hyperdimensional binary vectors for 32x RAM reduction.")
            self.assertFalse(r2["stored"])
            self.assertTrue(r2["gated_by_predictive_coding"])

            # Add related episodes and run Hippocampus -> Neocortex Sleep Consolidation
            eng.ingest_with_predictive_gate("Veltn uses hyperdimensional binary vectors with POPCNT speed and low CPU.")
            eng.ingest_with_predictive_gate("Quantum OpenQASM 3.0 Bell State circuit simulation.")
            cons = eng.consolidate_sleep_cycle(cluster_similarity=0.15)
            self.assertTrue(cons["ok"])
            self.assertGreaterEqual(cons["consolidated_clusters"], 1)

            hits = eng.recall_sparse("hyperdimensional binary vectors RAM", top_k=2)
            self.assertTrue(hits)

    def test_bitnet_158_ternary_quantization_and_zero_mul_dot(self) -> None:
        weights = [math.sin(i * 0.2) for i in range(128)]
        acts = [w + 0.15 * math.cos(i * 0.1) for i, w in enumerate(weights)]
        packed, scale = ternary_quantize_158(weights)
        # 128 weights packed into 32 bytes (vs 512 bytes float32 = 16x compression)
        self.assertEqual(len(packed), 32)
        approx = ternary_dot_no_mul(packed, scale, acts)
        exact = sum(w * a for w, a in zip(weights, acts))
        # Ternary zero-multiply dot product preserves sign and correlation
        self.assertEqual(approx >= 0, exact >= 0)


if __name__ == "__main__":
    unittest.main()
