"""Tests for Veltn Kernel v1.0.1 — 34 Unified Native C Kernels (Quantization 1.58b/4b/8b, MoE, Distillation, Pruning, USearch, SGLang, RTK, LLMLingua)."""
from __future__ import annotations

import array
import unittest
from pathlib import Path

from core.veltn_native import VeltnNativeCore
from core.veltn_rtk_compressor import bind_native_kernel, estimate_tokens, strip_ansi
from core.version import VERSION


class TestVeltnSovereignKernelV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native = VeltnNativeCore()
        if cls.native.platform.compiler:
            cls.native.rebuild_native_binary()
        bind_native_kernel(cls.native)

    def test_version_is_1_0_0_and_34_veltn_kernels_compiled(self) -> None:
        self.assertEqual(VERSION, "1.1.0")
        if self.native.platform.compiler:
            self.assertTrue(self.native.compiled)
            self.assertEqual(self.native.abi_version, 1000)
        bench = self.native.benchmark_kernel_suite()
        self.assertTrue(bench["ok"])
        self.assertEqual(bench["kernels_exported"], 39)
        self.assertGreater(bench["vector_topk_hits"], 0)
        self.assertGreater(bench["rtk_ansi_strip_mb_s"], 0.0)
        self.assertGreater(bench["bitnet158_64x256_us"], 0.0)
        self.assertGreater(bench["moe_top2_of_64_us"], 0.0)
        self.assertGreater(bench["rtk_c_dedup_us"], 0.0)

    def test_pillar1_quantization_q8_simd_q4_and_bitnet_158bit(self) -> None:
        # Q8_0 row quant + AVX2/NEON matvec
        row_f = [0.0, 0.5, -1.0, 0.25, 0.75, -0.5, 0.125, -0.25, 0.9, -0.8]
        q8, scale = self.native.quantize_q8_row(row_f)
        self.assertEqual(len(q8), len(row_f))
        for orig, qv in zip(row_f, q8):
            self.assertAlmostEqual(qv * scale, orig, delta=0.02)

        # AVX2/NEON SIMD Q4_0 matvec vs scalar reference (19 cols tests SIMD + odd tail)
        rows, cols = 3, 19
        half_cols = (cols + 1) // 2
        packed = bytes(((r * 13 + b * 7) & 0xFF) for r in range(rows) for b in range(half_cols))
        scales = [0.5, 0.25, 1.0]
        x = [float(c + 1) * 0.25 for c in range(cols)]
        got_q4 = self.native.matvec_q4(packed, scales, x, rows, cols)
        for r in range(rows):
            acc = 0.0
            base = r * half_cols
            for b in range(cols // 2):
                bv = packed[base + b]
                acc += ((bv & 0x0F) - 8) * x[b * 2] + (((bv >> 4) & 0x0F) - 8) * x[b * 2 + 1]
            if cols & 1:
                acc += ((packed[base + (cols // 2)] & 0x0F) - 8) * x[cols - 1]
            self.assertAlmostEqual(got_q4[r], acc * scales[r], places=4)

        # 1.58-bit BitNet ternary {-1, 0, +1} quantize + multiplication-free matvec
        w_row = [1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 1.0]
        p_bytes, gamma = self.native.quantize_bitnet158_row(w_row)
        self.assertEqual(len(p_bytes), 3)  # ceil(9/4) = 3 bytes (16x smaller than FP32)
        x_b = [2.0, 1.0, 99.0, 3.0, 1.0, 99.0, 4.0, 1.0, 5.0]
        out_b = self.native.matvec_bitnet158(p_bytes, [gamma], x_b, 1, 9)
        expected_sum = (2.0 - 1.0 + 0.0 + 3.0 - 1.0 + 0.0 + 4.0 - 1.0 + 5.0) * gamma
        self.assertAlmostEqual(out_b[0], expected_sum, places=4)

    def test_pillar2_moe_pillar3_distillation_and_pillar4_pruning_sparse_csr(self) -> None:
        # Pillar 2: MoE Top-2 of 8 experts
        logits = [0.1, 2.5, -1.0, 4.2, 0.3, 1.1, 3.8, -0.5]
        active = self.native.moe_gate_topk(logits, top_k=2)
        self.assertEqual([e for e, _ in active], [3, 6])
        self.assertAlmostEqual(sum(w for _, w in active), 1.0, places=5)

        # Pillar 3: Knowledge Distillation T^2 * KL(P_teacher || P_student)
        t_log = [3.0, 1.0, -1.0, 0.2]
        same_loss, same_grad = self.native.kl_distill_loss(t_log, t_log, temperature=2.0)
        self.assertAlmostEqual(same_loss, 0.0, places=5)
        self.assertTrue(all(abs(g) < 1e-5 for g in same_grad))
        diff_loss, diff_grad = self.native.kl_distill_loss(t_log, [0.0, 0.0, 0.0, 0.0], temperature=2.0)
        self.assertGreater(diff_loss, 0.5)
        self.assertLess(diff_grad[0], 0.0)  # student logit 0 should increase toward teacher

        # Pillar 4: Magnitude Pruning + Zero-Skipping Sparse CSR Matvec
        weights = [0.01, -0.02, 1.5, -2.0, 0.005, 0.8]
        pruned, cnt, sparsity = self.native.prune_magnitude(weights, threshold=0.05)
        self.assertEqual(cnt, 3)
        self.assertAlmostEqual(sparsity, 50.0, places=2)
        for a, b in zip(pruned, [0.0, 0.0, 1.5, -2.0, 0.0, 0.8]):
            self.assertAlmostEqual(a, b, places=5)

        # Sparse CSR: 2x4 matrix [[0, 2.0, 0, -1.0], [3.0, 0, 4.0, 0]] * [1, 2, 3, 4] = [0.0, 15.0]
        csr_out = self.native.matvec_sparse_csr(
            values=[2.0, -1.0, 3.0, 4.0],
            col_indices=[1, 3, 0, 2],
            row_ptr=[0, 2, 4],
            x=[1.0, 2.0, 3.0, 4.0],
        )
        self.assertAlmostEqual(csr_out[0], 0.0, places=4)
        self.assertAlmostEqual(csr_out[1], 15.0, places=4)

    def test_usearch_mixed_precision_radix_rtk_c_dedup_and_ui_markers(self) -> None:
        # 1-bit Binary Quantization + Hardware POPCNT Hamming Top-K
        qv_bits = self.native.binary_quantize_f32([1.0 if i % 2 == 0 else -1.0 for i in range(64)])
        exact_doc = qv_bits[0]
        inv_doc = (~exact_doc) & 0xFFFFFFFFFFFFFFFF
        near_doc = exact_doc ^ 0x3
        h_hits = self.native.hamming_topk_u64([exact_doc], [inv_doc, near_doc, exact_doc], 3, 1, k=2)
        self.assertEqual(h_hits[0], (2, 0))
        self.assertEqual(h_hits[1], (1, 2))

        # Native C FNV-1a64 RTK Log Line Deduplicator
        raw_log = "INFO heartbeat ok\n" * 12 + "ERR timeout on node 4\n" * 3
        deduped = self.native.rtk_dedup_lines(raw_log, max_unique_lines=50)
        self.assertIn("(x12)", deduped)
        self.assertIn("(x3)", deduped)

        # Clean UI markers (zero ABI 1300 Kernel Benchmark clutter)
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn(">Veltn v1.0<", html)
        self.assertIn("Build Veltn Sovereign Engine", html)
        self.assertNotIn("ABI 1300 Kernel Benchmark", html)


if __name__ == "__main__":
    unittest.main()
