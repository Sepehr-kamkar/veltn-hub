"""Tests for Veltn-Core v1.0.0 Inline Assembly Micro-Kernels & Eval-Gated Model Forge."""
from __future__ import annotations

import array
import tempfile
import unittest
from pathlib import Path

from core.veltn_model_forge import VeltnModelForge
from core.veltn_native import VeltnNativeCore


class TestVeltnAsmAndModelForge(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native = VeltnNativeCore()
        if cls.native.platform.compiler:
            cls.native.rebuild_native_binary()

    def test_inline_assembly_avx2_dot_and_popcntq_hamming_exact_accuracy(self) -> None:
        n = 1031  # non-multiple of 32 to test ASM main loop + tail fallback
        a_list = [float((i % 13) - 6) * 0.25 for i in range(n)]
        b_list = [float((i % 11) - 5) * 0.5 for i in range(n)]
        a_buf = array.array("f", a_list)
        b_buf = array.array("f", b_list)
        got = self.native.asm_dot_f32(a_buf, b_buf)
        exp = sum(x * y for x, y in zip(a_list, b_list))
        self.assertAlmostEqual(got, exp, places=3)

        w1 = [0xFFFFFFFF00000000, 0x0F0F0F0F0F0F0F0F]
        w2 = [0x0000000000000000, 0xF0F0F0F0F0F0F0F0]
        self.assertEqual(self.native.asm_hamming_u64(w1, w2), 32 + 64)

        bench = self.native.benchmark_kernel_suite()
        self.assertEqual(bench["kernels_exported"], 39)
        self.assertGreater(bench["asm_dot_4096_us"], 0.0)

    def test_model_forge_q8_and_bitnet158_pass_eval_gate(self) -> None:
        corpus = (
            "Veltn Sovereign Engine compiles native C and inline assembly kernels for local AI. "
            "Quantization Q8 and BitNet 1.58-bit reduce memory usage while preserving reasoning quality. "
            "Knowledge distillation transfers teacher probabilities to a compact student draft model. "
        ) * 5
        with tempfile.TemporaryDirectory() as td:
            forge = VeltnModelForge(data_dir=Path(td), native_core=self.native)
            res_q8 = forge.forge_micro_model(name="test-q8", corpus_text=corpus, quantization="q8_0")
            self.assertTrue(res_q8["ok"])
            self.assertTrue(res_q8["promoted"])
            self.assertTrue(Path(res_q8["path"]).is_file())
            self.assertLessEqual(res_q8["metrics"]["final_kl_loss"], res_q8["metrics"]["baseline_kl_loss"])
            self.assertGreaterEqual(res_q8["metrics"]["quantization_fidelity"], 0.90)

            res_b1 = forge.forge_micro_model(name="test-b158", corpus_text=corpus, quantization="bitnet158")
            self.assertTrue(res_b1["ok"])
            self.assertTrue(res_b1["promoted"])
            self.assertEqual(forge.status()["forged_count"], 2)

    def test_ui_contains_model_forge_card_and_39_routines(self) -> None:
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("veltnModelForgeCard", html)
        self.assertIn("runVeltnModelForge", html)
        self.assertIn("39 native C/ASM routines", html)


if __name__ == "__main__":
    unittest.main()
