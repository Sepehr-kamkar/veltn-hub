"""Veltn-Core v1.0.8 speed, Q8 KV cache, C batched prefill, persistent pthread pool & speculative decode tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.veltn_vk_engine import ensure_vk_native_library, get_vk_lib
from core.vk_model import VKModel
from tests.test_v1_5_ggml_all_types_and_speed import _make_sample_blocks
from tests.test_v1_6_vk_real_model_runtime import _write_full_gguf_v3


class TestV18VKSpeedKVAndSpeculative(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        info = ensure_vk_native_library(auto_build=True, allow_download=False)
        if not info.get("ok"):
            raise unittest.SkipTest(f"VK C library unavailable: {info}")

    def test_persistent_pthread_typed_matvec_parity_across_quants(self) -> None:
        vk = get_vk_lib()
        self.assertTrue(vk.available and hasattr(vk.lib, "vk_matvec_ggml_typed_mt"))
        rng = np.random.default_rng(108)
        rows, cols = 512, 256
        x = rng.normal(0.0, 0.5, size=(cols,)).astype(np.float32)

        for label, gtype in [("F32", 0), ("Q8_0", 8), ("Q4_K", 12), ("Q6_K", 14)]:
            raw = np.frombuffer(_make_sample_blocks(gtype, rows, cols), dtype=np.uint8).copy()
            out_st = np.zeros(rows, dtype=np.float32)
            out_mt = np.zeros(rows, dtype=np.float32)
            rc1 = int(vk.lib.vk_matvec_ggml_typed(raw.ctypes.data, x.ctypes.data, out_st.ctypes.data, rows, cols, gtype))
            rc2 = int(vk.lib.vk_matvec_ggml_typed_mt(raw.ctypes.data, x.ctypes.data, out_mt.ctypes.data, rows, cols, gtype, 2))
            self.assertEqual(rc1, 0, msg=f"{label} ST failed")
            self.assertEqual(rc2, 0, msg=f"{label} MT failed")
            diff = float(np.max(np.abs(out_st - out_mt)))
            self.assertLess(diff, 1e-4, msg=f"{label} MT vs ST mismatch: {diff}")

    def test_batched_c_prefill_q8_kv_memory_savings_and_lossless_speculative_decode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "v108_qwen2_6l.gguf"
            _write_full_gguf_v3(
                gguf_path,
                arch="qwen2",
                n_layer=6,
                n_embd=64,
                n_head=4,
                n_kv_head=2,
                n_ff=128,
                vocab=128,
                weight_type=8,
                seed=777,
            )

            # 1. Batched C prefill matches token-by-token forward_token
            m_batch = VKModel.from_gguf(gguf_path, max_ctx_alloc=128, kv_quant="f32")
            m_step = VKModel.from_gguf(gguf_path, max_ctx_alloc=128, kv_quant="f32")
            prompt = [1, 5, 11, 23, 7, 19, 31, 42]
            logits_batch = m_batch.forward_tokens(prompt, return_all_logits=True, reuse_kv_prefix=False)
            logits_step = np.stack([m_step.forward_token(t, pos=i) for i, t in enumerate(prompt)], axis=0)
            self.assertLess(float(np.max(np.abs(logits_batch - logits_step))), 1e-5)

            # 2. Q8 KV cache cuts KV RAM by >= 3.0x while preserving top-1 & tight logit parity
            m_q8kv = VKModel.from_gguf(gguf_path, max_ctx_alloc=128, kv_quant="q8")
            ratio = m_batch.kv_cache_bytes() / max(1, m_q8kv.kv_cache_bytes())
            self.assertGreaterEqual(ratio, 3.0, msg=f"Expected >=3x KV RAM savings, got {ratio:.2f}x")
            logits_q8kv = m_q8kv.forward_tokens(prompt, return_all_logits=False, reuse_kv_prefix=False)
            self.assertEqual(int(np.argmax(logits_q8kv)), int(np.argmax(logits_batch[-1])))
            self.assertLess(float(np.max(np.abs(logits_q8kv - logits_batch[-1]))), 0.1)

            # 3. Lossless speculative decoding (draft_model & prompt-lookup) matches greedy baseline bit-for-bit
            m_base = VKModel.from_gguf(gguf_path, max_ctx_alloc=128)
            base_res = m_base.generate(prompt, max_new_tokens=12, temperature=0.0, reuse_kv_prefix=False)

            m_spec = VKModel.from_gguf(gguf_path, max_ctx_alloc=128)
            m_draft = VKModel.from_gguf(gguf_path, max_ctx_alloc=128)
            spec_res = m_spec.generate(
                prompt,
                max_new_tokens=12,
                temperature=0.0,
                reuse_kv_prefix=False,
                speculative=True,
                draft_model=m_draft,
                spec_draft_k=4,
            )
            self.assertEqual(spec_res["tokens"], base_res["tokens"])
            self.assertGreater(spec_res["speculative_accepted"], 0)

            # Prompt-lookup speculative decoding also produces identical greedy tokens
            m_pl = VKModel.from_gguf(gguf_path, max_ctx_alloc=128)
            pl_res = m_pl.generate(
                prompt + prompt[:4],
                max_new_tokens=8,
                temperature=0.0,
                reuse_kv_prefix=False,
                speculative=True,
                spec_draft_k=3,
            )
            m_pl_base = VKModel.from_gguf(gguf_path, max_ctx_alloc=128)
            pl_base = m_pl_base.generate(
                prompt + prompt[:4],
                max_new_tokens=8,
                temperature=0.0,
                reuse_kv_prefix=False,
            )
            self.assertEqual(pl_res["tokens"], pl_base["tokens"])


if __name__ == "__main__":
    unittest.main()
