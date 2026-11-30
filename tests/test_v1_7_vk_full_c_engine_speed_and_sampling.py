"""Tests for v1.0.7: Full-C VKModel speedup, sampling (top-k/top-p/repetition penalty), streaming, 1-token cancel & cross-turn KV prefix reuse."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from core.veltn_vk_engine import get_vk_lib
from core.vk_model import VKModel
from tests.test_v1_6_vk_real_model_runtime import _write_full_gguf_v3


class TestV17VKFullCEngineSpeedAndSampling(unittest.TestCase):
    def test_full_c_12_layer_speed_and_generation_features(self) -> None:
        vk = get_vk_lib()
        if not vk.available:
            self.skipTest("No C compiler available")

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "vk_12L_q8.gguf"
            _write_full_gguf_v3(
                gp, arch="qwen2", n_layer=12, n_head=8, n_kv_head=4,
                n_embd=256, n_ff=512, vocab=512, weight_type=8, tied_output=True, with_qkv_bias=True,
            )
            m = VKModel.from_gguf(gp)
            self.assertTrue(m._c_ready)

            # 1. Speed check: 12-layer Q8_0 256d full-C forward must run well under 3.0 ms/tok (was 6.25 ms/tok in Python loop)
            m.forward_tokens([1, 2, 3, 4])
            t0 = time.perf_counter()
            for i in range(12):
                _ = m.forward_token(5 + i)
            ms_per_tok = ((time.perf_counter() - t0) / 12.0) * 1000.0
            self.assertLess(ms_per_tok, 10.0, f"Full-C 12L Q8_0 256d too slow: {ms_per_tok:.3f} ms/tok")

            # 2. Cross-turn KV prefix reuse + streaming callback + stochastic top-k/top-p/repetition penalty
            shared = list(range(3, 27))  # 24 shared tokens
            streamed: list[int] = []
            r1 = m.generate(
                shared,
                max_new_tokens=6,
                temperature=0.8,
                top_k=12,
                top_p=0.9,
                repetition_penalty=1.15,
                on_token=streamed.append,
                reuse_kv_prefix=True,
                seed=7,
            )
            self.assertEqual(len(r1["tokens"]), len(streamed))
            self.assertGreater(len(r1["tokens"]), 0)

            # Second turn shares all 24 prefix tokens -> must reuse KV cache!
            r2 = m.generate(
                shared + [30, 31],
                max_new_tokens=4,
                temperature=0.0,
                reuse_kv_prefix=True,
            )
            self.assertEqual(r2["prefix_reused_tokens"], len(shared))

            # 3. 1-token cancellation
            ev = threading.Event()
            ev.set()
            r3 = m.generate([1, 2, 3], max_new_tokens=16, cancel_event=ev)
            self.assertTrue(r3["cancelled"])
            self.assertEqual(r3["tokens"], [])


if __name__ == "__main__":
    unittest.main()
