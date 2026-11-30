"""Veltn-Core v1.0.9 tests: AVX-512 Q4_K/Q6_K SIMD, Tiled FlashAttention & 8-slot Continuous Batching."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from core.veltn_vk_engine import _decode_ggml_tensor, ensure_vk_native_library, get_vk_lib
from core.vk_batch_scheduler import VKBatchScheduler
from core.vk_model import VKModel
from tests.test_v1_5_ggml_all_types_and_speed import _make_sample_blocks
from tests.test_v1_6_vk_real_model_runtime import (
    _independent_numpy_reference_forward,
    _write_full_gguf_v3,
)


class TestV19VKSIMDFlashAndBatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        info = ensure_vk_native_library(auto_build=True, allow_download=False)
        if not info.get("ok"):
            raise unittest.SkipTest(f"VK C library unavailable: {info}")

    def test_q4k_and_q6k_simd_parity_and_speed(self) -> None:
        vk = get_vk_lib()
        self.assertTrue(vk.available)
        rng = np.random.default_rng(109)
        rows, cols = 1024, 1024
        x = rng.normal(0.0, 0.5, size=(cols,)).astype(np.float32)

        for label, gtype in [("Q4_K", 12), ("Q6_K", 14)]:
            raw = np.frombuffer(_make_sample_blocks(gtype, rows, cols), dtype=np.uint8).copy()
            out = np.zeros(rows, dtype=np.float32)
            # Verify exact parity against vk_dequant_row_ggml reference on first 16 rows
            rbytes = len(raw) // rows
            rc = int(vk.lib.vk_matvec_ggml_typed(raw.ctypes.data, x.ctypes.data, out.ctypes.data, rows, cols, gtype))
            self.assertEqual(rc, 0)
            max_err = 0.0
            for r in range(16):
                row_f32 = _decode_ggml_tensor(raw, r * rbytes, cols, gtype, tensor_name=f"{label}_row_{r}")
                ref = float(np.dot(row_f32, x))
                max_err = max(max_err, abs(float(out[r]) - ref))
            self.assertLess(max_err, 1e-3, msg=f"{label} SIMD vs dequant reference mismatch: {max_err}")

            # Speed check: median of 15 runs
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                vk.lib.vk_matvec_ggml_typed(raw.ctypes.data, x.ctypes.data, out.ctypes.data, rows, cols, gtype)
                times.append((time.perf_counter() - t0) * 1000.0)
            med_ms = float(np.median(times))
            self.assertLess(med_ms, 5.0, msg=f"{label} 1024x1024 unexpectedly slow: {med_ms:.3f} ms")

    def test_tiled_online_softmax_flash_attention_long_context_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "v109_flash_qwen2.gguf"
            weights = _write_full_gguf_v3(
                gguf_path,
                arch="qwen2",
                n_layer=4,
                n_head=4,
                n_kv_head=2,
                n_embd=64,
                n_ff=128,
                vocab=128,
                weight_type=0,
                with_qkv_bias=True,
                seed=901,
            )
            model = VKModel.from_gguf(gguf_path, max_ctx_alloc=128)
            prompt = [(i * 7 + 3) % 120 + 1 for i in range(48)]
            vk_logits = model.forward_tokens(prompt, return_all_logits=False, reuse_kv_prefix=False)
            ref_logits = _independent_numpy_reference_forward(
                weights,
                prompt,
                arch=model.cfg.arch,
                n_layer=model.cfg.n_layer,
                n_head=model.cfg.n_head,
                n_kv_head=model.cfg.n_kv_head,
                n_embd=model.cfg.n_embd,

            )
            diff = float(np.max(np.abs(vk_logits - ref_logits)))
            self.assertLess(diff, 1e-3, msg=f"FlashAttention parity diff too high: {diff}")
            self.assertEqual(int(np.argmax(vk_logits)), int(np.argmax(ref_logits)))

    def test_8_slot_continuous_batching_isolation_parity_and_single_slot_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "v109_batch_qwen2.gguf"
            _write_full_gguf_v3(
                gguf_path,
                arch="qwen2",
                n_layer=4,
                n_head=4,
                n_kv_head=2,
                n_embd=64,
                n_ff=128,
                vocab=128,
                weight_type=8,
                seed=909,
            )

            prompts = [[1, 3 + i, 11 + i * 2, 25 + i] for i in range(8)]
            # Compute standalone ground-truth tokens per prompt
            expected: list[list[int]] = []
            ref_model = VKModel.from_gguf(gguf_path, max_ctx_alloc=64)
            for p in prompts:
                expected.append(ref_model.generate(p, max_new_tokens=8, temperature=0.0, reuse_kv_prefix=False)["tokens"])

            # Submit all 8 concurrently to ONE shared VKModel via VKBatchScheduler
            shared_model = VKModel.from_gguf(gguf_path, max_ctx_alloc=64)
            sched = VKBatchScheduler(shared_model, max_slots=8)
            try:
                cancel_ev = threading.Event()
                cancel_tokens: list[int] = []

                def _on_cancel_tok(tid: int) -> None:
                    cancel_tokens.append(tid)
                    if len(cancel_tokens) >= 2:
                        cancel_ev.set()

                futures = []
                for idx, p in enumerate(prompts):
                    if idx == 3:
                        fut = sched.submit(
                            p,
                            max_new_tokens=8,
                            temperature=0.0,
                            on_token=_on_cancel_tok,
                            cancel_event=cancel_ev,
                        )
                    else:
                        fut = sched.submit(p, max_new_tokens=8, temperature=0.0)
                    futures.append(fut)

                results = [f.result(timeout=15.0) for f in futures]
                st = sched.stats()
                self.assertGreaterEqual(st["peak_concurrent_slots"], 2)
                self.assertEqual(st["completed_total"], 8)

                for idx, res in enumerate(results):
                    if idx == 3:
                        self.assertTrue(res["cancelled"])
                        self.assertEqual(len(res["tokens"]), 2)
                        self.assertEqual(res["tokens"], expected[idx][:2])
                    else:
                        self.assertFalse(res["cancelled"])
                        self.assertEqual(res["tokens"], expected[idx], msg=f"Slot {idx} KV cross-talk detected!")
            finally:
                sched.shutdown()


if __name__ == "__main__":
    unittest.main()
