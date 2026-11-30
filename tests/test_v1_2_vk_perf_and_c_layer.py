"""Regression & parity tests for v1.0.3 Sections 2 & 4:
- Non-flaky 512x512 Q8 matvec check (warmup, median of 15 batches, VK <= NumPy * 1.10, skip without SIMD)
- Direct C GGML Q4_0, Q5_0, Q4_K, Q5_K, Q6_K parity against reference dequantization
- Persistent thread-pool matvec parity
- Full C transformer layer & single-call full-model C decode (all layers + final norm + logits + argmax)
- Honest real-model parity bench behavior when offline
"""

from __future__ import annotations

import ctypes
import statistics
import struct
import time
import unittest

import numpy as np

from core.veltn_vk_engine import (
    _decode_ggml_tensor,
    get_vk_lib,
    quantize_matrix_q8_0,
    vk_runtime_cpuid_features,
)
from scripts.vk_real_model_bench import run_real_model_benchmark


class TestV12VKPerfAndCLayer(unittest.TestCase):
    def test_512x512_q8_matvec_beats_numpy(self) -> None:
        import os as _os, platform as _plat
        if _os.name == "nt" or _plat.machine().lower() not in ("x86_64", "amd64"):
            self.skipTest(f"Q8 AVX2/AVX-512 vs BLAS timing check applies to POSIX x86_64 SIMD hosts (current: {_plat.system()} {_plat.machine()})")
        vk = get_vk_lib()
        if not vk.available:
            self.skipTest("No C compiler available to build libveltn_vk")
        caps = set(vk_runtime_cpuid_features())
        if not (caps & {"AVX2", "AVX512F", "AVX512_VNNI", "NEON"}):
            self.skipTest(f"No SIMD ISA detected on host ({sorted(caps)}); skipping SIMD speed regression test")

        rng = np.random.default_rng(42)
        w = rng.standard_normal((512, 512), dtype=np.float32)
        x = rng.standard_normal(512, dtype=np.float32)
        q, sc = quantize_matrix_q8_0(w)
        out_buf = np.empty(512, dtype=np.float32)

        # Warmup
        for _ in range(20):
            _ = w @ x
            vk.matvec_q8_0_numpy(q, sc, x, out=out_buf)

        # Median of 15 batches (50 ops per batch) for zero-flake stability
        np_batches: list[float] = []
        vk_batches: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            for _ in range(50):
                _ = w @ x
            np_batches.append(((time.perf_counter() - t0) / 50.0) * 1000.0)

            t0 = time.perf_counter()
            for _ in range(50):
                vk.matvec_q8_0_numpy(q, sc, x, out=out_buf)
            vk_batches.append(((time.perf_counter() - t0) / 50.0) * 1000.0)

        np_med = statistics.median(np_batches)
        vk_med = statistics.median(vk_batches)
        self.assertLessEqual(
            vk_med,
            np_med * 1.10,
            f"512x512 VK Q8 median ({vk_med:.4f} ms) exceeded NumPy * 1.10 ({np_med * 1.10:.4f} ms)",
        )

    def test_direct_c_ggml_q4_0_q5_0_q4_k_q5_k_q6_k_parity_and_full_model_c_decode(self) -> None:
        vk = get_vk_lib()
        if not vk.available:
            self.skipTest("No C compiler available to build libveltn_vk")
        rng = np.random.default_rng(7)

        # 1. Persistent thread-pool matvec parity
        w = rng.standard_normal((256, 128), dtype=np.float32)
        x = rng.standard_normal(128, dtype=np.float32)
        q, sc = quantize_matrix_q8_0(w)
        out_st = vk.matvec_q8_0_numpy(q, sc, x)
        out_mt = np.empty(256, dtype=np.float32)
        vk.lib.vk_matvec_q8_0_pooled(q.ctypes.data, sc.ctypes.data, x.ctypes.data, out_mt.ctypes.data, 256, 128, 2)
        self.assertTrue(np.allclose(out_st, out_mt, atol=1e-4))

        # 2. Q4_0 (18B/32) direct C vs reference dequantization
        rows, cols = 4, 64
        x64 = rng.standard_normal(cols).astype(np.float32)
        raw_q40 = bytearray()
        ref_q40 = np.zeros((rows, cols), dtype=np.float32)
        for r in range(rows):
            for b in range(cols // 32):
                d_val = float(np.float16(0.2 + 0.05 * r))
                d_u16 = int(np.float16(d_val).view(np.uint16))
                qs = bytes([(i * 13 + r + b) & 0xFF for i in range(16)])
                raw_q40.extend(struct.pack("<H", d_u16) + qs)
                for j in range(16):
                    ref_q40[r, b * 32 + j] = d_val * ((qs[j] & 0x0F) - 8)
                    ref_q40[r, b * 32 + j + 16] = d_val * ((qs[j] >> 4) - 8)
        arr_q40 = np.frombuffer(bytes(raw_q40), dtype=np.uint8)
        out_q40 = np.empty(rows, dtype=np.float32)
        vk.lib.vk_matvec_ggml_q4_0_raw(arr_q40.ctypes.data, x64.ctypes.data, out_q40.ctypes.data, rows, cols)
        self.assertTrue(np.allclose(ref_q40 @ x64, out_q40, atol=1e-3))

        # 3. Q5_0 (22B/32) direct C vs reference dequantization
        raw_q50 = bytearray()
        ref_q50 = np.zeros((rows, cols), dtype=np.float32)
        for r in range(rows):
            for b in range(cols // 32):
                d_val = float(np.float16(0.15 + 0.03 * r))
                d_u16 = int(np.float16(d_val).view(np.uint16))
                qh = (0xA5A5A5A5 ^ (r * 97 + b)) & 0xFFFFFFFF
                qs = bytes([(i * 19 + r + b) & 0xFF for i in range(16)])
                raw_q50.extend(struct.pack("<HI", d_u16, qh) + qs)
                for j in range(16):
                    h0 = ((qh >> j) & 1) << 4
                    h1 = ((qh >> (j + 16)) & 1) << 4
                    ref_q50[r, b * 32 + j] = d_val * (((qs[j] & 0x0F) | h0) - 16)
                    ref_q50[r, b * 32 + j + 16] = d_val * (((qs[j] >> 4) | h1) - 16)
        arr_q50 = np.frombuffer(bytes(raw_q50), dtype=np.uint8)
        out_q50 = np.empty(rows, dtype=np.float32)
        vk.lib.vk_matvec_ggml_q5_0_raw(arr_q50.ctypes.data, x64.ctypes.data, out_q50.ctypes.data, rows, cols)
        self.assertTrue(np.allclose(ref_q50 @ x64, out_q50, atol=1e-3))

        # 4. Q4_K (144B/256) direct C vs _decode_ggml_tensor
        cols256 = 256
        x256 = rng.standard_normal(cols256).astype(np.float32)
        blk_q4k = bytearray()
        for r in range(rows):
            d_f16 = int(np.float16(0.25 + 0.05 * r).view(np.uint16))
            dm_f16 = int(np.float16(0.1).view(np.uint16))
            scales = bytes([2 + (i % 5) for i in range(12)])
            qs = bytes([(i * 17 + r) & 0xFF for i in range(128)])
            blk_q4k.extend(struct.pack("<HH", d_f16, dm_f16) + scales + qs)
        decoded_q4k = _decode_ggml_tensor(bytes(blk_q4k), 0, rows * cols256, 12).reshape(rows, cols256)
        arr_q4k = np.frombuffer(bytes(blk_q4k), dtype=np.uint8)
        out_q4k = np.empty(rows, dtype=np.float32)
        vk.lib.vk_matvec_ggml_q4_k_raw(arr_q4k.ctypes.data, x256.ctypes.data, out_q4k.ctypes.data, rows, cols256)
        self.assertTrue(np.allclose(decoded_q4k @ x256, out_q4k, atol=1e-3))

        # 5. Q5_K (176B/256) direct C vs reference dequantization
        blk_q5k = bytearray()
        ref_q5k = np.zeros((rows, cols256), dtype=np.float32)
        for r in range(rows):
            d_val = float(np.float16(0.2 + 0.04 * r))
            dm_val = float(np.float16(0.08))
            sc_b = bytes([3 + (i % 4) for i in range(12)])
            qh_b = bytes([(i * 23 + r) & 0xFF for i in range(32)])
            qs_b = bytes([(i * 11 + r) & 0xFF for i in range(128)])
            blk_q5k.extend(struct.pack("<HH", int(np.float16(d_val).view(np.uint16)), int(np.float16(dm_val).view(np.uint16))) + sc_b + qh_b + qs_b)
            scales = [sc_b[j] & 63 for j in range(4)] + [(sc_b[j + 4] & 0x0F) | ((sc_b[j - 4] >> 6) << 4) for j in range(4, 8)]
            mins = [sc_b[j + 4] & 63 for j in range(4)] + [(sc_b[j + 4] >> 4) | ((sc_b[j] >> 6) << 4) for j in range(4, 8)]
            u1, u2, idx = 1, 2, 0
            for g in range(4):
                d1, m1 = d_val * scales[idx], dm_val * mins[idx]
                d2, m2 = d_val * scales[idx + 1], dm_val * mins[idx + 1]
                for l in range(32):
                    v0 = (qs_b[g * 32 + l] & 0x0F) + (16 if (qh_b[l] & u1) else 0)
                    v1 = (qs_b[g * 32 + l] >> 4) + (16 if (qh_b[l] & u2) else 0)
                    ref_q5k[r, g * 64 + l] = d1 * v0 - m1
                    ref_q5k[r, g * 64 + 32 + l] = d2 * v1 - m2
                u1 <<= 2
                u2 <<= 2
                idx += 2
        arr_q5k = np.frombuffer(bytes(blk_q5k), dtype=np.uint8)
        out_q5k = np.empty(rows, dtype=np.float32)
        vk.lib.vk_matvec_ggml_q5_k_raw(arr_q5k.ctypes.data, x256.ctypes.data, out_q5k.ctypes.data, rows, cols256)
        self.assertTrue(np.allclose(ref_q5k @ x256, out_q5k, atol=1e-3))

        # 6. Q6_K (210B/256) direct C vs reference dequantization
        blk_q6k = bytearray()
        ref_q6k = np.zeros((rows, cols256), dtype=np.float32)
        for r in range(rows):
            ql_b = bytes([(i * 29 + r) & 0xFF for i in range(128)])
            qh_b = bytes([(i * 31 + r) & 0xFF for i in range(64)])
            sc_i8 = np.array([((i + r) % 7) - 3 for i in range(16)], dtype=np.int8)
            d_val = float(np.float16(0.12 + 0.02 * r))
            blk_q6k.extend(ql_b + qh_b + sc_i8.tobytes() + struct.pack("<H", int(np.float16(d_val).view(np.uint16))))
            for n in range(2):
                for l in range(32):
                    is_idx = l // 16
                    q1 = ((ql_b[n * 64 + l] & 0x0F) | (((qh_b[n * 32 + l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql_b[n * 64 + l + 32] & 0x0F) | (((qh_b[n * 32 + l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql_b[n * 64 + l] >> 4) | (((qh_b[n * 32 + l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql_b[n * 64 + l + 32] >> 4) | (((qh_b[n * 32 + l] >> 6) & 3) << 4)) - 32
                    ref_q6k[r, n * 128 + l + 0] = d_val * float(sc_i8[n * 8 + is_idx + 0]) * q1
                    ref_q6k[r, n * 128 + l + 32] = d_val * float(sc_i8[n * 8 + is_idx + 2]) * q2
                    ref_q6k[r, n * 128 + l + 64] = d_val * float(sc_i8[n * 8 + is_idx + 4]) * q3
                    ref_q6k[r, n * 128 + l + 96] = d_val * float(sc_i8[n * 8 + is_idx + 6]) * q4
        arr_q6k = np.frombuffer(bytes(blk_q6k), dtype=np.uint8)
        out_q6k = np.empty(rows, dtype=np.float32)
        vk.lib.vk_matvec_ggml_q6_k_raw(arr_q6k.ctypes.data, x256.ctypes.data, out_q6k.ctypes.data, rows, cols256)
        self.assertTrue(np.allclose(ref_q6k @ x256, out_q6k, atol=1e-3))

        # 7. Single-call full-model C decode step (2 layers + final RMSNorm + LM head + argmax)
        n_layer, vocab_size, n_embd, n_head, n_kv_head, ffn_dim, max_ctx = 2, 128, 64, 4, 2, 128, 16
        kv_dim = (n_embd // n_head) * n_kv_head
        h = np.ascontiguousarray(rng.standard_normal(n_embd).astype(np.float32))
        layers_bufs = []
        for _ in range(n_layer):
            layers_bufs.append({
                "n1": np.ones(n_embd, dtype=np.float32),
                "n2": np.ones(n_embd, dtype=np.float32),
                "wq": quantize_matrix_q8_0(rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.05),
                "wk": quantize_matrix_q8_0(rng.standard_normal((kv_dim, n_embd)).astype(np.float32) * 0.05),
                "wv": quantize_matrix_q8_0(rng.standard_normal((kv_dim, n_embd)).astype(np.float32) * 0.05),
                "wo": quantize_matrix_q8_0(rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.05),
                "wg": quantize_matrix_q8_0(rng.standard_normal((ffn_dim, n_embd)).astype(np.float32) * 0.05),
                "wu": quantize_matrix_q8_0(rng.standard_normal((ffn_dim, n_embd)).astype(np.float32) * 0.05),
                "wd": quantize_matrix_q8_0(rng.standard_normal((n_embd, ffn_dim)).astype(np.float32) * 0.05),
                "kc": np.zeros((max_ctx, kv_dim), dtype=np.float32),
                "vc": np.zeros((max_ctx, kv_dim), dtype=np.float32),
            })
        ptr_arr = lambda items: (ctypes.c_void_p * len(items))(*[a.ctypes.data for a in items])
        fn_w = np.ones(n_embd, dtype=np.float32)
        lm_q, lm_s = quantize_matrix_q8_0(rng.standard_normal((vocab_size, n_embd)).astype(np.float32) * 0.05)
        logits = np.empty(vocab_size, dtype=np.float32)

        tok_id = int(vk.lib.vk_model_decode_token_q8_f32(
            h.ctypes.data, n_layer,
            ptr_arr([b["n1"] for b in layers_bufs]),
            ptr_arr([b["wq"][0] for b in layers_bufs]), ptr_arr([b["wq"][1] for b in layers_bufs]),
            ptr_arr([b["wk"][0] for b in layers_bufs]), ptr_arr([b["wk"][1] for b in layers_bufs]),
            ptr_arr([b["wv"][0] for b in layers_bufs]), ptr_arr([b["wv"][1] for b in layers_bufs]),
            ptr_arr([b["wo"][0] for b in layers_bufs]), ptr_arr([b["wo"][1] for b in layers_bufs]),
            ptr_arr([b["n2"] for b in layers_bufs]),
            ptr_arr([b["wg"][0] for b in layers_bufs]), ptr_arr([b["wg"][1] for b in layers_bufs]),
            ptr_arr([b["wu"][0] for b in layers_bufs]), ptr_arr([b["wu"][1] for b in layers_bufs]),
            ptr_arr([b["wd"][0] for b in layers_bufs]), ptr_arr([b["wd"][1] for b in layers_bufs]),
            ptr_arr([b["kc"] for b in layers_bufs]), ptr_arr([b["vc"] for b in layers_bufs]),
            fn_w.ctypes.data, lm_q.ctypes.data, lm_s.ctypes.data, logits.ctypes.data,
            vocab_size, n_embd, n_head, n_kv_head, ffn_dim,
            0, max_ctx, 1e-5, 10000.0, 0, 0,
        ))
        self.assertGreaterEqual(tok_id, 0)
        self.assertLess(tok_id, vocab_size)
        self.assertTrue(np.all(np.isfinite(logits)))
        self.assertEqual(tok_id, int(np.argmax(logits)))

    def test_real_model_bench_honestly_marks_unverified_without_gguf(self) -> None:
        rep = run_real_model_benchmark([], download=False)
        self.assertTrue(rep["multilingual_tokenizer_check"]["byte_fallback_lossless"])
        self.assertGreater(rep["vk_feature_benchmarks"]["radix_prefix_hit_tokens"], 0)
        for row in rep["real_model_parity"]:
            self.assertFalse(row["vk_verified"])


if __name__ == "__main__":
    unittest.main()
