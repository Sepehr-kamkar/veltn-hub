"""Tests for v1.0.5 Section 1: All 13 GGML tensor types, zero-requant native mmap loader,
mixed-quant single-call C decode (Q4_K + Q5_K + Q6_K), clear error on unsupported type, & load-time budget."""

from __future__ import annotations

import ctypes
import struct
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from core.veltn_vk_engine import (
    GGML_TYPE_INFO,
    NativeGGMLTensor,
    _decode_ggml_tensor,
    _gguf_align,
    get_vk_lib,
    read_gguf_native_mmap,
)


def _make_sample_blocks(ttype: int, rows: int, cols: int) -> bytes:
    """Create valid deterministic binary blocks for any of the 13 supported GGML tensor types."""
    rng = np.random.default_rng(100 + ttype)
    if ttype == 0:  # F32
        return rng.standard_normal((rows, cols)).astype(np.float32).tobytes()
    if ttype == 1:  # F16
        return rng.standard_normal((rows, cols)).astype(np.float16).tobytes()
    if ttype == 30:  # BF16
        f32 = rng.standard_normal((rows, cols)).astype(np.float32)
        u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
        return u16.tobytes()
    _, blk_elems, blk_bytes = GGML_TYPE_INFO[ttype]
    n_blocks = (rows * cols) // blk_elems
    buf = bytearray()
    for b in range(n_blocks):
        if ttype == 2:  # Q4_0: f16 d + 16B
            buf.extend(struct.pack("<H", int(np.float16(0.15).view(np.uint16))) + bytes([(i * 7 + b) & 0xFF for i in range(16)]))
        elif ttype == 3:  # Q4_1: f16 d + f16 m + 16B
            buf.extend(struct.pack("<HH", int(np.float16(0.12).view(np.uint16)), int(np.float16(-0.5).view(np.uint16))) + bytes([(i * 11 + b) & 0xFF for i in range(16)]))
        elif ttype == 6:  # Q5_0: f16 d + u32 qh + 16B
            buf.extend(struct.pack("<HI", int(np.float16(0.1).view(np.uint16)), 0x55AA55AA) + bytes([(i * 13 + b) & 0xFF for i in range(16)]))
        elif ttype == 7:  # Q5_1: f16 d + f16 m + u32 qh + 16B
            buf.extend(struct.pack("<HHI", int(np.float16(0.1).view(np.uint16)), int(np.float16(-0.3).view(np.uint16)), 0xAA55AA55) + bytes([(i * 17 + b) & 0xFF for i in range(16)]))
        elif ttype == 8:  # Q8_0: f16 d + 32B int8
            qs = np.array([((i * 5 + b) % 200) - 100 for i in range(32)], dtype=np.int8)
            buf.extend(struct.pack("<H", int(np.float16(0.05).view(np.uint16))) + qs.tobytes())
        elif ttype == 10:  # Q2_K: 16B sc + 64B qs + f16 d + f16 dmin
            buf.extend(bytes([0x23] * 16) + bytes([(i * 3 + b) & 0xFF for i in range(64)]) + struct.pack("<HH", int(np.float16(0.1).view(np.uint16)), int(np.float16(0.05).view(np.uint16))))
        elif ttype == 11:  # Q3_K: 32B hm + 64B qs + 12B sc + f16 d
            buf.extend(bytes([0xAA] * 32) + bytes([(i * 9 + b) & 0xFF for i in range(64)]) + bytes([0x21] * 12) + struct.pack("<H", int(np.float16(0.08).view(np.uint16))))
        elif ttype == 12:  # Q4_K: f16 d + f16 dmin + 12B sc + 128B qs
            buf.extend(struct.pack("<HH", int(np.float16(0.2).view(np.uint16)), int(np.float16(0.05).view(np.uint16))) + bytes([3] * 12) + bytes([(i * 17 + b) & 0xFF for i in range(128)]))
        elif ttype == 13:  # Q5_K: f16 d + f16 dmin + 12B sc + 32B qh + 128B qs
            buf.extend(struct.pack("<HH", int(np.float16(0.15).view(np.uint16)), int(np.float16(0.04).view(np.uint16))) + bytes([3] * 12) + bytes([0x55] * 32) + bytes([(i * 19 + b) & 0xFF for i in range(128)]))
        elif ttype == 14:  # Q6_K: 128B ql + 64B qh + 16B sc + f16 d
            buf.extend(bytes([(i * 23 + b) & 0xFF for i in range(128)]) + bytes([(i * 7 + b) & 0xFF for i in range(64)]) + np.array([2] * 16, dtype=np.int8).tobytes() + struct.pack("<H", int(np.float16(0.1).view(np.uint16))))
    assert len(buf) == n_blocks * blk_bytes
    return bytes(buf)


def _write_tiny_gguf(path: Path, tensors: list[tuple[str, tuple[int, int], int, bytes]]) -> None:
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), 0))
    offsets = []
    cur_off = 0
    for name, (rows, cols), ttype, raw in tensors:
        nb = name.encode("utf-8")
        buf.extend(struct.pack("<Q", len(nb)) + nb)
        buf.extend(struct.pack("<IQQ", 2, cols, rows))  # GGUF dims are reversed [ne0=cols, ne1=rows]
        buf.extend(struct.pack("<IQ", ttype, cur_off))
        offsets.append((cur_off, raw))
        cur_off = _gguf_align(cur_off + len(raw), 32)
    base = _gguf_align(len(buf), 32)
    buf.extend(b"\x00" * (base - len(buf)))
    for off, raw in offsets:
        need = base + off - len(buf)
        if need > 0:
            buf.extend(b"\x00" * need)
        buf.extend(raw)
    path.write_bytes(bytes(buf))


class TestV15AllGGMLTypesAndSpeed(unittest.TestCase):
    def test_all_13_ggml_tensor_types_native_mmap_and_matvec_parity(self) -> None:
        vk = get_vk_lib()
        if not vk.available:
            self.skipTest("No C compiler available")
        rows, cols = 4, 256
        rng = np.random.default_rng(42)
        x = rng.standard_normal(cols).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            for ttype, (tname, _, _) in GGML_TYPE_INFO.items():
                raw = _make_sample_blocks(ttype, rows, cols)
                gp = Path(td) / f"tiny_{tname.lower()}.gguf"
                _write_tiny_gguf(gp, [(f"blk.0.w_{tname}", (rows, cols), ttype, raw)])

                loaded = read_gguf_native_mmap(gp)
                t = loaded[f"blk.0.w_{tname}"]
                self.assertEqual(t.ggml_type, ttype)
                self.assertEqual(t.shape, (rows, cols))

                # Native direct C matvec vs reference C bulk dequantization @ x
                got = t.matvec(x)
                ref_w = _decode_ggml_tensor(t.raw, 0, rows * cols, ttype, tensor_name=t.name).reshape(rows, cols)
                ref = (ref_w @ x).astype(np.float32)
                self.assertTrue(
                    np.allclose(ref, got, atol=1e-3),
                    f"Parity mismatch for {tname} (type={ttype}): max_diff={np.max(np.abs(ref - got))}",
                )

    def test_unsupported_ggml_type_raises_clear_error_not_silent_none(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            _decode_ggml_tensor(b"\x00" * 64, 0, 32, 99, tensor_name="blk.0.attn_q.weight")
        self.assertIn("99", str(ctx.exception))
        self.assertIn("blk.0.attn_q.weight", str(ctx.exception))

    def test_mixed_quant_q4_k_m_single_call_c_decode_and_load_speed_budget(self) -> None:
        vk = get_vk_lib()
        if not vk.available:
            self.skipTest("No C compiler available")

        # 1. Mixed Q4_K (attn/ffn) + Q5_K (v/down) + Q6_K (lm_head) single-call C decode
        n_layer, vocab, n_embd, n_head, n_kv_head, ffn_dim, max_ctx = 2, 64, 256, 4, 2, 256, 16
        kv_dim = (n_embd // n_head) * n_kv_head  # 128 -> use Q4_0/Q8_0 for kv_dim=128 (cols=256 is multiple of 256!)
        rng = np.random.default_rng(9)
        h = np.ascontiguousarray(rng.standard_normal(n_embd).astype(np.float32))

        layers = []
        for _ in range(n_layer):
            layers.append({
                "n1": np.ones(n_embd, dtype=np.float32),
                "n2": np.ones(n_embd, dtype=np.float32),
                "wq": (np.frombuffer(_make_sample_blocks(12, n_embd, n_embd), dtype=np.uint8).copy(), 12),
                "wk": (np.frombuffer(_make_sample_blocks(12, kv_dim, n_embd), dtype=np.uint8).copy(), 12),
                "wv": (np.frombuffer(_make_sample_blocks(13, kv_dim, n_embd), dtype=np.uint8).copy(), 13),
                "wo": (np.frombuffer(_make_sample_blocks(12, n_embd, n_embd), dtype=np.uint8).copy(), 12),
                "wg": (np.frombuffer(_make_sample_blocks(12, ffn_dim, n_embd), dtype=np.uint8).copy(), 12),
                "wu": (np.frombuffer(_make_sample_blocks(12, ffn_dim, n_embd), dtype=np.uint8).copy(), 12),
                "wd": (np.frombuffer(_make_sample_blocks(13, n_embd, ffn_dim), dtype=np.uint8).copy(), 13),
                "kc": np.zeros((max_ctx, kv_dim), dtype=np.float32),
                "vc": np.zeros((max_ctx, kv_dim), dtype=np.float32),
            })
        p_arr = lambda items: (ctypes.c_void_p * len(items))(*[a.ctypes.data for a in items])
        i_arr = lambda items: (ctypes.c_int * len(items))(*items)
        fn_w = np.ones(n_embd, dtype=np.float32)
        lm_raw = np.frombuffer(_make_sample_blocks(14, vocab, n_embd), dtype=np.uint8).copy()  # Q6_K lm_head!
        logits = np.empty(vocab, dtype=np.float32)

        tok = int(vk.lib.vk_model_decode_token_typed(
            h.ctypes.data, n_layer,
            p_arr([l["n1"] for l in layers]),
            p_arr([l["wq"][0] for l in layers]), i_arr([l["wq"][1] for l in layers]),
            p_arr([l["wk"][0] for l in layers]), i_arr([l["wk"][1] for l in layers]),
            p_arr([l["wv"][0] for l in layers]), i_arr([l["wv"][1] for l in layers]),
            p_arr([l["wo"][0] for l in layers]), i_arr([l["wo"][1] for l in layers]),
            p_arr([l["n2"] for l in layers]),
            p_arr([l["wg"][0] for l in layers]), i_arr([l["wg"][1] for l in layers]),
            p_arr([l["wu"][0] for l in layers]), i_arr([l["wu"][1] for l in layers]),
            p_arr([l["wd"][0] for l in layers]), i_arr([l["wd"][1] for l in layers]),
            p_arr([l["kc"] for l in layers]), p_arr([l["vc"] for l in layers]),
            fn_w.ctypes.data, lm_raw.ctypes.data, 14, logits.ctypes.data,
            vocab, n_embd, n_head, n_kv_head, ffn_dim,
            0, max_ctx, 1e-5, 10000.0, 0, 0,
        ))
        self.assertGreaterEqual(tok, 0)
        self.assertLess(tok, vocab)
        self.assertTrue(np.all(np.isfinite(logits)))
        self.assertEqual(tok, int(np.argmax(logits)))

        # 2. Loading-time budget test: bulk C dequantization of 4M Q4_K weights must finish in < 0.25s
        #    (implying 500M weights < 30s even if fully dequantized, and < 0.5s with zero-copy native mmap!)
        n_rows_bench, n_cols_bench = 1024, 1024  # 1,048,576 weights
        raw_1m = _make_sample_blocks(12, n_rows_bench, n_cols_bench)
        t0 = time.perf_counter()
        _ = _decode_ggml_tensor(raw_1m, 0, n_rows_bench * n_cols_bench, 12, tensor_name="bench_q4k")
        elapsed_s = time.perf_counter() - t0
        self.assertLess(elapsed_s, 0.25, f"C Q4_K bulk dequant of 1M weights took {elapsed_s:.3f}s (budget < 0.25s)")


if __name__ == "__main__":
    unittest.main()
