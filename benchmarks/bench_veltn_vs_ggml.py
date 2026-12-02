"""Benchmark: Standard GGML AoS Q8_0 (M=1) vs Veltn SoA-4 VNNI (M=1) vs Veltn SoA-4 + Speculative M=4."""

from __future__ import annotations

import ctypes
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _pack_ggml_q8_0(q: np.ndarray, scales: np.ndarray) -> bytes:
    rows, cols = q.shape
    nb = cols // 32
    f16_sc = scales.astype(np.float16).view(np.uint16)
    buf = bytearray(rows * nb * 34)
    mv = memoryview(buf)
    q_bytes = q.view(np.uint8)
    for r in range(rows):
        for b in range(nb):
            off = (r * nb + b) * 34
            struct.pack_into("<H", mv, off, int(f16_sc[r, b]))
            mv[off + 2 : off + 34] = q_bytes[r, b * 32 : (b + 1) * 32].tobytes()
    return bytes(buf)


def run_benchmark() -> dict[str, float]:
    td = ROOT / ".vk_bench_tmp"
    td.mkdir(parents=True, exist_ok=True)
    try:
        so_path = td / "libveltn_bench.so"
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(ROOT / "native" / "veltn_vk_gguf.c"), "-lm", "-pthread", "-o", str(so_path)],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.vk_soa4_q8_0_buffer_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.vk_soa4_q8_0_buffer_bytes.restype = ctypes.c_size_t
        lib.vk_repack_q8_0_to_soa4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.vk_matvec_ggml_typed_mt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.vk_matvec_q8_0_soa4_mt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.vk_gemm_q8_0_soa4_m_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]

        rows, cols = 2048, 2048
        nb = cols // 32
        rng = np.random.default_rng(42)
        q = rng.integers(-127, 127, size=(rows, cols), dtype=np.int8)
        scales = rng.uniform(0.01, 0.05, size=(rows, nb)).astype(np.float32)
        ggml_raw = np.frombuffer(_pack_ggml_q8_0(q, scales), dtype=np.uint8)
        x = rng.normal(0.0, 1.0, size=(cols,)).astype(np.float32)
        x_m4 = np.repeat(x[None, :], 4, axis=0).astype(np.float32)
        x_m8 = np.repeat(x[None, :], 8, axis=0).astype(np.float32)

        out_ggml = np.zeros((rows,), dtype=np.float32)
        out_soa = np.zeros((rows,), dtype=np.float32)
        out_m4 = np.zeros((4, rows), dtype=np.float32)
        out_m8 = np.zeros((8, rows), dtype=np.float32)

        soa_bytes = int(lib.vk_soa4_q8_0_buffer_bytes(rows, cols))
        soa_buf = np.zeros((soa_bytes,), dtype=np.uint8)
        lib.vk_repack_q8_0_to_soa4(q.ctypes.data, scales.ctypes.data, soa_buf.ctypes.data, rows, cols)

        lib.vk_matvec_ggml_typed_mt(ggml_raw.ctypes.data, x.ctypes.data, out_ggml.ctypes.data, rows, cols, 8, 1)
        lib.vk_matvec_q8_0_soa4_mt(soa_buf.ctypes.data, x.ctypes.data, out_soa.ctypes.data, rows, cols, 1)
        lib.vk_gemm_q8_0_soa4_m_batch(soa_buf.ctypes.data, x_m4.ctypes.data, out_m4.ctypes.data, 4, rows, cols)

        max_rel_err = float(np.max(np.abs(out_ggml - out_soa)) / (np.max(np.abs(out_ggml)) + 1e-6))

        iters = 40
        t0 = time.perf_counter()
        for _ in range(iters):
            lib.vk_matvec_ggml_typed_mt(ggml_raw.ctypes.data, x.ctypes.data, out_ggml.ctypes.data, rows, cols, 8, 1)
        ggml_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t1 = time.perf_counter()
        for _ in range(iters):
            lib.vk_matvec_q8_0_soa4_mt(soa_buf.ctypes.data, x.ctypes.data, out_soa.ctypes.data, rows, cols, 1)
        soa_ms = (time.perf_counter() - t1) * 1000.0 / iters

        t2 = time.perf_counter()
        for _ in range(iters):
            lib.vk_gemm_q8_0_soa4_m_batch(soa_buf.ctypes.data, x_m4.ctypes.data, out_m4.ctypes.data, 4, rows, cols)
        m4_ms_per_tok = ((time.perf_counter() - t2) * 1000.0 / iters) / 4.0

        t3 = time.perf_counter()
        for _ in range(iters):
            lib.vk_gemm_q8_0_soa4_m_batch(soa_buf.ctypes.data, x_m8.ctypes.data, out_m8.ctypes.data, 8, rows, cols)
        m8_ms_per_tok = ((time.perf_counter() - t3) * 1000.0 / iters) / 8.0

        res = {
            "ggml_aos_m1_ms": round(ggml_ms, 3),
            "veltn_soa4_m1_ms": round(soa_ms, 3),
            "veltn_soa4_spec_m4_ms_per_tok": round(m4_ms_per_tok, 3),
            "soa4_vs_ggml_speedup": round(ggml_ms / max(1e-6, soa_ms), 2),
            "veltn_soa4_spec_m8_ms_per_tok": round(m8_ms_per_tok, 3),
            "spec_m4_vs_ggml_speedup": round(ggml_ms / max(1e-6, m4_ms_per_tok), 2),
            "spec_m8_vs_ggml_speedup": round(ggml_ms / max(1e-6, m8_ms_per_tok), 2),
            "max_rel_err": round(max_rel_err, 5),
        }
        print(res)
        return res
    finally:
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    run_benchmark()
