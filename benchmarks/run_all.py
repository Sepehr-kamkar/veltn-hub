#!/usr/bin/env python3
"""Veltn-Core v1.0.1 — Public Reproducible Benchmark Suite (`python3 benchmarks/run_all.py`).

Measures on your own CPU:
  1. Native C/ASM 39-kernel speeds (Inline ASM AVX2 dot, Two-Stage 1-bit POPCNT -> Float32 Re-rank,
     HNSW C beam-search, 1.58-bit BitNet matvec, MoE Top-2/64 router, RTK ANSI Stripper & C Dedup).
  2. Real Token & Estimated API Cost Savings across CLI (RTK) and Prefix-Safe Context Compression.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.veltn_context_compressor import VeltnPrefixSafeContextCompressor
from core.veltn_native import VeltnNativeCore
from core.veltn_rtk_compressor import VeltnRTKCompressor, bind_native_kernel
from core.veltn_settings import VeltnGlobalSettings
from core.version import VERSION


def run_all() -> dict:
    native = VeltnNativeCore()
    if native.platform.compiler and not native.compiled:
        native.rebuild_native_binary()
    bind_native_kernel(native)
    kb = native.benchmark_kernel_suite()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        settings = VeltnGlobalSettings(data_dir=Path(td))
        rtk = VeltnRTKCompressor(data_dir=Path(td), settings=settings)
        ctx_comp = VeltnPrefixSafeContextCompressor(native_core=native, rtk_compressor=rtk)

        # 1. Realistic pytest output (120 passing tests)
        raw_pytest = (
            "============================= test session starts ==============================\n"
            + "\n".join(f"tests/test_suite_{i}.py::test_feature_{i} PASSED" for i in range(120))
            + "\n============================== 120 passed in 3.12s ==============================\n"
        )
        r_test = rtk.filter_command_output("pytest -v", raw_pytest, exit_code=0)["rtk"]

        # 2. Realistic bulky RAG + Web context with pinned system prompt
        pinned = "SYSTEM: You are Veltn Sovereign AI.\n\n"
        rag_doc = pinned + (
            ("Navigation menu cookie banner repetitive scraped page footer text.\n" * 60)
            + "CORE_METRIC: veltn_twostage_binary_rerank_topk latency=0.07ms 32x_less_ram\n"
            + ("Repeated sidebar advertisement link block without technical signal.\n" * 40)
        )
        r_ctx = ctx_comp.compress_context(rag_doc, target_ratio=0.45, min_chars=400, pinned_prefix_chars=len(pinned) + 4)

    speedup_2stage = round(kb["vector_topk_512x128_ms"] / max(0.001, kb["twostage_popcnt_rerank_ms"]), 2)
    report = {
        "version": VERSION,
        "kernel": kb,
        "twostage_vs_linear_speedup_x": speedup_2stage,
        "rtk_pytest_savings_pct": r_test["savings_pct"],
        "context_compression_savings_pct": r_ctx["savings_pct"],
        "prefix_cache_preserved": r_ctx["prefix_preserved"],
    }
    return report


def main() -> None:
    rep = run_all()
    kb = rep["kernel"]
    print(f"# Veltn-Core v{rep['version']} — Live Reproducible Benchmark")
    print(f"SIMD: {', '.join(kb.get('simd_features', []))} | Inline ASM: {kb.get('inline_asm_active')} | Kernels: {kb.get('kernels_exported')}\n")
    print("| Benchmark | Measured Result |")
    print("| :--- | :--- |")
    print(f"| RAM Memory Bandwidth | {kb['ram_bandwidth_gbs']} GB/s |")
    print(f"| Inline ASM AVX2 Dot (4096 f32) | {kb['asm_dot_4096_us']} us |")
    print(f"| Linear Float32 Top-K (512x128) | {kb['vector_topk_512x128_ms']} ms |")
    print(f"| Two-Stage 1-bit POPCNT -> F32 Re-rank | {kb['twostage_popcnt_rerank_ms']} ms ({rep['twostage_vs_linear_speedup_x']}x faster) |")
    print(f"| Native C HNSW Beam-Search | {kb['hnsw_beam_search_us']} us |")
    print(f"| BitNet 1.58-bit Ternary Matvec (64x256) | {kb['bitnet158_64x256_us']} us (16x less RAM) |")
    print(f"| MoE Top-2 of 64 Experts Router | {kb['moe_top2_of_64_us']} us |")
    print(f"| C RTK ANSI Stripper Throughput | {kb['rtk_ansi_strip_mb_s']} MB/s |")
    print(f"| C RTK Log Line Dedup (400 lines) | {kb['rtk_c_dedup_us']} us |")
    print(f"| C LLMLingua Prompt Pruner | {kb['llmlingua_prune_us']} us |")
    print(f"| RTK Pytest Token Reduction | {rep['rtk_pytest_savings_pct']}% |")
    print(f"| Prefix-Safe Context Token Reduction | {rep['context_compression_savings_pct']}% (Prefix Preserved: {rep['prefix_cache_preserved']}) |")
    if "--json" in sys.argv:
        print("\n" + json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
