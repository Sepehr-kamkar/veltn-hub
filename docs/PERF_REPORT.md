# Veltn-Core v1.1.3 Performance Report

- **Generated:** 2026-11-30 18:16:54 UTC
- **Host:** `Linux-6.12.105+-x86_64-with-glibc2.36` (`Intel(R) Xeon(R) 6985P-C`)
- **Commit / Source Hash:** `v1.1.3`

Generated reproducibly by `python3 benchmarks/perf_suite.py`.
Every number below is either directly measured on this host or explicitly marked `not installed` / `not measured`.

## Hardware & Environment
- **OS / Arch**: `Linux-6.12.105+-x86_64-with-glibc2.36` (`x86_64`)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (2 cores)
- **RAM**: `7947 MB`
- **GPU**: `none detected`
- **Python**: `3.11.2`
- **Peak RSS (benchmark process)**: `61.82 MB`

## LLM Inference Backend Comparison (Identical Prompt Protocol)

| Backend | Status | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|---:|
| `veltn_llamacpp` | not installed | not measured | not measured | not measured |
| `veltn_vk` | measured (synthetic micro-model; no GGUF on host) | 3.059 | 3923.2 | 2111.8 |
| `raw_llama_server` | not installed | not measured | not measured | not measured |
| `ollama` | not installed | not measured | not measured | not measured |
| `lm_studio` | not installed | not measured | not measured | not measured |

## Server Overhead (1 / 4 / 8 Concurrent Requests on `/v1/models` — Not LLM Inference)

- **Cold Start (import core + server)**: `298.28 ms` (baseline: `422.94 ms`)

| Concurrency | Requests | p50 (ms) | p95 (ms) | Max (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|
| `c1` | 3 | 0.9 | 21.7 | 21.7 | 126.0 |
| `c4` | 12 | 3.11 | 4.42 | 4.42 | 1084.8 |
| `c8` | 24 | 4.74 | 5.84 | 6.09 | 1392.4 |

## Veltn Native Kernel vs NumPy / Python Baselines

| Operation | Veltn Kernel (ms) | NumPy Baseline (ms) | Notes |
|---|---:|---:|---|
| MatVec 512x512 (Q8_0 vs FP32) | `0.0123` | `0.0167` | ABI `1000` |
| Vector Top-10 Search (2048x128) | `0.0192` | `0.0248` | Cosine top-k |
| RTK Log Compression (1000 lines) | `2.78` | `n/a` | Savings: `0.0%` |

## Before vs After Summary

| Metric | Before (Baseline) | After (Current) |
|---|---:|---:|
| Cold Start (ms) | `422.94` | `298.28` |
| Concurrency c8 p95 (ms) | `5.29` | `5.84` |
| Concurrency c8 req/s | `23.7` | `1392.4` |
| VK Backend Status | `not installed (VK C kernel active (real GGUF weights not on host))` | `measured (synthetic micro-model; no GGUF on host)` |
