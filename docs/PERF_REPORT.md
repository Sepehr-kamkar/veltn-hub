# Veltn-Core v1.1.0 Performance Report

- **Generated:** 2026-11-29 23:25:08 UTC
- **Host:** `Linux-6.12.105+-x86_64-with-glibc2.36` (`Intel(R) Xeon(R) 6985P-C`)
- **Commit / Source Hash:** `v1.1.0`

Generated reproducibly by `python3 benchmarks/perf_suite.py`.
Every number below is either directly measured on this host or explicitly marked `not installed` / `not measured`.

## Hardware & Environment
- **OS / Arch**: `Linux-6.12.105+-x86_64-with-glibc2.36` (`x86_64`)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (2 cores)
- **RAM**: `7947 MB`
- **GPU**: `none detected`
- **Python**: `3.11.2`
- **Peak RSS (benchmark process)**: `61.99 MB`

## LLM Inference Backend Comparison (Identical Prompt Protocol)

| Backend | Status | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|---:|
| `veltn_llamacpp` | not installed | not measured | not measured | not measured |
| `veltn_vk` | measured (synthetic micro-model; no GGUF on host) | 3.201 | 3748.8 | 2086.4 |
| `raw_llama_server` | not installed | not measured | not measured | not measured |
| `ollama` | not installed | not measured | not measured | not measured |
| `lm_studio` | not installed | not measured | not measured | not measured |

## Server Overhead (1 / 4 / 8 Concurrent Requests on `/v1/models` — Not LLM Inference)

- **Cold Start (import core + server)**: `298.7 ms` (baseline: `422.94 ms`)

| Concurrency | Requests | p50 (ms) | p95 (ms) | Max (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|
| `c1` | 3 | 0.74 | 20.37 | 20.37 | 136.0 |
| `c4` | 12 | 2.13 | 3.0 | 3.0 | 1518.7 |
| `c8` | 24 | 4.2 | 5.2 | 5.52 | 1615.2 |

## Veltn Native Kernel vs NumPy / Python Baselines

| Operation | Veltn Kernel (ms) | NumPy Baseline (ms) | Notes |
|---|---:|---:|---|
| MatVec 512x512 (Q8_0 vs FP32) | `0.0127` | `0.0166` | ABI `1000` |
| Vector Top-10 Search (2048x128) | `0.0188` | `0.0244` | Cosine top-k |
| RTK Log Compression (1000 lines) | `2.649` | `n/a` | Savings: `0.0%` |

## Before vs After Summary

| Metric | Before (Baseline) | After (Current) |
|---|---:|---:|
| Cold Start (ms) | `422.94` | `298.7` |
| Concurrency c8 p95 (ms) | `5.29` | `5.2` |
| Concurrency c8 req/s | `23.7` | `1615.2` |
| VK Backend Status | `not installed (VK C kernel active (real GGUF weights not on host))` | `measured (synthetic micro-model; no GGUF on host)` |
