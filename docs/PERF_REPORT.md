# Veltn-Core v1.1.3 Performance Report

- **Generated:** 2026-12-07 14:58:57 UTC
- **Host:** `Linux-7.0.0-1018-aws-x86_64-with-glibc2.43` (`Intel(R) Xeon(R) 6975P-C`)
- **Commit / Source Hash:** `v1.1.3`

Generated reproducibly by `python3 benchmarks/perf_suite.py`.
Every number below is either directly measured on this host or explicitly marked `not installed` / `not measured`.

## Hardware & Environment
- **OS / Arch**: `Linux-7.0.0-1018-aws-x86_64-with-glibc2.43` (`x86_64`)
- **CPU**: `Intel(R) Xeon(R) 6975P-C` (4 cores)
- **RAM**: `15700 MB`
- **GPU**: `none detected`
- **Python**: `3.11.18`
- **Peak RSS (benchmark process)**: `80.28 MB`

## LLM Inference Backend Comparison (Identical Prompt Protocol)

| Backend | Status | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|---:|
| `veltn_llamacpp` | not installed | not measured | not measured | not measured |
| `veltn_vk` | measured (synthetic micro-model; no GGUF on host) | 0.486 | 24713.5 | 38187.6 |
| `raw_llama_server` | not installed | not measured | not measured | not measured |
| `ollama` | not installed | not measured | not measured | not measured |
| `lm_studio` | not installed | not measured | not measured | not measured |

## Server Overhead (1 / 4 / 8 Concurrent Requests on `/v1/models` — Not LLM Inference)

- **Cold Start (import core + server)**: `512.94 ms` (baseline: `422.94 ms`)

| Concurrency | Requests | p50 (ms) | p95 (ms) | Max (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|
| `c1` | 3 | 1.1 | 85.91 | 85.91 | 34.1 |
| `c4` | 12 | 2.37 | 3.57 | 3.57 | 1466.0 |
| `c8` | 24 | 4.07 | 4.95 | 5.69 | 1641.1 |

## Veltn Native Kernel vs NumPy / Python Baselines

| Operation | Veltn Kernel (ms) | NumPy Baseline (ms) | Notes |
|---|---:|---:|---|
| MatVec 512x512 (Q8_0 vs FP32) | `0.0128` | `0.0158` | ABI `1000` |
| Vector Top-10 Search (2048x128) | `0.0245` | `0.0253` | Cosine top-k |
| RTK Log Compression (1000 lines) | `4.078` | `n/a` | Savings: `0.0%` |

## Before vs After Summary

| Metric | Before (Baseline) | After (Current) |
|---|---:|---:|
| Cold Start (ms) | `422.94` | `512.94` |
| Concurrency c8 p95 (ms) | `5.29` | `4.95` |
| Concurrency c8 req/s | `23.7` | `1641.1` |
| VK Backend Status | `not installed (VK C kernel active (real GGUF weights not on host))` | `measured (synthetic micro-model; no GGUF on host)` |
