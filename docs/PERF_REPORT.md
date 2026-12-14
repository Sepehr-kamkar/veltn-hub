# Veltn-Core v1.1.3 Performance Report

- **Generated:** 2026-12-14 20:38:42 UTC
- **Host:** `Linux-7.0.0-1020-azure-x86_64-with-glibc2.43` (`AMD EPYC 9V74 80-Core Processor`)
- **Commit / Source Hash:** `v1.1.3`

Generated reproducibly by `python3 benchmarks/perf_suite.py`.
Every number below is either directly measured on this host or explicitly marked `not installed` / `not measured`.

## Hardware & Environment
- **OS / Arch**: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.43` (`x86_64`)
- **CPU**: `AMD EPYC 9V74 80-Core Processor` (4 cores)
- **RAM**: `15983 MB`
- **GPU**: `none detected`
- **Python**: `3.11.18`
- **Peak RSS (benchmark process)**: `80.27 MB`

## LLM Inference Backend Comparison (Identical Prompt Protocol)

| Backend | Status | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|---:|
| `veltn_llamacpp` | not installed | not measured | not measured | not measured |
| `veltn_vk` | measured (synthetic micro-model; no GGUF on host) | 0.481 | 24966.7 | 39755.4 |
| `raw_llama_server` | not installed | not measured | not measured | not measured |
| `ollama` | not installed | not measured | not measured | not measured |
| `lm_studio` | not installed | not measured | not measured | not measured |

## Server Overhead (1 / 4 / 8 Concurrent Requests on `/v1/models` — Not LLM Inference)

- **Cold Start (import core + server)**: `468.64 ms` (baseline: `422.94 ms`)

| Concurrency | Requests | p50 (ms) | p95 (ms) | Max (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|
| `c1` | 3 | 0.74 | 91.93 | 91.93 | 32.0 |
| `c4` | 12 | 2.26 | 3.29 | 3.29 | 1539.0 |
| `c8` | 24 | 4.09 | 5.35 | 5.73 | 1627.6 |

## Veltn Native Kernel vs NumPy / Python Baselines

| Operation | Veltn Kernel (ms) | NumPy Baseline (ms) | Notes |
|---|---:|---:|---|
| MatVec 512x512 (Q8_0 vs FP32) | `0.0136` | `0.0189` | ABI `1000` |
| Vector Top-10 Search (2048x128) | `0.0321` | `0.042` | Cosine top-k |
| RTK Log Compression (1000 lines) | `5.016` | `n/a` | Savings: `0.0%` |

## Before vs After Summary

| Metric | Before (Baseline) | After (Current) |
|---|---:|---:|
| Cold Start (ms) | `422.94` | `468.64` |
| Concurrency c8 p95 (ms) | `5.29` | `5.35` |
| Concurrency c8 req/s | `23.7` | `1627.6` |
| VK Backend Status | `not installed (VK C kernel active (real GGUF weights not on host))` | `measured (synthetic micro-model; no GGUF on host)` |
