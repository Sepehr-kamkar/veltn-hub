# Veltn-Core v1.1.0 Performance Report

- **Generated:** 2026-11-30 15:54:33 UTC
- **Host:** `Linux-7.0.0-1020-azure-x86_64-with-glibc2.43` (`AMD EPYC 9V74 80-Core Processor`)
- **Commit / Source Hash:** `v1.1.0`

Generated reproducibly by `python3 benchmarks/perf_suite.py`.
Every number below is either directly measured on this host or explicitly marked `not installed` / `not measured`.

## Hardware & Environment
- **OS / Arch**: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.43` (`x86_64`)
- **CPU**: `AMD EPYC 9V74 80-Core Processor` (4 cores)
- **RAM**: `15983 MB`
- **GPU**: `none detected`
- **Python**: `3.11.18`
- **Peak RSS (benchmark process)**: `77.82 MB`

## LLM Inference Backend Comparison (Identical Prompt Protocol)

| Backend | Status | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|---:|
| `veltn_llamacpp` | not installed | not measured | not measured | not measured |
| `veltn_vk` | measured (synthetic micro-model; no GGUF on host) | 3.227 | 3718.1 | 2029.9 |
| `raw_llama_server` | not installed | not measured | not measured | not measured |
| `ollama` | not installed | not measured | not measured | not measured |
| `lm_studio` | not installed | not measured | not measured | not measured |

## Server Overhead (1 / 4 / 8 Concurrent Requests on `/v1/models` — Not LLM Inference)

- **Cold Start (import core + server)**: `192.5 ms` (baseline: `422.94 ms`)

| Concurrency | Requests | p50 (ms) | p95 (ms) | Max (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|
| `c1` | 3 | 0.68 | 14.26 | 14.26 | 176.1 |
| `c4` | 12 | 2.16 | 2.98 | 2.98 | 1526.3 |
| `c8` | 24 | 3.92 | 5.5 | 5.56 | 1610.4 |

## Veltn Native Kernel vs NumPy / Python Baselines

| Operation | Veltn Kernel (ms) | NumPy Baseline (ms) | Notes |
|---|---:|---:|---|
| MatVec 512x512 (Q8_0 vs FP32) | `0.013` | `0.0197` | ABI `1000` |
| Vector Top-10 Search (2048x128) | `0.0308` | `0.044` | Cosine top-k |
| RTK Log Compression (1000 lines) | `4.833` | `n/a` | Savings: `0.0%` |

## Before vs After Summary

| Metric | Before (Baseline) | After (Current) |
|---|---:|---:|
| Cold Start (ms) | `422.94` | `192.5` |
| Concurrency c8 p95 (ms) | `5.29` | `5.5` |
| Concurrency c8 req/s | `23.7` | `1610.4` |
| VK Backend Status | `not installed (VK C kernel active (real GGUF weights not on host))` | `measured (synthetic micro-model; no GGUF on host)` |
