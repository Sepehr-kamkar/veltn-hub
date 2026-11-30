![Veltn-Core v1.1.0 Architecture & Benchmarks](docs/veltn_architecture_bench.svg)

# Veltn-Core v1.1.0 — Sovereign Local+Cloud AI Runtime & Token-Saving Proxy

[![Veltn-Core CI](https://github.com/Sepehr-kamkar/veltn-hub/actions/workflows/ci.yml/badge.svg)](https://github.com/Sepehr-kamkar/veltn-hub/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Platforms](https://img.shields.io/badge/OS-Windows%20%7C%20Linux%20x64%2FARM64%20%7C%20macOS%20ARM64-0ea5e9)](#quick-start-1-click)
[![License](https://img.shields.io/badge/license-Apache%202.0-10b981)](LICENSE)

**Veltn-Core v1.1.0** is a zero-dependency, local-first AI platform and **drop-in OpenAI-compatible token-saving proxy** powered by a compiled **39-routine pure-C + x86-64 Inline Assembly kernel** (`native/veltn_core.c`) and the **Veltn Kernel (VK)** GGUF inference engine (`native/veltn_vk_gguf.c`).

Point Cursor, VS Code, Cline, Continue, or any OpenAI SDK client to `http://127.0.0.1:8787/v1` and get automatic **Prefix-Cache-Safe C/ASM context compression**, **local O(1) semantic caching**, **Paged CoW KV-Cache + 8-slot Continuous Batching**, **smart Local GGUF + Online Multi-AI relay**, **Agent Center**, **Live Voice**, and an **Eval-Gated Model Forge** — with zero Docker, Node.js, or external vector DB required.

## What's New in v1.1.0

- **Veltn Kernel (VK) SIMD & Tiled FlashAttention:** Direct AVX-512/AVX2 `Q4_K` (`10.67×`) and `Q6_K` (`8.52×`) matvec kernels, single-pass online-softmax FlashAttention, and native Win32/POSIX persistent thread-pool decode.
- **8-Slot Continuous Batching & Paged CoW KV-Cache:** vLLM-style paged KV allocator (`core/vk_paged_kv.py`) with Copy-on-Write prefix sharing, optional `kv_quant="q8"` (`>= 3.0×` KV RAM savings), and lossless speculative decoding.
- **GPU Backend Modules (Compile-Verified):** Production CUDA 17 kernels (`native/backends/vk_cuda.cu`) and Apple Metal shaders (`native/backends/vk_metal.metal`) — currently labeled `untested at runtime` pending GPU CI runners.
- **1-Click Desktop UX & Polyglot Studio:** Redesigned dark/light studio UI (`Start_Veltn.cmd`), one-click runtime installers, and clean Dark Reader View.

## Quick Start (1 Click)

- **Windows:** Download the latest release ZIP, extract, and double-click `Start_Veltn.cmd`
- **macOS / Linux:** Run `./start_veltn.sh` (or `python3 -m cli.main`)
- **Docker:** `docker compose up -d`

## 10-Second OpenAI-Compatible Proxy Setup

Use Veltn as a drop-in proxy from Python, Cursor, Cline, or any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="veltn-local")
resp = client.chat.completions.create(
    model="veltn-auto",  # or "veltn-local", "veltn-online", or "agent:<id>"
    messages=[
        {"role": "system", "content": "You are a senior engineer."},
        {"role": "user", "content": "Summarize the architecture."},
    ],
)
print(resp.choices[0].message.content)
```

Every response includes `x_veltn` metadata reporting `tokens_saved`, `savings_pct`, `prefix_preserved`, and `cache_hit`.

## Live Reproducible Benchmarks (`python3 benchmarks/run_all.py`)

Measured on `v1.1.0` (x86-64 `Intel Xeon 6985P-C` with AVX-512 VNNI / AVX2 / FMA):

| Benchmark | Measured Result (`v1.1.0`) |
| :--- | :--- |
| Inline ASM AVX2 Dot (`veltn_asm_dot_f32_avx2`, 4096 f32) | **1.96 µs** |
| Two-Stage 1-bit POPCNT → Float32 Re-rank (512×128) | **0.086 ms** (`32×` less RAM) |
| Native C HNSW Beam-Search | **62.7 µs** |
| BitNet 1.58-bit Ternary Matvec (64×256) | **239.4 µs** (`16×` less RAM) |
| MoE Top-2 of 64 Experts Router | **41.9 µs** |
| C RTK ANSI Stripper Throughput | **366.6 MB/s** |
| C RTK Log Line Dedup (400 lines) | **39.8 µs** |
| C LLMLingua Prompt Pruner | **47.5 µs** |
| RTK Pytest Output Token Reduction | **96.5%** |
| Prefix-Safe Context Token Reduction | **96.21%** (Prefix Preserved) |

## Veltn Kernel (VK) & Real-GGUF Measurements

| Workload | Measured Result (`v1.1.0`) | Notes |
| :--- | :--- | :--- |
| `Q4_K` `1024×1024` ST MatVec | **10.67×** (`1.1014 → 0.1032 ms`) | Internal VK before/after (AVX-512 VNNI) |
| `Q6_K` `1024×1024` ST MatVec | **8.52×** (`1.0836 → 0.1272 ms`) | Internal VK before/after (AVX-512 VNNI) |
| `VKModel` 12L Qwen2 `Q8_0` 256d | **7.21×** (`6.252 → 0.867 ms/tok`) | Single-call C forward + FlashAttention |
| `VKPagedKVCache` CoW Prefix Sharing | **21 pages saved** (7 forks) | `max_diff < 1e-5`, 0 page leaks |
| Real GGUF `Llama-3.2-1B-Q4_K_M` vs `llama.cpp` | **92.86%** Top-1 · **100%** Top-5 | Experimental VK (Windows CI scalar baseline) |
| Real GGUF `Qwen2.5-0.5B-Q4_K_M` vs `llama.cpp` | **88.24%** Top-1 · **94.12%** Top-5 | Experimental VK (Windows CI scalar baseline) |
| Multilingual BPE & SPM Tokenizer | **12/12** lossless roundtrip | `en, fa, ar, zh, ja, ko, hi, th, ru, he, ur, emoji` |

See [`docs/CLAIMS.md`](docs/CLAIMS.md), [`docs/PERF_REPORT.md`](docs/PERF_REPORT.md), and [`docs/VK_PARITY_REPORT.md`](docs/VK_PARITY_REPORT.md) for full reproducible details and explicit `not proven` / `untested at runtime` disclosures.

## Security & Deployment Note

By default, Veltn ships in **`policy_mode = "open"`** for single-user local workstations (local shell execution and self-upgrade enabled). Before exposing Veltn on a LAN or Docker server, switch **Settings → Permissions → Policy Mode** to **`Standard (Guarded)`** and enable HTTPS (`VELTN_HTTPS=1`).

## License

Apache License 2.0 — see `LICENSE`.
