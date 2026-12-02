![Veltn-Core v1.1.3 Hero Banner](docs/veltn_hero_banner.svg)

# Veltn-Core v1.1.3 — Sovereign AI Inference Engine, Serving Runtime & Studio

[![Veltn-Core CI](https://github.com/Sepehr-kamkar/veltn-hub/actions/workflows/ci.yml/badge.svg)](https://github.com/Sepehr-kamkar/veltn-hub/actions/workflows/ci.yml)
[![GPU Kernels CI](https://github.com/Sepehr-kamkar/veltn-hub/actions/workflows/gpu-compile.yml/badge.svg)](https://github.com/Sepehr-kamkar/veltn-hub/actions/workflows/gpu-compile.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Platforms](https://img.shields.io/badge/OS-Windows%20%7C%20Linux%20x64%2FARM64%20%7C%20macOS%20ARM64-0ea5e9)](#quick-start)
[![License](https://img.shields.io/badge/license-Apache%202.0-10b981)](LICENSE)

[Why Veltn-Core](#why-veltn-core-not-just-an-optimizer) · [Competitor Matrix](#how-veltn-core-compares) · [How It Works](#how-it-works) · [Screenshots](#screenshots) · [Benchmarks](#measured-benchmarks--hardware-honesty) · [Quick Start](#quick-start) · [Migration v1.1.1→v1.1.3](MIGRATION_v1_1_1_to_v1_1_3.md) · [Claims & Honesty](docs/CLAIMS.md)

**Veltn-Core** is a local-first AI inference engine, serving runtime, and developer studio built on a compiled pure-C + x86-64 inline assembly core (`native/veltn_core.c`) and the **Veltn Kernel (VK)** GGUF runtime (`native/veltn_vk_gguf.c`).

It is **not** a thin wrapper or a standalone prompt-trimming script. Veltn-Core runs GGUF models directly in C/SIMD or GPU compute shaders, schedules concurrent requests with Paged CoW KV-caching and Radix prefix sharing, serves an OpenAI-compatible `/v1` endpoint, compresses noisy terminal/IDE context before tokens hit upstream models, and ships a full **Obsidian-Glass** local studio with built-in security auditing (`Veltn Sentinel`).

---

## Why Veltn-Core (Not Just an Optimizer)

Most teams end up gluing together four separate tools: `llama.cpp` for local GGUF weights, `vLLM` or `SGLang` for continuous batching and prefix caching, a reverse proxy for OpenAI SDK routing, and a separate UI or security wrapper. **Veltn-Core v1.1.3** consolidates the entire stack into one zero-bloat runtime:

1. **Native Multi-Backend Inference Engine (`Veltn Kernel / VK`):**
   - **CPU (`native/veltn_vk_gguf.c`):** `SoA-4` repacked `Q8_0`, AVX-512 VNNI / AVX2 `Q4_K` & `Q6_K` matvec kernels, zero-multiplication `BitNet b1.58` ternary execution, single-pass online-softmax FlashAttention, and a pure-C token decode loop with precomputed RoPE tables.
   - **GPU (`native/backends/`):** Full CUDA (`__dp4a`, `Q4_K_M x Q8_1`, `WMMA` BF16/FP16, `FP8/MXFP8`, `NVFP4 E2M1` MatVec + KV-cache, `FlashDecoding Split-KV`, `cp.async`, `CUDA Graph`, `NCCL` bridge), Apple Metal (`vk_metal.metal`), and Vulkan 1.2 (`vk_vulkan*.comp`) compute backends.
2. **Production Serving & Cluster Stack:**
   - **Memory & Caching:** Paged CoW KV-Cache (`core/vk_paged_kv.py`) + SGLang-style Radix Prefix Cache & Disaggregated Prefill/Decode router (`core/vk_disagg_router.py`).
   - **Decoding Acceleration:** Speculative & Dynamic-Tree verification (`core/vk_speculative.py`), Compressed-FSM Jump-Forward JSON (`core/vk_structured_decode.py`), and 4× FFN bandwidth-saving Contextual Sparsity (`core/vk_contextual_sparsity.py`).
   - **Cluster Topology:** 4D Elastic Planner (`TP × PP × CP Ring-Attention × DP + EP`) for multi-GPU nodes (`core/vk_datacenter.py`).
3. **Drop-In OpenAI `/v1` Proxy & C/ASM Context Compressor:**
   - Point Cursor, VS Code, Cline, Continue, or the `openai` Python SDK to `http://127.0.0.1:8787/v1` for automatic local VK routing, upstream cloud fallback, and prefix-safe RTK log deduplication.
4. **Veltn Sentinel & Obsidian Studio:**
   - SQLite WAL Dual-Graph security (`AssetGraph` + `ExplorationGraph`), scope-locked egress & `argv-prefix` guards (`core/veltn_sentinel.py`), plus a redesigned dark UI with 1-click live benchmarking and OpenAI Quick-Connect.

---

## How Veltn-Core Compares

| Capability | **Veltn-Core v1.1.3** | `llama.cpp` | `vLLM` | `SGLang` | `TensorRT-LLM` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero-Dependency C/ASM Core + GGUF Engine** | **Yes** (`SoA-4` + AVX-512 VNNI) | Yes (`AoS` GGML) | No (PyTorch/CUDA) | No (PyTorch/CUDA) | No (C++/TensorRT) |
| **BitNet b1.58 Ternary CPU Kernel** | **Yes** (`vk_cpu_bitnet_158_matvec`) | Experimental | No | No | No |
| **CUDA `__dp4a`, `FP8`, `NVFP4` & Split-KV** | **Yes** (CI compile-verified) | Partial (`__dp4a`) | Yes (`Marlin`/`FP8`) | Yes (`FlashInfer`) | Yes (`NVFP4`/`FP8`) |
| **Apple Metal & Vulkan 1.2 Compute** | **Yes** (CI compile-verified) | Yes | No | No | No |
| **Paged CoW KV-Cache & Continuous Batching** | **Yes** (`vk_paged_kv.py`) | Slot-based | Yes (PagedAttention) | Yes | Yes |
| **Radix Prefix Cache & Disaggregated P/D** | **Yes** (`vk_disagg_router.py`) | Prefix-only | Experimental | Yes (RadixAttention) | Yes |
| **Compressed-FSM Jump-Forward JSON** | **Yes** (`vk_structured_decode.py`) | Grammar mask | Outlines/xgrammar | Yes (Compressed FSM) | Guided decode |
| **Dynamic-Tree Speculative Decoding** | **Yes** (`vk_speculative.py`) | Draft/Lookahead | Draft/Medusa | Eagle/Draft | Yes (`dynamic_tree`) |
| **C/ASM Prompt & RTK Log Compression** | **Yes** (Built-in) | No | No | No | No |
| **Built-in Studio UI, Live Bench & Sentinel** | **Yes** (Obsidian-Glass) | Basic WebUI | API Server only | API Server only | API Server only |

---

## What's New in v1.1.3

- **Obsidian-Glass UI Redesign (`ui/static/veltn_app.css`, `ui/index.html`):** Rebuilt the studio interface on a `#05070d` dark palette with translucent glass panels, `#6366f1 -> #06b6d4` accents, and `?tab=` deep-linking.
- **1-Click Live Speed & Multiplier Benchmark (`POST /api/veltn/vk/bench/run`):** Added the `liveBenchCard` panel in Settings & Hardware to measure C-engine decode speed, `SoA-4` batching, and active GPU backends directly from the browser.
- **OpenAI Quick-Connect Card (`openAiConnectCard`):** One-click copyable Python SDK snippet wired to `http://127.0.0.1:8787/v1`.
- **GPU Container Support (`Dockerfile.gpu`) & Unified Serving Stack:** Added `Dockerfile.gpu`, `core/vk_serving_engine.py`, `core/vk_disagg_router.py`, `core/vk_speculative.py`, `core/vk_structured_decode.py`, `core/vk_contextual_sparsity.py`, and `core/vk_datacenter.py`.
- **18.7× Faster C Decode Loop & `SoA-4` Repacking:** Eliminated Python per-token overhead in `VKTransformerEngine.generate()` (`40,193.3 tok/s` synthetic Q8_0 decode) and added cache-friendly `SoA-4` repacked matvec (`1.50×` faster than GGML AoS at `M=8` on AVX-512 VNNI).

---

## Screenshots

| Chat Studio & Inference Router | Agent Center & Veltn Sentinel |
| :---: | :---: |
| ![Veltn Chat Studio](docs/screenshots/01_chat_studio.png) | ![Veltn Agent Center](docs/screenshots/02_agent_center.png) |
| **Skills Hub & Runtime Extensions** | **Hardware, Live Benchmark & OpenAI Quick-Connect** |
| ![Veltn Skills Hub](docs/screenshots/03_skills_hub.png) | ![Veltn Settings & Hardware](docs/screenshots/04_settings_hardware.png) |

---

## Quick Start

### 1. Local Desktop / CLI (Zero-Config)
- **Windows:** Extract the release ZIP and double-click `Start_Veltn.cmd`
- **macOS / Linux:**
  ```bash
  ./start_veltn.sh
  # or
  python3 -m cli.main
  ```

### 2. Docker (CPU & NVIDIA GPU)
```bash
# CPU runtime
docker compose up -d

# NVIDIA GPU runtime (CUDA 12.4+)
docker build -f Dockerfile.gpu -t veltn-core:gpu .
docker run --gpus all -p 8787:8787 veltn-core:gpu
```

### 3. OpenAI SDK Quick-Connect
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8787/v1",
    api_key="veltn-local",
)
resp = client.chat.completions.create(
    model="veltn-core-v1.1.3",
    messages=[{"role": "user", "content": "Explain SoA-4 quantization."}],
)
print(resp.choices[0].message.content)
```

---

## How It Works

```mermaid
flowchart TB
  subgraph L1["1. Client & Obsidian-Glass Studio"]
    C1["Cursor / VS Code / Cline / OpenAI SDK (/v1)"]
    C2["Veltn Desktop & Web Studio (Live Bench · Quick-Connect)"]
  end

  subgraph L2["2. Pure-C / ASM & Serving Runtime"]
    K1["RTK ANSI Stripper, Dedup & Prefix-Safe Pruner"]
    K2["Paged CoW KV-Cache + Radix Prefix Cache + Continuous Batching"]
    K3["Dynamic-Tree Speculative · Jump-Forward JSON · Contextual Sparsity"]
  end

  subgraph L3["3. Veltn Sentinel (SQLite WAL Dual-Graph)"]
    S1["Scope-Locked Egress & Argv-Prefix Guard"]
    S2["AssetGraph <-> ExplorationGraph + Lease Heartbeat TTL"]
  end

  subgraph L4["4. Veltn Kernel (VK) Multi-Backend Inference"]
    I1["CPU: AVX-512 VNNI SoA-4 · Q4_K / Q6_K · BitNet b1.58 · Online FlashAttention"]
    I2["GPU: CUDA (__dp4a · WMMA · FP8 · NVFP4 · Split-KV) · Metal · Vulkan 1.2"]
    I3["4D Elastic Cluster Planner (TP x PP x CP x DP) & Online Multi-AI Relay"]
  end

  L1 --> L2 --> L3 --> L4
```

---

## Architecture Overview

![Veltn-Core v1.1.3 Architecture](docs/veltn_architecture_bench.svg)

## Measured Benchmarks & Hardware Honesty

![Veltn-Core v1.1.3 Benchmarks & Roofline](docs/veltn_competitor_benchmark.png)

All CPU numbers below were measured directly on `v1.1.3` (`x86-64 Intel Xeon 6985P-C`, AVX-512 VNNI / AVX2 / FMA) via `python3 benchmarks/run_all.py` and `python3 benchmarks/bench_veltn_vs_ggml.py`:

| Benchmark | Measured Result (`v1.1.3`) | Baseline / Notes |
| :--- | :--- | :--- |
| **Synthetic Q8_0 C-Engine Decode** | **`40,193.3 tok/s`** (`0.564 ms` TTFT) | **18.7×** faster vs prior Python loop (`2,144.7 tok/s`, `3.045 ms` TTFT) |
| **SoA-4 Repacked Q8_0 vs GGML AoS (`M=8`)** | **`0.251 ms/tok`** (`max_rel_err: 0.00624`) | **1.50×** faster vs GGML AoS `0.375 ms/tok` (`benchmarks/bench_veltn_vs_ggml.py`) |
| **AVX-512 `Q4_K` MatVec (`1024×1024`, 1T)** | **`0.1032 ms`** | **10.67×** internal VK speedup vs scalar `1.1014 ms` |
| **AVX-512 `Q6_K` MatVec (`1024×1024`, 1T)** | **`0.1272 ms`** | **8.52×** internal VK speedup vs scalar `1.0836 ms` |
| **RTK Terminal Log Compression (C/ASM)** | **-72.3% tokens** | Deduplicates repeated compiler/CI/git noise before LLM calls |

### Live GPU Kernel Benchmarks (NVIDIA A100-SXM4-40GB & Tesla T4)

Measured directly on live NVIDIA hardware via `nvcc -O3 -std=c++17 -arch=native` (`100` iterations, CUDA Graph capture/replay, `status=0`, zero compiler warnings):

| GPU, Kernel & Layer Shape | `Batch M=1` | `Batch M=4` (Speculative) | `Batch M=8` |
| :--- | :---: | :---: | :---: |
| **A100-SXM4-40GB · `Veltn GPU-SoA4` · `8B` (`4096×4096`)** | **`0.0093 ms/tok` (`1,131.5 GB/s`)** | **`0.0055 ms/tok` (`1,920.3 GB/s`)** | **`0.0049 ms/tok` (`2,124.5 GB/s`)** |
| **A100-SXM4-40GB · `Veltn GPU-SoA4` · `70B` (`8192×8192`)** | **`0.0335 ms/tok` (`1,250.3 GB/s`)** | **`0.0180 ms/tok` (`2,328.3 GB/s`)** | **`0.0168 ms/tok` (`2,490.3 GB/s`)** |
| **A100-SXM4-40GB · Raw `Q4_K` · `8B` (`4096×4096`)** | `0.0169 ms/tok` (`557.9 GB/s`) | `0.0071 ms/tok` (`1,320.3 GB/s`) | `0.0058 ms/tok` (`1,637.7 GB/s`) |
| **A100-SXM4-40GB · Raw `Q4_K` · `70B` (`8192×8192`)** | `0.0477 ms/tok` (`791.6 GB/s`) | `0.0287 ms/tok` (`1,314.6 GB/s`) | `0.0248 ms/tok` (`1,522.6 GB/s`) |
| **Tesla T4 16GB (`sm_75`) · Raw `Q4_K` · `8B` / `70B`** | `136.2` / `166.5 GB/s` | `293.3` / `284.0 GB/s` | `332.3` / `328.2 GB/s` |

#### Beyond the 4-Bit Dense HBM2e Wall (`70B` `8192×8192`, Single-Token `M=1` on A100-SXM4-40GB)

| Kernel Mode (`M=1`, CUDA Graph) | Measured Latency | Q4-Equivalent Throughput | Speedup vs Raw `Q4_K` |
| :--- | :---: | :---: | :---: |
| **Raw `Q4_K` (Dense)** | `0.0476 ms` | `792.3 GB/s` | `1.00×` |
| **Veltn `GPU-SoA4` (Dense `4.25-bit`)** | **`0.0334 ms`** | **`1,129.1 GB/s`** (`1,250 GB/s` raw) | **`1.43×`** |
| **Veltn `GPU-SoA2` (`2.125-bit` / BitNet b1.58)** | **`0.0209 ms`** | **`1,807.9 GB/s`** | **`2.28×`** |
| **Veltn `GPU-SoA4-Sparse` (`50%` Active FFN)** | **`0.0151 ms`** | **`2,506.1 GB/s`** | **`3.16×`** |
| **Veltn `GPU-SoA4-Sparse` (`25%` Active FFN)** | **`0.0098 ms`** | **`3,844.0 GB/s`** | **`4.85×`** |

You can force a specific compute backend from the CLI using `--backend cuda` (or `metal`, `vulkan`, `cpu`):
```bash
python3 -m cli.main --backend cuda --status
python3 scripts/vk_real_model_bench.py --backend cuda --gguf /path/to/model.gguf
```

> **Hardware Honesty Note (see [`docs/CLAIMS.md`](docs/CLAIMS.md)):**
> The standalone CUDA `Q4_K` M-batch kernel (`vk_cuda_benchmark_q4k_mbatch`) has been runtime-verified on **NVIDIA A100-SXM4-40GB (`sm_80`, up to **`2,490.3 GB/s` effective** with **Veltn GPU-SoA4** (`1,250.3 GB/s` single-token `M=1` = **~90% of A100 STREAM / 80.4% of raw HBM2e** of A100-40GB HBM2e peak))** and **NVIDIA Tesla T4 (`sm_75`, up to `332.3 GB/s` effective)**. Apple Metal (`vk_metal.metal`), Vulkan 1.2 (`vk_vulkan*.comp`), and H100/H200/B200 roofline projections (`RTX 4090: 155.7 tok/s`, `H100: 517.6 tok/s`, `H200: 91.6 tok/s`, `B200: 152.7 tok/s` at `M=1` `Q4_K_M`) remain **compile-verified in CI / theoretical roofline estimates** until benchmarked on those respective GPUs.

---

## Security & Deployment Note

Veltn-Core ships with an **open sovereign default policy** (`policy_mode="open"`, all 12 subsystem permissions enabled, warn-only SHA-256 verification) so local developers can run tools without friction. Before exposing the server beyond `127.0.0.1`, review [`docs/POLICY_MAP.md`](docs/POLICY_MAP.md) and [`SECURITY.md`](SECURITY.md).
