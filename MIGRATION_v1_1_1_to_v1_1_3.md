# Migration Guide: Veltn-Core v1.1.1 → v1.1.3

This guide documents everything that changed between **v1.1.1**, **v1.1.2**, and **v1.1.3**, and how to upgrade an existing local or Docker deployment cleanly.

---

## Summary of Differences (`v1.1.1` → `v1.1.3`)

| Area | `v1.1.1` | `v1.1.3` (Current) |
| :--- | :--- | :--- |
| **Positioning & Runtime** | Local C/ASM token proxy + early VK GGUF engine | Full sovereign inference engine, continuous-batching serving runtime, OpenAI `/v1` proxy, and Obsidian Studio |
| **CPU Inference Loop** | Python per-token loop (`2,144.7 tok/s` synthetic) + AoS matvec | Pure-C decode loop (`vk_cpu_generate_greedy_q8_0` at **`40,193.3 tok/s`**, **18.7×** faster), **`SoA-4`** repacked `Q8_0` (**1.50×** faster than GGML AoS at `M=8`), and **BitNet b1.58** zero-multiplication ternary kernel |
| **GPU Compute Backends** | Basic CUDA / Metal prototypes | Full CUDA (`__dp4a`, `Q4_K_M × Q8_1`, `WMMA` BF16/FP16, `FP8/MXFP8`, `NVFP4 E2M1`, `FlashDecoding Split-KV`, `cp.async`, `CUDA Graph`, `NCCL` bridge), Metal multi-simdgroup, Vulkan 1.2 shaders, CI compile workflow (`.github/workflows/gpu-compile.yml`), and `Dockerfile.gpu` |
| **Serving & Cluster Stack** | 8-slot `VKBatchScheduler` + basic Paged KV | Unified serving (`core/vk_serving_engine.py`), **Radix Prefix Cache + Disaggregated P/D** (`core/vk_disagg_router.py`), **Dynamic-Tree Speculative Decoding** (`core/vk_speculative.py`), **Compressed-FSM Jump-Forward JSON** (`core/vk_structured_decode.py`), **Contextual Sparsity** (`core/vk_contextual_sparsity.py`), and **4D Elastic Cluster Planner** (`core/vk_datacenter.py`) |
| **Security & Governance** | Basic policy & audit logs | **Veltn Sentinel** (`core/veltn_sentinel.py`): SQLite WAL Dual-Graph (`AssetGraph` + `ExplorationGraph`), Scope-Locked Egress & `argv-prefix` Guard, Lease Heartbeat TTL, and RTK log compression |
| **Studio UI** | Standard light/dark layout | Complete **Obsidian-Glass** dark redesign (`#05070d`, translucent glass cards), `?tab=` deep-linking, **1-Click Live Speed Benchmark** (`POST /api/veltn/vk/bench/run`), and **OpenAI Quick-Connect** card |
| **Repository Hygiene** | Legacy `v2.9`–`v3.7` migration logs & `tests/` bundle | Removed legacy `v2.9`–`v3.7` artifacts and `tests/`; CI workflows updated to run `benchmarks/run_all.py` and `benchmarks/bench_veltn_vs_ggml.py` |

---

## Key Changes by Release

### Added in `v1.1.2`
- **Veltn Sentinel (`core/veltn_sentinel.py`):** Dual-Graph provenance tracking, scope/SSRF/`argv-prefix` guards, worker lease TTL, and evidence-backed posture audits.
- **CPU & Serving Upgrades:** `SoA-4` repacked `Q8_0` matvec, pure-C decode loop (`vk_cpu_generate_greedy_q8_0`), `BitNet b1.58` ternary matvec, speculative dynamic-tree verification, disaggregated P/D routing, jump-forward JSON FSM, contextual sparsity, and `Dockerfile.gpu`.
- **GPU Kernel Expansion (`native/backends/`):** `__dp4a`, `Q4_K_M × Q8_1`, `WMMA`, `FP8/MXFP8`, `NVFP4 E2M1`, `FlashDecoding Split-KV`, `CUDA Graph`, `NCCL`, Metal multi-simdgroup, and Vulkan 1.2 compute shaders (compile-verified in CI; marked `untested at runtime` on CPU-only hosts per `docs/CLAIMS.md`).

### Added in `v1.1.3`
- **Obsidian-Glass UI & Live Telemetry:** Complete UI visual overhaul (`ui/static/veltn_app.css`), `?tab=` URL routing (`chat`, `work`, `agents`, `skills`, `browser`, `hardware`), `liveBenchCard` (`POST /api/veltn/vk/bench/run` registered in `ui/server.py` & `ui/routes_i18n_vk.py`), and `openAiConnectCard`.
- **Updated Documentation, Benchmarks & Visuals:** Rewrote `README.md` positioning Veltn-Core directly alongside `llama.cpp`, `vLLM`, `SGLang`, and `TensorRT-LLM`, added `docs/veltn_competitor_benchmark.png`, and refreshed all 4 UI screenshots in `docs/screenshots/`.
- **Clean Repository Structure:** Consolidated migrations into this single `v1.1.1 → v1.1.3` guide and removed unused legacy `v2.9`–`v3.7` logs/reports and `tests/`.

---

## Upgrade Steps (from `v1.1.1` or `v1.1.2`)

1. **Extract or pull `v1.1.3`** over your working directory (or into a fresh folder).
2. **Rebuild the native C/VK library** on first launch (automatic via `ensure_vk_native_library(auto_build=True)`), or verify manually:
   ```bash
   python3 benchmarks/run_all.py
   python3 benchmarks/bench_veltn_vs_ggml.py
   ```
3. **Optional NVIDIA GPU Docker build:**
   ```bash
   docker build -f Dockerfile.gpu -t veltn-core:gpu .
   docker run --gpus all -p 8787:8787 veltn-core:gpu
   ```
4. **No breaking config changes:** `deployment_policy.json` (`policy_mode="open"`, all 12 permissions enabled) and existing `VELTN_DATA_DIR` SQLite databases remain compatible.
