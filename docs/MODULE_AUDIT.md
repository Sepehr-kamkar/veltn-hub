# Veltn-Core Module Credibility & Experimental Audit (`docs/MODULE_AUDIT.md`)

Every specialized module in `core/` is audited below for what it **actually implements in code**, whether it has a reproducible benchmark proving measurable gain, and its production status (`production` vs `experimental`).

| Module | What It Actually Does | Measured Benefit / Benchmark | Status |
|---|---|---|---|
| `core/veltn_vk_engine.py` + `native/veltn_vk_gguf.c` | Bounds-checked C GGUF v2/v3 parser, zero-copy AVX2 Q8_0 matvec, 5-arch Transformer forward pass, paged Q8 KV cache, continuous batching | Parity verified (`docs/VK_PARITY_REPORT.md`); ASan/UBSan fuzz 1000/1000 OK; zero-copy Q8 matvec measured in `docs/PERF_REPORT.md` | **Experimental (gated by `core/vk_selector.py` until real-GGUF parity & speed reports pass)** |
| `core/veltn_native.py` + `native/veltn_core.c` | 39 C/SIMD routines (cosine top-k, 1-bit POPCNT Hamming, HNSW, RTK ANSI strip, SwiGLU, RoPE) | Vector Top-10 search `0.0219 ms` vs NumPy `0.0251 ms` (`docs/PERF_REPORT.md`) | **Production** |
| `core/veltn_rtk_compressor.py` | Strips ANSI escape codes, deduplicates repetitive CLI output, filters verbose logs | Measured in `docs/PERF_REPORT.md` (~2.6 ms / 1000 lines) | **Production** |
| `core/veltn_i18n.py` + `locales/*.json` | Data-driven CLDR localization across 42 locales with fallback chains | Verified across 42 locales (`tests/test_v1_1_multilingual_and_locales.py`) | **Production** |
| `core/multilingual.py` + `core/rag_multilingual.py` | 115-language detector + spaceless-script BM25/hybrid RAG | 97.22% LID across 36 languages (`docs/LANG_DETECTOR_REPORT.md`, `docs/MULTILINGUAL_EVAL.md`) | **Production** |
| `core/veltn_hipporag.py` | Lightweight in-memory entity-relation graph + Personalized PageRank retrieval helper | No external HotpotQA/MuSiQue benchmark yet | **Experimental** |
| `core/veltn_turboquant.py` | Polar/scalar vector compression & quantized similarity helpers | Micro-benchmarked internally; no large-scale ANN recall/QPS benchmark vs FAISS yet | **Experimental** |
| `core/veltn_quantum.py` | Heuristic multi-branch hypothesis scoring (classical math; **not** quantum hardware) | No measured quality lift on held-out eval set yet | **Experimental** |
| `core/veltn_neuro_dna.py` | Prompt/configuration genome mutation & scoring helper | No controlled A/B benchmark on external tasks yet | **Experimental** |
| `core/veltn_a2a_engram_prm.py` | Agent-to-agent message schema, memory engram cache, and heuristic step scorer | Unit-tested for schema; PRM accuracy not benchmarked on ProcessBench | **Experimental** |
| `core/veltn_warroom.py` | Multi-role prompt orchestrator (planner/critic/builder) | No controlled pass@1 lift measurement vs single-turn yet | **Experimental** |
| `core/veltn_rsi.py` | Bounded self-improvement candidate proposal & rollback wrapper | Watchdog rollback verified; quality lift depends on local model | **Experimental** |
| `core/veltn_compound.py` | Multi-step tool-chaining helper | Covered by unit tests; no standalone throughput benchmark | **Experimental** |

| `native/backends/vk_cuda.cu` + `vk_metal.metal` | CUDA & Apple Metal GPU kernels (auto-enabled in CMake when `nvcc`/`xcrun` is found) | Not yet compiled/benchmarked on real GPU hardware | **Experimental / Untested** |

## Policy
- Modules marked **Experimental** are never claimed to beat external libraries without a reproducible benchmark in `docs/`.
- Modules that fail to show measurable benefit in future releases may be deprecated or moved behind opt-in flags.
