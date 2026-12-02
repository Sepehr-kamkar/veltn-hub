# Veltn-Core Completeness Audit & Prioritized Gaps (`docs/GAPS.md`)

Audit of all product-level subsystems as of `v1.0.4`, showing what exists, what is tested end-to-end, and the prioritized gaps (with the **Top 3** implemented in `v1.0.4`).

| Priority | Subsystem | Status Before `v1.0.4` | Action Taken in `v1.0.4` | Verification |
|---:|---|---|---|---|
| **1 (Implemented)** | **First-Run Identity Reset UI Notice & Auth Handoff** | `core/identity_reset.py` existed, but `/api/status` did not surface `identity_reset_notice` into the JSON response or render a banner in `veltn_vk_i18n.js`. | Wired `identity_reset_notice` + `device_id` directly into `/api/status` JSON and added a UI notice banner renderer in `ui/static/veltn_vk_i18n.js`. | `benchmarks/run_all.py` |
| **2 (Implemented)** | **RAG Pipeline with Verifiable Inline Citations** | `core/rag_multilingual.py` had spaceless BM25 + `WorkspaceFolderWatcher`, but no structured `[1] source#chunk` citation formatter or HTTP query endpoint. | Added `query_with_citations()` in `core/rag_multilingual.py` and wired `POST /api/veltn/rag/query` in `ui/routes_i18n_vk.py`. | `benchmarks/run_all.py` |
| **3 (Implemented)** | **Scheduled Automations Persistence & HTTP API** | Job timeline existed (`core/veltn_jobs_timeline.py`), but no persisted recurring-automation CRUD endpoint under `VELTN_DATA_DIR`. | Added `GET/POST /api/veltn/automations` (create, list, toggle, delete) persisted to `VELTN_DATA_DIR/automations.json` in `ui/routes_i18n_vk.py`. | `benchmarks/run_all.py` |
| 4 (Implemented / Tested) | **Model Hub UI & API** | Search/load/unload/settings routes exist in `ui/routes_i18n_vk.py` + `core/veltn_hub.py`. | Covered by `benchmarks/run_all.py`. | Green |
| 5 (Implemented / Tested) | **MCP Client & Server (`POST /mcp`)** | JSON-RPC 2.0 MCP server (`initialize`, `tools/list`, `tools/call`) wired in `ui/routes_i18n_vk.py`. | Covered by `benchmarks/run_all.py`. | Green |
| 6 (Implemented / Tested) | **Plugins & Skills URL Installer** | Skill/plugin installation routes exist in `ui/routes_i18n_vk.py`. | Covered by `benchmarks/run_all.py`. | Green |
| 7 (Implemented / Tested) | **PWA & Local HTTPS** | `/manifest.json`, `/sw.js`, and `core/veltn_https.py` exist. | Covered by `benchmarks/run_all.py`. | Green |
| 8 (Host-Dependent) | **Desktop Installers (NSIS / macOS `.app` / Linux AppImage & `.deb`)** | Packaging templates exist under `packaging/`, but installer binaries must be built on target OS runners. | Automated build matrix in `.github/workflows/ci.yml`. | Pending target OS runner |
| 9 (Host-Dependent) | **Real-GGUF VK Parity & GPU Backends (CUDA/Metal)** | `scripts/vk_real_model_bench.py` and `.github/workflows/real-bench.yml` ready; CUDA/Metal untested without GPU. | Weekly + manual CI workflow added; labeled `experimental` / `untested` until run on real hardware. | Pending connected/GPU runner |
