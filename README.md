![Veltn-Core v1.1.0 Architecture & Benchmarks](docs/veltn_architecture_bench.svg)

# Veltn-Core v1.1.0 — Sovereign Local+Cloud AI Runtime & Token-Saving Proxy

**Veltn-Core v1.1.0** is a zero-dependency, local-first AI platform and **drop-in OpenAI-compatible token-saving proxy** powered by a single compiled **39-routine pure-C + x86-64 Inline Assembly kernel** (`native/veltn_core.c`).

Point Cursor, VS Code, Cline, Continue, or any OpenAI SDK client to `http://127.0.0.1:8787/v1` and get automatic **Prefix-Cache-Safe C/ASM context compression**, **local O(1) semantic caching**, **smart Local GGUF (`llama-server` + Speculative Decoding) + Online Multi-AI relay**, **Agent Center**, **Live Voice**, and an **Eval-Gated Model Forge** — with zero Docker, Node.js, or external vector DB required.

## Quick Start (1 Click)

- **Windows:** Extract `Veltn-Core-v1.1.0.zip` and double-click `Start_Veltn.cmd`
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

Run `python3 benchmarks/run_all.py` on your own machine to verify live C/ASM throughput and token savings:

| Benchmark | Measured Result (x86-64 AVX2/FMA) |
| :--- | :--- |
| Inline ASM AVX2 Dot (`veltn_asm_dot_f32_avx2`, 4096 f32) | **1.69 µs** |
| Two-Stage 1-bit POPCNT → Float32 Re-rank (512×128) | **0.08 ms** (32× less RAM) |
| Native C HNSW Beam-Search | **63.7 µs** |
| BitNet 1.58-bit Ternary Matvec (64×256) | **190.1 µs** (16× less RAM) |
| MoE Top-2 of 64 Experts Router | **30.1 µs** |
| C RTK ANSI Stripper Throughput | **305.9 MB/s** |
| C RTK Log Line Dedup (400 lines) | **38.8 µs** |
| C LLMLingua Prompt Pruner | **67.5 µs** |
| RTK Pytest Output Token Reduction | **96.5%** |
| Prefix-Safe Context Token Reduction | **96.21%** (Prefix Preserved) |

## Security & Deployment Note

By default, Veltn ships in **`policy_mode = "open"`** for single-user local workstations (local shell execution and self-upgrade enabled). Before exposing Veltn on a LAN or Docker server, switch **Settings → Permissions → Policy Mode** to **`Standard (Guarded)`** and enable HTTPS (`VELTN_HTTPS=1`).

## License

Apache License 2.0 — see `LICENSE`.
