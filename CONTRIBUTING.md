# Contributing to Veltn-Core

Thank you for your interest in contributing to **Veltn-Core**!

## Development Setup

1. Clone the repository and verify Python 3.11+:
   ```bash
   python3 scripts/check_version_drift.py
   python3 -m unittest discover -s tests
   ```
2. Run the live C/ASM & token-compression benchmark suite:
   ```bash
   python3 benchmarks/run_all.py
   ```
3. If you modify `native/veltn_core.c`, recompile and verify zero warnings with `gcc`/`clang` and ensure portable fallback paths remain intact for ARM64 and MSVC.
4. Keep new HTTP endpoints modular (follow the pattern in `ui/routes_v1_proxy.py`) and include unit tests under `tests/`.
