#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
export VELTN_DATA_DIR="${VELTN_DATA_DIR:-$(pwd)/.veltn_data}"
echo "============================================================"
echo "  Veltn v1.1.0 - Unified Sovereign AI Engine (Linux / WSL)"
echo "============================================================"
PY_BIN="$(command -v python3 || command -v python || true)"
if [ -z "$PY_BIN" ]; then
  echo "ERROR: Python 3.11+ is required."
  exit 1
fi
"$PY_BIN" -c 'import sys; assert sys.version_info >= (3, 11), f"Python 3.11+ required, found {sys.version}"'
"$PY_BIN" -m ensurepip --upgrade || true
echo "[Veltn] Installing Python dependencies from requirements.txt..."
if ! "$PY_BIN" -m pip install -r requirements.txt; then
  echo "[Veltn] Retrying pip install with --user..."
  if ! "$PY_BIN" -m pip install --user -r requirements.txt; then
    echo "[Veltn] Retrying pip install with --break-system-packages..."
    "$PY_BIN" -m pip install --break-system-packages -r requirements.txt
  fi
fi
exec "$PY_BIN" -m cli.main --desktop "$@"
