#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "=============================================================="
echo "  Veltn Commercial Closed-Source Builder (macOS / Linux Binary)"
echo "=============================================================="
PYTHON_BIN="$(command -v python3 || command -v python)"
if ! "$PYTHON_BIN" -c "import nuitka" >/dev/null 2>&1; then
  echo "Installing Nuitka compiler on build machine..."
  "$PYTHON_BIN" -m pip install --upgrade nuitka ordered-set zstandard
fi
"$PYTHON_BIN" scripts/build_closed_source_release.py
