#!/usr/bin/env bash
set -euo pipefail

echo "=== OmniEdge-Nexus Installer & Verification ==="
python3 --version
python3 -m unittest discover -s tests -v
python3 cli/main.py --hal
python3 cli/main.py --status
echo "Installation & verification complete. Launch UI via: python3 cli/main.py --ui --port 8787"
