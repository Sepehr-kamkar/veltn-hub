#!/bin/bash
set -euo pipefail
python3 -m cli.main --desktop --data-dir "$HOME/.omniedge_nexus"
