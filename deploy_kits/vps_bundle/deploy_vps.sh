#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-start}"
MODE="${2:-both}"
INSTALL_DIR="${INSTALL_DIR:-/opt/omniedge-nexus}"
DATA_DIR="${DATA_DIR:-/var/lib/omniedge-relay}"
PID_FILE="${DATA_DIR}/omniedge-node.pid"
HEALTH_URL="http://127.0.0.1:${RELAY_PORT:-41002}/omniedge/relay/health"

case "$ACTION" in
  install)
    mkdir -p "$DATA_DIR"
    chmod 700 "$DATA_DIR"
    echo "Installed OmniEdge VPS node data directory at $DATA_DIR"
    ;;
  start)
    mkdir -p "$DATA_DIR"
    python3 "$(dirname "$0")/omniedge_relay_node.py" \
      --mode "$MODE" \
      --host "${HOST:-0.0.0.0}" \
      --dht-port "${DHT_PORT:-41001}" \
      --relay-port "${RELAY_PORT:-41002}" \
      --network-id "${NETWORK_ID:-omniedge-prod-v1}" \
      --data-dir "$DATA_DIR" &
    echo $! > "$PID_FILE"
    echo "Started OmniEdge VPS node (pid=$(cat "$PID_FILE"), mode=$MODE)"
    ;;
  stop)
    if [[ -f "$PID_FILE" ]]; then
      kill "$(cat "$PID_FILE")" 2>/dev/null || true
      rm -f "$PID_FILE"
      echo "Stopped OmniEdge VPS node."
    fi
    ;;
  health)
    python3 -c "import urllib.request; print(urllib.request.urlopen('$HEALTH_URL', timeout=3).read().decode())"
    ;;
  uninstall)
    "$0" stop || true
    rm -rf "$DATA_DIR"
    echo "Uninstalled OmniEdge VPS node data directory ($DATA_DIR)."
    ;;
  *)
    echo "Usage: $0 {install|start|stop|health|uninstall} [bootstrap|relay|both]" >&2
    exit 1
    ;;
esac
