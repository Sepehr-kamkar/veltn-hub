from __future__ import annotations

import argparse
import signal
import threading
from pathlib import Path

from p2p.identity import DeviceIdentity, load_or_create_identity
from p2p.kademlia import KademliaRoutingTable, create_dht_server
from p2p.relay import RelayServer, create_relay_http_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniEdge-Nexus VPS Bootstrap & Relay Node")
    parser.add_argument("--mode", choices=["bootstrap", "relay", "both"], default="both")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--dht-port", type=int, default=41001)
    parser.add_argument("--relay-port", type=int, default=41002)
    parser.add_argument("--network-id", default="omniedge-prod-v1")
    parser.add_argument("--data-dir", default="/var/lib/omniedge-relay")
    parser.add_argument("--max-payload-bytes", type=int, default=262144)
    parser.add_argument("--max-concurrent", type=int, default=32)
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    identity: DeviceIdentity = load_or_create_identity(data_dir)

    servers = []
    if args.mode in {"bootstrap", "both"}:
        table = KademliaRoutingTable(local_peer_id=identity.peer_id, network_id=args.network_id)
        dht_srv = create_dht_server(table, host=args.host, port=args.dht_port)
        servers.append(dht_srv)
        threading.Thread(target=dht_srv.serve_forever, daemon=True).start()
        print(f"[omniedge-node] DHT bootstrap listening on {args.host}:{args.dht_port} (peer_id={identity.peer_id})")

    if args.mode in {"relay", "both"}:
        relay_core = RelayServer(max_payload_bytes=args.max_payload_bytes, max_concurrent=args.max_concurrent)
        relay_srv = create_relay_http_server(relay_core, host=args.host, port=args.relay_port)
        servers.append(relay_srv)
        threading.Thread(target=relay_srv.serve_forever, daemon=True).start()
        print(f"[omniedge-node] Blind relay listening on {args.host}:{args.relay_port}")

    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    stop_event.wait()

    for srv in servers:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
