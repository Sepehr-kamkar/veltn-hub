# OmniEdge-Nexus v2.9.0 — P2P Discovery, Relay & Operator Guide

## Architecture Overview

OmniEdge-Nexus v2.9.0 separates **discovery**, **connectivity**, and **task authority**:

1. **Discovery (`p2p/identity.py`, `p2p/bootstrap.py`, `p2p/kademlia.py`)**
   - Every installation generates a persistent cryptographic `DeviceIdentity` (`12D3KooW...` Peer ID) stored with `0600` permissions in `device_identity.json` and supports key rotation (`rotate_identity`).
   - Dedicated Kademlia DHT (`/omniedge/kad/1.0.0`) with strict network isolation (`omniedge-prod-v1` vs `omniedge-dev-v1`) and bounded routing tables (`max_peers=256`).
   - Signed `BootstrapManifest` (`/.well-known/omniedge/bootstrap.json`) with version anti-rollback, TTL expiration, and DNS-free literal IPv4/IPv6 seed filtering (`is_literal_ip`).
   - Signed capability hints (`SignedCapabilityHint`) with explicit withdrawal (`withdraw_hint`) when contribution stops.

2. **Connectivity (`p2p/relay.py`)**
   - `PeerTransport` attempts direct peer delivery first and falls back (or forces via `force_relay=True`) to a blind `RelayServer` (`/omniedge/relay/send`, `/omniedge/relay/poll`, `/omniedge/relay/health`).
   - Relays enforce payload and concurrency bounds without inspecting task plaintext or exposing desktop UI/admin APIs.

3. **Task Authority & Offline Protection (`core/orchestrator.py`, `compute/coordinator.py`)**
   - `OfflineBlockedError` strictly blocks bootstrap mirrors, seed lookups, DHT joins, and relay transport when `is_offline=True`, while local Work continues uninterrupted.
   - Public volunteer contribution defaults to `Off` (`public_contribution_default: false`).

## Operator Deployment Kits (`deploy_kits/`)

- **Profile A (`deploy_kits/static_mirror/`)**: Host `/.well-known/omniedge/bootstrap.json` on any static website (cPanel, WordPress, Nginx, Apache, S3, GitHub Pages).
- **Profile B (`deploy_kits/https_reverse_proxy/`)**: Nginx and Caddy HTTPS reverse proxy configurations for `/omniedge/relay/` and `/.well-known/omniedge/bootstrap.json`.
- **Profile C (`deploy_kits/vps_bundle/`)**: Standalone `omniedge_relay_node.py` (`--mode bootstrap|relay|both`), `docker-compose.relay.yml`, `omniedge-relay.service`, and `deploy_vps.sh`.
- **Manifest CLI (`omniedge-manifest`)**: Generate, verify, and rotate signed manifests via `p2p/manifest_cli.py`.
