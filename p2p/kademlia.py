"""Dedicated OmniEdge Kademlia DHT with Ed25519-verified capability hints & peer auth (/p2p/kademlia.py)."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from p2p.bootstrap import OfflineBlockedError, SeedEndpoint
from p2p.identity import (
    DeviceIdentity,
    derive_peer_id,
    verify_peer_challenge,
    verify_signature_with_public_key,
)

OMNIEDGE_KAD_PROTOCOL = "/omniedge/kad/1.0.0"


def xor_distance(peer_a: str, peer_b: str) -> int:
    ha = hashlib.sha256(peer_a.encode("utf-8")).digest()
    hb = hashlib.sha256(peer_b.encode("utf-8")).digest()
    return int.from_bytes(ha, "big") ^ int.from_bytes(hb, "big")


@dataclass(frozen=True)
class PeerContact:
    peer_id: str
    host: str
    port: int
    public_key_hex: str = ""
    last_seen: float = field(default_factory=time.time)


@dataclass(frozen=True)
class SignedCapabilityHint:
    peer_id: str
    public_key_hex: str
    network_id: str
    capabilities: tuple[str, ...]
    host: str
    port: int
    seq: int
    expires_at: float
    signature: str


def _hint_canonical_dict(
    peer_id: str,
    public_key_hex: str,
    network_id: str,
    capabilities: tuple[str, ...],
    host: str,
    port: int,
    seq: int,
    expires_at: float,
) -> dict[str, Any]:
    return {
        "peer_id": peer_id,
        "public_key_hex": public_key_hex,
        "network_id": network_id,
        "capabilities": list(capabilities),
        "host": host,
        "port": port,
        "seq": seq,
        "expires_at": expires_at,
    }


def create_signed_hint(
    identity: DeviceIdentity,
    network_id: str,
    capabilities: tuple[str, ...],
    host: str,
    port: int,
    seq: int,
    ttl_seconds: float = 120.0,
) -> SignedCapabilityHint:
    expires_at = time.time() + ttl_seconds
    payload = _hint_canonical_dict(
        identity.peer_id, identity.public_key_hex, network_id, capabilities, host, port, seq, expires_at
    )
    sig = identity.sign_payload(payload)
    return SignedCapabilityHint(
        peer_id=identity.peer_id,
        public_key_hex=identity.public_key_hex,
        network_id=network_id,
        capabilities=capabilities,
        host=host,
        port=port,
        seq=seq,
        expires_at=expires_at,
        signature=sig,
    )


def verify_signed_hint(
    hint: SignedCapabilityHint,
    expected_network_id: str = "omniedge-prod-v1",
    now: Optional[float] = None,
) -> tuple[bool, str]:
    ts = now if now is not None else time.time()
    if hint.network_id != expected_network_id:
        return False, "Network namespace mismatch."
    if hint.expires_at < ts:
        return False, "Capability hint expired."
    try:
        if derive_peer_id(hint.public_key_hex) != hint.peer_id:
            return False, "Peer ID does not match public key."
    except ValueError:
        return False, "Invalid public key hex."
    payload = _hint_canonical_dict(
        hint.peer_id,
        hint.public_key_hex,
        hint.network_id,
        hint.capabilities,
        hint.host,
        hint.port,
        hint.seq,
        hint.expires_at,
    )
    if not verify_signature_with_public_key(hint.public_key_hex, payload, hint.signature):
        return False, "Invalid Ed25519 capability hint signature."
    return True, "OK"


class KademliaRoutingTable:
    """Bounded XOR routing table + Ed25519-verified capability hint store."""

    def __init__(self, local_peer_id: str, network_id: str = "omniedge-prod-v1", max_peers: int = 256) -> None:
        self.local_peer_id = local_peer_id
        self.network_id = network_id
        self.max_peers = max_peers
        self._peers: dict[str, PeerContact] = {}
        self._hints: dict[str, SignedCapabilityHint] = {}

    def upsert_peer(self, contact: PeerContact) -> None:
        if contact.peer_id == self.local_peer_id:
            return
        if contact.peer_id not in self._peers and len(self._peers) >= self.max_peers:
            oldest = min(self._peers.values(), key=lambda p: p.last_seen)
            self._peers.pop(oldest.peer_id, None)
        self._peers[contact.peer_id] = contact

    def find_closest(self, target_peer_id: str, k: int = 20) -> list[PeerContact]:
        return sorted(self._peers.values(), key=lambda p: xor_distance(target_peer_id, p.peer_id))[:k]

    def put_hint(self, hint: SignedCapabilityHint, now: Optional[float] = None) -> tuple[bool, str]:
        ok, reason = verify_signed_hint(hint, expected_network_id=self.network_id, now=now)
        if not ok:
            return False, reason
        existing = self._hints.get(hint.peer_id)
        if existing and hint.seq <= existing.seq:
            return False, f"Stale capability hint seq {hint.seq} <= {existing.seq}."
        self._hints[hint.peer_id] = hint
        return True, "OK"

    def withdraw_hint(self, peer_id: str) -> None:
        self._hints.pop(peer_id, None)

    def get_active_hints(self, capability: Optional[str] = None, now: Optional[float] = None) -> list[SignedCapabilityHint]:
        ts = now if now is not None else time.time()
        expired = [pid for pid, h in self._hints.items() if h.expires_at < ts]
        for pid in expired:
            self._hints.pop(pid, None)
        out = list(self._hints.values())
        if capability:
            out = [h for h in out if capability in h.capabilities]
        return out


def create_dht_server(
    table: KademliaRoutingTable,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    """Real loopback/LAN HTTP server implementing /omniedge/kad/1.0.0 with Ed25519 peer proof."""

    class _KadHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/kad/join":
                if body.get("network_id") != table.network_id:
                    self._send(HTTPStatus.FORBIDDEN, {"error": "Network mismatch"})
                    return
                peer_id = str(body.get("peer_id", ""))
                pub_hex = str(body.get("public_key_hex", ""))
                sig_hex = str(body.get("auth_signature", ""))
                ts = float(body.get("timestamp", 0.0))
                if abs(time.time() - ts) > 300:
                    self._send(HTTPStatus.UNAUTHORIZED, {"error": "Stale join timestamp"})
                    return
                challenge = json.dumps(
                    {
                        "peer_id": peer_id,
                        "network_id": table.network_id,
                        "host": str(body["host"]),
                        "port": int(body["port"]),
                        "timestamp": ts,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                if not verify_peer_challenge(peer_id, pub_hex, challenge, sig_hex):
                    self._send(HTTPStatus.UNAUTHORIZED, {"error": "Invalid peer key possession proof"})
                    return
                contact = PeerContact(
                    peer_id=peer_id,
                    host=str(body["host"]),
                    port=int(body["port"]),
                    public_key_hex=pub_hex,
                )
                table.upsert_peer(contact)
                closest = [asdict(p) for p in table.find_closest(contact.peer_id, k=10)]
                self._send(HTTPStatus.OK, {"protocol": OMNIEDGE_KAD_PROTOCOL, "peers": closest})
                return
            if self.path == "/kad/put_hint":
                hint = SignedCapabilityHint(
                    peer_id=str(body["peer_id"]),
                    public_key_hex=str(body["public_key_hex"]),
                    network_id=str(body["network_id"]),
                    capabilities=tuple(body["capabilities"]),
                    host=str(body["host"]),
                    port=int(body["port"]),
                    seq=int(body["seq"]),
                    expires_at=float(body["expires_at"]),
                    signature=str(body["signature"]),
                )
                ok, reason = table.put_hint(hint)
                self._send(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, {"stored": ok, "reason": reason})
                return
            if self.path == "/kad/withdraw_hint":
                peer_id = str(body.get("peer_id", ""))
                pub_hex = str(body.get("public_key_hex", ""))
                sig_hex = str(body.get("auth_signature", ""))
                ts = float(body.get("timestamp", 0.0))
                challenge = json.dumps(
                    {"action": "withdraw_hint", "peer_id": peer_id, "timestamp": ts},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                if not verify_peer_challenge(peer_id, pub_hex, challenge, sig_hex):
                    self._send(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized withdraw"})
                    return
                table.withdraw_hint(peer_id)
                self._send(HTTPStatus.OK, {"withdrawn": True})
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), _KadHandler)


class DhtClient:
    """Joins dedicated OmniEdge Kademlia DHT using authenticated Ed25519 peer proof."""

    def __init__(self, identity: DeviceIdentity, table: KademliaRoutingTable) -> None:
        self.identity = identity
        self.table = table

    def join_via_seeds(
        self,
        seeds: list[SeedEndpoint],
        local_host: str,
        local_port: int,
        is_offline: bool = False,
    ) -> dict[str, Any]:
        if is_offline:
            raise OfflineBlockedError("Offline mode blocks DHT join.")
        errors: list[str] = []
        for seed in seeds:
            try:
                host_fmt = f"[{seed.host}]" if ":" in seed.host and not seed.host.startswith("[") else seed.host
                url = f"http://{host_fmt}:{seed.port}/kad/join"
                ts = time.time()
                challenge = json.dumps(
                    {
                        "peer_id": self.identity.peer_id,
                        "network_id": self.table.network_id,
                        "host": local_host,
                        "port": local_port,
                        "timestamp": ts,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                payload = json.dumps(
                    {
                        "network_id": self.table.network_id,
                        "peer_id": self.identity.peer_id,
                        "public_key_hex": self.identity.public_key_hex,
                        "host": local_host,
                        "port": local_port,
                        "timestamp": ts,
                        "auth_signature": self.identity.sign_bytes(challenge),
                    }
                ).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=3) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for p in data.get("peers", []):
                    self.table.upsert_peer(
                        PeerContact(
                            peer_id=p["peer_id"],
                            host=p["host"],
                            port=int(p["port"]),
                            public_key_hex=p.get("public_key_hex", ""),
                        )
                    )
                return {"joined": True, "seed": f"{seed.host}:{seed.port}", "peers_discovered": len(data.get("peers", []))}
            except Exception as exc:
                errors.append(f"{seed.host}:{seed.port} -> {exc}")
        return {"joined": False, "errors": errors}
