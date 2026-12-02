"""Authenticated & E2E-encrypted direct/forced-relay transport and identity-bound RelayServer (/p2p/relay.py)."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from p2p.bootstrap import OfflineBlockedError
from p2p.identity import (
    DeviceIdentity,
    canonical_json_bytes,
    derive_peer_id,
    verify_peer_challenge,
    verify_signature_with_public_key,
)


def derive_x25519_keypair(identity: DeviceIdentity) -> tuple[X25519PrivateKey, str]:
    """Derive a deterministic X25519 keypair from the device's Ed25519 private seed."""
    seed = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"omniedge-x25519-salt-v1",
        info=b"omniedge-x25519-keypair",
    ).derive(bytes.fromhex(identity.private_key_hex))
    priv = X25519PrivateKey.from_private_bytes(seed)
    pub_hex = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    return priv, pub_hex


def seal_peer_envelope(
    sender_identity: DeviceIdentity,
    recipient_peer_id: str,
    recipient_x25519_pub_hex: str,
    plaintext_payload: dict[str, Any],
) -> dict[str, Any]:
    """E2E-encrypt with ephemeral X25519 + ChaCha20Poly1305 and sign with sender Ed25519 key."""
    eph_priv = X25519PrivateKey.generate()
    eph_pub_hex = eph_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    shared = eph_priv.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(recipient_x25519_pub_hex)))
    sym_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=bytes.fromhex(eph_pub_hex),
        info=b"omniedge-e2e-chacha20poly1305-v1",
    ).derive(shared)
    nonce = os.urandom(12)
    ts = time.time()
    aad = canonical_json_bytes(
        {
            "sender_peer_id": sender_identity.peer_id,
            "recipient_peer_id": recipient_peer_id,
            "eph_pub_hex": eph_pub_hex,
            "timestamp": ts,
        }
    )
    ct = ChaCha20Poly1305(sym_key).encrypt(nonce, canonical_json_bytes(plaintext_payload), aad)
    envelope_body = {
        "v": 1,
        "sender_peer_id": sender_identity.peer_id,
        "sender_public_key_hex": sender_identity.public_key_hex,
        "recipient_peer_id": recipient_peer_id,
        "eph_pub_hex": eph_pub_hex,
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
        "timestamp": ts,
    }
    envelope_body["signature"] = sender_identity.sign_payload(envelope_body)
    return envelope_body


def open_peer_envelope(
    recipient_identity: DeviceIdentity,
    envelope: dict[str, Any],
    expected_sender_peer_id: Optional[str] = None,
) -> dict[str, Any]:
    """Verify Ed25519 sender identity and decrypt ChaCha20Poly1305 E2E payload."""
    sender_peer_id = str(envelope.get("sender_peer_id", ""))
    sender_pub_hex = str(envelope.get("sender_public_key_hex", ""))
    recipient_peer_id = str(envelope.get("recipient_peer_id", ""))
    if recipient_peer_id != recipient_identity.peer_id:
        raise ValueError("Envelope recipient_peer_id mismatch.")
    if expected_sender_peer_id and sender_peer_id != expected_sender_peer_id:
        raise ValueError("Unexpected sender_peer_id.")
    if derive_peer_id(sender_pub_hex) != sender_peer_id:
        raise ValueError("Sender Peer ID does not match public key.")

    sig = str(envelope.get("signature", ""))
    unsigned = {k: v for k, v in envelope.items() if k != "signature"}
    if not verify_signature_with_public_key(sender_pub_hex, unsigned, sig):
        raise ValueError("Invalid sender Ed25519 envelope signature.")

    eph_pub_hex = str(envelope["eph_pub_hex"])
    nonce = base64.b64decode(str(envelope["nonce_b64"]))
    ct = base64.b64decode(str(envelope["ciphertext_b64"]))
    ts = float(envelope["timestamp"])

    rec_x_priv, _ = derive_x25519_keypair(recipient_identity)
    shared = rec_x_priv.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(eph_pub_hex)))
    sym_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=bytes.fromhex(eph_pub_hex),
        info=b"omniedge-e2e-chacha20poly1305-v1",
    ).derive(shared)
    aad = canonical_json_bytes(
        {
            "sender_peer_id": sender_peer_id,
            "recipient_peer_id": recipient_peer_id,
            "eph_pub_hex": eph_pub_hex,
            "timestamp": ts,
        }
    )
    plaintext_bytes = ChaCha20Poly1305(sym_key).decrypt(nonce, ct, aad)
    return json.loads(plaintext_bytes.decode("utf-8"))


class RelayServer:
    """Identity-bound blind relay server with reservation TTL, replay protection, and resource limits."""

    def __init__(
        self,
        max_payload_bytes: int = 262144,
        max_concurrent: int = 32,
        max_frames_per_peer: int = 64,
        reservation_ttl_seconds: float = 300.0,
    ) -> None:
        self.max_payload_bytes = max_payload_bytes
        self.max_concurrent = max_concurrent
        self.max_frames_per_peer = max_frames_per_peer
        self.reservation_ttl_seconds = reservation_ttl_seconds
        self._lock = threading.Lock()
        self._queues: dict[str, deque[dict[str, Any]]] = {}
        self._reservations: dict[str, float] = {}
        self._seen_nonces: dict[str, float] = {}
        self._total_relayed = 0

    def _prune_locked(self, now: float) -> None:
        expired_res = [pid for pid, exp in self._reservations.items() if exp < now]
        for pid in expired_res:
            self._reservations.pop(pid, None)
        expired_nonces = [n for n, exp in self._seen_nonces.items() if exp < now]
        for n in expired_nonces:
            self._seen_nonces.pop(n, None)

    def _check_replay_locked(self, nonce: str, ts: float, now: float) -> bool:
        if abs(now - ts) > 300:
            return False
        if not nonce or nonce in self._seen_nonces:
            return False
        self._seen_nonces[nonce] = now + 300
        return True

    def reserve(self, peer_id: str, public_key_hex: str, ts: float, nonce: str, auth_sig: str) -> tuple[bool, str]:
        now = time.time()
        challenge = canonical_json_bytes({"action": "reserve", "peer_id": peer_id, "timestamp": ts, "nonce": nonce})
        if not verify_peer_challenge(peer_id, public_key_hex, challenge, auth_sig):
            return False, "Invalid peer key possession proof."
        with self._lock:
            self._prune_locked(now)
            if not self._check_replay_locked(nonce, ts, now):
                return False, "Replay or stale timestamp."
            if peer_id not in self._reservations and len(self._reservations) >= self.max_concurrent:
                return False, "Relay reservation capacity reached."
            self._reservations[peer_id] = now + self.reservation_ttl_seconds
            return True, "OK"

    def enqueue_authenticated_frame(
        self,
        sender_peer_id: str,
        sender_pub_hex: str,
        target_peer_id: str,
        frame: dict[str, Any],
        ts: float,
        nonce: str,
        auth_sig: str,
    ) -> tuple[bool, str]:
        now = time.time()
        challenge = canonical_json_bytes(
            {
                "action": "send",
                "sender_peer_id": sender_peer_id,
                "target_peer_id": target_peer_id,
                "timestamp": ts,
                "nonce": nonce,
            }
        )
        if not verify_peer_challenge(sender_peer_id, sender_pub_hex, challenge, auth_sig):
            return False, "Invalid sender key possession proof."
        raw = json.dumps(frame).encode("utf-8")
        if len(raw) > self.max_payload_bytes:
            return False, "Payload exceeds relay max_payload_bytes."
        with self._lock:
            self._prune_locked(now)
            if not self._check_replay_locked(nonce, ts, now):
                return False, "Replay or stale timestamp."
            q = self._queues.setdefault(target_peer_id, deque(maxlen=self.max_frames_per_peer))
            if len(q) >= self.max_frames_per_peer:
                return False, "Target peer relay buffer full."
            q.append(frame)
            self._total_relayed += 1
            return True, "OK"

    def drain_authenticated_frames(
        self, peer_id: str, public_key_hex: str, ts: float, nonce: str, auth_sig: str
    ) -> tuple[bool, list[dict[str, Any]], str]:
        now = time.time()
        challenge = canonical_json_bytes({"action": "poll", "peer_id": peer_id, "timestamp": ts, "nonce": nonce})
        if not verify_peer_challenge(peer_id, public_key_hex, challenge, auth_sig):
            return False, [], "Unauthorized recipient poll."
        with self._lock:
            self._prune_locked(now)
            if not self._check_replay_locked(nonce, ts, now):
                return False, [], "Replay or stale timestamp."
            q = self._queues.get(peer_id)
            if not q:
                return True, [], "OK"
            frames = list(q)
            q.clear()
            return True, frames, "OK"

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._prune_locked(time.time())
            return {
                "active_queues": len(self._queues),
                "active_reservations": len(self._reservations),
                "total_relayed": self._total_relayed,
            }


def create_relay_http_server(relay: RelayServer, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Authenticated blind relay HTTP server (unauthenticated mailbox endpoints removed)."""

    class _RelayHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/omniedge/relay/health", "/health"):
                self._send(HTTPStatus.OK, {"ok": True, "relay": relay.stats()})
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            if n > relay.max_payload_bytes + 8192:
                self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request too large"})
                return
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/omniedge/relay/reserve":
                ok, reason = relay.reserve(
                    peer_id=str(body.get("peer_id", "")),
                    public_key_hex=str(body.get("public_key_hex", "")),
                    ts=float(body.get("timestamp", 0.0)),
                    nonce=str(body.get("nonce", "")),
                    auth_sig=str(body.get("auth_signature", "")),
                )
                self._send(HTTPStatus.OK if ok else HTTPStatus.UNAUTHORIZED, {"reserved": ok, "reason": reason})
                return
            if self.path == "/omniedge/relay/send":
                ok, reason = relay.enqueue_authenticated_frame(
                    sender_peer_id=str(body.get("sender_peer_id", "")),
                    sender_pub_hex=str(body.get("sender_public_key_hex", "")),
                    target_peer_id=str(body.get("target_peer_id", "")),
                    frame=dict(body.get("frame", {})),
                    ts=float(body.get("timestamp", 0.0)),
                    nonce=str(body.get("nonce", "")),
                    auth_sig=str(body.get("auth_signature", "")),
                )
                code = HTTPStatus.OK if ok else (HTTPStatus.UNAUTHORIZED if "proof" in reason or "Replay" in reason else HTTPStatus.TOO_MANY_REQUESTS)
                self._send(code, {"relayed": ok, "reason": reason})
                return
            if self.path == "/omniedge/relay/poll":
                ok, frames, reason = relay.drain_authenticated_frames(
                    peer_id=str(body.get("peer_id", "")),
                    public_key_hex=str(body.get("public_key_hex", "")),
                    ts=float(body.get("timestamp", 0.0)),
                    nonce=str(body.get("nonce", "")),
                    auth_sig=str(body.get("auth_signature", "")),
                )
                self._send(HTTPStatus.OK if ok else HTTPStatus.UNAUTHORIZED, {"frames": frames, "reason": reason})
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), _RelayHandler)


class PeerTransport:
    """Direct-first, authenticated, E2E-encrypted peer transport with forced-relay fallback."""

    def __init__(self, identity: DeviceIdentity) -> None:
        self.identity = identity
        self.local_peer_id = identity.peer_id
        self.state = "idle"
        self.last_transport_used: Optional[str] = None

    def _auth_headers_and_meta(self, action: str, **extra: Any) -> dict[str, Any]:
        ts = time.time()
        nonce = os.urandom(12).hex()
        payload = {"action": action, "timestamp": ts, "nonce": nonce, **extra}
        sig = self.identity.sign_bytes(canonical_json_bytes(payload))
        return {"timestamp": ts, "nonce": nonce, "auth_signature": sig}

    def reserve_relay(self, relay_url: str, is_offline: bool = False) -> bool:
        if is_offline:
            raise OfflineBlockedError("Offline mode blocks relay reservation.")
        meta = self._auth_headers_and_meta("reserve", peer_id=self.identity.peer_id)
        body = {
            "peer_id": self.identity.peer_id,
            "public_key_hex": self.identity.public_key_hex,
            **meta,
        }
        req = urllib.request.Request(
            f"{relay_url.rstrip('/')}/reserve",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            return bool(json.loads(resp.read().decode("utf-8")).get("reserved"))

    def poll_relay(self, relay_url: str, is_offline: bool = False) -> list[dict[str, Any]]:
        if is_offline:
            raise OfflineBlockedError("Offline mode blocks relay polling.")
        meta = self._auth_headers_and_meta("poll", peer_id=self.identity.peer_id)
        body = {
            "peer_id": self.identity.peer_id,
            "public_key_hex": self.identity.public_key_hex,
            **meta,
        }
        req = urllib.request.Request(
            f"{relay_url.rstrip('/')}/poll",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            return list(json.loads(resp.read().decode("utf-8")).get("frames", []))

    def send_frame(
        self,
        target_peer_id: str,
        frame: dict[str, Any],
        direct_url: Optional[str] = None,
        relay_url: Optional[str] = None,
        force_relay: bool = False,
        is_offline: bool = False,
    ) -> dict[str, Any]:
        if is_offline:
            raise OfflineBlockedError("Offline mode blocks peer/relay transport.")

        if direct_url and not force_relay:
            try:
                req = urllib.request.Request(
                    direct_url,
                    data=json.dumps(frame).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2) as resp:
                    self.state = "direct"
                    self.last_transport_used = "direct"
                    return {"ok": True, "transport": "direct", "response": json.loads(resp.read().decode("utf-8"))}
            except Exception:
                self.state = "reconnecting"

        if relay_url:
            try:
                meta = self._auth_headers_and_meta(
                    "send",
                    sender_peer_id=self.identity.peer_id,
                    target_peer_id=target_peer_id,
                )
                payload = {
                    "sender_peer_id": self.identity.peer_id,
                    "sender_public_key_hex": self.identity.public_key_hex,
                    "target_peer_id": target_peer_id,
                    "frame": frame,
                    **meta,
                }
                req = urllib.request.Request(
                    f"{relay_url.rstrip('/')}/send",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("relayed"):
                        self.state = "relayed"
                        self.last_transport_used = "relayed"
                        return {"ok": True, "transport": "relayed"}
            except Exception:
                pass

        self.state = "unavailable"
        self.last_transport_used = None
        return {"ok": False, "transport": "unavailable"}
