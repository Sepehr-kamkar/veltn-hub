"""Persistent Ed25519 DeviceIdentity, Peer ID derivation, and challenge-response auth (/p2p/identity.py)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


def canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def derive_peer_id(public_key_hex: str) -> str:
    digest = hashlib.sha256(bytes.fromhex(public_key_hex)).hexdigest()
    return f"12D3KooW{digest[:36]}"


def verify_signature_with_public_key(public_key_hex: str, data: dict[str, Any] | bytes, sig_hex: str) -> bool:
    if not public_key_hex or not sig_hex:
        return False
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        payload = data if isinstance(data, (bytes, bytearray)) else canonical_json_bytes(data)
        pub.verify(bytes.fromhex(sig_hex), bytes(payload))
        return True
    except (ValueError, InvalidSignature):
        return False


def verify_peer_challenge(peer_id: str, public_key_hex: str, challenge: bytes, sig_hex: str) -> bool:
    """Authenticate an actual peer connection by verifying Peer ID binding + Ed25519 key possession."""
    try:
        if derive_peer_id(public_key_hex) != peer_id:
            return False
    except ValueError:
        return False
    return verify_signature_with_public_key(public_key_hex, challenge, sig_hex)


@dataclass(frozen=True)
class DeviceIdentity:
    peer_id: str
    public_key_hex: str
    private_key_hex: str
    created_at: float
    rotation_seq: int = 1
    key_type: str = "ed25519"
    migrated_from_peer_id: Optional[str] = None

    def sign_bytes(self, payload: bytes) -> str:
        priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(self.private_key_hex))
        return priv.sign(payload).hex()

    def sign_payload(self, data: dict[str, Any]) -> str:
        return self.sign_bytes(canonical_json_bytes(data))

    def verify_with_public_key(self, data: dict[str, Any] | bytes, sig_hex: str) -> bool:
        return verify_signature_with_public_key(self.public_key_hex, data, sig_hex)


def load_or_create_identity(data_dir: Path) -> DeviceIdentity:
    """Load persistent Ed25519 DeviceIdentity, migrating legacy v2.9 HMAC identities if present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    id_path = data_dir / "device_identity.json"
    if id_path.exists():
        raw = json.loads(id_path.read_text(encoding="utf-8"))
        if raw.get("key_type") == "ed25519":
            pub_hex = str(raw["public_key_hex"])
            priv_hex = str(raw["private_key_hex"])
            expected_peer = derive_peer_id(pub_hex)
            if str(raw.get("peer_id")) == expected_peer:
                return DeviceIdentity(
                    peer_id=expected_peer,
                    public_key_hex=pub_hex,
                    private_key_hex=priv_hex,
                    created_at=float(raw["created_at"]),
                    rotation_seq=int(raw.get("rotation_seq", 1)),
                    key_type="ed25519",
                    migrated_from_peer_id=raw.get("migrated_from_peer_id"),
                )
        # Migrate legacy v2.9 HMAC identity safely without losing backup
        old_peer = str(raw.get("peer_id", ""))
        bak_path = data_dir / "device_identity.v29.bak.json"
        if not bak_path.exists():
            bak_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            try:
                os.chmod(bak_path, 0o600)
            except OSError:
                pass
        return _generate_and_save(
            id_path,
            rotation_seq=int(raw.get("rotation_seq", 1)) + 1,
            migrated_from_peer_id=old_peer or None,
        )
    return _generate_and_save(id_path, rotation_seq=1)


def rotate_identity(data_dir: Path) -> DeviceIdentity:
    id_path = data_dir / "device_identity.json"
    seq = 1
    prev_peer = None
    if id_path.exists():
        try:
            raw = json.loads(id_path.read_text(encoding="utf-8"))
            seq = int(raw.get("rotation_seq", 1)) + 1
            prev_peer = raw.get("peer_id")
        except (OSError, json.JSONDecodeError):
            pass
    return _generate_and_save(id_path, rotation_seq=seq, migrated_from_peer_id=prev_peer)


def _generate_and_save(
    id_path: Path,
    rotation_seq: int,
    migrated_from_peer_id: Optional[str] = None,
) -> DeviceIdentity:
    priv = Ed25519PrivateKey.generate()
    priv_bytes = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_bytes = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    pub_hex = pub_bytes.hex()
    priv_hex = priv_bytes.hex()
    ident = DeviceIdentity(
        peer_id=derive_peer_id(pub_hex),
        public_key_hex=pub_hex,
        private_key_hex=priv_hex,
        created_at=time.time(),
        rotation_seq=rotation_seq,
        key_type="ed25519",
        migrated_from_peer_id=migrated_from_peer_id,
    )
    tmp = id_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "key_type": ident.key_type,
                "peer_id": ident.peer_id,
                "public_key_hex": ident.public_key_hex,
                "private_key_hex": ident.private_key_hex,
                "created_at": ident.created_at,
                "rotation_seq": ident.rotation_seq,
                "migrated_from_peer_id": ident.migrated_from_peer_id,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(id_path)
    return ident
