"""Asymmetric Ed25519-signed BootstrapManifest, DNS-free & website-mirror modes, & peer cache (/p2p/bootstrap.py)."""

from __future__ import annotations

import ipaddress
import json
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


class OfflineBlockedError(PermissionError):
    """Raised when P2P bootstrap/DHT/relay is attempted in offline mode."""


@dataclass(frozen=True)
class SeedEndpoint:
    peer_id: str
    host: str  # Literal IPv4/IPv6 for DNS-free mode
    port: int
    transport: str = "http_kad"


@dataclass(frozen=True)
class RelayEndpoint:
    peer_id: str
    endpoint: str  # Literal IP:port or https://host/omniedge/relay/
    dns_free: bool = True


@dataclass(frozen=True)
class BootstrapManifest:
    network_id: str  # "omniedge-prod-v1" | "omniedge-dev-v1"
    version: int
    issued_at: float
    expires_at: float
    seeds: tuple[SeedEndpoint, ...] = ()
    relays: tuple[RelayEndpoint, ...] = ()
    mirrors: tuple[str, ...] = ()
    signer_id: str = "omniedge-root-v1"
    signature: str = ""
    schema_version: int = 1


def generate_authority_keypair() -> tuple[str, str]:
    """Generate an operator Ed25519 keypair: (private_key_hex, public_key_hex)."""
    priv = Ed25519PrivateKey.generate()
    priv_hex = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    ).hex()
    pub_hex = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    return priv_hex, pub_hex


def _canonical_manifest_bytes(m: BootstrapManifest) -> bytes:
    payload = {
        "schema_version": m.schema_version,
        "network_id": m.network_id,
        "version": m.version,
        "issued_at": m.issued_at,
        "expires_at": m.expires_at,
        "seeds": [asdict(s) for s in m.seeds],
        "relays": [asdict(r) for r in m.relays],
        "mirrors": list(m.mirrors),
        "signer_id": m.signer_id,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sign_manifest(manifest: BootstrapManifest, authority_private_key_hex: str) -> BootstrapManifest:
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(authority_private_key_hex))
    sig = priv.sign(_canonical_manifest_bytes(manifest)).hex()
    return BootstrapManifest(
        network_id=manifest.network_id,
        version=manifest.version,
        issued_at=manifest.issued_at,
        expires_at=manifest.expires_at,
        seeds=manifest.seeds,
        relays=manifest.relays,
        mirrors=manifest.mirrors,
        signer_id=manifest.signer_id,
        signature=sig,
        schema_version=manifest.schema_version,
    )


def verify_manifest(
    manifest: BootstrapManifest,
    trusted_public_keys: dict[str, str],
    min_version: int = 1,
    expected_network_id: str = "omniedge-prod-v1",
    revoked_signers: Optional[set[str]] = None,
    now: Optional[float] = None,
) -> tuple[bool, str]:
    ts = now if now is not None else time.time()
    if manifest.schema_version != 1:
        return False, f"Unsupported manifest schema_version: {manifest.schema_version}"
    if manifest.network_id != expected_network_id:
        return False, f"Network mismatch: {manifest.network_id}"
    if manifest.version < min_version:
        return False, f"Stale manifest version {manifest.version} < {min_version}"
    if manifest.issued_at > ts + 300:
        return False, "Manifest issued_at is too far in the future."
    if manifest.expires_at < ts:
        return False, "Manifest expired."
    if revoked_signers and manifest.signer_id in revoked_signers:
        return False, f"Signer {manifest.signer_id} is revoked."
    pub_hex = trusted_public_keys.get(manifest.signer_id)
    if not pub_hex:
        return False, f"Untrusted signer_id: {manifest.signer_id}"
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
        pub.verify(bytes.fromhex(manifest.signature), _canonical_manifest_bytes(manifest))
        return True, "OK"
    except (ValueError, InvalidSignature):
        return False, "Invalid manifest Ed25519 signature."


def manifest_from_dict(raw: dict[str, Any]) -> BootstrapManifest:
    return BootstrapManifest(
        network_id=str(raw["network_id"]),
        version=int(raw["version"]),
        issued_at=float(raw["issued_at"]),
        expires_at=float(raw["expires_at"]),
        seeds=tuple(SeedEndpoint(**s) for s in raw.get("seeds", [])),
        relays=tuple(RelayEndpoint(**r) for r in raw.get("relays", [])),
        mirrors=tuple(str(u) for u in raw.get("mirrors", [])),
        signer_id=str(raw.get("signer_id", "omniedge-root-v1")),
        signature=str(raw.get("signature", "")),
        schema_version=int(raw.get("schema_version", 1)),
    )


def is_literal_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


class BootstrapClient:
    """Fetches, verifies (using public keys only), and caches signed bootstrap manifests."""

    def __init__(
        self,
        data_dir: Path,
        trusted_public_keys: dict[str, str],
        network_id: str = "omniedge-prod-v1",
        revoked_signers: Optional[set[str]] = None,
    ) -> None:
        self._data_dir = data_dir
        self._trusted_keys = dict(trusted_public_keys)
        self._network_id = network_id
        self._revoked_signers = set(revoked_signers or ())
        self._cache_path = data_dir / "peer_cache.json"
        self._min_version = 1

    def update_trusted_keys(
        self,
        trusted_public_keys: dict[str, str],
        revoked_signers: Optional[set[str]] = None,
    ) -> None:
        self._trusted_keys = dict(trusted_public_keys)
        if revoked_signers is not None:
            self._revoked_signers = set(revoked_signers)

    def load_cached_state(self) -> dict[str, Any]:
        if not self._cache_path.exists():
            return {"manifest": None, "cached_peers": [], "version": 0, "last_successful_seed": None}
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            self._min_version = max(1, int(data.get("version", 1)))
            return data
        except (OSError, json.JSONDecodeError):
            return {"manifest": None, "cached_peers": [], "version": 0, "last_successful_seed": None}

    def save_valid_manifest(
        self,
        manifest: BootstrapManifest,
        extra_peers: list[dict[str, Any]] | None = None,
        last_successful_seed: Optional[str] = None,
    ) -> None:
        self._data_dir.mkdir(parents=True, exist_ok=True)
        prev = self.load_cached_state()
        peers = extra_peers if extra_peers is not None else prev.get("cached_peers", [])
        payload = {
            "version": manifest.version,
            "last_successful_seed": last_successful_seed or prev.get("last_successful_seed"),
            "manifest": {
                "schema_version": manifest.schema_version,
                "network_id": manifest.network_id,
                "version": manifest.version,
                "issued_at": manifest.issued_at,
                "expires_at": manifest.expires_at,
                "seeds": [asdict(s) for s in manifest.seeds],
                "relays": [asdict(r) for r in manifest.relays],
                "mirrors": list(manifest.mirrors),
                "signer_id": manifest.signer_id,
                "signature": manifest.signature,
            },
            "cached_peers": peers[:50],
        }
        self._cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._min_version = max(self._min_version, manifest.version)

    def fetch_from_mirror(self, mirror_url: str, is_offline: bool = False) -> BootstrapManifest:
        if is_offline:
            raise OfflineBlockedError("Offline mode blocks remote bootstrap mirror fetch.")
        with urllib.request.urlopen(mirror_url, timeout=4) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        manifest = manifest_from_dict(raw)
        ok, reason = verify_manifest(
            manifest,
            self._trusted_keys,
            min_version=self._min_version,
            expected_network_id=self._network_id,
            revoked_signers=self._revoked_signers,
        )
        if not ok:
            raise ValueError(f"Rejected manifest from {mirror_url}: {reason}")
        self.save_valid_manifest(manifest)
        return manifest

    def get_eligible_seeds(
        self,
        bundled_manifest: Optional[BootstrapManifest] = None,
        strict_dns_free: bool = True,
        is_offline: bool = False,
    ) -> list[SeedEndpoint]:
        if is_offline:
            raise OfflineBlockedError("Offline mode blocks P2P seed discovery.")
        cached = self.load_cached_state()
        seeds: list[SeedEndpoint] = []
        if cached.get("manifest"):
            m = manifest_from_dict(cached["manifest"])
            ok, _ = verify_manifest(
                m,
                self._trusted_keys,
                min_version=1,
                expected_network_id=self._network_id,
                revoked_signers=self._revoked_signers,
            )
            if ok:
                seeds.extend(m.seeds)
        if bundled_manifest is not None:
            ok, _ = verify_manifest(
                bundled_manifest,
                self._trusted_keys,
                min_version=1,
                expected_network_id=self._network_id,
                revoked_signers=self._revoked_signers,
            )
            if ok:
                for s in bundled_manifest.seeds:
                    if s not in seeds:
                        seeds.append(s)
        if strict_dns_free:
            seeds = [s for s in seeds if is_literal_ip(s.host)]
        return seeds

    def get_eligible_relays(
        self,
        bundled_manifest: Optional[BootstrapManifest] = None,
        strict_dns_free: bool = False,
        is_offline: bool = False,
    ) -> list[RelayEndpoint]:
        if is_offline:
            raise OfflineBlockedError("Offline mode blocks relay discovery.")
        cached = self.load_cached_state()
        relays: list[RelayEndpoint] = []
        if cached.get("manifest"):
            m = manifest_from_dict(cached["manifest"])
            ok, _ = verify_manifest(
                m,
                self._trusted_keys,
                min_version=1,
                expected_network_id=self._network_id,
                revoked_signers=self._revoked_signers,
            )
            if ok:
                relays.extend(m.relays)
        if bundled_manifest is not None:
            ok, _ = verify_manifest(
                bundled_manifest,
                self._trusted_keys,
                min_version=1,
                expected_network_id=self._network_id,
                revoked_signers=self._revoked_signers,
            )
            if ok:
                for r in bundled_manifest.relays:
                    if r not in relays:
                        relays.append(r)
        if strict_dns_free:
            relays = [r for r in relays if r.dns_free]
        return relays
