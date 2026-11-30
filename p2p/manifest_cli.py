from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from p2p.bootstrap import (
    BootstrapManifest,
    RelayEndpoint,
    SeedEndpoint,
    generate_authority_keypair,
    is_literal_ip,
    manifest_from_dict,
    sign_manifest,
    verify_manifest,
)


def _parse_seed(spec: str) -> SeedEndpoint:
    raw = spec.strip()
    peer_id = "12D3KooWSeed000000000000000000000000000000000"
    if "@" in raw:
        peer_id, raw = raw.split("@", 1)
    if raw.startswith("[") and "]:" in raw:
        host, port_s = raw[1:].split("]:", 1)
    elif raw.count(":") == 1:
        host, port_s = raw.split(":", 1)
    else:
        raise ValueError(f"Invalid seed format '{spec}'; expected [peer_id@]ip:port or [peer_id@][ipv6]:port")
    if not is_literal_ip(host):
        raise ValueError(f"Seed host '{host}' must be a literal IPv4 or IPv6 address (DNS-free)")
    port = int(port_s)
    if not (1 <= port <= 65535):
        raise ValueError(f"Seed port {port} out of range 1..65535")
    return SeedEndpoint(peer_id=peer_id, host=host, port=port)


def _parse_relay(spec: str) -> RelayEndpoint:
    raw = spec.strip()
    peer_id = "12D3KooWRelay00000000000000000000000000000000"
    if "@" in raw and not raw.startswith("http"):
        peer_id, raw = raw.split("@", 1)
    dns_free = is_literal_ip(raw.split("://")[-1].split("/")[0].split(":")[0])
    return RelayEndpoint(peer_id=peer_id, endpoint=raw, dns_free=dns_free)


def _cmd_keygen(args: argparse.Namespace) -> int:
    priv_hex, pub_hex = generate_authority_keypair()
    payload = {"signer_id": args.signer_id, "private_key_hex": priv_hex, "public_key_hex": pub_hex}
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    now = time.time()
    seeds = tuple(_parse_seed(s) for s in (args.seed or []))
    relays = tuple(_parse_relay(r) for r in (args.relay or []))
    mirrors = tuple(args.mirror or [])
    manifest = BootstrapManifest(
        network_id=args.network_id,
        version=int(args.version),
        issued_at=now,
        expires_at=now + int(args.ttl_seconds),
        seeds=seeds,
        relays=relays,
        mirrors=mirrors,
        signer_id=args.signer_id,
    )
    signed = sign_manifest(manifest, args.signing_private_key)
    payload = asdict(signed)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    manifest = manifest_from_dict(raw)
    trusted = {manifest.signer_id: args.public_key} if args.signer_id is None else {args.signer_id: args.public_key}
    ok, reason = verify_manifest(
        manifest,
        trusted_public_keys=trusted,
        min_version=int(args.min_version),
        expected_network_id=args.network_id,
    )
    print(json.dumps({"valid": ok, "reason": reason, "version": manifest.version, "network_id": manifest.network_id}, indent=2))
    return 0 if ok else 1


def _cmd_rotate(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    old = manifest_from_dict(raw)
    now = time.time()
    ttl = int(args.ttl_seconds) if args.ttl_seconds is not None else max(60, int(old.expires_at - old.issued_at))
    seeds = tuple(_parse_seed(s) for s in args.seed) if args.seed else old.seeds
    relays = tuple(_parse_relay(r) for r in args.relay) if args.relay else old.relays
    rotated = BootstrapManifest(
        network_id=old.network_id,
        version=old.version + 1,
        issued_at=now,
        expires_at=now + ttl,
        seeds=seeds,
        relays=relays,
        mirrors=old.mirrors,
        signer_id=args.signer_id or old.signer_id,
    )
    signed = sign_manifest(rotated, args.signing_private_key)
    out_path = Path(args.out) if args.out else Path(args.manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(signed), indent=2), encoding="utf-8")
    print(json.dumps({"rotated_to_version": signed.version, "path": str(out_path)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="omniedge-manifest", description="OmniEdge Ed25519 Bootstrap Manifest CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_kg = sub.add_parser("keygen", help="Generate an operator Ed25519 keypair")
    p_kg.add_argument("--signer-id", default="omniedge-root-v1")
    p_kg.add_argument("--out", default=None)

    p_gen = sub.add_parser("generate", help="Generate and Ed25519-sign a bootstrap.json manifest")
    p_gen.add_argument("--network-id", default="omniedge-prod-v1")
    p_gen.add_argument("--version", type=int, default=1)
    p_gen.add_argument("--ttl-seconds", type=int, default=86400)
    p_gen.add_argument("--signer-id", default="omniedge-root-v1")
    p_gen.add_argument("--seed", action="append", default=[], help="Literal IP seed ([peer_id@]ip:port or [ipv6]:port)")
    p_gen.add_argument("--relay", action="append", default=[], help="Relay HTTPS/HTTP URL")
    p_gen.add_argument("--mirror", action="append", default=[], help="Website mirror URL")
    p_gen.add_argument("--signing-private-key", required=True, help="Operator Ed25519 private key hex")
    p_gen.add_argument("--out", default=None, help="Output file path (default: stdout)")

    p_ver = sub.add_parser("verify", help="Verify an Ed25519-signed bootstrap.json manifest")
    p_ver.add_argument("manifest", help="Path to bootstrap.json")
    p_ver.add_argument("--public-key", required=True, help="Trusted Ed25519 public key hex")
    p_ver.add_argument("--signer-id", default=None)
    p_ver.add_argument("--min-version", type=int, default=1)
    p_ver.add_argument("--network-id", default="omniedge-prod-v1")

    p_rot = sub.add_parser("rotate", help="Rotate (increment version & re-sign) an existing manifest")
    p_rot.add_argument("manifest", help="Path to existing bootstrap.json")
    p_rot.add_argument("--signing-private-key", required=True)
    p_rot.add_argument("--signer-id", default=None)
    p_rot.add_argument("--ttl-seconds", type=int, default=None)
    p_rot.add_argument("--seed", action="append", default=[])
    p_rot.add_argument("--relay", action="append", default=[])
    p_rot.add_argument("--out", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "keygen":
        return _cmd_keygen(args)
    if args.command == "generate":
        return _cmd_generate(args)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "rotate":
        return _cmd_rotate(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
