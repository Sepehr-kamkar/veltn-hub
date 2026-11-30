"""Veltn Core v1.1.0 — Local HTTPS Certificate Generator for LAN / Docker Microphone Access (/core/veltn_https.py)."""

from __future__ import annotations

import datetime
import ipaddress
import shutil
import socket
import ssl
import subprocess
from pathlib import Path
from typing import Any


def _detect_local_ips() -> list[str]:
    ips = {"127.0.0.1"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip:
                ips.add(ip)
    except Exception:
        pass
    return sorted(ips)


def ensure_local_https_certs(data_dir: Path) -> dict[str, Any]:
    """Ensure a valid local TLS cert + key exist for HTTPS microphone access on LAN/Docker.
    Prefers `mkcert` if installed, otherwise generates a 365-day self-signed SAN certificate via `cryptography`.
    """
    cert_dir = Path(data_dir) / "certs"
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "veltn_cert.pem"
    key_path = cert_dir / "veltn_key.pem"

    if cert_path.is_file() and key_path.is_file() and cert_path.stat().st_size > 200 and key_path.stat().st_size > 200:
        return {"ok": True, "method": "cached", "cert_path": str(cert_path), "key_path": str(key_path)}

    ips = _detect_local_ips()
    mkcert = shutil.which("mkcert")
    if mkcert:
        try:
            proc = subprocess.run(
                [mkcert, "-cert-file", str(cert_path), "-key-file", str(key_path), "localhost", "::1", *ips],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and cert_path.is_file() and key_path.is_file():
                return {"ok": True, "method": "mkcert", "cert_path": str(cert_path), "key_path": str(key_path)}
        except Exception:
            pass

    # Fallback: pure-Python cryptography self-signed SAN certificate
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, "Veltn Core Local HTTPS"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Veltn Core"),
        ])
        san_entries: list[x509.GeneralName] = [x509.DNSName("localhost")]
        for ip in ips:
            try:
                san_entries.append(x509.IPAddress(ipaddress.ip_address(ip)))
            except ValueError:
                pass
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .sign(key, hashes.SHA256())
        )
        key_path.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        return {"ok": True, "method": "self_signed_cryptography", "cert_path": str(cert_path), "key_path": str(key_path), "sans": ["localhost", *ips]}
    except Exception as exc:
        return {"ok": False, "error": f"Failed to generate local HTTPS cert: {exc}"}


def build_ssl_context(data_dir: Path) -> ssl.SSLContext | None:
    res = ensure_local_https_certs(data_dir)
    if not res.get("ok"):
        return None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=res["cert_path"], keyfile=res["key_path"])
    return ctx
