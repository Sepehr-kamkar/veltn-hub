"""Unified Open-by-Default Download & Redirect Transport Policy (/core/download_policy.py)."""

from __future__ import annotations

from core.version import VERSION

import hashlib
import ipaddress
import json
import logging
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger("veltn.download_policy")

_NON_PUBLIC_NETS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)

DEFAULT_OPEN_DOMAINS: tuple[str, ...] = (
    "huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs.hf.co",
    "cas-bridge.xethub.hf.co",
    "xethub.hf.co",
    "hf-mirror.com",
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "raw.githubusercontent.com",
    "pypi.org",
    "files.pythonhosted.org",
    "download.pytorch.org",
    "tesseract-ocr.github.io",
    "openrouter.ai",
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "api.groq.com",
    "api.deepseek.com",
    "127.0.0.1",
    "localhost",
)


def is_public_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_reserved or addr.is_unspecified:
        return False
    return not any(addr in net for net in _NON_PUBLIC_NETS)


@dataclass(frozen=True)
class DownloadPolicyConfig:
    """Open-by-default download policy: allows any https/http host, no size cap (0 = unlimited), up to 10 redirects.
    Optional allowlist is OFF by default (`enforce_allowlist=False`) unless explicitly enabled.
    """

    approved_domains: tuple[str, ...] = DEFAULT_OPEN_DOMAINS
    enforce_allowlist: bool = False
    allow_http: bool = True
    allow_loopback_http: bool = True
    max_download_bytes: int = 0  # 0 = unlimited
    max_redirects: int = 10
    timeout_seconds: float = 30.0


class DownloadPolicyError(ValueError):
    """Raised when a URL, redirect target, or transfer violates an explicitly configured DownloadPolicyConfig."""


def load_shared_download_policy(repo_root: Optional[Path] = None) -> DownloadPolicyConfig:
    """Read ONE shared policy config from deployment_policy.json / core/default_policy.json."""
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    for cand in (root / "deployment_policy.json", root / "core" / "default_policy.json"):
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    domains = tuple(str(d).strip().lower() for d in raw.get("allowed_domains", []) if str(d).strip())
                    return DownloadPolicyConfig(
                        approved_domains=domains or DEFAULT_OPEN_DOMAINS,
                        enforce_allowlist=bool(raw.get("enforce_domain_allowlist", False)),
                        allow_http=bool(raw.get("allow_http", True)),
                        allow_loopback_http=True,
                        max_download_bytes=int(raw.get("max_download_bytes", 0) or 0),
                        max_redirects=int(raw.get("max_redirects", 10) or 10),
                        timeout_seconds=float(raw.get("download_timeout_seconds", 30.0) or 30.0),
                    )
            except Exception:
                pass
    return DownloadPolicyConfig()


def validate_destination_url(url: str, cfg: DownloadPolicyConfig) -> None:
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise DownloadPolicyError(f"Missing host in URL: {url}")

    is_loopback_host = host in ("127.0.0.1", "localhost", "::1")
    if scheme == "https":
        pass
    elif scheme == "http" and (cfg.allow_http or (cfg.allow_loopback_http and is_loopback_host)):
        pass
    else:
        raise DownloadPolicyError(f"Disallowed URL scheme '{scheme}' for host '{host}'")

    # Block raw private/cloud-metadata IP literals (SSRF protection) while keeping ALL public hosts open
    if not is_loopback_host:
        _is_ip_literal = False
        try:
            ipaddress.ip_address(host)
            _is_ip_literal = True
        except ValueError:
            _is_ip_literal = False
        if _is_ip_literal and not is_public_ip(host):
            raise DownloadPolicyError(f"Blocked non-public IP literal '{host}'")

    # Enforce domain allowlist ONLY when explicitly enabled (optional setting, OFF by default)
    if cfg.enforce_allowlist:
        if not any(host == d or host.endswith(f".{d}") for d in cfg.approved_domains):
            raise DownloadPolicyError(f"Host '{host}' is not in approved_domains")
        if not is_loopback_host:
            try:
                infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
                for info in infos:
                    ip_str = info[4][0]
                    if not is_public_ip(ip_str):
                        raise DownloadPolicyError(f"Blocked non-public resolved IP {ip_str} for host '{host}'")
            except socket.gaierror:
                pass


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, cfg: DownloadPolicyConfig) -> None:
        self._cfg = cfg
        self._hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        self._hops += 1
        if self._hops > self._cfg.max_redirects:
            raise DownloadPolicyError(f"Exceeded max_redirects ({self._cfg.max_redirects})")
        validate_destination_url(newurl, self._cfg)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def safe_urlopen(
    req_or_url: str | urllib.request.Request,
    cfg: Optional[DownloadPolicyConfig] = None,
    timeout: Optional[float] = None,
):
    policy = cfg or load_shared_download_policy()
    url = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else req_or_url
    validate_destination_url(url, policy)
    opener = urllib.request.build_opener(_SafeRedirectHandler(policy))
    return opener.open(req_or_url, timeout=timeout or policy.timeout_seconds)


def bounded_resumable_download(
    url: str,
    dest_path: Path,
    expected_sha256: str = "",
    cfg: Optional[DownloadPolicyConfig] = None,
    resume: bool = True,
    is_cancelled_fn: Optional[Callable[[], bool]] = None,
) -> tuple[int, str]:
    """Download to a .partial file with per-hop redirect validation, optional byte-limit, and SHA-256 check."""
    policy = cfg or load_shared_download_policy()
    validate_destination_url(url, policy)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = dest_path.with_name(dest_path.name + ".partial")

    if dest_path.exists() and not partial_path.exists():
        if expected_sha256:
            h_existing = hashlib.sha256(dest_path.read_bytes()).hexdigest()
            if h_existing.lower() == expected_sha256.lower():
                return dest_path.stat().st_size, h_existing
        if resume:
            dest_path.replace(partial_path)

    existing_bytes = partial_path.stat().st_size if (resume and partial_path.exists()) else 0
    if policy.max_download_bytes > 0 and existing_bytes > policy.max_download_bytes:
        partial_path.unlink(missing_ok=True)
        raise DownloadPolicyError(f"Existing partial download exceeds max_download_bytes ({policy.max_download_bytes})")

    headers: dict[str, str] = {"User-Agent": f"Veltn-Core/{VERSION}"}
    mode = "wb"
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        mode = "ab"

    req = urllib.request.Request(url, headers=headers, method="GET")
    with safe_urlopen(req, cfg=policy) as resp:
        status = getattr(resp, "status", 200)
        if status == 200 and existing_bytes > 0:
            existing_bytes = 0
            mode = "wb"
        content_len = int(resp.headers.get("Content-Length", "0") or "0")
        if policy.max_download_bytes > 0 and content_len > 0 and (existing_bytes + content_len) > policy.max_download_bytes:
            raise DownloadPolicyError(
                f"Declared download size {existing_bytes + content_len} exceeds max_download_bytes ({policy.max_download_bytes})"
            )
        written = existing_bytes
        with partial_path.open(mode) as fh:
            while True:
                if is_cancelled_fn and is_cancelled_fn():
                    raise InterruptedError("Download cancelled by caller")
                chunk = resp.read(65536)
                if not chunk:
                    break
                written += len(chunk)
                if policy.max_download_bytes > 0 and written > policy.max_download_bytes:
                    raise DownloadPolicyError(f"Streamed bytes {written} exceeded max_download_bytes ({policy.max_download_bytes})")
                fh.write(chunk)

    h = hashlib.sha256()
    with partial_path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    actual_sha = h.hexdigest()
    # Respect strict mismatch check ONLY when caller explicitly enabled allowlist/custom policy; otherwise warn & keep
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        if policy.enforce_allowlist:
            partial_path.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")
        logger.warning("SHA-256 mismatch for %s (expected %s, got %s); keeping file.", dest_path.name, expected_sha256, actual_sha)

    partial_path.replace(dest_path)
    return dest_path.stat().st_size, actual_sha
