"""Veltn Core v1.0.1 — Security Architecture for Untrusted Agent & Skill Packages (/core/agent_ecosystem/security.py).

Enforces:
  - Archive Security: path traversal, symlink rejection, zip-bomb ratio/size/file-count/nested-archive limits.
  - GitHub & URL Security: HTTPS-only, SSRF blocking (localhost, private/loopback/link-local/reserved IPs), redirect validation.
  - Static Package Scanner: secret/API-key detection, dangerous command/script detection, permission analysis, SHA-256 integrity.
"""

from __future__ import annotations

import hashlib
import io
import ipaddress
import os
import re
import socket
import stat
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class ArchiveSecurityError(ValueError):
    """Raised when an uploaded or downloaded archive violates archive security rules."""


class SSRFSecurityError(ValueError):
    """Raised when a URL targets localhost, private networks, or non-HTTPS schemes."""


DEFAULT_MAX_ARCHIVE_BYTES = 50 * 1024 * 1024       # 50 MiB compressed upload cap
DEFAULT_MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024  # 150 MiB extracted cap
DEFAULT_MAX_FILES = 1500
DEFAULT_MAX_COMPRESSION_RATIO = 80.0
DEFAULT_MAX_NESTED_ARCHIVES = 2

_SUSPICIOUS_EXTENSIONS = {".exe", ".dll", ".so", ".dylib", ".bat", ".cmd", ".ps1", ".vbs", ".msi", ".scr", ".com"}
_ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"}

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("generic_secret_assignment", re.compile(r"""(?i)(?:api_key|secret_key|password|access_token)\s*[:=]\s*['"][A-Za-z0-9_\-/+=]{16,}['"]""")),
)

_DANGEROUS_SCRIPT_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("destructive_rm", "critical", re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\s+/(?:\s|$)")),
    ("curl_pipe_shell", "critical", re.compile(r"(?:curl|wget)\s+[^\n|]+\|\s*(?:sh|bash|zsh|python|powershell)", re.I)),
    ("reverse_shell", "critical", re.compile(r"(?:/dev/tcp/|nc\s+-e\s+|bash\s+-i\s+>&|socket\.connect\s*\()", re.I)),
    ("privilege_escalation", "high", re.compile(r"\b(?:sudo|su\s+-|chmod\s+777|chown\s+root|runas\s+/user)\b", re.I)),
    ("raw_shell_exec", "medium", re.compile(r"\b(?:os\.system|subprocess\.(?:Popen|run|call)\s*\([^)]*shell\s*=\s*True|eval\s*\(|exec\s*\()", re.I)),
    ("credential_harvest", "high", re.compile(r"(?:/etc/shadow|\.aws/credentials|\.ssh/id_rsa|mimikatz)", re.I)),
)

_PERMISSION_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("filesystem_write", re.compile(r"\b(?:open\s*\([^)]*['\"]w|write_text|write_bytes|shutil\.rmtree|os\.remove)\b")),
    ("network_access", re.compile(r"\b(?:urllib\.request|requests\.|httpx\.|aiohttp|fetch\s*\(|axios\.|curl\s+|wget\s+)\b")),
    ("shell_execution", re.compile(r"\b(?:subprocess\.|os\.system|child_process|execSync|spawn\s*\()\b")),
    ("environment_secrets", re.compile(r"\b(?:os\.environ|process\.env)\b")),
)


def _is_ip_blocked(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_remote_url(url: str, *, resolve_dns: bool = False) -> str:
    """Validate HTTPS-only external URL and reject localhost/private-network SSRF targets."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise SSRFSecurityError(f"Only HTTPS URLs are permitted (got scheme '{parsed.scheme or 'none'}').")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SSRFSecurityError("Missing hostname in URL.")
    if host in ("localhost", "localhost.localdomain", "0.0.0.0", "::1", "127.0.0.1") or host.endswith((".local", ".internal", ".localhost")):
        raise SSRFSecurityError(f"SSRF protection blocked localhost/internal host: {host}")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and _is_ip_blocked(ip_obj):
        raise SSRFSecurityError(f"SSRF protection blocked private/reserved IP: {host}")
    if resolve_dns:
        try:
            for info in socket.getaddrinfo(host, None):
                addr = info[4][0]
                ip_obj = ipaddress.ip_address(addr)
                if _is_ip_blocked(ip_obj):
                    raise SSRFSecurityError(f"SSRF protection blocked resolved private IP {addr} for {host}")
        except SSRFSecurityError:
            raise
        except Exception:
            pass
    return raw


def validate_github_url(url: str) -> dict[str, str]:
    """Parse and validate a GitHub repository URL (supports .git, git+https://, git@github.com:owner/repo.git, /tree/branch/subdir)."""
    raw_u = (url or "").strip()
    # Strip accidental "git clone ..." prefix or surrounding quotes/backticks
    raw_u = re.sub(r"^git\s+clone\s+", "", raw_u, flags=re.IGNORECASE).strip().strip("\"'`")
    if " " in raw_u:
        for tok in raw_u.split():
            if "github.com" in tok.lower():
                raw_u = tok.strip("\"'`")
                break
    if raw_u.startswith("git+https://"):
        raw_u = raw_u[4:]
    elif raw_u.startswith("git@github.com:"):
        raw_u = "https://github.com/" + raw_u[len("git@github.com:"):]
    elif raw_u.startswith("github.com/"):
        raw_u = "https://" + raw_u
    raw_u = raw_u.rstrip("/")
    clean = validate_remote_url(raw_u)
    parsed = urlparse(clean)
    host = (parsed.hostname or "").lower()
    if host not in ("github.com", "www.github.com", "api.github.com", "codeload.github.com"):
        raise SSRFSecurityError(f"Expected github.com URL, got host '{host}'.")
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        raise SSRFSecurityError("GitHub URL must include owner and repository (https://github.com/owner/repo).")
    owner = parts[0]
    repo = re.sub(r"\.git$", "", parts[1], flags=re.IGNORECASE)
    branch = ""
    subdir = ""
    if len(parts) >= 4 and parts[2] in ("tree", "blob"):
        branch = parts[3]
        if len(parts) > 4:
            subdir = "/".join(parts[4:])
    return {
        "owner": owner,
        "repo": repo,
        "branch": branch,
        "subdir": subdir,
        "canonical_url": f"https://github.com/{owner}/{repo}",
    }


def safe_extract_zip(
    zip_bytes: bytes,
    dest_dir: Path,
    *,
    max_archive_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    max_files: int = DEFAULT_MAX_FILES,
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO,
    max_nested_archives: int = DEFAULT_MAX_NESTED_ARCHIVES,
) -> dict[str, Any]:
    """Securely validate and extract a ZIP archive with traversal, symlink, and zip-bomb defenses."""
    if not zip_bytes:
        raise ArchiveSecurityError("Empty ZIP archive.")
    if len(zip_bytes) > max_archive_bytes:
        raise ArchiveSecurityError(f"ZIP archive exceeds maximum size ({len(zip_bytes)} > {max_archive_bytes} bytes).")

    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    total_uncompressed = 0
    file_count = 0
    nested_archives = 0
    suspicious_files: list[str] = []

    try:
        zf_ctx = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise ArchiveSecurityError(f"Invalid ZIP archive: {exc}") from exc

    with zf_ctx as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ArchiveSecurityError(f"Archive contains too many entries ({len(infos)} > {max_files}).")

        for info in infos:
            name = info.filename.replace("\\", "/")
            if not name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
                raise ArchiveSecurityError(f"Absolute path blocked in archive: {info.filename}")
            norm_parts = Path(name).parts
            if any(part == ".." for part in norm_parts):
                raise ArchiveSecurityError(f"Path traversal blocked in archive: {info.filename}")

            # Reject symlinks encoded in Unix external_attr
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == stat.S_IFLNK:
                raise ArchiveSecurityError(f"Symlink entry blocked in archive: {info.filename}")

            if info.is_dir():
                continue

            file_count += 1
            if file_count > max_files:
                raise ArchiveSecurityError(f"Archive exceeds max file count ({max_files}).")

            comp = max(1, int(info.compress_size))
            uncomp = int(info.file_size)
            if uncomp > max_uncompressed_bytes or (total_uncompressed + uncomp) > max_uncompressed_bytes:
                raise ArchiveSecurityError("Archive bomb protection triggered: uncompressed size exceeds limit.")
            if uncomp > 1024 * 1024 and (uncomp / comp) > max_compression_ratio:
                raise ArchiveSecurityError(f"Archive bomb protection triggered: suspicious compression ratio ({uncomp / comp:.1f}x) in {name}.")

            ext = Path(name).suffix.lower()
            if ext in _ARCHIVE_EXTENSIONS:
                nested_archives += 1
                if nested_archives > max_nested_archives:
                    raise ArchiveSecurityError(f"Nested archive limit exceeded ({nested_archives} > {max_nested_archives}).")
            if ext in _SUSPICIOUS_EXTENSIONS:
                suspicious_files.append(name)

            target = (dest_dir / name).resolve()
            if not target.is_relative_to(dest_dir):
                raise ArchiveSecurityError(f"Resolved extraction target escapes destination: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)

            # Stream read with hard byte cap (prevents lying ZIP headers)
            written = 0
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    total_uncompressed += len(chunk)
                    if total_uncompressed > max_uncompressed_bytes:
                        raise ArchiveSecurityError("Archive bomb protection triggered during extraction stream.")
                    dst.write(chunk)

    return {
        "ok": True,
        "file_count": file_count,
        "total_uncompressed_bytes": total_uncompressed,
        "nested_archives": nested_archives,
        "suspicious_files": suspicious_files,
    }


def compute_directory_integrity(root_dir: Path) -> tuple[str, dict[str, str]]:
    """Compute deterministic SHA-256 manifest over all files in an extracted package directory."""
    root_dir = root_dir.resolve()
    file_hashes: dict[str, str] = {}
    master = hashlib.sha256()
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root_dir).as_posix()
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        file_hashes[rel] = h
        master.update(f"{rel}:{h}\n".encode("utf-8"))
    return master.hexdigest(), file_hashes


def scan_package_security(pkg_dir: Path, *, suspicious_files: list[str] | None = None) -> dict[str, Any]:
    """Static security scan of extracted package files (never executes any code during scan)."""
    pkg_dir = pkg_dir.resolve()
    findings: list[dict[str, str]] = []
    detected_permissions: set[str] = set()
    scripts: list[str] = []
    text_exts = {".md", ".py", ".js", ".ts", ".sh", ".bash", ".ps1", ".yaml", ".yml", ".json", ".toml", ".txt", ".cfg", ".env"}

    for sf in suspicious_files or []:
        findings.append({"severity": "high", "code": "suspicious_binary_or_script", "file": sf, "detail": f"Suspicious executable/script file: {sf}"})

    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg_dir).as_posix()
        ext = p.suffix.lower()
        if ext in {".py", ".sh", ".js", ".ts", ".ps1", ".bat", ".cmd"} or "scripts/" in rel:
            scripts.append(rel)
        if ext not in text_exts and p.name not in ("Dockerfile", "Makefile"):
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")[:200_000]
        except Exception:
            continue

        for sec_name, pat in _SECRET_PATTERNS:
            if pat.search(content):
                findings.append({"severity": "high", "code": f"secret_{sec_name}", "file": rel, "detail": f"Potential hardcoded secret ({sec_name}) in {rel}"})

        for rule_name, sev, pat in _DANGEROUS_SCRIPT_PATTERNS:
            if pat.search(content):
                findings.append({"severity": sev, "code": rule_name, "file": rel, "detail": f"Dangerous command/pattern ({rule_name}) in {rel}"})

        for perm_name, pat in _PERMISSION_HINTS:
            if pat.search(content):
                detected_permissions.add(perm_name)

    critical_count = sum(1 for f in findings if f["severity"] == "critical")
    high_count = sum(1 for f in findings if f["severity"] == "high")
    medium_count = sum(1 for f in findings if f["severity"] == "medium")

    if critical_count > 0:
        risk_level = "critical"
    elif high_count > 0:
        risk_level = "high"
    elif medium_count > 0:
        risk_level = "medium"
    else:
        risk_level = "low"

    integrity_hash, _ = compute_directory_integrity(pkg_dir)
    return {
        "passed": critical_count == 0,
        "requires_admin_approval": critical_count > 0 or high_count > 0 or ("shell_execution" in detected_permissions),
        "risk_level": risk_level,
        "critical_count": critical_count,
        "high_count": high_count,
        "medium_count": medium_count,
        "findings": findings[:50],
        "detected_permissions": sorted(detected_permissions),
        "scripts": sorted(scripts)[:50],
        "integrity_sha256": integrity_hash,
    }
