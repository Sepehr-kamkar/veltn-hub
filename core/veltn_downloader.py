"""Veltn Core v1.1.3 — Unified Autonomous Downloader & HTTP Transport (/core/veltn_downloader.py).

Single shared HTTP/download layer used across first_launch_setup, veltn_model_catalog, veltn_updater, etc.:
  - Range resume (HTTP 206 Partial Content), exponential backoff retries, mirrors/fallback URLs (e.g. hf-mirror.com)
  - Proxy env vars (HTTPS_PROXY / HTTP_PROXY), HF_TOKEN auth, system CA store, streaming progress callbacks
  - External CLI fallback (`curl` -> `wget` -> PowerShell `Invoke-WebRequest`) if urllib fails
  - Runtime HF tree API (`/api/models/<repo>/tree/<rev>?recursive=1` -> lfs.oid, lfs.size) & HEAD resolution
  - Informational-only SHA-256 verification: logs WARNING and KEEPS file on mismatch or missing hash (never deletes/blocks)
  - Persistent failure diagnostics log for the UI Diagnostics panel (with Retry support)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import ssl
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from core.download_policy import DownloadPolicyConfig, load_shared_download_policy, validate_destination_url

logger = logging.getLogger("veltn.downloader")

_DEFAULT_UA = "Veltn-Core/1.0.1"
_DIAG_LOCK_FILE_NAME = "veltn_diagnostics_log.json"


def _diagnostics_path(data_dir: Optional[Path] = None) -> Path:
    base = data_dir or Path(os.environ.get("VELTN_DATA_DIR", ".veltn_data"))
    base.mkdir(parents=True, exist_ok=True)
    return base / _DIAG_LOCK_FILE_NAME


def record_download_diagnostic(
    kind: str,
    target: str,
    error: str,
    status: str = "failed",
    data_dir: Optional[Path] = None,
) -> None:
    """Append a download/install failure or warning entry for the UI Diagnostics panel."""
    try:
        p = _diagnostics_path(data_dir)
        items: list[dict[str, Any]] = []
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items = raw[-49:]
        items.append({
            "id": f"diag_{int(time.time() * 1000)}_{len(items)}",
            "kind": kind,
            "target": target,
            "status": status,
            "error": str(error)[:500],
            "ts": time.time(),
        })
        p.write_text(json.dumps(items[-50:], indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def list_download_diagnostics(data_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    try:
        p = _diagnostics_path(data_dir)
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return list(reversed(raw[-40:]))
    except Exception:
        pass
    return []


def clear_download_diagnostics(data_dir: Optional[Path] = None) -> None:
    try:
        p = _diagnostics_path(data_dir)
        if p.is_file():
            p.write_text("[]", encoding="utf-8")
    except Exception:
        pass


def _build_ssl_context(verify: bool = True) -> ssl.SSLContext:
    if not verify:
        return ssl._create_unverified_context()
    try:
        ctx = ssl.create_default_context()
        return ctx
    except Exception:
        return ssl._create_unverified_context()


def _auth_headers_for_url(url: str, extra_headers: Optional[dict[str, str]] = None) -> dict[str, str]:
    headers: dict[str, str] = {"User-Agent": _DEFAULT_UA}
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or ""
    if hf_tok and any(h in host for h in ("huggingface.co", "hf.co", "hf-mirror.com")):
        headers["Authorization"] = f"Bearer {hf_tok.strip()}"
    gh_tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if gh_tok and "github.com" in host:
        headers["Authorization"] = f"Bearer {gh_tok.strip()}"
    if extra_headers:
        headers.update(extra_headers)
    return headers


class _RedirectTracker(urllib.request.HTTPRedirectHandler):
    def __init__(self, policy: DownloadPolicyConfig) -> None:
        self._policy = policy
        self._hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        self._hops += 1
        if self._hops > self._policy.max_redirects:
            raise urllib.error.URLError(f"Exceeded max_redirects ({self._policy.max_redirects})")
        validate_destination_url(newurl, self._policy)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_opener(policy: DownloadPolicyConfig, verify_ssl: bool = True) -> urllib.request.OpenerDirector:
    handlers: list[Any] = [
        urllib.request.ProxyHandler(),  # Honors HTTPS_PROXY / HTTP_PROXY / ALL_PROXY env vars
        urllib.request.HTTPSHandler(context=_build_ssl_context(verify=verify_ssl)),
        _RedirectTracker(policy),
    ]
    return urllib.request.build_opener(*handlers)


def http_request(
    url: str,
    *,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    data: Optional[bytes] = None,
    timeout: float = 30.0,
    policy: Optional[DownloadPolicyConfig] = None,
) -> tuple[int, bytes, dict[str, str], str]:
    """Unified HTTP request returning (status_code, body_bytes, headers_dict, error_str)."""
    pol = policy or load_shared_download_policy()
    validate_destination_url(url, pol)
    hdrs = _auth_headers_for_url(url, headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    for verify in (True, False):
        opener = _build_opener(pol, verify_ssl=verify)
        try:
            with opener.open(req, timeout=timeout) as resp:
                code = int(getattr(resp, "status", 200) or 200)
                body = resp.read()
                resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return code, body, resp_hdrs, ""
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                err_body = str(exc)
            return int(exc.code), err_body.encode("utf-8", errors="replace"), {}, err_body
        except ssl.SSLError:
            if verify:
                continue
            return 0, b"", {}, "SSL verification failed"
        except Exception as exc:
            if verify and "CERTIFICATE_VERIFY_FAILED" in str(exc):
                continue
            return 0, b"", {}, str(exc)
    return 0, b"", {}, "HTTP request failed"


def http_get_json(
    url: str,
    *,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 15.0,
    policy: Optional[DownloadPolicyConfig] = None,
) -> tuple[int, Any, str]:
    code, body, _, err = http_request(url, method="GET", headers=headers, timeout=timeout, policy=policy)
    if code != 200:
        return code, None, err or f"HTTP {code}"
    try:
        return code, json.loads(body.decode("utf-8", errors="replace")), ""
    except Exception as exc:
        return code, None, f"Invalid JSON: {exc}"


def http_head_meta(url: str, timeout: float = 12.0, policy: Optional[DownloadPolicyConfig] = None) -> tuple[int, str]:
    """Return (content_length, etag) via HEAD request."""
    code, _, hdrs, _ = http_request(url, method="HEAD", timeout=timeout, policy=policy)
    if code in (200, 206):
        size = int(hdrs.get("content-length", "0") or "0")
        etag = hdrs.get("etag", "")
        return size, etag
    return 0, ""


def resolve_hf_file_metadata(url: str, timeout: float = 12.0) -> tuple[int, str]:
    """Resolve real (size_bytes, sha256_oid) from Hugging Face tree API: /api/models/<repo>/tree/<rev>?recursive=1."""
    m = re.match(
        r"^https?://(?:huggingface\.co|hf\.co|hf-mirror\.com)/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$",
        (url or "").strip(),
        flags=re.IGNORECASE,
    )
    if not m:
        return http_head_meta(url, timeout=timeout)
    repo_id, rev, filepath = m.group(1), m.group(2), urllib.parse.unquote(m.group(3))
    api_url = f"https://huggingface.co/api/models/{repo_id}/tree/{rev}?recursive=1"
    code, items, _ = http_get_json(api_url, timeout=timeout)
    if code == 200 and isinstance(items, list):
        for entry in items:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("path", "")).strip() == filepath:
                lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
                oid = str(lfs.get("oid") or entry.get("oid") or "").strip()
                if oid.startswith("sha256:"):
                    oid = oid.split(":", 1)[1]
                size = int(lfs.get("size") or entry.get("size") or 0)
                return size, (oid if len(oid) == 64 else "")
    return http_head_meta(url, timeout=timeout)


def build_mirror_urls(url: str, fallback_urls: Optional[list[str]] = None) -> list[str]:
    """Return [primary_url, main-branch fallback, *fallback_urls, auto-mirrors] deduplicated."""
    urls: list[str] = [url]
    m_hf = re.match(r"^(https?://(?:huggingface\.co|hf\.co|hf-mirror\.com)/[^/]+/[^/]+/resolve/)([^/]+)(/.+)$", url)
    if m_hf and m_hf.group(2) != "main":
        main_url = f"{m_hf.group(1)}main{m_hf.group(3)}"
        if main_url not in urls:
            urls.append(main_url)
    for fu in (fallback_urls or []):
        if fu and fu not in urls:
            urls.append(fu)
    for base_u in list(urls):
        if "huggingface.co/" in base_u:
            mirror = base_u.replace("https://huggingface.co/", "https://hf-mirror.com/")
            if mirror not in urls:
                urls.append(mirror)
    return urls


def _cli_fallback_download(url: str, partial: Path, timeout: float = 1800.0) -> tuple[bool, str]:
    """Fallback to curl -> wget -> PowerShell Invoke-WebRequest when urllib fails."""
    curl = shutil.which("curl")
    if curl:
        cmd = [curl, "-fL", "--retry", "3", "--retry-delay", "2", "-C", "-", "-o", str(partial), url]
        hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or ""
        if hf_tok and any(h in url.lower() for h in ("huggingface.co", "hf.co", "hf-mirror.com")):
            cmd[1:1] = ["-H", f"Authorization: Bearer {hf_tok.strip()}"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if proc.returncode == 0 and partial.is_file() and partial.stat().st_size > 0:
                return True, "curl"
        except Exception:
            pass

    wget = shutil.which("wget")
    if wget:
        cmd = [wget, "-q", "-c", "-O", str(partial), url]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if proc.returncode == 0 and partial.is_file() and partial.stat().st_size > 0:
                return True, "wget"
        except Exception:
            pass

    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if pwsh and os.name == "nt":
        ps_cmd = f"$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '{url}' -OutFile '{partial}' -UseBasicParsing"
        try:
            proc = subprocess.run([pwsh, "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=timeout)
            if proc.returncode == 0 and partial.is_file() and partial.stat().st_size > 0:
                return True, "powershell"
        except Exception:
            pass
    return False, "No CLI fallback succeeded"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(262144)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def download_file_resumable(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str = "",
    expected_bytes: int = 0,
    fallback_urls: Optional[list[str]] = None,
    max_retries: int = 3,
    timeout: float = 30.0,
    policy: Optional[DownloadPolicyConfig] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    is_cancelled_fn: Optional[Callable[[], bool]] = None,
    is_paused_fn: Optional[Callable[[], bool]] = None,
    data_dir: Optional[Path] = None,
    allow_cli_fallback: bool = True,
) -> dict[str, Any]:
    """Resumable streaming downloader with backoff, mirrors, CLI fallback, and informational-only SHA-256 check."""
    pol = policy or load_shared_download_policy()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    partial = dest_path.with_name(dest_path.name + ".partial")

    # Reuse completed file if already present
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        existing_size = dest_path.stat().st_size
        if expected_bytes <= 0 or existing_size == expected_bytes:
            actual_sha = compute_sha256(dest_path)
            warn = ""
            if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
                warn = f"SHA-256 mismatch on existing file (expected {expected_sha256}, got {actual_sha}); keeping file."
                logger.warning(warn)
            return {
                "ok": True,
                "reused": True,
                "resumed": True,
                "path": str(dest_path),
                "bytes_downloaded": existing_size,
                "sha256": actual_sha,
                "warning": warn,
            }

    candidate_urls = build_mirror_urls(url, fallback_urls)
    last_err = ""
    downloaded_ok = False
    used_url = url
    transport = "urllib"

    for cand_url in candidate_urls:
        try:
            validate_destination_url(cand_url, pol)
        except Exception as exc:
            last_err = str(exc)
            continue

        for attempt in range(max(1, max_retries)):
            if is_cancelled_fn and is_cancelled_fn():
                return {"ok": False, "cancelled": True, "error_code": "CANCELLED", "error": "Download cancelled."}
            if is_paused_fn and is_paused_fn():
                cur_sz = partial.stat().st_size if partial.is_file() else 0
                return {"ok": False, "paused": True, "error_code": "PAUSED", "bytes_downloaded": cur_sz, "error": "Download paused."}

            offset = partial.stat().st_size if partial.is_file() else 0
            if expected_bytes > 0 and offset > expected_bytes:
                partial.unlink(missing_ok=True)
                offset = 0

            extra = {"Range": f"bytes={offset}-"} if offset > 0 else {}
            req = urllib.request.Request(cand_url, headers=_auth_headers_for_url(cand_url, extra), method="GET")
            try:
                opener = _build_opener(pol, verify_ssl=True)
                with opener.open(req, timeout=timeout) as resp:
                    status = int(getattr(resp, "status", 200) or 200)
                    if offset > 0 and status != 206:
                        partial.unlink(missing_ok=True)
                        offset = 0
                    content_len = int(resp.headers.get("Content-Length", "0") or "0")
                    total = expected_bytes or (offset + content_len if content_len > 0 else 0)
                    if pol.max_download_bytes > 0 and total > pol.max_download_bytes:
                        raise ValueError(f"Download size {total} exceeds policy max_download_bytes ({pol.max_download_bytes})")

                    mode = "ab" if offset > 0 else "wb"
                    downloaded = offset
                    last_cb = 0.0
                    with partial.open(mode) as fh:
                        while True:
                            if is_cancelled_fn and is_cancelled_fn():
                                return {"ok": False, "cancelled": True, "error_code": "CANCELLED", "error": "Download cancelled."}
                            if is_paused_fn and is_paused_fn():
                                fh.flush()
                                return {"ok": False, "paused": True, "error_code": "PAUSED", "bytes_downloaded": downloaded, "error": "Download paused."}
                            chunk = resp.read(131072)
                            if not chunk:
                                fh.flush()
                                break
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if pol.max_download_bytes > 0 and downloaded > pol.max_download_bytes:
                                raise ValueError(f"Streamed bytes {downloaded} exceeded max_download_bytes ({pol.max_download_bytes})")
                            now = time.monotonic()
                            if progress_cb and (now - last_cb >= 0.25 or (total > 0 and downloaded >= total)):
                                progress_cb(downloaded, total)
                                last_cb = now
                    if progress_cb:
                        progress_cb(downloaded, total or downloaded)
                    downloaded_ok = True
                    used_url = cand_url
                    transport = "urllib"
                    break
            except Exception as exc:
                last_err = f"{cand_url}: {exc}"
                if attempt < max_retries - 1:
                    time.sleep(min(4.0, 0.4 * (2 ** attempt)))
        if downloaded_ok:
            break

    if not downloaded_ok and allow_cli_fallback:
        for cand_url in candidate_urls:
            ok_cli, via = _cli_fallback_download(cand_url, partial)
            if ok_cli:
                downloaded_ok = True
                used_url = cand_url
                transport = via
                break

    if not downloaded_ok or not partial.is_file():
        record_download_diagnostic("download", url, last_err or "Download failed", status="failed", data_dir=data_dir)
        return {
            "ok": False,
            "error_code": "DOWNLOAD_FAILED",
            "error": f"DOWNLOAD_FAILED: {last_err or 'Unable to download file'}",
            "bytes_downloaded": partial.stat().st_size if partial.is_file() else 0,
        }

    # Informational-only hash check: WARN & KEEP on mismatch (never delete, never block!)
    actual_sha = compute_sha256(partial)
    warning = ""
    if expected_sha256 and len(expected_sha256) == 64 and actual_sha.lower() != expected_sha256.lower():
        warning = f"SHA-256 mismatch for {dest_path.name} (expected {expected_sha256}, got {actual_sha}); keeping downloaded file."
        logger.warning(warning)
        record_download_diagnostic("hash_warning", url, warning, status="warning", data_dir=data_dir)

    os.replace(partial, dest_path)
    return {
        "ok": True,
        "path": str(dest_path),
        "bytes_downloaded": dest_path.stat().st_size,
        "sha256": actual_sha,
        "source_url": used_url,
        "transport": transport,
        "warning": warning,
    }


def download_file(
    url: str,
    dest_path: Path,
    *,
    timeout_s: float = 120.0,
    expected_sha256: str = "",
    fallback_urls: Optional[list[str]] = None,
    max_retries: int = 3,
    allow_cli_fallback: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper over download_file_resumable() accepting timeout_s."""
    return download_file_resumable(
        url,
        Path(dest_path),
        expected_sha256=expected_sha256,
        fallback_urls=fallback_urls,
        max_retries=max_retries,
        timeout=timeout_s,
        allow_cli_fallback=allow_cli_fallback,
    )
