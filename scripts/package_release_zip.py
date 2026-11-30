"""Allowlist-only Release ZIP Packager & Artifact Secret/State Scanner (/scripts/package_release_zip.py).

Packages ONLY files returned by scripts.release_manifest.collect_release_files() (explicit allowlist)
and verifies the resulting archive contains zero forbidden paths, binaries, DBs, private keys,
tokens, or password hashes.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.version import VERSION  # noqa: E402
from scripts.release_manifest import collect_release_files  # noqa: E402

FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"(^|/)data(/|$)"),
    re.compile(r"(^|/)\.veltn_data(/|$)"),
    re.compile(r"(^|/)build(/|$)"),
    re.compile(r"(^|/)__pycache__(/|$)"),
    re.compile(r"(^|/)vk_cache(/|$)"),
    re.compile(r"(^|/)\.vk_cache(/|$)"),
    re.compile(r"\.egg-info(/|$)"),
    re.compile(r"\.(db|db-wal|db-shm|sqlite|sqlite3|log|so|dll|dylib|gguf|pyc|pyo|bak)$", re.IGNORECASE),
    re.compile(r"(^|/)\.env(\.|$)", re.IGNORECASE),
    re.compile(r"(^|/)(device_identity\.json|supervisor_audit\.jsonl|identity_reset_state\.json)$"),
]

SECRET_PATTERNS = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----")),
    ("api_token", re.compile(r"\b(?:sk-live-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AIzaSy[A-Za-z0-9_-]{30,})\b")),
    ("password_hash", re.compile(r"\$2[aby]\$\d{2}\$[./A-Za-z0-9]{50,}|\$argon2id\$v=\d+\$|\bpbkdf2_sha256\$\d+\$")),
]


def scan_release_zip(zip_path: Path) -> dict[str, Any]:
    """Scan a release ZIP for forbidden paths/extensions and leaked secrets/private keys/hashes."""
    violations: list[str] = []
    secret_hits: list[str] = []
    file_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            violations.append(f"corrupt_zip_entry:{bad}")
        for info in zf.infolist():
            if info.is_dir():
                continue
            file_count += 1
            rel = info.filename
            # Strip leading Veltn-Core/ prefix if present
            stripped = rel.split("/", 1)[1] if rel.startswith("Veltn-Core/") else rel
            for pat in FORBIDDEN_PATH_PATTERNS:
                if pat.search(stripped):
                    violations.append(f"forbidden_path:{stripped}")
                    break
            # Scan text files (skip tests/ fixtures and scanner itself)
            if info.file_size <= 2_000_000 and not stripped.startswith("tests/") and stripped != "scripts/package_release_zip.py":
                try:
                    raw = zf.read(info.filename)
                    if b"\x00" not in raw[:512]:
                        txt = raw.decode("utf-8", errors="ignore")
                        for sname, spat in SECRET_PATTERNS:
                            if spat.search(txt):
                                secret_hits.append(f"{sname}:{stripped}")
                except Exception:
                    pass

    return {
        "ok": (len(violations) == 0 and len(secret_hits) == 0),
        "file_count": file_count,
        "violations": violations,
        "secret_hits": secret_hits,
    }


def build_clean_release_zip(out_zip: Path, *, root: Path = ROOT, version: str = VERSION) -> dict[str, Any]:
    files = collect_release_files(root, include_checksums=True, version=version)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel = p.relative_to(root).as_posix()
            zf.write(p, arcname=f"Veltn-Core/{rel}")
    scan = scan_release_zip(out_zip)
    return {"zip_path": str(out_zip), "files_written": len(files), "scan": scan}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"dist/Veltn-Core-v{VERSION}.zip")
    ap.add_argument("--scan-only", default="", help="Scan an existing ZIP instead of building")
    args = ap.parse_args()

    if args.scan_only:
        res = scan_release_zip(Path(args.scan_only))
        print(res)
        return 0 if res["ok"] else 1

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    res = build_clean_release_zip(out_path)
    print(f"Built {res['zip_path']} ({res['files_written']} files) — scan_ok={res['scan']['ok']}")
    if not res["scan"]["ok"]:
        print("VIOLATIONS:", res["scan"]["violations"][:20], res["scan"]["secret_hits"][:20])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
