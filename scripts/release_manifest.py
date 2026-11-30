"""Canonical allowlist release hygiene & manifest builder for Veltn-Core (/scripts/release_manifest.py).

Uses an EXPLICIT allowlist of clean source directories and root files (never "everything minus exclusions")
and strictly blocks private runtime state (data/, .veltn_data/), build artifacts (build/, *.egg-info),
compiled shared libraries (*.so, *.dll, *.dylib), databases (*.db*), logs, secrets (.env), and GGUF weights.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.version import VERSION  # noqa: E402

# Explicit allowlist of top-level source directories permitted in a release archive
ALLOWED_ROOT_DIRS: frozenset[str] = frozenset({
    ".github",
    "benchmarks",
    "cli",
    "compute",
    "core",
    "deploy_kits",
    "dist",
    "docs",
    "engine",
    "firewall",
    "gateway",
    "installer",
    "installers",
    "locales",
    "memory",
    "model_lab",
    "native",
    "omniedge_nexus",
    "p2p",
    "packaging",
    "sandbox",
    "scripts",
    "tests",
    "ui",
    "workflows",
})

# Explicit allowlist of top-level files permitted in a release archive
ALLOWED_ROOT_FILES: frozenset[str] = frozenset({
    ".gitignore",
    "Build_Veltn_Commercial.cmd",
    "CHANGELOG.md",
    "CMakeLists.txt",
    "CONTRIBUTING.md",
    "Dockerfile",
    "LICENSE",
    "OPERATIONS_EN.md",
    "P2P_OPERATIONS_EN.md",
    "QUICKSTART_FA.md",
    "README.md",
    "SECURITY.md",
    "SHA256SUMS.txt",
    "SIGNING_PROCEDURE.md",
    "Start_Veltn.cmd",
    "Start_Veltn.command",
    "build_veltn_commercial.sh",
    "deployment_policy.json",
    "docker-compose.yml",
    "install.sh",
    "launch_desktop.py",
    "pyproject.toml",
    "requirements-voice.txt",
    "requirements.txt",
    "sbom.json",
    "start_veltn.sh",
})

EXCLUDED_DIRS: frozenset[str] = frozenset({
    "data",
    ".veltn_data",
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "node_modules",
    ".idea",
    ".vscode",
    "build",
    "dist_commercial",
    "model_lab_artifacts",
    "vk_cache",
    ".vk_cache",
})

EXCLUDED_SUFFIXES: frozenset[str] = frozenset({
    ".pyc",
    ".pyo",
    ".pyd",
    ".log",
    ".bak",
    ".so",
    ".dll",
    ".dylib",
    ".db",
    ".db-wal",
    ".db-shm",
    ".sqlite",
    ".sqlite3",
    ".gguf",
    ".pem",
    ".key",
})

EXCLUDED_NAMES: frozenset[str] = frozenset({
    ".DS_Store",
    "Thumbs.db",
    ".env",
    ".env.local",
    "supervisor_audit.jsonl",
    "device_identity.json",
    "veltn_mcp_servers.json",
    "identity_reset_state.json",
    "fuzz_gguf_vk",
})


def is_release_file(rel_path: Path, version: str = VERSION) -> bool:
    """Return True iff rel_path is inside the explicit allowlist and free of forbidden state/binaries."""
    parts = rel_path.parts
    if not parts:
        return False

    # 1. Explicit top-level allowlist gate
    if len(parts) == 1:
        if parts[0] not in ALLOWED_ROOT_FILES:
            return False
    else:
        if parts[0] not in ALLOWED_ROOT_DIRS:
            return False

    # 2. Strict nested exclusions
    for part in parts[:-1]:
        if part in EXCLUDED_DIRS or part.endswith(".egg-info"):
            return False
    name = rel_path.name
    low_name = name.lower()
    if name in EXCLUDED_NAMES or low_name.startswith(".env"):
        return False
    for bad_ext in EXCLUDED_SUFFIXES:
        if low_name.endswith(bad_ext):
            return False
    if parts[0] == "dist":
        if rel_path.suffix.lower() != ".whl" or f"-{version}-" not in name:
            return False
    return True


def collect_release_files(root: Path = ROOT, *, include_checksums: bool = False, version: str = VERSION) -> list[Path]:
    """Collect only explicitly allowlisted, hygiene-clean source files."""
    root = root.resolve()
    out: list[Path] = []
    # Root files
    for fname in sorted(ALLOWED_ROOT_FILES):
        if fname == "SHA256SUMS.txt" and not include_checksums:
            continue
        p = root / fname
        if p.is_file() and is_release_file(Path(fname), version=version):
            out.append(p)
    # Allowlisted subdirectories
    for dname in sorted(ALLOWED_ROOT_DIRS):
        dpath = root / dname
        if not dpath.is_dir():
            continue
        for p in sorted(dpath.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if is_release_file(rel, version=version):
                out.append(p)
    return out


def regenerate_manifests(root: Path = ROOT, version: str = VERSION) -> dict[str, int]:
    """Regenerate SHA256SUMS.txt and sbom.json from the allowlisted release file list."""
    root = root.resolve()
    files = collect_release_files(root, include_checksums=False, version=version)
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}"
        for p in files
    ]
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    sbom_path = root / "sbom.json"
    sbom: dict = {}
    if sbom_path.is_file():
        try:
            sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
        except Exception:
            sbom = {}
    if not isinstance(sbom, dict):
        sbom = {}
    meta = sbom.setdefault("metadata", {})
    if isinstance(meta, dict):
        meta["timestamp"] = datetime.now(timezone.utc).isoformat()
        comp = meta.setdefault("component", {})
        if isinstance(comp, dict):
            comp["version"] = version
    sbom_path.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")
    return {"files": len(files)}


def main() -> int:
    res = regenerate_manifests(ROOT, version=VERSION)
    print(f"Regenerated SHA256SUMS.txt and sbom.json for v{VERSION} ({res['files']} allowlisted clean files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
