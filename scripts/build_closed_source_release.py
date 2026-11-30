"""Veltn Core v1.1.0 — Closed-Source Commercial Binary Builder (Nuitka / Cython -> Native Executable, Zero .py Source Exposed)."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.version import VERSION
from scripts.release_manifest import collect_release_files, regenerate_manifests
DIST_DIR = ROOT / "dist_commercial"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_nuitka_binary() -> Path:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    exe_name = "Veltn.exe" if platform.system() == "Windows" else "Veltn"
    cmd = [
        sys.executable, "-m", "nuitka",
        "--standalone",
        "--onefile",
        f"--output-dir={DIST_DIR}",
        f"--output-filename={exe_name}",
        "--include-package=core",
        "--include-package=engine",
        "--include-package=ui",
        "--include-data-dir=ui=ui",
        "--include-data-dir=native=native",
        "--remove-output",
        str(ROOT / "launch_desktop.py"),
    ]
    print("[Veltn Commercial Builder] Compiling Python -> C -> Native Binary via Nuitka...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    out_bin = DIST_DIR / exe_name
    manifest = {
        "product": "Veltn",
        "distribution": "closed_source_native_binary",
        "platform": platform.system(),
        "arch": platform.machine(),
        "binary": exe_name,
        "sha256": sha256_file(out_bin) if out_bin.is_file() else "",
        "source_py_exposed": False,
    }
    (DIST_DIR / "veltn_release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Veltn Commercial Builder] Done! Native binary ready at: {out_bin}")
    return out_bin


def main() -> int:
    has_nuitka = shutil.which("nuitka") is not None or (
        subprocess.run([sys.executable, "-c", "import nuitka"], capture_output=True).returncode == 0
    )
    if not has_nuitka:
        print("[Veltn Commercial Builder] Nuitka is not installed yet.")
        print("Install it once on your build machine with:  pip install nuitka ordered-set zstandard")
        print("Then re-run:  python scripts/build_closed_source_release.py")
        return 1
    build_nuitka_binary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
