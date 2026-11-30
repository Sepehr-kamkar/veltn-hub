"""Verify that no core/*.py module docstring contains a stale hardcoded version string."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.version import VERSION  # noqa: E402


def find_version_drift(root: Path = ROOT) -> list[tuple[str, list[str]]]:
    drifts: list[tuple[str, list[str]]] = []
    expected = f"v{VERSION}"
    for p in sorted((root / "core").glob("*.py")):
        head = "\n".join(p.read_text(encoding="utf-8", errors="ignore").splitlines()[:12])
        found = [m for m in re.findall(r"\bv\d+\.\d+(?:\.\d+)?\b", head) if m != expected]
        if found:
            drifts.append((p.relative_to(root).as_posix(), found))
    return drifts


def main() -> int:
    drifts = find_version_drift()
    if drifts:
        print(f"VERSION DRIFT DETECTED (expected v{VERSION}):")
        for rel, found in drifts:
            print(f"  - {rel}: {found}")
        return 1
    print(f"OK: Zero version drift across core/*.py (canonical version v{VERSION}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
