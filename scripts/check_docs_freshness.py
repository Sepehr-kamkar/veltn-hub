"""CI Documentation Freshness & Provenance Check (/scripts/check_docs_freshness.py).

Verifies that performance, VK parity, and language-detector reports exist, match the current
VERSION, include Generated / Commit-or-Source-Hash / Host headers, and contain no stale
"VK forward pass pending" claims.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.version import VERSION  # noqa: E402

REQUIRED_REPORTS = [
    "docs/PERF_REPORT.md",
    "docs/VK_PARITY_REPORT.md",
    "docs/LANG_DETECTOR_REPORT.md",
]

STALE_PHRASES = [
    "VK forward pass pending",
    "VK forward pass not installed",
]


def check_docs_freshness(root: Path = ROOT, version: str = VERSION) -> list[str]:
    errors: list[str] = []
    expected_v = f"v{version}"
    for rel in REQUIRED_REPORTS:
        p = root / rel
        if not p.is_file():
            errors.append(f"Missing required report: {rel}")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if expected_v not in txt:
            errors.append(f"{rel} is stale (missing current version {expected_v})")
        for header in ("Generated:", "Host:"):
            if header not in txt:
                errors.append(f"{rel} missing provenance header: {header}")
        if "Commit" not in txt and "Source Hash" not in txt:
            errors.append(f"{rel} missing Commit / Source Hash provenance header")
        for stale in STALE_PHRASES:
            if stale.lower() in txt.lower():
                errors.append(f"{rel} contains stale phrase: {stale!r}")
    return errors


def main() -> int:
    errs = check_docs_freshness()
    if errs:
        print("DOCS FRESHNESS CHECK FAILED:")
        for e in errs:
            print("  -", e)
        return 1
    print(f"OK: All benchmark & eval reports are fresh for v{VERSION} with valid provenance headers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
