"""Veltn Core v1.0.1 — External Crash-Loop Watchdog & Automatic Snapshot Rollback (/scripts/veltn_watchdog.py).

Supervises a Veltn server process. If Veltn crashes repeatedly (default: >= 3 crashes within 120 seconds),
automatically restores the latest verified good snapshot from `.veltn_data/evolution_snapshots/latest_good.json`
and restarts Veltn cleanly.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.veltn_evolution_loop import VeltnEvolutionLoop
from core.version import VERSION


def run_watchdog(
    cmd: list[str],
    data_dir: Path,
    *,
    max_crashes: int = 3,
    window_sec: float = 120.0,
    max_restarts: int = 0,
) -> dict[str, object]:
    """Supervise `cmd`; auto-rollback snapshot if crash loop exceeds `max_crashes` in `window_sec`."""
    crash_times: list[float] = []
    rolled_back = False
    restarts = 0

    while True:
        proc = subprocess.run(cmd, cwd=str(ROOT))
        if proc.returncode == 0:
            return {"ok": True, "exit_code": 0, "restarts": restarts, "rolled_back": rolled_back}

        now = time.time()
        crash_times = [t for t in crash_times if now - t <= window_sec]
        crash_times.append(now)
        restarts += 1

        if len(crash_times) >= max_crashes:
            evo = VeltnEvolutionLoop(data_dir=data_dir, repo_root=ROOT)
            rb = evo.rollback_to_snapshot()
            rolled_back = bool(rb.get("ok"))
            print(f"[Veltn Watchdog v{VERSION}] Crash loop detected ({len(crash_times)} crashes). Auto-rollback={rolled_back}", flush=True)
            crash_times.clear()

        if max_restarts > 0 and restarts >= max_restarts:
            return {"ok": False, "exit_code": proc.returncode, "restarts": restarts, "rolled_back": rolled_back}
        time.sleep(1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Veltn Core v{VERSION} External Crash-Loop Watchdog")
    parser.add_argument("--data-dir", default=os.environ.get("VELTN_DATA_DIR", str(ROOT / ".veltn_data")))
    parser.add_argument("--max-crashes", type=int, default=3)
    parser.add_argument("--window-sec", type=float, default=120.0)
    parser.add_argument("--host", default=os.environ.get("VELTN_HOST", "127.0.0.1"))
    parser.add_argument("--port", default=os.environ.get("VELTN_PORT", "8787"))
    args = parser.parse_args()

    cmd = [sys.executable, "-m", "cli.main", "--host", args.host, "--port", str(args.port)]
    res = run_watchdog(cmd, Path(args.data_dir), max_crashes=args.max_crashes, window_sec=args.window_sec)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
