"""Headless Desktop Installer Smoke Test (/scripts/smoke_test_installer.py).

Validates platform installer definitions (Windows NSIS, macOS .app/.dmg, Linux AppImage/.deb)
and executes a headless startup smoke test in an isolated temporary VELTN_DATA_DIR to confirm
Veltn boots cleanly and serves /api/status without GUI dependencies.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.orchestrator import OmniEdgeOrchestrator  # noqa: E402
from core.version import VERSION  # noqa: E402
from ui.server import create_server  # noqa: E402


def verify_packaging_templates() -> list[str]:
    expected = [
        "packaging/windows/veltn.nsi",
        "packaging/macos/Info.plist",
        "packaging/linux/build_appimage.sh",
        "packaging/linux/build_deb.sh",
    ]
    missing = [rel for rel in expected if not (ROOT / rel).is_file()]
    return missing


def run_headless_startup_smoke() -> dict[str, object]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        data_dir = Path(td)
        old_env = os.environ.get("VELTN_DATA_DIR")
        os.environ["VELTN_DATA_DIR"] = str(data_dir)
        try:
            orch = OmniEdgeOrchestrator(
                data_dir,
                ROOT / "deployment_policy.json",
                data_dir / "mem.db",
                data_dir / "audit.jsonl",
            )
            srv = create_server(orch, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=8) as r:
                    st = json.loads(r.read().decode("utf-8"))
                    assert r.status == 200 and st.get("ok") is True, f"Bad /api/status: {st}"
                    return {
                        "ok": True,
                        "os": platform.system(),
                        "version": VERSION,
                        "device_id": st.get("device_id", ""),
                    }
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            if old_env is None:
                os.environ.pop("VELTN_DATA_DIR", None)
            else:
                os.environ["VELTN_DATA_DIR"] = old_env


def main() -> int:
    missing = verify_packaging_templates()
    if missing:
        print("FAIL: Missing installer templates:", missing)
        return 1
    res = run_headless_startup_smoke()
    print("INSTALLER_SMOKE_OK:", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
