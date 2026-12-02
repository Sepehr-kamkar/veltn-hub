"""Start Veltn Desktop cleanly (pythonw-safe, zero flashing CMD windows, Windows Job Object)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.win_silent_subprocess import enable_silent_windows_subprocesses

enable_silent_windows_subprocesses()

# Under pythonw.exe on Windows, sys.stdout / sys.stderr can be None -> redirect safely to a log file
if sys.stdout is None or sys.stderr is None:
    _log_dir = Path(os.environ.get("VELTN_DATA_DIR", str(ROOT / ".veltn_data")))
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_file = (_log_dir / "desktop_launch.log").open("a", encoding="utf-8", errors="replace")
    if sys.stdout is None:
        sys.stdout = _log_file  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _log_file  # type: ignore[assignment]

def _ensure_prerequisites() -> None:
    """Auto-install core Python dependencies if missing when launched directly via shortcut."""
    req = ROOT / "requirements.txt"
    try:
        import cryptography, numpy, sympy  # noqa: F401
        return
    except ImportError:
        pass
    import subprocess
    if req.is_file():
        for flags in (
            ["--prefer-binary", "--no-warn-script-location", "-r", str(req)],
            ["--user", "--prefer-binary", "--no-warn-script-location", "-r", str(req)],
        ):
            r = subprocess.run([sys.executable, "-m", "pip", "install", *flags], cwd=str(ROOT))
            if r.returncode == 0:
                return


_ensure_prerequisites()

from cli.main import main


def attach_windows_job():
    """Keep a non-inheritable job handle open until the launcher exits."""
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t), ("active_process_limit", wintypes.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6),
            ("memory_limits_and_peaks", ctypes.c_size_t * 4),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())

    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)) or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        error = ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise ctypes.WinError(error)
    return job


if __name__ == "__main__":
    if os.name == "nt":
        try:
            desktop_job = attach_windows_job()
        except Exception:
            desktop_job = None
    argv = sys.argv[1:] if len(sys.argv) > 1 else ['--desktop']
    raise SystemExit(main(argv))
