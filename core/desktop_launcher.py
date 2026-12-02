"""Zero-command desktop launcher: single-instance lock, stale recovery, port conflict resolution, & handoff (/core/desktop_launcher.py)."""

from __future__ import annotations

import json
import os
import secrets
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class InstanceInfo:
    pid: int
    port: int
    version: str
    started_at: float
    reused_existing: bool
    handoff_token: str = ""


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() == 5  # access denied can mean it is alive
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def find_available_port(preferred_port: int = 8787, host: str = "127.0.0.1", max_tries: int = 20) -> int:
    for offset in range(max_tries):
        cand = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name == "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, cand))
                return cand
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class DesktopInstanceManager:
    """Ensures one verified local app instance per user data directory with stale-lock recovery."""

    @staticmethod
    def resolve_app_version() -> str:
        try:
            from importlib.metadata import version
            return version("omniedge-nexus")
        except Exception:
            from core.version import VERSION
            return VERSION

    def __init__(self, data_dir: Path, app_version: str | None = None) -> None:
        self._data_dir = data_dir
        self._lock_path = data_dir / "app_instance.json"
        self._version = app_version or self.resolve_app_version()

    def acquire_or_reconnect(self, preferred_port: int = 8787) -> InstanceInfo:
        self._data_dir.mkdir(parents=True, exist_ok=True)
        if self._lock_path.exists():
            try:
                raw = json.loads(self._lock_path.read_text(encoding="utf-8"))
                old_pid = int(raw.get("pid", 0))
                old_port = int(raw.get("port", 0))
                old_ver = str(raw.get("version", ""))
                if _is_pid_alive(old_pid) and old_ver == self._version and self._verify_service_identity(old_port):
                    return InstanceInfo(
                        pid=old_pid,
                        port=old_port,
                        version=old_ver,
                        started_at=float(raw.get("started_at", time.time())),
                        reused_existing=True,
                        handoff_token=secrets.token_urlsafe(16),
                    )
            except (OSError, ValueError, json.JSONDecodeError):
                pass
            # Stale lock or version mismatch -> clean up and start fresh
            self._lock_path.unlink(missing_ok=True)

        chosen_port = find_available_port(preferred_port=preferred_port)
        now = time.time()
        handoff = secrets.token_urlsafe(16)
        payload = {
            "pid": os.getpid(),
            "port": chosen_port,
            "version": self._version,
            "started_at": now,
        }
        tmp = self._lock_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._lock_path)
        return InstanceInfo(
            pid=os.getpid(),
            port=chosen_port,
            version=self._version,
            started_at=now,
            reused_existing=False,
            handoff_token=handoff,
        )

    def release(self) -> None:
        if self._lock_path.exists():
            try:
                raw = json.loads(self._lock_path.read_text(encoding="utf-8"))
                if int(raw.get("pid", 0)) == os.getpid():
                    self._lock_path.unlink(missing_ok=True)
            except (OSError, ValueError, json.JSONDecodeError):
                self._lock_path.unlink(missing_ok=True)

    @staticmethod
    def _verify_service_identity(port: int, host: str = "127.0.0.1") -> bool:
        if port <= 0:
            return False
        import urllib.request
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/api/status", timeout=0.6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return "halted" in data and "memory_total" in data
        except Exception:
            return False

    @staticmethod
    def _is_port_listening(port: int, host: str = "127.0.0.1") -> bool:
        if port <= 0:
            return False
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            return sock.connect_ex((host, port)) == 0
