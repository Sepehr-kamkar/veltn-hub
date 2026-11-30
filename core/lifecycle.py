"""On-demand component lifecycle & idle/pressure unloading (/core/lifecycle.py)."""

from __future__ import annotations

import os

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ComponentRecord:
    name: str
    ownership: str  # "app_owned" | "user_managed"
    reason: str
    active: bool = True
    started_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)


class ComponentLifecycleManager:
    """Starts components strictly on demand, unloads idle app-owned models, and releases resources on quit."""

    def __init__(self, idle_unload_seconds: float = 300.0) -> None:
        self._lock = threading.RLock()
        self._idle_unload_seconds = idle_unload_seconds
        self._components: dict[str, ComponentRecord] = {}
        self._loaded_models: dict[str, float] = {}

    def mark_active(self, name: str, reason: str, ownership: str = "app_owned") -> None:
        now = time.time()
        with self._lock:
            rec = self._components.get(name)
            if rec is None:
                self._components[name] = ComponentRecord(name=name, ownership=ownership, reason=reason, active=True, started_at=now, last_used_at=now)
            else:
                rec.active = True
                rec.reason = reason
                rec.last_used_at = now

    def mark_stopped(self, name: str) -> bool:
        with self._lock:
            rec = self._components.get(name)
            if not rec:
                return False
            if rec.ownership == "user_managed":
                return False  # Never stop user-managed external services
            rec.active = False
            return True

    def mark_model_loaded(self, model_id: str) -> None:
        with self._lock:
            self._loaded_models[model_id] = time.time()
            self.mark_active(f"model:{model_id}", reason="On-demand inference", ownership="app_owned")

    def sweep_idle_models(self, now: float | None = None, memory_pressure: bool = False) -> list[str]:
        ts = now if now is not None else time.time()
        threshold = 5.0 if memory_pressure else self._idle_unload_seconds
        unloaded: list[str] = []
        with self._lock:
            for mid, last_ts in list(self._loaded_models.items()):
                if (ts - last_ts) >= threshold:
                    del self._loaded_models[mid]
                    self.mark_stopped(f"model:{mid}")
                    unloaded.append(mid)
        return unloaded

    def quit_and_stop_all(self) -> list[str]:
        """Stop all application-owned components and unload app-owned models (preserving user-managed services)."""
        stopped: list[str] = []
        with self._lock:
            for name, rec in self._components.items():
                if rec.active and rec.ownership == "app_owned":
                    rec.active = False
                    stopped.append(name)
            self._loaded_models.clear()
        return stopped

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_components": [
                    {"name": c.name, "ownership": c.ownership, "reason": c.reason, "last_used_at": c.last_used_at}
                    for c in self._components.values()
                    if c.active
                ],
                "loaded_models": list(self._loaded_models.keys()),
                "process_rss_mb": self.measure_process_rss_mb(),
            }

    def unload_model_from_runtime(self, model_id: str, ollama_url: str = "") -> bool:
        """Issue real Ollama keep_alive=0 eviction if local HTTP URL is configured, then mark unloaded."""
        evicted = False
        if ollama_url and "/api/generate" in ollama_url:
            import json as _json
            import urllib.request as _req
            try:
                body = _json.dumps({"model": model_id, "keep_alive": 0}).encode("utf-8")
                req = _req.Request(ollama_url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with _req.urlopen(req, timeout=2):
                    evicted = True
            except Exception:
                evicted = False
        with self._lock:
            self._loaded_models.pop(model_id, None)
            self.mark_stopped(f"model:{model_id}")
        return evicted

    @staticmethod
    def measure_process_rss_mb() -> float:
        from pathlib import Path
        status = Path("/proc/self/status")
        if status.exists():
            for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
        try:
            import resource as _res, sys as _sys
            ru = _res.getrusage(_res.RUSAGE_SELF).ru_maxrss
            if ru > 0:
                return round(ru / (1024.0 * 1024.0) if _sys.platform == "darwin" else ru / 1024.0, 2)
        except Exception:
            pass
        if os.name == "nt":
            try:
                import ctypes
                class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", ctypes.c_ulong),
                        ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]
                pmc = _PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(pmc)
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.GetCurrentProcess.restype = ctypes.c_void_p
                hproc = k32.GetCurrentProcess()
                get_mem = getattr(k32, "K32GetProcessMemoryInfo", None)
                if get_mem is None:
                    psapi = ctypes.WinDLL("psapi", use_last_error=True)
                    get_mem = psapi.GetProcessMemoryInfo
                get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
                get_mem.restype = ctypes.c_int
                if get_mem(hproc, ctypes.byref(pmc), pmc.cb) and pmc.WorkingSetSize > 0:
                    return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
            except Exception:
                pass
        return 0.0
