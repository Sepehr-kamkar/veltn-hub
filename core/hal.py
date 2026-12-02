"""Cross-platform Hardware Abstraction Layer (HAL) with per-device probes (/core/hal.py)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class AcceleratorDevice:
    device_id: str
    vendor: str  # "nvidia" | "amd" | "intel" | "apple" | "cpu"
    name: str
    backend: str  # "cuda" | "rocm" | "metal" | "openvino" | "cpu"
    memory_total_mb: int | None = None
    memory_free_mb: int | None = None
    driver_version: str = "unknown"
    healthy: bool = True
    unified_memory: bool = False


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    arch: str
    cpu_cores: int
    total_ram_mb: int
    available_ram_mb: int
    gpu_detected: str
    recommended_threads: int
    recommended_local_ctx: int
    accelerators: tuple[AcceleratorDevice, ...] = field(default=())
    disk_free_mb: int = 0
    isolation_ready: bool = True
    probe_latency_ms: float = 0.0


def _read_memory_mb() -> tuple[int, int]:
    """Read total & available physical RAM in MB on Windows, Linux, and macOS."""
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return int(stat.ullTotalPhys // (1024 * 1024)), int(stat.ullAvailPhys // (1024 * 1024))
        except Exception:
            pass
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            tot = int(out) // (1024 * 1024)
            return tot, tot // 2
        except Exception:
            pass
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return 0, 0
    total_kb = 0
    avail_kb = 0
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemTotal:"):
            total_kb = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kb = int(line.split()[1])
    return total_kb // 1024, avail_kb // 1024


def _probe_accelerators(total_ram_mb: int, avail_ram_mb: int) -> tuple[AcceleratorDevice, ...]:
    devices: list[AcceleratorDevice] = []
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        devices.append(
            AcceleratorDevice(
                device_id="apple:0",
                vendor="apple",
                name="Apple Silicon Unified GPU/NPU",
                backend="metal",
                memory_total_mb=total_ram_mb or None,
                memory_free_mb=avail_ram_mb or None,
                driver_version="metal",
                healthy=True,
                unified_memory=True,
            )
        )
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi and os.name == "nt":
        for cand in (
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ):
            if Path(cand).exists():
                nvsmi = cand
                break
    if nvsmi:
        try:
            proc = subprocess.run(
                [
                    nvsmi,
                    "--query-gpu=index,name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 5:
                        devices.append(
                            AcceleratorDevice(
                                device_id=f"cuda:{parts[0]}",
                                vendor="nvidia",
                                name=parts[1],
                                backend="cuda",
                                memory_total_mb=int(float(parts[2])) if parts[2].replace(".", "").isdigit() else None,
                                memory_free_mb=int(float(parts[3])) if parts[3].replace(".", "").isdigit() else None,
                                driver_version=parts[4] or "unknown",
                                healthy=True,
                                unified_memory=False,
                            )
                        )
        except (OSError, subprocess.TimeoutExpired):
            pass

    if not devices:
        devices.append(
            AcceleratorDevice(
                device_id="cpu:0",
                vendor="cpu",
                name=platform.processor() or f"{platform.machine()} CPU",
                backend="cpu",
                memory_total_mb=total_ram_mb or None,
                memory_free_mb=avail_ram_mb or None,
                driver_version=sys.version.split()[0],
                healthy=True,
                unified_memory=True,
            )
        )
    return tuple(devices)


def discover_hardware() -> HardwareProfile:
    t0 = time.perf_counter()
    cores = os.cpu_count() or 1
    total_mb, avail_mb = _read_memory_mb()
    devices = _probe_accelerators(total_mb, avail_mb)
    primary_gpu = next((d.name for d in devices if d.vendor != "cpu"), "CPU-only")
    try:
        disk_free_mb = shutil.disk_usage(Path.cwd()).free // (1024 * 1024)
    except OSError:
        disk_free_mb = 0

    rec_threads = max(1, min(cores, cores - 1 if cores > 2 else cores))
    if avail_mb >= 8192:
        rec_ctx = 8192
    elif avail_mb >= 2048:
        rec_ctx = 4096
    else:
        rec_ctx = 2048

    return HardwareProfile(
        os_name=platform.system(),
        arch=platform.machine(),
        cpu_cores=cores,
        total_ram_mb=total_mb,
        available_ram_mb=avail_mb,
        gpu_detected=primary_gpu,
        recommended_threads=rec_threads,
        recommended_local_ctx=rec_ctx,
        accelerators=devices,
        disk_free_mb=disk_free_mb,
        isolation_ready=bool(sys.executable and Path(sys.executable).exists()),
        probe_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
