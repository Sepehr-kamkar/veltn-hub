"""Veltn Core v1.1.3 — Zero-Config Cross-Platform Hardware Accelerator (CUDA / Metal / Vulkan / DirectML / NPU / C-SIMD)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Any


class VeltnHardwareAccelerator:
    """Auto-detects NVIDIA CUDA, Apple Metal, AMD ROCm/Vulkan, Windows DirectML/NPU, and CPU SIMD without manual toggles."""

    def __init__(self) -> None:
        self._cached: dict[str, Any] | None = None

    @staticmethod
    def _run_quick(cmd: list[str], timeout: float = 2.5) -> str:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return (proc.stdout or "").strip() if proc.returncode == 0 else ""
        except Exception:
            return ""

    @staticmethod
    def _total_ram_gb() -> float:
        try:
            if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
                return round((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3), 1)
        except Exception:
            pass
        try:
            import psutil  # type: ignore
            return round(psutil.virtual_memory().total / (1024 ** 3), 1)
        except Exception:
            return 8.0

    def detect(self, force: bool = False) -> dict[str, Any]:
        if self._cached is not None and not force:
            return dict(self._cached)

        sys_os = platform.system()
        arch = platform.machine().lower()
        cpu_threads = max(2, os.cpu_count() or 4)
        ram_gb = self._total_ram_gb()

        backend = "cpu_simd"
        gpu_name = "CPU Veltn-C v1.0.1 SIMD"
        vram_mb = 0
        npu_detected = False
        available_backends: list[str] = ["cpu_simd"]

        # 1. Apple Silicon Metal + Apple Neural Engine (NPU)
        if sys_os == "Darwin" and ("arm" in arch or "aarch64" in arch):
            backend = "metal"
            gpu_name = "Apple Silicon GPU (Metal)"
            vram_mb = int(ram_gb * 1024 * 0.65)
            npu_detected = True
            available_backends.extend(["metal", "apple_ane_npu"])

        # 2. NVIDIA CUDA
        if shutil.which("nvidia-smi"):
            out = self._run_quick(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            if out:
                first = out.splitlines()[0].split(",")
                gpu_name = first[0].strip()
                try:
                    vram_mb = int(float(first[1].strip()))
                except Exception:
                    vram_mb = 4096
                backend = "cuda"
                available_backends.append("cuda")

        # 3. AMD ROCm / Vulkan
        if backend == "cpu_simd" and shutil.which("rocm-smi"):
            out = self._run_quick(["rocm-smi", "--showproductname"])
            if out:
                backend = "rocm"
                gpu_name = "AMD Radeon / ROCm GPU"
                vram_mb = 8192
                available_backends.append("rocm")

        if shutil.which("vulkaninfo"):
            available_backends.append("vulkan")
            if backend == "cpu_simd":
                backend = "vulkan"
                gpu_name = "Vulkan-Accelerated GPU"

        # 4. Windows DirectML / NPU hint
        if sys_os == "Windows" and backend == "cpu_simd":
            available_backends.append("directml")

        # Optimal fast SLM tier recommendation (8B-14B focus for local speed + precision)
        effective_mem_gb = max(vram_mb / 1024.0, ram_gb * 0.6)
        if effective_mem_gb >= 14.0:
            slm_tier = "14B-Q4 (Fast Pro)"
            recommended_model = "qwen2.5-coder:14b-q4_K_M"
            gpu_layers = -1 if backend in ("cuda", "metal", "rocm", "vulkan") else 0
            ctx_size = 16384
        elif effective_mem_gb >= 7.5:
            slm_tier = "7B-8B-Q4 (Balanced Fast)"
            recommended_model = "qwen2.5:7b-instruct-q4_K_M"
            gpu_layers = -1 if backend in ("cuda", "metal", "rocm", "vulkan") else 0
            ctx_size = 8192
        elif effective_mem_gb >= 4.0:
            slm_tier = "3B-4B-Q4 (Ultra-Light)"
            recommended_model = "gemma3:4b-q4_K_M"
            gpu_layers = 24 if backend in ("cuda", "metal", "rocm", "vulkan") else 0
            ctx_size = 4096
        else:
            slm_tier = "1.58-Bit Ternary CPU (BitNet Zero-GPU)"
            recommended_model = "bitnet-b1.58-2B-4T-gguf"
            gpu_layers = 0
            ctx_size = 4096

        result = {
            "os": sys_os,
            "arch": arch,
            "cpu_threads": cpu_threads,
            "ram_gb": ram_gb,
            "active_backend": backend,
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "npu_detected": npu_detected,
            "available_backends": sorted(set(available_backends)),
            "recommended_slm_tier": slm_tier,
            "recommended_model": recommended_model,
            "optimal_gpu_layers": gpu_layers,
            "optimal_ctx_size": ctx_size,
            "optimal_threads": max(2, cpu_threads - 1),
        }
        self._cached = result
        return dict(result)
