"""Hardware bandwidth micro-benchmark, 3-tier placement planner (VRAM/RAM/NVMe), & tok/s estimator (/core/model_fit.py).

Inspired by Colibrì's c/model_fit.py and c/resource_plan.py (Apache-2.0): measures real RAM bandwidth,
estimates VRAM & disk speed, and computes exact placement + decode tok/s for dense and MoE models.
"""

from __future__ import annotations

import os
import platform
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from core.hal import HardwareProfile, discover_hardware


@dataclass(frozen=True)
class BandwidthProfile:
    ram_gb_s: float
    vram_gb_s: float
    disk_gb_s: float
    disk_kind: str  # "nvme" | "ssd" | "hdd" | "unknown"
    vram_mb: int
    ram_mb: int
    available_ram_mb: int
    gpu_name: str
    measured_ms: float


@dataclass(frozen=True)
class PlacementPlan:
    model_id: str
    placement_mode: str  # "full_gpu" | "hybrid_gpu_ram" | "ram_only" | "disk_stream_moe" | "does_not_fit"
    gpu_layers: int  # -1 = all, 0 = cpu only, >0 = partial offload
    vram_used_mb: int
    ram_used_mb: int
    disk_stream_mb: int
    kv_cache_mb: int
    estimated_tok_s: float
    recommended_kv_slots: int
    reason: str


# Conservative VRAM bandwidth lookup (GB/s) for common consumer/workstation GPUs
_GPU_BW_TABLE: tuple[tuple[str, float], ...] = (
    ("5090", 1792.0),
    ("5080", 960.0),
    ("5070 ti", 896.0),
    ("5070", 672.0),
    ("4090", 1008.0),
    ("4080", 716.8),
    ("4070 ti", 504.0),
    ("4070", 504.0),
    ("3090", 936.0),
    ("3080", 760.0),
    ("3070", 448.0),
    ("a100", 1555.0),
    ("h100", 3350.0),
    ("rtx pro 4000", 448.0),
    ("apple", 200.0),
)


def measure_ram_bandwidth_gb_s(buffer_mb: int = 32, repeats: int = 3) -> float:
    """Measure practical memory copy bandwidth in GB/s using native C memcpy when available, else bytearray."""
    try:
        from core.veltn_native import VeltnNativeCore
        native_gbs = VeltnNativeCore().measure_ram_bandwidth_gbs(buffer_mb=min(32, max(4, buffer_mb)))
        if native_gbs > 0.0:
            return native_gbs
    except Exception:
        pass
    size = max(4, buffer_mb) * 1024 * 1024
    src = bytearray(size)
    best_gb_s = 0.0
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        dst = bytearray(src)
        dt = max(1e-6, time.perf_counter() - t0)
        # Read + write = 2 * size bytes moved
        gb_s = (2.0 * size) / (dt * 1e9)
        if gb_s > best_gb_s:
            best_gb_s = gb_s
        del dst
    return round(max(4.0, best_gb_s), 2)


def _estimate_gpu_bandwidth_gb_s(gpu_name: str, vram_mb: int) -> float:
    if vram_mb <= 0:
        return 0.0
    lower = gpu_name.lower()
    for key, bw in _GPU_BW_TABLE:
        if key in lower:
            return bw
    return 320.0 if vram_mb >= 12000 else 192.0


def _detect_disk_kind(target_dir: Optional[Path] = None) -> tuple[str, float]:
    if platform.system() == "Linux":
        try:
            for dev in Path("/sys/block").iterdir():
                if dev.name.startswith("nvme"):
                    return "nvme", 3.5
        except OSError:
            pass
    return "ssd", 1.8


def probe_bandwidth(hardware: Optional[HardwareProfile] = None, quick: bool = False) -> BandwidthProfile:
    t0 = time.perf_counter()
    hw = hardware or discover_hardware()
    vram_mb = max((d.memory_total_mb or 0 for d in hw.accelerators if d.vendor != "cpu"), default=0)
    gpu_name = next((d.name for d in hw.accelerators if d.vendor != "cpu"), "CPU Only")
    ram_bw = measure_ram_bandwidth_gb_s(buffer_mb=8 if quick else 32, repeats=2 if quick else 3)
    vram_bw = _estimate_gpu_bandwidth_gb_s(gpu_name, vram_mb)
    disk_kind, disk_bw = _detect_disk_kind()
    return BandwidthProfile(
        ram_gb_s=ram_bw,
        vram_gb_s=vram_bw,
        disk_gb_s=disk_bw,
        disk_kind=disk_kind,
        vram_mb=vram_mb,
        ram_mb=hw.total_ram_mb,
        available_ram_mb=hw.available_ram_mb or hw.total_ram_mb,
        gpu_name=gpu_name,
        measured_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def plan_model_placement(
    model_id: str,
    params_b: float,
    active_params_b: Optional[float] = None,
    quant_bits: float = 4.5,
    context_tokens: int = 8192,
    total_layers: int = 48,
    bw: Optional[BandwidthProfile] = None,
) -> PlacementPlan:
    """Compute 3-tier VRAM/RAM/NVMe placement and estimated decode tok/s."""
    prof = bw or probe_bandwidth(quick=True)
    active_b = active_params_b if (active_params_b and active_params_b > 0) else params_b
    is_moe = active_b < (params_b * 0.75)

    # Total weights size in MB and per-token bytes read (in GB)
    weights_mb = max(256, int(params_b * (quant_bits / 8.0) * 1024.0))
    active_gb = max(0.25, active_b * (quant_bits / 8.0))
    # f16 KV cache estimate (~0.08 MB per token per 10B params)
    kv_cache_mb = max(128, int((context_tokens / 1024.0) * max(1.0, active_b) * 16.0))
    overhead_mb = 768

    usable_vram = max(0, prof.vram_mb - 1024)
    usable_ram = max(1024, int(prof.available_ram_mb * 0.85))
    kv_slots = 4 if (usable_vram > weights_mb + kv_cache_mb * 2 or usable_ram > weights_mb + kv_cache_mb * 4) else 1

    # 1. Full GPU placement
    if usable_vram >= (weights_mb + kv_cache_mb + overhead_mb) and prof.vram_gb_s > 0:
        est_tok = round(min(300.0, (prof.vram_gb_s * 0.68) / active_gb), 1)
        return PlacementPlan(
            model_id=model_id,
            placement_mode="full_gpu",
            gpu_layers=-1,
            vram_used_mb=weights_mb + kv_cache_mb + overhead_mb,
            ram_used_mb=512,
            disk_stream_mb=0,
            kv_cache_mb=kv_cache_mb,
            estimated_tok_s=est_tok,
            recommended_kv_slots=kv_slots,
            reason=f"Full GPU residency on {prof.gpu_name} ({weights_mb} MB weights + {kv_cache_mb} MB KV fit in {prof.vram_mb} MB VRAM).",
        )

    # 2. Hybrid GPU + RAM placement (offload hot layers to VRAM, remainder in RAM)
    if usable_vram >= 2048 and (usable_vram + usable_ram) >= (weights_mb + kv_cache_mb + overhead_mb):
        vram_for_weights = max(0, usable_vram - kv_cache_mb - overhead_mb)
        frac_gpu = min(0.95, vram_for_weights / max(1, weights_mb))
        gpu_layers = max(1, int(total_layers * frac_gpu))
        ram_weights = max(0, weights_mb - vram_for_weights)
        # Blended bandwidth: time = gpu_gb/vram_bw + ram_gb/ram_bw
        t_gpu = (active_gb * frac_gpu) / max(1.0, prof.vram_gb_s * 0.65)
        t_ram = (active_gb * (1.0 - frac_gpu)) / max(1.0, prof.ram_gb_s * 0.70)
        est_tok = round(1.0 / max(1e-4, t_gpu + t_ram), 1)
        return PlacementPlan(
            model_id=model_id,
            placement_mode="hybrid_gpu_ram",
            gpu_layers=gpu_layers,
            vram_used_mb=vram_for_weights + kv_cache_mb + overhead_mb,
            ram_used_mb=ram_weights + 512,
            disk_stream_mb=0,
            kv_cache_mb=kv_cache_mb,
            estimated_tok_s=est_tok,
            recommended_kv_slots=max(1, kv_slots // 2),
            reason=f"Hybrid GPU+RAM offload: {gpu_layers}/{total_layers} layers on {prof.gpu_name}, remainder in system RAM.",
        )

    # 3. RAM-only placement
    if usable_ram >= (weights_mb + kv_cache_mb + overhead_mb):
        est_tok = round((prof.ram_gb_s * 0.65) / active_gb, 1)
        return PlacementPlan(
            model_id=model_id,
            placement_mode="ram_only",
            gpu_layers=0,
            vram_used_mb=0,
            ram_used_mb=weights_mb + kv_cache_mb + overhead_mb,
            disk_stream_mb=0,
            kv_cache_mb=kv_cache_mb,
            estimated_tok_s=est_tok,
            recommended_kv_slots=1,
            reason=f"Full RAM residency ({weights_mb} MB in {prof.available_ram_mb} MB available RAM, CPU decode).",
        )

    # 4. MoE disk streaming (Colibrì-style VRAM/RAM dense + NVMe cold experts)
    dense_mb = int(active_gb * 1024 * 0.65)
    if is_moe and (usable_vram + usable_ram) >= (dense_mb + kv_cache_mb + overhead_mb):
        disk_mb = max(0, weights_mb - dense_mb)
        t_disk = (active_gb * 0.5) / max(0.5, prof.disk_gb_s)
        t_mem = (active_gb * 0.5) / max(1.0, prof.ram_gb_s * 0.65)
        est_tok = round(1.0 / max(1e-4, t_disk + t_mem), 2)
        return PlacementPlan(
            model_id=model_id,
            placement_mode="disk_stream_moe",
            gpu_layers=max(0, int(total_layers * 0.25)) if usable_vram >= 4096 else 0,
            vram_used_mb=min(usable_vram, dense_mb),
            ram_used_mb=dense_mb + kv_cache_mb,
            disk_stream_mb=disk_mb,
            kv_cache_mb=kv_cache_mb,
            estimated_tok_s=est_tok,
            recommended_kv_slots=1,
            reason=f"3-tier MoE streaming (dense layers in memory, {disk_mb} MB cold experts streamed from {prof.disk_kind.upper()}).",
        )

    return PlacementPlan(
        model_id=model_id,
        placement_mode="does_not_fit",
        gpu_layers=0,
        vram_used_mb=0,
        ram_used_mb=0,
        disk_stream_mb=0,
        kv_cache_mb=kv_cache_mb,
        estimated_tok_s=0.0,
        recommended_kv_slots=0,
        reason=f"Insufficient memory: requires {weights_mb + kv_cache_mb} MB, available {usable_vram + usable_ram} MB.",
    )


def auto_tune_runtime_params(
    model_size_gb: float = 4.5,
    hardware: Optional[HardwareProfile] = None,
) -> dict[str, Any]:
    """Auto-tune inference runtime knobs from live hardware: GPU layers, ctx, threads, batch/ubatch, FA, mlock, KV quant, slots."""
    hw = hardware or discover_hardware()
    vram_mb = max((d.memory_total_mb or 0 for d in hw.accelerators if d.vendor != "cpu"), default=0)
    ram_mb = getattr(hw, "ram_total_mb", 0) or 8192
    cpu_cores = os.cpu_count() or 2
    threads = max(1, cpu_cores if cpu_cores <= 4 else cpu_cores - 1)
    model_mb = int(max(0.5, float(model_size_gb)) * 1024)

    if vram_mb >= model_mb + 1536:
        gpu_layers = -1
        ctx_len = 8192 if vram_mb >= 12000 else 4096
        batch_size = 512
        ubatch_size = 256
        parallel_slots = 4 if vram_mb >= 12000 else 2
        kv_quant = "q8_0"
    elif vram_mb >= 2048:
        ratio = max(0.1, min(0.9, (vram_mb - 1024) / max(1, model_mb)))
        gpu_layers = max(1, int(32 * ratio))
        ctx_len = 4096
        batch_size = 256
        ubatch_size = 128
        parallel_slots = 2
        kv_quant = "q8_0"
    else:
        gpu_layers = 0
        ctx_len = 4096 if ram_mb >= 8000 else 2048
        batch_size = 256
        ubatch_size = 128
        parallel_slots = 2 if ram_mb >= 8000 else 1
        kv_quant = "q8_0" if ram_mb < 16000 else "f16"

    return {
        "gpu_layers": gpu_layers,
        "ctx_len": ctx_len,
        "threads": threads,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "flash_attention": True,
        "mlock": bool(ram_mb >= model_mb + 4096),
        "kv_quant": kv_quant,
        "parallel_slots": parallel_slots,
    }
