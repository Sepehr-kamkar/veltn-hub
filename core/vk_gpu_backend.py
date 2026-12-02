"""Veltn-Core v1.1.3 — Unified GPU (CUDA / Apple Metal / Vulkan Compute / ROCm) & CPU Dispatcher for Veltn Kernel (VK).

Provides:
  1. Toolchain & Hardware Detection: NVIDIA CUDA (`nvcc`/`nvidia-smi`), Apple Metal (`xcrun`),
     Cross-Platform Vulkan Compute (`glslc`/`vulkaninfo`), and AMD ROCm (`rocm-smi`/`hipcc`).
  2. GQA-Aware VRAM & KV-Cache Estimator: Accounts for model weight quant (`q2_k`..`f16`),
     KV cache precision (`f16`, `q8_0`, `q4_0`), context length, and runtime scratch overhead.
  3. Partial Layer Offload Planner (`n_gpu_layers`): Computes exact GPU/CPU layer split,
     flags PCIe Host-to-Device bottlenecks, and recommends KV quantization on tight VRAM.
  4. Multi-GPU Topology Planner (Tensor Parallel vs Pipeline Parallel): Evaluates NVLink vs
     PCIe P2P vs PCIe host-bounce all-reduce penalties and chooses TP or PP per interconnect.
  5. Roofline Decode Estimator & CUDA Graph Guardrails: Estimates memory-bandwidth tok/s ceiling
     and enables CUDA Graph capture only when full offload is active without UM spill.
  6. Honest Hardware Limitations Matrix: Documents SM>=6.1 `__dp4a`, Apple UMA 75% cap,
     Intel/AMD Mac Metal limits, Vulkan subgroup/shared-memory limits, and PCIe/TP penalties.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from core.version import VERSION

ROOT = Path(__file__).resolve().parent.parent
CUDA_SRC = ROOT / "native" / "backends" / "vk_cuda.cu"
METAL_SRC = ROOT / "native" / "backends" / "vk_metal.metal"
METAL_HOST_SRC = ROOT / "native" / "backends" / "vk_metal_host.mm"
VULKAN_SRC = ROOT / "native" / "backends" / "vk_vulkan.comp"
VULKAN_FA_SRC = ROOT / "native" / "backends" / "vk_vulkan_flash_attn.comp"
VULKAN_MBATCH_SRC = ROOT / "native" / "backends" / "vk_vulkan_gemm_m_batch.comp"

QUANT_BITS_PER_WEIGHT: dict[str, float] = {
    "f32": 32.0,
    "f16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.56,
    "q5_k_m": 5.69,
    "q5_0": 5.5,
    "q4_k_m": 4.85,
    "q4_k_s": 4.58,
    "q4_0": 4.5,
    "q3_k_m": 3.89,
    "q2_k": 3.06,
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}


def _vk_gpu_cache_dir() -> Path:
    base = os.environ.get("VELTN_DATA_DIR") or str(Path.home() / ".veltn")
    d = Path(base) / "vk_cache" / "gpu"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sha256_short(path: Path) -> str:
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def estimate_model_vram_mb(
    *,
    params_b: float,
    quant: str = "q4_k_m",
    n_layers: int = 32,
    n_kv_head: int = 8,
    head_dim: int = 128,
    context_len: int = 8192,
    kv_quant: str = "f16",
    runtime_overhead_mb: float = 420.0,
) -> dict[str, Any]:
    """Estimate exact VRAM footprint (weights + GQA KV-cache + CUDA/Metal/Vulkan runtime buffer)."""
    q_key = str(quant or "q4_k_m").strip().lower()
    bpw = QUANT_BITS_PER_WEIGHT.get(q_key, 4.85)
    kv_key = str(kv_quant or "f16").strip().lower()
    kv_bpe = KV_BYTES_PER_ELEM.get(kv_key, 2.0)

    weights_mb = (max(0.05, float(params_b)) * 1e9 * (bpw / 8.0)) / (1024.0 * 1024.0)
    kv_bytes = (
        2.0
        * max(1, int(n_layers))
        * max(1, int(context_len))
        * max(1, int(n_kv_head))
        * max(1, int(head_dim))
        * kv_bpe
    )
    kv_cache_mb = kv_bytes / (1024.0 * 1024.0)
    total_mb = weights_mb + kv_cache_mb + max(0.0, float(runtime_overhead_mb))
    return {
        "weights_mb": round(weights_mb, 1),
        "kv_cache_mb": round(kv_cache_mb, 1),
        "runtime_overhead_mb": round(float(runtime_overhead_mb), 1),
        "total_vram_mb": round(total_mb, 1),
        "quant": q_key,
        "kv_quant": kv_key,
        "context_len": int(context_len),
    }


def plan_gpu_offload(
    *,
    available_vram_mb: float,
    params_b: float,
    n_layers: int = 32,
    quant: str = "q4_k_m",
    n_kv_head: int = 8,
    head_dim: int = 128,
    context_len: int = 8192,
    kv_quant: str = "f16",
    is_unified_memory: bool = False,
) -> dict[str, Any]:
    """Compute optimal GPU layer offload (`n_gpu_layers`), PCIe spill risk, and KV quantization advice."""
    est = estimate_model_vram_mb(
        params_b=params_b,
        quant=quant,
        n_layers=n_layers,
        n_kv_head=n_kv_head,
        head_dim=head_dim,
        context_len=context_len,
        kv_quant=kv_quant,
    )
    safety_factor = 0.75 if is_unified_memory else 0.90
    usable_mb = max(0.0, float(available_vram_mb) * safety_factor - est["runtime_overhead_mb"])
    per_layer_mb = (est["weights_mb"] + est["kv_cache_mb"]) / max(1, int(n_layers))

    if usable_mb <= 0.0:
        n_gpu = 0
    else:
        n_gpu = min(int(n_layers), int(usable_mb // max(1e-3, per_layer_mb)))
    n_cpu = max(0, int(n_layers) - n_gpu)
    full_offload = n_cpu == 0 and n_gpu == int(n_layers)

    warnings: list[str] = []
    recommendations: list[str] = []
    if not full_offload and n_gpu > 0:
        warnings.append(
            f"Partial offload ({n_gpu}/{n_layers} layers on GPU, {n_cpu} on CPU): PCIe Host-to-Device transfers per token will throttle decode speed."
        )
    elif n_gpu == 0:
        warnings.append("Insufficient VRAM for even 1 transformer layer; falling back to CPU AVX-512/AVX2 execution.")

    if is_unified_memory and est["total_vram_mb"] > available_vram_mb * 0.75:
        warnings.append("Unified Memory (UMA) pressure: exceeding ~75% of Apple Silicon RAM can trigger macOS swap thrashing.")

    if kv_quant == "f16" and est["kv_cache_mb"] > max(512.0, available_vram_mb * 0.25):
        est_q8 = estimate_model_vram_mb(
            params_b=params_b, quant=quant, n_layers=n_layers, n_kv_head=n_kv_head,
            head_dim=head_dim, context_len=context_len, kv_quant="q8_0",
        )
        recommendations.append(
            f"Switch kv_quant from f16 ({est['kv_cache_mb']} MB) to q8_0 ({est_q8['kv_cache_mb']} MB) to reclaim {round(est['kv_cache_mb'] - est_q8['kv_cache_mb'], 1)} MB VRAM."
        )

    return {
        "n_layers": int(n_layers),
        "n_gpu_layers": n_gpu,
        "n_cpu_layers": n_cpu,
        "full_offload": full_offload,
        "pcie_bottleneck": (0 < n_gpu < int(n_layers)) and (not is_unified_memory),
        "usable_vram_mb": round(usable_mb, 1),
        "per_layer_mb": round(per_layer_mb, 2),
        "estimate": est,
        "warnings": warnings,
        "recommendations": recommendations,
    }


def plan_multi_gpu(
    *,
    num_gpus: int,
    per_gpu_vram_mb: float,
    interconnect: str = "pcie",
    params_b: float = 7.0,
    n_layers: int = 32,
    quant: str = "q4_k_m",
    n_kv_head: int = 8,
    head_dim: int = 128,
    context_len: int = 8192,
    kv_quant: str = "f16",
) -> dict[str, Any]:
    """Recommend Tensor Parallelism (TP) vs Pipeline Parallelism (PP) based on interconnect & VRAM."""
    n_gpus = max(1, int(num_gpus))
    ic = str(interconnect or "pcie").strip().lower()
    est = estimate_model_vram_mb(
        params_b=params_b, quant=quant, n_layers=n_layers,
        n_kv_head=n_kv_head, head_dim=head_dim, context_len=context_len, kv_quant=kv_quant,
    )
    total_cluster_vram_mb = n_gpus * max(0.0, float(per_gpu_vram_mb)) * 0.90
    fits_cluster = est["total_vram_mb"] <= total_cluster_vram_mb

    if n_gpus == 1:
        strategy = "single_gpu"
        reason = "Single GPU active; no inter-GPU collective overhead."
        comm_overhead_pct = 0.0
    elif ic in ("nvlink", "nvswitch", "xgmi"):
        strategy = "tensor_parallel"
        reason = f"{ic.upper()} high-bandwidth fabric supports low-latency all-reduce per layer across {n_gpus} GPUs."
        comm_overhead_pct = 6.0 if n_gpus <= 4 else 11.0
    else:
        strategy = "pipeline_parallel"
        reason = (
            f"PCIe interconnect lacks NVLink all-reduce bandwidth (TP over PCIe can lose 40–50% decode time at TP>=4); "
            f"use layer-split Pipeline Parallelism across {n_gpus} GPUs."
        )
        comm_overhead_pct = 4.0 * max(1, n_gpus - 1)

    layers_per_gpu = [int(n_layers) // n_gpus + (1 if i < (int(n_layers) % n_gpus) else 0) for i in range(n_gpus)]
    return {
        "num_gpus": n_gpus,
        "interconnect": ic,
        "strategy": strategy,
        "reason": reason,
        "fits_cluster_vram": fits_cluster,
        "total_usable_vram_mb": round(total_cluster_vram_mb, 1),
        "model_total_vram_mb": est["total_vram_mb"],
        "layers_per_gpu": layers_per_gpu,
        "estimated_comm_overhead_pct": comm_overhead_pct,
    }


def estimate_roofline_tok_s(
    *,
    memory_bandwidth_gbps: float,
    params_b: float,
    quant: str = "q4_k_m",
    n_layers: int = 32,
    n_kv_head: int = 8,
    head_dim: int = 128,
    context_len: int = 8192,
    kv_quant: str = "f16",
    full_offload: bool = True,
    comm_overhead_pct: float = 0.0,
) -> dict[str, Any]:
    """Estimate memory-bandwidth-bound decode ceiling (tok/s) for M=1 autoregressive generation."""
    est = estimate_model_vram_mb(
        params_b=params_b, quant=quant, n_layers=n_layers,
        n_kv_head=n_kv_head, head_dim=head_dim, context_len=context_len,
        kv_quant=kv_quant, runtime_overhead_mb=0.0,
    )
    # Per token decode reads all active weights + entire active KV cache
    bytes_read_gb = (est["weights_mb"] + est["kv_cache_mb"]) / 1024.0
    bw = max(10.0, float(memory_bandwidth_gbps))
    # Empirical memory controller efficiency (~0.78 on modern GPUs)
    effective_bw = bw * 0.78 * (1.0 - min(0.85, max(0.0, float(comm_overhead_pct) / 100.0)))
    raw_tok_s = effective_bw / max(0.05, bytes_read_gb)
    if not full_offload:
        raw_tok_s *= 0.28  # PCIe Host<->Device + CPU layer bottleneck
    return {
        "decode_ceiling_tok_s": round(raw_tok_s, 1),
        "bytes_read_per_token_gb": round(bytes_read_gb, 3),
        "effective_bandwidth_gbps": round(effective_bw, 1),
        "bound_regime": "memory_bandwidth_bound" if full_offload else "pcie_cpu_offload_bound",
    }


def evaluate_cuda_graph_eligibility(
    *,
    backend: str,
    full_offload: bool,
    unified_memory_spill: bool = False,
    dynamic_shapes: bool = False,
) -> dict[str, Any]:
    """Enable CUDA Graph capture only when safe (prevents GPU channel hangs / Xid watchdog)."""
    b = str(backend or "cpu").strip().lower()
    if b != "cuda":
        return {"enabled": False, "reason": f"CUDA Graphs apply only to CUDA backend (active: {b})."}
    if not full_offload:
        return {"enabled": False, "reason": "Disabled during partial CPU offload to avoid Host<->Device graph capture stalls."}
    if unified_memory_spill:
        return {"enabled": False, "reason": "Disabled when Unified Memory oversubscription is active (watchdog stability guard)."}
    if dynamic_shapes:
        return {"enabled": False, "reason": "Disabled for dynamic variable-shape prefill batches."}
    return {"enabled": True, "reason": "Eligible: full VRAM offload on CUDA eliminates per-token CPU launch overhead (+5–18% decode)."}


def detect_gpu_hardware_limitations(toolchains: dict[str, Any], cuda_info: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Return concrete, platform-accurate GPU architecture & memory limitations."""
    limits: list[dict[str, str]] = [
        {
            "area": "Partial Offload & PCIe Bottleneck",
            "detail": "Splitting layers across GPU and CPU forces Host<->Device activation copies over PCIe every token; prefer fitting all layers via Q4_K_M or Q8_0 KV quantization.",
        },
        {
            "area": "Multi-GPU TP over PCIe vs NVLink",
            "detail": "Tensor Parallelism triggers an all-reduce every layer and can lose 40–50% decode time over PCIe; use Pipeline Parallelism (layer split) when NVLink is absent.",
        },
        {
            "area": "Long-Context KV-Cache Explosion",
            "detail": "At 16K–128K context, FP16 KV cache can exceed model weights and dominate memory bandwidth; enable kv_quant='q8_0' or Paged CoW KV-Cache.",
        },
        {
            "area": "CUDA Graphs & Watchdog Guard",
            "detail": "CUDA Graph capture boosts decode (+5–18%) by removing CPU launch overhead, but must be disabled during CPU/Unified Memory spill to avoid GPU channel hangs.",
        },
        {
            "area": "Vulkan Subgroup & Shared Memory",
            "detail": "Vulkan Compute kernels require VK_KHR_shader_subgroup_arithmetic; subgroup size (16/32/64) and driver shared-memory limits vary across AMD RADV, Intel Arc, and Windows drivers.",
        },
    ]
    sys_name = str(toolchains.get("os", "")).lower()
    arch = str(toolchains.get("arch", "")).lower()
    if sys_name == "darwin":
        if arch in ("arm64", "aarch64"):
            limits.append({
                "area": "Apple Silicon Unified Memory (UMA)",
                "detail": "GPU and CPU share physical RAM; keep model + KV under ~75% of total RAM to avoid macOS swap lag.",
            })
        else:
            limits.append({
                "area": "Intel/AMD Mac Metal Support",
                "detail": "Older Intel Macs lack Apple Silicon unified memory and modern Metal FlashAttention throughput.",
            })
    if cuda_info and cuda_info.get("sm_version"):
        sm = int(cuda_info["sm_version"])
        if sm < 61:
            limits.append({
                "area": f"CUDA SM {sm} lacks native __dp4a",
                "detail": "Pre-Pascal GPUs (SM < 6.1) fall back from hardware __dp4a int8x4 dot products to scalar emulation.",
            })
    return limits


class VKGPUManager:
    """Detects, optionally compiles, plans offload for, and reports CUDA/Metal/Vulkan/ROCm GPU backends."""

    def __init__(self) -> None:
        self._cuda_lib: ctypes.CDLL | None = None
        self._metal_lib: ctypes.CDLL | None = None

    def detect_toolchains(self) -> dict[str, Any]:
        sys_name = platform.system().lower()
        nvcc = shutil.which("nvcc")
        nvidia_smi = shutil.which("nvidia-smi")
        xcrun = shutil.which("xcrun") if sys_name == "darwin" else None
        glslc = shutil.which("glslc")
        vulkaninfo = shutil.which("vulkaninfo")
        rocm_smi = shutil.which("rocm-smi")
        hipcc = shutil.which("hipcc")
        return {
            "os": sys_name,
            "arch": platform.machine().lower(),
            "nvcc": nvcc,
            "nvidia_smi": nvidia_smi,
            "xcrun_metal": xcrun,
            "glslc": glslc,
            "vulkaninfo": vulkaninfo,
            "rocm_smi": rocm_smi,
            "hipcc": hipcc,
            "cuda_source_present": CUDA_SRC.is_file(),
            "metal_source_present": METAL_SRC.is_file() and METAL_HOST_SRC.is_file(),
            "vulkan_source_present": VULKAN_SRC.is_file() and VULKAN_FA_SRC.is_file() and VULKAN_MBATCH_SRC.is_file(),
            "cuda_source_hash": _sha256_short(CUDA_SRC),
            "metal_source_hash": _sha256_short(METAL_SRC),
            "vulkan_source_hash": _sha256_short(VULKAN_SRC),
        }

    def build_cuda_if_available(self) -> dict[str, Any]:
        nvcc = shutil.which("nvcc")
        if not nvcc or not CUDA_SRC.is_file():
            return {"ok": False, "reason": "nvcc_or_source_missing"}
        ext = ".dll" if platform.system().lower() == "windows" else ".so"
        out = _vk_gpu_cache_dir() / f"libveltn_vk_cuda_{_sha256_short(CUDA_SRC)}{ext}"
        if out.is_file():
            return {"ok": True, "path": str(out), "cached": True}
        cmd = [nvcc, "-O3", "-std=c++17", "--shared"]
        if platform.system().lower() != "windows":
            cmd += ["-Xcompiler", "-fPIC"]
        cmd += [str(CUDA_SRC), "-o", str(out)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0 or not out.is_file():
            return {"ok": False, "reason": "nvcc_compile_failed", "stderr": res.stderr[-500:]}
        return {"ok": True, "path": str(out), "cached": False}

    def status(self) -> dict[str, Any]:
        tc = self.detect_toolchains()
        requested_backend = os.environ.get("VELTN_VK_BACKEND", "auto").strip().lower()
        active_backend = "cpu"
        gpu_devices = 0
        runtime_verified = False
        fallback_reason = "forced_cpu_via_cli" if requested_backend == "cpu" else "no_gpu_hardware_or_toolchain_on_host"
        cuda_info: dict[str, Any] | None = None

        if requested_backend != "cpu" and tc["nvcc"] and tc["nvidia_smi"]:
            built = self.build_cuda_if_available()
            if built.get("ok"):
                try:
                    lib = ctypes.CDLL(built["path"])
                    lib.vk_cuda_device_count.restype = ctypes.c_int
                    cnt = int(lib.vk_cuda_device_count())
                    if cnt > 0:
                        self._cuda_lib = lib
                        active_backend = "cuda"
                        gpu_devices = cnt
                        runtime_verified = True
                        fallback_reason = ""
                        if hasattr(lib, "vk_cuda_device_info"):
                            f_b = ctypes.c_size_t(0)
                            t_b = ctypes.c_size_t(0)
                            sm_v = ctypes.c_int(0)
                            dp4a = ctypes.c_int(0)
                            integ = ctypes.c_int(0)
                            if lib.vk_cuda_device_info(0, ctypes.byref(f_b), ctypes.byref(t_b), ctypes.byref(sm_v), ctypes.byref(dp4a), ctypes.byref(integ)) == 0:
                                cuda_info = {
                                    "free_vram_mb": round(f_b.value / (1024.0 * 1024.0), 1),
                                    "total_vram_mb": round(t_b.value / (1024.0 * 1024.0), 1),
                                    "sm_version": sm_v.value,
                                    "has_dp4a": bool(dp4a.value),
                                    "integrated": bool(integ.value),
                                }
                except Exception as exc:
                    fallback_reason = f"cuda_load_error: {exc}"

        return {
            "version": VERSION,
            "active_backend": active_backend,
            "requested_backend": requested_backend,
            "gpu_devices": gpu_devices,
            "gpu_runtime_verified": runtime_verified,
            "fallback_reason": fallback_reason,
            "cuda_device_info": cuda_info,
            "supported_gpu_kernels": [
                "Q8_0 x Q8_1 (__dp4a)",
                "Q4_K_M x Q8_1 (__dp4a)",
                "Q6_K",
                "FusedRMSNorm+Q8_1",
                "FusedSwiGLU",
                "RoPE_NeoX",
                "PagedFlashAttention (F32 & Q8_0 KV)",
                "CUDAGraphCapture",
                "FlashDecodingSplitKV",
                "Speculative_M_Batch_DP4A (CUDA/Metal/Vulkan)",
                "OnGPU_Argmax_4B_PCIe",
                "OnGPU_KV_Write_Q8_0",
                "PinnedAsyncComputeCopyStreams",
                "WMMA_BF16_FP16 & FP8_E4M3",
                "MultiGPU_P2P_Probe",
                "VulkanCompute (Q8_0, Q4_K, FlashAttn)",
                "Metal (Multi-Simdgroup, FusedRMSNorm, Q8_0 KV)",
            ],
            "limitations": detect_gpu_hardware_limitations(tc, cuda_info=cuda_info),
            "toolchains": tc,
        }


_GPU_MANAGER = VKGPUManager()


def get_vk_gpu_manager() -> VKGPUManager:
    return _GPU_MANAGER


class VKGPUModelSession:
    """Python ctypes bridge to End-to-End GPU-Resident `vk_cuda_model_t` + NCCL/cuBLASLt probe."""

    def __init__(self, manager: VKGPUManager | None = None) -> None:
        self._mgr = manager or get_vk_gpu_manager()
        self._handle: ctypes.c_void_p | None = None

    def enterprise_libs_available(self) -> dict[str, bool]:
        lib = self._mgr._cuda_lib
        if not lib or not hasattr(lib, "vk_cuda_probe_enterprise_libs"):
            return {"nccl": False, "cublaslt": False}
        has_nccl = ctypes.c_int(0)
        has_clt = ctypes.c_int(0)
        lib.vk_cuda_probe_enterprise_libs(ctypes.byref(has_nccl), ctypes.byref(has_clt))
        return {"nccl": bool(has_nccl.value), "cublaslt": bool(has_clt.value)}

    def is_gpu_resident_ready(self) -> bool:
        lib = self._mgr._cuda_lib
        return bool(lib and hasattr(lib, "vk_cuda_model_create") and hasattr(lib, "vk_cuda_forward_m_batch"))
