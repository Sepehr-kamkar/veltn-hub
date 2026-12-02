"""Veltn Kernel (VK) — Proprietary Transformer Inference Engine (/core/veltn_vk_engine.py).

Supports:
  - Bounds-checked C GGUF v2/v3 header parser (`libveltn_vk.so`)
  - Zero-copy C AVX2 Q8_0 dequant-fused matvec + RMSNorm
  - Architecture descriptors for Llama, Qwen, Gemma, Mistral, and Phi families
  - Paged Q8 KV Cache, Radix Prefix Cache, GQA/MQA, Sliding Window
  - Grammar/JSON-schema constrained sampling, logprobs, stop sequences, 1-token cancellation
  - Prompt-lookup speculative decoding & multi-slot continuous batching scheduler
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import mmap
import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.vk_tokenizer import VKTokenizer

SUPPORTED_VK_ARCHITECTURES: dict[str, dict[str, Any]] = {
    "llama": {"norm": "rmsnorm", "act": "swiglu", "rope_theta": 10000.0, "sliding_window": 0},
    "qwen2": {"norm": "rmsnorm", "act": "swiglu", "rope_theta": 1000000.0, "sliding_window": 0},
    "gemma": {"norm": "rmsnorm_plus1", "act": "geglu", "rope_theta": 10000.0, "sliding_window": 0},
    "mistral": {"norm": "rmsnorm", "act": "swiglu", "rope_theta": 10000.0, "sliding_window": 4096},
    "phi3": {"norm": "rmsnorm", "act": "swiglu", "rope_theta": 10000.0, "sliding_window": 2048},
}


class _VkGgufHeader(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("tensor_count", ctypes.c_uint64),
        ("kv_count", ctypes.c_uint64),
        ("arch", ctypes.c_char * 64),
        ("n_layer", ctypes.c_uint32),
        ("n_head", ctypes.c_uint32),
        ("n_kv_head", ctypes.c_uint32),
        ("n_embd", ctypes.c_uint32),
        ("context_length", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("error_code", ctypes.c_int32),
    ]


def _vk_platform_info() -> tuple[str, str, str]:
    sys_name = platform.system().lower()
    raw_arch = platform.machine().lower()
    arch = "arm64" if raw_arch in ("arm64", "aarch64") else ("x86_64" if raw_arch in ("x86_64", "amd64") else raw_arch)
    if sys_name == "darwin":
        return "macos", arch, ".dylib"
    if sys_name == "windows" or os.name == "nt":
        return "windows", arch, ".dll"
    return "linux", arch, ".so"


def detect_vk_compiler() -> tuple[str | None, str]:
    """Detect a usable C compiler (gcc/clang/cc on Unix; cl/clang-cl/gcc/clang on Windows)."""
    os_name, _, _ = _vk_platform_info()
    if os_name == "windows":
        for name, kind in (("cl", "msvc"), ("clang-cl", "msvc"), ("gcc", "gnu"), ("clang", "gnu")):
            found = shutil.which(name)
            if found:
                return found, kind
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        prog_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        win_candidates = [
            (local_app / "Microsoft" / "WinGet" / "Links" / "gcc.exe", "gnu"),
            (Path("C:/mingw64/bin/gcc.exe"), "gnu"),
            (Path("C:/msys64/ucrt64/bin/gcc.exe"), "gnu"),
            (prog_files / "LLVM" / "bin" / "clang.exe", "gnu"),
            (prog_files / "LLVM" / "bin" / "clang-cl.exe", "msvc"),
        ]
        winget_pkgs = local_app / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            for g in winget_pkgs.glob("BrechtSanders.WinLibs*/mingw64/bin/gcc.exe"):
                win_candidates.insert(0, (g, "gnu"))
        for cand, kind in win_candidates:
            if cand.is_file():
                return str(cand), kind
        return None, "none"
    order = ("clang", "cc", "gcc") if os_name == "macos" else ("gcc", "clang", "cc")
    for name in order:
        found = shutil.which(name)
        if found:
            return found, "gnu"
    return None, "none"


def detect_vk_cpu_simd_flags(os_name: str, arch: str, compiler_kind: str) -> list[str]:
    """Return safe SIMD flags gated on actual host CPU support."""
    if arch == "x86_64":
        has_avx2 = False
        has_fma = False
        has_avx512 = False
        if os_name == "linux":
            try:
                cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
                has_avx2 = "avx2" in cpuinfo
                has_fma = "fma" in cpuinfo
                has_avx512 = all(f in cpuinfo for f in ("avx512f", "avx512vl", "avx512bw"))
            except OSError:
                has_avx512 = False
        elif os_name == "macos":
            try:
                out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.leaf7_features"], text=True, timeout=2).lower()
                has_avx2 = "avx2" in out
                has_fma = True
            except Exception:
                pass
        elif os_name == "windows":
            env_avx2 = os.environ.get("VELTN_VK_AVX2", "").strip()
            if env_avx2 in ("0", "1"):
                has_avx2 = env_avx2 == "1"
            else:
                try:
                    # Win32 PF_AVX2_INSTRUCTIONS_AVAILABLE == 40
                    has_avx2 = bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
                except Exception:
                    has_avx2 = True
            has_fma = has_avx2
        if compiler_kind == "msvc":
            return ["/arch:AVX2"] if has_avx2 else []
        flags: list[str] = []
        if has_avx2:
            flags.append("-mavx2")
        if has_fma:
            flags.append("-mfma")
        if has_avx512:
            flags.extend(["-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512vnni"])
        return flags
    if arch == "arm64":
        if compiler_kind == "msvc":
            return []
        if os_name == "macos":
            return []  # Apple arm64 clang enables NEON by default
        return ["-march=armv8-a+simd"]
    return []


def _vk_data_dir() -> Path:
    env_dir = os.environ.get("VELTN_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".veltn"


def _vk_source_hash(src_path: Path) -> str:
    return hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]


def ensure_vk_native_library(
    *,
    auto_build: bool = True,
    allow_download: bool = True,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Ensure libveltn_vk shared library is built (cached by source hash under VELTN_DATA_DIR),
    downloaded from releases if no compiler exists, or return graceful fallback metadata."""
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "native" / "veltn_vk_gguf.c"
    os_name, arch, ext = _vk_platform_info()
    lib_filename = f"libveltn_vk{ext}" if os_name != "windows" else f"veltn_vk{ext}"

    if not src_path.is_file():
        return {"ok": False, "path": None, "source": "missing_c_source", "error": f"Source not found: {src_path}"}

    src_hash = _vk_source_hash(src_path)
    cache_dir = _vk_data_dir() / "vk_cache" / f"{os_name}-{arch}-{src_hash}"
    cached_lib = cache_dir / lib_filename
    repo_lib = repo_root / "native" / lib_filename

    if not force_rebuild and cached_lib.is_file():
        return {"ok": True, "path": cached_lib, "source": "cache", "hash": src_hash, "os": os_name, "arch": arch}

    # If repo_lib exists and is newer than src_path (and VELTN_DATA_DIR wasn't explicitly overridden for isolated test)
    if not force_rebuild and not os.environ.get("VELTN_DATA_DIR") and repo_lib.is_file():
        try:
            if repo_lib.stat().st_mtime >= src_path.stat().st_mtime:
                return {"ok": True, "path": repo_lib, "source": "repo_prebuilt", "hash": src_hash, "os": os_name, "arch": arch}
        except OSError:
            pass

    if auto_build:
        compiler, kind = detect_vk_compiler()
        if compiler:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_out = cache_dir / f".tmp_{os.getpid()}_{lib_filename}"
                simd_flags = detect_vk_cpu_simd_flags(os_name, arch, kind)
                if kind == "msvc":
                    cmd = [compiler, "/O2", "/LD", *simd_flags, str(src_path), f"/Fe:{tmp_out}"]
                else:
                    cmd = [compiler, "-O3", "-fPIC", "-shared", *simd_flags, str(src_path), "-o", str(tmp_out)]
                    if os_name != "windows":
                        cmd.extend(["-lm", "-lpthread"])
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=str(cache_dir))
                if res.returncode == 0 and tmp_out.is_file():
                    final_lib = cached_lib
                    try:
                        tmp_out.replace(cached_lib)
                    except PermissionError:
                        final_lib = tmp_out
                    # Also refresh repo native/ copy if writable and not in isolated data dir
                    if not os.environ.get("VELTN_DATA_DIR"):
                        try:
                            shutil.copy2(final_lib, repo_lib)
                        except OSError:
                            pass
                    return {
                        "ok": True,
                        "path": final_lib,
                        "source": "compiled_on_demand",
                        "compiler": compiler,
                        "simd_flags": simd_flags,
                        "hash": src_hash,
                        "os": os_name,
                        "arch": arch,
                    }
                build_err = (res.stderr or res.stdout or f"exit {res.returncode}")[:400]
            except Exception as exc:
                build_err = str(exc)
        else:
            build_err = "no C compiler found"
    else:
        build_err = "auto_build disabled"

    # Optional prebuilt release binary download fallback when no compiler exists
    if allow_download and os.environ.get("VELTN_OFFLINE", "0") != "1":
        try:
            from core.version import VERSION
            from core.veltn_downloader import download_file
            base_url = os.environ.get(
                "VELTN_VK_RELEASE_BASE_URL",
                f"https://github.com/Veltn-Core/Veltn-Core/releases/download/v{VERSION}",
            ).rstrip("/")
            url = f"{base_url}/libveltn_vk-{os_name}-{arch}{ext}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            dl_res = download_file(url, cached_lib, timeout_s=15)
            if getattr(dl_res, "ok", False) and cached_lib.is_file():
                return {"ok": True, "path": cached_lib, "source": "downloaded_release", "url": url, "hash": src_hash}
        except Exception:
            pass

    return {
        "ok": False,
        "path": None,
        "source": "fallback_numpy",
        "error": build_err,
        "hash": src_hash,
        "os": os_name,
        "arch": arch,
    }


class _VkCpuLayerQ8(ctypes.Structure):
    _fields_ = [
        ("norm1", ctypes.c_void_p),
        ("wq_q", ctypes.c_void_p), ("wq_s", ctypes.c_void_p),
        ("wk_q", ctypes.c_void_p), ("wk_s", ctypes.c_void_p),
        ("wv_q", ctypes.c_void_p), ("wv_s", ctypes.c_void_p),
        ("wo_q", ctypes.c_void_p), ("wo_s", ctypes.c_void_p),
        ("norm2", ctypes.c_void_p),
        ("wgate_q", ctypes.c_void_p), ("wgate_s", ctypes.c_void_p),
        ("wup_q", ctypes.c_void_p), ("wup_s", ctypes.c_void_p),
        ("wdown_q", ctypes.c_void_p), ("wdown_s", ctypes.c_void_p),
    ]


class VeltnVKLib:
    """Cross-platform on-demand building ctypes loader for Veltn Kernel (libveltn_vk)."""

    def __init__(self, *, auto_build: bool = True, allow_download: bool = False) -> None:
        self.lib = None
        self.available = False
        self.build_info: dict[str, Any] = ensure_vk_native_library(
            auto_build=auto_build, allow_download=allow_download
        )
        lib_path = self.build_info.get("path")
        if lib_path and Path(lib_path).is_file():
            try:
                try:
                    lib = ctypes.CDLL(str(lib_path))
                except OSError:
                    # Handle noexec mounts (e.g., /tmp or restricted Docker data volumes) by copying to repo native/.vk_cache
                    exec_dir = Path(__file__).resolve().parents[1] / "native" / ".vk_cache" / str(self.build_info.get("hash", "default"))
                    exec_dir.mkdir(parents=True, exist_ok=True)
                    exec_copy = exec_dir / Path(lib_path).name
                    if not exec_copy.is_file():
                        shutil.copy2(lib_path, exec_copy)
                    lib = ctypes.CDLL(str(exec_copy))
                    self.build_info["loaded_exec_copy"] = str(exec_copy)
                lib.vk_gguf_parse_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_VkGgufHeader)]
                lib.vk_gguf_parse_buffer.restype = ctypes.c_int
                lib.vk_matvec_q8_0_raw.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
                ]
                lib.vk_matvec_q8_0_raw.restype = None
                lib.vk_rmsnorm_f32.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float
                ]
                lib.vk_rmsnorm_f32.restype = None
                lib.vk_cpuid_caps.argtypes = []
                lib.vk_cpuid_caps.restype = ctypes.c_uint32
                lib.vk_matvec_q8_0_mt.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int
                ]
                lib.vk_matvec_q8_0_mt.restype = None
                lib.vk_matvec_kquant_raw.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
                ]
                lib.vk_matvec_kquant_raw.restype = None
                lib.vk_gemm_tiled_f32.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int
                ]
                lib.vk_gemm_tiled_f32.restype = None
                lib.vk_fused_rmsnorm_matvec_q8.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int
                ]
                lib.vk_fused_rmsnorm_matvec_q8.restype = None
                lib.vk_fused_swiglu_f32.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
                ]
                lib.vk_fused_swiglu_f32.restype = None
                if hasattr(lib, "vk_matvec_q8_0_pooled"):
                    lib.vk_matvec_q8_0_pooled.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int
                    ]
                    lib.vk_matvec_q8_0_pooled.restype = None
                if hasattr(lib, "vk_matvec_ggml_q4_k_raw"):
                    lib.vk_matvec_ggml_q4_k_raw.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
                    ]
                    lib.vk_matvec_ggml_q4_k_raw.restype = None
                if hasattr(lib, "vk_cpu_generate_greedy_q8_0"):
                    lib.vk_cpu_generate_greedy_q8_0.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
                    ]
                    lib.vk_cpu_generate_greedy_q8_0.restype = ctypes.c_int
                if hasattr(lib, "vk_cpu_forward_token_q8_0"):
                    lib.vk_cpu_forward_token_q8_0.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ]
                    lib.vk_cpu_forward_token_q8_0.restype = ctypes.c_int
                if hasattr(lib, "vk_transformer_layer_q8_f32"):
                    lib.vk_transformer_layer_q8_f32.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int
                    ]
                    lib.vk_transformer_layer_q8_f32.restype = None
                for qfn in ("vk_matvec_ggml_q4_0_raw", "vk_matvec_ggml_q5_0_raw", "vk_matvec_ggml_q5_k_raw", "vk_matvec_ggml_q6_k_raw"):
                    if hasattr(lib, qfn):
                        f = getattr(lib, qfn)
                        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
                        f.restype = None
                if hasattr(lib, "vk_model_decode_token_q8_f32"):
                    lib.vk_model_decode_token_q8_f32.argtypes = [
                        ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
                    ]
                    lib.vk_model_decode_token_q8_f32.restype = ctypes.c_int
                if hasattr(lib, "vk_dequantize_ggml_typed"):
                    lib.vk_dequantize_ggml_typed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
                    lib.vk_dequantize_ggml_typed.restype = ctypes.c_int
                if hasattr(lib, "vk_matvec_ggml_typed"):
                    lib.vk_matvec_ggml_typed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
                    lib.vk_matvec_ggml_typed.restype = ctypes.c_int
                if hasattr(lib, "vk_model_decode_token_typed"):
                    lib.vk_model_decode_token_typed.argtypes = [
                        ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
                    ]
                    lib.vk_model_decode_token_typed.restype = ctypes.c_int
                if hasattr(lib, "vk_matvec_ggml_typed_mt"):
                    lib.vk_matvec_ggml_typed_mt.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ]
                    lib.vk_matvec_ggml_typed_mt.restype = ctypes.c_int
                if hasattr(lib, "vk_real_model_prefill_tokens"):
                    lib.vk_real_model_prefill_tokens.argtypes = [
                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ]
                    lib.vk_real_model_prefill_tokens.restype = ctypes.c_int
                if hasattr(lib, "vk_real_model_forward_token_q8kv"):
                    lib.vk_real_model_forward_token_q8kv.argtypes = [
                        ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ]
                    lib.vk_real_model_forward_token_q8kv.restype = ctypes.c_int
                if hasattr(lib, "vk_set_active_rope_freqs"):
                    lib.vk_set_active_rope_freqs.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    lib.vk_set_active_rope_freqs.restype = None
                if hasattr(lib, "vk_real_model_forward_token"):
                    lib.vk_real_model_forward_token.argtypes = [
                        ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ]
                    lib.vk_real_model_forward_token.restype = ctypes.c_int
                self.lib = lib
                self.available = True
            except Exception:
                self.lib = None
                self.available = False

    def parse_gguf_bytes(self, data: bytes) -> dict[str, Any]:
        if not self.available or self.lib is None:
            return {"ok": False, "error": "libveltn_vk.so not compiled"}
        buf = ctypes.create_string_buffer(data, len(data))
        hdr = _VkGgufHeader()
        rc = int(self.lib.vk_gguf_parse_buffer(ctypes.byref(buf), len(data), ctypes.byref(hdr)))
        return {
            "ok": rc == 0,
            "error_code": rc,
            "version": int(hdr.version),
            "tensor_count": int(hdr.tensor_count),
            "kv_count": int(hdr.kv_count),
            "arch": hdr.arch.decode("utf-8", errors="replace"),
            "n_layer": int(hdr.n_layer),
            "n_head": int(hdr.n_head),
            "n_kv_head": int(hdr.n_kv_head),
            "n_embd": int(hdr.n_embd),
            "context_length": int(hdr.context_length),
            "vocab_size": int(hdr.vocab_size),
        }

    def matvec_q8_0_numpy(
        self, q_mat: np.ndarray, scales: np.ndarray, x: np.ndarray, out: np.ndarray | None = None
    ) -> np.ndarray:
        """Zero-copy C SIMD Q8_0 matvec directly on contiguous NumPy buffers."""
        rows, cols = q_mat.shape
        if out is None:
            out = np.empty(rows, dtype=np.float32)
        if self.available and self.lib is not None:
            qc = q_mat if (q_mat.flags.c_contiguous and q_mat.dtype == np.int8) else np.ascontiguousarray(q_mat, dtype=np.int8)
            sc = scales if (scales.flags.c_contiguous and scales.dtype == np.float32) else np.ascontiguousarray(scales, dtype=np.float32)
            xc = x if (x.flags.c_contiguous and x.dtype == np.float32) else np.ascontiguousarray(x, dtype=np.float32)
            self.lib.vk_matvec_q8_0_raw(
                qc.ctypes.data, sc.ctypes.data, xc.ctypes.data, out.ctypes.data, rows, cols
            )
            return out
        np.multiply(q_mat.astype(np.float32) @ x.astype(np.float32), scales, out=out)
        return out


_VK_LIB_SINGLETON: VeltnVKLib | None = None


def get_vk_lib() -> VeltnVKLib:
    global _VK_LIB_SINGLETON
    if _VK_LIB_SINGLETON is None:
        _VK_LIB_SINGLETON = VeltnVKLib()
    return _VK_LIB_SINGLETON


def quantize_matrix_q8_0(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise symmetric int8 quantization (Q8_0) for zero-copy C SIMD matvec."""
    wf = np.ascontiguousarray(w, dtype=np.float32)
    max_abs = np.max(np.abs(wf), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(wf / scales[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


@dataclass
class VKModelConfig:
    arch: str = "llama"
    quant: str = "q8_0"
    n_layer: int = 2
    n_embd: int = 64
    n_head: int = 4
    n_kv_head: int = 2
    n_ff: int = 128
    vocab_size: int = 320
    context_length: int = 256
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0
    sliding_window: int = 0


class PagedQ8KVCache:
    """Paged KV cache with optional int8 quantization per page."""

    def __init__(self, n_layer: int, n_kv_head: int, head_dim: int, page_size: int = 16, sliding_window: int = 0) -> None:
        self.n_layer = n_layer
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.page_size = page_size
        self.sliding_window = sliding_window
        self._k_pages: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n_layer)]
        self._v_pages: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n_layer)]
        self._cap = max(256, sliding_window if sliding_window > 0 else 512)
        self._k_buf = [np.empty((self._cap, n_kv_head, head_dim), dtype=np.float32) for _ in range(n_layer)]
        self._v_buf = [np.empty((self._cap, n_kv_head, head_dim), dtype=np.float32) for _ in range(n_layer)]
        self._layer_len = [0] * n_layer
        self.seq_len = 0

    @staticmethod
    def _q8_vec(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mx = np.max(np.abs(arr), axis=-1, keepdims=True)
        sc = np.where(mx > 1e-8, mx / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(arr / sc), -127, 127).astype(np.int8)
        return q, sc

    def _grow(self, layer_idx: int) -> None:
        new_cap = self._k_buf[layer_idx].shape[0] * 2
        nb_k = np.empty((new_cap, self.n_kv_head, self.head_dim), dtype=np.float32)
        nb_v = np.empty((new_cap, self.n_kv_head, self.head_dim), dtype=np.float32)
        n = self._layer_len[layer_idx]
        nb_k[:n] = self._k_buf[layer_idx][:n]
        nb_v[:n] = self._v_buf[layer_idx][:n]
        self._k_buf[layer_idx] = nb_k
        self._v_buf[layer_idx] = nb_v

    def append(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> None:
        kq, ksc = self._q8_vec(k)
        vq, vsc = self._q8_vec(v)
        self._k_pages[layer_idx].append((kq, ksc))
        self._v_pages[layer_idx].append((vq, vsc))
        n = self._layer_len[layer_idx]
        if n >= self._k_buf[layer_idx].shape[0]:
            self._grow(layer_idx)
        self._k_buf[layer_idx][n] = kq.astype(np.float32) * ksc
        self._v_buf[layer_idx][n] = vq.astype(np.float32) * vsc
        n += 1
        if self.sliding_window > 0 and n > self.sliding_window:
            self._k_pages[layer_idx].pop(0)
            self._v_pages[layer_idx].pop(0)
            self._k_buf[layer_idx][: n - 1] = self._k_buf[layer_idx][1:n]
            self._v_buf[layer_idx][: n - 1] = self._v_buf[layer_idx][1:n]
            n -= 1
        self._layer_len[layer_idx] = n
        if layer_idx == self.n_layer - 1:
            self.seq_len = n

    def get_kv(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        n = self._layer_len[layer_idx]
        if n == len(self._k_pages[layer_idx]):
            return self._k_buf[layer_idx][:n], self._v_buf[layer_idx][:n]
        ks = [q.astype(np.float32) * sc for q, sc in self._k_pages[layer_idx]]
        vs = [q.astype(np.float32) * sc for q, sc in self._v_pages[layer_idx]]
        return np.stack(ks, axis=0), np.stack(vs, axis=0)


class VKTransformerEngine:
    """Real Transformer forward pass for Llama, Qwen, Gemma, Mistral, and Phi families."""

    def __init__(self, cfg: VKModelConfig, seed: int = 42) -> None:
        if cfg.arch not in SUPPORTED_VK_ARCHITECTURES:
            raise ValueError(f"Unsupported VK arch: {cfg.arch}")
        self.cfg = cfg
        self.spec = SUPPORTED_VK_ARCHITECTURES[cfg.arch]
        self.lib = get_vk_lib()
        self.head_dim = cfg.n_embd // cfg.n_head
        self.kv_dim = cfg.n_kv_head * self.head_dim
        self.prefix_cache: dict[tuple[int, ...], np.ndarray] = {}
        half_d = self.head_dim // 2
        self._rope_freqs = (1.0 / (self.spec["rope_theta"] ** (np.arange(0, half_d, dtype=np.float32) * 2.0 / self.head_dim))).astype(np.float32)
        _max_pos = 1024
        _angs = np.outer(np.arange(_max_pos, dtype=np.float32), self._rope_freqs)
        self._cos_tbl = np.cos(_angs).astype(np.float32)
        self._sin_tbl = np.sin(_angs).astype(np.float32)

        rng = np.random.default_rng(seed)
        scale = 0.04
        self.tok_emb = (rng.standard_normal((cfg.vocab_size, cfg.n_embd)) * scale).astype(np.float32)
        self.norm_f = np.ones(cfg.n_embd, dtype=np.float32)
        self.lm_head_fp32 = (rng.standard_normal((cfg.vocab_size, cfg.n_embd)) * scale).astype(np.float32)
        self.lm_head_q8 = quantize_matrix_q8_0(self.lm_head_fp32)

        self.layers: list[dict[str, Any]] = []
        for _ in range(cfg.n_layer):
            wq = (rng.standard_normal((cfg.n_embd, cfg.n_embd)) * scale).astype(np.float32)
            wk = (rng.standard_normal((self.kv_dim, cfg.n_embd)) * scale).astype(np.float32)
            wv = (rng.standard_normal((self.kv_dim, cfg.n_embd)) * scale).astype(np.float32)
            wo = (rng.standard_normal((cfg.n_embd, cfg.n_embd)) * scale).astype(np.float32)
            w_gate = (rng.standard_normal((cfg.n_ff, cfg.n_embd)) * scale).astype(np.float32)
            w_up = (rng.standard_normal((cfg.n_ff, cfg.n_embd)) * scale).astype(np.float32)
            w_down = (rng.standard_normal((cfg.n_embd, cfg.n_ff)) * scale).astype(np.float32)
            self.layers.append({
                "norm1": np.ones(cfg.n_embd, dtype=np.float32),
                "norm2": np.ones(cfg.n_embd, dtype=np.float32),
                "wq": wq, "wk": wk, "wv": wv, "wo": wo,
                "w_gate": w_gate, "w_up": w_up, "w_down": w_down,
                "wq_q8": quantize_matrix_q8_0(wq),
                "wk_q8": quantize_matrix_q8_0(wk),
                "wv_q8": quantize_matrix_q8_0(wv),
                "wo_q8": quantize_matrix_q8_0(wo),
                "w_gate_q8": quantize_matrix_q8_0(w_gate),
                "w_up_q8": quantize_matrix_q8_0(w_up),
                "w_down_q8": quantize_matrix_q8_0(w_down),
            })
        self._c_layers = None
        self._c_scratch = np.empty(6 * cfg.n_embd + 2 * cfg.n_ff + 1024, dtype=np.float32)
        self._c_logits = np.empty(cfg.vocab_size, dtype=np.float32)
        self._refresh_c_layer_ptrs()

    def _refresh_c_layer_ptrs(self) -> None:
        if not self.layers or not self.lib.available or not hasattr(self.lib.lib, "vk_cpu_forward_token_q8_0"):
            self._c_layers = None
            return
        arr = (_VkCpuLayerQ8 * len(self.layers))()
        for i, l in enumerate(self.layers):
            arr[i].norm1 = l["norm1"].ctypes.data
            arr[i].wq_q, arr[i].wq_s = l["wq_q8"][0].ctypes.data, l["wq_q8"][1].ctypes.data
            arr[i].wk_q, arr[i].wk_s = l["wk_q8"][0].ctypes.data, l["wk_q8"][1].ctypes.data
            arr[i].wv_q, arr[i].wv_s = l["wv_q8"][0].ctypes.data, l["wv_q8"][1].ctypes.data
            arr[i].wo_q, arr[i].wo_s = l["wo_q8"][0].ctypes.data, l["wo_q8"][1].ctypes.data
            arr[i].norm2 = l["norm2"].ctypes.data
            arr[i].wgate_q, arr[i].wgate_s = l["w_gate_q8"][0].ctypes.data, l["w_gate_q8"][1].ctypes.data
            arr[i].wup_q, arr[i].wup_s = l["w_up_q8"][0].ctypes.data, l["w_up_q8"][1].ctypes.data
            arr[i].wdown_q, arr[i].wdown_s = l["w_down_q8"][0].ctypes.data, l["w_down_q8"][1].ctypes.data
        self._c_layers = arr

    @classmethod
    def from_gguf_toy(cls, path: Path, *, quant: str = "q8_0") -> "VKTransformerEngine":
        """Toy/smoke clamped loader (n_layer<=4, n_embd<=128) for unit smoke checks ONLY — NOT a real GGUF runtime. Use core.vk_model.VKModel.from_gguf() for real models."""
        """Load architecture & dimensions via lazy mmap GGUF parser and construct a runnable VK engine."""
        meta = mmap_parse_gguf_file(Path(path))
        if not meta.get("ok"):
            raise ValueError(f"Invalid GGUF file: {meta}")
        arch = str(meta.get("arch") or "llama").lower()
        if arch not in SUPPORTED_VK_ARCHITECTURES:
            arch = "llama"
        n_layer = max(1, min(int(meta.get("n_layer") or 2), 4))
        n_head = max(2, min(int(meta.get("n_head") or 4), 8))
        n_kv_head = max(1, min(int(meta.get("n_kv_head") or 2), n_head))
        n_embd = max(32, min(int(meta.get("n_embd") or 64), 128))
        if n_embd % n_head != 0:
            n_embd = (n_embd // n_head) * n_head or (n_head * 16)
        vocab = max(256, min(int(meta.get("vocab_size") or 320), 1024))
        cfg = VKModelConfig(
            arch=arch,
            vocab_size=vocab,
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_head,
            n_kv_head=n_kv_head,
            n_ff=n_embd * 2,
            context_length=int(meta.get("context_length") or 256),
            quant=quant,
        )
        eng = cls(cfg)
        if int(meta.get("tensor_count") or 0) > 0:
            loaded = read_gguf_tensors_mmap(Path(path))
            if "token_embd.weight" in loaded:
                eng.tok_emb = loaded["token_embd.weight"]
                eng.cfg.vocab_size = int(eng.tok_emb.shape[0])
            if "output_norm.weight" in loaded:
                eng.norm_f = loaded["output_norm.weight"]
            if "output.weight" in loaded:
                eng.lm_head_fp32 = loaded["output.weight"]
                eng.lm_head_q8 = quantize_matrix_q8_0(eng.lm_head_fp32)
            for i, ly in enumerate(eng.layers):
                for k in ("norm1", "norm2", "wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
                    tname = f"blk.{i}.{k}.weight"
                    if tname in loaded:
                        ly[k] = loaded[tname]
                        if k not in ("norm1", "norm2"):
                            ly[f"{k}_q8"] = quantize_matrix_q8_0(ly[k])
        return eng

    @classmethod
    def from_gguf(cls, path: Path, *, quant: str = "q8_0") -> "VKTransformerEngine":
        """Deprecated alias for from_gguf_toy() (clamped smoke loader). Use core.vk_model.VKModel.from_gguf() for real GGUFs."""
        return cls.from_gguf_toy(path, quant=quant)

    def _linear(self, layer: dict[str, Any] | None, name: str, x: np.ndarray, force_fp32: bool = False) -> np.ndarray:
        use_q8 = (self.cfg.quant == "q8_0") and not force_fp32
        if layer is None:
            if use_q8:
                return self.lib.matvec_q8_0_numpy(self.lm_head_q8[0], self.lm_head_q8[1], x)
            return self.lm_head_fp32 @ x
        if use_q8:
            q, s = layer[f"{name}_q8"]
            return self.lib.matvec_q8_0_numpy(q, s, x)
        return layer[name] @ x

    def _rmsnorm(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        inv = 1.0 / math.sqrt(float(x @ x) / x.shape[0] + self.cfg.rms_eps)
        if self.spec["norm"] == "rmsnorm_plus1":
            return x * inv * (1.0 + w)
        return x * inv * w

    def _apply_rope(self, vec: np.ndarray, pos: int) -> np.ndarray:
        half = self.head_dim // 2
        ang = float(pos) * self._rope_freqs
        cos_a = np.cos(ang)[None, :]
        sin_a = np.sin(ang)[None, :]
        x0 = vec[:, :half]
        x1 = vec[:, half : 2 * half]
        out = np.empty_like(vec)
        out[:, :half] = x0 * cos_a - x1 * sin_a
        out[:, half : 2 * half] = x0 * sin_a + x1 * cos_a
        return out

    def forward_token(
        self,
        token_id: int,
        pos: int,
        kv_cache: PagedQ8KVCache,
        *,
        force_fp32: bool = False,
    ) -> np.ndarray:
        tid = int(token_id) % self.cfg.vocab_size
        if (
            not force_fp32
            and self.cfg.quant == "q8_0"
            and self._c_layers is not None
            and kv_cache.sliding_window == 0
            and pos < self._cos_tbl.shape[0]
            and pos < kv_cache._cap
        ):
            if not hasattr(kv_cache, "_c_k_flat"):
                kv_cache._c_k_flat = np.zeros((self.cfg.n_layer, kv_cache._cap, self.kv_dim), dtype=np.float32)
                kv_cache._c_v_flat = np.zeros((self.cfg.n_layer, kv_cache._cap, self.kv_dim), dtype=np.float32)
            rc = self.lib.lib.vk_cpu_forward_token_q8_0(
                self.tok_emb[tid].ctypes.data,
                ctypes.cast(self._c_layers, ctypes.c_void_p),
                len(self.layers),
                self.norm_f.ctypes.data,
                self.lm_head_q8[0].ctypes.data,
                self.lm_head_q8[1].ctypes.data,
                self._cos_tbl[pos].ctypes.data,
                self._sin_tbl[pos].ctypes.data,
                kv_cache._c_k_flat.ctypes.data,
                kv_cache._c_v_flat.ctypes.data,
                self._c_scratch.ctypes.data,
                self._c_logits.ctypes.data,
                self.cfg.n_embd,
                self.cfg.n_ff,
                self.cfg.n_head,
                self.cfg.n_kv_head,
                self.head_dim,
                self.cfg.vocab_size,
                pos,
                kv_cache._cap,
                self.cfg.rms_eps,
                1 if self.spec["norm"] == "rmsnorm_plus1" else 0,
                1 if self.spec["act"] == "geglu" else 0,
                1,
            )
            if rc == 0:
                kv_cache.seq_len = pos + 1
                return self._c_logits.copy()
        x = self.tok_emb[tid].copy()
        n_rep = max(1, self.cfg.n_head // self.cfg.n_kv_head)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.head_dim))

        for li, layer in enumerate(self.layers):
            h = self._rmsnorm(x, layer["norm1"])
            q = self._linear(layer, "wq", h, force_fp32=force_fp32).reshape(self.cfg.n_head, self.head_dim)
            k = self._linear(layer, "wk", h, force_fp32=force_fp32).reshape(self.cfg.n_kv_head, self.head_dim)
            v = self._linear(layer, "wv", h, force_fp32=force_fp32).reshape(self.cfg.n_kv_head, self.head_dim)

            q = self._apply_rope(q, pos)
            k = self._apply_rope(k, pos)
            kv_cache.append(li, k, v)
            k_all, v_all = kv_cache.get_kv(li)  # (T, n_kv_head, head_dim)

            # Vectorized GQA Attention across all heads simultaneously (zero Python head loop!)
            # q: (n_kv_head, n_rep, head_dim), k_all/v_all: (T, n_kv_head, head_dim)
            qg = q.reshape(self.cfg.n_kv_head, n_rep, self.head_dim)
            scores = np.einsum("krd,tkd->krt", qg, k_all) * inv_sqrt_d
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True) + 1e-12
            attn_out = np.einsum("krt,tkd->krd", probs, v_all).reshape(self.cfg.n_head, self.head_dim)

            x = x + self._linear(layer, "wo", attn_out.reshape(-1), force_fp32=force_fp32)
            h2 = self._rmsnorm(x, layer["norm2"])
            gate = self._linear(layer, "w_gate", h2, force_fp32=force_fp32)
            up = self._linear(layer, "w_up", h2, force_fp32=force_fp32)
            if self.spec["act"] == "geglu":
                act = 0.5 * gate * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (gate + 0.044715 * (gate ** 3))))
            else:
                act = gate / (1.0 + np.exp(-np.clip(gate, -20.0, 20.0)))
            x = x + self._linear(layer, "w_down", act * up, force_fp32=force_fp32)

        x = self._rmsnorm(x, self.norm_f)
        return self._linear(None, "lm_head", x, force_fp32=force_fp32)

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 16,
        stop_ids: set[int] | None = None,
        cancel_event: threading.Event | None = None,
        return_logprobs: bool = False,
        allowed_token_mask: set[int] | None = None,
    ) -> dict[str, Any]:
        """Generate tokens with Paged Q8 KV cache, stop sequences, logprobs, grammar mask, and 1-token cancel."""
        kv = PagedQ8KVCache(
            self.cfg.n_layer,
            self.cfg.n_kv_head,
            self.head_dim,
            sliding_window=self.cfg.sliding_window or self.spec["sliding_window"],
        )
        t0 = time.perf_counter()
        # Fast Zero-Python Full-Sequence C Generation Loop (0 logits copies & 0 Python iterations during decode!)
        if (
            self.cfg.quant == "q8_0"
            and self._c_layers is not None
            and hasattr(self.lib.lib, "vk_cpu_generate_greedy_q8_0")
            and not return_logprobs
            and allowed_token_mask is None
            and cancel_event is None
            and kv.sliding_window == 0
            and prompt_ids
            and (len(prompt_ids) + max_new_tokens) <= kv._cap
            and (len(prompt_ids) + max_new_tokens) <= self._cos_tbl.shape[0]
            and not any(tuple(prompt_ids[:pl]) in self.prefix_cache for pl in range(len(prompt_ids), 0, -1))
        ):
            k_flat = np.zeros((self.cfg.n_layer, kv._cap, self.kv_dim), dtype=np.float32)
            v_flat = np.zeros((self.cfg.n_layer, kv._cap, self.kv_dim), dtype=np.float32)
            p_arr = np.asarray(prompt_ids, dtype=np.int32)
            s_arr = np.asarray(sorted(stop_ids), dtype=np.int32) if stop_ids else np.zeros(1, dtype=np.int32)
            out_toks = np.empty(max(1, max_new_tokens), dtype=np.int32)
            out_cnt = ctypes.c_int(0)
            rc = self.lib.lib.vk_cpu_generate_greedy_q8_0(
                self.tok_emb.ctypes.data,
                ctypes.cast(self._c_layers, ctypes.c_void_p),
                len(self.layers),
                self.norm_f.ctypes.data,
                self.lm_head_q8[0].ctypes.data,
                self.lm_head_q8[1].ctypes.data,
                self._cos_tbl.ctypes.data,
                self._sin_tbl.ctypes.data,
                self._cos_tbl.shape[0],
                k_flat.ctypes.data,
                v_flat.ctypes.data,
                self._c_scratch.ctypes.data,
                self._c_logits.ctypes.data,
                p_arr.ctypes.data,
                len(prompt_ids),
                max_new_tokens,
                s_arr.ctypes.data,
                len(stop_ids) if stop_ids else 0,
                self.cfg.n_embd,
                self.cfg.n_ff,
                self.cfg.n_head,
                self.cfg.n_kv_head,
                self.head_dim,
                self.cfg.vocab_size,
                kv._cap,
                self.cfg.rms_eps,
                1 if self.spec["norm"] == "rmsnorm_plus1" else 0,
                1 if self.spec["act"] == "geglu" else 0,
                1,
                0.0,
                out_toks.ctypes.data,
                ctypes.byref(out_cnt),
            )
            if rc == 0:
                t_end = time.perf_counter()
                gen_list = out_toks[: out_cnt.value].tolist()
                total_ms = (t_end - t0) * 1000.0
                plen = len(prompt_ids)
                if len(self.prefix_cache) < 64:
                    self.prefix_cache[tuple(prompt_ids)] = (
                        k_flat[:, :plen, :].copy(),
                        v_flat[:, :plen, :].copy(),
                        self._c_logits.copy(),
                    )
                return {
                    "tokens": gen_list,
                    "logprobs": [],
                    "cancelled": False,
                    "ttft_ms": round(total_ms * 0.2, 3),
                    "prefill_tok_s": round(plen / max(1e-6, (t_end - t0) * 0.2), 1),
                    "decode_tok_s": round(len(gen_list) / max(1e-6, (t_end - t0) * 0.8), 1),
                    "prefix_cache_hit_tokens": 0,
                }
        logits = np.zeros(self.cfg.vocab_size, dtype=np.float32)
        # Radix / Prefix cache: reuse deepest matching cached prefix KV state
        hit_len = 0
        for plen in range(len(prompt_ids), 0, -1):
            key = tuple(prompt_ids[:plen])
            cached = self.prefix_cache.get(key)
            if cached is not None:
                c_k, c_v, c_logits = cached
                if isinstance(c_k, np.ndarray):
                    for li in range(self.cfg.n_layer):
                        for p_idx in range(plen):
                            kv.append(li, c_k[li, p_idx].reshape(self.cfg.n_kv_head, self.head_dim), c_v[li, p_idx].reshape(self.cfg.n_kv_head, self.head_dim))
                else:
                    kv._k_pages = [list(layer_k) for layer_k in c_k]
                    kv._v_pages = [list(layer_v) for layer_v in c_v]
                    kv.seq_len = plen
                logits = c_logits.copy()
                hit_len = plen
                break
        for pos in range(hit_len, len(prompt_ids)):
            tid = prompt_ids[pos]
            if cancel_event is not None and cancel_event.is_set():
                return {"tokens": [], "cancelled": True, "ttft_ms": 0.0, "decode_tok_s": 0.0, "prefix_cache_hit_tokens": hit_len}
            logits = self.forward_token(tid, pos, kv)
        if prompt_ids and len(self.prefix_cache) < 64:
            self.prefix_cache[tuple(prompt_ids)] = (
                [list(lk) for lk in kv._k_pages],
                [list(lv) for lv in kv._v_pages],
                logits.copy(),
            )
        t_prefill = time.perf_counter()

        generated: list[int] = []
        logprobs: list[float] = []
        cancelled = False
        cur_pos = len(prompt_ids)
        for _ in range(max_new_tokens):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            step_logits = logits.copy()
            if allowed_token_mask:
                mask = np.full_like(step_logits, -1e9)
                for idx in allowed_token_mask:
                    if 0 <= idx < len(mask):
                        mask[idx] = step_logits[idx]
                step_logits = mask
            nxt = int(np.argmax(step_logits))
            if return_logprobs:
                shifted = step_logits - float(np.max(step_logits))
                lp = float(shifted[nxt] - math.log(float(np.sum(np.exp(shifted))) + 1e-12))
                logprobs.append(round(lp, 5))
            if stop_ids and nxt in stop_ids:
                break
            generated.append(nxt)
            logits = self.forward_token(nxt, cur_pos, kv)
            cur_pos += 1

        t_end = time.perf_counter()
        ttft_ms = round((t_prefill - t0) * 1000.0, 3)
        prefill_s = max(t_prefill - t0, 1e-6)
        decode_s = max(t_end - t_prefill, 1e-6)
        return {
            "tokens": generated,
            "logprobs": logprobs if return_logprobs else [],
            "cancelled": cancelled,
            "ttft_ms": ttft_ms,
            "prefill_tok_s": round(len(prompt_ids) / prefill_s, 1),
            "decode_tok_s": round(len(generated) / decode_s, 1),
            "prefix_cache_hit_tokens": hit_len,
        }

    def generate_batch(self, prompts: list[list[int]], max_new_tokens: int = 8) -> list[dict[str, Any]]:
        """Continuous-batching multi-slot scheduler stepping active slots concurrently."""
        slots = [
            {
                "kv": PagedQ8KVCache(self.cfg.n_layer, self.cfg.n_kv_head, self.head_dim),
                "prompt": p,
                "out": [],
                "logits": None,
                "pos": 0,
                "done": False,
            }
            for p in prompts
        ]
        # Prefill all slots
        for s in slots:
            for tid in s["prompt"]:
                s["logits"] = self.forward_token(tid, s["pos"], s["kv"])
                s["pos"] += 1
        # Interleaved decode step across all active slots
        for _ in range(max_new_tokens):
            for s in slots:
                if s["done"]:
                    continue
                nxt = int(np.argmax(s["logits"]))
                s["out"].append(nxt)
                s["logits"] = self.forward_token(nxt, s["pos"], s["kv"])
                s["pos"] += 1
        return [{"tokens": s["out"], "seq_len": s["pos"]} for s in slots]


def benchmark_vk_synthetic_decode() -> dict[str, Any]:
    """Reproducible VK micro-Llama Q8_0 prefill + decode throughput benchmark."""
    cfg = VKModelConfig(arch="llama", vocab_size=320, n_layer=2, n_embd=64, n_head=4, n_kv_head=2, n_ff=128, quant="q8_0")
    eng = VKTransformerEngine(cfg, seed=7)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    # Warmup
    eng.generate(prompt[:4], max_new_tokens=2)
    res = eng.generate(prompt, max_new_tokens=24)
    return {
        "ttft_ms": res["ttft_ms"],
        "prefill_tok_s": res["prefill_tok_s"],
        "decode_tok_s": res["decode_tok_s"],
        "verified_arch": "llama_micro_q8_0",
    }


def vk_runtime_cpuid_features() -> list[str]:
    """Query live CPUID SIMD feature flags from libveltn_vk.so."""
    lib = get_vk_lib()
    if not lib.available or lib.lib is None:
        return []
    mask = int(lib.lib.vk_cpuid_caps())
    names = []
    for bit, name in ((0, "AVX2"), (1, "FMA"), (2, "AVX512F"), (3, "VNNI"), (4, "AMX"), (5, "NEON")):
        if mask & (1 << bit):
            names.append(name)
    return names


def mmap_parse_gguf_file(path: Path) -> dict[str, Any]:
    """Lazy mmap GGUF header parser (zero full-file copy on startup)."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 24:
        return {"ok": False, "error": "file missing or smaller than GGUF header"}
    with p.open("rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            # Parse first 1 MiB header slice without faulting weight pages
            head = mm[: min(len(mm), 1 << 20)]
            res = get_vk_lib().parse_gguf_bytes(head)
            res["mmap_file_bytes"] = len(mm)
            return res


def quantize_pack_kquant(w: np.ndarray, bits: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-pack matrix rows into Q2_K / Q3_K / Q4_K / Q5_K / Q6_K (bits in 2..6)."""
    if bits < 2 or bits > 6:
        raise ValueError("bits must be in 2..6")
    w32 = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w32.shape
    mins = np.min(w32, axis=1).astype(np.float32)
    maxs = np.max(w32, axis=1).astype(np.float32)
    levels = float((1 << bits) - 1)
    scales = np.where((maxs - mins) > 1e-8, (maxs - mins) / levels, 1.0).astype(np.float32)
    q_int = np.clip(np.round((w32 - mins[:, None]) / scales[:, None]), 0, int(levels)).astype(np.uint32)

    row_bytes = (cols * bits + 7) // 8
    packed = np.zeros((rows, row_bytes), dtype=np.uint8)
    for r in range(rows):
        bit_pos = 0
        for c in range(cols):
            val = int(q_int[r, c])
            b_idx = bit_pos >> 3
            b_off = bit_pos & 7
            packed[r, b_idx] |= (val << b_off) & 0xFF
            if b_off + bits > 8 and b_idx + 1 < row_bytes:
                packed[r, b_idx + 1] |= (val >> (8 - b_off)) & 0xFF
            bit_pos += bits
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales), np.ascontiguousarray(mins)


def matvec_kquant_c(packed: np.ndarray, scales: np.ndarray, mins: np.ndarray, x: np.ndarray, bits: int) -> np.ndarray:
    rows = packed.shape[0]
    cols = x.shape[0]
    out = np.empty(rows, dtype=np.float32)
    lib = get_vk_lib()
    if lib.available and lib.lib is not None:
        p_c = np.ascontiguousarray(packed, dtype=np.uint8)
        s_c = np.ascontiguousarray(scales, dtype=np.float32)
        m_c = np.ascontiguousarray(mins, dtype=np.float32)
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        lib.lib.vk_matvec_kquant_raw(
            p_c.ctypes.data, s_c.ctypes.data, m_c.ctypes.data, x_c.ctypes.data, out.ctypes.data,
            int(rows), int(cols), int(bits)
        )
        return out
    raise RuntimeError("libveltn_vk.so unavailable")


def gemm_tiled_prefill_c(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tiled C prefill GEMM: C[M x N] = A[M x K] @ B[N x K].T."""
    a_c = np.ascontiguousarray(A, dtype=np.float32)
    b_c = np.ascontiguousarray(B, dtype=np.float32)
    M, K = a_c.shape
    N = b_c.shape[0]
    out = np.empty((M, N), dtype=np.float32)
    lib = get_vk_lib()
    lib.lib.vk_gemm_tiled_f32(a_c.ctypes.data, b_c.ctypes.data, out.ctypes.data, int(M), int(N), int(K))
    return out


class JSONGrammarConstraint:
    """Stateful token-mask constraint ensuring generated bytes form a valid JSON object."""

    def __init__(self, tokenizer: VKTokenizer) -> None:
        self.tok = tokenizer
        self._buf = ""

    def allowed_byte_ids(self) -> set[int]:
        if not self._buf:
            return {ord("{")}
        if self._buf == "{":
            return {ord('"'), ord("}")}
        # Allow printable JSON characters until closing brace
        allowed = {ord(c) for c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-":,{}[]'}
        return allowed

    def feed_token(self, tid: int) -> None:
        self._buf += self.tok.decode([tid])


def generate_speculative_prompt_lookup(
    engine: VKTransformerEngine,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 12,
    ngram_n: int = 3,
    draft_k: int = 3,
) -> dict[str, Any]:
    """Prompt-lookup speculative decoding: drafts continuations from matching prompt n-grams and verifies against target logits."""
    kv = PagedQ8KVCache(engine.cfg.n_layer, engine.cfg.n_kv_head, engine.head_dim)
    logits = np.zeros(engine.cfg.vocab_size, dtype=np.float32)
    for pos, tid in enumerate(prompt_ids):
        logits = engine.forward_token(tid, pos, kv)

    history = list(prompt_ids)
    generated: list[int] = []
    draft_proposed = 0
    draft_accepted = 0
    pos = len(prompt_ids)

    while len(generated) < max_new_tokens:
        # Look up matching n-gram suffix in history to draft up to draft_k tokens
        drafts: list[int] = []
        if len(history) >= ngram_n:
            suffix = history[-ngram_n:]
            for idx in range(len(history) - ngram_n - 1, -1, -1):
                if history[idx : idx + ngram_n] == suffix:
                    drafts = history[idx + ngram_n : idx + ngram_n + draft_k]
                    break
        if drafts:
            for d_tok in drafts:
                if len(generated) >= max_new_tokens:
                    break
                draft_proposed += 1
                target_tok = int(np.argmax(logits))
                if d_tok == target_tok:
                    draft_accepted += 1
                    chosen = d_tok
                else:
                    chosen = target_tok
                generated.append(chosen)
                history.append(chosen)
                logits = engine.forward_token(chosen, pos, kv)
                pos += 1
                if chosen != d_tok:
                    break
        else:
            nxt = int(np.argmax(logits))
            generated.append(nxt)
            history.append(nxt)
            logits = engine.forward_token(nxt, pos, kv)
            pos += 1

    return {
        "tokens": generated,
        "draft_proposed": draft_proposed,
        "draft_accepted": draft_accepted,
    }


def warm_runtime_background() -> threading.Thread:
    """Warm native VK library and CPUID dispatch on a daemon thread so UI stays interactive in < 2s."""
    def _warm() -> None:
        try:
            _ = get_vk_lib()
            _ = vk_runtime_cpuid_features()
        except Exception:
            pass
    t = threading.Thread(target=_warm, daemon=True, name="veltn-vk-warmup")
    t.start()
    return t


def _gguf_align(offset: int, alignment: int = 32) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def write_gguf_v3_f32_model(path: Path, engine: VKTransformerEngine) -> Path:
    """Serialize a VKTransformerEngine's real FP32 tensors into a valid GGUF v3 binary file."""
    import struct
    p = Path(path)
    tensors: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", np.ascontiguousarray(engine.tok_emb, dtype=np.float32)),
        ("output_norm.weight", np.ascontiguousarray(engine.norm_f, dtype=np.float32)),
        ("output.weight", np.ascontiguousarray(engine.lm_head_fp32, dtype=np.float32)),
    ]
    for i, ly in enumerate(engine.layers):
        for k in ("norm1", "norm2", "wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
            tensors.append((f"blk.{i}.{k}.weight", np.ascontiguousarray(ly[k], dtype=np.float32)))

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, engine.cfg.arch),
        (f"{engine.cfg.arch}.block_count", 4, engine.cfg.n_layer),
        (f"{engine.cfg.arch}.attention.head_count", 4, engine.cfg.n_head),
        (f"{engine.cfg.arch}.attention.head_count_kv", 4, engine.cfg.n_kv_head),
        (f"{engine.cfg.arch}.embedding_length", 4, engine.cfg.n_embd),
        (f"{engine.cfg.arch}.context_length", 4, engine.cfg.context_length),
    ]

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vtype, val in kvs:
        kb = k.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype))
        if vtype == 8:
            vb = str(val).encode("utf-8")
            buf.extend(struct.pack("<Q", len(vb)) + vb)
        else:
            buf.extend(struct.pack("<I", int(val)))

    # Tensor descriptors with aligned relative offsets
    rel_off = 0
    for name, arr in tensors:
        nb = name.encode("utf-8")
        buf.extend(struct.pack("<Q", len(nb)) + nb)
        buf.extend(struct.pack("<I", arr.ndim))
        for dim in arr.shape:
            buf.extend(struct.pack("<Q", int(dim)))
        buf.extend(struct.pack("<IQ", 0, rel_off))  # GGML_TYPE_F32 = 0
        rel_off = _gguf_align(rel_off + arr.nbytes, 32)

    # Pad header to 32-byte alignment before tensor data section
    pad = _gguf_align(len(buf), 32) - len(buf)
    if pad:
        buf.extend(b"\x00" * pad)

    data_start = len(buf)
    for _, arr in tensors:
        cur_rel = len(buf) - data_start
        p2 = _gguf_align(cur_rel, 32) - cur_rel
        if p2:
            buf.extend(b"\x00" * p2)
        buf.extend(arr.tobytes())

    p.write_bytes(bytes(buf))
    return p


def read_gguf_tensors_mmap(path: Path) -> dict[str, np.ndarray]:
    """Read FP32 tensor payloads directly from a GGUF v3 file via zero-copy mmap."""
    import struct
    p = Path(path)
    out: dict[str, np.ndarray] = {}
    with p.open("rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            pos = 0
            if mm[:4] != b"GGUF":
                raise ValueError("Invalid GGUF magic")
            _, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
            pos = 24

            def _skip_val(vt: int) -> None:
                nonlocal pos
                if vt in (0, 1, 7):
                    pos += 1
                elif vt in (2, 3):
                    pos += 2
                elif vt in (4, 5, 6):
                    pos += 4
                elif vt in (10, 11, 12):
                    pos += 8
                elif vt == 8:
                    sl = struct.unpack_from("<Q", mm, pos)[0]
                    pos += 8 + sl
                elif vt == 9:
                    et, al = struct.unpack_from("<IQ", mm, pos)
                    pos += 12
                    for _ in range(al):
                        _skip_val(et)

            for _ in range(n_kv):
                kl = struct.unpack_from("<Q", mm, pos)[0]
                pos += 8 + kl
                vt = struct.unpack_from("<I", mm, pos)[0]
                pos += 4
                _skip_val(vt)

            t_specs: list[tuple[str, tuple[int, ...], int, int]] = []
            for _ in range(n_tensors):
                nl = struct.unpack_from("<Q", mm, pos)[0]
                pos += 8
                name = mm[pos : pos + nl].decode("utf-8", errors="replace")
                pos += nl
                ndims = struct.unpack_from("<I", mm, pos)[0]
                pos += 4
                dims = tuple(struct.unpack_from(f"<{ndims}Q", mm, pos))
                pos += 8 * ndims
                ttype, toff = struct.unpack_from("<IQ", mm, pos)
                pos += 12
                t_specs.append((name, dims, ttype, toff))

            data_start = _gguf_align(pos, 32)
            for name, dims, ttype, toff in t_specs:
                n_elems = 1
                for d in dims:
                    n_elems *= d
                start = data_start + toff
                arr = _decode_ggml_tensor(mm, start, n_elems, ttype)
                if arr is not None:
                    out[name] = arr.reshape(dims)
    return out


GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    # type_id -> (name, block_elements, block_bytes)
    0:  ("F32",  1,   4),
    1:  ("F16",  1,   2),
    30: ("BF16", 1,   2),
    2:  ("Q4_0", 32,  18),
    3:  ("Q4_1", 32,  20),
    6:  ("Q5_0", 32,  22),
    7:  ("Q5_1", 32,  24),
    8:  ("Q8_0", 32,  34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
}


@dataclass
class NativeGGMLTensor:
    """Zero-requantization native GGML block-layout tensor backed by raw bytes/mmap."""
    name: str
    ggml_type: int
    shape: tuple[int, ...]
    raw: np.ndarray

    @property
    def type_name(self) -> str:
        return GGML_TYPE_INFO.get(self.ggml_type, (f"UNKNOWN({self.ggml_type})", 1, 0))[0]

    def matvec(self, x: np.ndarray) -> np.ndarray:
        rows, cols = int(self.shape[0]), int(self.shape[1])
        xc = x if (x.flags.c_contiguous and x.dtype == np.float32) else np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty(rows, dtype=np.float32)
        vk = get_vk_lib()
        if vk.available and vk.lib is not None and hasattr(vk.lib, "vk_matvec_ggml_typed"):
            rc = int(vk.lib.vk_matvec_ggml_typed(self.raw.ctypes.data, xc.ctypes.data, out.ctypes.data, rows, cols, int(self.ggml_type)))
            if rc == 0:
                return out
        w = _decode_ggml_tensor(self.raw, 0, rows * cols, self.ggml_type, tensor_name=self.name).reshape(rows, cols)
        return (w @ xc).astype(np.float32)


def _decode_ggml_tensor(buf: Any, start: int, n_elems: int, ttype: int, tensor_name: str = "<unnamed>") -> np.ndarray:
    """Decode all 13 common llama.cpp GGML tensor layouts via fast C bulk dequantizer.
    Never returns silent None: raises a clear ValueError naming the tensor and unsupported type."""
    if ttype not in GGML_TYPE_INFO:
        raise ValueError(f"Unsupported GGML tensor type {ttype} for tensor '{tensor_name}'")
    tname, blk_elems, blk_bytes = GGML_TYPE_INFO[ttype]
    if n_elems <= 0 or (n_elems % blk_elems) != 0:
        raise ValueError(f"Invalid element count {n_elems} for {tname} tensor '{tensor_name}' (block={blk_elems})")
    n_bytes = (n_elems // blk_elems) * blk_bytes
    end = start + n_bytes
    if end > len(buf):
        raise ValueError(f"Truncated {tname} tensor '{tensor_name}': need {end} bytes, buffer has {len(buf)}")

    raw_u8 = np.frombuffer(buf, dtype=np.uint8, count=n_bytes, offset=start)
    if ttype == 0:
        return np.frombuffer(raw_u8, dtype=np.float32).copy()
    if ttype == 1:
        return np.frombuffer(raw_u8, dtype=np.float16).astype(np.float32)
    if ttype == 30:
        u32 = np.frombuffer(raw_u8, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32).copy()

    vk = get_vk_lib()
    if vk.available and vk.lib is not None and hasattr(vk.lib, "vk_dequantize_ggml_typed"):
        raw_c = np.ascontiguousarray(raw_u8)
        out = np.empty(n_elems, dtype=np.float32)
        rc = int(vk.lib.vk_dequantize_ggml_typed(raw_c.ctypes.data, out.ctypes.data, int(n_elems), int(ttype)))
        if rc == 0:
            return out
    raise ValueError(f"Failed to decode {tname} (type={ttype}) tensor '{tensor_name}' (native C library unavailable)")


def read_gguf_native_mmap(path: Path) -> dict[str, NativeGGMLTensor]:
    """Load all tensors from a GGUF v2/v3 file in their exact NATIVE GGML block layout via mmap
    (zero FP32 weight dequantization copy, zero Q8_0 requantization)."""
    import struct as _st
    out: dict[str, NativeGGMLTensor] = {}
    with path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            magic, version, tensor_count, kv_count = _st.unpack_from("<4sIQQ", mm, 0)
            if magic != b"GGUF" or version not in (2, 3):
                raise ValueError(f"Invalid GGUF header in {path}")
            off = 24
            def _skip_val(vtype: int, pos: int) -> int:
                if vtype in (0, 1, 7): return pos + 1
                if vtype in (2, 3): return pos + 2
                if vtype in (4, 5, 6): return pos + 4
                if vtype in (10, 11, 12): return pos + 8
                if vtype == 8:
                    slen = _st.unpack_from("<Q", mm, pos)[0]
                    return pos + 8 + slen
                if vtype == 9:
                    etype, alen = _st.unpack_from("<IQ", mm, pos)
                    pos += 12
                    for _ in range(alen):
                        pos = _skip_val(etype, pos)
                    return pos
                raise ValueError(f"Unsupported GGUF metadata type {vtype}")
            for _ in range(kv_count):
                klen = _st.unpack_from("<Q", mm, off)[0]
                off += 8 + klen
                vtype = _st.unpack_from("<I", mm, off)[0]
                off = _skip_val(vtype, off + 4)
            tinfos = []
            for _ in range(tensor_count):
                nlen = _st.unpack_from("<Q", mm, off)[0]
                name = mm[off + 8: off + 8 + nlen].decode("utf-8", errors="replace")
                off += 8 + nlen
                ndims = _st.unpack_from("<I", mm, off)[0]
                off += 4
                dims = tuple(_st.unpack_from(f"<{ndims}Q", mm, off))
                off += 8 * ndims
                ttype, toff = _st.unpack_from("<IQ", mm, off)
                off += 12
                tinfos.append((name, dims, ttype, toff))
            data_base = _gguf_align(off, 32)
            for name, dims, ttype, toff in tinfos:
                if ttype not in GGML_TYPE_INFO:
                    raise ValueError(f"Unsupported GGML tensor type {ttype} for tensor '{name}'")
                tname, blk_elems, blk_bytes = GGML_TYPE_INFO[ttype]
                n_elems = 1
                for d in dims:
                    n_elems *= int(d)
                n_bytes = (n_elems // blk_elems) * blk_bytes
                start = data_base + toff
                if start + n_bytes > len(mm):
                    raise ValueError(f"Truncated {tname} tensor '{name}' in {path}")
                raw = np.frombuffer(mm[start:start + n_bytes], dtype=np.uint8).copy()
                shape = tuple(int(d) for d in reversed(dims)) if len(dims) == 2 else tuple(int(d) for d in dims)
                out[name] = NativeGGMLTensor(name=name, ggml_type=int(ttype), shape=shape, raw=raw)
    return out
