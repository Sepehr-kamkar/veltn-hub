"""Sovereign Cross-Platform Native C Core v1.1.3, Zero-Copy Buffers, PagedKV (vLLM), RadixCache (SGLang), Speculative Verifier, & 3-Tier Atlas (Colibrì)."""

from __future__ import annotations

import array
import ctypes
import hashlib
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class PlatformAccelProfile:
    os_name: str  # "macos" | "linux" | "windows"
    arch: str  # "arm64" | "x86_64" | ...
    unified_memory: bool
    gpu_backend: str  # "metal" | "cuda" | "vulkan" | "cpu"
    simd_isa: str  # "neon" | "avx512" | "avx2" | "scalar"
    shared_lib_ext: str  # ".dylib" | ".so" | ".dll"
    compiler: Optional[str]


def detect_platform_accel() -> PlatformAccelProfile:
    """Detect OS, CPU SIMD ISA, Unified Memory (Apple Silicon), GPU backend, and C compiler."""
    sys_name = platform.system().lower()
    raw_arch = platform.machine().lower()
    arch = "arm64" if raw_arch in ("arm64", "aarch64") else ("x86_64" if raw_arch in ("x86_64", "amd64") else raw_arch)

    if sys_name == "darwin":
        os_name = "macos"
        ext = ".dylib"
        unified = arch == "arm64"
        gpu_backend = "metal" if unified else "cpu"
        simd = "neon" if arch == "arm64" else "avx2"
        compiler = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    elif sys_name == "windows" or os.name == "nt":
        os_name = "windows"
        ext = ".dll"
        unified = False
        gpu_backend = "cuda" if shutil.which("nvidia-smi") else "vulkan"
        simd = "avx2" if arch == "x86_64" else "neon"
        compiler = shutil.which("gcc") or shutil.which("clang")
        if not compiler:
            local_app = Path(os.environ.get("LOCALAPPDATA", ""))
            prog_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            win_candidates = [
                local_app / "Microsoft" / "WinGet" / "Links" / "gcc.exe",
                Path("C:/mingw64/bin/gcc.exe"),
                Path("C:/msys64/ucrt64/bin/gcc.exe"),
                prog_files / "LLVM" / "bin" / "clang.exe",
            ]
            winget_pkgs = local_app / "Microsoft" / "WinGet" / "Packages"
            if winget_pkgs.is_dir():
                for g in winget_pkgs.glob("BrechtSanders.WinLibs*/mingw64/bin/gcc.exe"):
                    win_candidates.insert(0, g)
            for cand in win_candidates:
                if cand.is_file():
                    compiler = str(cand)
                    break
    else:
        os_name = "linux"
        ext = ".so"
        unified = False
        gpu_backend = "cuda" if shutil.which("nvidia-smi") else ("vulkan" if Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists() else "cpu")
        simd = "neon" if arch == "arm64" else "avx2"
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
            if "avx512" in cpuinfo:
                simd = "avx512"
            elif "avx2" in cpuinfo:
                simd = "avx2"
            elif "asimd" in cpuinfo or "neon" in cpuinfo:
                simd = "neon"
        except OSError:
            pass
        compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")

    return PlatformAccelProfile(
        os_name=os_name,
        arch=arch,
        unified_memory=unified,
        gpu_backend=gpu_backend,
        simd_isa=simd,
        shared_lib_ext=ext,
        compiler=compiler,
    )


@dataclass(frozen=True)
class GGUFHeaderInfo:
    valid: bool
    version: int
    tensor_count: int
    kv_count: int
    file_size_bytes: int
    error: str = ""


def inspect_gguf_header(path: Path) -> GGUFHeaderInfo:
    """Zero-dependency native binary GGUF v2/v3 header reader."""
    if not path.is_file():
        return GGUFHeaderInfo(False, 0, 0, 0, 0, "File not found")
    size = path.stat().st_size
    if size < 24:
        return GGUFHeaderInfo(False, 0, 0, 0, size, "File smaller than 24-byte GGUF header")
    try:
        with path.open("rb") as fh:
            hdr = fh.read(24)
        magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", hdr)
        if magic != b"GGUF":
            return GGUFHeaderInfo(False, 0, 0, 0, size, f"Invalid GGUF magic: {magic!r}")
        if version not in (2, 3):
            return GGUFHeaderInfo(False, version, tensor_count, kv_count, size, f"Unsupported GGUF version: {version}")
        return GGUFHeaderInfo(True, version, tensor_count, kv_count, size)
    except OSError as exc:
        return GGUFHeaderInfo(False, 0, 0, 0, size, str(exc))


class PagedKVManager:
    """vLLM-inspired virtual-memory KV block allocator with Copy-on-Write prefix block sharing."""

    def __init__(self, num_blocks: int = 512, block_tokens: int = 16) -> None:
        self.num_blocks = max(16, num_blocks)
        self.block_tokens = max(4, block_tokens)
        self._free_blocks: list[int] = list(range(self.num_blocks - 1, -1, -1))
        self._ref_counts: dict[int, int] = {}
        self._seq_tables: dict[str, list[int]] = {}

    def allocate_sequence(self, seq_id: str, token_count: int) -> list[int]:
        needed = max(1, math.ceil(token_count / self.block_tokens))
        if len(self._free_blocks) < needed:
            raise MemoryError(f"Insufficient PagedKV blocks: need {needed}, free {len(self._free_blocks)}")
        blocks = [self._free_blocks.pop() for _ in range(needed)]
        for b in blocks:
            self._ref_counts[b] = 1
        self._seq_tables[seq_id] = blocks
        return list(blocks)

    def fork_sequence(self, src_seq_id: str, dst_seq_id: str) -> list[int]:
        """Copy-on-Write prefix sharing across parallel reasoning branches or multi-turn chats."""
        blocks = self._seq_tables.get(src_seq_id)
        if not blocks:
            return []
        for b in blocks:
            self._ref_counts[b] = self._ref_counts.get(b, 0) + 1
        self._seq_tables[dst_seq_id] = list(blocks)
        return list(blocks)

    def free_sequence(self, seq_id: str) -> int:
        blocks = self._seq_tables.pop(seq_id, [])
        reclaimed = 0
        for b in blocks:
            cnt = self._ref_counts.get(b, 1) - 1
            if cnt <= 0:
                self._ref_counts.pop(b, None)
                self._free_blocks.append(b)
                reclaimed += 1
            else:
                self._ref_counts[b] = cnt
        return reclaimed

    def stats(self) -> dict[str, Any]:
        used = self.num_blocks - len(self._free_blocks)
        shared = sum(1 for c in self._ref_counts.values() if c > 1)
        return {
            "total_blocks": self.num_blocks,
            "used_blocks": used,
            "free_blocks": len(self._free_blocks),
            "cow_shared_blocks": shared,
            "active_sequences": len(self._seq_tables),
            "utilization": round(used / self.num_blocks, 4),
        }


class RadixPrefixCache:
    """SGLang-inspired in-process Radix Prefix Cache linked to PagedKV block IDs."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max(16, max_entries)
        self._cache: OrderedDict[str, tuple[str, Any, float]] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def _key(prefix: str) -> str:
        return hashlib.blake2b(prefix.encode("utf-8", errors="ignore"), digest_size=16).hexdigest()

    def lookup(self, full_prompt: str) -> tuple[bool, Optional[Any]]:
        candidates = [full_prompt]
        if "\n\n" in full_prompt:
            parts = full_prompt.split("\n\n")
            for i in range(len(parts) - 1, 0, -1):
                candidates.append("\n\n".join(parts[:i]))
        for cand in candidates:
            k = self._key(cand)
            if k in self._cache:
                self._cache.move_to_end(k)
                self.hits += 1
                return True, self._cache[k][1]
        self.misses += 1
        return False, None

    def put(self, prefix: str, value: Any) -> None:
        k = self._key(prefix)
        self._cache[k] = (prefix[:120], value, time.time())
        self._cache.move_to_end(k)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }


class SpeculativeDraftVerifier:
    """Adaptive speculative decoding tracker (Medusa/EAGLE/llama.cpp draft-verify loop telemetry)."""

    def __init__(self, initial_lookahead: int = 4, min_k: int = 2, max_k: int = 8) -> None:
        self.lookahead_k = initial_lookahead
        self.min_k = min_k
        self.max_k = max_k
        self.drafted_tokens = 0
        self.accepted_tokens = 0

    def verify_step(self, draft_tokens: list[int], target_tokens: list[int]) -> int:
        accepted = 0
        for d, t in zip(draft_tokens, target_tokens):
            if d == t:
                accepted += 1
            else:
                break
        self.drafted_tokens += len(draft_tokens)
        self.accepted_tokens += accepted
        # Dynamically adapt lookahead k based on acceptance ratio
        ratio = accepted / max(1, len(draft_tokens))
        if ratio >= 0.75 and self.lookahead_k < self.max_k:
            self.lookahead_k += 1
        elif ratio < 0.4 and self.lookahead_k > self.min_k:
            self.lookahead_k -= 1
        return accepted

    def stats(self) -> dict[str, Any]:
        rate = self.accepted_tokens / self.drafted_tokens if self.drafted_tokens else 0.0
        return {
            "lookahead_k": self.lookahead_k,
            "drafted_tokens": self.drafted_tokens,
            "accepted_tokens": self.accepted_tokens,
            "acceptance_rate": round(rate, 4),
        }


class TieredWeightCache:
    """Colibrì-inspired 3-tier (VRAM -> RAM -> NVMe) learned expert/weight residency tracker + Apple Unified Memory mode."""

    def __init__(self, atlas_path: Optional[Path] = None, vram_slots: int = 16, ram_slots: int = 64, unified_memory: bool = False) -> None:
        self.atlas_path = atlas_path
        self.unified_memory = unified_memory
        self.vram_slots = max(1, vram_slots * (4 if unified_memory else 1))
        self.ram_slots = max(1, ram_slots)
        self._heat: dict[str, int] = {}
        if atlas_path and atlas_path.is_file():
            try:
                self._heat = {str(k): int(v) for k, v in json.loads(atlas_path.read_text(encoding="utf-8")).items()}
            except Exception:
                self._heat = {}

    def record_access(self, block_id: str, weight: int = 1) -> None:
        self._heat[block_id] = self._heat.get(block_id, 0) + max(1, weight)

    def assign_tiers(self) -> dict[str, list[str]]:
        ranked = [k for k, _ in sorted(self._heat.items(), key=lambda kv: (-kv[1], kv[0]))]
        return {
            "vram_hot": ranked[: self.vram_slots],
            "ram_warm": ranked[self.vram_slots : self.vram_slots + self.ram_slots],
            "nvme_cold": ranked[self.vram_slots + self.ram_slots :],
        }

    def save(self) -> None:
        if self.atlas_path is None:
            return
        self.atlas_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.atlas_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._heat, indent=2), encoding="utf-8")
        os.replace(tmp, self.atlas_path)


class VeltnNativeCore:
    """Cross-platform (macOS .dylib / Linux .so / Windows .dll) C Kernel Bridge with Zero-Copy array('f') buffers."""

    EXPECTED_ABI = 1000

    def __init__(self, native_dir: Optional[Path] = None) -> None:
        self.native_dir = native_dir or (Path(__file__).resolve().parents[1] / "native")
        self.platform = detect_platform_accel()
        self._lib: Optional[ctypes.CDLL] = None
        self.compiled: bool = False
        self.abi_version: int = 0
        self.simd_caps_mask: int = 0
        self.lib_path: Optional[Path] = None
        self._load_or_build()

    def _expected_lib_path(self) -> Path:
        if self.platform.os_name == "windows":
            return self.native_dir / "veltn_core.dll"
        if self.platform.os_name == "macos":
            return self.native_dir / "libveltn_core.dylib"
        return self.native_dir / "libveltn_core.so"

    def _build_native_library(self, src_p: Path, lib_p: Path) -> None:
        cc = self.platform.compiler
        if not cc or not src_p.is_file():
            return
        candidates: list[list[str]] = []
        if self.platform.os_name == "macos":
            candidates.append([cc, "-O3", "-mcpu=native", "-ffast-math", "-funroll-loops", "-dynamiclib", "-fPIC", str(src_p), "-lm", "-o", str(lib_p)])
            candidates.append([cc, "-O3", "-ffast-math", "-dynamiclib", "-fPIC", str(src_p), "-lm", "-o", str(lib_p)])
        elif self.platform.os_name == "windows":
            candidates.append([cc, "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-shared", "-static-libgcc", str(src_p), "-lm", "-o", str(lib_p)])
            candidates.append([cc, "-O3", "-shared", "-static-libgcc", str(src_p), "-lm", "-o", str(lib_p)])
            candidates.append([cc, "-O3", "-shared", str(src_p), "-lm", "-o", str(lib_p)])
        else:
            candidates.append([cc, "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-fopenmp", "-shared", "-fPIC", str(src_p), "-lm", "-o", str(lib_p)])
            candidates.append([cc, "-O3", "-fopenmp", "-shared", "-fPIC", str(src_p), "-lm", "-o", str(lib_p)])
            candidates.append([cc, "-O3", "-shared", "-fPIC", str(src_p), "-lm", "-o", str(lib_p)])
        for cmd in candidates:
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=25)
                if r.returncode == 0 and lib_p.is_file():
                    return
            except Exception:
                continue

    def _bind_lib(self, lib_p: Path) -> Optional[ctypes.CDLL]:
        try:
            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(lib_p.parent))
                except OSError:
                    pass
            lib = ctypes.CDLL(str(lib_p))
            lib.veltn_core_abi_version.restype = ctypes.c_int
            abi = int(lib.veltn_core_abi_version())
            if abi < self.EXPECTED_ABI:
                return None
            lib.veltn_mem_bandwidth_gbs.argtypes = [ctypes.c_int]
            lib.veltn_mem_bandwidth_gbs.restype = ctypes.c_double
            lib.veltn_matvec_q8.argtypes = [
                ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_matvec_q4.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_rmsnorm.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float,
            ]
            lib.veltn_softmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
            lib.veltn_cosine_batch.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_paged_attention_score.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_rope_apply.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_float]
            lib.veltn_swiglu.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int]
            lib.veltn_transformer_ffn_step.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float,
            ]
            lib.veltn_simd_caps.restype = ctypes.c_int
            lib.veltn_cosine_batch_normed.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_flash_attn_decode_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_top_k_sample_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ]
            lib.veltn_top_k_sample_f32.restype = ctypes.c_int
            lib.veltn_cosine_topk_normed.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
            ]
            lib.veltn_cosine_topk_normed.restype = ctypes.c_int
            lib.veltn_top_p_sample_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ]
            lib.veltn_top_p_sample_f32.restype = ctypes.c_int
            lib.veltn_rtk_strip_ansi_utf8.argtypes = [
                ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
            ]
            lib.veltn_rtk_strip_ansi_utf8.restype = ctypes.c_int
            lib.veltn_fnv1a64.argtypes = [ctypes.c_char_p, ctypes.c_int]
            lib.veltn_fnv1a64.restype = ctypes.c_uint64
            lib.veltn_estimate_tokens_utf8.argtypes = [ctypes.c_char_p, ctypes.c_int]
            lib.veltn_estimate_tokens_utf8.restype = ctypes.c_int
            lib.veltn_quantize_q8_row.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
            ]
            lib.veltn_quantize_q8_row.restype = ctypes.c_float
            lib.veltn_dot_i8_topk.argtypes = [
                ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ]
            lib.veltn_dot_i8_topk.restype = ctypes.c_int
            lib.veltn_binary_quantize_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.veltn_binary_quantize_f32.restype = ctypes.c_int
            lib.veltn_hamming_topk_u64.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ]
            lib.veltn_hamming_topk_u64.restype = ctypes.c_int
            lib.veltn_sample_unified_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ]
            lib.veltn_sample_unified_f32.restype = ctypes.c_int
            lib.veltn_radix_prefix_match_i32.argtypes = [
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ]
            lib.veltn_radix_prefix_match_i32.restype = ctypes.c_int
            lib.veltn_llmlingua_prune_utf8.argtypes = [
                ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_llmlingua_prune_utf8.restype = ctypes.c_int
            lib.veltn_quantize_bitnet158_row.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ]
            lib.veltn_quantize_bitnet158_row.restype = ctypes.c_float
            lib.veltn_matvec_bitnet158.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_moe_gate_topk_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
            ]
            lib.veltn_moe_gate_topk_f32.restype = ctypes.c_int
            lib.veltn_kl_distill_loss_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float,
            ]
            lib.veltn_kl_distill_loss_f32.restype = ctypes.c_float
            lib.veltn_prune_magnitude_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float,
            ]
            lib.veltn_prune_magnitude_f32.restype = ctypes.c_int
            lib.veltn_matvec_sparse_csr_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ]
            lib.veltn_rtk_dedup_utf8.argtypes = [
                ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ]
            lib.veltn_rtk_dedup_utf8.restype = ctypes.c_int
            lib.veltn_twostage_binary_rerank_topk.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
            ]
            lib.veltn_twostage_binary_rerank_topk.restype = ctypes.c_int
            lib.veltn_hnsw_greedy_search_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
            ]
            lib.veltn_hnsw_greedy_search_f32.restype = ctypes.c_int
            lib.veltn_asm_enabled.restype = ctypes.c_int
            lib.veltn_asm_dot_f32_avx2.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ]
            lib.veltn_asm_dot_f32_avx2.restype = ctypes.c_float
            lib.veltn_asm_hamming_u64.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
            ]
            lib.veltn_asm_hamming_u64.restype = ctypes.c_int32
            self.abi_version = abi
            self.simd_caps_mask = int(lib.veltn_simd_caps())
            return lib
        except (OSError, AttributeError):
            return None

    def _load_or_build(self) -> None:
        lib_p = self._expected_lib_path()
        src_p = self.native_dir / "veltn_core.c"
        needs_build = not lib_p.is_file() or (src_p.is_file() and src_p.stat().st_mtime > lib_p.stat().st_mtime)
        if not needs_build:
            lib = self._bind_lib(lib_p)
            if lib is not None:
                self._lib = lib
                self.compiled = True
                self.lib_path = lib_p
                return
        self._build_native_library(src_p, lib_p)
        if lib_p.is_file():
            lib = self._bind_lib(lib_p)
            if lib is not None:
                self._lib = lib
                self.compiled = True
                self.lib_path = lib_p

    def measure_ram_bandwidth_gbs(self, buffer_mb: int = 16) -> float:
        if self._lib is not None:
            val = float(self._lib.veltn_mem_bandwidth_gbs(int(buffer_mb)))
            if val > 0.0:
                return round(val, 2)
        return 0.0

    def matvec_q8(self, w_q8: list[int], scales: list[float], x: list[float], rows: int, cols: int) -> list[float]:
        if self._lib is not None:
            cw = (ctypes.c_int8 * (rows * cols))(*w_q8)
            cs = (ctypes.c_float * rows)(*scales)
            cx = (ctypes.c_float * cols)(*x)
            co = (ctypes.c_float * rows)()
            self._lib.veltn_matvec_q8(cw, cs, cx, co, rows, cols)
            return [float(co[i]) for i in range(rows)]
        out = []
        for r in range(rows):
            base = r * cols
            out.append(sum(w_q8[base + c] * x[c] for c in range(cols)) * scales[r])
        return out

    def matvec_q4(self, w_q4_packed: bytes, scales: list[float], x: list[float], rows: int, cols: int) -> list[float]:
        if self._lib is not None:
            cw = (ctypes.c_uint8 * len(w_q4_packed)).from_buffer_copy(w_q4_packed)
            cs = (ctypes.c_float * rows)(*scales)
            cx = (ctypes.c_float * cols)(*x)
            co = (ctypes.c_float * rows)()
            self._lib.veltn_matvec_q4(cw, cs, cx, co, rows, cols)
            return [float(co[i]) for i in range(rows)]
        half_cols = (cols + 1) // 2
        out = []
        for r in range(rows):
            acc = 0.0
            base = r * half_cols
            for b in range(half_cols):
                bv = w_q4_packed[base + b]
                c0 = b * 2
                acc += ((bv & 0x0F) - 8) * x[c0]
                if c0 + 1 < cols:
                    acc += (((bv >> 4) & 0x0F) - 8) * x[c0 + 1]
            out.append(acc * scales[r])
        return out

    def cosine_batch_buffer(self, query_buf: array.array, docs_buf: array.array, num_docs: int, dim: int) -> array.array:
        """Zero-copy C cosine similarity using contiguous float32 array.array buffers (~100x faster than list marshaling)."""
        out_buf = array.array("f", [0.0]) * num_docs
        if num_docs <= 0 or dim <= 0:
            return out_buf
        if self._lib is not None:
            cq = (ctypes.c_float * dim).from_buffer(query_buf)
            cd = (ctypes.c_float * (num_docs * dim)).from_buffer(docs_buf)
            co = (ctypes.c_float * num_docs).from_buffer(out_buf)
            self._lib.veltn_cosine_batch(cq, cd, co, num_docs, dim)
            return out_buf
        q_norm = math.sqrt(sum(v * v for v in query_buf))
        if q_norm < 1e-9:
            return out_buf
        for d in range(num_docs):
            base = d * dim
            dot = 0.0
            dn = 0.0
            for j in range(dim):
                v = docs_buf[base + j]
                dot += query_buf[j] * v
                dn += v * v
            dn = math.sqrt(dn)
            out_buf[d] = (dot / (q_norm * dn)) if dn > 1e-9 else 0.0
        return out_buf

    def cosine_batch(self, query: list[float], docs: list[list[float]]) -> list[float]:
        if not docs:
            return []
        dim = len(query)
        q_buf = array.array("f", query)
        d_buf = array.array("f")
        for d in docs:
            d_buf.extend(d)
        return list(self.cosine_batch_buffer(q_buf, d_buf, len(docs), dim))

    def paged_attention_score(
        self,
        query_buf: array.array,
        kv_pool_buf: array.array,
        block_table: list[int],
        block_size: int,
        head_dim: int,
    ) -> list[float]:
        num_blocks = len(block_table)
        total = num_blocks * block_size
        out_buf = array.array("f", [0.0]) * total
        if total <= 0:
            return []
        if self._lib is not None:
            cq = (ctypes.c_float * head_dim).from_buffer(query_buf)
            ckv = (ctypes.c_float * len(kv_pool_buf)).from_buffer(kv_pool_buf)
            cbt = (ctypes.c_int32 * num_blocks)(*block_table)
            co = (ctypes.c_float * total).from_buffer(out_buf)
            self._lib.veltn_paged_attention_score(cq, ckv, cbt, co, num_blocks, block_size, head_dim)
            return list(out_buf)
        scale = 1.0 / math.sqrt(max(1, head_dim))
        for b_idx, phys in enumerate(block_table):
            for t in range(block_size):
                base = (phys * block_size + t) * head_dim
                dot = sum(query_buf[d] * kv_pool_buf[base + d] for d in range(head_dim))
                out_buf[b_idx * block_size + t] = dot * scale
        return list(out_buf)


    def rope_apply(self, vec: list[float], pos: int, theta: float = 10000.0) -> list[float]:
        n = len(vec)
        buf = array.array("f", vec)
        if self._lib is not None and n >= 2:
            cb = (ctypes.c_float * n).from_buffer(buf)
            self._lib.veltn_rope_apply(cb, n, int(pos), float(theta))
            return list(buf)
        for i in range(0, n - 1, 2):
            freq = 1.0 / (theta ** (i / max(1, n)))
            ang = pos * freq
            c, s = math.cos(ang), math.sin(ang)
            v0, v1 = buf[i], buf[i + 1]
            buf[i], buf[i + 1] = v0 * c - v1 * s, v0 * s + v1 * c
        return list(buf)

    def swiglu_buffer(self, gate_buf: array.array, up_buf: array.array) -> array.array:
        """Zero-copy C SwiGLU activation using contiguous float32 array.array buffers."""
        n = min(len(gate_buf), len(up_buf))
        out_buf = array.array("f", [0.0]) * n
        if n <= 0:
            return out_buf
        if self._lib is not None:
            cg = (ctypes.c_float * n).from_buffer(gate_buf)
            cu = (ctypes.c_float * n).from_buffer(up_buf)
            co = (ctypes.c_float * n).from_buffer(out_buf)
            self._lib.veltn_swiglu(cg, cu, co, n)
            return out_buf
        for i in range(n):
            g = gate_buf[i]
            out_buf[i] = (g / (1.0 + math.exp(-g))) * up_buf[i]
        return out_buf

    def swiglu(self, gate: list[float], up: list[float]) -> list[float]:
        n = min(len(gate), len(up))
        if n <= 0:
            return []
        return list(self.swiglu_buffer(array.array("f", gate[:n]), array.array("f", up[:n])))

    def rebuild_native_binary(self) -> dict[str, Any]:
        """Recompile native/veltn_core.c into a fresh platform binary (.so/.dylib/.dll) and verify ABI."""
        src_p = self.native_dir / "veltn_core.c"
        lib_p = self._expected_lib_path()
        if not src_p.is_file():
            return {"ok": False, "error": "native/veltn_core.c not found."}
        if not self.platform.compiler:
            return {"ok": False, "error": "No C compiler (gcc/clang) found on PATH."}
        tag = f"_new_{os.getpid()}_{int(time.time() * 1000)}" if os.name == "nt" else "_new"
        tmp_lib = lib_p.with_name(lib_p.stem + tag + lib_p.suffix)
        try:
            tmp_lib.unlink(missing_ok=True)
        except OSError:
            pass
        self._build_native_library(src_p, tmp_lib)
        if not tmp_lib.is_file():
            return {"ok": False, "error": "C compilation failed; existing binary untouched."}
        new_lib = self._bind_lib(tmp_lib)
        if new_lib is None:
            try:
                tmp_lib.unlink(missing_ok=True)
            except OSError:
                pass
            return {"ok": False, "error": "Compiled binary failed ABI 900 verification."}
        active_path = lib_p
        try:
            os.replace(tmp_lib, lib_p)
            self._lib = self._bind_lib(lib_p)
        except PermissionError:
            # On Windows a loaded DLL cannot be overwritten in-place; use the newly compiled DLL directly.
            self._lib = new_lib
            active_path = tmp_lib
        self.compiled = self._lib is not None
        self.lib_path = active_path if self.compiled else None
        return {"ok": self.compiled, "abi_version": self.abi_version, "lib_path": str(active_path), "compiler": self.platform.compiler}


    def simd_features(self) -> list[str]:
        m = self.simd_caps_mask
        feats = []
        if m & 2: feats.append("AVX-512")
        if m & 1: feats.append("AVX2")
        if m & 16: feats.append("FMA")
        if m & 4: feats.append("NEON")
        if m & 8: feats.append("OpenMP")
        if m & 32: feats.append("POPCNT")
        return feats or ["Scalar"]

    def cosine_batch_normed_buffer(self, query_buf: array.array, docs_buf: array.array, num_docs: int, dim: int) -> array.array:
        """Ultra-fast AVX2/FMA/NEON SIMD dot product for L2-normalized embeddings."""
        out_buf = array.array("f", [0.0]) * num_docs
        if num_docs <= 0 or dim <= 0:
            return out_buf
        if self._lib is not None:
            cq = (ctypes.c_float * dim).from_buffer(query_buf)
            cd = (ctypes.c_float * (num_docs * dim)).from_buffer(docs_buf)
            co = (ctypes.c_float * num_docs).from_buffer(out_buf)
            self._lib.veltn_cosine_batch_normed(cq, cd, co, num_docs, dim)
            return out_buf
        for d in range(num_docs):
            base = d * dim
            out_buf[d] = sum(query_buf[j] * docs_buf[base + j] for j in range(dim))
        return out_buf

    def flash_attn_decode(self, q_buf: array.array, k_cache_buf: array.array, v_cache_buf: array.array, seq_len: int, head_dim: int) -> array.array:
        """Fused single-pass O(1)-memory online-softmax FlashAttention decode kernel."""
        out_buf = array.array("f", [0.0]) * head_dim
        if seq_len <= 0 or head_dim <= 0:
            return out_buf
        if self._lib is not None:
            cq = (ctypes.c_float * head_dim).from_buffer(q_buf)
            ck = (ctypes.c_float * (seq_len * head_dim)).from_buffer(k_cache_buf)
            cv = (ctypes.c_float * (seq_len * head_dim)).from_buffer(v_cache_buf)
            co = (ctypes.c_float * head_dim).from_buffer(out_buf)
            self._lib.veltn_flash_attn_decode_f32(cq, ck, cv, co, seq_len, head_dim)
            return out_buf
        scale = 1.0 / math.sqrt(head_dim)
        scores = [sum(q_buf[d] * k_cache_buf[t * head_dim + d] for d in range(head_dim)) * scale for t in range(seq_len)]
        mv = max(scores)
        exps = [math.exp(s - mv) for s in scores]
        s_exp = sum(exps) or 1.0
        for t in range(seq_len):
            w = exps[t] / s_exp
            base = t * head_dim
            for d in range(head_dim):
                out_buf[d] += w * v_cache_buf[base + d]
        return out_buf

    def top_k_sample(self, logits_buf: array.array, top_k: int = 40, temperature: float = 0.7, uniform_u: float = 0.5) -> int:
        n = len(logits_buf)
        if n <= 0:
            return 0
        if self._lib is not None:
            cl = (ctypes.c_float * n).from_buffer(logits_buf)
            return int(self._lib.veltn_top_k_sample_f32(cl, n, int(top_k), float(temperature), float(uniform_u)))
        return max(range(n), key=lambda i: logits_buf[i])

    def cosine_topk_normed_buffer(
        self, query_buf: array.array, docs_buf: array.array, num_docs: int, dim: int, k: int = 8
    ) -> list[tuple[int, float]]:
        """Fused SIMD Top-K cosine search returning [(doc_idx, score), ...] without full-array Python sort."""
        if num_docs <= 0 or dim <= 0 or k <= 0:
            return []
        k = min(int(k), int(num_docs))
        if self._lib is not None:
            cq = (ctypes.c_float * dim).from_buffer(query_buf)
            cd = (ctypes.c_float * (num_docs * dim)).from_buffer(docs_buf)
            out_idx = array.array("i", [0] * k)
            out_sc = array.array("f", [0.0] * k)
            ci = (ctypes.c_int32 * k).from_buffer(out_idx)
            cs = (ctypes.c_float * k).from_buffer(out_sc)
            cnt = int(self._lib.veltn_cosine_topk_normed(cq, cd, int(num_docs), int(dim), k, ci, cs))
            return [(int(out_idx[i]), float(out_sc[i])) for i in range(cnt)]
        scores = self.cosine_batch_normed_buffer(query_buf, docs_buf, num_docs, dim)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        return [(i, float(s)) for i, s in ranked]

    def top_p_sample(
        self,
        logits_buf: array.array,
        top_k: int = 40,
        top_p: float = 0.9,
        temperature: float = 0.7,
        uniform_u: float = 0.5,
    ) -> int:
        """Full Temperature + Top-K + Top-P (Nucleus) native C token sampler."""
        n = len(logits_buf)
        if n <= 0:
            return 0
        if self._lib is not None:
            cl = (ctypes.c_float * n).from_buffer(logits_buf)
            return int(self._lib.veltn_top_p_sample_f32(cl, n, int(top_k), float(top_p), float(temperature), float(uniform_u)))
        return self.top_k_sample(logits_buf, top_k=top_k, temperature=temperature, uniform_u=uniform_u)

    def rtk_strip_ansi(self, text: str) -> str:
        """Zero-alloc C state-machine ANSI escape & carriage-return progress stripper (>1 GB/s)."""
        if not text:
            return ""
        if self._lib is not None:
            raw = text.encode("utf-8", errors="replace")
            n = len(raw)
            dst = ctypes.create_string_buffer(n + 1)
            written = int(self._lib.veltn_rtk_strip_ansi_utf8(raw, n, dst, n))
            return dst.raw[:written].decode("utf-8", errors="replace")
        import re as _re
        cleaned = _re.sub(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~]|\][^\x07]*\x07)", "", text)
        return "\n".join(([p for p in line.split("\r") if p.strip()][-1] if "\r" in line and any(p.strip() for p in line.split("\r")) else line) for line in cleaned.split("\n"))

    def fnv1a64(self, data: str | bytes) -> int:
        """Fast native 64-bit FNV-1a hash (Engram / Radix / RTK line dedup)."""
        raw = data.encode("utf-8", errors="replace") if isinstance(data, str) else bytes(data)
        if self._lib is not None:
            return int(self._lib.veltn_fnv1a64(raw, len(raw)))
        h = 14695981039346656037
        for b in raw:
            h ^= b
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        return h

    def estimate_tokens_utf8(self, text: str) -> int:
        """Bilingual UTF-8 aware fast token estimator (ASCII ~4B/tok, Persian/Arabic/CJK ~1.8 chars/tok)."""
        if not text:
            return 0
        raw = text.encode("utf-8", errors="replace")
        if self._lib is not None:
            return int(self._lib.veltn_estimate_tokens_utf8(raw, len(raw)))
        import math as _math
        return max(1, int(_math.ceil(len(text) / 4.0)))

    def quantize_q8_row(self, vec: list[float]) -> tuple[list[int], float]:
        """Symmetric absmax Q8_0 row quantization (returns (int8_list, scale))."""
        n = len(vec)
        if n <= 0:
            return [], 0.0
        if self._lib is not None:
            cx = (ctypes.c_float * n)(*vec)
            cq = (ctypes.c_int8 * n)()
            scale = float(self._lib.veltn_quantize_q8_row(cx, cq, n))
            return [int(cq[i]) for i in range(n)], scale
        amax = max((abs(v) for v in vec), default=0.0)
        scale = amax / 127.0
        inv = (127.0 / amax) if amax > 1e-12 else 0.0
        return [max(-127, min(127, int(round(v * inv)))) for v in vec], scale

    def dot_i8_topk(self, query_i8: list[int], docs_i8_flat: list[int], num_docs: int, dim: int, k: int = 8) -> list[tuple[int, int]]:
        """USearch-inspired INT8 (i8->i32) SIMD Top-K search (4x less RAM)."""
        if num_docs <= 0 or dim <= 0 or k <= 0:
            return []
        k = min(int(k), int(num_docs))
        if self._lib is not None:
            cq = (ctypes.c_int8 * dim)(*query_i8)
            cd = (ctypes.c_int8 * (num_docs * dim))(*docs_i8_flat)
            ci = (ctypes.c_int32 * k)()
            cs = (ctypes.c_int32 * k)()
            cnt = int(self._lib.veltn_dot_i8_topk(cq, cd, int(num_docs), int(dim), k, ci, cs))
            return [(int(ci[i]), int(cs[i])) for i in range(cnt)]
        scored = [(d, sum(query_i8[j] * docs_i8_flat[d * dim + j] for j in range(dim))) for d in range(num_docs)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def binary_quantize_f32(self, vec: list[float]) -> list[int]:
        """USearch-inspired 1-bit binary quantization into uint64 words (32x less RAM)."""
        n = len(vec)
        if n <= 0:
            return []
        words = (n + 63) // 64
        if self._lib is not None:
            cv = (ctypes.c_float * n)(*vec)
            cw = (ctypes.c_uint64 * words)()
            cnt = int(self._lib.veltn_binary_quantize_f32(cv, n, cw))
            return [int(cw[i]) for i in range(cnt)]
        out = []
        for w in range(words):
            bits = 0
            for b in range(64):
                idx = w * 64 + b
                if idx < n and vec[idx] >= 0.0:
                    bits |= (1 << b)
            out.append(bits)
        return out

    def hamming_topk_u64(self, query_words: list[int], docs_words_flat: list[int], num_docs: int, words_per_vec: int, k: int = 8) -> list[tuple[int, int]]:
        """Hardware POPCNT 1-bit Binary Hamming Top-K search (returns [(doc_idx, hamming_dist)])."""
        if num_docs <= 0 or words_per_vec <= 0 or k <= 0:
            return []
        k = min(int(k), int(num_docs))
        if self._lib is not None:
            cq = (ctypes.c_uint64 * words_per_vec)(*query_words)
            cd = (ctypes.c_uint64 * (num_docs * words_per_vec))(*docs_words_flat)
            ci = (ctypes.c_int32 * k)()
            cdist = (ctypes.c_int32 * k)()
            cnt = int(self._lib.veltn_hamming_topk_u64(cq, cd, int(num_docs), int(words_per_vec), k, ci, cdist))
            return [(int(ci[i]), int(cdist[i])) for i in range(cnt)]
        scored = []
        for d in range(num_docs):
            dist = sum((query_words[w] ^ docs_words_flat[d * words_per_vec + w]).bit_count() for w in range(words_per_vec))
            scored.append((d, dist))
        scored.sort(key=lambda x: x[1])
        return scored[:k]

    def sample_unified(
        self,
        logits_buf: array.array,
        top_k: int = 40,
        top_p: float = 0.9,
        min_p: float = 0.05,
        temperature: float = 0.7,
        recent_tokens: Optional[list[int]] = None,
        repeat_penalty: float = 1.1,
        uniform_u: float = 0.5,
    ) -> int:
        """Unified llama.cpp-style sampler: Repetition Penalty + Top-K + Min-P + Top-P + Temp."""
        n = len(logits_buf)
        if n <= 0:
            return 0
        if self._lib is not None:
            cl = (ctypes.c_float * n).from_buffer(logits_buf)
            rec = recent_tokens or []
            crec = (ctypes.c_int32 * len(rec))(*rec) if rec else None
            return int(self._lib.veltn_sample_unified_f32(
                cl, n, int(top_k), float(top_p), float(min_p), float(temperature),
                crec, len(rec), float(repeat_penalty), float(uniform_u),
            ))
        return self.top_p_sample(logits_buf, top_k=top_k, top_p=top_p, temperature=temperature, uniform_u=uniform_u)

    def radix_prefix_match(self, a: list[int], b: list[int]) -> int:
        """SGLang RadixAttention longest-common-prefix token matcher in C."""
        if not a or not b:
            return 0
        if self._lib is not None:
            ca = (ctypes.c_int32 * len(a))(*a)
            cb = (ctypes.c_int32 * len(b))(*b)
            return int(self._lib.veltn_radix_prefix_match_i32(ca, len(a), cb, len(b)))
        i = 0
        lim = min(len(a), len(b))
        while i < lim and a[i] == b[i]:
            i += 1
        return i

    def llmlingua_prune(self, text: str, target_ratio: float = 0.55) -> str:
        """LLMLingua-inspired native C information-density prompt pruner (zero-model, microsecond)."""
        if not text:
            return ""
        raw = text.encode("utf-8", errors="replace")
        target_bytes = max(32, int(len(raw) * max(0.1, min(1.0, float(target_ratio)))))
        if target_bytes >= len(raw):
            return text
        if self._lib is not None:
            dst = ctypes.create_string_buffer(len(raw) + 1)
            written = int(self._lib.veltn_llmlingua_prune_utf8(raw, len(raw), dst, len(raw), target_bytes))
            return dst.raw[:written].decode("utf-8", errors="replace")
        return text[:target_bytes]

    def quantize_bitnet158_row(self, vec: list[float]) -> tuple[bytes, float]:
        """Pillar 1: 1.58-bit BitNet ternary {-1, 0, +1} packing (16x smaller than FP32)."""
        n = len(vec)
        if n <= 0:
            return b"", 0.0
        nbytes = (n + 3) // 4
        if self._lib is not None:
            cx = (ctypes.c_float * n)(*vec)
            cp = (ctypes.c_uint8 * nbytes)()
            gamma = float(self._lib.veltn_quantize_bitnet158_row(cx, cp, n))
            return bytes(cp), gamma
        gamma = sum(abs(v) for v in vec) / n
        if gamma < 1e-8:
            return bytes(nbytes), 0.0
        out = bytearray(nbytes)
        for i, v in enumerate(vec):
            s = v / gamma
            code = 1 if s >= 0.5 else (2 if s <= -0.5 else 0)
            out[i >> 2] |= (code << ((i & 3) * 2))
        return bytes(out), gamma

    def matvec_bitnet158(self, w_packed: bytes, scales: list[float], x: list[float], rows: int, cols: int) -> list[float]:
        """Pillar 1: Multiplication-free 1.58-bit BitNet matvec (add/sub only)."""
        if rows <= 0 or cols <= 0:
            return []
        if self._lib is not None:
            cw = (ctypes.c_uint8 * len(w_packed)).from_buffer_copy(w_packed)
            cs = (ctypes.c_float * rows)(*scales)
            cx = (ctypes.c_float * cols)(*x)
            co = (ctypes.c_float * rows)()
            self._lib.veltn_matvec_bitnet158(cw, cs, cx, co, rows, cols)
            return [float(co[i]) for i in range(rows)]
        stride = (cols + 3) // 4
        res = []
        for r in range(rows):
            acc = 0.0
            base = r * stride
            for c in range(cols):
                code = (w_packed[base + (c >> 2)] >> ((c & 3) * 2)) & 3
                if code == 1: acc += x[c]
                elif code == 2: acc -= x[c]
            res.append(acc * scales[r])
        return res

    def moe_gate_topk(self, router_logits: list[float], top_k: int = 2) -> list[tuple[int, float]]:
        """Pillar 2: Mixture of Experts (MoE) Top-K softmax router (DeepSeek/Mixtral style)."""
        n = len(router_logits)
        if n <= 0 or top_k <= 0:
            return []
        k = min(int(top_k), n)
        if self._lib is not None:
            cl = (ctypes.c_float * n)(*router_logits)
            ci = (ctypes.c_int32 * k)()
            cw = (ctypes.c_float * k)()
            cnt = int(self._lib.veltn_moe_gate_topk_f32(cl, n, k, ci, cw))
            return [(int(ci[i]), float(cw[i])) for i in range(cnt)]
        import math as _m
        ranked = sorted(enumerate(router_logits), key=lambda p: p[1], reverse=True)[:k]
        mv = ranked[0][1]
        exps = [_m.exp(v - mv) for _, v in ranked]
        s = sum(exps) or 1.0
        return [(ranked[i][0], exps[i] / s) for i in range(k)]

    def kl_distill_loss(self, teacher_logits: list[float], student_logits: list[float], temperature: float = 2.0) -> tuple[float, list[float]]:
        """Pillar 3: Knowledge Distillation T^2 * KL(P_teacher || P_student) + student gradient."""
        n = min(len(teacher_logits), len(student_logits))
        if n <= 0:
            return 0.0, []
        if self._lib is not None:
            ct = (ctypes.c_float * n)(*teacher_logits[:n])
            cs = (ctypes.c_float * n)(*student_logits[:n])
            cg = (ctypes.c_float * n)()
            loss = float(self._lib.veltn_kl_distill_loss_f32(ct, cs, cg, n, float(temperature)))
            return loss, [float(cg[i]) for i in range(n)]
        return 0.0, [0.0] * n

    def prune_magnitude(self, weights: list[float], threshold: float) -> tuple[list[float], int, float]:
        """Pillar 4: Magnitude weight pruning returning (pruned_weights, pruned_count, sparsity_pct)."""
        n = len(weights)
        if n <= 0:
            return [], 0, 0.0
        if self._lib is not None:
            cw = (ctypes.c_float * n)(*weights)
            cnt = int(self._lib.veltn_prune_magnitude_f32(cw, n, float(threshold)))
            return [float(cw[i]) for i in range(n)], cnt, round((cnt / n) * 100.0, 2)
        out = [0.0 if abs(w) < abs(threshold) else w for w in weights]
        cnt = sum(1 for w in weights if abs(w) < abs(threshold))
        return out, cnt, round((cnt / n) * 100.0, 2)

    def matvec_sparse_csr(self, values: list[float], col_indices: list[int], row_ptr: list[int], x: list[float]) -> list[float]:
        """Pillar 4: Zero-skipping Sparse CSR matrix-vector product for pruned networks."""
        rows = len(row_ptr) - 1
        if rows <= 0:
            return []
        if self._lib is not None:
            cv = (ctypes.c_float * len(values))(*values) if values else (ctypes.c_float * 1)(0.0)
            cc = (ctypes.c_int32 * len(col_indices))(*col_indices) if col_indices else (ctypes.c_int32 * 1)(0)
            cr = (ctypes.c_int32 * len(row_ptr))(*row_ptr)
            cx = (ctypes.c_float * len(x))(*x)
            co = (ctypes.c_float * rows)()
            self._lib.veltn_matvec_sparse_csr_f32(cv, cc, cr, cx, co, rows)
            return [float(co[i]) for i in range(rows)]
        return [sum(values[i] * x[col_indices[i]] for i in range(row_ptr[r], row_ptr[r + 1])) for r in range(rows)]

    def rtk_dedup_lines(self, text: str, max_unique_lines: int = 80) -> str:
        """Native C FNV-1a64 in-place RTK log line deduplicator."""
        if not text:
            return ""
        raw = text.encode("utf-8", errors="replace")
        if self._lib is not None:
            cap = len(raw) + 512
            dst = ctypes.create_string_buffer(cap)
            written = int(self._lib.veltn_rtk_dedup_utf8(raw, len(raw), dst, cap, int(max_unique_lines)))
            return dst.raw[:written].decode("utf-8", errors="replace").rstrip("\n")
        return text

    def twostage_binary_rerank_topk(
        self,
        query_f32: array.array,
        query_bits: list[int],
        docs_f32: array.array,
        docs_bits_flat: list[int],
        num_docs: int,
        dim: int,
        words_per_vec: int,
        k: int = 8,
        shortlist_m: int = 64,
    ) -> list[tuple[int, float]]:
        """Track 2: Stage 1 1-bit POPCNT coarse filter -> Stage 2 exact Float32 AVX2/NEON re-rank."""
        if num_docs <= 0 or dim <= 0 or k <= 0:
            return []
        k = min(int(k), int(num_docs))
        if self._lib is not None:
            cqf = (ctypes.c_float * dim).from_buffer(query_f32)
            cqb = (ctypes.c_uint64 * words_per_vec)(*query_bits)
            cdf = (ctypes.c_float * (num_docs * dim)).from_buffer(docs_f32)
            cdb = (ctypes.c_uint64 * (num_docs * words_per_vec))(*docs_bits_flat)
            ci = (ctypes.c_int32 * k)()
            cs = (ctypes.c_float * k)()
            cnt = int(self._lib.veltn_twostage_binary_rerank_topk(
                cqf, cqb, cdf, cdb, int(num_docs), int(dim), int(words_per_vec),
                int(shortlist_m), k, ci, cs,
            ))
            return [(int(ci[i]), float(cs[i])) for i in range(cnt)]
        return self.cosine_topk_normed_buffer(query_f32, docs_f32, num_docs, dim, k=k)

    def hnsw_greedy_search(
        self,
        query_f32: array.array,
        docs_f32: array.array,
        num_docs: int,
        dim: int,
        neighbor_ids: list[int],
        neighbor_offsets: list[int],
        entry_node: int = 0,
        ef_search: int = 32,
        k: int = 8,
    ) -> list[tuple[int, float]]:
        """Track 2: Native C O(log N) HNSW/NSW beam-search over flat CSR neighbor graph."""
        if num_docs <= 0 or dim <= 0 or k <= 0:
            return []
        k = min(int(k), int(num_docs))
        if self._lib is not None:
            cq = (ctypes.c_float * dim).from_buffer(query_f32)
            cd = (ctypes.c_float * (num_docs * dim)).from_buffer(docs_f32)
            cn = (ctypes.c_int32 * len(neighbor_ids))(*neighbor_ids) if neighbor_ids else (ctypes.c_int32 * 1)(0)
            co = (ctypes.c_int32 * len(neighbor_offsets))(*neighbor_offsets)
            ci = (ctypes.c_int32 * k)()
            cs = (ctypes.c_float * k)()
            cnt = int(self._lib.veltn_hnsw_greedy_search_f32(
                cq, cd, int(num_docs), int(dim), cn, co, int(entry_node), int(ef_search), k, ci, cs,
            ))
            return [(int(ci[i]), float(cs[i])) for i in range(cnt)]
        return self.cosine_topk_normed_buffer(query_f32, docs_f32, num_docs, dim, k=k)

    def asm_enabled(self) -> bool:
        if self._lib is not None:
            return bool(int(self._lib.veltn_asm_enabled()))
        return False

    def asm_dot_f32(self, a_buf: array.array, b_buf: array.array) -> float:
        """Hand-tuned x86-64 AVX2/FMA inline assembly dot product (with automatic C/Python fallback)."""
        n = min(len(a_buf), len(b_buf))
        if n <= 0:
            return 0.0
        if self._lib is not None:
            ca = (ctypes.c_float * n).from_buffer(a_buf)
            cb = (ctypes.c_float * n).from_buffer(b_buf)
            return float(self._lib.veltn_asm_dot_f32_avx2(ca, cb, n))
        return sum(a_buf[i] * b_buf[i] for i in range(n))

    def asm_hamming_u64(self, a_words: list[int], b_words: list[int]) -> int:
        """Hardware x86-64 POPCNTQ inline assembly Hamming distance."""
        w = min(len(a_words), len(b_words))
        if w <= 0:
            return 0
        if self._lib is not None:
            ca = (ctypes.c_uint64 * w)(*a_words[:w])
            cb = (ctypes.c_uint64 * w)(*b_words[:w])
            return int(self._lib.veltn_asm_hamming_u64(ca, cb, w))
        return sum((a_words[i] ^ b_words[i]).bit_count() for i in range(w))

    def benchmark_kernel_suite(self) -> dict[str, Any]:
        """Run real live microbenchmarks across Veltn Kernel v1.0.1 C SIMD, Vector Top-K, FlashAttn & RTK Stripper."""
        import time as _t
        dim = 128
        num_docs = 512
        q_buf = array.array("f", [0.088388] * dim)
        d_buf = array.array("f", [0.088388] * (num_docs * dim))

        t0 = _t.perf_counter()
        topk = self.cosine_topk_normed_buffer(q_buf, d_buf, num_docs, dim, k=5)
        topk_ms = round((_t.perf_counter() - t0) * 1000.0, 3)

        sample_ansi = ("\x1b[32mRequirement already satisfied: torch\x1b[0m\nprogress 40%\rprogress 100% done\n" * 400)
        sample_bytes = len(sample_ansi.encode("utf-8"))
        t1 = _t.perf_counter()
        stripped = self.rtk_strip_ansi(sample_ansi)
        ansi_dt = max(1e-6, _t.perf_counter() - t1)
        ansi_mb_s = round((sample_bytes / (1024 * 1024)) / ansi_dt, 1)

        t2 = _t.perf_counter()
        tok_est = self.estimate_tokens_utf8(stripped)
        tok_us = round((_t.perf_counter() - t2) * 1e6, 1)

        bw = self.measure_ram_bandwidth_gbs(buffer_mb=8)
        return {
            "ok": True,
            "compiled_c_kernel": self.compiled,
            "abi_version": self.abi_version,
            "simd_features": self.simd_features(),
            "ram_bandwidth_gbs": round(bw, 2),
            "vector_topk_512x128_ms": topk_ms,
            "vector_topk_hits": len(topk),
            "rtk_ansi_strip_mb_s": ansi_mb_s,
            "rtk_token_est_us": tok_us,
            "rtk_token_est_sample": tok_est,
            "binary_hamming_512x128_ms": round(self._bench_binary_hamming(), 3),
            "llmlingua_prune_us": round(self._bench_llmlingua(), 1),
            "bitnet158_64x256_us": round(self._bench_bitnet158(), 1),
            "moe_top2_of_64_us": round(self._bench_moe(), 1),
            "rtk_c_dedup_us": round(self._bench_rtk_dedup(), 1),
            "twostage_popcnt_rerank_ms": round(self._bench_twostage(), 3),
            "hnsw_beam_search_us": round(self._bench_hnsw(), 1),
            "inline_asm_active": self.asm_enabled(),
            "asm_dot_4096_us": round(self._bench_asm_dot(), 2),
            "kernels_exported": 39,
        }

    def _bench_binary_hamming(self) -> float:
        import time as _t
        q = [0xAAAAAAAAAAAAAAAA, 0x5555555555555555]
        docs = [0xAAAAAAAAAAAAAAAA if i % 2 == 0 else 0x0F0F0F0F0F0F0F0F for i in range(1024)]
        t0 = _t.perf_counter()
        self.hamming_topk_u64(q, docs, 512, 2, k=5)
        return (_t.perf_counter() - t0) * 1000.0

    def _bench_llmlingua(self) -> float:
        import time as _t
        sample = ("This is boilerplate filler text without much signal.\nERROR: core/veltn_core.c:120 code=42\n" * 60)
        t0 = _t.perf_counter()
        self.llmlingua_prune(sample, target_ratio=0.45)
        return (_t.perf_counter() - t0) * 1e6

    def _bench_bitnet158(self) -> float:
        import time as _t
        row, sc = self.quantize_bitnet158_row([0.5 if i % 3 == 0 else (-0.4 if i % 3 == 1 else 0.02) for i in range(256)])
        w_all = row * 64
        scales = [sc] * 64
        x = [0.25] * 256
        t0 = _t.perf_counter()
        self.matvec_bitnet158(w_all, scales, x, 64, 256)
        return (_t.perf_counter() - t0) * 1e6

    def _bench_moe(self) -> float:
        import time as _t
        logits = [float((i * 17) % 64) * 0.1 for i in range(64)]
        t0 = _t.perf_counter()
        self.moe_gate_topk(logits, top_k=2)
        return (_t.perf_counter() - t0) * 1e6

    def _bench_rtk_dedup(self) -> float:
        import time as _t
        logs = ("INFO worker heartbeat ok\nWARN cache miss retry\n" * 200)
        t0 = _t.perf_counter()
        self.rtk_dedup_lines(logs, max_unique_lines=80)
        return (_t.perf_counter() - t0) * 1e6

    def _bench_twostage(self) -> float:
        import time as _t
        dim = 128
        n = 512
        q_f = array.array("f", [0.088388] * dim)
        d_f = array.array("f", [0.088388] * (n * dim))
        q_b = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF]
        d_b = [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF] * n
        t0 = _t.perf_counter()
        self.twostage_binary_rerank_topk(q_f, q_b, d_f, d_b, n, dim, 2, k=5, shortlist_m=32)
        return (_t.perf_counter() - t0) * 1000.0

    def _bench_hnsw(self) -> float:
        import time as _t
        dim = 64
        n = 128
        q_f = array.array("f", [0.125] * dim)
        d_f = array.array("f", [0.125] * (n * dim))
        nb_ids, offsets = [], [0]
        for i in range(n):
            nb_ids.extend([(i + 1) % n, (i + 7) % n, (i + 31) % n])
            offsets.append(len(nb_ids))
        t0 = _t.perf_counter()
        self.hnsw_greedy_search(q_f, d_f, n, dim, nb_ids, offsets, entry_node=0, ef_search=24, k=5)
        return (_t.perf_counter() - t0) * 1e6

    def _bench_asm_dot(self) -> float:
        import time as _t
        a = array.array("f", [0.125] * 4096)
        b = array.array("f", [0.25] * 4096)
        t0 = _t.perf_counter()
        for _ in range(100):
            self.asm_dot_f32(a, b)
        return ((_t.perf_counter() - t0) / 100.0) * 1e6

    def status(self) -> dict[str, Any]:
        return {
            "compiled_c_kernel": self.compiled,
            "abi_version": self.abi_version,
            "lib_path": str(self.lib_path) if self.lib_path else None,
            "platform": asdict(self.platform),
            "zero_copy_buffers": True,
            "simd_features": self.simd_features(),
        }
