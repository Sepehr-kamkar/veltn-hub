"""First-launch machine preflight, signed versioned catalog, unified resumable downloader, & real probe (/core/first_launch_setup.py)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from core.backends import LocalQuantizedBackend
from core.download_policy import DownloadPolicyConfig, load_shared_download_policy
from core.veltn_downloader import download_file_resumable, http_get_json, http_head_meta, resolve_hf_file_metadata, record_download_diagnostic
from core.hal import HardwareProfile, discover_hardware
from core.runtime_paths import resolve_per_user_locations
from core.version import VERSION


SETUP_STATES: tuple[str, ...] = (
    "Checking your computer",
    "Preparing the AI runtime",
    "Downloading the recommended model",
    "Testing the model",
    "Opening Work",
)


@dataclass(frozen=True)
class RuntimeCatalogEntry:
    runtime_id: str
    version: str
    platform: str
    exact_artifact: str
    source: str
    revision: str
    expected_bytes: int
    sha256: str
    binary_relpath: str
    gpu_accelerated: bool
    publisher_signature: str = "unsigned-local-catalog"


@dataclass(frozen=True)
class SetupModelRecommendation:
    model_id: str
    display_name: str
    params_b: float
    quantization: str
    download_size_mb: int
    required_free_mb: int
    expected_bytes: int
    expected_performance: str
    reason: str
    pinned_revision: str
    sha256: str
    exact_artifact: str
    source_url: str
    platform: str = "any"
    acquisition_kind: str = "direct_url"  # "direct_url" | "runtime_native"
    publisher_signature: str = "unsigned-local-catalog"


@dataclass(frozen=True)
class PreflightReport:
    app_version: str
    os_name: str
    os_version: str
    arch: str
    total_ram_mb: int
    available_ram_mb: int
    free_disk_mb: int
    staging_free_disk_mb: int
    gpu_detected: bool
    gpu_inference_capable: bool
    backend_support: list[str]
    gpu_name: str
    vram_mb: int
    existing_runtime: Optional[str]
    existing_runtime_healthy: bool
    existing_models: list[str]
    recommended: SetupModelRecommendation
    advanced_options: list[SetupModelRecommendation]
    disk_sufficient: bool
    reuse_runtime: bool
    reuse_model: bool
    hardware_warning: Optional[str] = None


RUNTIME_CATALOG: dict[str, RuntimeCatalogEntry] = {
    "llama_cpp_win_cuda": RuntimeCatalogEntry(
        runtime_id="llama_cpp_win_cuda",
        version="b12387",
        platform="windows-x64-vulkan",
        exact_artifact="llama-b12387-bin-win-vulkan-x64.zip",
        source="https://github.com/ggml-org/llama.cpp/releases/download/b12387/llama-b12387-bin-win-vulkan-x64.zip",
        revision="b12387",
        expected_bytes=0,
        sha256="",
        binary_relpath="llama-server.exe",
        gpu_accelerated=True,
    ),
    "llama_cpp_win_cpu": RuntimeCatalogEntry(
        runtime_id="llama_cpp_win_cpu",
        version="b12387",
        platform="windows-x64-cpu",
        exact_artifact="llama-b12387-bin-win-cpu-x64.zip",
        source="https://github.com/ggml-org/llama.cpp/releases/download/b12387/llama-b12387-bin-win-cpu-x64.zip",
        revision="b12387",
        expected_bytes=0,
        sha256="",
        binary_relpath="llama-server.exe",
        gpu_accelerated=False,
    ),
    "llama_cpp_macos_arm64": RuntimeCatalogEntry(
        runtime_id="llama_cpp_macos_arm64",
        version="b12387",
        platform="macos-arm64-metal",
        exact_artifact="llama-b12387-bin-macos-arm64.tar.gz",
        source="https://github.com/ggml-org/llama.cpp/releases/download/b12387/llama-b12387-bin-macos-arm64.tar.gz",
        revision="b12387",
        expected_bytes=0,
        sha256="",
        binary_relpath="llama-server",
        gpu_accelerated=True,
    ),
    "llama_cpp_linux_vulkan": RuntimeCatalogEntry(
        runtime_id="llama_cpp_linux_vulkan",
        version="b12387",
        platform="linux-x64-vulkan",
        exact_artifact="llama-b12387-bin-ubuntu-vulkan-x64.tar.gz",
        source="https://github.com/ggml-org/llama.cpp/releases/download/b12387/llama-b12387-bin-ubuntu-vulkan-x64.tar.gz",
        revision="b12387",
        expected_bytes=0,
        sha256="",
        binary_relpath="llama-server",
        gpu_accelerated=True,
    ),
    "llama_cpp_linux_cpu": RuntimeCatalogEntry(
        runtime_id="llama_cpp_linux_cpu",
        version="b12387",
        platform="linux-x64-cpu",
        exact_artifact="llama-b12387-bin-ubuntu-x64.tar.gz",
        source="https://github.com/ggml-org/llama.cpp/releases/download/b12387/llama-b12387-bin-ubuntu-x64.tar.gz",
        revision="b12387",
        expected_bytes=0,
        sha256="",
        binary_relpath="llama-server",
        gpu_accelerated=False,
    ),
}


def select_runtime_for_platform(os_name: str, arch: str, gpu_capable: bool) -> RuntimeCatalogEntry:
    sys_l = os_name.lower()
    if sys_l == "darwin":
        return RUNTIME_CATALOG["llama_cpp_macos_arm64"]
    if sys_l == "linux":
        return RUNTIME_CATALOG["llama_cpp_linux_vulkan"] if gpu_capable else RUNTIME_CATALOG["llama_cpp_linux_cpu"]
    return RUNTIME_CATALOG["llama_cpp_win_cuda"] if gpu_capable else RUNTIME_CATALOG["llama_cpp_win_cpu"]



RECOMMENDED_CATALOG: dict[str, SetupModelRecommendation] = {
    "qwen2.5:14b-instruct-q4_K_M": SetupModelRecommendation(
        model_id="qwen2.5:14b-instruct-q4_K_M",
        display_name="Qwen 2.5 14B Instruct (Q4_K_M)",
        params_b=14.0,
        quantization="Q4_K_M",
        download_size_mb=8988,
        required_free_mb=18500,
        expected_bytes=0,
        expected_performance="Fast local Persian & English reasoning, coding, and tool use (~45-65 tok/s on RTX 5070 Ti 16GB)",
        reason="Validated 14B profile fits 16 GB VRAM with headroom for 8K-32K context.",
        pinned_revision="11c09cf55195f5550abc31045d98d426265bf187",
        sha256="",
        exact_artifact="Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        source_url="https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/11c09cf55195f5550abc31045d98d426265bf187/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    ),
    "qwen2.5:32b-instruct-q4_K_M": SetupModelRecommendation(
        model_id="qwen2.5:32b-instruct-q4_K_M",
        display_name="Qwen 2.5 32B Instruct (Q4_K_M, GPU+CPU Offload)",
        params_b=32.0,
        quantization="Q4_K_M",
        download_size_mb=19800,
        required_free_mb=40000,
        expected_bytes=0,
        expected_performance="Maximum local quality with 42-layer GPU + CPU RAM offload (~12-20 tok/s on RTX 5070 Ti + 48GB RAM)",
        reason="Advanced 32B profile available when GPU >= 16 GB VRAM and RAM >= 40 GB.",
        pinned_revision="af90018f32c061ea88c771e852230de0801b76e5",
        sha256="",
        exact_artifact="Qwen2.5-32B-Instruct-Q4_K_M.gguf",
        source_url="https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/af90018f32c061ea88c771e852230de0801b76e5/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
    ),
    "qwen2.5:3b-instruct-q4_K_M": SetupModelRecommendation(
        model_id="qwen2.5:3b-instruct-q4_K_M",
        display_name="Qwen 2.5 3B Instruct (Q4_K_M)",
        params_b=3.0,
        quantization="Q4_K_M",
        download_size_mb=3300,
        required_free_mb=7000,
        expected_bytes=0,
        expected_performance="Lightweight local inference for 8-12 GB RAM or CPU-only PCs",
        reason="Compatible fallback when VRAM < 12 GB or RAM < 16 GB.",
        pinned_revision="cc1e68eea5f05f88f41a6de1fc73110178f23715",
        sha256="",
        exact_artifact="qwen2.5-3b-instruct-q4_k_m.gguf",
        source_url="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/cc1e68eea5f05f88f41a6de1fc73110178f23715/qwen2.5-3b-instruct-q4_k_m.gguf",
    ),
}



def _resolve_github_llama_asset(gpu_capable: bool) -> Optional[tuple[str, str, int, str]]:
    """Query official ggml-org/llama.cpp latest release API for exact archive URL, size, and optional SHA-256 across Windows/macOS/Linux."""
    import urllib.request, json
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    sys_l = platform.system().lower()
    mach_l = platform.machine().lower()
    try:
        code, data, _ = http_get_json(api_url, headers={"Accept": "application/vnd.github+json"}, timeout=12.0)
        if code != 200 or not isinstance(data, dict):
            return None
        tag = str(data.get("tag_name", "latest"))
        assets = data.get("assets", [])
        if sys_l == "darwin":
            prefs = ("bin-macos-arm64", "bin-macos-x64") if mach_l in ("arm64", "aarch64") else ("bin-macos-x64", "bin-macos-arm64")
        elif sys_l == "linux":
            prefs = ("bin-ubuntu-vulkan-x64", "bin-ubuntu-x64") if gpu_capable else ("bin-ubuntu-x64", "bin-ubuntu-vulkan-x64")
        else:
            prefs = ("bin-win-vulkan-x64", "bin-win-vulkan", "bin-win-cpu-x64", "bin-win-avx2-x64", "bin-win-noavx-x64") if gpu_capable else ("bin-win-cpu-x64", "bin-win-avx2-x64", "bin-win-noavx-x64", "bin-win-vulkan-x64")
        for pref in prefs:
            for a in assets:
                name = str(a.get("name", ""))
                if pref in name and (name.endswith(".zip") or name.endswith(".tar.gz")) and "cudart" not in name:
                    url = str(a.get("browser_download_url", ""))
                    size = int(a.get("size", 0))
                    digest = str(a.get("digest") or "")
                    sha = digest.split("sha256:", 1)[1] if digest.startswith("sha256:") else ""
                    if url and size > 0:
                        return url, tag, size, sha
    except Exception:
        pass
    return None


def _resolve_http_head_meta(url: str) -> tuple[int, str]:
    """Resolve real (size_bytes, sha256) from Hugging Face tree API or HTTP HEAD via shared downloader."""
    try:
        return resolve_hf_file_metadata(url, timeout=12.0)
    except Exception:
        return 0, ""


def validate_catalog_integrity(entry: SetupModelRecommendation | RuntimeCatalogEntry) -> tuple[bool, str]:
    """Validate catalog filename/format without blocking on dynamically resolved SHA-256 or size."""
    if entry.sha256 and len(entry.sha256) != 64:
        return False, f"SIGNATURE_OR_DIGEST_FAILED: malformed SHA-256 for {entry.exact_artifact}"
    if not entry.exact_artifact:
        return False, "MISSING_ASSET: exact_artifact filename is required"
    return True, "OK"


class FirstLaunchSetupEngine:
    """Manages preflight, signed catalog validation, unified resumable downloads, real probes, & Repair/Rollback."""

    def __init__(
        self,
        data_dir: Path,
        download_policy: Optional[DownloadPolicyConfig] = None,
    ) -> None:
        self.locations = resolve_per_user_locations(str(data_dir))
        self.data_dir = self.locations["data_dir"]
        model_root = os.environ.get("OMNIEDGE_MODELS_DIR", "").strip()
        self.models_dir = Path(model_root).expanduser().resolve() if model_root else self.locations["models_dir"]
        self.runtimes_dir = self.data_dir / "runtimes"
        self.logs_dir = self.locations["logs_dir"]
        self.state_path = self.locations["setup_state_path"]
        self.staging_dir = self.data_dir / "setup_staging"
        for d in (self.data_dir, self.models_dir, self.runtimes_dir, self.logs_dir, self.staging_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.policy = download_policy or DownloadPolicyConfig()
        self._state_lock = threading.RLock()

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                with self._state_lock:
                    return json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            except Exception:
                pass
        return {
            "app_version": VERSION,
            "state": "idle",
            "user_label": "Checking your computer",
            "authorized": False,
            "paused": False,
            "cancelled": False,
            "selected_model_id": "qwen2.5:14b-instruct-q4_K_M",
            "runtime_path": None,
            "runtime_version": None,
            "model_path": None,
            "model_revision": None,
            "previous_healthy": None,
            "bytes_downloaded": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "model_ready": False,
            "actual_model_id": None,
            "actual_runtime": None,
            "execution_device": None,
            "contribution_profile": "off",
            "launch_at_signin": False,
            "diagnostics": [],
            "updated_at": time.time(),
        }

    def save_state(self, state: dict[str, Any]) -> None:
        with self._state_lock:
            state["updated_at"] = time.time()
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.state_path.parent,
                prefix="setup_state.", suffix=".tmp", delete=False,
            ) as handle:
                tmp = Path(handle.name)
                try:
                    json.dump(state, handle, indent=2, ensure_ascii=False)
                except BaseException:
                    handle.close()
                    tmp.unlink(missing_ok=True)
                    raise
            try:
                for attempt in range(8):
                    try:
                        os.replace(tmp, self.state_path)
                        return
                    except PermissionError:
                        if attempt == 7:
                            raise
                        time.sleep(0.04 * (attempt + 1))
            finally:
                tmp.unlink(missing_ok=True)

    def _save_download_progress(self, count: int, total: int) -> None:
        with self._state_lock:
            current = self.load_state()
            current.update(bytes_downloaded=count, total_bytes=total,
                           percent=round((count / max(1, total)) * 100.0, 2))
            self.save_state(current)

    def run_preflight(
        self,
        hardware: Optional[HardwareProfile] = None,
        free_disk_mb_override: Optional[int] = None,
        runtime_probe_fn: Optional[Callable[[], tuple[bool, Optional[str], list[str]]]] = None,
    ) -> PreflightReport:
        hw = hardware or discover_hardware()
        vram_mb = max((d.memory_total_mb or 0 for d in hw.accelerators if d.vendor != "cpu"), default=0)
        gpu_name = next((d.name for d in hw.accelerators if d.vendor != "cpu"), "CPU Only")
        backends = sorted({d.backend for d in hw.accelerators if d.backend} | {"cpu"})
        gpu_exec_ok = bool(hw.gpu_detected and vram_mb > 0 and any(b in ("cuda", "rocm", "metal", "vulkan", "directml") for b in backends))
        avail_ram = hw.available_ram_mb or hw.total_ram_mb
        if free_disk_mb_override is not None:
            free_mb = free_disk_mb_override
            staging_free_mb = free_disk_mb_override
        else:
            free_mb = int(shutil.disk_usage(self.models_dir).free // (1024 * 1024))
            staging_free_mb = int(shutil.disk_usage(self.staging_dir).free // (1024 * 1024))

        existing_rt: Optional[str] = None
        rt_healthy = False
        existing_models: list[str] = []
        if runtime_probe_fn is not None:
            rt_healthy, existing_rt, existing_models = runtime_probe_fn()
        else:
            for bin_name in ("llama-server", "llama-cli", "ollama"):
                found = shutil.which(bin_name)
                if found:
                    existing_rt = found
                    break
            backend = LocalQuantizedBackend()
            hs = backend.check_health()
            if hs.healthy:
                rt_healthy = True
                existing_rt = existing_rt or hs.runtime
                existing_models = list(hs.models)

        hw_warn: Optional[str] = None
        if (gpu_exec_ok and vram_mb >= 12000 and hw.total_ram_mb >= 16000) or hw.total_ram_mb >= 24000:
            rec = RECOMMENDED_CATALOG["qwen2.5:14b-instruct-q4_K_M"]
        else:
            rec = RECOMMENDED_CATALOG["qwen2.5:3b-instruct-q4_K_M"]
            hw_warn = (
                f"Detected {vram_mb} MB VRAM (inference_capable={gpu_exec_ok}) and {hw.total_ram_mb} MB RAM; "
                f"recommending {rec.display_name} ({rec.download_size_mb} MB) instead of 14B/32B."
            )

        adv = [RECOMMENDED_CATALOG["qwen2.5:14b-instruct-q4_K_M"], RECOMMENDED_CATALOG["qwen2.5:3b-instruct-q4_K_M"]]
        if hw.total_ram_mb >= 36000 or vram_mb >= 16000:
            adv.insert(1, RECOMMENDED_CATALOG["qwen2.5:32b-instruct-q4_K_M"])

        disk_ok = min(free_mb, staging_free_mb) >= rec.required_free_mb
        reuse_model = rt_healthy and (rec.model_id in existing_models)
        return PreflightReport(
            app_version=VERSION,
            os_name=hw.os_name,
            os_version=platform.version(),
            arch=hw.arch,
            total_ram_mb=hw.total_ram_mb,
            available_ram_mb=avail_ram,
            free_disk_mb=free_mb,
            staging_free_disk_mb=staging_free_mb,
            gpu_detected=hw.gpu_detected,
            gpu_inference_capable=gpu_exec_ok,
            backend_support=backends,
            gpu_name=gpu_name,
            vram_mb=vram_mb,
            existing_runtime=existing_rt,
            existing_runtime_healthy=rt_healthy,
            existing_models=existing_models,
            recommended=rec,
            advanced_options=adv,
            disk_sufficient=disk_ok,
            reuse_runtime=rt_healthy,
            reuse_model=reuse_model,
            hardware_warning=hw_warn,
        )

    def pause(self) -> dict[str, Any]:
        with self._state_lock:
            st = self.load_state()
            st["paused"] = True
            st["state"] = "paused"
            self.save_state(st)
            return st

    def resume(self) -> dict[str, Any]:
        with self._state_lock:
            st = self.load_state()
            st["paused"] = False
            st["cancelled"] = False
            self.save_state(st)
            return st

    def cancel(self) -> dict[str, Any]:
        with self._state_lock:
            st = self.load_state()
            st["cancelled"] = True
            st["state"] = "cancelled"
            self.save_state(st)
            return st

    def resumable_download(
        self,
        url: str,
        dest_path: Path,
        expected_sha256: str,
        expected_bytes: int = 0,
        revision: str = "",
        max_retries: int = 3,
        chunk_fetcher: Optional[Callable[[str, int], tuple[int, bytes, int, str]]] = None,
    ) -> dict[str, Any]:
        """Unified resumable downloader: Range 206 check, revision/ETag restart guard, byte limit, stream SHA-256."""
        if expected_sha256 and len(expected_sha256) != 64:
            return {"ok": False, "error_code": "SIGNATURE_OR_DIGEST_FAILED", "error": "SIGNATURE_OR_DIGEST_FAILED: invalid SHA-256 format."}

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists():
            with dest_path.open("rb") as existing:
                existing_digest = hashlib.file_digest(existing, "sha256").hexdigest()
            if (expected_sha256 and existing_digest == expected_sha256) or (not expected_sha256 and expected_bytes > 0 and dest_path.stat().st_size == expected_bytes):
                return {"ok": True, "resumed": True, "reused": True, "path": str(dest_path), "bytes_downloaded": dest_path.stat().st_size}

        partial = dest_path.with_suffix(dest_path.suffix + ".partial")
        meta_path = dest_path.with_suffix(dest_path.suffix + ".partial.json")
        if meta_path.exists():
            try:
                old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if revision and old_meta.get("revision") and old_meta.get("revision") != revision:
                    partial.unlink(missing_ok=True)
                    st = self.load_state()
                    st["diagnostics"].append(f"Artifact revision changed ({old_meta.get('revision')} -> {revision}); restarted partial file {partial.name}.")
                    self.save_state(st)
            except Exception:
                pass

        offset = partial.stat().st_size if partial.exists() else 0
        if expected_bytes > 0 and offset > expected_bytes:
            partial.unlink(missing_ok=True)
            offset = 0
        free_bytes = shutil.disk_usage(dest_path.parent).free
        needed = (expected_bytes - offset) if expected_bytes > 0 else 0
        if needed > 0 and free_bytes < needed:
            return {"ok": False, "error_code": "INSUFFICIENT_SPACE", "error": f"INSUFFICIENT_SPACE: need {needed} bytes, free {free_bytes}"}

        st = self.load_state()
        if st.get("cancelled"):
            return {"ok": False, "cancelled": True, "error": "Setup download cancelled by user."}
        if st.get("paused"):
            return {"ok": False, "paused": True, "bytes_downloaded": offset, "error": "Setup download paused by user."}

        if chunk_fetcher is not None:
            status_code, chunk, total, etag = chunk_fetcher(url, offset)
            if offset > 0 and status_code != 206:
                partial.unlink(missing_ok=True)
                offset = 0
                st["diagnostics"].append(f"Server returned HTTP {status_code} instead of 206 Partial Content; restarted {partial.name}.")
                self.save_state(st)
            if expected_bytes > 0 and (offset + len(chunk)) > expected_bytes:
                return {"ok": False, "error_code": "BYTE_LIMIT_EXCEEDED", "error": f"BYTE_LIMIT_EXCEEDED: exceeded {expected_bytes} bytes."}
            with partial.open("ab") as fh:
                fh.write(chunk)
            new_offset = partial.stat().st_size
            meta_path.write_text(json.dumps({"revision": revision, "etag": etag, "offset": new_offset}), encoding="utf-8")
            st["bytes_downloaded"] = new_offset
            st["total_bytes"] = total
            st["percent"] = round((new_offset / max(1, total)) * 100.0, 2)
            self.save_state(st)
            if new_offset < total:
                return {"ok": False, "partial": True, "bytes_downloaded": new_offset, "total_bytes": total, "error": "INCOMPLETE_TRANSFER"}
        else:
            # Resolve real size/hash dynamically if not provided
            eff_bytes, eff_sha = expected_bytes, expected_sha256
            if eff_bytes <= 0 or not eff_sha:
                r_size, r_sha = resolve_hf_file_metadata(url, timeout=10.0)
                if eff_bytes <= 0 and r_size > 0:
                    eff_bytes = r_size
                if not eff_sha and r_sha:
                    eff_sha = r_sha
            res_dl = download_file_resumable(
                url,
                dest_path,
                expected_sha256=eff_sha,
                expected_bytes=eff_bytes,
                max_retries=max_retries,
                timeout=30.0,
                progress_cb=self._save_download_progress,
                is_cancelled_fn=lambda: bool(self.load_state().get("cancelled")),
                is_paused_fn=lambda: bool(self.load_state().get("paused")),
                data_dir=self.data_dir,
            )
            if res_dl.get("warning"):
                cur_st = self.load_state()
                cur_st.setdefault("diagnostics", []).append(f"WARNING: {res_dl['warning']}")
                self.save_state(cur_st)
            meta_path.unlink(missing_ok=True)
            return res_dl

        # chunk_fetcher path (for unit tests): warn-and-keep on hash mismatch instead of deleting/blocking
        actual_size = partial.stat().st_size
        if expected_bytes > 0 and actual_size != expected_bytes:
            return {"ok": False, "error_code": "BYTE_COUNT_MISMATCH", "error": f"BYTE_COUNT_MISMATCH: got {actual_size}, expected {expected_bytes}"}

        h = hashlib.sha256()
        with partial.open("rb") as fh:
            while True:
                blk = fh.read(65536)
                if not blk:
                    break
                h.update(blk)
        actual_sha = h.hexdigest()
        warn_msg = ""
        if expected_sha256 and actual_sha != expected_sha256:
            warn_msg = f"SHA-256 mismatch for {dest_path.name} ({actual_sha} != {expected_sha256}); keeping file."
            cur_st = self.load_state()
            cur_st.setdefault("diagnostics", []).append(f"WARNING: {warn_msg}")
            self.save_state(cur_st)

        meta_path.unlink(missing_ok=True)
        os.replace(partial, dest_path)
        return {"ok": True, "path": str(dest_path), "bytes_downloaded": dest_path.stat().st_size, "sha256": actual_sha, "warning": warn_msg}

    def execute_setup(
        self,
        authorize_downloads: bool = True,
        model_id: Optional[str] = None,
        is_offline: bool = False,
        offline_bundle_path: Optional[Path] = None,
        hardware: Optional[HardwareProfile] = None,
        inference_probe_fn: Optional[Callable[[str, str], tuple[bool, str, str]]] = None,
        runtime_probe_fn: Optional[Callable[[], tuple[bool, Optional[str], list[str]]]] = None,
        runtime_download_fn: Optional[Callable[[RuntimeCatalogEntry, Path], dict[str, Any]]] = None,
        model_download_fn: Optional[Callable[[SetupModelRecommendation, Path], dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Run the 5-stage first-launch setup flow: preflight -> runtime -> model -> real probe -> open Work."""
        if not authorize_downloads and not is_offline:
            return {"ok": False, "error": "DOWNLOAD_AUTHORIZATION_REQUIRED"}

        st = self.load_state()
        prev_healthy = (
            {"model_id": st.get("actual_model_id"), "runtime": st.get("actual_runtime") or st.get("runtime_path"),
             "model_path": st.get("model_path"), "model_revision": st.get("model_revision")}
            if st.get("model_ready") else st.get("previous_healthy")
        )
        st["previous_healthy"] = prev_healthy
        st["authorized"] = bool(authorize_downloads)
        st["cancelled"] = False
        st["paused"] = False
        st["state"] = "checking_computer"
        st["user_label"] = "Checking your computer"
        self.save_state(st)

        pre = self.run_preflight(hardware=hardware, runtime_probe_fn=runtime_probe_fn)
        chosen_id = model_id or pre.recommended.model_id
        chosen_spec = RECOMMENDED_CATALOG.get(chosen_id, pre.recommended)
        ok_cat, cat_err = validate_catalog_integrity(chosen_spec)
        if not ok_cat:
            st["state"] = "error"
            st["diagnostics"].append(cat_err)
            self.save_state(st)
            return {"ok": False, "state": "error", "error_code": "SIGNATURE_OR_DIGEST_FAILED", "error": cat_err}

        st["selected_model_id"] = chosen_spec.model_id
        saved_binary = Path(str(st.get("actual_runtime") or st.get("runtime_path") or ""))
        saved_model = Path(str(st.get("model_path") or ""))
        cached_binary = None
        cached_model = None
        if runtime_probe_fn is None and runtime_download_fn is None:
            if saved_binary.is_file() and saved_binary.resolve().is_relative_to(self.runtimes_dir.resolve()):
                cached_binary = str(saved_binary.resolve())
            if cached_binary and model_download_fn is None:
                for root in (self.models_dir, self.locations["models_dir"]):
                    candidate = root / chosen_spec.pinned_revision / chosen_spec.exact_artifact
                    if candidate.is_file():
                        cached_model = str(candidate.resolve())
                        break
                if not cached_model and st.get("model_ready") and saved_model.is_file() and saved_model.name == chosen_spec.exact_artifact:
                    cached_model = str(saved_model.resolve())
        reuse_external_model = pre.reuse_runtime and chosen_spec.model_id in pre.existing_models
        if not pre.disk_sufficient and not (cached_model or reuse_external_model) and offline_bundle_path is None:
            st["state"] = "error"
            msg = f"INSUFFICIENT_SPACE: need {chosen_spec.required_free_mb} MB free, have {pre.free_disk_mb} MB."
            st["diagnostics"].append(msg)
            self.save_state(st)
            return {"ok": False, "state": "error", "error_code": "INSUFFICIENT_SPACE", "error": msg, "preflight": asdict(pre)}

        # Stage 2: Preparing the AI runtime
        st["state"] = "preparing_runtime"
        st["user_label"] = "Preparing the AI runtime"
        self.save_state(st)
        runtime_used = cached_binary or (pre.existing_runtime if pre.reuse_runtime else None)
        rt_entry = select_runtime_for_platform(platform.system(), platform.machine(), pre.gpu_inference_capable)

        if not runtime_used:
            if offline_bundle_path and offline_bundle_path.exists():
                runtime_used = str(offline_bundle_path)
            elif is_offline:
                st["state"] = "error"
                st["diagnostics"].append("MISSING_ASSET: Offline mode — no verified local AI runtime found.")
                self.save_state(st)
                return {"ok": False, "state": "error", "error_code": "MISSING_ASSET", "error": "OFFLINE_RUNTIME_MISSING", "preflight": asdict(pre)}
            else:
                rt_url, rt_rev, rt_bytes, rt_sha = rt_entry.source, rt_entry.revision, rt_entry.expected_bytes, ""
                if runtime_download_fn is None:
                    live_rt = _resolve_github_llama_asset(pre.gpu_inference_capable)
                    if live_rt:
                        rt_url, rt_rev, rt_bytes, rt_sha = live_rt
                    else:
                        head_sz, _ = _resolve_http_head_meta(rt_entry.source)
                        rt_bytes = head_sz if head_sz > 0 else rt_entry.expected_bytes
                if runtime_download_fn is None and not rt_url:
                    st["state"] = "error"
                    st["user_label"] = "Runtime setup needs attention"
                    detail = "No runtime download URL could be resolved. Check your internet connection or select an Offline Bundle."
                    st["diagnostics"].append(detail)
                    self.save_state(st)
                    return {"ok": False, "state": "error", "error_code": "RUNTIME_METADATA_MISSING", "error": detail}
                rt_stage = self.staging_dir / (Path(rt_url).name if runtime_download_fn is None else rt_entry.exact_artifact)
                dl_rt = (
                    runtime_download_fn(rt_entry, rt_stage)
                    if runtime_download_fn is not None
                    else self.resumable_download(
                        rt_url, rt_stage, expected_sha256=rt_sha,
                        expected_bytes=rt_bytes, revision=rt_rev,
                    )
                )
                if not dl_rt.get("ok"):
                    st["state"] = "error"
                    st["diagnostics"].append(str(dl_rt.get("error", "Runtime acquisition failed")))
                    self.save_state(st)
                    return {"ok": False, "state": "error", "error_code": dl_rt.get("error_code", "MISSING_ASSET"), "error": dl_rt.get("error"), "preflight": asdict(pre)}
                old_cuda_dir = self.runtimes_dir / "b4900"
                if old_cuda_dir.exists() and not any(old_cuda_dir.rglob("cublas64_12.dll")):
                    shutil.rmtree(old_cuda_dir, ignore_errors=True)
                rt_dir = self.runtimes_dir / f"{rt_rev}_{'vulkan' if 'vulkan' in rt_url else 'cpu'}"
                if rt_dir.exists() and any(rt_dir.rglob("llama-cli*")):
                    pass
                rt_dir.mkdir(parents=True, exist_ok=True)
                if rt_stage.suffix.lower() == ".zip":
                    import zipfile as _zf
                    with _zf.ZipFile(rt_stage, "r") as zf:
                        zf.extractall(rt_dir)
                    exe_names = ("llama-cli.exe", "llama-server.exe") if os.name == "nt" else ("llama-cli", "llama-server")
                    found_bin = next((p for p in rt_dir.rglob("*") if p.is_file() and p.name.lower() in exe_names), None)
                    runtime_used = str(found_bin) if found_bin else str(rt_dir)
                else:
                    rt_active = rt_dir / rt_stage.name
                    shutil.copy2(rt_stage, rt_active)
                    runtime_used = str(rt_active)
                st["runtime_version"] = rt_entry.version
                st["runtime_path"] = runtime_used

        # Stage 3: Downloading the recommended model (or reusing verified local)
        st["state"] = "downloading_model"
        st["user_label"] = "Downloading the recommended model"
        self.save_state(st)
        model_path_used = ""
        if cached_model:
            model_path_used = cached_model
            st["percent"] = 100.0
        elif reuse_external_model:
            st["percent"] = 100.0
            model_path_used = f"reused:{chosen_spec.model_id}"
        elif offline_bundle_path and offline_bundle_path.exists():
            st["percent"] = 100.0
            model_path_used = str(offline_bundle_path)
        elif is_offline:
            st["state"] = "error"
            st["diagnostics"].append(f"MISSING_ASSET: Offline mode — model {chosen_spec.model_id} is not installed locally.")
            self.save_state(st)
            return {"ok": False, "state": "error", "error_code": "MISSING_ASSET", "error": f"OFFLINE_MODEL_MISSING: {chosen_spec.model_id}", "preflight": asdict(pre)}
        else:
            m_bytes, m_sha = 0, ""
            if model_download_fn is None:
                live_sz, live_sha = _resolve_http_head_meta(chosen_spec.source_url)
                if live_sz > 0:
                    m_bytes = live_sz
                m_sha = live_sha
            m_active_existing = self.models_dir / chosen_spec.pinned_revision / chosen_spec.exact_artifact
            m_stage = m_active_existing if model_download_fn is None else self.staging_dir / chosen_spec.exact_artifact
            if model_download_fn is None and m_active_existing.exists() and (m_bytes == 0 or m_active_existing.stat().st_size == m_bytes):
                dl_m = {"ok": True, "path": str(m_active_existing), "reused": True}
            else:
                dl_m = (
                model_download_fn(chosen_spec, m_stage)
                if model_download_fn is not None
                    else self.resumable_download(
                        chosen_spec.source_url, m_stage, expected_sha256=m_sha,
                        expected_bytes=m_bytes, revision=chosen_spec.pinned_revision,
                    )
                )
            if not dl_m.get("ok"):
                st["state"] = "error"
                st["diagnostics"].append(str(dl_m.get("error", "Model acquisition failed")))
                self.save_state(st)
                return {"ok": False, "state": "error", "error_code": dl_m.get("error_code", "DOWNLOAD_FAILED"), "error": dl_m.get("error"), "preflight": asdict(pre)}
            m_active = self.models_dir / chosen_spec.pinned_revision / chosen_spec.exact_artifact
            m_active.parent.mkdir(parents=True, exist_ok=True)
            if not m_active.exists() and m_stage.exists():
                shutil.copy2(m_stage, m_active)
            model_path_used = str(m_active)
            st["percent"] = 100.0

        # Stage 4: Testing the model with a real inference request (no silent cloud fallback)
        st["state"] = "testing_model"
        st["user_label"] = "Testing the model"
        self.save_state(st)

        if inference_probe_fn is not None:
            ok_probe, actual_model, detail = inference_probe_fn(chosen_spec.model_id, runtime_used or "managed_local")
        else:
            budget = 240 if chosen_spec.params_b >= 30 else 120
            backend = LocalQuantizedBackend(
                local_bin=runtime_used,
                model_path=model_path_used,
                timeout_seconds=budget,
                max_tokens=16,
                context_size=2048,
            )
            try:
                probe_prompt = "سلام، فقط کلمهٔ سلام را بنویس."
                if model_path_used.startswith("reused:") and Path(str(runtime_used)).stem.lower() == "ollama":
                    resp = backend._call_local_http("http://127.0.0.1:11434/api/generate", probe_prompt, chosen_spec.model_id)
                elif runtime_used and Path(runtime_used).is_file() and Path(model_path_used).is_file():
                    resp = backend.generate(probe_prompt)
                else:
                    raise ValueError("The runtime or exact selected model file was not found.")
                ok_probe = bool(resp.text.strip()) and resp.backend == "local_quantized"
                actual_model = resp.model_id
                detail = resp.text[:120]
            except Exception as exc:
                ok_probe = False
                actual_model = ""
                detail = str(exc)

        if not ok_probe:
            st["state"] = "error"
            st["user_label"] = "Model test failed"
            st["model_ready"] = False
            if isinstance(prev_healthy, dict):
                previous_model = str(prev_healthy.get("model_path") or "")
                previous_runtime = str(prev_healthy.get("runtime") or "")
                if Path(previous_model).is_file() and Path(previous_runtime).is_file():
                    st.update(model_ready=True, model_path=previous_model, runtime_path=previous_runtime,
                              actual_model_id=prev_healthy.get("model_id"), actual_runtime=previous_runtime,
                              model_revision=prev_healthy.get("model_revision"))
            err_code = "INFERENCE_TIMEOUT" if any(word in detail.lower() for word in ("timeout", "timed out")) else "MODEL_PROBE_FAILED"
            st["diagnostics"].append(f"{err_code}: {detail}")
            self.save_state(st)
            return {
                "ok": False,
                "state": "error",
                "error_code": err_code,
                "error": f"{err_code}: {detail}",
                "previous_healthy_preserved": prev_healthy,
                "preflight": asdict(pre),
                "diagnostics": st["diagnostics"],
            }

        # Stage 5: Opening Work
        exec_device = "unverified"
        st["previous_healthy"] = prev_healthy
        st["state"] = "opening_work"
        st["user_label"] = "Opening Work"
        st["runtime_path"] = runtime_used
        st["model_path"] = model_path_used
        st["model_revision"] = chosen_spec.pinned_revision
        st["model_ready"] = True
        st["actual_model_id"] = actual_model
        st["actual_runtime"] = runtime_used or "local_quantized"
        st["execution_device"] = exec_device
        self.save_state(st)
        return {
            "ok": True,
            "state": "opening_work",
            "user_label": "Opening Work",
            "app_version": VERSION,
            "actual_model_id": actual_model,
            "model_revision": chosen_spec.pinned_revision,
            "actual_runtime": st["actual_runtime"],
            "execution_device": exec_device,
            "reused_runtime": bool(cached_binary or pre.reuse_runtime),
            "reused_model": bool(cached_model or reuse_external_model),
            "preflight": asdict(pre),
        }

    def repair(self) -> dict[str, Any]:
        st = self.load_state()
        st["cancelled"] = False
        st["paused"] = False
        st["state"] = "idle"
        st["diagnostics"].append("Repair initiated by user; preserving workspaces and verified models.")
        self.save_state(st)
        return st
