"""Model readiness states, probe cache invalidation, & resumable verified downloads (/core/model_manager.py)."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from core.download_policy import DownloadPolicyConfig, bounded_resumable_download
from core.hal import HardwareProfile
from core.model_registry import ModelRegistry


STATE_APP_READY = "app_ready"
STATE_MODEL_DOWNLOADING = "model_downloading"
STATE_MODEL_READY = "model_ready"
STATE_RUNTIME_UNAVAILABLE = "runtime_unavailable"


@dataclass
class DownloadProgress:
    model_id: str
    downloaded_bytes: int
    total_bytes: int
    sha256_expected: str
    completed: bool = False
    verified: bool = False


class ModelReadinessManager:
    """Manages probe caching, pre-download checks, resumable downloads, and readiness states."""

    def __init__(self, data_dir: Path, registry: ModelRegistry) -> None:
        self._data_dir = data_dir
        self._registry = registry
        self._probe_cache_path = data_dir / "probe_cache.json"
        self._dl_state_path = data_dir / "model_downloads.json"

    def get_readiness(self, runtime_healthy: bool, active_model: str) -> dict[str, Any]:
        downloads = self._load_downloads()
        dl = downloads.get(active_model)
        if dl and not dl.get("completed"):
            state = STATE_MODEL_DOWNLOADING
        elif runtime_healthy:
            state = STATE_MODEL_READY
        else:
            state = STATE_APP_READY
        return {
            "state": state,
            "runtime_healthy": runtime_healthy,
            "active_model": active_model,
            "downloads": downloads,
        }

    def plan_download(self, model_id: str, hardware: HardwareProfile) -> dict[str, Any]:
        spec = self._registry.get(model_id)
        if spec is None:
            raise KeyError(f"Unknown model '{model_id}'.")
        vram_mb = max((d.memory_total_mb or 0 for d in hardware.accelerators if d.vendor != 'cpu'), default=0)
        est = self._registry.estimate_runtime_memory_mb(spec, vram_mb=vram_mb, system_ram_mb=hardware.available_ram_mb or 4096)
        est_download_mb = max(800, int(spec.params_b * 620))
        fits_disk = hardware.disk_free_mb == 0 or hardware.disk_free_mb >= (est_download_mb + 1024)
        return {
            "model_id": model_id,
            "download_size_mb": est_download_mb,
            "disk_free_mb": hardware.disk_free_mb,
            "fits_disk": fits_disk,
            "expected_backend": spec.runtime,
            "memory_estimate": asdict(est),
        }

    def record_download_chunk(
        self,
        model_id: str,
        chunk_bytes: int,
        total_bytes: int,
        sha256_expected: str = "",
        actual_sha256: str = "",
    ) -> DownloadProgress:
        downloads = self._load_downloads()
        prev = downloads.get(model_id, {"downloaded_bytes": 0})
        new_bytes = min(total_bytes, int(prev.get("downloaded_bytes", 0)) + chunk_bytes)
        completed = new_bytes >= total_bytes
        verified = completed and (not sha256_expected or sha256_expected == actual_sha256)
        prog = DownloadProgress(
            model_id=model_id,
            downloaded_bytes=new_bytes,
            total_bytes=total_bytes,
            sha256_expected=sha256_expected,
            completed=completed,
            verified=verified,
        )
        downloads[model_id] = asdict(prog)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._dl_state_path.write_text(json.dumps(downloads, indent=2), encoding="utf-8")
        return prog

    def cache_probe(self, hardware: HardwareProfile, runtime_healthy: bool) -> None:
        fp = self._hardware_fingerprint(hardware)
        payload = {"fingerprint": fp, "runtime_healthy": runtime_healthy, "ts": time.time()}
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._probe_cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_cached_probe(self, hardware: HardwareProfile, max_age_sec: float = 300.0) -> Optional[dict[str, Any]]:
        if not self._probe_cache_path.exists():
            return None
        try:
            data = json.loads(self._probe_cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if data.get("fingerprint") != self._hardware_fingerprint(hardware):
            return None
        if (time.time() - float(data.get("ts", 0))) > max_age_sec:
            return None
        return data

    @staticmethod
    def _hardware_fingerprint(hw: HardwareProfile) -> str:
        raw = f"{hw.os_name}:{hw.arch}:{hw.cpu_cores}:{hw.total_ram_mb}:{hw.gpu_detected}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _load_downloads(self) -> dict[str, Any]:
        if not self._dl_state_path.exists():
            return {}
        try:
            return json.loads(self._dl_state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    @staticmethod
    def verify_downloaded_artifact(file_path: Path, expected_sha256: str, min_bytes: int = 1) -> tuple[bool, str]:
        """Stream-verify actual downloaded file size and SHA-256 digest on disk."""
        if not file_path.exists() or not file_path.is_file():
            return False, f"Artifact not found: {file_path}"
        size = file_path.stat().st_size
        if size < min_bytes:
            return False, f"Artifact size {size} < minimum {min_bytes} bytes."
        h = hashlib.sha256()
        with file_path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        actual = h.hexdigest()
        if expected_sha256 and actual.lower() != expected_sha256.lower():
            return False, f"SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        return True, actual

    def download_model_from_url(
        self,
        model_id: str,
        url: str,
        dest_path: Path,
        expected_sha256: str = "",
        resume: bool = True,
        policy_cfg: Optional[DownloadPolicyConfig] = None,
        is_cancelled_fn: Optional[Callable[[], bool]] = None,
    ) -> DownloadProgress:
        """Download an artifact over HTTP/HTTPS through the unified DownloadPolicy with Range resume & SHA-256."""
        final_size, _actual = bounded_resumable_download(
            url=url,
            dest_path=dest_path,
            expected_sha256=expected_sha256,
            cfg=policy_cfg,
            resume=resume,
            is_cancelled_fn=is_cancelled_fn,
        )
        ok, digest_or_err = self.verify_downloaded_artifact(dest_path, expected_sha256=expected_sha256, min_bytes=1)
        prog = DownloadProgress(
            model_id=model_id,
            downloaded_bytes=final_size,
            total_bytes=final_size,
            sha256_expected=expected_sha256,
            completed=True,
            verified=ok,
        )
        downloads = self._load_downloads()
        downloads[model_id] = asdict(prog)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._dl_state_path.write_text(json.dumps(downloads, indent=2), encoding="utf-8")
        if not ok:
            raise ValueError(f"Downloaded artifact verification failed: {digest_or_err}")
        return prog
