"""Veltn Kernel (VK) Measurement-Driven Backend Auto-Selector (/core/vk_selector.py).

Caches per-(model, hardware) benchmark results. Selects VK ONLY when:
  1. The (model, arch, quant) pair is VK-verified (parity passed), AND
  2. VK is measurably at least 5% faster than llama.cpp (`vk_tok_s >= 1.05 * llamacpp_tok_s`).
Otherwise keeps `llama.cpp` (or remote fallback). Never selects a slower or unverified backend.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any


class VKBackendSelector:
    MIN_SPEEDUP_RATIO = 1.05

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.data_dir / "vk_backend_cache.json"

    def _hw_key(self) -> str:
        return f"{platform.system().lower()}_{platform.machine().lower()}"

    def _load_cache(self) -> dict[str, Any]:
        if self.cache_path.is_file():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _save_cache(self, data: dict[str, Any]) -> None:
        self.cache_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def select_backend(
        self,
        model_id: str,
        *,
        vk_verified: bool,
        vk_tok_s: float | None,
        llamacpp_tok_s: float | None,
        remote_available: bool = False,
    ) -> dict[str, Any]:
        cache_key = f"{model_id}::{self._hw_key()}"
        reason = ""
        chosen = "llama.cpp"

        if vk_verified and vk_tok_s is not None and vk_tok_s > 0:
            if llamacpp_tok_s is None or llamacpp_tok_s <= 0:
                chosen = "vk"
                reason = "VK verified and llama.cpp unavailable on host"
            elif vk_tok_s >= llamacpp_tok_s * self.MIN_SPEEDUP_RATIO:
                chosen = "vk"
                gain = ((vk_tok_s / llamacpp_tok_s) - 1.0) * 100.0
                reason = f"VK verified and {gain:.1f}% faster than llama.cpp (>= 5% threshold)"
            else:
                chosen = "llama.cpp"
                reason = "llama.cpp kept (VK did not exceed 5% speedup threshold)"
        else:
            if llamacpp_tok_s is not None and llamacpp_tok_s > 0:
                chosen = "llama.cpp"
                reason = "VK unverified or unmeasured; llama.cpp kept"
            elif remote_available:
                chosen = "remote"
                reason = "No verified local backend measured; using remote provider"
            else:
                chosen = "llama.cpp"
                reason = "Defaulting to llama.cpp until VK is verified and benchmarked"

        record = {
            "model_id": model_id,
            "hardware": self._hw_key(),
            "chosen_backend": chosen,
            "vk_verified": bool(vk_verified),
            "vk_tok_s": vk_tok_s,
            "llamacpp_tok_s": llamacpp_tok_s,
            "reason": reason,
            "measured_at": time.time(),
        }
        cache = self._load_cache()
        cache[cache_key] = record
        self._save_cache(cache)
        return record

    def get_cached_selection(self, model_id: str) -> dict[str, Any] | None:
        return self._load_cache().get(f"{model_id}::{self._hw_key()}")
