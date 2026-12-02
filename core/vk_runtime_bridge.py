"""Veltn Core v1.1.3 — Gated Product Runtime Bridge for Veltn Kernel (`VKModel`) (/core/vk_runtime_bridge.py).

Wires `VKModel` into `/v1/chat/completions` and `/api/veltn/vk/*` with:
  - Measurement-gated backend selection (`VKBackendSelector`: VK chosen only when verified AND >=5% faster)
  - Explicit user override (`"auto"` | `"vk"` | `"llama.cpp"`)
  - Streaming token callbacks, stop sequences, sampling params, 1-token cancellation, cross-turn KV prefix reuse
  - Automatic mid-request fallback to `llama.cpp` (or caller fallback) if VK fails mid-generation
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from core.vk_batch_scheduler import VKBatchScheduler
from core.vk_model import VKModel
from core.vk_selector import VKBackendSelector


class VKRuntimeBridge:
    """Thread-safe gated runtime manager for `VKModel` in the live Veltn server."""

    _GLOBAL: "VKRuntimeBridge | None" = None
    _GLOBAL_LOCK = threading.RLock()

    def __init__(self, data_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self.data_dir = data_dir or Path(os.environ.get("VELTN_DATA_DIR", "data"))
        self.selector = VKBackendSelector(self.data_dir)
        self.override_mode: str = "auto"  # "auto" | "vk" | "llama.cpp"
        self._models: dict[str, VKModel] = {}
        self._active_model_id: str = ""

    @classmethod
    def get_global(cls) -> "VKRuntimeBridge":
        with cls._GLOBAL_LOCK:
            if cls._GLOBAL is None:
                cls._GLOBAL = cls()
            return cls._GLOBAL

    def set_override(self, mode: str) -> dict[str, Any]:
        m = str(mode or "auto").strip().lower()
        if m not in ("auto", "vk", "llama.cpp"):
            raise ValueError(f"Invalid backend override '{mode}'. Allowed: auto, vk, llama.cpp")
        with self._lock:
            self.override_mode = m
        return self.status()

    def load_model(self, model_id: str, gguf_path: Path, *, max_ctx_alloc: int | None = None) -> dict[str, Any]:
        model = VKModel.from_gguf(Path(gguf_path), max_ctx_alloc=max_ctx_alloc)
        with self._lock:
            self._models[model_id] = model
            self._active_model_id = model_id
        return {
            "ok": True,
            "model_id": model_id,
            "arch": model.cfg.arch,
            "n_layer": model.cfg.n_layer,
            "vocab_size": model.cfg.vocab_size,
        }

    def unload_model(self, model_id: str = "") -> None:
        with self._lock:
            if model_id:
                self._models.pop(model_id, None)
                if self._active_model_id == model_id:
                    self._active_model_id = next(iter(self._models.keys()), "")
            else:
                self._models.clear()
                self._active_model_id = ""

    def should_use_vk(self, model_id: str = "", *, requested_backend: str = "") -> bool:
        req = str(requested_backend or "").strip().lower()
        with self._lock:
            mid = model_id if model_id in self._models else self._active_model_id
            has_model = bool(mid and mid in self._models)
            mode = req if req in ("vk", "llama.cpp") else self.override_mode
        if not has_model:
            return False
        if mode == "vk":
            return True
        if mode == "llama.cpp":
            return False
        # Auto mode: strictly gated by VKBackendSelector (verified AND >=5% faster)
        rec = self.selector.get_selection(mid) if hasattr(self.selector, "get_selection") else None
        return bool(rec and rec.get("chosen_backend") == "vk")

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "override_mode": self.override_mode,
                "active_model_id": self._active_model_id,
                "loaded_models": sorted(self._models.keys()),
                "chosen_backend": "vk" if self.should_use_vk(self._active_model_id) else "llama.cpp",
            }

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model_id: str = "",
        max_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        stop: list[str] | None = None,
        on_text_chunk: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        fallback_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run a chat completion on VKModel with streaming, stop sequences, cancel, and mid-request fallback."""
        with self._lock:
            mid = model_id if model_id in self._models else self._active_model_id
            model = self._models.get(mid)

        if model is None:
            if fallback_fn is not None:
                fb = fallback_fn()
                fb["backend"] = "llama.cpp"
                fb["fallback_used"] = True
                return fb
            raise RuntimeError("No VKModel loaded and no fallback configured")

        try:
            prompt = model.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
            prompt_ids = model.tokenizer.encode(prompt) or [model.cfg.bos_token_id]
            stop_strs = [s for s in (stop or []) if s]
            acc_text = ""
            stop_hit = False
            local_cancel = threading.Event()

            def _on_tok(tid: int) -> None:
                nonlocal acc_text, stop_hit
                if cancel_event is not None and cancel_event.is_set():
                    local_cancel.set()
                    return
                piece = model.tokenizer.decode([tid], skip_special=True)
                acc_text += piece
                if on_text_chunk is not None and piece:
                    on_text_chunk(piece)
                for st in stop_strs:
                    if st in acc_text:
                        acc_text = acc_text.split(st, 1)[0]
                        stop_hit = True
                        local_cancel.set()
                        return

            # Merge external cancel_event check
            eff_cancel = cancel_event if (cancel_event is not None and not stop_strs) else local_cancel
            if cancel_event is not None and cancel_event.is_set():
                eff_cancel.set()

            res = model.generate(
                prompt_ids,
                max_new_tokens=max(1, min(512, int(max_tokens))),
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
                on_token=_on_tok,
                cancel_event=eff_cancel,
                reuse_kv_prefix=True,
            )
            if not acc_text and res["tokens"]:
                acc_text = model.tokenizer.decode(res["tokens"], skip_special=True)
            return {
                "id": f"chatcmpl-vk-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": mid or model.cfg.arch,
                "backend": "vk",
                "fallback_used": False,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": acc_text},
                    "finish_reason": "stop" if (stop_hit or not res["cancelled"]) else "cancelled",
                }],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(res["tokens"]),
                    "total_tokens": len(prompt_ids) + len(res["tokens"]),
                    "prefix_reused_tokens": res.get("prefix_reused_tokens", 0),
                },
                "vk_metrics": {
                    "ttft_ms": res["ttft_ms"],
                    "decode_tok_s": res["decode_tok_s"],
                    "cancelled": res["cancelled"],
                },
            }
        except Exception as exc:
            if fallback_fn is not None:
                fb = fallback_fn()
                fb["backend"] = "llama.cpp"
                fb["fallback_used"] = True
                fb["vk_fallback_reason"] = str(exc)
                return fb
            raise
