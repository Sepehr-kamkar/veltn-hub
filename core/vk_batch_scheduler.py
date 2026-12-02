"""Veltn-Core v1.1.3 Multi-Slot Continuous Batching Scheduler for VKModel.

Enables 4-8+ concurrent inference requests to share ONE mmap'd VKModel weight set
with isolated per-slot KV caches, token-step interleaving (zero head-of-line
blocking), per-request 1-token cancellation, and automatic slot recycling.
"""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from core.veltn_vk_engine import get_vk_lib
from core.vk_model import VKModel


@dataclass
class _KVSlot:
    slot_id: int
    k_cache: np.ndarray
    v_cache: np.ndarray
    seq_len: int = 0
    cached_token_ids: list[int] = field(default_factory=list)
    busy: bool = False


@dataclass
class _ActiveRequest:
    req_id: int
    slot: _KVSlot
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    stop_token_ids: set[int]
    on_token: Callable[[int], None] | None
    cancel_event: threading.Event | None
    rng: np.random.Generator
    future: concurrent.futures.Future
    prefilled: bool = False
    last_logits: np.ndarray | None = None
    generated: list[int] = field(default_factory=list)
    recent: list[int] = field(default_factory=list)
    t_submit: float = field(default_factory=time.perf_counter)
    ttft_ms: float = 0.0
    t_dec0: float = 0.0


class VKBatchScheduler:
    """Continuous-batching multi-slot KV scheduler sharing a single VKModel."""

    def __init__(self, model: VKModel, *, max_slots: int = 8) -> None:
        self.model = model
        self.max_slots = max(1, int(max_slots))
        self._slots: list[_KVSlot] = [
            _KVSlot(
                slot_id=i,
                k_cache=np.zeros((model.cfg.n_layer, model.max_ctx, model.kv_dim), dtype=np.float32),
                v_cache=np.zeros((model.cfg.n_layer, model.max_ctx, model.kv_dim), dtype=np.float32),
            )
            for i in range(self.max_slots)
        ]
        self._mu = threading.Lock()
        self._cv = threading.Condition(self._mu)
        self._pending: list[dict[str, Any]] = []
        self._active: list[_ActiveRequest] = []
        self._next_req_id = 1
        self._stopped = False
        self._completed_total = 0
        self._peak_active = 0
        self._worker = threading.Thread(target=self._run_loop, name="vk-batch-scheduler", daemon=True)
        self._worker.start()

    def stats(self) -> dict[str, Any]:
        with self._mu:
            return {
                "max_slots": self.max_slots,
                "active_slots": len(self._active),
                "queued_requests": len(self._pending),
                "peak_concurrent_slots": self._peak_active,
                "completed_total": self._completed_total,
            }

    def shutdown(self) -> None:
        with self._mu:
            self._stopped = True
            self._cv.notify_all()
        self._worker.join(timeout=2.0)

    def submit(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        stop_token_ids: set[int] | None = None,
        on_token: Callable[[int], None] | None = None,
        cancel_event: threading.Event | None = None,
        seed: int = 42,
    ) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._mu:
            if self._stopped:
                fut.set_exception(RuntimeError("VKBatchScheduler has been shut down"))
                return fut
            req_id = self._next_req_id
            self._next_req_id += 1
            self._pending.append(
                {
                    "req_id": req_id,
                    "prompt_ids": list(prompt_ids),
                    "max_new_tokens": int(max_new_tokens),
                    "temperature": float(temperature),
                    "top_k": int(top_k),
                    "top_p": float(top_p),
                    "repetition_penalty": float(repetition_penalty),
                    "stop_token_ids": set(stop_token_ids or set()) | {self.model.cfg.eos_token_id},
                    "on_token": on_token,
                    "cancel_event": cancel_event,
                    "rng": np.random.default_rng(seed),
                    "future": fut,
                    "t_submit": time.perf_counter(),
                }
            )
            self._cv.notify_all()
        return fut

    def _admit_pending_locked(self) -> None:
        while self._pending:
            free_slot = next((s for s in self._slots if not s.busy), None)
            if free_slot is None:
                break
            item = self._pending.pop(0)
            free_slot.busy = True
            free_slot.seq_len = 0
            free_slot.cached_token_ids = []
            req = _ActiveRequest(
                req_id=item["req_id"],
                slot=free_slot,
                prompt_ids=item["prompt_ids"],
                max_new_tokens=item["max_new_tokens"],
                temperature=item["temperature"],
                top_k=item["top_k"],
                top_p=item["top_p"],
                repetition_penalty=item["repetition_penalty"],
                stop_token_ids=item["stop_token_ids"],
                on_token=item["on_token"],
                cancel_event=item["cancel_event"],
                rng=item["rng"],
                future=item["future"],
                recent=list(item["prompt_ids"]),
                t_submit=item["t_submit"],
            )
            self._active.append(req)
            if len(self._active) > self._peak_active:
                self._peak_active = len(self._active)

    def _forward_slot_tokens(self, slot: _KVSlot, token_ids: list[int], start_pos: int) -> np.ndarray:
        """Execute 1 or more tokens on `slot`'s isolated KV cache using shared model weights."""
        m = self.model
        vk = get_vk_lib()
        vsize = int(m._output_tensor.shape[0])
        if len(token_ids) >= 2 and hasattr(vk.lib, "vk_real_model_prefill_tokens"):
            xs = np.ascontiguousarray(np.stack([m.lookup_embedding(tid) for tid in token_ids], axis=0), dtype=np.float32)
            rc = int(
                vk.lib.vk_real_model_prefill_tokens(
                    xs.ctypes.data,
                    int(len(token_ids)),
                    int(start_pos),
                    0,
                    m.cfg.n_layer,
                    *m._c_tables,
                    slot.k_cache.ctypes.data,
                    slot.v_cache.ctypes.data,
                    m._final_norm.ctypes.data,
                    m._output_tensor.raw.ctypes.data,
                    int(m._output_tensor.ggml_type),
                    m._logits_buf.ctypes.data,
                    m._scratch_c.ctypes.data,
                    vsize,
                    m.cfg.n_embd,
                    m.cfg.n_head,
                    m.cfg.n_kv_head,
                    m.cfg.n_ff,
                    int(m.max_ctx),
                    float(m.cfg.rms_eps),
                    float(m.cfg.rope_theta),
                    float(m.cfg.rope_scale),
                    int(m.rope_dim),
                    1 if m.cfg.rope_neox else 0,
                    int(m.cfg.sliding_window),
                    1 if m.cfg.rms_plus_one else 0,
                    1 if m.cfg.use_geglu else 0,
                )
            )
            if rc != 0:
                raise RuntimeError(f"vk_real_model_prefill_tokens failed in slot {slot.slot_id}: rc={rc}")
            slot.seq_len = start_pos + len(token_ids)
            slot.cached_token_ids.extend(int(t) for t in token_ids)
            return m._logits_buf.copy()

        last = np.zeros(vsize, dtype=np.float32)
        for offset, tid in enumerate(token_ids):
            x = m.lookup_embedding(tid)
            rc = int(
                vk.lib.vk_real_model_forward_token(
                    x.ctypes.data,
                    m.cfg.n_layer,
                    *m._c_tables,
                    slot.k_cache.ctypes.data,
                    slot.v_cache.ctypes.data,
                    m._final_norm.ctypes.data,
                    m._output_tensor.raw.ctypes.data,
                    int(m._output_tensor.ggml_type),
                    m._logits_buf.ctypes.data,
                    m._scratch_c.ctypes.data,
                    vsize,
                    m.cfg.n_embd,
                    m.cfg.n_head,
                    m.cfg.n_kv_head,
                    m.cfg.n_ff,
                    int(start_pos + offset),
                    int(m.max_ctx),
                    float(m.cfg.rms_eps),
                    float(m.cfg.rope_theta),
                    float(m.cfg.rope_scale),
                    int(m.rope_dim),
                    1 if m.cfg.rope_neox else 0,
                    int(m.cfg.sliding_window),
                    1 if m.cfg.rms_plus_one else 0,
                    1 if m.cfg.use_geglu else 0,
                )
            )
            if rc != 0:
                raise RuntimeError(f"vk_real_model_forward_token failed in slot {slot.slot_id}: rc={rc}")
            slot.seq_len = start_pos + offset + 1
            slot.cached_token_ids.append(int(tid))
            last = m._logits_buf.copy()
        return last

    def _finish_req(self, req: _ActiveRequest, *, cancelled: bool = False, error: Exception | None = None) -> None:
        req.slot.busy = False
        if error is not None:
            if not req.future.done():
                req.future.set_exception(error)
            return
        dec_s = max(time.perf_counter() - (req.t_dec0 or req.t_submit), 1e-6)
        res = {
            "tokens": req.generated,
            "slot_id": req.slot.slot_id,
            "ttft_ms": req.ttft_ms,
            "decode_tok_s": round(len(req.generated) / dec_s, 1) if req.generated else 0.0,
            "cancelled": cancelled,
        }
        if not req.future.done():
            req.future.set_result(res)

    def _run_loop(self) -> None:
        while True:
            with self._mu:
                self._admit_pending_locked()
                while not self._active and not self._pending and not self._stopped:
                    self._cv.wait(timeout=0.05)
                if self._stopped and not self._active:
                    return
                self._admit_pending_locked()
                step_batch = list(self._active)

            finished: list[tuple[_ActiveRequest, bool, Exception | None]] = []
            for req in step_batch:
                if req.cancel_event is not None and req.cancel_event.is_set():
                    finished.append((req, True, None))
                    continue
                try:
                    if not req.prefilled:
                        if not req.prompt_ids:
                            finished.append((req, False, None))
                            continue
                        req.last_logits = self._forward_slot_tokens(req.slot, req.prompt_ids, 0)
                        req.prefilled = True
                        req.ttft_ms = round((time.perf_counter() - req.t_submit) * 1000.0, 3)
                        req.t_dec0 = time.perf_counter()
                    nxt = VKModel.sample_next_token(
                        req.last_logits,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        repetition_penalty=req.repetition_penalty,
                        recent_tokens=req.recent,
                        rng=req.rng,
                    )
                    if nxt in req.stop_token_ids:
                        finished.append((req, False, None))
                        continue
                    req.generated.append(nxt)
                    req.recent.append(nxt)
                    if req.on_token is not None:
                        req.on_token(nxt)
                    if len(req.generated) >= req.max_new_tokens or req.slot.seq_len >= self.model.max_ctx:
                        finished.append((req, False, None))
                    else:
                        req.last_logits = self._forward_slot_tokens(req.slot, [nxt], req.slot.seq_len)
                except Exception as exc:
                    finished.append((req, False, exc))

            if finished:
                with self._mu:
                    for req, cancelled, err in finished:
                        if req in self._active:
                            self._active.remove(req)
                        self._completed_total += 1
                        self._finish_req(req, cancelled=cancelled, error=err)
                    self._admit_pending_locked()
