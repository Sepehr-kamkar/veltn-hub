"""Resource-aware Multi-Model Work Execution: Collaborative & Compare modes, base reuse, & step retry (/core/multimodel_executor.py)."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from core.backends import LocalQuantizedBackend
from core.hal import HardwareProfile, discover_hardware
from core.model_registry import ModelRegistry, RegisteredModel


@dataclass(frozen=True)
class ModelSlotEstimate:
    model_id: str
    weights_mb: int
    kv_cache_mb: int
    runtime_overhead_mb: int
    total_mb: int
    reused_base: bool
    uses_cpu_offload: bool
    device: str


@dataclass(frozen=True)
class SchedulePlan:
    execution_mode: str  # "parallel" | "sequential" | "insufficient_memory"
    total_required_parallel_mb: int
    available_budget_mb: int
    vram_mb: int
    ram_mb: int
    estimates: list[ModelSlotEstimate]
    reason: str


@dataclass
class StepTrace:
    step_id: str
    role: str
    model_id: str
    source: str
    base_model_id: str
    base_revision: str
    adapter_digest: str
    runtime: str
    device: str
    status: str  # "running" | "queued" | "waiting_for_resources" | "completed" | "failed" | "cancelled" | "skipped"
    output: str = ""
    error: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    latency_ms: float = 0.0
    attempts: int = 0
    actual_model_id: str = ""
    unexpected_substitution: bool = False


class MultiModelWorkExecutor:
    """Schedules and executes Collaborative and Compare multi-model Work tasks within local resource budgets."""

    def __init__(self, registry: ModelRegistry, data_dir: Optional[Any] = None) -> None:
        from pathlib import Path as _P
        self.registry = registry
        self._state_file = (_P(data_dir) / 'multimodel_tasks.json') if data_dir else None
        self._tasks: dict[str, dict[str, Any]] = {}
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()

    def estimate_slot(
        self,
        model: RegisteredModel,
        loaded_models: list[RegisteredModel],
        vram_mb: int,
        allow_cpu_offload: bool = True,
    ) -> ModelSlotEstimate:
        reused_base = self.registry.can_reuse_loaded_base(loaded_models, model)
        weights_mb = 512 if reused_base else max(512, int(model.params_b * 620))
        kv_cache_mb = max(256, int((model.context_tokens / 4096.0) * max(1.0, model.params_b) * 32))
        overhead_mb = 512
        total_mb = weights_mb + kv_cache_mb + overhead_mb
        uses_offload = bool(allow_cpu_offload and model.supports_cpu_offload and vram_mb > 0 and total_mb > vram_mb)
        device = "cuda:0+cpu_offload" if uses_offload else ("cuda:0" if vram_mb >= total_mb else "cpu")
        return ModelSlotEstimate(
            model_id=model.model_id,
            weights_mb=weights_mb,
            kv_cache_mb=kv_cache_mb,
            runtime_overhead_mb=overhead_mb,
            total_mb=total_mb,
            reused_base=reused_base,
            uses_cpu_offload=uses_offload,
            device=device,
        )

    def plan_schedule(
        self,
        model_ids: list[str],
        hardware: Optional[HardwareProfile] = None,
        active_jobs_memory_mb: int = 0,
        allow_cpu_offload: bool = True,
        max_budget_mb_override: Optional[int] = None,
    ) -> SchedulePlan:
        hw = hardware or discover_hardware()
        vram_mb = max((d.memory_total_mb or 0 for d in hw.accelerators if d.vendor != "cpu"), default=0)
        ram_mb = hw.available_ram_mb or hw.total_ram_mb
        # Shared CPU+GPU budget: if offload allowed, usable budget is VRAM + 75% available RAM; else VRAM (or RAM on CPU-only)
        raw_budget = (vram_mb + int(ram_mb * 0.75)) if (allow_cpu_offload and vram_mb > 0) else (vram_mb or int(ram_mb * 0.75))
        if max_budget_mb_override is not None:
            raw_budget = max_budget_mb_override
        avail_budget = max(0, raw_budget - active_jobs_memory_mb)

        loaded: list[RegisteredModel] = []
        estimates: list[ModelSlotEstimate] = []
        for mid in model_ids:
            reg = self.registry.get_registered(mid)
            if reg is None or reg.is_pilot or not reg.verified:
                raise ValueError(f"Model '{mid}' is missing, unverified, or a pilot classifier and cannot be scheduled.")
            est = self.estimate_slot(reg, loaded, vram_mb=vram_mb, allow_cpu_offload=allow_cpu_offload)
            estimates.append(est)
            loaded.append(reg)

        total_parallel = sum(e.total_mb for e in estimates)
        max_single = max((e.total_mb for e in estimates), default=0)
        if max_single > avail_budget:
            return SchedulePlan(
                execution_mode="insufficient_memory",
                total_required_parallel_mb=total_parallel,
                available_budget_mb=avail_budget,
                vram_mb=vram_mb,
                ram_mb=ram_mb,
                estimates=estimates,
                reason=f"INSUFFICIENT_MEMORY: largest model requires {max_single} MB, budget is {avail_budget} MB (no cloud fallback).",
            )
        if total_parallel <= avail_budget and len(estimates) > 1:
            return SchedulePlan(
                execution_mode="parallel",
                total_required_parallel_mb=total_parallel,
                available_budget_mb=avail_budget,
                vram_mb=vram_mb,
                ram_mb=ram_mb,
                estimates=estimates,
                reason=f"Parallel execution fits budget ({total_parallel} MB <= {avail_budget} MB).",
            )
        return SchedulePlan(
            execution_mode="sequential",
            total_required_parallel_mb=total_parallel,
            available_budget_mb=avail_budget,
            vram_mb=vram_mb,
            ram_mb=ram_mb,
            estimates=estimates,
            reason=f"Sequential unload/queue schedule selected ({total_parallel} MB > {avail_budget} MB parallel budget).",
        )

    def _default_infer(self, reg: RegisteredModel, prompt: str, context: str = "") -> tuple[str, str, str]:
        if reg.endpoint_url:
            backend = LocalQuantizedBackend(local_url=reg.endpoint_url, model_path=reg.artifact_path)
            resp = backend.generate(prompt, context=context)
            return resp.text, resp.runtime or reg.runtime_compatibility[0], resp.model_id
        backend = LocalQuantizedBackend(model_path=reg.artifact_path)
        resp = backend.generate(prompt, context=context)
        return resp.text, resp.runtime or reg.runtime_compatibility[0], resp.model_id

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            self._cancelled.add(task_id)
            if task_id in self._tasks:
                self._tasks[task_id]["status"] = "cancelled"
                return True
        return False

    def get_task(self, task_id: str) -> Optional[dict[str, Any]]:
        return self._tasks.get(task_id)

    def run_collaborative(
        self,
        prompt: str,
        role_assignments: dict[str, str],
        hardware: Optional[HardwareProfile] = None,
        allow_cpu_offload: bool = True,
        max_budget_mb_override: Optional[int] = None,
        infer_fn: Optional[Callable[[RegisteredModel, str, str], tuple[str, str]]] = None,
        task_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run planning -> coding -> reviewing -> synthesis with pinned or auto roles & step preservation."""
        tid = task_id or f"mm_collab_{uuid.uuid4().hex[:8]}"
        ordered_roles = [r for r in ("planning", "coding", "reviewing", "synthesis") if r in role_assignments]
        model_ids = [role_assignments[r] for r in ordered_roles]
        plan = self.plan_schedule(
            model_ids,
            hardware=hardware,
            allow_cpu_offload=allow_cpu_offload,
            max_budget_mb_override=max_budget_mb_override,
        )
        if plan.execution_mode == "insufficient_memory":
            return {"ok": False, "task_id": tid, "mode": "collaborative", "status": "failed", "error": plan.reason, "schedule": asdict(plan), "trace": []}

        runner = infer_fn or self._default_infer
        traces: list[StepTrace] = []
        est_map = {e.model_id: e for e in plan.estimates}
        for idx, role in enumerate(ordered_roles):
            mid = role_assignments[role]
            reg = self.registry.get_registered(mid)
            assert reg is not None
            traces.append(
                StepTrace(
                    step_id=f"step_{idx+1}_{role}",
                    role=role,
                    model_id=reg.model_id,
                    source=reg.source,
                    base_model_id=reg.base_model_id,
                    base_revision=reg.base_revision,
                    adapter_digest=reg.artifact_digest,
                    runtime=reg.runtime_compatibility[0] if reg.runtime_compatibility else "local",
                    device=est_map[mid].device,
                    status="queued",
                )
            )

        task_rec = {
            "ok": True,
            "task_id": tid,
            "mode": "collaborative",
            "status": "running",
            "prompt": prompt,
            "schedule": asdict(plan),
            "trace": traces,
            "_role_assignments": role_assignments,
        }
        self._tasks[tid] = task_rec

        upstream_ctx = ""
        for tr in traces:
            if tid in self._cancelled:
                tr.status = "cancelled"
                continue
            reg = self.registry.get_registered(tr.model_id)
            assert reg is not None
            tr.status = "running"
            tr.started_at = time.perf_counter()
            tr.attempts += 1
            step_prompt = f"[{tr.role.upper()}] {prompt}"
            try:
                res_tup = runner(reg, step_prompt, upstream_ctx)
                out, rt = res_tup[0], res_tup[1]
                tr.actual_model_id = res_tup[2] if len(res_tup) > 2 else reg.model_id
                tr.unexpected_substitution = bool(tr.actual_model_id and tr.actual_model_id != reg.model_id and reg.endpoint_url != '')
                tr.output = out
                tr.runtime = rt
                tr.status = "completed"
                tr.finished_at = time.perf_counter()
                tr.latency_ms = round((tr.finished_at - tr.started_at) * 1000.0, 2)
                upstream_ctx = f"{tr.role}: {out}"
            except Exception as exc:
                tr.error = str(exc)
                tr.status = "failed"
                tr.finished_at = time.perf_counter()
                tr.latency_ms = round((tr.finished_at - tr.started_at) * 1000.0, 2)
                task_rec["ok"] = False
                task_rec["status"] = "partial_failure"
                break

        if tid in self._cancelled:
            task_rec["ok"] = False
            task_rec["status"] = "cancelled"
        elif task_rec["status"] == "running":
            task_rec["status"] = "completed"

        return {
            "ok": task_rec["ok"],
            "task_id": tid,
            "mode": "collaborative",
            "status": task_rec["status"],
            "schedule": asdict(plan),
            "trace": [asdict(t) for t in traces],
            "final_output": traces[-1].output if traces and traces[-1].status == "completed" else "",
        }

    def retry_step(
        self,
        task_id: str,
        step_id: str,
        infer_fn: Optional[Callable[[RegisteredModel, str, str], tuple[str, str]]] = None,
    ) -> dict[str, Any]:
        """Retry a failed step (e.g. reviewing) without rerunning already completed upstream steps."""
        task_rec = self._tasks.get(task_id)
        if not task_rec:
            raise KeyError(f"Unknown multi-model task: {task_id}")
        traces: list[StepTrace] = task_rec["trace"]
        runner = infer_fn or self._default_infer
        upstream_ctx = ""
        resumed = False
        for tr in traces:
            if tr.status == "completed" and not resumed:
                upstream_ctx = f"{tr.role}: {tr.output}"
                continue
            if tr.step_id == step_id or resumed:
                resumed = True
                reg = self.registry.get_registered(tr.model_id)
                assert reg is not None
                tr.status = "running"
                tr.error = ""
                tr.started_at = time.perf_counter()
                tr.attempts += 1
                try:
                    res_tup = runner(reg, f"[{tr.role.upper()}] {task_rec['prompt']}", upstream_ctx)
                    out, rt = res_tup[0], res_tup[1]
                    tr.actual_model_id = res_tup[2] if len(res_tup) > 2 else reg.model_id
                    tr.output = out
                    tr.runtime = rt
                    tr.status = "completed"
                    tr.finished_at = time.perf_counter()
                    tr.latency_ms = round((tr.finished_at - tr.started_at) * 1000.0, 2)
                    upstream_ctx = f"{tr.role}: {out}"
                except Exception as exc:
                    tr.error = str(exc)
                    tr.status = "failed"
                    tr.finished_at = time.perf_counter()
                    task_rec["ok"] = False
                    task_rec["status"] = "partial_failure"
                    return {"ok": False, "task_id": task_id, "status": "partial_failure", "trace": [asdict(t) for t in traces]}
        task_rec["ok"] = True
        task_rec["status"] = "completed"
        return {
            "ok": True,
            "task_id": task_id,
            "status": "completed",
            "trace": [asdict(t) for t in traces],
            "final_output": traces[-1].output if traces else "",
        }

    def run_compare(
        self,
        prompt: str,
        model_ids: list[str],
        synthesis_model_id: Optional[str] = None,
        hardware: Optional[HardwareProfile] = None,
        allow_cpu_offload: bool = True,
        max_budget_mb_override: Optional[int] = None,
        infer_fn: Optional[Callable[[RegisteredModel, str, str], tuple[str, str]]] = None,
    ) -> dict[str, Any]:
        """Run the same prompt across selected models (parallel when budget permits, sequential otherwise) + optional synthesis."""
        tid = f"mm_cmp_{uuid.uuid4().hex[:8]}"
        plan = self.plan_schedule(
            model_ids,
            hardware=hardware,
            allow_cpu_offload=allow_cpu_offload,
            max_budget_mb_override=max_budget_mb_override,
        )
        if plan.execution_mode == "insufficient_memory":
            return {"ok": False, "task_id": tid, "mode": "compare", "status": "failed", "error": plan.reason, "schedule": asdict(plan), "responses": []}

        runner = infer_fn or self._default_infer
        est_map = {e.model_id: e for e in plan.estimates}

        def _exec_one(mid: str) -> StepTrace:
            reg = self.registry.get_registered(mid)
            assert reg is not None
            tr = StepTrace(
                step_id=f"cmp_{mid}",
                role="compare_candidate",
                model_id=reg.model_id,
                source=reg.source,
                base_model_id=reg.base_model_id,
                base_revision=reg.base_revision,
                adapter_digest=reg.artifact_digest,
                runtime=reg.runtime_compatibility[0] if reg.runtime_compatibility else "local",
                device=est_map[mid].device,
                status="running",
                started_at=time.perf_counter(),
                attempts=1,
            )
            try:
                res_tup = runner(reg, prompt, "")
                out, rt = res_tup[0], res_tup[1]
                tr.actual_model_id = res_tup[2] if len(res_tup) > 2 else reg.model_id
                tr.unexpected_substitution = bool(tr.actual_model_id and tr.actual_model_id != reg.model_id and reg.endpoint_url != '')
                tr.output = out
                tr.runtime = rt
                tr.status = "completed"
            except Exception as exc:
                tr.error = str(exc)
                tr.status = "failed"
            tr.finished_at = time.perf_counter()
            tr.latency_ms = round((tr.finished_at - tr.started_at) * 1000.0, 2)
            return tr

        if plan.execution_mode == "parallel":
            with ThreadPoolExecutor(max_workers=len(model_ids)) as pool:
                traces = list(pool.map(_exec_one, model_ids))
        else:
            traces = [_exec_one(mid) for mid in model_ids]

        synth_trace: Optional[StepTrace] = None
        if synthesis_model_id:
            s_reg = self.registry.get_registered(synthesis_model_id)
            if s_reg is None or s_reg.is_pilot or not s_reg.verified:
                raise ValueError(f"Synthesis model '{synthesis_model_id}' is invalid or a pilot classifier.")
            combined_ctx = "\n".join(f"[{t.model_id}]: {t.output}" for t in traces if t.status == "completed")
            synth_trace = StepTrace(
                step_id="cmp_synthesis",
                role="synthesis",
                model_id=s_reg.model_id,
                source=s_reg.source,
                base_model_id=s_reg.base_model_id,
                base_revision=s_reg.base_revision,
                adapter_digest=s_reg.artifact_digest,
                runtime=s_reg.runtime_compatibility[0] if s_reg.runtime_compatibility else "local",
                device="local",
                status="running",
                started_at=time.perf_counter(),
                attempts=1,
            )
            try:
                res_tup = runner(s_reg, f"Synthesize best answer for: {prompt}", combined_ctx)
                out, rt = res_tup[0], res_tup[1]
                synth_trace.actual_model_id = res_tup[2] if len(res_tup) > 2 else s_reg.model_id
                synth_trace.output = out
                synth_trace.runtime = rt
                synth_trace.status = "completed"
            except Exception as exc:
                synth_trace.error = str(exc)
                synth_trace.status = "failed"
            synth_trace.finished_at = time.perf_counter()
            synth_trace.latency_ms = round((synth_trace.finished_at - synth_trace.started_at) * 1000.0, 2)

        return {
            "ok": all(t.status == "completed" for t in traces),
            "task_id": tid,
            "mode": "compare",
            "execution_mode": plan.execution_mode,
            "status": "completed" if all(t.status == "completed" for t in traces) else "partial_failure",
            "schedule": asdict(plan),
            "responses": [asdict(t) for t in traces],
            "synthesis": asdict(synth_trace) if synth_trace else None,
            "synthesis_model_id": synthesis_model_id if synth_trace and synth_trace.status == "completed" else None,
        }
