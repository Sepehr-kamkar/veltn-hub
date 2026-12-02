"""Shared durable TaskEngine for CLI, Web, User Work, and System Work (/engine/task_engine.py)."""

from __future__ import annotations

import json
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

from core.contracts import ErrorCode, TaskStatus, VerificationEvidence
from engine.agents import (
    AgentRegistry,
    CoordinatorAgent,
    PlannedStep,
    ReviewAgent,
    validate_step_dag,
)
from engine.coding_engine import CodingWorkflowResult
from engine.planner import AutonomousPlanner, ExecutionPlan, MilestoneStep
from memory.sqlite_memory import SQLiteMemoryEngine


class SharedTaskEngine:
    """Unified durable scheduler and execution pipeline for User Work and System Work."""

    MAX_DELEGATION_DEPTH = 3

    def __init__(
        self,
        planner: AutonomousPlanner,
        memory: SQLiteMemoryEngine,
        agent_registry: Optional[AgentRegistry] = None,
        coordinator=None,
        patch_gen_factory=None,
        attachment_store: Any = None,
        doc_engine: Any = None,
        sheet_engine: Any = None,
        dep_manager: Any = None,
        dep_resolver: Any = None,
    ) -> None:
        self._planner = planner
        self._memory = memory
        self._agents = agent_registry or AgentRegistry()
        self._compute_coordinator = coordinator
        self._patch_gen_factory = patch_gen_factory
        self._attachments = attachment_store
        self._doc_engine = doc_engine
        self._sheet_engine = sheet_engine
        self._dep_manager = dep_manager
        self._dep_resolver = dep_resolver
        self._coordinator = CoordinatorAgent(planner._math)  # noqa: SLF001
        self._cancelled_jobs: set[str] = set()
        self._paused_jobs: set[str] = set()
        self._bg_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='omniedge_bg')

    def submit_and_run(
        self,
        objective: str,
        owner_id: str = "system",
        workspace_id: str = "default",
        project_id: str = "",
        parent_job_id: str = "",
        code_generator: Optional[Callable[..., str]] = None,
        patch_generator: Optional[Callable[..., tuple[str, str, Optional[list[str]]]]] = None,
        project_dir: Optional[Path] = None,
        budget_tokens: int = 50000,
        budget_cost_usd: float = 1.0,
        idempotency_key: str = "",
        delegation_depth: int = 0,
        execution_mode: str = "local",
        data_class: str = "local_only",
        is_offline: bool = False,
    ) -> tuple[str, ExecutionPlan]:
        if delegation_depth > self.MAX_DELEGATION_DEPTH:
            raise PermissionError(f"Delegation depth {delegation_depth} exceeds max {self.MAX_DELEGATION_DEPTH}.")

        # Check idempotency key to avoid duplicating completed side effects
        if idempotency_key:
            existing = [j for j in self._memory.list_jobs(owner_id, workspace_id, limit=50) if j.get("idempotency_key") == idempotency_key]
            if existing and existing[0]["status"] == TaskStatus.COMPLETED:
                j = existing[0]
                plan = ExecutionPlan(
                    objective=str(j["objective"]),
                    completed=True,
                    status=str(j["status"]),
                    result_output=str(j["result_output"]),
                    verification=VerificationEvidence(True, "idempotent_replay", "Reused completed idempotent job."),
                    verification_summary="Reused completed idempotent job.",
                )
                return str(j["job_id"]), plan

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        planned_steps = self._coordinator.build_plan(objective, has_project=project_dir is not None)
        validate_step_dag(planned_steps)

        kind_map = {"test": "verify", "coding": "code", "code_exec": "code"}
        legacy_steps = [
            MilestoneStep(step_id=s.step_id, description=s.description, kind=kind_map.get(s.kind, s.kind), status=TaskStatus.QUEUED)
            for s in planned_steps
        ]
        plan = ExecutionPlan(objective=objective, steps=legacy_steps, status=TaskStatus.QUEUED)

        self._persist(
            job_id, owner_id, workspace_id, plan,
            project_id=project_id, parent_job_id=parent_job_id,
            budget_tokens=budget_tokens, budget_cost_usd=budget_cost_usd,
            idempotency_key=idempotency_key,
            execution_mode=execution_mode,
            data_class=data_class,
            is_offline=is_offline,
        )
        self._memory.append_task_event(
            job_id, "job_created", f"Created task '{objective[:60]}' with {len(planned_steps)} step(s).",
            agent_role="coordinator", payload={"steps": [s.step_id for s in planned_steps]},
        )

        # Atomic worker lease claim
        claimed, _gen = self._memory.claim_job_lease(job_id, worker_id="local_worker_1", lease_seconds=60.0)
        if not claimed:
            plan.status = TaskStatus.BLOCKED
            plan.error_code = ErrorCode.TOOL_ERROR
            return job_id, plan

        if job_id in self._cancelled_jobs:
            plan.status = TaskStatus.CANCELLED
            plan.completed = False
            self._persist(job_id, owner_id, workspace_id, plan, project_id=project_id, parent_job_id=parent_job_id, execution_mode=execution_mode, data_class=data_class, is_offline=is_offline)
            return job_id, plan

        if job_id in self._paused_jobs:
            plan.status = TaskStatus.PAUSED
            plan.completed = False
            self._persist(job_id, owner_id, workspace_id, plan, project_id=project_id, parent_job_id=parent_job_id, execution_mode=execution_mode, data_class=data_class, is_offline=is_offline)
            return job_id, plan

        plan.status = TaskStatus.RUNNING
        self._persist(job_id, owner_id, workspace_id, plan, project_id=project_id, parent_job_id=parent_job_id, execution_mode=execution_mode, data_class=data_class, is_offline=is_offline)

        # Execute through specialized agent roles & verify
        if any(s.kind == "coding" for s in planned_steps) and patch_generator is not None and project_dir is not None:
            plan = self._execute_multi_agent_coding(
                job_id, objective, planned_steps, plan, patch_generator, project_dir, owner_id, workspace_id, project_id, parent_job_id
            )
        else:
            plan = self._planner.run_plan(
                plan,
                code_generator=code_generator,
                patch_generator=patch_generator,
                project_dir=project_dir,
                owner_id=owner_id,
                workspace_id=workspace_id,
            )
            for s in plan.steps:
                self._memory.record_task_attempt(
                    attempt_id=f"att_{uuid.uuid4().hex[:10]}",
                    job_id=job_id,
                    step_id=s.step_id,
                    attempt_num=max(1, s.attempts),
                    agent_role="math_data" if s.kind == "math" else ("test" if s.kind == "verify" else "coordinator"),
                    model_id="sympy-symbolic-verifier" if s.kind == "math" else "deterministic",
                    output=str(s.output or ""),
                    verified=(s.status == TaskStatus.COMPLETED),
                    error=s.last_error,
                )
                self._memory.append_task_event(
                    job_id, "step_finished", f"Step {s.step_id} -> {s.status}",
                    agent_role=s.kind, payload={"status": s.status, "output": str(s.output or "")[:200]},
                )

        # Check if user paused or cancelled mid-execution
        if job_id in self._cancelled_jobs:
            plan.status = TaskStatus.CANCELLED
            plan.completed = False
        elif job_id in self._paused_jobs:
            plan.status = TaskStatus.PAUSED
            plan.completed = False

        self._persist(job_id, owner_id, workspace_id, plan, project_id=project_id, parent_job_id=parent_job_id, execution_mode=execution_mode, data_class=data_class, is_offline=is_offline)
        self._memory.append_task_event(
            job_id, "job_finished", f"Task finished with status={plan.status}",
            agent_role="coordinator", payload={"status": plan.status, "verified": plan.verification.verified},
        )
        return job_id, plan

    def _execute_multi_agent_coding(
        self,
        job_id: str,
        objective: str,
        planned_steps: list[PlannedStep],
        plan: ExecutionPlan,
        patch_generator: Callable[..., tuple[str, str, Optional[list[str]]]],
        project_dir: Path,
        owner_id: str,
        workspace_id: str,
        project_id: str,
        parent_job_id: str,
    ) -> ExecutionPlan:
        # Step 1: Coordinator
        plan.steps[0].status = TaskStatus.COMPLETED
        plan.steps[0].attempts = 1
        plan.steps[0].output = f"Scoped project {project_dir.name} for objective."
        self._memory.append_task_event(job_id, "step_finished", "Coordinator scoped project.", agent_role="coordinator")

        # Step 2 & 3: Coding Agent + Test Agent via CodingEngine.run_model_driven_task
        cres: CodingWorkflowResult = self._planner._coding.run_model_driven_task(  # noqa: SLF001
            project_dir=project_dir,
            objective=objective,
            model_fn=lambda prompt, attempt, err: patch_generator(plan.steps[1], attempt, err),
            max_repairs=2,
        )
        for att in cres.attempts:
            self._memory.record_task_attempt(
                attempt_id=f"att_{uuid.uuid4().hex[:10]}",
                job_id=job_id,
                step_id=plan.steps[1].step_id,
                attempt_num=att.attempt,
                agent_role="coding",
                model_id=self._agents.get("coding").model_id if self._agents.get("coding") else "coding",
                output=att.diff,
                verified=att.passed,
                error=None if att.passed else att.test_output[:300],
                tool_calls=["patch_candidate", "run_tests"],
            )

        if not cres.ok:
            plan.steps[1].status = TaskStatus.FAILED
            plan.steps[1].last_error = cres.error
            plan.completed = False
            plan.status = TaskStatus.FAILED
            plan.error_code = ErrorCode.VERIFICATION_FAILED
            plan.verification = cres.verification
            plan.verification_summary = cres.error or "Coding tests failed."
            return plan

        plan.steps[1].status = TaskStatus.COMPLETED
        plan.steps[1].attempts = len(cres.attempts)
        plan.steps[1].output = cres.diff
        plan.steps[2].status = TaskStatus.COMPLETED
        plan.steps[2].attempts = 1
        plan.steps[2].output = cres.test_output
        self._memory.append_task_event(job_id, "step_finished", "Coding & Test Agents verified patch.", agent_role="test")

        # Step 4: Review Agent
        rev = ReviewAgent.review_diff(objective, cres.diff, cres.changed_files)
        if len(plan.steps) > 3:
            plan.steps[3].status = TaskStatus.COMPLETED if rev.verified else TaskStatus.FAILED
            plan.steps[3].attempts = 1
            plan.steps[3].output = rev.summary

        # Save downloadable diff artifact
        art_id = f"art_{uuid.uuid4().hex[:10]}"
        self._memory.save_artifact(
            artifact_id=art_id,
            job_id=job_id,
            workspace_id=workspace_id,
            owner_id=owner_id,
            name=f"{cres.changed_files[0]}.patch" if cres.changed_files else "patch.diff",
            artifact_type="diff",
            content=cres.diff,
            verified=bool(cres.verification.verified and rev.verified),
            project_id=project_id,
        )

        plan.completed = bool(cres.verification.verified and rev.verified)
        plan.status = TaskStatus.COMPLETED if plan.completed else TaskStatus.FAILED
        plan.result_output = cres.diff
        plan.verification = cres.verification
        plan.verification_summary = f"{cres.verification.summary} {rev.summary}"
        return plan


    def submit_async(
        self,
        objective: str,
        owner_id: str = "system",
        workspace_id: str = "default",
        project_id: str = "",
        patch_generator: Optional[Callable[..., tuple[str, str, Optional[list[str]]]]] = None,
        project_dir: Optional[Path] = None,
        idempotency_key: str = "",
        execution_mode: str = "local",
        data_class: str = "local_only",
        is_offline: bool = False,
        wait_timeout_sec: float = 10.0,
        attachment_refs: Optional[list[dict[str, Any]]] = None,
        workflow_spec: Optional[dict[str, Any]] = None,
    ) -> str:
        """Persist queued task, return job_id immediately, and execute in background thread."""
        import threading
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        planned_steps = self._coordinator.build_plan(objective, has_project=project_dir is not None)
        validate_step_dag(planned_steps)
        kind_map = {"test": "verify", "coding": "code", "code_exec": "code"}
        legacy_steps = [
            MilestoneStep(step_id=s.step_id, description=s.description, kind=kind_map.get(s.kind, s.kind), status=TaskStatus.QUEUED)
            for s in planned_steps
        ]
        plan = ExecutionPlan(objective=objective, steps=legacy_steps, status=TaskStatus.QUEUED)
        self._persist(job_id, owner_id, workspace_id, plan, project_id=project_id, idempotency_key=idempotency_key, execution_mode=execution_mode, data_class=data_class, is_offline=is_offline)
        self._memory.update_job_structured_inputs(
            job_id,
            json.dumps(list(attachment_refs or []), ensure_ascii=False),
            json.dumps(dict(workflow_spec or {}), ensure_ascii=False),
        )
        self._memory.append_task_event(job_id, "job_queued", f"Queued background task '{objective[:60]}'", agent_role="coordinator")

        def _worker() -> None:
            claimed, gen = self._memory.claim_job_lease(job_id, worker_id="bg_worker_1", lease_seconds=120.0)
            if not claimed:
                return
            plan.status = TaskStatus.RUNNING
            self._persist(job_id, owner_id, workspace_id, plan, project_id=project_id)
            self._memory.append_task_event(job_id, "job_running", f"Background worker claimed lease gen={gen}", agent_role="coordinator")
            if attachment_refs or workflow_spec:
                try:
                    handled, wf_out, wf_arts, wf_ver = self._verify_and_run_structured_workflow(
                        job_id, owner_id, workspace_id, objective, list(attachment_refs or []), dict(workflow_spec or {}), is_offline=is_offline
                    )
                    if handled:
                        self._memory.commit_fenced_result(
                            job_id=job_id,
                            generation=gen,
                            status=TaskStatus.COMPLETED,
                            result_output=wf_out,
                            verification_json=json.dumps(wf_ver, ensure_ascii=False),
                            error_code=ErrorCode.NONE,
                        )
                        self._memory.append_task_event(job_id, "job_finished", "Structured attachment workflow completed.", agent_role="coordinator", payload={"status": TaskStatus.COMPLETED, "artifacts": wf_arts})
                        return
                except Exception as exc:
                    self._memory.commit_fenced_result(
                        job_id=job_id,
                        generation=gen,
                        status=TaskStatus.FAILED,
                        result_output=str(exc),
                        verification_json=json.dumps({"verified": False, "method": "none", "summary": str(exc)}),
                        error_code=ErrorCode.TOOL_ERROR,
                    )
                    return
            if execution_mode in ("private_pool", "public_pool") and self._compute_coordinator is not None:
                import time as _t
                dc = "trusted_private" if execution_mode == "private_pool" else "public_shareable"
                if data_class in ("trusted_private", "public_shareable"):
                    dc = data_class
                d_task = self._compute_coordinator.submit_task(
                    task_id=job_id,
                    owner_id=owner_id,
                    data_class=dc,
                    workload_type="math_eval",
                    payload={"prompt": objective},
                )
                deadline = _t.time() + wait_timeout_sec
                while _t.time() < deadline:
                    cur_t = self._compute_coordinator.get_task(job_id)
                    if cur_t and cur_t.status in ("completed", "failed"):
                        break
                    _t.sleep(0.02)
                cur_t = self._compute_coordinator.get_task(job_id)
                if cur_t and cur_t.status == "completed" and cur_t.verified:
                    res_text = str((cur_t.result or {}).get("result_text", ""))
                    self._memory.record_task_attempt(
                        attempt_id=f"att_{uuid.uuid4().hex[:10]}",
                        job_id=job_id,
                        step_id="remote_worker_exec",
                        attempt_num=cur_t.attempts,
                        agent_role="math_data",
                        model_id=f"worker:{cur_t.assigned_worker}",
                        output=res_text,
                        verified=True,
                    )
                    self._memory.commit_fenced_result(
                        job_id=job_id,
                        generation=gen,
                        status=TaskStatus.COMPLETED,
                        result_output=res_text,
                        verification_json=json.dumps({"verified": True, "method": "remote_worker_independent", "summary": f"Executed on worker {cur_t.assigned_worker} (gen={cur_t.lease_generation})."}),
                    )
                    self._memory.append_task_event(
                        job_id, "job_finished", f"Remote worker {cur_t.assigned_worker} completed task.",
                        agent_role="math_data", payload={"status": TaskStatus.COMPLETED, "worker": cur_t.assigned_worker, "verified": True},
                    )
                    return
                res_plan = ExecutionPlan(objective=objective, completed=False, status=TaskStatus.TIMED_OUT, error_code=ErrorCode.EXECUTION_TIMEOUT)
            elif any(s.kind == "coding" for s in planned_steps) and patch_generator is not None and project_dir is not None:
                res_plan = self._execute_multi_agent_coding(
                    job_id, objective, planned_steps, plan, patch_generator, project_dir, owner_id, workspace_id, project_id, ""
                )
            else:
                res_plan = self._planner.run_plan(
                    plan, patch_generator=patch_generator, project_dir=project_dir, owner_id=owner_id, workspace_id=workspace_id
                )
            self._memory.commit_fenced_result(
                job_id=job_id,
                generation=gen,
                status=res_plan.status,
                result_output=res_plan.result_output,
                verification_json=json.dumps(asdict(res_plan.verification), ensure_ascii=False),
                error_code=res_plan.error_code,
            )
            self._memory.append_task_event(
                job_id, "job_finished", f"Background task finished status={res_plan.status}",
                agent_role="coordinator", payload={"status": res_plan.status, "verified": res_plan.verification.verified},
            )

        self._bg_pool.submit(_worker)
        return job_id

    def delegate_child_task(
        self,
        parent_job_id: str,
        objective: str,
        owner_id: str,
        workspace_id: str,
        budget_tokens: int = 10000,
        budget_cost_usd: float = 0.25,
        patch_generator: Optional[Callable[..., tuple[str, str, Optional[list[str]]]]] = None,
        project_dir: Optional[Path] = None,
    ) -> tuple[str, ExecutionPlan]:
        parent = self._memory.get_job(parent_job_id, owner_id=owner_id)
        if not parent:
            raise PermissionError("Parent job not found or unauthorized.")
        if str(parent["workspace_id"]) != workspace_id:
            raise PermissionError("Child task cannot expand outside parent workspace.")
        rem_tokens = int(parent.get("budget_tokens", 50000)) - int(parent.get("spent_tokens", 0))
        rem_cost = float(parent.get("budget_cost_usd", 1.0)) - float(parent.get("spent_cost_usd", 0.0))
        if budget_tokens > rem_tokens or budget_cost_usd > rem_cost:
            raise ValueError(f"BUDGET_EXCEEDED: requested ({budget_tokens}, ${budget_cost_usd}) > remaining ({rem_tokens}, ${rem_cost}).")

        return self.submit_and_run(
            objective=objective,
            owner_id=owner_id,
            workspace_id=workspace_id,
            project_id=str(parent.get("project_id", "")),
            parent_job_id=parent_job_id,
            patch_generator=patch_generator,
            project_dir=project_dir,
            budget_tokens=budget_tokens,
            budget_cost_usd=budget_cost_usd,
            delegation_depth=1,
        )

    def steer_job(self, job_id: str, user_id: str, instruction: str) -> dict[str, Any]:
        """Record user steering/correction, increment revision, and invalidate stale artifacts."""
        job = self._memory.get_job(job_id, owner_id=user_id)
        if not job:
            raise PermissionError("Job not found or unauthorized.")
        new_rev = int(job.get("revision", 1)) + 1
        self._memory.add_task_revision(job_id, new_rev, user_id, instruction)
        self._memory.upsert_job_v2(
            job_id=job_id,
            owner_id=str(job["owner_id"]),
            workspace_id=str(job["workspace_id"]),
            objective=f"{job['objective']} [Revision {new_rev}: {instruction}]",
            status=TaskStatus.QUEUED,
            project_id=str(job.get("project_id", "")),
            parent_job_id=str(job.get("parent_job_id", "")),
            revision=new_rev,
            error_code=None,
            result_output="",
            steps_json=str(job.get("steps_json", "[]")),
            artifacts_json="[]",
            verification_json=json.dumps({"verified": False, "method": "none", "summary": "Invalidated by user steering"}),
        )
        self._memory.append_task_event(
            job_id, "user_steering", f"Revision {new_rev}: {instruction}",
            agent_role="user", payload={"revision": new_rev, "instruction": instruction},
        )
        return {"job_id": job_id, "revision": new_rev, "status": TaskStatus.QUEUED}

    def pause_job(self, job_id: str, owner_id: str) -> bool:
        self._paused_jobs.add(job_id)
        job = self._memory.get_job(job_id, owner_id=owner_id)
        if not job:
            return False
        self._memory.upsert_job_v2(
            job_id=job_id, owner_id=owner_id, workspace_id=str(job["workspace_id"]),
            objective=str(job["objective"]), status=TaskStatus.PAUSED,
            revision=int(job.get("revision", 1)),
            steps_json=str(job.get("steps_json", "[]")),
        )
        self._memory.append_task_event(job_id, "job_paused", "Task paused by user.", agent_role="user")
        return True

    def resume_job(self, job_id: str, owner_id: str) -> bool:
        self._paused_jobs.discard(job_id)
        job = self._memory.get_job(job_id, owner_id=owner_id)
        if not job:
            return False
        self._memory.upsert_job_v2(
            job_id=job_id, owner_id=owner_id, workspace_id=str(job["workspace_id"]),
            objective=str(job["objective"]), status=TaskStatus.QUEUED,
            revision=int(job.get("revision", 1)),
            steps_json=str(job.get("steps_json", "[]")),
        )
        self._memory.append_task_event(job_id, "job_resumed", "Task resumed by user.", agent_role="user")
        return True

    def cancel_job(self, job_id: str, owner_id: str) -> bool:
        self._cancelled_jobs.add(job_id)
        job = self._memory.get_job(job_id, owner_id=owner_id)
        if not job:
            return False
        if job["status"] in (TaskStatus.QUEUED, TaskStatus.RUNNING, TaskStatus.PAUSED, TaskStatus.AWAITING_INPUT):
            self._memory.upsert_job_v2(
                job_id=job_id, owner_id=owner_id, workspace_id=str(job["workspace_id"]),
                objective=str(job["objective"]), status=TaskStatus.CANCELLED,
                revision=int(job.get("revision", 1)),
                result_output=str(job.get("result_output", "")),
                steps_json=str(job.get("steps_json", "[]")),
            )
            self._memory.append_task_event(job_id, "job_cancelled", "Task cancelled; cascading to child tasks.", agent_role="user")
        # Cascade cancellation to child tasks
        for child in self._memory.list_child_jobs(job_id):
            self.cancel_job(str(child["job_id"]), owner_id=str(child["owner_id"]))
        return True

    def get_events(self, job_id: str, after_seq: int = 0) -> list[dict[str, Any]]:
        return self._memory.get_task_events(job_id, after_seq=after_seq)

    def get_job(self, job_id: str, owner_id: str) -> dict[str, Any] | None:
        return self._memory.get_job(job_id, owner_id=owner_id)

    def list_jobs(self, owner_id: str, workspace_id: str | None = None) -> list[dict[str, Any]]:
        return self._memory.list_jobs(owner_id=owner_id, workspace_id=workspace_id)


    def recover_and_resume_queued_jobs(self, owner_id: str | None = None) -> list[str]:
        """Re-dispatch durable queued jobs with full persisted project, policy, offline, and mode context."""
        resumed: list[str] = []
        jobs = self._memory.list_jobs(owner_id=owner_id, limit=50) if owner_id else self._memory.list_all_queued_jobs(limit=50)
        for job in jobs:
            if job.get("status") == TaskStatus.QUEUED:
                jid = str(job["job_id"])
                obj = str(job["objective"])
                own = str(job.get("owner_id", "system"))
                ws = str(job.get("workspace_id", "default"))
                pid = str(job.get("project_id", ""))
                offline = bool(job.get("is_offline", 0))
                emode = str(job.get("execution_mode", "local"))
                att_refs = json.loads(str(job.get("attachment_refs_json") or "[]"))
                wf_spec = json.loads(str(job.get("workflow_json") or "{}"))
                def _reexec(j=jid, o=obj, ow=own, w=ws, p=pid, off=offline, em=emode, ar=att_refs, wf=wf_spec) -> None:
                    claimed, gen = self._memory.claim_job_lease(j, worker_id="recovery_worker_1", lease_seconds=120.0)
                    if not claimed:
                        return
                    try:
                        proj_path = None
                        pgen = None
                        if not self._memory.is_workspace_member(ow, w):
                            raise PermissionError("Workspace membership revoked before recovery.")
                        if p:
                            prec = self._memory.get_project(p)
                            if not prec or str(prec.get("workspace_id")) != w:
                                raise PermissionError("Project access revoked before recovery.")
                            if prec.get("repo_path"):
                                proj_path = Path(str(prec["repo_path"])).resolve()
                                if self._patch_gen_factory is not None:
                                    pgen = self._patch_gen_factory(proj_path, is_offline=off)
                        if ar or wf:
                            handled, wf_out, wf_arts, wf_ver = self._verify_and_run_structured_workflow(j, ow, w, o, ar, wf, is_offline=off)
                            if handled:
                                self._memory.commit_fenced_result(
                                    job_id=j, generation=gen, status=TaskStatus.COMPLETED,
                                    result_output=wf_out, verification_json=json.dumps(wf_ver, ensure_ascii=False),
                                    error_code=ErrorCode.NONE,
                                )
                                return
                        planned = self._coordinator.build_plan(o, has_project=proj_path is not None)
                        kind_map = {"test": "verify", "coding": "code", "code_exec": "code"}
                        steps = [MilestoneStep(s.step_id, s.description, kind_map.get(s.kind, s.kind), TaskStatus.QUEUED) for s in planned]
                        plan = ExecutionPlan(objective=o, steps=steps, status=TaskStatus.RUNNING)
                        if any(s.kind == "coding" for s in planned) and pgen is not None and proj_path is not None:
                            res_plan = self._execute_multi_agent_coding(j, o, planned, plan, pgen, proj_path, ow, w, p, "")
                        else:
                            res_plan = self._planner.run_plan(plan, patch_generator=pgen, project_dir=proj_path, owner_id=ow, workspace_id=w)
                        self._memory.commit_fenced_result(
                            job_id=j,
                            generation=gen,
                            status=res_plan.status,
                            result_output=res_plan.result_output,
                            verification_json=json.dumps(asdict(res_plan.verification), ensure_ascii=False),
                            error_code=res_plan.error_code,
                        )
                    except Exception as exc:
                        self._memory.commit_fenced_result(
                            job_id=j,
                            generation=gen,
                            status=TaskStatus.FAILED,
                            result_output=str(exc),
                            verification_json=json.dumps({"verified": False, "method": "none", "summary": str(exc)}),
                            error_code=ErrorCode.TOOL_ERROR,
                        )
                self._bg_pool.submit(_reexec)
                resumed.append(jid)
        return resumed

    def recover_on_startup(self) -> int:
        return self._memory.recover_interrupted_jobs()

    def _persist(
        self,
        job_id: str,
        owner_id: str,
        workspace_id: str,
        plan: ExecutionPlan,
        project_id: str = "",
        parent_job_id: str = "",
        budget_tokens: int = 50000,
        budget_cost_usd: float = 1.0,
        idempotency_key: str = "",
        execution_mode: str = "local",
        data_class: str = "local_only",
        is_offline: bool = False,
    ) -> None:
        self._memory.upsert_job_v2(
            job_id=job_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
            objective=plan.objective,
            status=plan.status,
            project_id=project_id,
            parent_job_id=parent_job_id,
            error_code=plan.error_code,
            result_output=plan.result_output,
            steps_json=json.dumps([asdict(s) for s in plan.steps], ensure_ascii=False),
            artifacts_json="[]",
            verification_json=json.dumps(asdict(plan.verification), ensure_ascii=False),
            budget_tokens=budget_tokens,
            budget_cost_usd=budget_cost_usd,
            idempotency_key=idempotency_key,
        )

    def _verify_and_run_structured_workflow(
        self,
        job_id: str,
        owner_id: str,
        workspace_id: str,
        objective: str,
        attachment_refs: list[dict[str, Any]],
        workflow_spec: dict[str, Any],
        is_offline: bool = False,
    ) -> tuple[bool, str, list[str], dict[str, Any]]:
        resolved_paths: list[Path] = []
        for ref in attachment_refs:
            if self._attachments is None:
                raise RuntimeError('Attachment store unavailable.')
            rec = self._attachments.get_authorized(str(ref['attachment_id']), workspace_id=workspace_id, expected_kind='attachment')
            if ref.get('sha256') and rec.sha256 != ref['sha256']:
                raise PermissionError(f"Attachment version mismatch for {rec.file_id}")
            resolved_paths.append(rec.storage_path)
        wf_type = str(workflow_spec.get('type', '')).strip()
        req_caps = list(workflow_spec.get('required_capabilities', []))
        ocr_lang = workflow_spec.get('ocr_lang')
        if wf_type == 'document' and ocr_lang and not req_caps:
            import shutil as _shutil
            if not _shutil.which('tesseract'):
                req_caps.append({'capability_id': 'ocr_tesseract', 'probe_kind': 'binary'})
            req_caps.append({'capability_id': f'ocr_lang_{ocr_lang}', 'probe_kind': 'ocr_lang', 'language': str(ocr_lang)})
        elif wf_type == 'media' and not req_caps:
            req_caps = [{'capability_id': 'ffmpeg', 'probe_kind': 'binary'}]

        provisioned_handles: dict[str, Any] = {}
        if req_caps and self._dep_manager is not None:
            from core.dependency_manager import CapabilityRequirement
            for rc in req_caps:
                if job_id in self._cancelled_jobs:
                    raise RuntimeError('Task cancelled during dependency provisioning.')
                req_obj = CapabilityRequirement(**rc)
                prov = self._dep_manager.provision(
                    req_obj,
                    originating_job_id=job_id,
                    resolver_fn=(self._dep_resolver.resolve if self._dep_resolver else None),
                    is_offline=is_offline,
                    is_cancelled_fn=lambda j=job_id: j in self._cancelled_jobs,
                )
                for msg in prov.get('messages', []):
                    self._memory.append_task_event(job_id, 'dep_provisioning', msg, agent_role='coordinator')
                if not prov.get('ok'):
                    raise RuntimeError(f"Dependency provisioning {prov.get('state')}: {prov.get('error')}")
                if prov.get('handle') is not None:
                    provisioned_handles[req_obj.capability_id] = prov['handle']
            self._memory.append_task_event(
                job_id,
                'job_resumed',
                f"[job_resumed] Resumed job {job_id} with verified capability handle(s): {sorted(provisioned_handles.keys())}",
                agent_role='coordinator',
            )

        if wf_type == 'document' and self._doc_engine is not None and resolved_paths:
            tessdata_dir = None
            tesseract_cmd = None
            if self._dep_manager is not None:
                lang_key = f"ocr_lang_{ocr_lang}" if ocr_lang else 'ocr_lang_fas'
                lang_handle = provisioned_handles.get(lang_key) or self._dep_manager.get_handle(lang_key)
                if lang_handle and lang_handle.data_paths.get('tessdata_dir'):
                    tessdata_dir = lang_handle.data_paths['tessdata_dir']
                bin_handle = provisioned_handles.get('ocr_tesseract') or self._dep_manager.get_handle('ocr_tesseract')
                if bin_handle and bin_handle.executable_path:
                    tesseract_cmd = str(bin_handle.executable_path)
            doc = self._doc_engine.ingest(
                resolved_paths[0],
                workspace_id=workspace_id,
                ocr_lang=ocr_lang,
                tessdata_dir=tessdata_dir,
                tesseract_cmd=tesseract_cmd,
            )
            op = str(workflow_spec.get('operation', 'qa'))
            if op == 'qa':
                res = self._doc_engine.answer_question(doc, str(workflow_spec.get('question') or objective))
                return bool(res.get('answered')), json.dumps(res, ensure_ascii=False), [], {'verified': bool(res.get('citations_verified')), 'method': 'document_citations', 'summary': 'Document Q&A with verified citations'}
            res = self._doc_engine.summarize(doc)
            return True, json.dumps(res, ensure_ascii=False), [], {'verified': True, 'method': 'document_summary', 'summary': 'Multi-page document summary'}
        if wf_type == 'spreadsheet' and self._sheet_engine is not None and resolved_paths:
            with tempfile.TemporaryDirectory() as td:
                out_x = Path(td) / 'work_processed.xlsx'
                out_obj = self._sheet_engine.run_pipeline(
                    file_path=resolved_paths[0],
                    left_sheet=str(workflow_spec.get('left_sheet', '')),
                    right_sheet=str(workflow_spec.get('right_sheet', '')),
                    on_key=str(workflow_spec.get('on_key', '')),
                    out_path=out_x,
                    how=str(workflow_spec.get('how', 'inner')),
                    dedup_cols=list(workflow_spec.get('dedup_cols', [])),
                    keep=str(workflow_spec.get('keep', 'first')),
                    group_col=str(workflow_spec.get('group_col', '')),
                    value_col=str(workflow_spec.get('value_col', '')),
                    add_chart=bool(workflow_spec.get('add_chart', True)),
                )
                art = self._attachments.register_artifact(workspace_id, owner_id, 'work_processed.xlsx', out_x.read_bytes(), job_id=job_id)
            out_obj['artifact_id'] = art.file_id
            return True, json.dumps(out_obj, ensure_ascii=False), [art.file_id], {'verified': True, 'method': 'spreadsheet_pipeline_reopened', 'summary': 'Spreadsheet pipeline & reopened workbook verified'}
        if wf_type == 'media':
            import shutil as _shutil
            import subprocess as _subprocess
            ff_handle = provisioned_handles.get('ffmpeg') or (self._dep_manager.get_handle('ffmpeg') if self._dep_manager else None)
            ff_bin = str(ff_handle.executable_path) if (ff_handle and ff_handle.executable_path) else (_shutil.which('ffmpeg') or '')
            if not ff_bin:
                raise RuntimeError('FFmpeg capability handle unavailable.')
            with tempfile.TemporaryDirectory() as td:
                out_media = Path(td) / 'processed_output.wav'
                if resolved_paths:
                    cmd = [ff_bin, '-y', '-i', str(resolved_paths[0]), '-f', 'wav', str(out_media)]
                else:
                    cmd = [ff_bin, '-y', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=0.1', str(out_media)]
                proc = _subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                if proc.returncode != 0 or not out_media.exists() or out_media.stat().st_size == 0:
                    raise RuntimeError(f"FFmpeg media processing failed: {proc.stderr[:300]}")
                art = self._attachments.register_artifact(workspace_id, owner_id, 'processed_output.wav', out_media.read_bytes(), job_id=job_id) if self._attachments else None
                res_obj = {
                    'tool_used': ff_bin,
                    'managed_handle': ff_handle.version if ff_handle else 'system',
                    'output_bytes': out_media.stat().st_size,
                    'artifact_id': art.file_id if art else None,
                }
                return True, json.dumps(res_obj, ensure_ascii=False), ([art.file_id] if art else []), {'verified': True, 'method': 'ffmpeg_media_pipeline', 'summary': 'Managed FFmpeg processed media fixture'}
        return False, '', [], {}
