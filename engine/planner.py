"""Evidence-driven autonomous goal decomposition & verified execution engine (/engine/planner.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from core.backends import BackendUnavailableError
from core.contracts import ErrorCode, TaskStatus, VerificationEvidence
from engine.coding_engine import CodingEngine
from engine.math_engine import MathEngine
from firewall.supervisor import IndependentSupervisor, PromptFirewall
from memory.sqlite_memory import SQLiteMemoryEngine
from sandbox.executor import SandboxExecutor


@dataclass
class MilestoneStep:
    step_id: str
    description: str
    kind: str  # "plan", "math", "code", "verify"
    status: str = TaskStatus.QUEUED
    attempts: int = 0
    last_error: Optional[str] = None
    output: Optional[str] = None
    tool_used: Optional[str] = None


@dataclass
class ExecutionPlan:
    objective: str
    steps: list[MilestoneStep] = field(default_factory=list)
    completed: bool = False
    status: str = TaskStatus.QUEUED
    error_code: Optional[str] = None
    result_output: str = ""
    verification: VerificationEvidence = field(
        default_factory=lambda: VerificationEvidence(verified=False, method="none", summary="Not executed")
    )
    verification_summary: str = ""


class AutonomousPlanner:
    """Decomposes objectives into typed steps and verifies real tool/execution outcomes (no placeholders)."""

    def __init__(
        self,
        supervisor: IndependentSupervisor,
        firewall: PromptFirewall,
        memory: SQLiteMemoryEngine,
        sandbox: SandboxExecutor,
        math_engine: Optional[MathEngine] = None,
        coding_engine: Optional[CodingEngine] = None,
        project_dir: Optional[Path] = None,
        max_retries_per_step: int = 2,
    ) -> None:
        self._supervisor = supervisor
        self._firewall = firewall
        self._memory = memory
        self._sandbox = sandbox
        self._math = math_engine or MathEngine()
        self._coding = coding_engine or CodingEngine(supervisor=supervisor, firewall=firewall)
        self._project_dir = project_dir
        self._max_retries = max_retries_per_step

    def decompose(self, objective: str) -> ExecutionPlan:
        verdict = self._firewall.inspect_input(objective)
        if not verdict.allowed:
            raise PermissionError(verdict.reason)
        self._supervisor.verify_integrity()

        is_math = self._math.looks_like_math(objective)
        exec_kind = "math" if is_math else "code"
        steps = [
            MilestoneStep(
                step_id="step_1_analyze",
                description=f"Validate objective and retrieve scoped context: {objective}",
                kind="plan",
                status=TaskStatus.QUEUED,
            ),
            MilestoneStep(
                step_id="step_2_execute",
                description=f"Execute objective via {exec_kind} tool",
                kind=exec_kind,
                status=TaskStatus.QUEUED,
            ),
            MilestoneStep(
                step_id="step_3_verify",
                description="Independently verify produced output against objective",
                kind="verify",
                status=TaskStatus.QUEUED,
            ),
        ]
        return ExecutionPlan(objective=objective, steps=steps, status=TaskStatus.QUEUED)

    def run_plan(
        self,
        plan: ExecutionPlan,
        code_generator: Optional[Callable[[MilestoneStep, int, Optional[str]], str]] = None,
        patch_generator: Optional[Callable[[MilestoneStep, int, Optional[str]], tuple[str, str, Optional[list[str]]]]] = None,
        project_dir: Optional[Path] = None,
        owner_id: str = "system",
        workspace_id: str = "default",
    ) -> ExecutionPlan:
        self._supervisor.verify_integrity()
        plan.status = TaskStatus.RUNNING
        context_hits = self._memory.search(
            plan.objective, limit=3, owner_id=owner_id, workspace_id=workspace_id, include_shared=True
        )
        target_project = project_dir or self._project_dir

        for step in plan.steps:
            if step.kind == "plan":
                step.attempts = 1
                step.output = f"Retrieved {len(context_hits)} scoped memory record(s)."
                step.status = TaskStatus.COMPLETED
                continue

            if step.kind == "math":
                step.attempts = 1
                step.tool_used = "MathEngine(SymPy)"
                sol = self._math.solve(plan.objective)
                if sol.ok and sol.verification.verified:
                    step.output = sol.result_text
                    step.status = TaskStatus.COMPLETED
                    plan.result_output = sol.result_text
                    plan.verification = sol.verification
                else:
                    step.status = TaskStatus.FAILED
                    step.last_error = sol.error or sol.verification.summary
                    plan.completed = False
                    plan.status = TaskStatus.FAILED
                    plan.error_code = ErrorCode.VERIFICATION_FAILED
                    plan.verification = sol.verification
                    plan.verification_summary = f"Math step failed: {step.last_error}"
                    return plan
                continue

            if step.kind == "code":
                if patch_generator is not None and target_project is not None:
                    last_err: Optional[str] = None
                    for attempt in range(1, self._max_retries + 2):
                        step.attempts = attempt
                        step.tool_used = "CodingEngine"
                        try:
                            rel_file, new_content, test_cmd = patch_generator(step, attempt, last_err)
                        except BackendUnavailableError as exc:
                            step.status = TaskStatus.FAILED
                            step.last_error = str(exc)
                            plan.completed = False
                            plan.status = TaskStatus.MODEL_UNAVAILABLE
                            plan.error_code = ErrorCode.MODEL_UNAVAILABLE
                            plan.verification_summary = str(exc)
                            return plan
                        cres = self._coding.apply_scoped_change(
                            project_dir=target_project,
                            relative_file=rel_file,
                            new_content=new_content,
                            independent_test_cmd=test_cmd,
                            apply_to_source_on_pass=True,
                        )
                        if cres.ok and cres.verification.verified:
                            step.output = f"Updated {rel_file}\n{cres.diff}\n{cres.test_output}".strip()
                            step.last_error = None
                            step.status = TaskStatus.COMPLETED
                            plan.result_output = step.output
                            plan.verification = cres.verification
                            break
                        last_err = cres.error or cres.test_output or "Independent coding tests failed."
                        step.last_error = last_err
                        self._supervisor.record_audit(
                            "planner_coding_retry",
                            {"step_id": step.step_id, "attempt": attempt, "error": last_err[:200]},
                        )
                    if step.status != TaskStatus.COMPLETED:
                        step.status = TaskStatus.FAILED
                        plan.completed = False
                        plan.status = TaskStatus.FAILED
                        plan.error_code = ErrorCode.VERIFICATION_FAILED
                        plan.verification = VerificationEvidence(False, "independent_tests", str(step.last_error))
                        plan.verification_summary = f"Failed at {step.step_id}: {step.last_error}"
                        return plan
                    continue

                if code_generator is None:
                    step.status = TaskStatus.FAILED
                    step.last_error = "No coding model or code generator configured for this objective."
                    plan.completed = False
                    plan.status = TaskStatus.MODEL_UNAVAILABLE
                    plan.error_code = ErrorCode.MODEL_UNAVAILABLE
                    plan.verification_summary = step.last_error
                    return plan

                last_err = None
                for attempt in range(1, self._max_retries + 2):
                    step.attempts = attempt
                    step.tool_used = "SandboxExecutor"
                    code = code_generator(step, attempt, last_err)
                    res = self._sandbox.run_python(code)
                    if res.allowed and res.exit_code == 0 and res.stdout.strip():
                        step.output = res.stdout.strip()
                        step.last_error = None
                        step.status = TaskStatus.COMPLETED
                        plan.result_output = step.output
                        plan.verification = VerificationEvidence(
                            verified=True,
                            method="sandbox_execution",
                            summary=f"Executed in isolated sandbox (exit_code=0, output={step.output[:80]}).",
                        )
                        break
                    last_err = res.blocked_reason or res.stderr or (
                        "Empty output" if res.exit_code == 0 else f"exit_code={res.exit_code}"
                    )
                    step.last_error = last_err
                    self._supervisor.record_audit(
                        "planner_step_retry",
                        {"step_id": step.step_id, "attempt": attempt, "error": last_err},
                    )
                if step.status != TaskStatus.COMPLETED:
                    step.status = TaskStatus.FAILED
                    plan.completed = False
                    plan.status = TaskStatus.FAILED
                    plan.error_code = ErrorCode.VERIFICATION_FAILED
                    plan.verification_summary = f"Failed at {step.step_id}: {step.last_error}"
                    return plan

            if step.kind == "verify":
                step.attempts = 1
                prior_ok = all(s.status == TaskStatus.COMPLETED for s in plan.steps if s.step_id != step.step_id)
                if prior_ok and plan.verification.verified and bool(plan.result_output.strip()):
                    step.status = TaskStatus.COMPLETED
                    step.output = plan.verification.summary
                else:
                    step.status = TaskStatus.FAILED
                    step.last_error = "Objective output lacked independent verification."
                    plan.completed = False
                    plan.status = TaskStatus.FAILED
                    plan.error_code = ErrorCode.VERIFICATION_FAILED
                    plan.verification_summary = step.last_error
                    return plan

        plan.completed = all(s.status == TaskStatus.COMPLETED for s in plan.steps)
        plan.status = TaskStatus.COMPLETED if plan.completed else TaskStatus.FAILED
        plan.verification_summary = plan.verification.summary
        if plan.completed:
            self._memory.add(
                tier="procedural",
                title=f"Plan: {plan.objective[:50]}",
                content=f"{plan.result_output} ({plan.verification_summary})",
                importance=0.8,
                tags=["engine", "verified_plan"],
                owner_id=owner_id,
                workspace_id=workspace_id,
                provenance="planner",
            )
        return plan
