"""System Work workspace and bounded self-improvement lifecycle (/engine/system_work.py)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys


def _normalize_cmd(cmd: list[str]) -> list[str]:
    out = list(cmd)
    if out and out[0] in ("python3", "python") and (os.name == "nt" or not shutil.which(out[0])):
        out[0] = sys.executable
    return out
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from core.contracts import ErrorCode, TaskStatus
from engine.self_healing import SelfHealingCICD
from engine.self_upgrade import SafeSelfUpgradeEngine, UpgradeOutcome
from engine.task_engine import SharedTaskEngine
from firewall.supervisor import IndependentSupervisor
from memory.sqlite_memory import SQLiteMemoryEngine


SYSTEM_WORKSPACE_ID = "ws:system_work"


@dataclass(frozen=True)
class SystemWorkReport:
    job_id: str
    dedup_key: str
    deduplicated: bool
    baseline_passed: bool
    candidate_promoted: bool
    rolled_back: bool
    status: str
    reason: str
    upgrade_outcome: Optional[UpgradeOutcome] = None


class SystemWorkEngine:
    """Dedicated internal System Work engine isolated from private user workspaces."""

    def __init__(
        self,
        supervisor: IndependentSupervisor,
        memory: SQLiteMemoryEngine,
        task_engine: SharedTaskEngine,
        cicd: SelfHealingCICD,
        upgrader: SafeSelfUpgradeEngine,
    ) -> None:
        self._supervisor = supervisor
        self._memory = memory
        self._task_engine = task_engine
        self._cicd = cicd
        self._upgrader = upgrader
        self._seen_findings: dict[str, str] = {}
        self._memory.create_workspace(SYSTEM_WORKSPACE_ID, "system_admin")

    @staticmethod
    def compute_dedup_key(affected_skill: str, signature: str) -> str:
        raw = f"{affected_skill.strip()}::{signature.strip()}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def run_skill_improvement_task(
        self,
        actor_username: str,
        affected_skill: str,
        issue_signature: str,
        candidate_code: str,
        heldout_test_cmd: list[str],
        project_dir: Path,
        health_check: Optional[Callable[[], bool]] = None,
        model_id: str = "system_coding_agent",
    ) -> SystemWorkReport:
        """Execute full System Work lifecycle: deduplicate -> baseline -> isolated test -> scoped activation."""
        self._supervisor.verify_integrity()
        dedup_key = self.compute_dedup_key(affected_skill, issue_signature)
        if dedup_key in self._seen_findings:
            existing_job = self._seen_findings[dedup_key]
            return SystemWorkReport(
                job_id=existing_job,
                dedup_key=dedup_key,
                deduplicated=True,
                baseline_passed=False,
                candidate_promoted=False,
                rolled_back=False,
                status=TaskStatus.COMPLETED,
                reason=f"Deduplicated against existing System Task {existing_job}.",
            )

        heldout_test_cmd = _normalize_cmd(heldout_test_cmd)
        # 1. Measure baseline on held-out checks before touching anything
        base_proc = subprocess.run(heldout_test_cmd, cwd=str(project_dir), capture_output=True, text=True, timeout=20)
        baseline_passed = base_proc.returncode == 0

        # 2. Enforce preauthorized skill scope
        if not self._upgrader.is_preauthorized_target(affected_skill):
            self._supervisor.record_audit("system_work_scope_rejected", {"actor": actor_username, "skill": affected_skill})
            return SystemWorkReport(
                job_id="",
                dedup_key=dedup_key,
                deduplicated=False,
                baseline_passed=baseline_passed,
                candidate_promoted=False,
                rolled_back=False,
                status=TaskStatus.BLOCKED,
                reason=f"Target '{affected_skill}' requires manual administrator release (outside preauthorized skill scope).",
            )

        # 3. Record System Task in ws:system_work
        job_id = f"sys_{dedup_key}"
        self._seen_findings[dedup_key] = job_id
        self._memory.upsert_job_v2(
            job_id=job_id,
            owner_id=actor_username,
            workspace_id=SYSTEM_WORKSPACE_ID,
            objective=f"[System Work] Improve {affected_skill}: {issue_signature}",
            status=TaskStatus.RUNNING,
        )
        self._memory.append_task_event(
            job_id, "system_baseline_recorded",
            f"Baseline held-out check passed={baseline_passed} for {affected_skill}.",
            agent_role="test",
        )

        # 4. Run staged isolated test + atomic activation + health check + rollback
        outcome = self._upgrader.propose_and_apply_upgrade(
            relative_target=affected_skill,
            new_code=candidate_code,
            upgrade_note=f"[SystemWork:{model_id}] {issue_signature}",
            test_command=heldout_test_cmd,
            health_check=health_check,
            owner_id=actor_username,
            enforce_skill_scope=True,
        )

        final_status = (
            TaskStatus.COMPLETED if outcome.success
            else (TaskStatus.FAILED if outcome.patch_result.rolled_back else TaskStatus.FAILED)
        )
        self._memory.upsert_job_v2(
            job_id=job_id,
            owner_id=actor_username,
            workspace_id=SYSTEM_WORKSPACE_ID,
            objective=f"[System Work] Improve {affected_skill}: {issue_signature}",
            status=final_status,
            error_code=None if outcome.success else ErrorCode.VERIFICATION_FAILED,
            result_output=outcome.patch_result.diff,
        )
        self._memory.append_task_event(
            job_id, "system_activation_result",
            outcome.patch_result.reason,
            agent_role="review",
            payload={"promoted": outcome.success, "rolled_back": outcome.patch_result.rolled_back},
        )
        return SystemWorkReport(
            job_id=job_id,
            dedup_key=dedup_key,
            deduplicated=False,
            baseline_passed=baseline_passed,
            candidate_promoted=outcome.success,
            rolled_back=outcome.patch_result.rolled_back,
            status=final_status,
            reason=outcome.patch_result.reason,
            upgrade_outcome=outcome,
        )

    def plan_and_improve_skill(
        self,
        actor_username: str,
        affected_skill: str,
        issue_signature: str,
        project_dir: Path,
        heldout_test_cmd: list[str],
        edit_generator: Callable[[int, str], list[Any]],
        multifile_runner: Any,
        dep_manager: Any = None,
        prerequisites: Optional[list[Any]] = None,
        health_check: Optional[Callable[[], bool]] = None,
        model_id: str = "configured_model",
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        """Full self-programming loop: detect -> plan -> provision -> model multi-file repair -> isolated test -> activate/rollback."""
        self._supervisor.verify_integrity()
        dedup_key = self.compute_dedup_key(affected_skill, issue_signature)
        if dedup_key in self._seen_findings:
            return {"job_id": self._seen_findings[dedup_key], "deduplicated": True, "status": TaskStatus.COMPLETED}

        if not self._upgrader.is_preauthorized_target(affected_skill):
            self._supervisor.record_audit("system_work_scope_rejected", {"actor": actor_username, "skill": affected_skill})
            return {"job_id": "", "status": TaskStatus.BLOCKED, "reason": f"Target '{affected_skill}' outside preauthorized skill scope."}

        job_id = f"sys_{dedup_key}"
        self._seen_findings[dedup_key] = job_id
        self._memory.upsert_job_v2(
            job_id=job_id,
            owner_id=actor_username,
            workspace_id=SYSTEM_WORKSPACE_ID,
            objective=f"[System Work Plan] {affected_skill}: {issue_signature}",
            status=TaskStatus.RUNNING,
        )

        heldout_test_cmd = _normalize_cmd(heldout_test_cmd)
        # 1. Baseline check
        base_proc = subprocess.run(heldout_test_cmd, cwd=str(project_dir), capture_output=True, text=True, timeout=20)
        baseline_passed = base_proc.returncode == 0

        # 2. Structured plan
        plan_obj = {
            "affected_skill": affected_skill,
            "files_to_change": [affected_skill],
            "prerequisites": [getattr(p, "capability_id", str(p)) for p in (prerequisites or [])],
            "verification_steps": [" ".join(heldout_test_cmd)],
            "rollback_conditions": ["post_activation_health_check == False"],
        }
        self._memory.append_task_event(job_id, "system_plan_created", json.dumps(plan_obj), agent_role="coordinator")

        # 3. Provision prerequisites if any
        if dep_manager is not None and prerequisites:
            for req in prerequisites:
                prov = dep_manager.provision(req, originating_job_id=job_id)
                if not prov.get("ok"):
                    self._memory.upsert_job_v2(job_id, actor_username, SYSTEM_WORKSPACE_ID, f"[System Work Plan] {affected_skill}", TaskStatus.FAILED, error_code=ErrorCode.TOOL_UNAVAILABLE)
                    return {"job_id": job_id, "status": TaskStatus.FAILED, "reason": f"Prerequisite failed: {prov.get('error')}", "plan": plan_obj}

        # 4. Run model-driven multi-file candidate generation + diagnostic repair in isolated worker
        mf_res = multifile_runner.run_multi_file_repair(
            project_dir=project_dir,
            test_command=heldout_test_cmd,
            edit_generator=edit_generator,
            max_attempts=max_attempts,
            apply_if_passed=False,
        )
        if mf_res.status != TaskStatus.COMPLETED:
            self._memory.upsert_job_v2(job_id, actor_username, SYSTEM_WORKSPACE_ID, f"[System Work Plan] {affected_skill}", TaskStatus.FAILED, error_code=mf_res.error_code, result_output=mf_res.test_output)
            return {"job_id": job_id, "status": TaskStatus.FAILED, "reason": "Candidate failed independent verification.", "attempts": mf_res.attempts, "plan": plan_obj, "model_id": model_id}

        # 5. Freeze & use exact tested multi-file candidate artifact (never re-invoke edit_generator after tests pass)
        frozen_files = dict(mf_res.candidate_files_content)
        if not frozen_files or affected_skill not in frozen_files:
            return {"job_id": job_id, "status": TaskStatus.FAILED, "reason": "No frozen candidate content for affected_skill.", "plan": plan_obj}
        tested_digest = mf_res.candidate_digest or hashlib.sha256(frozen_files[affected_skill].encode("utf-8")).hexdigest()

        outcome = self._upgrader.propose_and_apply_multifile_upgrade(
            candidate_files=frozen_files,
            upgrade_note=f"[SystemWork:{model_id}] {issue_signature}",
            test_command=heldout_test_cmd,
            baseline_revision=mf_res.baseline_revision,
            health_check=health_check,
            owner_id=actor_username,
            enforce_skill_scope=True,
        )
        ah = hashlib.sha256()
        for rel_f in sorted(frozen_files):
            fp = project_dir / rel_f
            if fp.exists():
                ah.update(rel_f.encode("utf-8"))
                ah.update(fp.read_text(encoding="utf-8", errors="replace").encode("utf-8"))
        activated_digest = ah.hexdigest()
        digests_match = bool(outcome.success and tested_digest == activated_digest)

        final_status = TaskStatus.COMPLETED if (outcome.success and digests_match) else TaskStatus.FAILED
        self._memory.upsert_job_v2(
            job_id=job_id,
            owner_id=actor_username,
            workspace_id=SYSTEM_WORKSPACE_ID,
            objective=f"[System Work Plan] {affected_skill}: {issue_signature}",
            status=final_status,
            error_code=None if final_status == TaskStatus.COMPLETED else ErrorCode.VERIFICATION_FAILED,
            result_output=mf_res.unified_diff,
        )
        self._memory.append_task_event(
            job_id,
            "system_lineage_recorded",
            f"Candidate {tested_digest[:12]} promoted={outcome.success} digests_match={digests_match} rolled_back={outcome.patch_result.rolled_back}",
            agent_role="review",
            payload={
                "baseline_revision": mf_res.baseline_revision,
                "tested_digest": tested_digest,
                "activated_digest": activated_digest,
                "isolation_backend": mf_res.isolation_backend,
                "attempts": mf_res.attempts,
                "model_id": model_id,
            },
        )
        return {
            "job_id": job_id,
            "status": final_status,
            "baseline_passed": baseline_passed,
            "attempts": mf_res.attempts,
            "model_id": model_id,
            "diff": mf_res.unified_diff,
            "tested_digest": tested_digest,
            "activated_digest": activated_digest,
            "digests_match": digests_match,
            "isolation_backend": mf_res.isolation_backend,
            "promoted": outcome.success and digests_match,
            "rolled_back": outcome.patch_result.rolled_back,
            "plan": plan_obj,
        }

    def trigger_on_benchmark_regression(
        self,
        actor_username: str,
        affected_skill: str,
        baseline_score: float,
        current_score: float,
        min_floor: float,
        project_dir: Path,
        heldout_test_cmd: list[str],
        edit_generator: Callable[[int, str], list[Any]],
        multifile_runner: Any,
        health_check: Optional[Callable[[], bool]] = None,
        model_id: str = "configured_model",
    ) -> dict[str, Any]:
        """Durable production trigger when a benchmark score regresses below baseline/floor."""
        if current_score >= baseline_score and current_score >= min_floor:
            return {"triggered": False, "reason": "No benchmark regression detected."}
        sig = f"benchmark_regression:{current_score:.3f}<min({baseline_score:.3f},{min_floor:.3f})"
        self._supervisor.record_audit("system_work_regression_triggered", {"skill": affected_skill, "signature": sig})
        res = self.plan_and_improve_skill(
            actor_username=actor_username,
            affected_skill=affected_skill,
            issue_signature=sig,
            project_dir=project_dir,
            heldout_test_cmd=heldout_test_cmd,
            edit_generator=edit_generator,
            multifile_runner=multifile_runner,
            health_check=health_check,
            model_id=model_id,
        )
        res["triggered"] = True
        return res

    def trigger_on_health_failure(
        self,
        actor_username: str,
        affected_skill: str,
        skill_health_fn: Callable[[], bool],
        project_dir: Path,
        heldout_test_cmd: list[str],
        edit_generator: Callable[[int, str], list[Any]],
        multifile_runner: Any,
        post_health_check: Optional[Callable[[], bool]] = None,
        model_id: str = "configured_model",
    ) -> dict[str, Any]:
        """Durable production trigger when a local skill health check fails."""
        if skill_health_fn():
            return {"triggered": False, "reason": "Skill health check passed."}
        sig = f"health_check_failed:{affected_skill}"
        self._supervisor.record_audit("system_work_health_triggered", {"skill": affected_skill, "signature": sig})
        res = self.plan_and_improve_skill(
            actor_username=actor_username,
            affected_skill=affected_skill,
            issue_signature=sig,
            project_dir=project_dir,
            heldout_test_cmd=heldout_test_cmd,
            edit_generator=edit_generator,
            multifile_runner=multifile_runner,
            health_check=post_health_check,
            model_id=model_id,
        )
        res["triggered"] = True
        return res
