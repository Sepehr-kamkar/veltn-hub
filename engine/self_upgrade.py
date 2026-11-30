"""Safe staged self-programming & self-upgrade engine (/engine/self_upgrade.py)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from engine.self_healing import PatchResult, SelfHealingCICD
from firewall.supervisor import IndependentSupervisor
from memory.sqlite_memory import SQLiteMemoryEngine


@dataclass(frozen=True)
class UpgradeOutcome:
    success: bool
    target_module: str
    patch_result: PatchResult


class SafeSelfUpgradeEngine:
    """Allows OmniEdge-Nexus to stage, test, and activate preauthorized skill upgrades safely."""

    DEFAULT_PREAUTHORIZED_PREFIXES = ("skills/", "engine/skills/")

    def __init__(
        self,
        supervisor: IndependentSupervisor,
        cicd: SelfHealingCICD,
        memory: SQLiteMemoryEngine,
        preauthorized_prefixes: tuple[str, ...] = DEFAULT_PREAUTHORIZED_PREFIXES,
    ) -> None:
        self._supervisor = supervisor
        self._cicd = cicd
        self._memory = memory
        self._preauthorized_prefixes = preauthorized_prefixes

    def is_preauthorized_target(self, relative_target: str) -> bool:
        norm = relative_target.replace("\\", "/").lstrip("./")
        return any(norm.startswith(prefix) for prefix in self._preauthorized_prefixes)

    def propose_and_apply_upgrade(
        self,
        relative_target: str,
        new_code: str,
        upgrade_note: str,
        test_command: list[str] | None = None,
        timeout_seconds: int = 30,
        health_check: Optional[Callable[[], bool]] = None,
        owner_id: str = "system",
        enforce_skill_scope: bool = False,
    ) -> UpgradeOutcome:
        if enforce_skill_scope and not self.is_preauthorized_target(relative_target):
            self._supervisor.record_audit("self_upgrade_scope_denied", {"target": relative_target, "owner_id": owner_id})
            return UpgradeOutcome(
                success=False,
                target_module=relative_target,
                patch_result=PatchResult(
                    promoted=False,
                    rolled_back=False,
                    reason=f"Target '{relative_target}' is outside preauthorized skill scope {self._preauthorized_prefixes}.",
                ),
            )

        result = self._cicd.apply_and_verify(
            relative_target=relative_target,
            new_content=new_code,
            test_command=test_command,
            timeout_seconds=timeout_seconds,
            health_check=health_check,
        )
        if result.promoted:
            self._memory.add(
                tier="skill",
                title=f"Self-Upgrade: {relative_target}",
                content=upgrade_note,
                importance=0.85,
                is_pinned=True,
                tags=["self_upgrade", "verified"],
                owner_id=owner_id,
                shared=True,
                provenance="self_upgrade",
            )
        return UpgradeOutcome(
            success=result.promoted,
            target_module=relative_target,
            patch_result=result,
        )

    def run_bounded_improvement(
        self,
        relative_target: str,
        candidate_code: str,
        upgrade_note: str,
        heldout_test_cmd: list[str],
        model_id: str = "local_quantized",
        owner_id: str = "system",
        timeout_seconds: int = 30,
    ) -> UpgradeOutcome:
        """Compare baseline vs candidate on held-out checks, promote only within preauthorized skill scope, and audit."""
        if not self.is_preauthorized_target(relative_target):
            self._supervisor.record_audit("self_upgrade_scope_denied", {"target": relative_target, "owner_id": owner_id})
            return UpgradeOutcome(
                success=False,
                target_module=relative_target,
                patch_result=PatchResult(
                    promoted=False,
                    rolled_back=False,
                    reason=f"Target '{relative_target}' is outside preauthorized skill scope {self._preauthorized_prefixes}.",
                ),
            )
        outcome = self.propose_and_apply_upgrade(
            relative_target=relative_target,
            new_code=candidate_code,
            upgrade_note=f"[{model_id}] {upgrade_note}",
            test_command=heldout_test_cmd,
            timeout_seconds=timeout_seconds,
            owner_id=owner_id,
            enforce_skill_scope=True,
        )
        self._supervisor.record_audit(
            "bounded_skill_improvement",
            {
                "target": relative_target,
                "model_id": model_id,
                "promoted": outcome.success,
                "rolled_back": outcome.patch_result.rolled_back,
            },
        )
        return outcome

    def propose_and_apply_multifile_upgrade(
        self,
        candidate_files: dict[str, str],
        upgrade_note: str,
        test_command: list[str] | None = None,
        baseline_revision: str = "",
        timeout_seconds: int = 30,
        health_check: Optional[Callable[[], bool]] = None,
        owner_id: str = "system",
        enforce_skill_scope: bool = True,
    ) -> UpgradeOutcome:
        """Atomically apply, test, health-check, and (on failure) roll back a multi-file candidate change set."""
        import difflib
        import subprocess as _subprocess
        from pathlib import Path as _Path
        from engine.multifile_coding import compute_project_revision

        if not candidate_files:
            return UpgradeOutcome(
                success=False,
                target_module="",
                patch_result=PatchResult(promoted=False, rolled_back=False, reason="Empty candidate_files set."),
            )

        for rel in candidate_files:
            if enforce_skill_scope and not self.is_preauthorized_target(rel):
                self._supervisor.record_audit("self_upgrade_scope_denied", {"target": rel, "owner_id": owner_id})
                return UpgradeOutcome(
                    success=False,
                    target_module=rel,
                    patch_result=PatchResult(
                        promoted=False,
                        rolled_back=False,
                        reason=f"Target '{rel}' is outside preauthorized skill scope {self._preauthorized_prefixes}.",
                    ),
                )

        root = self._cicd._root.resolve()
        if baseline_revision:
            cur_rev = compute_project_revision(root)
            if cur_rev != baseline_revision:
                return UpgradeOutcome(
                    success=False,
                    target_module=",".join(sorted(candidate_files)),
                    patch_result=PatchResult(promoted=False, rolled_back=False, reason="STALE_CANDIDATE: baseline revision drifted before activation."),
                )

        backups: dict[str, Optional[str]] = {}
        diffs: list[str] = []
        try:
            for rel, new_content in candidate_files.items():
                target = (root / rel).resolve()
                if not str(target).startswith(str(root)):
                    raise PermissionError(f"Path traversal blocked: {rel}")
                old_txt = target.read_text(encoding="utf-8") if target.exists() else None
                backups[rel] = old_txt
                diffs.extend(
                    difflib.unified_diff(
                        (old_txt or "").splitlines(keepends=True),
                        new_content.splitlines(keepends=True),
                        fromfile=f"a/{rel}",
                        tofile=f"b/{rel}",
                    )
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(new_content, encoding="utf-8")

            if test_command:
                proc = _subprocess.run(test_command, cwd=str(root), capture_output=True, text=True, timeout=timeout_seconds)
                if proc.returncode != 0:
                    raise RuntimeError(f"Post-activation verification failed: {(proc.stdout + proc.stderr)[:400]}")

            if health_check is not None and not health_check():
                raise RuntimeError("Post-activation health check failed.")

            diff_str = "".join(diffs)
            self._memory.add(
                tier="skill",
                title=f"Self-Upgrade: {','.join(sorted(candidate_files))}",
                content=upgrade_note,
                importance=0.85,
                is_pinned=True,
                tags=["self_upgrade", "verified", "multifile"],
                owner_id=owner_id,
                shared=True,
                provenance="self_upgrade",
            )
            return UpgradeOutcome(
                success=True,
                target_module=",".join(sorted(candidate_files)),
                patch_result=PatchResult(promoted=True, rolled_back=False, reason="Multi-file candidate promoted and verified.", diff=diff_str),
            )
        except Exception as exc:
            for rel, old_txt in backups.items():
                target = (root / rel).resolve()
                if old_txt is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_text(old_txt, encoding="utf-8")
            return UpgradeOutcome(
                success=False,
                target_module=",".join(sorted(candidate_files)),
                patch_result=PatchResult(promoted=False, rolled_back=True, reason=str(exc), diff="".join(diffs)),
            )
