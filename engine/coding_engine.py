"""Scoped coding workflow: project inspection, model-driven patching, unified diff, & independent behavioral tests."""

from __future__ import annotations

import difflib
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from core.contracts import VerificationEvidence
from firewall.supervisor import IndependentSupervisor, PromptFirewall
from sandbox.executor import SandboxExecutor


@dataclass(frozen=True)
class CodingAttempt:
    attempt: int
    relative_file: str
    diff: str
    test_exit_code: int
    test_output: str
    passed: bool


@dataclass(frozen=True)
class CodingWorkflowResult:
    ok: bool
    language: str
    build_system: str
    changed_files: tuple[str, ...]
    diff: str
    test_command: tuple[str, ...]
    test_exit_code: int
    test_output: str
    verification: VerificationEvidence
    error: str | None = None
    attempts: tuple[CodingAttempt, ...] = field(default=())


class CodingEngine:
    """Performs scoped project changes in a separate working copy and verifies with independent tests."""

    def __init__(self, supervisor: IndependentSupervisor, firewall: PromptFirewall) -> None:
        self._supervisor = supervisor
        self._firewall = firewall
        self._sandbox = SandboxExecutor(supervisor=supervisor, firewall=firewall)

    @staticmethod
    def detect_project(project_dir: Path) -> tuple[str, str, tuple[str, ...]]:
        if (project_dir / "pyproject.toml").exists() or list(project_dir.rglob("*.py")):
            return "python", "unittest", (sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v")
        if (project_dir / "Cargo.toml").exists():
            return "rust", "cargo", ("cargo", "test")
        if (project_dir / "package.json").exists():
            return "javascript", "npm", ("npm", "test")
        return "unknown", "none", ()

    @staticmethod
    def inspect_project_context(project_dir: Path, max_files: int = 8, max_chars_per_file: int = 2000) -> str:
        snippets: list[str] = []
        for path in sorted(project_dir.rglob("*.py"))[:max_files]:
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(project_dir)
            text = path.read_text(encoding="utf-8", errors="ignore")[:max_chars_per_file]
            snippets.append(f"--- {rel} ---\n{text}")
        return "\n\n".join(snippets)

    def apply_scoped_change(
        self,
        project_dir: Path,
        relative_file: str,
        new_content: str,
        independent_test_cmd: list[str] | None = None,
        apply_to_source_on_pass: bool = True,
    ) -> CodingWorkflowResult:
        self._supervisor.verify_integrity()
        verdict = self._firewall.inspect_code(new_content)
        if not verdict.allowed:
            return CodingWorkflowResult(
                ok=False,
                language="unknown",
                build_system="none",
                changed_files=(),
                diff="",
                test_command=(),
                test_exit_code=-1,
                test_output="",
                verification=VerificationEvidence(False, "none", verdict.reason),
                error=verdict.reason,
            )

        lang, build_sys, detected_cmd = self.detect_project(project_dir)
        cmd = tuple(independent_test_cmd) if independent_test_cmd else detected_cmd

        with tempfile.TemporaryDirectory(prefix="omniedge_code_wk_") as tmpdir:
            work_copy = Path(tmpdir) / "project"
            shutil.copytree(project_dir, work_copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))

            target = (work_copy / relative_file).resolve()
            if not str(target).startswith(str(work_copy.resolve())):
                raise PermissionError("Path traversal outside project working copy is forbidden.")

            old_text = target.read_text(encoding="utf-8") if target.exists() else ""
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_content, encoding="utf-8")

            diff_text = "".join(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_content.splitlines(keepends=True),
                    fromfile=f"a/{relative_file}",
                    tofile=f"b/{relative_file}",
                )
            )

            if not cmd:
                return CodingWorkflowResult(
                    ok=False, language=lang, build_system=build_sys, changed_files=(relative_file,),
                    diff=diff_text, test_command=(), test_exit_code=-1, test_output="",
                    verification=VerificationEvidence(False, "none", "No test runner detected"),
                    error="No independent test command available.",
                )

            sbx = self._sandbox.run_command(list(cmd), cwd=work_copy, timeout_seconds=30)
            if sbx.isolation_unavailable:
                return CodingWorkflowResult(
                    ok=False, language=lang, build_system=build_sys, changed_files=(relative_file,),
                    diff=diff_text, test_command=cmd, test_exit_code=-1, test_output=sbx.stderr,
                    verification=VerificationEvidence(False, "none", sbx.stderr),
                    error="ISOLATION_UNAVAILABLE",
                )
            out = (sbx.stdout + "\n" + sbx.stderr).strip()
            passed = (not sbx.timed_out) and sbx.exit_code == 0
            class _ProcProxy:
                returncode = sbx.exit_code
            proc = _ProcProxy()

            if passed and apply_to_source_on_pass:
                orig_target = (project_dir / relative_file).resolve()
                orig_target.parent.mkdir(parents=True, exist_ok=True)
                orig_target.write_text(new_content, encoding="utf-8")

            return CodingWorkflowResult(
                ok=passed,
                language=lang,
                build_system=build_sys,
                changed_files=(relative_file,),
                diff=diff_text,
                test_command=cmd,
                test_exit_code=proc.returncode,
                test_output=out,
                verification=VerificationEvidence(
                    verified=passed,
                    method="independent_tests",
                    summary=f"Independent test suite exited with code {proc.returncode}.",
                ),
                error=None if passed else "Independent behavioral tests failed; original project preserved.",
            )

    def run_model_driven_task(
        self,
        project_dir: Path,
        objective: str,
        model_fn: Optional[Callable[[str, int, Optional[str]], tuple[str, str, Optional[list[str]]]]],
        independent_test_cmd: Optional[list[str]] = None,
        max_repairs: int = 2,
    ) -> CodingWorkflowResult:
        """Inspect project, run baseline tests, iterate model-generated patches in isolated worktree, and verify."""
        self._supervisor.verify_integrity()
        lang, build_sys, detected_cmd = self.detect_project(project_dir)
        cmd = tuple(independent_test_cmd) if independent_test_cmd else detected_cmd
        if model_fn is None:
            return CodingWorkflowResult(
                ok=False, language=lang, build_system=build_sys, changed_files=(), diff="",
                test_command=cmd, test_exit_code=-1, test_output="",
                verification=VerificationEvidence(False, "none", "MODEL_UNAVAILABLE: No coding model configured."),
                error="MODEL_UNAVAILABLE",
            )

        project_context = self.inspect_project_context(project_dir)
        prompt = f"Objective: {objective}\n\nProject context:\n{project_context}"
        last_err: Optional[str] = None
        attempts: list[CodingAttempt] = []
        last_res: Optional[CodingWorkflowResult] = None

        for attempt in range(1, max_repairs + 2):
            rel_file, new_content, override_cmd = model_fn(prompt, attempt, last_err)
            res = self.apply_scoped_change(
                project_dir=project_dir,
                relative_file=rel_file,
                new_content=new_content,
                independent_test_cmd=override_cmd or (list(cmd) if cmd else None),
                apply_to_source_on_pass=True,
            )
            attempts.append(
                CodingAttempt(
                    attempt=attempt,
                    relative_file=rel_file,
                    diff=res.diff,
                    test_exit_code=res.test_exit_code,
                    test_output=res.test_output,
                    passed=res.ok,
                )
            )
            last_res = res
            if res.ok and res.verification.verified:
                return CodingWorkflowResult(
                    ok=True,
                    language=res.language,
                    build_system=res.build_system,
                    changed_files=res.changed_files,
                    diff=res.diff,
                    test_command=res.test_command,
                    test_exit_code=res.test_exit_code,
                    test_output=res.test_output,
                    verification=res.verification,
                    attempts=tuple(attempts),
                )
            last_err = res.test_output or res.error or "Independent tests failed."
            self._supervisor.record_audit("coding_repair_attempt", {"attempt": attempt, "file": rel_file})

        assert last_res is not None
        return CodingWorkflowResult(
            ok=False,
            language=last_res.language,
            build_system=last_res.build_system,
            changed_files=last_res.changed_files,
            diff=last_res.diff,
            test_command=last_res.test_command,
            test_exit_code=last_res.test_exit_code,
            test_output=last_res.test_output,
            verification=last_res.verification,
            error=last_res.error,
            attempts=tuple(attempts),
        )
