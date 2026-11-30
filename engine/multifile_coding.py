"""Multi-file candidate worktree coding engine with OS isolation, stale-revision check, & bounded repair."""

from __future__ import annotations

import difflib
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from core.contracts import ErrorCode, TaskStatus
from engine.coding_engine import CodingEngine

ALLOWED_TEST_PROFILES: dict[str, list[str]] = {
    "unittest": ["python3", "-m", "unittest"],
    "pytest": ["python3", "-m", "pytest", "-q"],
    "phpunit": ["phpunit"],
}


@dataclass(frozen=True)
class FileEditOp:
    action: str  # "create" | "modify" | "delete"
    relative_path: str
    content: Optional[str] = None


@dataclass
class MultiFileCodingResult:
    status: str
    error_code: Optional[str]
    baseline_revision: str
    attempts: int
    changed_files: list[str] = field(default_factory=list)
    unified_diff: str = ""
    test_command: str = ""
    test_output: str = ""
    attempt_evidence: list[dict[str, Any]] = field(default_factory=list)
    isolation_backend: str = "posix_rlimit_pgroup"
    candidate_files_content: dict[str, str] = field(default_factory=dict)
    candidate_digest: str = ""


def compute_project_revision(project_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(project_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts:
            rel = p.relative_to(project_dir).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def resolve_test_command(test_profile: str, target: Optional[str] = None) -> list[str]:
    base = ALLOWED_TEST_PROFILES.get(test_profile)
    if not base:
        raise ValueError(f"Unsupported test_profile '{test_profile}'. Allowed: {sorted(ALLOWED_TEST_PROFILES)}")
    cmd = list(base)
    if target:
        rel = Path(target)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Invalid test target path.")
        cmd.append(str(rel))
    return cmd


class MultiFileCodingRunner:
    """Executes multi-file create/modify/delete edits in a candidate worktree with OS-enforced isolation."""

    def __init__(self, coding_engine: CodingEngine) -> None:
        self.coding_engine = coding_engine

    def _run_isolated(self, cmd: list[str], cwd: Path, timeout_sec: float = 15.0) -> tuple[int, str, str]:
        try:
            try:
                import resource
            except ImportError:
                resource = None  # type: ignore[assignment]
        except ImportError:
            return -1, "", "ISOLATION_UNAVAILABLE"

        def _preexec() -> None:
            if resource is not None:
                try:
                    resource.setrlimit(resource.RLIMIT_CPU, (int(timeout_sec), int(timeout_sec) + 1))
                except (ValueError, OSError):
                    pass
                try:
                    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
                except (ValueError, OSError):
                    pass
                try:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
                except (ValueError, OSError):
                    pass
                try:
                    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
                except (ValueError, OSError):
                    pass

        env = {
            "PATH": os.environ.get("PATH", "") if os.name == "nt" else "/usr/local/bin:/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(cwd),
            "TMPDIR": str(cwd),
        }
        if os.name == "nt":
            for _k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "USERPROFILE", "PATHEXT"):
                if _k in os.environ:
                    env[_k] = os.environ[_k]
        unshare_bin = shutil.which("unshare")
        use_unshare = False
        actual_cmd = list(cmd)
        if actual_cmd and actual_cmd[0] in ("python3", "python") and (os.name == "nt" or not shutil.which(actual_cmd[0])):
            actual_cmd[0] = sys.executable
        backend_name = "posix_rlimit_pgroup"
        if unshare_bin:
            try:
                probe = subprocess.run([unshare_bin, "-r", "-n", "-m", "true"], capture_output=True, timeout=3)
                if probe.returncode == 0:
                    use_unshare = True
                    actual_cmd = [unshare_bin, "-r", "-n", "-m", "--", *cmd]
                    backend_name = "linux_unshare_net_mnt_rlimit"
            except Exception:
                use_unshare = False

        proc = subprocess.Popen(
            actual_cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=(os.name != "nt"),
            preexec_fn=_preexec if os.name != "nt" else None,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
            return proc.returncode, (stdout + "\n" + stderr).strip()[:8000], backend_name
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
                else:
                    proc.kill()
            except OSError:
                proc.kill()
            proc.communicate()
            return 124, "Execution timed out and process group was killed.", backend_name

    def run_multi_file_repair(
        self,
        project_dir: Path,
        test_command: list[str],
        edit_generator: Callable[[int, str], list[FileEditOp]],
        max_attempts: int = 3,
        apply_if_passed: bool = False,
    ) -> MultiFileCodingResult:
        baseline_rev = compute_project_revision(project_dir)
        evidence: list[dict[str, Any]] = []
        last_diag = ""

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            cand_dir = Path(td) / "candidate"
            shutil.copytree(project_dir, cand_dir, ignore=shutil.ignore_patterns("__pycache__", ".git", "*.pyc"))

            for attempt in range(1, max_attempts + 1):
                shutil.rmtree(cand_dir)
                shutil.copytree(project_dir, cand_dir, ignore=shutil.ignore_patterns("__pycache__", ".git", "*.pyc"))

                ops = edit_generator(attempt, last_diag)
                changed: list[str] = []
                for op in ops:
                    rel = Path(op.relative_path)
                    if rel.is_absolute() or ".." in rel.parts:
                        return MultiFileCodingResult(
                            status=TaskStatus.FAILED,
                            error_code=ErrorCode.POLICY_BLOCKED,
                            baseline_revision=baseline_rev,
                            attempts=attempt,
                            attempt_evidence=evidence,
                        )
                    target = (cand_dir / rel).resolve()
                    if not str(target).startswith(str(cand_dir.resolve())):
                        return MultiFileCodingResult(
                            status=TaskStatus.FAILED,
                            error_code=ErrorCode.POLICY_BLOCKED,
                            baseline_revision=baseline_rev,
                            attempts=attempt,
                            attempt_evidence=evidence,
                        )
                    if op.action in ("create", "modify"):
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(op.content or "", encoding="utf-8")
                        changed.append(op.relative_path)
                    elif op.action == "delete":
                        if target.exists():
                            target.unlink()
                            changed.append(op.relative_path)

                rc, out, backend = self._run_isolated(test_command, cand_dir)
                if backend == "ISOLATION_UNAVAILABLE":
                    return MultiFileCodingResult(
                        status=TaskStatus.ISOLATION_UNAVAILABLE,
                        error_code=ErrorCode.ISOLATION_UNAVAILABLE,
                        baseline_revision=baseline_rev,
                        attempts=attempt,
                        test_command=" ".join(test_command),
                        test_output="OS-enforced isolation backend unavailable.",
                        attempt_evidence=evidence,
                        isolation_backend="unavailable",
                    )

                evidence.append({"attempt": attempt, "returncode": rc, "changed_files": changed, "output": out[:1000]})

                if rc == 0:
                    diff_text = self._build_diff(project_dir, cand_dir, changed)
                    frozen_content: dict[str, str] = {}
                    dh = hashlib.sha256()
                    for rel_f in sorted(set(changed)):
                        cp = cand_dir / rel_f
                        if cp.exists():
                            txt = cp.read_text(encoding="utf-8", errors="replace")
                            frozen_content[rel_f] = txt
                            dh.update(rel_f.encode("utf-8"))
                            dh.update(txt.encode("utf-8"))
                    cand_digest = dh.hexdigest()
                    if apply_if_passed:
                        current_rev = compute_project_revision(project_dir)
                        if current_rev != baseline_rev:
                            return MultiFileCodingResult(
                                status=TaskStatus.FAILED,
                                error_code=ErrorCode.STALE_CANDIDATE,
                                baseline_revision=baseline_rev,
                                attempts=attempt,
                                changed_files=changed,
                                unified_diff=diff_text,
                                test_command=" ".join(test_command),
                                test_output=out,
                                attempt_evidence=evidence,
                                isolation_backend=backend,
                            )
                        for op in ops:
                            dst = project_dir / op.relative_path
                            if op.action in ("create", "modify"):
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                dst.write_text(op.content or "", encoding="utf-8")
                            elif op.action == "delete" and dst.exists():
                                dst.unlink()

                    return MultiFileCodingResult(
                        status=TaskStatus.COMPLETED,
                        error_code=ErrorCode.NONE,
                        baseline_revision=baseline_rev,
                        attempts=attempt,
                        changed_files=changed,
                        unified_diff=diff_text,
                        test_command=" ".join(test_command),
                        test_output=out,
                        attempt_evidence=evidence,
                        isolation_backend=backend,
                        candidate_files_content=frozen_content,
                        candidate_digest=cand_digest,
                    )
                last_diag = out

        return MultiFileCodingResult(
            status=TaskStatus.VERIFICATION_FAILED,
            error_code=ErrorCode.VERIFICATION_FAILED,
            baseline_revision=baseline_rev,
            attempts=max_attempts,
            test_command=" ".join(test_command),
            test_output=last_diag,
            attempt_evidence=evidence,
        )

    def _build_diff(self, orig_dir: Path, cand_dir: Path, changed_files: list[str]) -> str:
        diffs: list[str] = []
        for rel in sorted(set(changed_files)):
            a_path = orig_dir / rel
            b_path = cand_dir / rel
            a_lines = a_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if a_path.exists() else []
            b_lines = b_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if b_path.exists() else []
            diffs.extend(difflib.unified_diff(a_lines, b_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        return "".join(diffs)
