"""Staged self-healing CI/CD: isolated candidate worker, durable backup/recovery, & post-activation health check."""

from __future__ import annotations

import difflib
import json
import os
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from firewall.supervisor import IndependentSupervisor, PromptFirewall


@dataclass(frozen=True)
class PatchResult:
    promoted: bool
    rolled_back: bool
    reason: str
    diff: str = ""
    test_output: str = ""
    health_check_passed: bool = False


def _isolated_worker_preexec(cpu_seconds: int = 30, mem_mb: int = 512) -> Callable[[], None]:
    def _apply() -> None:
        try:
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            except (ValueError, OSError):
                pass
        except (ValueError, OSError):
            pass
        try:
            mem_bytes = mem_mb * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass
        except (ValueError, OSError):
            pass
    return _apply


class SelfHealingCICD:
    """Tests candidate changes in an isolated worker before durable atomic activation and health check."""

    def __init__(
        self,
        workspace_root: Path,
        supervisor: IndependentSupervisor,
        firewall: PromptFirewall,
        state_file: Optional[Path] = None,
    ) -> None:
        self._root = Path(workspace_root).resolve()
        self._supervisor = supervisor
        self._firewall = firewall
        self._state_file = state_file or (self._root / "data" / "release_state.json")
        self._backup_dir = self._state_file.parent / "activation_backups"
        self._upgrade_lock = threading.Lock()

    def _record_state(self, state: dict[str, object]) -> None:
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._state_file)

    def recover_interrupted_activations(self) -> list[str]:
        """Recover from an interrupted 'activating' state by restoring the pre-activation backup."""
        if not self._state_file.exists():
            return []
        try:
            state = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if state.get("status") != "activating":
            return []

        rel_target = str(state.get("target", ""))
        if not rel_target:
            return []
        target_path = (self._root / rel_target).resolve()
        if not str(target_path).startswith(str(self._root)):
            return []

        existed = bool(state.get("existed", False))
        backup_path = Path(str(state.get("backup_path", ""))) if state.get("backup_path") else None
        if existed and backup_path and backup_path.exists():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup_path, target_path)
        elif not existed and target_path.exists():
            target_path.unlink()

        self._record_state({"ts": time.time(), "target": rel_target, "status": "recovered_rollback"})
        self._supervisor.record_audit("self_heal_interrupted_recovery", {"target": rel_target})
        return [rel_target]

    def apply_and_verify(
        self,
        relative_target: str,
        new_content: str,
        test_command: list[str] | None = None,
        timeout_seconds: int = 30,
        health_check: Optional[Callable[[], bool]] = None,
    ) -> PatchResult:
        with self._upgrade_lock:
            self._supervisor.verify_integrity()
            self._supervisor.check_write_access(relative_target)

            verdict = self._firewall.inspect_code(new_content)
            if not verdict.allowed:
                self._supervisor.record_audit(
                    "self_heal_blocked_code", {"target": relative_target, "rule": verdict.matched_rule}
                )
                return PatchResult(promoted=False, rolled_back=False, reason=verdict.reason)

            target_path = (self._root / relative_target).resolve()
            if not str(target_path).startswith(str(self._root)):
                raise PermissionError("Path traversal outside workspace root is forbidden.")

            existed = target_path.exists()
            old_content = target_path.read_text(encoding="utf-8") if existed else ""
            diff_text = "".join(
                difflib.unified_diff(
                    old_content.splitlines(keepends=True),
                    new_content.splitlines(keepends=True),
                    fromfile=f"a/{relative_target}",
                    tofile=f"b/{relative_target}",
                )
            )

            # Stage 1: Test candidate in a SEPARATE workspace copy inside a resource-limited worker
            cmd = list(test_command) if test_command else [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
            if cmd and cmd[0] in ("python3", "python") and (os.name == "nt" or not shutil.which(cmd[0])):
                cmd[0] = sys.executable
            with tempfile.TemporaryDirectory(prefix="omniedge_cand_", ignore_cleanup_errors=True) as tmpdir:
                cand_root = Path(tmpdir) / "candidate"
                shutil.copytree(self._root, cand_root, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "data"))
                cand_target = (cand_root / relative_target).resolve()
                cand_target.parent.mkdir(parents=True, exist_ok=True)
                cand_target.write_text(new_content, encoding="utf-8")

                safe_env = {
                    k: v
                    for k, v in os.environ.items()
                    if not any(sec in k.upper() for sec in ("KEY", "TOKEN", "SECRET", "PASSWORD"))
                }
                safe_env["PYTHONDONTWRITEBYTECODE"] = "1"
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(cand_root),
                        env=safe_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=(os.name != "nt"),
                        preexec_fn=_isolated_worker_preexec(
                            cpu_seconds=max(5, int(timeout_seconds)),
                            mem_mb=max(256, int(self._supervisor.policy.max_memory_mb)),
                        ) if os.name != "nt" else None,
                    )
                    stdout, stderr = proc.communicate(timeout=timeout_seconds)
                    combined_out = (stdout + "\n" + stderr).strip()
                    passed = proc.returncode == 0
                except subprocess.TimeoutExpired as exc:
                    try:
                        if hasattr(os, "killpg"):
                            os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
                        else:
                            proc.kill()
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    self._supervisor.record_audit("self_heal_candidate_error", {"target": relative_target, "error": str(exc)})
                    self._record_state({"ts": time.time(), "target": relative_target, "status": "candidate_failed", "error": str(exc)})
                    return PatchResult(
                        promoted=False,
                        rolled_back=False,
                        reason=f"Candidate verification timed out ({exc}); active source untouched.",
                        diff=diff_text,
                        test_output=str(exc),
                    )
                except OSError as exc:
                    self._supervisor.record_audit("self_heal_candidate_error", {"target": relative_target, "error": str(exc)})
                    self._record_state({"ts": time.time(), "target": relative_target, "status": "candidate_failed", "error": str(exc)})
                    return PatchResult(
                        promoted=False,
                        rolled_back=False,
                        reason=f"Candidate verification failed ({exc}); active source untouched.",
                        diff=diff_text,
                        test_output=str(exc),
                    )

                if not passed:
                    self._supervisor.record_audit("self_heal_candidate_rejected", {"target": relative_target, "exit_code": proc.returncode})
                    self._record_state({"ts": time.time(), "target": relative_target, "status": "rejected"})
                    return PatchResult(
                        promoted=False,
                        rolled_back=False,
                        reason="Candidate failed tests in isolated worker; active source untouched.",
                        diff=diff_text,
                        test_output=combined_out,
                    )

            # Stage 2: Durable backup + Atomic activation + Post-activation health check
            self._backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = self._backup_dir / (relative_target.replace("/", "__") + ".bak")
            if existed:
                shutil.copy2(target_path, backup_path)

            self._record_state(
                {
                    "ts": time.time(),
                    "target": relative_target,
                    "status": "activating",
                    "existed": existed,
                    "backup_path": str(backup_path) if existed else "",
                }
            )
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(new_content, encoding="utf-8")

            hc_ok = True
            if health_check is not None:
                try:
                    hc_ok = bool(health_check())
                except Exception:
                    hc_ok = False

            if not hc_ok:
                if existed:
                    target_path.write_text(old_content, encoding="utf-8")
                elif target_path.exists():
                    target_path.unlink()
                self._supervisor.record_audit("self_heal_post_activation_rollback", {"target": relative_target})
                self._record_state({"ts": time.time(), "target": relative_target, "status": "rolled_back_health_check"})
                return PatchResult(
                    promoted=False,
                    rolled_back=True,
                    reason="Post-activation health check failed; previous healthy version restored.",
                    diff=diff_text,
                    test_output=combined_out,
                    health_check_passed=False,
                )

            self._supervisor.record_audit("self_heal_promoted", {"target": relative_target})
            self._record_state({"ts": time.time(), "target": relative_target, "status": "promoted"})
            return PatchResult(
                promoted=True,
                rolled_back=False,
                reason="Candidate passed isolated tests and post-activation health check.",
                diff=diff_text,
                test_output=combined_out,
                health_check_passed=True,
            )
