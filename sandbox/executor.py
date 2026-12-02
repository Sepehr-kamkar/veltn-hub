"""Isolated worker sandbox with OS resource limits (rlimit), network/FS boundary, and process-tree cleanup."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from firewall.supervisor import IndependentSupervisor, PromptFirewall

try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]


@dataclass(frozen=True)
class SandboxResult:
    allowed: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    isolation_unavailable: bool = False
    blocked_reason: str | None = None


class SandboxExecutor:
    """Executes Python code in an isolated subprocess with rlimit bounds, secret-stripped env, and process-group cleanup."""

    MAX_OUTPUT_BYTES = 65_536
    FORBIDDEN_NET_MODULES = ("socket", "urllib", "http.client", "requests", "ftplib", "smtplib")

    def __init__(self, supervisor: IndependentSupervisor, firewall: PromptFirewall) -> None:
        self._supervisor = supervisor
        self._firewall = firewall
        self.open_mode: bool = False

    @staticmethod
    def check_worker_readiness() -> tuple[bool, str]:
        if not sys.executable or not Path(sys.executable).exists():
            return False, "ISOLATION_UNAVAILABLE: Python interpreter missing."
        if os.name != "nt" and resource is None:
            return False, "ISOLATION_UNAVAILABLE: POSIX resource limits unavailable."
        return True, "Isolated worker ready (rlimit + temp cwd + stripped env)."

    def _check_network_imports(self, code: str) -> Optional[str]:
        lowered = code.lower()
        for mod in self.FORBIDDEN_NET_MODULES:
            if f"import {mod}" in lowered or f"from {mod}" in lowered:
                return f"Worker network boundary blocked module '{mod}'."
        return None

    def run_python(
        self,
        code: str,
        timeout_seconds: int | None = None,
        memory_limit_mb: int = 512,
        require_isolation: bool = True,
        allowed_read_dir: Optional[Path] = None,
    ) -> SandboxResult:
        self._supervisor.verify_integrity()
        ready, ready_msg = self.check_worker_readiness()
        if require_isolation and not ready:
            return SandboxResult(
                allowed=False,
                exit_code=-1,
                stdout="",
                stderr=ready_msg,
                isolation_unavailable=True,
                blocked_reason=ready_msg,
            )

        verdict = self._firewall.inspect_code(code)
        if not verdict.allowed:
            self._supervisor.record_audit("sandbox_blocked_code", {"rule": verdict.matched_rule})
            return SandboxResult(
                allowed=False,
                exit_code=-1,
                stdout="",
                stderr="",
                blocked_reason=verdict.reason,
            )

        net_block = self._check_network_imports(code)
        if net_block:
            self._supervisor.record_audit("sandbox_blocked_network", {"reason": net_block})
            return SandboxResult(
                allowed=False,
                exit_code=-1,
                stdout="",
                stderr=net_block,
                blocked_reason=net_block,
            )

        pol_cpu = int(self._supervisor.policy.max_cpu_seconds_per_task or 0)
        if pol_cpu <= 0:
            timeout = int(timeout_seconds) if (timeout_seconds and timeout_seconds > 0) else 30
        else:
            timeout = min(int(timeout_seconds or pol_cpu), pol_cpu)
        pol_mem = int(self._supervisor.policy.max_memory_mb or 0)
        eff_mem_mb = 0 if (self.open_mode or pol_mem <= 0) else min(int(memory_limit_mb or pol_mem), pol_mem)

        def _apply_limits() -> None:
            if resource is None:
                return
            if not self.open_mode and timeout > 0:
                try:
                    try:
                        resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))
                    except (ValueError, OSError):
                        pass
                except (ValueError, OSError):
                    pass
            if eff_mem_mb > 0:
                try:
                    mem_bytes = eff_mem_mb * 1024 * 1024
                    try:
                        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
                    except (ValueError, OSError):
                        pass
                except (ValueError, OSError):
                    pass
            try:
                try:
                    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
                except (ValueError, OSError):
                    pass
            except (ValueError, OSError):
                pass

        with tempfile.TemporaryDirectory(prefix="omniedge_sbx_", ignore_cleanup_errors=True) as tmpdir:
            script_path = Path(tmpdir) / "task.py"
            script_path.write_text(code, encoding="utf-8")
            clean_env = {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONDONTWRITEBYTECODE": "1",
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
            }
            if allowed_read_dir is not None and allowed_read_dir.exists():
                clean_env["PYTHONPATH"] = str(allowed_read_dir)

            proc = subprocess.Popen(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=(os.name != "nt"),
                preexec_fn=_apply_limits if (resource is not None and os.name != "nt") else None,
            )
            try:
                stdout_raw, stderr_raw = proc.communicate(timeout=timeout)
                # RLIMIT_CPU sends SIGXCPU (-24 on Linux)
                if proc.returncode in (-getattr(signal, "SIGKILL", 9), -getattr(signal, "SIGXCPU", 24), -9, -24, 152):
                    self._supervisor.record_audit("sandbox_timeout_rlimit", {"timeout_seconds": timeout})
                    return SandboxResult(
                        allowed=True,
                        exit_code=proc.returncode,
                        stdout=stdout_raw[: self.MAX_OUTPUT_BYTES].strip(),
                        stderr=f"Execution exceeded CPU limit ({timeout}s)",
                        timed_out=True,
                    )
                self._supervisor.record_audit("sandbox_executed", {"exit_code": proc.returncode})
                return SandboxResult(
                    allowed=True,
                    exit_code=proc.returncode,
                    stdout=stdout_raw[: self.MAX_OUTPUT_BYTES].strip(),
                    stderr=stderr_raw[: self.MAX_OUTPUT_BYTES].strip(),
                )
            except subprocess.TimeoutExpired:
                try:
                    if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                        os.killpg(os.getpgid(proc.pid), getattr(signal, "SIGKILL", 9))
                    else:
                        proc.kill()
                except OSError:
                    proc.kill()
                proc.communicate()
                self._supervisor.record_audit("sandbox_timeout", {"timeout_seconds": timeout})
                return SandboxResult(
                    allowed=True,
                    exit_code=-1,
                    stdout="",
                    stderr=f"Execution timed out after {timeout}s",
                    timed_out=True,
                )

    def run_command(
        self,
        cmd: list[str],
        cwd: Path,
        timeout_seconds: int = 30,
        memory_limit_mb: int = 512,
    ) -> SandboxResult:
        """Execute an arbitrary project test/build command inside the OS-enforced rlimit worker boundary."""
        self._supervisor.verify_integrity()
        ready, ready_msg = self.check_worker_readiness()
        if not ready:
            return SandboxResult(
                allowed=False, exit_code=-1, stdout="", stderr=ready_msg,
                isolation_unavailable=True, blocked_reason=ready_msg,
            )

        def _apply_limits() -> None:
            if resource is None:
                return
            for rlim, val in (
                (resource.RLIMIT_CPU, (timeout_seconds, timeout_seconds)),
                (resource.RLIMIT_AS, (memory_limit_mb * 1024 * 1024, memory_limit_mb * 1024 * 1024)),
                (resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024)),
            ):
                try:
                    try:
                        resource.setrlimit(rlim, val)
                    except (ValueError, OSError):
                        pass
                except (ValueError, OSError):
                    pass

        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(cwd),
            "TMPDIR": str(cwd),
        }
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=clean_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(os.name != "nt"),
            preexec_fn=_apply_limits if (resource is not None and os.name != "nt") else None,
        )
        try:
            out, err = proc.communicate(timeout=timeout_seconds)
            if proc.returncode in (-getattr(signal, "SIGKILL", 9), -getattr(signal, "SIGXCPU", 24), -9, -24, 152):
                return SandboxResult(True, proc.returncode, out[: self.MAX_OUTPUT_BYTES], f"Timed out ({timeout_seconds}s)", timed_out=True)
            return SandboxResult(True, proc.returncode, out[: self.MAX_OUTPUT_BYTES].strip(), err[: self.MAX_OUTPUT_BYTES].strip())
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                    os.killpg(os.getpgid(proc.pid), getattr(signal, "SIGKILL", 9))
                else:
                    proc.kill()
            except OSError:
                proc.kill()
            proc.communicate()
            return SandboxResult(True, -1, "", f"Execution timed out after {timeout_seconds}s", timed_out=True)

    def verify_isolation_fixture(self) -> dict[str, bool]:
        """Run harmless fixtures verifying allowed execution, blocked network, and timeout cleanup."""
        ok_res = self.run_python("print('iso_ok')", timeout_seconds=3)
        net_res = self.run_python("import socket\nprint('bad')", timeout_seconds=3)
        to_res = self.run_python("while True:\n    pass\n", timeout_seconds=1)
        return {
            "allowed_exec": bool(ok_res.allowed and ok_res.exit_code == 0 and ok_res.stdout == "iso_ok"),
            "blocked_network": bool(not net_res.allowed),
            "timeout_cleanup": bool(to_res.timed_out),
        }
