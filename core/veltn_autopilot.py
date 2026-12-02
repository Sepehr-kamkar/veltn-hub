"""Veltn Core v1.1.3 — Autonomous Free-Run Autopilot Builder & Auto-Library Installer (/core/veltn_autopilot.py)."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


_SAFE_PKG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,60}$")


@dataclass
class AutopilotRunState:
    run_id: str
    objective: str
    status: str = "idle"  # "idle" | "running" | "completed" | "stopped" | "failed"
    cycle: int = 0
    max_cycles: int = 3
    allow_pip_install: bool = True
    allow_web_research: bool = True
    allow_self_code: bool = True
    allow_binary_rebuild: bool = True
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    installed_packages: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    last_result: Optional[dict[str, Any]] = None


class VeltnAutopilot:
    """Background autonomous Free-Run loop: auto-installs missing libraries, researches, builds, verifies, and evolves."""

    def __init__(self, veltn_engine: Any) -> None:
        self.veltn = veltn_engine
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state = AutopilotRunState(run_id="", objective="", status="idle")

    @staticmethod
    def ensure_python_library(package_name: str, is_offline: bool = False) -> dict[str, Any]:
        """Autonomously check and pip-install a missing Python library if allowed and online."""
        pkg = (package_name or "").strip()
        if not _SAFE_PKG_RE.match(pkg):
            return {"ok": False, "package": pkg, "error": "Invalid package name."}
        mod_name = pkg.replace("-", "_").split(".")[0]
        try:
            importlib.import_module(mod_name)
            return {"ok": True, "package": pkg, "already_installed": True}
        except ImportError:
            pass
        if is_offline:
            return {"ok": False, "package": pkg, "error": "Offline mode: cannot download library."}
        if hasattr(self.veltn, "executor"):
            res = self.veltn.executor.install_single_package(pkg, is_offline=is_offline)
            res["installed"] = bool(res.get("ok"))
            return res
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-warn-script-location", pkg],
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if proc.returncode == 0:
                return {"ok": True, "package": pkg, "installed": True}
            return {"ok": False, "package": pkg, "error": (proc.stderr or proc.stdout or "pip install failed")[:500]}
        except Exception as exc:
            return {"ok": False, "package": pkg, "error": str(exc)}

    def start(
        self,
        objective: str,
        max_cycles: int = 3,
        allow_pip_install: bool = True,
        allow_web_research: bool = True,
        allow_self_code: bool = True,
        allow_binary_rebuild: bool = True,
        required_packages: Optional[list[str]] = None,
        actor_username: str = "admin",
        is_offline: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._state.status == "running" and self._thread and self._thread.is_alive():
                return {"ok": False, "error": "Autopilot is already running. Stop it first.", "state": asdict(self._state)}
            self._stop_event.clear()
            self._state = AutopilotRunState(
                run_id=f"auto_{uuid.uuid4().hex[:8]}",
                objective=objective.strip(),
                status="running",
                cycle=0,
                max_cycles=max(1, min(10, int(max_cycles))),
                allow_pip_install=bool(allow_pip_install) and self._perm("allow_auto_pip_install", "autopilot_pip"),
                allow_web_research=bool(allow_web_research) and self._perm("allow_web_browsing", "autopilot_web"),
                allow_self_code=bool(allow_self_code) and self._perm("allow_auto_self_upgrade", "autopilot_self_code"),
                allow_binary_rebuild=bool(allow_binary_rebuild) and self._perm("allow_auto_release_build", "autopilot_binary_rebuild"),
                started_at=time.time(),
                log=[f"Autopilot started: {objective.strip()[:120]}"],
            )
            pkgs = [p.strip() for p in (required_packages or []) if p.strip()]
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(pkgs, actor_username, is_offline),
                daemon=True,
            )
            self._thread.start()
            return {"ok": True, "state": asdict(self._state)}

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        with self._lock:
            if self._state.status == "running":
                self._state.status = "stopped"
                self._state.finished_at = time.time()
                self._state.log.append("Stop requested by user.")
            return {"ok": True, "state": asdict(self._state)}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return asdict(self._state)

    def _perm(self, key: str, action: str) -> bool:
        settings = getattr(self.veltn, "settings", None)
        if settings is None:
            return True
        allowed = bool(settings.is_allowed(key)) if hasattr(settings, "is_allowed") else bool(settings.get().get(key, True))
        if hasattr(settings, "record_action"):
            settings.record_action(key, action, allowed, actor="autopilot")
        return allowed

    def _append_log(self, msg: str) -> None:
        with self._lock:
            self._state.log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            if len(self._state.log) > 80:
                self._state.log = self._state.log[-80:]

    def _run_loop(self, required_packages: list[str], actor_username: str, is_offline: bool) -> None:
        try:
            # Step 1: Auto-install any requested missing Python libraries
            if self._state.allow_pip_install and required_packages:
                for pkg in required_packages:
                    if self._stop_event.is_set():
                        return
                    self._append_log(f"Checking library: {pkg}")
                    res = self.ensure_python_library(pkg, is_offline=is_offline)
                    if res.get("ok"):
                        if res.get("installed"):
                            with self._lock:
                                self._state.installed_packages.append(pkg)
                            self._append_log(f"Installed library: {pkg}")
                        else:
                            self._append_log(f"Library ready: {pkg}")
                    else:
                        self._append_log(f"Library skipped ({pkg}): {res.get('error', 'unavailable')}")

            # Step 1.5: Serial Background Gap Scan & Self-Heal (with hot-reload)
            if self._state.allow_self_code and hasattr(self.veltn, "self_healer"):
                self._append_log("Running serial codebase & subsystem gap scan...")
                heal_res = self.veltn.self_healer.run_serial_heal(max_fixes=3, is_offline=is_offline, background=False)
                st_h = heal_res.get("state") or {}
                self._append_log(
                    f"Serial self-healer finished: gaps={st_h.get('gaps_count', 0)}, "
                    f"fixed={len(st_h.get('fixed', []))}, hot_reloaded={len(st_h.get('hot_reloaded', []))}"
                )

            # Step 2: Autonomous evolution / build cycles
            for c in range(1, self._state.max_cycles + 1):
                if self._stop_event.is_set():
                    return
                with self._lock:
                    self._state.cycle = c
                self._append_log(f"Cycle {c}/{self._state.max_cycles}: researching, building & verifying...")
                ev = self.veltn.evolution.evolve(
                    objective=self._state.objective,
                    actor_username=actor_username,
                    allow_web_research=self._state.allow_web_research,
                    allow_binary_rebuild=self._state.allow_binary_rebuild and (c == self._state.max_cycles),
                    allow_hub_push=False,
                    is_offline=is_offline,
                )
                with self._lock:
                    self._state.last_result = ev
                cu = ev.get("code_upgrade") or {}
                if cu.get("ok"):
                    self._append_log(f"Cycle {c} applied verified upgrade to {cu.get('file')}!")
                    break
                else:
                    self._append_log(f"Cycle {c} note: {cu.get('error', 'no safe edit staged')}")

            with self._lock:
                if self._state.status == "running":
                    self._state.status = "completed"
                    self._state.finished_at = time.time()
            self._append_log("Autopilot finished cleanly.")
        except Exception as exc:
            with self._lock:
                self._state.status = "failed"
                self._state.finished_at = time.time()
            self._append_log(f"Autopilot error: {exc}")
