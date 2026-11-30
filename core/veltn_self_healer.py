"""Veltn Core v1.1.0 — Serial Background Self-Healer, Gap Hunter & Hot-Reloader (/core/veltn_self_healer.py).

Autonomously scans the entire Veltn codebase and live subsystems for syntax errors, invalid JSON configs,
UI dead handlers, or missing modules, then serially repairs each gap using VeltnSmartRelay with
AST/JSON verification, automatic `.bak` backup, in-place Python hot-reload, and safe rollback.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from engine.source_repair import available_sources, source_excerpt, stage_edit


class VeltnSerialSelfHealer:
    """Scans and serially fixes Veltn codebase/runtime gaps in the background with hot-reload & rollback."""

    def __init__(self, veltn_engine: Any, repo_root: Optional[Path] = None) -> None:
        self.v = veltn_engine
        self.root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._state: dict[str, Any] = {
            "status": "idle",
            "last_scan_at": 0.0,
            "gaps": [],
            "fixed": [],
            "hot_reloaded": [],
            "needs_restart": False,
            "log": [],
        }

    def _log(self, msg: str) -> None:
        with self._lock:
            self._state["log"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            if len(self._state["log"]) > 60:
                self._state["log"] = self._state["log"][-60:]

    def scan_system_gaps(self) -> dict[str, Any]:
        """Run a fast, thorough serial audit across all Python files, JSON configs, UI handlers, and active engines."""
        gaps: list[dict[str, Any]] = []
        index = available_sources(self.root)

        # 1. Python AST syntax audit across the entire repository
        for rel, path in index.items():
            if path.suffix == ".py":
                try:
                    ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=rel)
                except SyntaxError as exc:
                    gaps.append({
                        "id": f"py_syntax:{rel}",
                        "severity": "critical",
                        "category": "python_syntax",
                        "file": rel,
                        "description": f"SyntaxError in {rel} line {exc.lineno}: {exc.msg}",
                        "auto_fixable": True,
                    })
            elif path.suffix == ".json":
                try:
                    json.loads(path.read_text(encoding="utf-8", errors="replace"))
                except Exception as exc:
                    gaps.append({
                        "id": f"json_invalid:{rel}",
                        "severity": "high",
                        "category": "json_config",
                        "file": rel,
                        "description": f"Invalid JSON in {rel}: {exc}",
                        "auto_fixable": True,
                    })

        # 2. UI integrity check (missing onclick functions or duplicate input type= attributes)
        ui_file = self.root / "ui" / "index.html"
        if ui_file.is_file():
            html = ui_file.read_text(encoding="utf-8", errors="replace")
            static_js = "\n".join(
                p.read_text(encoding="utf-8", errors="replace")
                for p in sorted((self.root / "ui" / "static").glob("*.js"))
                if p.is_file()
            ) if (self.root / "ui" / "static").is_dir() else ""
            js_bundle = html + "\n" + static_js
            onclicks = set(re.findall(r'onclick="([a-zA-Z0-9_]+)\(', html))
            defined = set(re.findall(r'function\s+([a-zA-Z0-9_]+)\s*\(', js_bundle)) | set(re.findall(r'window\.([a-zA-Z0-9_]+)\s*=', js_bundle))
            for missing_fn in sorted(onclicks - defined):
                gaps.append({
                    "id": f"ui_missing_fn:{missing_fn}",
                    "severity": "high",
                    "category": "ui_handler",
                    "file": "ui/index.html",
                    "description": f"UI button references undefined onclick handler `{missing_fn}()`.",
                    "auto_fixable": True,
                })

        # 3. Active reasoning engine readiness check
        active_engines = self.v.relay.active_engines_summary(is_offline=False) if hasattr(self.v, "relay") else []
        if not active_engines:
            gaps.append({
                "id": "runtime:no_active_model",
                "severity": "medium",
                "category": "model_readiness",
                "file": "Settings → Models & AI Connections",
                "description": "No Online Zero-Download model, Multi-AI Pool key, or Local GGUF is active yet.",
                "auto_fixable": False,
            })

        with self._lock:
            self._state["last_scan_at"] = time.time()
            self._state["gaps"] = gaps
        return {
            "ok": True,
            "total_files_scanned": len(index),
            "gaps_found": len(gaps),
            "gaps": gaps,
            "active_engines": active_engines,
        }

    def _try_hot_reload(self, rel_path: str) -> bool:
        """Safely hot-reload an updated core/ or engine/ Python module without restarting the server."""
        if not rel_path.endswith(".py"):
            return False
        if rel_path == "ui/server.py":
            with self._lock:
                self._state["needs_restart"] = True
            return False
        mod_name = rel_path[:-3].replace("/", ".")
        if mod_name in sys.modules:
            try:
                importlib.reload(sys.modules[mod_name])
                return True
            except Exception:
                return False
        return False

    def fix_single_gap(self, gap: dict[str, Any], is_offline: bool = False) -> dict[str, Any]:
        """Use VeltnSmartRelay to fix one specific gap, verify syntax, backup, apply, and hot-reload."""
        rel = str(gap.get("file") or "")
        target = (self.root / rel).resolve()
        if not target.is_file() or not target.is_relative_to(self.root):
            return {"ok": False, "file": rel, "error": "Target file not found in repository."}

        orig_text = target.read_text(encoding="utf-8", errors="replace")
        excerpt = source_excerpt(orig_text, gap.get("description", ""), max_chars=2800)
        prompt = (
            "Fix the exact issue below in the Veltn codebase. "
            "Return ONLY a JSON object with keys: file, old, new (verbatim unique old fragment).\n"
            f"Target file: {rel}\n"
            f"Issue: {gap.get('description', '')}\n\n"
            f"--- {rel} ---\n{excerpt}"
        )
        ok, reply_txt, _ = self.v.fusion.complete_text(prompt, is_offline=is_offline)
        if not ok or not reply_txt:
            return {"ok": False, "file": rel, "error": "No reasoning engine returned a fix."}

        try:
            name, patch_bytes, candidate = stage_edit(self.root, {rel: orig_text}, reply_txt)
        except (ValueError, SyntaxError) as exc:
            return {"ok": False, "file": rel, "error": str(exc)}

        bak = target.with_suffix(target.suffix + ".bak")
        bak.write_text(orig_text, encoding="utf-8")
        target.write_text(candidate, encoding="utf-8")

        # Verify file via StrictSelfCodeGate if Python
        if target.suffix == ".py":
            try:
                from core.veltn_guardrails import StrictSelfCodeGate
                v_ok, v_detail = StrictSelfCodeGate.verify_file(target)
                if not v_ok:
                    target.write_text(orig_text, encoding="utf-8")
                    return {"ok": False, "file": name, "rolled_back": True, "error": v_detail}
            except Exception as exc:
                target.write_text(orig_text, encoding="utf-8")
                return {"ok": False, "file": name, "rolled_back": True, "error": str(exc)}

        reloaded = self._try_hot_reload(name)
        return {
            "ok": True,
            "file": name,
            "backup": bak.name,
            "hot_reloaded": reloaded,
            "patch": patch_bytes.decode("utf-8", errors="replace")[:1200],
        }

    def run_serial_heal(self, max_fixes: int = 5, is_offline: bool = False, background: bool = True) -> dict[str, Any]:
        """Scan for gaps and serially fix them one-by-one in the background (or synchronously for tests)."""
        if background:
            with self._lock:
                if self._state["status"] == "running" and self._thread and self._thread.is_alive():
                    return {"ok": False, "error": "Background self-healer is already running.", "state": self.status()}
                self._stop_event.clear()
                self._state["status"] = "running"
                self._state["fixed"] = []
                self._state["hot_reloaded"] = []
                self._state["log"] = []
            self._thread = threading.Thread(target=self._heal_worker, args=(max_fixes, is_offline), daemon=True)
            self._thread.start()
            return {"ok": True, "started": True, "state": self.status()}
        self._heal_worker(max_fixes, is_offline)
        return {"ok": True, "started": False, "state": self.status()}

    def _heal_worker(self, max_fixes: int, is_offline: bool) -> None:
        try:
            self._log("Starting serial codebase & subsystem scan...")
            scan = self.scan_system_gaps()
            fixable = [g for g in scan["gaps"] if g.get("auto_fixable")]
            if not fixable:
                self._log(f"Scanned {scan['total_files_scanned']} files: zero code/config gaps found. System healthy.")
                with self._lock:
                    self._state["status"] = "completed"
                return
            self._log(f"Found {len(fixable)} auto-fixable gap(s). Repairing serially...")
            for idx, gap in enumerate(fixable[: max(1, min(10, int(max_fixes)))], start=1):
                if self._stop_event.is_set():
                    self._log("Stopped by user.")
                    with self._lock:
                        self._state["status"] = "stopped"
                    return
                self._log(f"[{idx}/{len(fixable)}] Fixing {gap['file']}: {gap['description'][:100]}")
                res = self.fix_single_gap(gap, is_offline=is_offline)
                if res.get("ok"):
                    with self._lock:
                        self._state["fixed"].append(res["file"])
                        if res.get("hot_reloaded"):
                            self._state["hot_reloaded"].append(res["file"])
                    self._log(f"Fixed {res['file']} (hot_reloaded={res.get('hot_reloaded', False)}).")
                else:
                    self._log(f"Skipped {gap['file']}: {res.get('error', 'no patch')}")
            with self._lock:
                self._state["status"] = "completed"
        except Exception as exc:
            self._log(f"Self-healer error: {exc}")
            with self._lock:
                self._state["status"] = "failed"

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self._state["status"],
                "last_scan_at": self._state["last_scan_at"],
                "gaps_count": len(self._state["gaps"]),
                "gaps": list(self._state["gaps"][:20]),
                "fixed": list(self._state["fixed"]),
                "hot_reloaded": list(self._state["hot_reloaded"]),
                "needs_restart": bool(self._state["needs_restart"]),
                "log": list(self._state["log"][-25:]),
            }
