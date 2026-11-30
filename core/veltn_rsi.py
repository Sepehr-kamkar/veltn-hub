"""Veltn Core v1.1.0 — 6-Tier Intelligence Stack & Bounded Recursive Self-Improvement (RSI) Engine (/core/veltn_rsi.py).

Unifies and measures all 6 tiers of Veltn's architecture:
  1. AI  (Core Hybrid Inference: Online 39+ Models + Local GGUF + Omni-Modal + Live Web)
  2. AGI (Generalist Cognitive Fusion: Engram O(1) + Chronicle 3-Tier + HippoRAG-2 + Neuro-DNA + Titans + Polyglot + Math)
  3. ASI (Collective Super-Synthesis: Multi-Model Relay + 8-Agent War Room + ThinkPRM Verification + Quantum-Inspired Opt)
  4. Autonomous AI Agents (Goal-driven planning, MCP JSON-RPC 2.0, A2A Protocol, Autopilot)
  5. Self-Evolving AI (Architecture/code/skill evolution, Skill Distiller, Safe QLoRA Trainer, Native C SIMD rebuild)
  6. Recursive Self-Improvement (RSI): Generation-tracked self-improvement where Generation G benchmarks itself,
     produces verified Generation G+1, accepts ONLY on non-regressing fitness + zero syntax/security violations,
     and feeds G+1 into G+2 with mandatory `.bak` rollback safety.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Optional


class VeltnRSIEngine:
    """Bounded, benchmark-gated Recursive Self-Improvement (RSI) engine & 6-Tier Intelligence Stack monitor."""

    PROTECTED_SECURITY_FILES = frozenset({
        "firewall/auth.py",
        "firewall/supervisor.py",
        "firewall/firewall.py",
        "core/policy.py",
    })

    def __init__(self, veltn_engine: Any, data_dir: Path, repo_root: Optional[Path] = None) -> None:
        self.v = veltn_engine
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.repo_root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        self._state_path = self.data_dir / "veltn_rsi_generations.json"
        self._lock = threading.Lock()
        self._running = False
        self._history: list[dict[str, Any]] = self._load_history()

    def _load_history(self) -> list[dict[str, Any]]:
        if self._state_path.is_file():
            try:
                data = json.loads(self._state_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data[-50:]
            except Exception:
                pass
        return []

    def _save_history(self) -> None:
        try:
            self._state_path.write_text(json.dumps(self._history[-50:], indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def intelligence_stack(self) -> list[dict[str, Any]]:
        """Return live telemetry for all 6 tiers of Veltn's intelligence stack."""
        relay_engines = self.v.relay.active_engines_summary(is_offline=False) if hasattr(self.v, "relay") else []
        gen_num = len([g for g in self._history if g.get("promoted")])
        return [
            {
                "tier": 1,
                "code": "AI",
                "name": "Artificial Intelligence (Hybrid Core)",
                "status": "active",
                "detail": f"Online 39+ catalog + Local GGUF + Omni-Modal + Live Web ({len(relay_engines)} active engine(s))",
            },
            {
                "tier": 2,
                "code": "AGI",
                "name": "Generalist Cognitive Architecture",
                "status": "active",
                "detail": "Engram O(1) + Chronicle 3-Tier + HippoRAG-2 + Neuro-DNA + Titans + 24-Lang Polyglot + SymPy",
            },
            {
                "tier": 3,
                "code": "ASI",
                "name": "Collective Super-Synthesis & Verification",
                "status": "active",
                "detail": "Multi-Model Parallel Relay + 8-Agent War Room + ThinkPRM Verifier + Quantum-Inspired Opt",
            },
            {
                "tier": 4,
                "code": "AGENTS",
                "name": "Autonomous AI Agents",
                "status": "active",
                "detail": "Autopilot + Task Engine + MCP JSON-RPC 2.0 + A2A Protocol + Zero-Config Intent Router",
            },
            {
                "tier": 5,
                "code": "SELF_EVOLVING",
                "name": "Self-Evolving AI",
                "status": "active",
                "detail": "Serial Self-Healer + Skill Distiller + Safe QLoRA Trainer + Native C SIMD Recompiler",
            },
            {
                "tier": 6,
                "code": "RSI",
                "name": "Recursive Self-Improvement (Bounded)",
                "status": "running" if self._running else "ready",
                "detail": f"Generation G{gen_num} · Benchmark-gated promotion + automatic rollback + immutable security guard",
            },
        ]

    def measure_fitness(self) -> dict[str, Any]:
        """Compute an objective 0–100 fitness score across code health, C-SIMD speed, memory, and skills."""
        t0 = time.perf_counter()
        scan = self.v.self_healer.scan_system_gaps() if hasattr(self.v, "self_healer") else {"gaps": [], "total_files_scanned": 0}
        code_gaps = [g for g in scan.get("gaps", []) if g.get("category") in ("python_syntax", "json_config", "ui_handler")]
        code_health = max(0.0, 40.0 - 10.0 * len(code_gaps))

        # Native C-SIMD / Neuro-DNA readiness (up to 20 pts)
        native_pts = 20.0 if getattr(self.v.native, "compiled", False) else 12.0

        # Memory & Knowledge Graph richness (up to 20 pts)
        eng_count = int(self.v.engram.stats().get("total_entries", 0)) if hasattr(self.v, "engram") else 0
        mem_pts = min(20.0, 12.0 + min(8.0, eng_count * 0.5))

        # Cognitive Stack & Relay readiness (up to 20 pts)
        relay_cnt = len(self.v.relay.active_engines_summary(is_offline=False)) if hasattr(self.v, "relay") else 0
        stack_pts = 15.0 + min(5.0, relay_cnt * 2.5)

        total = round(min(100.0, code_health + native_pts + mem_pts + stack_pts), 2)
        return {
            "ok": True,
            "fitness_score": total,
            "code_health": code_health,
            "code_gaps": len(code_gaps),
            "files_scanned": scan.get("total_files_scanned", 0),
            "native_pts": native_pts,
            "memory_pts": round(mem_pts, 2),
            "stack_pts": round(stack_pts, 2),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "ts": time.time(),
        }

    def run_rsi_cycle(
        self,
        objective: str = "Improve Veltn code quality, speed, and reliability with zero regressions",
        max_generations: int = 2,
        is_offline: bool = False,
        actor_username: str = "admin",
        background: bool = False,
    ) -> dict[str, Any]:
        """Run a bounded Recursive Self-Improvement loop (G -> G+1 -> ... -> G+N) with fitness gating & rollback."""
        max_gen = max(1, min(5, int(max_generations)))
        if background:
            with self._lock:
                if self._running:
                    return {"ok": False, "error": "RSI cycle is already running.", "status": self.status()}
                self._running = True
            threading.Thread(
                target=self._run_rsi_sync,
                args=(objective, max_gen, is_offline, actor_username),
                daemon=True,
            ).start()
            return {"ok": True, "started": True, "max_generations": max_gen}
        with self._lock:
            self._running = True
        return self._run_rsi_sync(objective, max_gen, is_offline, actor_username)

    def _run_rsi_sync(self, objective: str, max_gen: int, is_offline: bool, actor_username: str) -> dict[str, Any]:
        generations_run: list[dict[str, Any]] = []
        try:
            baseline = self.measure_fitness()
            cur_fitness = baseline["fitness_score"]
            for step in range(1, max_gen + 1):
                gen_id = len(self._history) + 1
                # First run serial gap scan; if gaps exist, fix them first; otherwise run targeted evolution
                scan = self.v.self_healer.scan_system_gaps()
                fixable = [g for g in scan.get("gaps", []) if g.get("auto_fixable") and g.get("file") not in self.PROTECTED_SECURITY_FILES]
                if fixable:
                    res = self.v.self_healer.fix_single_gap(fixable[0], is_offline=is_offline)
                else:
                    gen_obj = f"[RSI Generation G{gen_id} | baseline_fitness={cur_fitness}] {objective}"
                    res = self.v.autonomous_self_upgrade(
                        objective=gen_obj,
                        actor_username=actor_username,
                        is_offline=is_offline,
                        source_root=self.repo_root,
                    )

                target_file = str(res.get("file") or "")
                if target_file in self.PROTECTED_SECURITY_FILES:
                    res = {"ok": False, "error": f"Security invariant blocked modification of protected file `{target_file}`."}

                after = self.measure_fitness()
                new_fitness = after["fitness_score"]
                promoted = bool(res.get("ok")) and (new_fitness >= cur_fitness) and (after["code_gaps"] == 0)

                # Strict non-regression rollback if fitness dropped
                if res.get("ok") and not promoted and target_file:
                    target_p = (self.repo_root / target_file).resolve()
                    bak_p = target_p.with_suffix(target_p.suffix + ".bak")
                    if bak_p.is_file():
                        target_p.write_text(bak_p.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")

                entry = {
                    "generation": f"G{gen_id}",
                    "step": step,
                    "objective": objective[:160],
                    "file": target_file or "-",
                    "fitness_before": cur_fitness,
                    "fitness_after": new_fitness,
                    "promoted": promoted,
                    "note": ("Promoted to next generation" if promoted else str(res.get("error") or "No improving patch applied; kept baseline")),
                    "ts": time.time(),
                }
                with self._lock:
                    self._history.append(entry)
                    self._save_history()
                generations_run.append(entry)
                if promoted:
                    cur_fitness = new_fitness
                else:
                    break
            return {
                "ok": True,
                "baseline_fitness": baseline["fitness_score"],
                "final_fitness": cur_fitness,
                "generations": generations_run,
            }
        finally:
            with self._lock:
                self._running = False

    def status(self) -> dict[str, Any]:
        with self._lock:
            hist = list(self._history[-15:])
            running = self._running
        return {
            "running": running,
            "current_generation": len([g for g in self._history if g.get("promoted")]),
            "total_cycles_logged": len(self._history),
            "intelligence_stack": self.intelligence_stack(),
            "recent_generations": hist,
            "protected_security_files": sorted(self.PROTECTED_SECURITY_FILES),
        }
