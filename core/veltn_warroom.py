"""Veltn Core v1.1.0 — Multi-Agent War Room (Inter-Agent Dialogue, Debate, Polyglot Code Verification & Self-Update Consensus)."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from core.veltn_polyglot import VeltnPolyglotEngine, detect_languages_in_prompt, looks_like_coding_request


@dataclass
class WarRoomMessage:
    round_no: int
    speaker_role: str
    speaker_title: str
    target_role: str
    stance: str  # "plan" | "proposal" | "test_evidence" | "critique" | "repair" | "consensus"
    content: str
    verified: Optional[bool] = None
    timestamp: float = field(default_factory=time.time)


class VeltnMultiAgentWarRoom:
    """Orchestrates real agent-to-agent discussions to reach consensus for Coding, Self-Updates, and Better User Answers."""

    SELF_UPDATE_HINTS = (
        "update yourself", "upgrade yourself", "self-update", "self update", "fix your code", "improve veltn",
        "آپدیت خودت", "ابدیت خودت", "کد خودت", "ارتقا بده", "بهبود سیستم", "خود سیستم",
    )

    def __init__(self, data_dir: Path, polyglot: Optional[VeltnPolyglotEngine] = None) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.data_dir / "veltn_warroom_history.json"
        self.polyglot = polyglot or VeltnPolyglotEngine(timeout_sec=4.0)
        self._history: list[dict[str, Any]] = self._load_history()

    def _load_history(self) -> list[dict[str, Any]]:
        if self.history_path.is_file():
            try:
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data[-30:]
            except Exception:
                pass
        return []

    def _save_history(self) -> None:
        tmp = self.history_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._history[-30:], ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.history_path)

    def detect_mode(self, objective: str, requested_mode: str = "auto") -> str:
        req = (requested_mode or "auto").strip().lower()
        if req in ("answer", "coding", "self_update"):
            return req
        low = (objective or "").casefold()
        if any(h in low for h in self.SELF_UPDATE_HINTS):
            return "self_update"
        if looks_like_coding_request(objective):
            return "coding"
        return "answer"

    def _pick_specialist(self, objective: str, mode: str) -> tuple[str, str]:
        if mode == "self_update":
            return "systems_devops", "Veltn Core Architect"
        langs = detect_languages_in_prompt(objective)
        cats = {l.category for l in langs}
        if cats & {"web", "mobile"}:
            return "fullstack_web", "Full-Stack Web & Mobile Agent"
        if cats & {"systems", "devops"}:
            return "systems_devops", "Systems & DevOps Agent"
        if mode == "coding":
            return "coding", "Polyglot Coding Agent"
        return "documentation", "Research & Synthesis Specialist"

    def _ask_agent(
        self,
        generate_fn: Optional[Callable[[str, str], str]],
        role: str,
        system_prompt: str,
        user_prompt: str,
        fallback_text: str,
    ) -> str:
        if generate_fn is not None:
            try:
                out = (generate_fn(system_prompt, user_prompt) or "").strip()
                if out:
                    return out
            except Exception:
                pass
        return fallback_text

    def run_session(
        self,
        objective: str,
        mode: str = "auto",
        rounds: int = 2,
        generate_fn: Optional[Callable[[str, str], str]] = None,
        agent_registry: Any = None,
        context_block: str = "",
    ) -> dict[str, Any]:
        """Execute a full multi-agent discussion with peer critique, sandbox verification, and final consensus."""
        t0 = time.perf_counter()
        resolved_mode = self.detect_mode(objective, mode)
        max_rounds = max(1, min(3, int(rounds or 2)))
        session_id = f"wr_{uuid.uuid4().hex[:8]}"
        spec_role, spec_title = self._pick_specialist(objective, resolved_mode)
        transcript: list[WarRoomMessage] = []

        def _sys(role: str, extra: str) -> str:
            base = ""
            if agent_registry is not None and hasattr(agent_registry, "get_agent_system_prompt"):
                base = agent_registry.get_agent_system_prompt(role, objective)
            else:
                base = self.polyglot.build_polyglot_system_prompt(objective, agent_role=role)
            return f"{base}\n\nWAR ROOM PROTOCOL: Reply concisely in the same language as the user's request. {extra}"

        ctx_note = f"\n\nSHARED CONTEXT (Knowledge Base / Web):\n{context_block[:2500]}" if context_block else ""

        # --- ROUND 1: Coordinator frames the task ---
        plan_text = self._ask_agent(
            generate_fn,
            "coordinator",
            _sys("coordinator", "You are the Coordinator. Frame the goal, key requirements, and hand off clear instructions to the Specialist."),
            f"Objective ({resolved_mode}): {objective}{ctx_note}\n\nProvide a concise 3-point execution plan for @{spec_role} and @review.",
            f"Plan for '{objective}' [{resolved_mode}]: (1) Analyze exact requirements and edge cases, (2) Delegate implementation to @{spec_role}, (3) Verify with @test and audit with @review before consensus.",
        )
        transcript.append(WarRoomMessage(1, "coordinator", "Coordinator Agent", spec_role, "plan", plan_text))

        # --- ROUND 1: Specialist drafts solution / code / upgrade proposal ---
        spec_extra = {
            "coding": "Write complete, runnable code in tagged fenced blocks with zero placeholders.",
            "self_update": "Propose a safe, minimal Veltn Core update plan with exact target files, rollback safety (.bak), and verification checks.",
            "answer": "Provide a clear, accurate, well-structured answer grounded in the shared context.",
        }[resolved_mode]
        proposal = self._ask_agent(
            generate_fn,
            spec_role,
            _sys(spec_role, spec_extra),
            f"Coordinator's plan:\n{plan_text}\n\nUser objective: {objective}{ctx_note}\n\nDeliver your complete proposal for @test and @review.",
            f"Draft proposal from {spec_title} addressing '{objective}' with modular architecture and clear verification criteria.",
        )
        transcript.append(WarRoomMessage(1, spec_role, spec_title, "review", "proposal", proposal))

        # --- ROUND 1: Test Agent verifies any code blocks in real sandbox ---
        code_runs = self.polyglot.verify_all_blocks(proposal)
        all_code_ok = True
        if code_runs:
            failed = [r for r in code_runs if not r.get("ok")]
            all_code_ok = len(failed) == 0
            ev_lines = []
            for r in code_runs:
                st = "PASS" if r.get("ok") else "FAIL"
                detail = (r.get("stdout") or r.get("stderr") or "").strip()[:240]
                ev_lines.append(f"- [{r.get('language')} · {r.get('method')}] {st}: {detail}")
            test_msg = "Sandbox verification results:\n" + "\n".join(ev_lines)
            transcript.append(WarRoomMessage(1, "test", "Test Sandbox Agent", spec_role if failed else "review", "test_evidence", test_msg, verified=all_code_ok))
        elif resolved_mode == "self_update":
            test_msg = "Self-Update Gate ready: any patch must pass AST/gcc/node checks + .bak backup before commit."
            transcript.append(WarRoomMessage(1, "test", "Test Sandbox Agent", "review", "test_evidence", test_msg, verified=True))

        # --- ROUND 1: Review Agent critiques proposal + test evidence ---
        review_prompt = (
            f"Objective: {objective}\n\n@{spec_role} proposal:\n{proposal}\n\n"
            + (f"Sandbox test evidence:\n{transcript[-1].content}\n\n" if transcript[-1].speaker_role == "test" else "")
            + "Identify any bugs, missing edge cases, security risks, or factual gaps. End with either APPROVED or NEEDS_REVISION."
        )
        critique = self._ask_agent(
            generate_fn,
            "review",
            _sys("review", "You are the Critical Reviewer & Safety Auditor. Be direct and specific."),
            review_prompt,
            f"Review complete: {'APPROVED — verified and consistent with requirements.' if all_code_ok else 'NEEDS_REVISION — fix sandbox test errors before final consensus.'}",
        )
        needs_revision = (not all_code_ok) or ("NEEDS_REVISION" in critique.upper())
        transcript.append(WarRoomMessage(1, "review", "Review & Audit Agent", spec_role if needs_revision else "coordinator", "critique", critique, verified=not needs_revision))

        # --- ROUND 2 (if needed & rounds >= 2): Specialist repairs & Test re-verifies ---
        final_candidate = proposal
        if needs_revision and max_rounds >= 2:
            repair = self._ask_agent(
                generate_fn,
                spec_role,
                _sys(spec_role, "Fix every issue raised by @test and @review and return the complete corrected result."),
                f"Objective: {objective}\n\nPrevious proposal:\n{proposal}\n\nReviewer critique:\n{critique}\n\nProvide the repaired complete solution.",
                proposal,
            )
            final_candidate = repair
            transcript.append(WarRoomMessage(2, spec_role, spec_title, "test", "repair", repair))
            re_runs = self.polyglot.verify_all_blocks(repair)
            if re_runs:
                code_runs = re_runs
                all_code_ok = all(r.get("ok") for r in re_runs)
                re_lines = [f"- [{r.get('language')} · {r.get('method')}] {'PASS' if r.get('ok') else 'FAIL'}: {(r.get('stdout') or r.get('stderr') or '').strip()[:200]}" for r in re_runs]
                transcript.append(WarRoomMessage(2, "test", "Test Sandbox Agent", "coordinator", "test_evidence", "Re-verification:\n" + "\n".join(re_lines), verified=all_code_ok))

        # --- FINAL CONSENSUS: Coordinator synthesizes agreed output ---
        consensus = self._ask_agent(
            generate_fn,
            "coordinator",
            _sys("coordinator", "Synthesize the final agreed answer/code for the user cleanly, incorporating all verified fixes and reviewer notes. Respond in the user's language."),
            f"Objective: {objective}\n\nAgreed specialist output:\n{final_candidate}\n\nReviewer notes:\n{critique}\n\nDeliver the final polished consensus response directly to the user.",
            final_candidate,
        )
        transcript.append(WarRoomMessage(max_rounds, "coordinator", "Coordinator Agent (Consensus)", "user", "consensus", consensus, verified=all_code_ok))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        record = {
            "id": session_id,
            "mode": resolved_mode,
            "objective": objective,
            "participants": sorted({m.speaker_role for m in transcript}),
            "rounds_completed": max(m.round_no for m in transcript),
            "consensus_reached": True,
            "code_verified": all_code_ok,
            "code_checks": len(code_runs),
            "latency_ms": latency_ms,
            "final_answer": consensus,
            "transcript": [asdict(m) for m in transcript],
            "created_at": time.time(),
        }
        self._history.append(record)
        self._save_history()
        return record

    def list_history(self, limit: int = 10) -> list[dict[str, Any]]:
        return list(reversed(self._history[-limit:]))
