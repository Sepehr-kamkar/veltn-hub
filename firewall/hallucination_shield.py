"""Risk-tiered Multi-Stage Hallucination Shield (/firewall/hallucination_shield.py)."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Sequence

from memory.sqlite_memory import MemoryRecord


@dataclass(frozen=True)
class ShieldReport:
    passed: bool
    confidence: float
    risk_tier: str  # "low", "medium", "high"
    warnings: tuple[str, ...] = ()


class HallucinationShield:
    """Performs risk-tiered cross-verification (syntax, grounding, confidence scoring)."""

    CODE_BLOCK_RE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL | re.IGNORECASE)

    def __init__(self, warn_only: bool = False) -> None:
        self.warn_only = bool(warn_only)

    def verify(
        self,
        response_text: str,
        risk_tier: str = "medium",
        retrieved_memories: Sequence[MemoryRecord] = (),
    ) -> ShieldReport:
        warnings: list[str] = []
        confidence = 0.85

        if not response_text.strip():
            return ShieldReport(passed=False, confidence=0.0, risk_tier=risk_tier, warnings=("Empty response",))

        if risk_tier == "low":
            return ShieldReport(passed=True, confidence=0.9, risk_tier=risk_tier)

        # Stage 1: AST syntax check on any fenced Python code blocks
        for idx, code in enumerate(self.CODE_BLOCK_RE.findall(response_text), start=1):
            try:
                ast.parse(code)
            except SyntaxError as exc:
                warnings.append(f"Code block #{idx} syntax error: {exc.msg}")
                confidence -= 0.4

        # Stage 2: Memory grounding check for high-risk responses
        if risk_tier == "high" and retrieved_memories:
            resp_lower = response_text.lower()
            overlap = sum(
                1 for m in retrieved_memories if any(w in resp_lower for w in m.title.lower().split() if len(w) > 3)
            )
            if overlap == 0:
                warnings.append("Low overlap with retrieved memory context.")
                confidence -= 0.2

        confidence = max(0.0, min(1.0, round(confidence, 2)))
        passed = confidence >= 0.5 and not any("syntax error" in w for w in warnings)
        if self.warn_only:
            return ShieldReport(passed=True, confidence=max(confidence, 0.5), risk_tier=risk_tier, warnings=tuple(warnings))
        return ShieldReport(passed=passed, confidence=confidence, risk_tier=risk_tier, warnings=tuple(warnings))
