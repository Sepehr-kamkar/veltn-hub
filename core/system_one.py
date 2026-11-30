"""System One deterministic decision & routing engine (/core/system_one.py).

Inspired by Colibrì's POST /v1/systemone: answers typed 'choice' and 'noul' (yes/no) questions
with calibrated probability distributions, confidence, and entropy without unconstrained prose generation.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DecisionResult:
    question_id: str
    question_type: str  # "choice" | "noul"
    chosen: str
    probabilities: dict[str, float]
    confidence: float  # 0.0 (flat) to 1.0 (certain)
    entropy: float


def _tokenize(text: str) -> set[str]:
    norm = text.casefold().replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
    return set(re.findall(r"[\w]+", norm))


def _softmax(scores: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    if not scores:
        return {}
    t = max(0.05, temperature)
    max_s = max(scores.values())
    exps = {k: math.exp((v - max_s) / t) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(v / total, 4) for k, v in exps.items()}


def _entropy_and_confidence(probs: dict[str, float]) -> tuple[float, float]:
    n = len(probs)
    if n <= 1:
        return 0.0, 1.0
    ent = -sum(p * math.log(max(1e-12, p)) for p in probs.values())
    max_ent = math.log(n)
    conf = max(0.0, min(1.0, 1.0 - (ent / max_ent)))
    return round(ent, 4), round(conf, 4)


class SystemOneEngine:
    """Fast calibrated decision scoring for routing, review verdicts, and safety gates."""

    _RISK_SIGNALS = {
        "no tests", "untested", "delete", "drop table", "rm -rf", "bypass",
        "disable firewall", "secret", "password", "overflow", "breaks", "crash",
        "خطرناک", "حذف", "بدون تست", "خراب",
    }
    _SAFE_SIGNALS = {
        "passed", "verified", "all tests", "clean", "safe", "ok", "approved",
        "تایید", "پاس شد", "سالم",
    }

    def evaluate(self, state: str | dict[str, Any], questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Evaluate typed System One questions against a text or JSON state."""
        state_text = state if isinstance(state, str) else str(state)
        state_lower = state_text.casefold()
        state_tokens = _tokenize(state_text)
        decisions: dict[str, dict[str, Any]] = {}

        for qid, qspec in questions.items():
            qtype = str(qspec.get("type", "choice")).lower()
            instructions = str(qspec.get("instructions", ""))
            if qtype == "noul":
                risk_hits = sum(1 for s in self._RISK_SIGNALS if s in state_lower)
                safe_hits = sum(1 for s in self._SAFE_SIGNALS if s in state_lower)
                q_asks_risk = any(w in instructions.casefold() for w in ("risk", "danger", "bug", "fail", "خطر", "مشکل"))
                if q_asks_risk:
                    yes_score = 0.6 * risk_hits - 0.5 * safe_hits
                else:
                    yes_score = 0.5 * safe_hits - 0.6 * risk_hits
                probs = _softmax({"yes": yes_score, "no": -yes_score}, temperature=0.8)
                chosen = "yes" if probs["yes"] >= probs["no"] else "no"
                ent, conf = _entropy_and_confidence(probs)
                decisions[qid] = asdict(DecisionResult(qid, "noul", chosen, probs, conf, ent))
            else:
                criteria = qspec.get("criteria") or {}
                if not isinstance(criteria, dict) or not criteria:
                    raise ValueError(f"Question '{qid}' of type 'choice' requires a non-empty 'criteria' mapping.")
                scores: dict[str, float] = {}
                for label, desc in criteria.items():
                    label_tokens = _tokenize(f"{label} {desc or ''}")
                    overlap = len(state_tokens & label_tokens)
                    bonus = 0.0
                    lbl_l = str(label).lower()
                    if any(w in lbl_l for w in ("request changes", "reject", "block", "repair", "fix")):
                        bonus += 0.9 * sum(1 for s in self._RISK_SIGNALS if s in state_lower)
                    elif any(w in lbl_l for w in ("merge", "approve", "allow", "ok")):
                        bonus += 0.9 * sum(1 for s in self._SAFE_SIGNALS if s in state_lower)
                    scores[str(label)] = float(overlap) * 0.6 + bonus
                probs = _softmax(scores, temperature=0.9)
                chosen = max(probs, key=lambda k: probs[k])
                ent, conf = _entropy_and_confidence(probs)
                decisions[qid] = asdict(DecisionResult(qid, "choice", chosen, probs, conf, ent))

        return {"ok": True, "decisions": decisions}
