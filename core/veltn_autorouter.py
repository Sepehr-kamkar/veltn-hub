"""Veltn Core v1.1.0 — Autonomous Zero-Config Model, Service & Multi-Agent Router (/core/veltn_autorouter.py)."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Any, Optional

from core.veltn_polyglot import detect_languages_in_prompt, looks_like_coding_request



_TEMP_TLS = threading.local()


def set_active_temperature(value: float) -> None:
    _TEMP_TLS.temperature = max(0.0, min(1.5, float(value)))


def get_active_temperature(default: float = 0.3) -> float:
    val = getattr(_TEMP_TLS, "temperature", None)
    return float(val) if val is not None else float(default)


@dataclass
class AutoRouteDecision:
    strategy: str  # "fast_local" | "live_web_research" | "polyglot_coding" | "deep_reasoning" | "multi_agent_warroom" | "self_update_council"
    service: str   # "local_veltn_engine" | "connected_ai_api" | "hybrid_collective"
    preferred_model_hint: str
    use_warroom: bool
    warroom_mode: str
    warroom_rounds: int
    deep: bool
    wants_web: bool
    reason: str
    temperature: float = 0.35
    top_p: float = 0.90

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VeltnAutoRouter:
    """Automatically selects the optimal model, service, and single-vs-multi-agent strategy without any manual user dropdowns."""

    SELF_UPDATE_HINTS = (
        "update yourself", "upgrade yourself", "self-update", "self update", "fix your code", "improve veltn",
        "آپدیت خودت", "ابدیت خودت", "کد خودت", "ارتقا بده", "بهبود سیستم", "خود سیستم",
    )
    MULTI_AGENT_HINTS = (
        "debate", "war room", "consensus", "multi-agent", "multiple agents", "architect and review",
        "باهم صحبت", "چند ایجنت", "همفکری", "هم‌فکری", "به نتیجه برس", "مناظره", "تحلیل جامع",
    )
    IMAGE_GEN_HINTS = (
        "generate image", "create image", "draw a", "make a picture", "text to image",
        "عکس بساز", "تصویر بساز", "تولید عکس", "تولید تصویر", "یک عکس از", "نقاشی بکش",
    )
    VIDEO_GEN_HINTS = (
        "generate video", "create video", "make a video", "text to video", "animate",
        "ویدیو بساز", "ویدئو بساز", "ویدعو بساز", "تولید ویدیو", "کلیپ بساز",
    )
    QUANTUM_HINTS = (
        "quantum", "qubit", "qiskit", "pennylane", "openqasm", "qasm", "qpu", "entanglement", "bell state", "qaoa",
        "post-quantum", "kyber", "ml-kem", "dilithium", "statevector",
        "کوانتوم", "کوانتومی", "کیوبیت", "درهم تنیدگی", "درهم‌تنیدگی", "مدار کوانتومی", "پسا کوانتومی",
    )
    CREATIVE_HINTS = (
        "story", "poem", "creative", "brainstorm", "slogan", "copywriting", "marketing", "novel", "imagine",
        "داستان", "شعر", "خلاقانه", "ایده", "ایده‌پردازی", "تبلیغ", "کپشن", "نام برند", "شعار",
    )
    DEEP_HINTS = (
        "compare", "architecture", "strategy", "trade-off", "design", "step by step", "detailed",
        "مقایسه", "معماری", "استراتژی", "طراحی", "گام به گام", "کامل توضیح", "تحلیل",
    )

    def route(
        self,
        prompt: str,
        *,
        is_offline: bool = False,
        needs_web: bool = False,
        has_connected_apis: bool = False,
        has_local_model: bool = True,
        kb_hit_count: int = 0,
        from_work_studio: bool = False,
    ) -> AutoRouteDecision:
        text = (prompt or "").strip()
        low = text.casefold()
        langs = detect_languages_in_prompt(text)
        is_coding = looks_like_coding_request(text)
        is_self_update = any(h in low for h in self.SELF_UPDATE_HINTS)
        wants_warroom_explicit = any(h in low for h in self.MULTI_AGENT_HINTS)
        is_complex = len(text) >= 180 or len(langs) >= 2 or any(h in low for h in self.DEEP_HINTS)
        is_creative = (not is_coding) and any(h in low for h in self.CREATIVE_HINTS)

        # Service selection: local first when offline or no external API; hybrid/API for heavy tasks when online & connected
        def _pick_service(heavy: bool) -> tuple[str, str]:
            if is_offline or not has_connected_apis:
                return ("local_veltn_engine", "qwen2.5-coder:14b" if is_coding else "veltn-local-auto")
            if heavy:
                return ("hybrid_collective", "best_coding_api_or_local" if is_coding else "best_reasoning_api_or_local")
            if has_local_model:
                return ("local_veltn_engine", "veltn-local-fast")
            return ("connected_ai_api", "best_available_api")

        if any(h in low for h in self.VIDEO_GEN_HINTS):
            svc, hint = _pick_service(heavy=True)
            return AutoRouteDecision(
                strategy="video_generation",
                service=svc,
                preferred_model_hint="veltn-omnimodal-video",
                use_warroom=False,
                warroom_mode="answer",
                warroom_rounds=1,
                deep=False,
                wants_web=False,
                reason="Detected video generation request -> Auto-routed to Veltn Omni-Modal Video Engine.",
            )
        if any(h in low for h in self.IMAGE_GEN_HINTS):
            svc, hint = _pick_service(heavy=False)
            return AutoRouteDecision(
                strategy="image_generation",
                service=svc,
                preferred_model_hint="veltn-omnimodal-image",
                use_warroom=False,
                warroom_mode="answer",
                warroom_rounds=1,
                deep=False,
                wants_web=False,
                reason="Detected image generation request -> Auto-routed to Veltn Omni-Modal Image Engine.",
            )

        is_quantum = any(h in low for h in self.QUANTUM_HINTS)
        if is_quantum:
            svc, hint = _pick_service(heavy=True)
            return AutoRouteDecision(
                strategy="quantum_hybrid",
                service=svc,
                preferred_model_hint=hint,
                use_warroom=from_work_studio,
                warroom_mode="coding" if is_coding else "answer",
                warroom_rounds=2,
                deep=True,
                wants_web=(not is_offline) and needs_web,
                reason="Detected quantum computing / quantum data / PQC task -> Auto-routed to Hybrid Quantum Engine (QPU -> Statevector + OpenQASM 3.0 + PQC).",
                temperature=0.15,
                top_p=0.85,
            )

        if is_self_update:
            svc, hint = _pick_service(heavy=True)
            return AutoRouteDecision(
                strategy="self_update_council",
                service=svc,
                preferred_model_hint=hint,
                use_warroom=True,
                warroom_mode="self_update",
                warroom_rounds=2,
                deep=True,
                wants_web=False,
                reason="Detected self-upgrade objective -> routed to Safe Self-Update Multi-Agent Council.",
                temperature=0.12,
                top_p=0.85,
            )

        if wants_warroom_explicit or (from_work_studio and (is_coding or is_complex)):
            svc, hint = _pick_service(heavy=True)
            return AutoRouteDecision(
                strategy="multi_agent_warroom",
                service=svc,
                preferred_model_hint=hint,
                use_warroom=True,
                warroom_mode="coding" if is_coding else "answer",
                warroom_rounds=2,
                deep=True,
                wants_web=(not is_offline) and needs_web,
                reason="Complex/collaborative task -> routed automatically to Multi-Agent War Room.",
                temperature=0.15 if is_coding else (0.90 if is_creative else 0.45),
                top_p=0.88 if is_coding else 0.92,
            )

        if is_coding:
            svc, hint = _pick_service(heavy=is_complex)
            return AutoRouteDecision(
                strategy="polyglot_coding",
                service=svc,
                preferred_model_hint=hint,
                use_warroom=False,
                warroom_mode="coding",
                warroom_rounds=2,
                deep=is_complex,
                wants_web=(not is_offline) and needs_web,
                reason=f"Detected coding task ({', '.join(l.name for l in langs[:3]) or 'general'}) -> Polyglot Coding Engine.",
                temperature=0.15,
                top_p=0.85,
            )

        if needs_web and not is_offline:
            svc, hint = _pick_service(heavy=is_complex)
            return AutoRouteDecision(
                strategy="live_web_research",
                service=svc,
                preferred_model_hint=hint,
                use_warroom=False,
                warroom_mode="answer",
                warroom_rounds=1,
                deep=is_complex,
                wants_web=True,
                reason="Detected live/fresh information query -> Live Deep Web Research + Grounding.",
                temperature=0.30,
                top_p=0.90,
            )

        if is_complex or kb_hit_count >= 2:
            svc, hint = _pick_service(heavy=True)
            return AutoRouteDecision(
                strategy="deep_reasoning",
                service=svc,
                preferred_model_hint=hint,
                use_warroom=False,
                warroom_mode="answer",
                warroom_rounds=2,
                deep=True,
                wants_web=False,
                reason="Multi-part reasoning or multi-document RAG query -> Deep Reasoning route.",
                temperature=0.95 if is_creative else 0.45,
                top_p=0.95 if is_creative else 0.90,
            )

        svc, hint = _pick_service(heavy=False)
        return AutoRouteDecision(
            strategy="fast_local",
            service=svc,
            preferred_model_hint=hint,
            use_warroom=False,
            warroom_mode="answer",
            warroom_rounds=1,
            deep=False,
            wants_web=False,
            reason="Creative ideation query -> Dynamic High-Creativity Temperature (0.95)." if is_creative else "Standard direct query -> Fast Local Veltn Engine.",
            temperature=0.95 if is_creative else 0.45,
            top_p=0.95 if is_creative else 0.90,
        )


class MeasuredModelRouter:
    """Routes tasks to tiny-fast vs large models and picks the highest-scoring model per language."""

    DEFAULT_MODEL_PROFILES: dict[str, dict[str, Any]] = {
        "veltn-tiny-fast": {
            "tier": "tiny",
            "latency_ms": 18.0,
            "quality_score": 0.78,
            "language_coverage": {"en": 0.84, "es": 0.80, "fr": 0.80, "de": 0.79, "zh": 0.76},
        },
        "veltn-multilingual-7b": {
            "tier": "large",
            "latency_ms": 85.0,
            "quality_score": 0.92,
            "language_coverage": {
                "en": 0.94, "fa": 0.92, "ar": 0.91, "zh": 0.93, "ja": 0.91, "ko": 0.90,
                "hi": 0.89, "ru": 0.92, "tr": 0.90, "he": 0.88, "th": 0.87, "vi": 0.89,
                "es": 0.93, "fr": 0.93, "de": 0.92, "ur": 0.88, "uk": 0.90,
            },
        },
    }

    def __init__(self, profiles: dict[str, dict[str, Any]] | None = None) -> None:
        self.profiles = dict(profiles or self.DEFAULT_MODEL_PROFILES)

    def route(self, prompt: str, lang_code: str = "en") -> dict[str, Any]:
        p = (prompt or "").strip()
        base_lang = (lang_code or "en").lower().split("-", 1)[0]
        hard_cues = ("prove", "refactor", "architecture", "benchmark", "sql", "algorithm", "```", "integral", "debug")
        is_hard = len(p) > 220 or any(c in p.lower() for c in hard_cues)

        candidates = list(self.profiles.items())
        if not is_hard:
            # Prefer fast tiny model when its language score is >= 0.75
            tiny_cands = [
                (mid, meta) for mid, meta in candidates
                if meta.get("tier") == "tiny" and meta.get("language_coverage", {}).get(base_lang, 0.0) >= 0.75
            ]
            if tiny_cands:
                mid, meta = min(tiny_cands, key=lambda kv: kv[1].get("latency_ms", 999.0))
                return {"model_id": mid, "tier": "tiny", "lang": base_lang, "lang_score": meta["language_coverage"].get(base_lang, 0.75), "reason": "simple_turn_fast_model"}

        # Hard task or non-tiny language: choose highest multilingual eval score for `base_lang`
        mid, meta = max(
            candidates,
            key=lambda kv: (kv[1].get("language_coverage", {}).get(base_lang, kv[1].get("quality_score", 0.5)), -kv[1].get("latency_ms", 999.0)),
        )
        return {
            "model_id": mid,
            "tier": meta.get("tier", "large"),
            "lang": base_lang,
            "lang_score": meta.get("language_coverage", {}).get(base_lang, meta.get("quality_score", 0.5)),
            "reason": "best_multilingual_quality_model",
        }
