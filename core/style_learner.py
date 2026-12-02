"""Multi-user & voice-aware conversational tone and prosody learner (/core/style_learner.py)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from core.multilingual import detect_language
from memory.sqlite_memory import SQLiteMemoryEngine


@dataclass
class StyleProfile:
    turns_observed: int = 0
    voice_turns: int = 0
    formality: str = "neutral"  # "casual" | "neutral" | "formal"
    verbosity: str = "concise"  # "concise" | "detailed"
    uses_technical_terms: bool = False
    preferred_language: str = "en"
    tts_rate: float = 1.0
    tts_pitch: float = 1.0

    def style_instruction(self) -> str:
        return (
            f"Adapt tone to learned style: formality={self.formality}, "
            f"verbosity={self.verbosity}, technical={self.uses_technical_terms}, "
            f"voice_rate={self.tts_rate}."
        )

    def tts_config(self, bcp47: str) -> dict[str, object]:
        return {"lang": bcp47, "rate": self.tts_rate, "pitch": self.tts_pitch}


class StyleLearner:
    """Learns tone, formality, verbosity, and voice cadence across individual users and globally."""

    CASUAL_MARKERS = ("سلام", "خوبی", "چطوری", "رفیق", "دمت گرم", "hey", "hi", "cool", "yeah", "lol", "bro")
    FORMAL_MARKERS = ("احترام", "جناب", "لطفاً", "خواهشمندم", "please", "kindly", "regarding", "sincerely")
    TECH_MARKERS = ("api", "sqlite", "docker", "python", "linux", "gpu", "cpu", "کد", "معماری", "سرور")

    def __init__(self, memory: SQLiteMemoryEngine) -> None:
        self._memory = memory
        self._profiles: dict[str, StyleProfile] = {}

    def _profile_key(self, user_id: str) -> str:
        return f"style:{user_id}"

    @staticmethod
    def _has_marker(text: str, markers: tuple[str, ...]) -> bool:
        return any(re.search(rf"(?<!\w){re.escape(m)}(?!\w)", text) for m in markers)

    def get_profile(self, user_id: str = "global") -> StyleProfile:
        if user_id in self._profiles:
            return self._profiles[user_id]
        key = self._profile_key(user_id)
        hits = self._memory.search(key, tier="procedural", limit=1)
        if hits and hits[0].title == key:
            try:
                data = json.loads(hits[0].content)
                prof = StyleProfile(
                    turns_observed=int(data.get("turns_observed", 0)),
                    voice_turns=int(data.get("voice_turns", 0)),
                    formality=str(data.get("formality", "neutral")),
                    verbosity=str(data.get("verbosity", "concise")),
                    uses_technical_terms=bool(data.get("uses_technical_terms", False)),
                    preferred_language=str(data.get("preferred_language", "en")),
                    tts_rate=float(data.get("tts_rate", 1.0)),
                    tts_pitch=float(data.get("tts_pitch", 1.0)),
                )
                self._profiles[user_id] = prof
                return prof
            except (json.JSONDecodeError, ValueError):
                pass
        prof = StyleProfile()
        self._profiles[user_id] = prof
        return prof

    def _update_single(
        self,
        user_id: str,
        message: str,
        is_voice: bool,
        speech_rate_wpm: float | None,
    ) -> StyleProfile:
        prof = self.get_profile(user_id)
        lowered = message.lower()
        lang = detect_language(message)
        prof.turns_observed += 1
        if is_voice:
            prof.voice_turns += 1
        prof.preferred_language = lang.code

        if self._has_marker(lowered, self.CASUAL_MARKERS):
            prof.formality = "casual"
            prof.tts_pitch = 1.05
        elif self._has_marker(lowered, self.FORMAL_MARKERS):
            prof.formality = "formal"
            prof.tts_pitch = 0.96

        if len(message.split()) > 25:
            prof.verbosity = "detailed"
        elif len(message.split()) <= 10 and prof.turns_observed <= 2:
            prof.verbosity = "concise"

        if self._has_marker(lowered, self.TECH_MARKERS):
            prof.uses_technical_terms = True

        if speech_rate_wpm is not None:
            if speech_rate_wpm > 155:
                prof.tts_rate = 1.12
            elif speech_rate_wpm < 105:
                prof.tts_rate = 0.92
            else:
                prof.tts_rate = 1.0

        key = self._profile_key(user_id)
        self._memory.add(
            tier="procedural",
            title=key,
            content=json.dumps(
                {
                    "turns_observed": prof.turns_observed,
                    "voice_turns": prof.voice_turns,
                    "formality": prof.formality,
                    "verbosity": prof.verbosity,
                    "uses_technical_terms": prof.uses_technical_terms,
                    "preferred_language": prof.preferred_language,
                    "tts_rate": prof.tts_rate,
                    "tts_pitch": prof.tts_pitch,
                }
            ),
            importance=0.9,
            is_pinned=True,
            tags=["style_profile", f"user:{user_id}"],
        )
        return prof

    def observe(
        self,
        message: str,
        user_id: str = "global",
        is_voice: bool = False,
        speech_rate_wpm: float | None = None,
    ) -> StyleProfile:
        """Learn from both the specific user and the global collective profile across all users."""
        global_prof = self._update_single("global", message, is_voice=is_voice, speech_rate_wpm=speech_rate_wpm)
        if user_id and user_id != "global":
            return self._update_single(user_id, message, is_voice=is_voice, speech_rate_wpm=speech_rate_wpm)
        return global_prof
