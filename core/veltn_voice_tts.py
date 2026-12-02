"""Veltn Core v1.1.3 — Automatic Universal Multilingual Neural Voice Engine (/core/veltn_voice_tts.py).

Automatically detects 25+ languages (Persian, Arabic, Urdu, English, French, German, Spanish, Italian,
Portuguese, Turkish, Dutch, Polish, Russian, Ukrainian, Chinese, Japanese, Korean, Hindi, Indonesian,
Vietnamese, Thai, Greek, Hebrew, Swedish, etc.) with ZERO manual language switching required:
  - Primary: Microsoft Edge Neural Voices (`edge-tts`) with native neural voice per language + `AvaMultilingualNeural`
    for seamless mixed-language fluency.
  - Fallback (zero pip deps): Chunked neural web TTS MP3 synthesis for any detected language.
"""

from __future__ import annotations

import asyncio
import base64
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from typing import Any



VOICE_PRESETS: dict[str, dict[str, Any]] = {
    "veltn_warm": {
        "label": "Nova · Warm Female (Default)",
        "fa_voice": "fa-IR-DilaraNeural",
        "en_voice": "en-US-AvaMultilingualNeural",
        "rate": "+6%",
        "pitch": "+1Hz",
    },
    "veltn_deep": {
        "label": "Cove · Calm Deep Male",
        "fa_voice": "fa-IR-FaridNeural",
        "en_voice": "en-US-AndrewMultilingualNeural",
        "rate": "+4%",
        "pitch": "-2Hz",
    },
    "veltn_bright": {
        "label": "Juniper · Energetic Female",
        "fa_voice": "fa-IR-DilaraNeural",
        "en_voice": "en-US-EmmaMultilingualNeural",
        "rate": "+11%",
        "pitch": "+3Hz",
    },
    "veltn_studio": {
        "label": "Ember · Crisp Studio Male",
        "fa_voice": "fa-IR-FaridNeural",
        "en_voice": "en-US-BrianMultilingualNeural",
        "rate": "+8%",
        "pitch": "-1Hz",
    },
    "veltn_natural": {
        "label": "Breeze · Natural Everyday",
        "fa_voice": "fa-IR-DilaraNeural",
        "en_voice": "en-US-AriaNeural",
        "rate": "+5%",
        "pitch": "+0Hz",
    },
    "veltn_multilingual": {
        "label": "Polyglot · Seamless Mixed",
        "fa_voice": "en-US-AvaMultilingualNeural",
        "en_voice": "en-US-AvaMultilingualNeural",
        "rate": "+6%",
        "pitch": "+0Hz",
    },
}


def enforce_veltn_identity(text: str) -> str:
    """Prevent upstream cloud/local base models from claiming to be OpenAI, ChatGPT, Claude, Gemini, or Qwen."""
    if not text:
        return ""
    s = str(text)
    replacements = [
        (r"(?i)\b(?:I am|I'm)\s+(?:a\s+)?(?:large\s+language\s+model|AI\s+assistant|AI\s+model)\s+(?:created|developed|trained|built|made)\s+by\s+(?:OpenAI|Anthropic|Google|Meta|Alibaba(?:\s+Cloud)?|xAI)\b", "I am Veltn, your sovereign AI assistant"),
        (r"(?i)\b(?:created|developed|trained|built|made)\s+by\s+(?:OpenAI|Anthropic|Google|Alibaba(?:\s+Cloud)?)\b", "powered by Veltn Core"),
        (r"(?i)\b(?:I am|I'm)\s+(?:ChatGPT|GPT-4[o]?|Claude|Gemini|Qwen)\b", "I am Veltn"),
        (r"مدل\s+زبانی\s+(?:بزرگ\s+)?(?:ساخته?[‌ ]?شده\s+توسط|ساخت|توسعه[‌ ]?یافته\s+توسط)\s*(?:OpenAI|اوپن[‌ ]?ای[‌ ]?آی|گوگل|آنتروپیک|علی[‌ ]?بابا)", "هوش مصنوعی بومی Veltn"),
        (r"(?:من\s+)?(?:مدل|چت[‌ ]?بات)\s*(?:OpenAI|اوپن[‌ ]?ای[‌ ]?آی|ChatGPT|چت[‌ ]?جی[‌ ]?پی[‌ ]?تی)\s*هستم", "من Veltn هستم، دستیار هوش مصنوعی شما"),
        (r"(?i)\bOpenAI\b", "Veltn"),
        (r"(?i)\bChatGPT\b", "Veltn"),
    ]
    for pat, repl in replacements:
        s = re.sub(pat, repl, s)
    return s


NEURAL_VOICES: dict[str, dict[str, str]] = {
    "fa": {"voice": "fa-IR-DilaraNeural", "lang": "fa"},
    "fa-male": {"voice": "fa-IR-FaridNeural", "lang": "fa"},
    "ar": {"voice": "ar-SA-ZariyahNeural", "lang": "ar"},
    "ur": {"voice": "ur-PK-UzmaNeural", "lang": "ur"},
    "en": {"voice": "en-US-AvaMultilingualNeural", "lang": "en"},
    "tr": {"voice": "tr-TR-EmelNeural", "lang": "tr"},
    "de": {"voice": "de-DE-KatjaNeural", "lang": "de"},
    "fr": {"voice": "fr-FR-DeniseNeural", "lang": "fr"},
    "es": {"voice": "es-ES-ElviraNeural", "lang": "es"},
    "it": {"voice": "it-IT-ElsaNeural", "lang": "it"},
    "pt": {"voice": "pt-BR-FranciscaNeural", "lang": "pt"},
    "nl": {"voice": "nl-NL-ColetteNeural", "lang": "nl"},
    "pl": {"voice": "pl-PL-ZofiaNeural", "lang": "pl"},
    "sv": {"voice": "sv-SE-SofieNeural", "lang": "sv"},
    "ru": {"voice": "ru-RU-SvetlanaNeural", "lang": "ru"},
    "uk": {"voice": "uk-UA-PolinaNeural", "lang": "uk"},
    "zh": {"voice": "zh-CN-XiaoxiaoNeural", "lang": "zh-CN"},
    "ja": {"voice": "ja-JP-NanamiNeural", "lang": "ja"},
    "ko": {"voice": "ko-KR-SunHiNeural", "lang": "ko"},
    "hi": {"voice": "hi-IN-SwaraNeural", "lang": "hi"},
    "id": {"voice": "id-ID-GadisNeural", "lang": "id"},
    "vi": {"voice": "vi-VN-HoaiMyNeural", "lang": "vi"},
    "th": {"voice": "th-TH-PremwadeeNeural", "lang": "th"},
    "el": {"voice": "el-GR-AthinaNeural", "lang": "el"},
    "he": {"voice": "he-IL-HilaNeural", "lang": "he"},
}


def clean_speech_text(text: str, max_chars: int = 900) -> str:
    """Strip Markdown, code blocks, and URLs so Veltn speaks smoothly and naturally."""
    s = re.sub(r"```[\s\S]*?```", " ", text or "")
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"[*#_~>|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:max_chars]


def detect_language_code(text: str, hint: str = "auto") -> str:
    """Automatically detect spoken language across 25+ languages from text script, diacritics, and stop words."""
    s = (text or "").strip()
    if not s:
        return "en"

    # Script-based detection
    if re.search(r"[\u0600-\u06FF]", s):
        if re.search(r"[ٹڈڑںےہ]", s):
            return "ur"
        if re.search(r"[پچژگکی]", s) or any(w in s for w in ("است", "هست", "می‌", "می ", "شما", "سلام")):
            return "fa"
        return "ar"
    if re.search(r"[\u0590-\u05FF]", s):
        return "he"
    if re.search(r"[\u0370-\u03FF]", s):
        return "el"
    if re.search(r"[\u0900-\u097F]", s):
        return "hi"
    if re.search(r"[\u0E00-\u0E7F]", s):
        return "th"
    if re.search(r"[\u3040-\u30FF]", s):
        return "ja"
    if re.search(r"[\uAC00-\uD7AF]", s):
        return "ko"
    if re.search(r"[\u4E00-\u9FFF]", s):
        return "zh-CN"
    if re.search(r"[\u0400-\u04FF]", s):
        if re.search(r"[іїєґІЇЄҐ]", s):
            return "uk"
        return "ru"

    # Latin-script language detection (diacritics + punctuation-proof word tokens)
    low = s.lower()
    words = set(re.findall(r"[a-zà-öø-ÿ]+", low))
    if re.search(r"[ğşçıİ]", s) or len(words & {"merhaba", "teşekkürler", "nasılsın", "bugün", "evet", "hayır"}) >= 2:
        return "tr"
    if re.search(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", low):
        return "vi"
    if re.search(r"[ąćęłńśźż]", low):
        return "pl"
    if re.search(r"[ßäöü]", low) or len(words & {"der", "die", "das", "und", "ist", "nicht", "ich", "guten", "tag", "danke"}) >= 2:
        return "de"
    if len(words & {"le", "la", "les", "des", "est", "bonjour", "merci", "beaucoup", "vous", "votre", "pour", "je"}) >= 2:
        return "fr"
    if re.search(r"[¿¡ñ]", low) or len(words & {"el", "la", "los", "las", "que", "hola", "gracias", "para", "por", "ayuda"}) >= 2:
        return "es"
    if re.search(r"[ãõç]", low) and len(words & {"não", "você", "para", "obrigado", "com"}) >= 1:
        return "pt"
    if len(words & {"il", "gli", "della", "ciao", "grazie", "sono", "per"}) >= 2:
        return "it"
    if len(words & {"het", "een", "van", "voor", "niet", "met"}) >= 2:
        return "nl"
    if len(words & {"och", "att", "det", "som", "jag", "inte"}) >= 2:
        return "sv"
    if len(words & {"yang", "dan", "untuk", "dengan", "tidak", "ini"}) >= 2:
        return "id"

    h = (hint or "auto").strip().lower()
    if h and h != "auto":
        return "zh-CN" if h.startswith("zh") else h.split("-")[0]
    return "en"


def pick_neural_voice(text: str, lang_hint: str = "auto", voice_preset: str = "auto") -> tuple[str, str]:
    """Return (edge_voice_name, short_lang_code) automatically matching any of 25+ languages."""
    if voice_preset in NEURAL_VOICES:
        entry = NEURAL_VOICES[voice_preset]
        return entry["voice"], entry["lang"]
    lang = detect_language_code(text, lang_hint)
    base = "zh" if lang.startswith("zh") else lang.split("-")[0]
    entry = NEURAL_VOICES.get(base, NEURAL_VOICES["en"])
    return entry["voice"], entry["lang"]


class VeltnNeuralVoiceEngine:
    """Synthesizes natural human-like speech (MP3) across 25+ languages using Edge Neural TTS with zero-dep fallback."""

    _install_attempted = False
    _TTS_CACHE: dict[tuple[str, str], dict[str, Any]] = {}

    @classmethod
    def _ensure_edge_tts(cls) -> Any:
        try:
            import edge_tts  # type: ignore[import-not-found]
            return edge_tts
        except ImportError:
            if not cls._install_attempted:
                cls._install_attempted = True
                for cmd in (
                    [sys.executable, "-m", "pip", "install", "--quiet", "--no-warn-script-location", "edge-tts"],
                    [sys.executable, "-m", "pip", "install", "--user", "--quiet", "edge-tts"],
                    [sys.executable, "-m", "pip", "install", "--break-system-packages", "--quiet", "edge-tts"],
                ):
                    try:
                        proc = subprocess.run(cmd, capture_output=True, timeout=120)
                        if proc.returncode == 0:
                            import edge_tts  # type: ignore[import-not-found]
                            return edge_tts
                    except Exception:
                        continue
                return None
            return None

    @classmethod
    def _synth_edge_tts(cls, text: str, voice_name: str, rate: str = "+6%", pitch: str = "+0Hz") -> bytes:
        edge_tts = cls._ensure_edge_tts()
        if edge_tts is None:
            return b""

        async def _collect() -> bytes:
            comm = edge_tts.Communicate(text=text, voice=voice_name, rate=rate, pitch=pitch)
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    buf.extend(chunk["data"])
            return bytes(buf)

        try:
            return asyncio.run(_collect())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(_collect())
            finally:
                loop.close()
        except Exception:
            return b""

    @staticmethod
    def _synth_web_tts_fallback(text: str, lang_code: str) -> bytes:
        tl = "zh-CN" if lang_code.startswith("zh") else lang_code.split("-")[0]
        chunks: list[str] = []
        cur = ""
        for part in re.split(r"(?<=[.!؟?،,])\s+", text):
            if len(cur) + len(part) + 1 <= 165:
                cur = (cur + " " + part).strip()
            else:
                if cur:
                    chunks.append(cur)
                while len(part) > 165:
                    chunks.append(part[:165])
                    part = part[165:]
                cur = part.strip()
        if cur:
            chunks.append(cur)

        out = bytearray()
        for ch in chunks[:6]:
            q = urllib.parse.quote(ch)
            url = f"https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl={urllib.parse.quote(tl)}&q={q}"
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            )
            try:
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    data = resp.read(500_000)
                    if data:
                        out.extend(data)
            except Exception:
                break
        return bytes(out)

    @classmethod
    def synthesize_mp3(
        cls,
        text: str,
        lang_hint: str = "auto",
        voice_preset: str = "auto",
        is_offline: bool = False,
    ) -> dict[str, Any]:
        cleaned = clean_speech_text(text)
        if not cleaned:
            return {"ok": False, "error": "Empty speech text."}
        voice_name, lang_code = pick_neural_voice(cleaned, lang_hint=lang_hint, voice_preset=voice_preset)
        preset_cfg = VOICE_PRESETS.get(voice_preset)
        rate = "+6%"
        pitch = "+0Hz"
        if preset_cfg:
            rate = str(preset_cfg.get("rate", "+6%"))
            pitch = str(preset_cfg.get("pitch", "+0Hz"))
            if lang_code == "fa":
                voice_name = str(preset_cfg.get("fa_voice", voice_name))
            elif lang_code.startswith("en"):
                voice_name = str(preset_cfg.get("en_voice", voice_name))
        cache_key = (voice_name, rate, pitch, cleaned)
        if cache_key in cls._TTS_CACHE:
            return dict(cls._TTS_CACHE[cache_key])
        if is_offline:
            return {"ok": False, "error": "Offline mode: use browser local speech synthesis.", "lang": lang_code, "voice": voice_name}

        spoken_input = cleaned
        if lang_code == "fa":
            try:
                from core.veltn_voice_pipeline import normalize_persian_for_tts
                spoken_input = normalize_persian_for_tts(cleaned) or cleaned
            except Exception:
                spoken_input = cleaned
        audio_bytes = cls._synth_edge_tts(spoken_input, voice_name, rate=rate, pitch=pitch)
        engine_used = "edge_neural_tts"
        if not audio_bytes:
            audio_bytes = cls._synth_web_tts_fallback(cleaned, lang_code)
            engine_used = "web_neural_tts"
        if not audio_bytes:
            return {"ok": False, "error": "Neural TTS unreachable; falling back to browser voice.", "lang": lang_code, "voice": voice_name}
        result = {
            "ok": True,
            "mime_type": "audio/mpeg",
            "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
            "engine": engine_used,
            "voice": voice_name,
            "lang": lang_code,
        }
        if len(cls._TTS_CACHE) > 64:
            cls._TTS_CACHE.clear()
        cls._TTS_CACHE[cache_key] = dict(result)
        return result


def install_voice_libraries(executor: Any = None, is_offline: bool = False) -> dict[str, Any]:
    """Autonomously install voice TTS/STT libraries (edge-tts, faster-whisper) so Veltn can speak & auto-detect languages."""
    if is_offline:
        return {"ok": False, "error": "Offline mode is active."}
    results: dict[str, Any] = {}
    for pkg in ("edge-tts", "faster-whisper"):
        if executor is not None and hasattr(executor, "install_single_package"):
            results[pkg] = executor.install_single_package(pkg, is_offline=False)
        else:
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--quiet", pkg],
                    capture_output=True, text=True, timeout=300,
                )
                results[pkg] = {"ok": proc.returncode == 0, "stderr": (proc.stderr or "")[:200]}
            except Exception as exc:
                results[pkg] = {"ok": False, "error": str(exc)}
    ok_any = any(bool(r.get("ok")) for r in results.values())
    return {"ok": ok_any, "packages": results}


# Generic 40+ Language TTS Voice Catalog (edge-tts primary + local Piper/espeak fallback)
TTS_VOICE_CATALOG: dict[str, dict[str, str]] = {
    "en": {"edge": "en-US-AriaNeural", "local": "en_US-lessac-medium"},
    "fa": {"edge": "fa-IR-DilaraNeural", "local": "fa_IR-amir-medium"},
    "ar": {"edge": "ar-SA-ZariyahNeural", "local": "ar_JO-kareem-medium"},
    "es": {"edge": "es-ES-ElviraNeural", "local": "es_ES-davefx-medium"},
    "fr": {"edge": "fr-FR-DeniseNeural", "local": "fr_FR-siwis-medium"},
    "de": {"edge": "de-DE-KatjaNeural", "local": "de_DE-thorsten-medium"},
    "zh": {"edge": "zh-CN-XiaoxiaoNeural", "local": "zh_CN-huayan-medium"},
    "ja": {"edge": "ja-JP-NanamiNeural", "local": "ja_JP-kokoro"},
    "ru": {"edge": "ru-RU-SvetlanaNeural", "local": "ru_RU-dmitri-medium"},
    "tr": {"edge": "tr-TR-EmelNeural", "local": "tr_TR-dfki-medium"},
    "ko": {"edge": "ko-KR-SunHiNeural", "local": "ko_KR-kss"},
    "hi": {"edge": "hi-IN-SwaraNeural", "local": "hi_IN-rohan-medium"},
    "bn": {"edge": "bn-BD-NabanitaNeural", "local": "bn_BD-local"},
    "ur": {"edge": "ur-PK-UzmaNeural", "local": "ur_PK-local"},
    "he": {"edge": "he-IL-HilaNeural", "local": "he_IL-local"},
    "id": {"edge": "id-ID-GadisNeural", "local": "id_ID-local"},
    "ms": {"edge": "ms-MY-YasminNeural", "local": "ms_MY-local"},
    "vi": {"edge": "vi-VN-HoaiMyNeural", "local": "vi_VN-vais1000-medium"},
    "th": {"edge": "th-TH-PremwadeeNeural", "local": "th_TH-local"},
    "pt": {"edge": "pt-BR-FranciscaNeural", "local": "pt_BR-faber-medium"},
    "it": {"edge": "it-IT-ElsaNeural", "local": "it_IT-riccardo-x_low"},
    "nl": {"edge": "nl-NL-ColetteNeural", "local": "nl_NL-mls-medium"},
    "pl": {"edge": "pl-PL-ZofiaNeural", "local": "pl_PL-gosia-medium"},
    "uk": {"edge": "uk-UA-PolinaNeural", "local": "uk_UA-lada-x_low"},
    "cs": {"edge": "cs-CZ-VlastaNeural", "local": "cs_CZ-jirka-medium"},
    "ro": {"edge": "ro-RO-AlinaNeural", "local": "ro_RO-mihai-medium"},
    "el": {"edge": "el-GR-AthinaNeural", "local": "el_GR-rapunzelina-low"},
    "sv": {"edge": "sv-SE-SofieNeural", "local": "sv_SE-nst-medium"},
    "hu": {"edge": "hu-HU-NoemiNeural", "local": "hu_HU-anna-medium"},
    "fi": {"edge": "fi-FI-NooraNeural", "local": "fi_FI-harri-medium"},
    "sw": {"edge": "sw-KE-ZuriNeural", "local": "sw_CD-lanfrica-medium"},
    "ta": {"edge": "ta-IN-PallaviNeural", "local": "ta_IN-local"},
    "te": {"edge": "te-IN-ShrutiNeural", "local": "te_IN-local"},
    "ps": {"edge": "ps-AF-LatifaNeural", "local": "ps_AF-local"},
    "ku": {"edge": "ar-IQ-RanaNeural", "local": "ku_IQ-local"},
    "az": {"edge": "az-AZ-BanuNeural", "local": "az_AZ-local"},
    "kk": {"edge": "kk-KZ-AigulNeural", "local": "kk_KZ-iseke-x_low"},
    "uz": {"edge": "uz-UZ-MadinaNeural", "local": "uz_UZ-local"},
    "dv": {"edge": "en-US-AriaNeural", "local": "dv_MV-local"},
}


def select_tts_voice_for_language(lang_code: str, engine: str = "edge") -> str:
    """Return the best TTS voice identifier for any detected BCP-47 language."""
    base = (lang_code or "en").lower().split("-", 1)[0]
    entry = TTS_VOICE_CATALOG.get(base) or TTS_VOICE_CATALOG["en"]
    return entry.get(engine, entry["edge"])
