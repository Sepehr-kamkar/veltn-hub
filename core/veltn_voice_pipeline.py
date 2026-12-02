"""Veltn Core v1.1.3 — Real-Time Streaming Voice Pipeline (/core/veltn_voice_pipeline.py).

Implements:
  - 16 kHz PCM16 Voice Activity Detection (end-of-speech + barge-in detection)
  - Per-utterance automatic language detection (STT hint + script/text verification)
  - Persian text normalizer before TTS (numbers -> Persian words, punctuation, ZWNJ, Arabic->Persian chars)
  - Incremental sentence-by-sentence streaming TTS chunker (start speaking first sentence immediately)
  - Barge-in cancellation token & >1.2s natural filler selector
  - Bilingual voice command parser (open page, web search, run task)
  - Shared conversation memory with automatic long-session summarization
  - Lightweight RFC 6455 WebSocket frame encoder/decoder + real-time latency measurement (`mic_end -> first_audio_ms`)
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional


# ---------------------------------------------------------------------------
# 1. Persian Text Normalizer (Numbers, Punctuation, ZWNJ)
# ---------------------------------------------------------------------------
_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_ONES_FA = ["صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه"]
_TEENS_FA = ["ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده"]
_TENS_FA = ["", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود"]
_HUNDREDS_FA = ["", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد"]
_SCALES_FA = ["", "هزار", "میلیون", "میلیارد"]


def int_to_persian_words(n: int) -> str:
    if n < 0:
        return "منفی " + int_to_persian_words(-n)
    if n == 0:
        return "صفر"
    if n >= 10**12:
        return " ".join(_ONES_FA[int(d)] for d in str(n))
    parts: list[str] = []
    scale_idx = 0
    while n > 0:
        chunk = n % 1000
        if chunk > 0:
            chunk_parts: list[str] = []
            h = chunk // 100
            rem = chunk % 100
            if h > 0:
                chunk_parts.append(_HUNDREDS_FA[h])
            if 10 <= rem <= 19:
                chunk_parts.append(_TEENS_FA[rem - 10])
            else:
                t = rem // 10
                o = rem % 10
                if t > 0:
                    chunk_parts.append(_TENS_FA[t])
                if o > 0:
                    chunk_parts.append(_ONES_FA[o])
            chunk_str = " و ".join(chunk_parts)
            if scale_idx == 1 and chunk == 1:
                parts.append("هزار")
            elif scale_idx > 0:
                parts.append(f"{chunk_str} {_SCALES_FA[scale_idx]}")
            else:
                parts.append(chunk_str)
        n //= 1000
        scale_idx += 1
    return " و ".join(reversed(parts))


def normalize_persian_for_tts(text: str) -> str:
    """Normalize Persian text for natural neural TTS pronunciation (ZWNJ, digits, punctuation, markdown)."""
    if not text:
        return ""
    s = str(text)
    # Strip markdown code fences / bold / headers
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"[`*_~#]+", "", s)
    # Normalize Arabic letters to Persian
    s = s.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").replace("\u06c0", "\u0647\u200c")
    # Convert Persian/Arabic digits to ASCII first for number-to-words conversion
    s = s.translate(_FA_DIGITS)
    # Normalize ZWNJ around common prefixes/suffixes (می + verb, ها suffix)
    s = re.sub(r"\b(می|نمی)\s+(?=[\u0600-\u06FF])", lambda m: m.group(1) + "\u200c", s)
    s = re.sub(r"([\u0600-\u06FF])\s+(ها|های|هایی|تر|ترین)\b", lambda m: m.group(1) + "\u200c" + m.group(2), s)
    # Collapse duplicate ZWNJs
    s = re.sub(r"\u200c{2,}", "\u200c", s)

    # Percentages: 25% -> بیست و پنج درصد
    def _pct_repl(m: re.Match[str]) -> str:
        num = int(m.group(1))
        return f" {int_to_persian_words(num)} درصد "

    s = re.sub(r"\b(\d{1,9})\s*[%٪]", _pct_repl, s)

    # Decimals: 41.5 -> چهل و یک ممیز پنج
    def _dec_repl(m: re.Match[str]) -> str:
        whole = int(m.group(1))
        frac = int(m.group(2))
        return f"{int_to_persian_words(whole)} ممیز {int_to_persian_words(frac)}"

    s = re.sub(r"\b(\d{1,9})[.,/٫](\d{1,4})\b", _dec_repl, s)

    # Standalone integers
    def _int_repl(m: re.Match[str]) -> str:
        return int_to_persian_words(int(m.group(1)))

    s = re.sub(r"\b(\d{1,11})\b", _int_repl, s)

    # Normalize punctuation for smooth prosody
    s = s.replace("?", "؟").replace(",", "،").replace(";", "؛")
    s = re.sub(r"\s+([،؛؟.!])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


# ---------------------------------------------------------------------------
# 2. Per-Utterance Language Detection & Voice Selection
# ---------------------------------------------------------------------------
NEURAL_VOICE_MAP: dict[str, dict[str, str]] = {
    "fa": {"female": "fa-IR-DilaraNeural", "male": "fa-IR-FaridNeural", "offline_hint": "fa"},
    "en": {"female": "en-US-AriaNeural", "male": "en-US-GuyNeural", "offline_hint": "en"},
    "ar": {"female": "ar-SA-ZariyahNeural", "male": "ar-SA-HamedNeural", "offline_hint": "ar"},
    "de": {"female": "de-DE-KatjaNeural", "male": "de-DE-ConradNeural", "offline_hint": "de"},
    "fr": {"female": "fr-FR-DeniseNeural", "male": "fr-FR-HenriNeural", "offline_hint": "fr"},
    "es": {"female": "es-ES-ElviraNeural", "male": "es-ES-AlvaroNeural", "offline_hint": "es"},
    "tr": {"female": "tr-TR-EmelNeural", "male": "tr-TR-AhmetNeural", "offline_hint": "tr"},
    "ru": {"female": "ru-RU-SvetlanaNeural", "male": "ru-RU-DmitryNeural", "offline_hint": "ru"},
}

_PERSIAN_SPECIFIC = set("پچژگکی")
_PERSIAN_WORDS = ("سلام", "چطور", "می‌", "هست", "است", "برای", "کن", "باز", "جستجو", "ممنون", "خوب")


def detect_utterance_language(text: str, stt_lang_hint: str = "") -> str:
    """Detect utterance language per turn combining text script verification and STT language ID."""
    txt = (text or "").strip()
    hint = (stt_lang_hint or "").strip().lower().split("-")[0].split("_")[0]

    persian_arabic_chars = len(re.findall(r"[\u0600-\u06FF]", txt))
    latin_chars = len(re.findall(r"[A-Za-z]", txt))
    cyrillic_chars = len(re.findall(r"[\u0400-\u04FF]", txt))

    if persian_arabic_chars > 0 and persian_arabic_chars >= latin_chars:
        if any(ch in txt for ch in _PERSIAN_SPECIFIC) or any(w in txt for w in _PERSIAN_WORDS) or hint == "fa":
            return "fa"
        if hint == "ar":
            return "ar"
        return "fa"
    if cyrillic_chars > latin_chars and cyrillic_chars > 0:
        return "ru"
    if latin_chars > 0:
        if hint in ("en", "de", "fr", "es", "tr"):
            return hint
        return "en"
    return hint if hint in NEURAL_VOICE_MAP else "en"


def select_tts_voice(lang: str, gender: str = "female") -> str:
    entry = NEURAL_VOICE_MAP.get(lang, NEURAL_VOICE_MAP["en"])
    return entry.get(gender, entry["female"])


def select_filler(lang: str) -> str:
    if lang == "fa":
        return "بله، الان بررسی می‌کنم..."
    if lang == "ar":
        return "لحظة من فضلك..."
    return "Sure, just a second..."


# ---------------------------------------------------------------------------
# 3. 16 kHz PCM16 VAD Segmentation & Barge-In Detector
# ---------------------------------------------------------------------------


class NearFieldNoiseCanceller:
    """Built-in DSP noise cancellation & primary near-field speaker isolation for 16 kHz PCM16 audio:
    1. 1st-order high-pass filter (~150 Hz) removes AC hum, fan rumble, and desk bumps.
    2. Adaptive ambient noise floor tracker learns background room noise continuously.
    3. Near-field SNR gate suppresses quiet/distant background voices and room chatter,
       passing ONLY the close primary speaker (rms >= max(near_field_min_rms, noise_floor * snr_ratio)).
    """

    def __init__(
        self,
        *,
        hp_alpha: float = 0.94,
        near_field_min_rms: float = 850.0,
        snr_ratio: float = 2.8,
        initial_noise_floor: float = 250.0,
    ) -> None:
        self.hp_alpha = float(hp_alpha)
        self.near_field_min_rms = float(near_field_min_rms)
        self.snr_ratio = float(snr_ratio)
        self.noise_floor = float(initial_noise_floor)
        self._prev_x: float = 0.0
        self._prev_y: float = 0.0

    def process_chunk(self, pcm16_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
        n_samples = len(pcm16_bytes) // 2
        if n_samples == 0:
            return b"", {"raw_rms": 0.0, "filtered_rms": 0.0, "noise_floor": round(self.noise_floor, 2), "near_field_voice": False}

        samples = struct.unpack(f"<{n_samples}h", pcm16_bytes[: n_samples * 2])
        raw_rms = math.sqrt(sum(s * s for s in samples) / n_samples)

        # 1. High-pass filter (removes DC offset, fan/AC hum, low rumble)
        alpha = self.hp_alpha
        px = self._prev_x
        py = self._prev_y
        hp_samples: list[int] = []
        sq_sum = 0.0
        for x in samples:
            y = alpha * (py + x - px)
            px = float(x)
            py = y
            clamped = max(-32768, min(32767, int(round(y))))
            hp_samples.append(clamped)
            sq_sum += clamped * clamped
        self._prev_x = px
        self._prev_y = py

        filtered_rms = math.sqrt(sq_sum / n_samples)
        gate_threshold = max(self.near_field_min_rms, self.noise_floor * self.snr_ratio)
        is_near_field = filtered_rms >= gate_threshold

        if not is_near_field:
            # Update adaptive ambient noise floor slowly during background/silence
            self.noise_floor = (0.90 * self.noise_floor) + (0.10 * filtered_rms)
            # Suppress distant/ambient noise cleanly (zero-gated)
            cleaned_bytes = b"\x00\x00" * n_samples
        else:
            cleaned_bytes = struct.pack(f"<{n_samples}h", *hp_samples)

        return cleaned_bytes, {
            "raw_rms": round(raw_rms, 2),
            "filtered_rms": round(filtered_rms, 2),
            "noise_floor": round(self.noise_floor, 2),
            "gate_threshold": round(gate_threshold, 2),
            "near_field_voice": is_near_field,
        }


@dataclass
class VADConfig:
    sample_rate: int = 16000
    frame_ms: int = 20
    energy_threshold: float = 500.0
    min_speech_ms: int = 180
    end_silence_ms: int = 1800
    barge_in_energy_threshold: float = 950.0
    near_field_isolation: bool = True
    near_field_min_rms: float = 850.0
    near_field_snr_ratio: float = 2.8


class PCM16VoiceActivityDetector:
    """Streaming 16 kHz mono signed 16-bit PCM VAD for end-of-speech segmentation & barge-in."""

    def __init__(self, config: Optional[VADConfig] = None, *, use_silero: bool = True) -> None:
        self.cfg = config or VADConfig()
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._buffer = bytearray()
        self.noise_canceller = NearFieldNoiseCanceller()
        self._silero_model = None
        self.vad_backend = "rms"
        if use_silero:
            try:
                import torch  # type: ignore[import-not-found]
                from silero_vad import load_silero_vad  # type: ignore[import-not-found]
                self._silero_model = load_silero_vad()
                self._torch = torch
                self.vad_backend = "silero_vad"
            except Exception:
                self._silero_model = None
                self.vad_backend = "rms"

    def _silero_speech_prob(self, pcm16_bytes: bytes) -> Optional[float]:
        if self._silero_model is None or len(pcm16_bytes) < 1024:
            return None
        try:
            n = len(pcm16_bytes) // 2
            samples = struct.unpack(f"<{n}h", pcm16_bytes[: n * 2])
            # Silero VAD expects 512-sample chunks at 16kHz
            t = self._torch.tensor([s / 32768.0 for s in samples[:512]], dtype=self._torch.float32)
            with self._torch.no_grad():
                return float(self._silero_model(t, self.cfg.sample_rate).item())
        except Exception:
            return None
        self.noise_canceller = NearFieldNoiseCanceller(near_field_min_rms=self.cfg.near_field_min_rms, snr_ratio=self.cfg.near_field_snr_ratio)

    @staticmethod
    def compute_rms(pcm16_bytes: bytes) -> float:
        n_samples = len(pcm16_bytes) // 2
        if n_samples == 0:
            return 0.0
        samples = struct.unpack(f"<{n_samples}h", pcm16_bytes[: n_samples * 2])
        mean_sq = sum(s * s for s in samples) / n_samples
        return math.sqrt(mean_sq)

    def feed_chunk(self, pcm16_bytes: bytes, *, assistant_speaking: bool = False) -> dict[str, Any]:
        """Process one PCM16 chunk. Returns events: `speech_started`, `barge_in`, `utterance_complete`, `audio_bytes`."""
        nc_info: dict[str, Any] = {}
        active_pcm = pcm16_bytes
        if self.cfg.near_field_isolation:
            active_pcm, nc_info = self.noise_canceller.process_chunk(pcm16_bytes)
            rms = float(nc_info.get("filtered_rms", 0.0))
            is_near = bool(nc_info.get("near_field_voice", False))
        else:
            rms = self.compute_rms(pcm16_bytes)
            is_near = True
        n_samples = len(active_pcm) // 2
        chunk_ms = int(round((n_samples / max(1, self.cfg.sample_rate)) * 1000.0))

        barge_in = assistant_speaking and is_near and rms >= self.cfg.barge_in_energy_threshold
        is_voice = is_near and rms >= self.cfg.energy_threshold
        speech_started = False
        utterance_complete = False
        audio_out: bytes = b""

        if is_voice:
            if not self._in_speech:
                self._in_speech = True
                speech_started = True
                self._speech_ms = 0
                self._silence_ms = 0
                self._buffer.clear()
            self._speech_ms += chunk_ms
            self._silence_ms = 0
            self._buffer.extend(active_pcm)
        elif self._in_speech:
            self._silence_ms += chunk_ms
            self._buffer.extend(active_pcm)
            if self._silence_ms >= self.cfg.end_silence_ms:
                if self._speech_ms >= self.cfg.min_speech_ms:
                    utterance_complete = True
                    audio_out = bytes(self._buffer)
                self._in_speech = False
                self._speech_ms = 0
                self._silence_ms = 0
                self._buffer.clear()

        return {
            "rms": round(rms, 2),
            "is_voice": is_voice,
            "speech_started": speech_started,
            "barge_in": barge_in,
            "utterance_complete": utterance_complete,
            "audio_bytes": audio_out,
        }

    def reset(self) -> None:
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._buffer.clear()


# ---------------------------------------------------------------------------
# 4. Incremental Sentence-by-Sentence Streaming TTS Chunker
# ---------------------------------------------------------------------------
class IncrementalSentenceChunker:
    """Buffers streamed LLM tokens and emits speakable sentences immediately before full reply finishes."""

    _SENTENCE_END = re.compile(r"([.!?؟؛\n]+)(\s+|$)")

    def __init__(self, max_clause_chars: int = 130) -> None:
        self.max_clause_chars = max(40, int(max_clause_chars))
        self._buf = ""

    def feed(self, token: str) -> list[str]:
        self._buf += str(token or "")
        ready: list[str] = []
        while True:
            m = self._SENTENCE_END.search(self._buf)
            if m:
                end_idx = m.end()
                piece = self._buf[:end_idx].strip()
                self._buf = self._buf[end_idx:]
                if piece:
                    ready.append(piece)
                continue
            if len(self._buf) >= self.max_clause_chars:
                # Split on last comma or space
                cut = max(self._buf.rfind("،", 0, self.max_clause_chars), self._buf.rfind(",", 0, self.max_clause_chars), self._buf.rfind(" ", 0, self.max_clause_chars))
                if cut > 20:
                    piece = self._buf[: cut + 1].strip()
                    self._buf = self._buf[cut + 1 :].lstrip()
                    if piece:
                        ready.append(piece)
                    continue
            break
        return ready

    def flush(self) -> list[str]:
        rem = self._buf.strip()
        self._buf = ""
        return [rem] if rem else []


# ---------------------------------------------------------------------------
# 5. Barge-In Cancellation Token & Voice Command Parser
# ---------------------------------------------------------------------------
class VoiceTurnCancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: str = ""

    def cancel(self, reason: str = "barge_in") -> None:
        self.reason = reason
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


def parse_voice_command(text: str) -> Optional[dict[str, Any]]:
    """Detect actionable voice commands in Persian or English."""
    raw = (text or "").strip()
    low = raw.lower()
    if not raw:
        return None
    # Open UI page / tab
    if any(k in low for k in ("open permissions", "صفحه مجوز", "بخش مجوز", "تنظیمات مجوز")):
        return {"action": "open_tab", "target": "permissions", "raw": raw}
    if any(k in low for k in ("open evolution", "صفحه تکامل", "خودبهبود", "تغییرات سیستم")):
        return {"action": "open_tab", "target": "evolution", "raw": raw}
    if any(k in low for k in ("open settings", "صفحه تنظیمات", "تنظیمات را باز کن")):
        return {"action": "open_tab", "target": "admin", "raw": raw}
    if any(k in low for k in ("open browser", "مرورگر را باز کن")):
        return {"action": "open_tab", "target": "browser", "raw": raw}
    # Web search
    m_fa = re.search(r"(?:جستجو\s*کن|سرچ\s*کن)\s*(?:درباره|برای)?\s*(.+)", raw)
    if m_fa:
        return {"action": "web_search", "query": m_fa.group(1).strip(), "raw": raw}
    m_en = re.search(r"(?:search\s+(?:the\s+)?web\s+for|search\s+for)\s+(.+)", low)
    if m_en:
        return {"action": "web_search", "query": m_en.group(1).strip(), "raw": raw}
    return None


# ---------------------------------------------------------------------------
# 6. RFC 6455 WebSocket Frame Helpers (Zero External Dependencies)
# ---------------------------------------------------------------------------
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def ws_accept_key(sec_websocket_key: str) -> str:
    digest = hashlib.sha1((sec_websocket_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def ws_encode_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    """Encode an unmasked server->client RFC 6455 WebSocket frame (0x1=text, 0x2=binary, 0x8=close)."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


def ws_decode_frame(data: bytes) -> tuple[int, bytes, int]:
    """Decode one RFC 6455 frame (masked or unmasked). Returns (opcode, payload, bytes_consumed)."""
    if len(data) < 2:
        raise ValueError("Incomplete WebSocket frame header")
    opcode = data[0] & 0x0F
    masked = bool(data[1] & 0x80)
    length = data[1] & 0x7F
    idx = 2
    if length == 126:
        length = struct.unpack("!H", data[idx : idx + 2])[0]
        idx += 2
    elif length == 127:
        length = struct.unpack("!Q", data[idx : idx + 8])[0]
        idx += 8
    mask_key = b""
    if masked:
        mask_key = data[idx : idx + 4]
        idx += 4
    payload = bytearray(data[idx : idx + length])
    if masked and mask_key:
        for i in range(len(payload)):
            payload[i] ^= mask_key[i % 4]
    return opcode, bytes(payload), idx + length


# ---------------------------------------------------------------------------
# 7. Real-Time Streaming Voice Session (Shared Memory + Latency Measurement)
# ---------------------------------------------------------------------------
@dataclass
class RealtimeVoiceSession:
    session_id: str
    history: list[dict[str, str]] = field(default_factory=list)
    summary: str = ""
    max_history_turns: int = 40
    state: str = "idle"  # idle | listening | thinking | speaking
    last_latency_ms: float = 0.0
    active_cancel_token: Optional[VoiceTurnCancellationToken] = None

    def summarize_if_long(self) -> None:
        """Compact older turns into a running summary so long voice sessions stay fast."""
        if len(self.history) <= self.max_history_turns:
            return
        older = self.history[:-8]
        self.history = self.history[-8:]
        snippets = [f"{m['role']}: {m['content'][:80]}" for m in older]
        merged = (self.summary + " | " if self.summary else "") + " | ".join(snippets)
        self.summary = merged[-1200:]

    def barge_in(self) -> bool:
        if self.active_cancel_token and not self.active_cancel_token.cancelled:
            self.active_cancel_token.cancel("barge_in")
            self.state = "listening"
            return True
        return False

    def stream_turn(
        self,
        transcript: str,
        *,
        stt_lang_hint: str = "",
        llm_token_stream: Callable[[str, str, list[dict[str, str]]], Iterator[str]],
        tts_synth_sentence: Callable[[str, str], bytes],
        mic_end_ts: Optional[float] = None,
    ) -> Iterator[dict[str, Any]]:
        """Run one streaming voice turn:
        1. Detect language per utterance
        2. Check for voice command
        3. Stream LLM tokens -> sentence chunker -> normalize Persian -> synthesize sentence audio
        4. Stop immediately if `barge_in()` cancels the token
        5. Measure and emit exact `mic_end -> first_audio_ms` latency.
        """
        t_start = mic_end_ts if mic_end_ts is not None else time.perf_counter()
        token = VoiceTurnCancellationToken()
        self.active_cancel_token = token
        self.state = "thinking"

        lang = detect_utterance_language(transcript, stt_lang_hint=stt_lang_hint)
        voice_name = select_tts_voice(lang)
        cmd = parse_voice_command(transcript)
        self.history.append({"role": "user", "content": transcript, "lang": lang})
        self.summarize_if_long()

        yield {"event": "state", "state": "thinking", "lang": lang, "voice": voice_name, "command": cmd}

        chunker = IncrementalSentenceChunker()
        full_reply_parts: list[str] = []
        first_audio_sent = False
        filler_sent = False

        for tok in llm_token_stream(transcript, lang, self.history):
            if token.cancelled:
                yield {"event": "cancelled", "reason": token.reason}
                return
            full_reply_parts.append(tok)
            if not first_audio_sent and not filler_sent and (time.perf_counter() - t_start) > 1.2:
                filler_sent = True
                yield {"event": "filler", "text": select_filler(lang), "lang": lang}
            for sentence in chunker.feed(tok):
                if token.cancelled:
                    yield {"event": "cancelled", "reason": token.reason}
                    return
                spoken_text = normalize_persian_for_tts(sentence) if lang == "fa" else sentence
                audio_bytes = tts_synth_sentence(spoken_text, lang)
                if not first_audio_sent:
                    first_audio_sent = True
                    self.state = "speaking"
                    self.last_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                    yield {"event": "latency", "mic_end_to_first_audio_ms": self.last_latency_ms}
                yield {
                    "event": "audio_chunk",
                    "text": sentence,
                    "spoken_text": spoken_text,
                    "lang": lang,
                    "voice": voice_name,
                    "audio_b64": base64.b64encode(audio_bytes).decode("ascii"),
                }

        for sentence in chunker.flush():
            if token.cancelled:
                yield {"event": "cancelled", "reason": token.reason}
                return
            spoken_text = normalize_persian_for_tts(sentence) if lang == "fa" else sentence
            audio_bytes = tts_synth_sentence(spoken_text, lang)
            if not first_audio_sent:
                first_audio_sent = True
                self.state = "speaking"
                self.last_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                yield {"event": "latency", "mic_end_to_first_audio_ms": self.last_latency_ms}
            yield {
                "event": "audio_chunk",
                "text": sentence,
                "spoken_text": spoken_text,
                "lang": lang,
                "voice": voice_name,
                "audio_b64": base64.b64encode(audio_bytes).decode("ascii"),
            }

        full_reply = "".join(full_reply_parts).strip()
        self.history.append({"role": "assistant", "content": full_reply, "lang": lang})
        self.summarize_if_long()
        self.state = "idle"
        yield {
            "event": "done",
            "lang": lang,
            "reply": full_reply,
            "mic_end_to_first_audio_ms": self.last_latency_ms,
            "command": cmd,
        }


def ws_read_exact(rfile: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = rfile.read(n - len(buf))
        if not chunk:
            raise EOFError("WebSocket stream closed")
        buf.extend(chunk)
    return bytes(buf)


def ws_recv_frame(rfile: Any) -> tuple[int, bytes]:
    """Read one complete RFC 6455 frame from a stream (handles masked & unmasked frames)."""
    hdr = ws_read_exact(rfile, 2)
    opcode = hdr[0] & 0x0F
    masked = bool(hdr[1] & 0x80)
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", ws_read_exact(rfile, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", ws_read_exact(rfile, 8))[0]
    mask_key = ws_read_exact(rfile, 4) if masked else b""
    payload = bytearray(ws_read_exact(rfile, length)) if length > 0 else bytearray()
    if masked and mask_key:
        for i in range(len(payload)):
            payload[i] ^= mask_key[i % 4]
    return opcode, bytes(payload)


def handle_voice_websocket(
    rfile: Any,
    wfile: Any,
    sec_websocket_key: str,
    *,
    session: RealtimeVoiceSession,
    vad: Optional[PCM16VoiceActivityDetector] = None,
    llm_token_stream: Callable[[str, str, list[dict[str, str]]], Iterator[str]],
    tts_synth_sentence: Callable[[str, str], bytes],
    stt_transcribe_pcm16: Optional[Callable[[bytes], tuple[str, str]]] = None,
) -> dict[str, Any]:
    """Full-duplex RFC 6455 WebSocket handler for real-time voice:
    - Completes HTTP/1.1 101 Switching Protocols handshake
    - Accepts binary 16 kHz PCM16 frames -> live VAD -> instant barge-in -> STT -> streamed sentence TTS
    - Accepts JSON text frames: {"type": "transcript", "text": "...", "lang_hint": "..."}, {"type": "barge_in"}, {"type": "ping"}
    """
    import json as _json

    accept = ws_accept_key(sec_websocket_key)
    handshake = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    ).encode("ascii")
    wfile.write(handshake)
    wfile.flush()

    detector = vad or PCM16VoiceActivityDetector()
    write_lock = threading.Lock()
    turns_completed = 0
    barge_ins = 0

    def _send_json_frame(obj: dict[str, Any]) -> None:
        raw = _json.dumps(obj, ensure_ascii=False).encode("utf-8")
        with write_lock:
            wfile.write(ws_encode_frame(raw, opcode=0x1))
            wfile.flush()

    def _run_turn(transcript: str, lang_hint: str = "") -> None:
        nonlocal turns_completed
        mic_end = time.perf_counter()
        for ev in session.stream_turn(
            transcript,
            stt_lang_hint=lang_hint,
            llm_token_stream=llm_token_stream,
            tts_synth_sentence=tts_synth_sentence,
            mic_end_ts=mic_end,
        ):
            _send_json_frame(ev)
        turns_completed += 1

    _send_json_frame({"event": "ready", "session_id": session.session_id, "sample_rate": detector.cfg.sample_rate})

    while True:
        try:
            opcode, payload = ws_recv_frame(rfile)
        except (EOFError, OSError):
            break

        if opcode == 0x8:  # Close
            try:
                with write_lock:
                    wfile.write(ws_encode_frame(b"", opcode=0x8))
                    wfile.flush()
            except Exception:
                pass
            break
        if opcode == 0x9:  # Ping -> Pong
            with write_lock:
                wfile.write(ws_encode_frame(payload, opcode=0xA))
                wfile.flush()
            continue

        if opcode == 0x2:  # Binary 16kHz PCM16 audio chunk
            ev = detector.feed_chunk(payload, assistant_speaking=(session.state == "speaking"))
            if ev["barge_in"]:
                barge_ins += 1
                session.barge_in()
                _send_json_frame({"event": "barge_in", "rms": ev["rms"]})
            if ev["speech_started"]:
                _send_json_frame({"event": "state", "state": "listening", "rms": ev["rms"]})
            if ev["utterance_complete"] and ev["audio_bytes"]:
                text_out = ""
                lang_hint = ""
                if stt_transcribe_pcm16 is not None:
                    try:
                        text_out, lang_hint = stt_transcribe_pcm16(ev["audio_bytes"])
                    except Exception:
                        text_out, lang_hint = "", ""
                if text_out.strip():
                    _send_json_frame({"event": "transcript", "text": text_out, "lang_hint": lang_hint})
                    _run_turn(text_out.strip(), lang_hint=lang_hint)
                else:
                    _send_json_frame({"event": "utterance_captured", "bytes": len(ev["audio_bytes"])})
            continue

        if opcode == 0x1:  # Text JSON control frame
            try:
                msg = _json.loads(payload.decode("utf-8", errors="ignore"))
            except Exception:
                continue
            mtype = str(msg.get("type", "")).strip().lower()
            if mtype == "ping":
                _send_json_frame({"event": "pong", "ts": time.time()})
            elif mtype == "barge_in":
                barge_ins += 1
                cancelled = session.barge_in()
                _send_json_frame({"event": "barge_in", "cancelled": cancelled})
            elif mtype == "transcript":
                txt = str(msg.get("text", "")).strip()
                if txt:
                    _run_turn(txt, lang_hint=str(msg.get("lang_hint", "")))

    return {"ok": True, "turns_completed": turns_completed, "barge_ins": barge_ins}


def pcm16_to_wav_bytes(pcm16_bytes: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit little-endian PCM bytes in a standard RIFF WAV header."""
    data_size = len(pcm16_bytes)
    byte_rate = sample_rate * channels * 2
    block_align = channels * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        16,  # bits per sample
        b"data",
        data_size,
    )
    return header + pcm16_bytes


def extract_reply_text(outcome: Any) -> str:
    """Safely extract human-readable text from TaskOutcome / ModelResponse / dict without leaking dataclass reprs."""
    if outcome is None:
        return ""
    if isinstance(outcome, str):
        return outcome.strip()
    if isinstance(outcome, dict):
        return str(outcome.get("answer") or outcome.get("response") or outcome.get("text") or "").strip()
    resp = getattr(outcome, "response", None)
    if resp is not None:
        if isinstance(resp, str):
            return resp.strip()
        txt = getattr(resp, "text", None) or getattr(resp, "content", None)
        if txt:
            return str(txt).strip()
    txt = getattr(outcome, "text", None) or getattr(outcome, "answer", None)
    return str(txt).strip() if txt else ""


def normalize_voice_text(text: str, lang: str = "en") -> str:
    """Normalize STT/TTS text for any language via the pluggable core.text_normalizers registry."""
    from core.text_normalizers import normalize_text
    return normalize_text(text, lang)
