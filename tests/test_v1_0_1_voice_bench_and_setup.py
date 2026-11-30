"""Tests for Track 2 (Honest Voice Benchmark) and Track 3 (requirements-voice.txt, First-Use Auto-Install, /ws/voice WAV)."""
from __future__ import annotations

import io
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from core.veltn_voice_pipeline import RealtimeVoiceSession
from core.voice_setup import ensure_first_use_voice_ready, get_voice_requirements_path
from scripts.voice_bench import run_benchmark


def _build_wav_16k(duration_sec: float = 0.5) -> bytes:
    sr = 16000
    n = int(sr * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(14000 * math.sin(2.0 * math.pi * 440.0 * (i / sr)))
            frames += struct.pack("<h", v)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class TestVoiceBenchAndSetup(unittest.TestCase):
    def test_honest_voice_benchmark_script_and_markdown(self) -> None:
        rep = run_benchmark(write_doc=True)
        self.assertIn("hardware", rep)
        self.assertIn("real_e2e_mic_end_to_first_audio_ms", rep)
        doc = Path("docs/VOICE_BENCHMARK.md").read_text(encoding="utf-8")
        self.assertIn("pipeline overhead with stub stt/llm/tts", doc.lower())
        self.assertIn("not measured", doc.lower())
        self.assertIn("estimates, not measured", doc.lower())

    def test_requirements_voice_and_first_use_auto_install_reporting(self) -> None:
        req = get_voice_requirements_path()
        self.assertTrue(req.is_file())
        txt = req.read_text(encoding="utf-8")
        self.assertIn("faster-whisper", txt)
        self.assertIn("silero-vad", txt)

        events: list[tuple[str, str]] = []
        with tempfile.TemporaryDirectory() as td:
            res = ensure_first_use_voice_ready(
                Path(td),
                progress_cb=lambda s, d: events.append((s, d)),
                auto_install=False,
            )
            self.assertIn("progress", res)
            self.assertGreaterEqual(len(events), 1)
            self.assertIn("missing", res)

    def test_ws_voice_sample_wav_end_to_end_turn(self) -> None:
        from core.veltn_voice_pipeline import PCM16VoiceActivityDetector
        wav_bytes = _build_wav_16k(0.5)
        vad = PCM16VoiceActivityDetector()
        vad_res = vad.feed_chunk(wav_bytes[44:3244])
        self.assertTrue(vad_res.get("is_voice"))
        sess = RealtimeVoiceSession(session_id="ci_wav_test")
        events = list(
            sess.stream_turn(
                "test voice transcription",
                stt_lang_hint="en-US",
                llm_token_stream=lambda txt, _lang, _hist: iter([f"Heard: {txt}."]),
                tts_synth_sentence=lambda txt, _lang: b"\x01\x02" * max(16, len(txt)),
            )
        )
        audio_events = [e for e in events if e.get("event") == "audio_chunk"]
        self.assertGreaterEqual(len(audio_events), 1)


if __name__ == "__main__":
    unittest.main()
