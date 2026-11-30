#!/usr/bin/env python3
"""Honest End-to-End Voice Latency Benchmark for Veltn-Core (`scripts/voice_bench.py`).

Measures real `mic_end -> first_audio_ms` using installed components:
  - STT: `faster-whisper` (real model)
  - LLM: local `llama-server` HTTP endpoint (real GGUF)
  - TTS: `edge-tts` or local pyttsx3/espeak
  - VAD: `silero-vad` or RMS

When any component is NOT installed or no local model is running, prints and writes
`not measured` for that component instead of faking numbers with a stub.
Also measures pure framework pipeline overhead separately (clearly labeled as stub overhead).
"""
from __future__ import annotations

import importlib.util
import io
import math
import os
import platform
import shutil
import struct
import sys
import time
import urllib.request
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.version import VERSION


def _make_sample_wav(duration_sec: float = 0.6, sample_rate: int = 16000) -> bytes:
    n = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n):
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames += struct.pack("<h", val)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _detect_vad() -> str:
    return "silero_vad" if importlib.util.find_spec("silero_vad") else "rms"


def _measure_stt_real(wav_bytes: bytes) -> dict[str, Any]:
    if importlib.util.find_spec("faster_whisper") is None:
        return {"backend": "faster-whisper (missing)", "ms": "not measured"}
    try:
        import tempfile
        from faster_whisper import WhisperModel
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            wpath = Path(tf.name)
        try:
            t0 = time.perf_counter()
            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            segs, _ = model.transcribe(str(wpath))
            _ = list(segs)
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"backend": "faster-whisper (tiny/int8)", "ms": dt}
        finally:
            wpath.unlink(missing_ok=True)
    except Exception as exc:
        return {"backend": f"faster-whisper (error: {type(exc).__name__})", "ms": "not measured"}


def _measure_llm_real() -> dict[str, Any]:
    url = os.environ.get("VELTN_LLAMA_URL", "http://127.0.0.1:8080/v1/chat/completions")
    try:
        import json
        payload = json.dumps({
            "model": "local",
            "messages": [{"role": "user", "content": "Say hi in 3 words."}],
            "max_tokens": 16,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=5.0) as r:
            if r.status == 200:
                _ = r.read()
                return {"backend": f"llama.cpp ({url})", "ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    except Exception:
        pass
    return {"backend": "local llama.cpp (not running)", "ms": "not measured"}


def _measure_tts_real() -> dict[str, Any]:
    if importlib.util.find_spec("edge_tts") is not None:
        try:
            import asyncio
            import edge_tts

            async def _synth() -> int:
                comm = edge_tts.Communicate("Hello from Veltn.", "en-US-AriaNeural")
                total = 0
                async for chunk in comm.stream():
                    if chunk.get("type") == "audio":
                        total += len(chunk.get("data", b""))
                        break  # first audio chunk!
                return total

            t0 = time.perf_counter()
            nbytes = asyncio.run(_synth())
            if nbytes > 0:
                return {"backend": "edge-tts (first chunk)", "ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        except Exception:
            pass
    if shutil.which("espeak") or shutil.which("espeak-ng"):
        import subprocess
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        t0 = time.perf_counter()
        r = subprocess.run([exe, "--stdout", "Hello from Veltn."], capture_output=True, timeout=5)
        if r.returncode == 0 and r.stdout:
            return {"backend": Path(exe).name, "ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    return {"backend": "edge-tts / local TTS (unavailable)", "ms": "not measured"}


def _measure_stub_pipeline_overhead(wav_bytes: bytes) -> dict[str, Any]:
    """Measure pure RealtimeVoiceSession orchestration overhead with stub STT/LLM/TTS."""
    from core.veltn_voice_pipeline import PCM16VoiceActivityDetector, RealtimeVoiceSession

    vad = PCM16VoiceActivityDetector()
    pcm = wav_bytes[44:] if len(wav_bytes) > 44 else wav_bytes
    t0 = time.perf_counter()
    vad.feed_chunk(pcm[:3200])
    sess = RealtimeVoiceSession(session_id="bench_stub")
    first_audio_ms = None
    for ev in sess.stream_turn(
        "hello veltn",
        stt_lang_hint="en-US",
        llm_token_stream=lambda _t, _l, _h: iter(["Hello ", "from ", "Veltn."]),
        tts_synth_sentence=lambda _s, _l: b"\x00\x00" * 160,
        mic_end_ts=t0,
    ):
        if ev.get("event") == "latency" and first_audio_ms is None:
            first_audio_ms = float(ev.get("mic_end_to_first_audio_ms", 0.0))
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "vad_backend": _detect_vad(),
        "mic_end_to_first_audio_ms": round(first_audio_ms if first_audio_ms is not None else dt_ms, 2),
        "total_turn_ms": dt_ms,
    }


def run_benchmark(write_doc: bool = True) -> dict[str, Any]:
    wav_bytes = _make_sample_wav()
    hw = f"{platform.system()} {platform.machine()} (Python {platform.python_version()})"
    stt = _measure_stt_real(wav_bytes)
    llm = _measure_llm_real()
    tts = _measure_tts_real()
    stub = _measure_stub_pipeline_overhead(wav_bytes)

    all_real = all(isinstance(x["ms"], (int, float)) for x in (stt, llm, tts))
    e2e_real: Any = round(stt["ms"] + llm["ms"] + tts["ms"], 2) if all_real else "not measured"

    report = {
        "version": VERSION,
        "measured_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "hardware": hw,
        "vad_backend": stub["vad_backend"],
        "real_stt": stt,
        "real_llm": llm,
        "real_tts": tts,
        "real_e2e_mic_end_to_first_audio_ms": e2e_real,
        "stub_pipeline_overhead_ms": stub["mic_end_to_first_audio_ms"],
        "stub_total_turn_ms": stub["total_turn_ms"],
    }

    if write_doc:
        doc_path = ROOT / "docs" / "VOICE_BENCHMARK.md"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        fmt = lambda v: f"**{v} ms**" if isinstance(v, (int, float)) else "`not measured`"
        md = f"""# Veltn-Core v{VERSION} — Honest Voice Latency Benchmark (`docs/VOICE_BENCHMARK.md`)

Generated by `python3 scripts/voice_bench.py` on `{report['hardware']}` ({report['measured_at']}).
Every component below reports **only real measured numbers** when installed and running, or **`not measured`** when unavailable.

## 1. Real Model End-to-End Measurements (`mic_end -> first_audio_ms`)

| Stage | Detected Backend | Measured Latency |
| :--- | :--- | :--- |
| **VAD** | `{report['vad_backend']}` | active |
| **STT** | `{stt['backend']}` | {fmt(stt['ms'])} |
| **Local LLM** | `{llm['backend']}` | {fmt(llm['ms'])} |
| **TTS (First Chunk)** | `{tts['backend']}` | {fmt(tts['ms'])} |
| **End-to-End (`mic_end -> first_audio_ms`)** | Real STT + LLM + TTS | {fmt(e2e_real)} |

## 2. Pipeline Overhead with Stub STT/LLM/TTS (Framework Harness Only)

> Note: This table measures **pipeline overhead with stub STT/LLM/TTS** (16 kHz PCM framing, VAD boundary, sentence chunking, and callback dispatch only — NOT real model inference).

| Scenario | Active VAD Backend | Pipeline Overhead with Stub STT/LLM/TTS (`mic_end -> first_audio_ms`) | Total Stub Turn (`ms`) |
| :--- | :--- | ---: | ---: |
| 16 kHz Sample WAV (0.6 s) | `{stub['vad_backend']}` | **{stub['mic_end_to_first_audio_ms']} ms** | {stub['total_turn_ms']} ms |

## 3. Unmeasured Hardware Profiles

- **CPU-Only (`faster-whisper` + local GGUF + `edge-tts`):** `not measured` on this host (estimates, not measured — run `python3 scripts/voice_bench.py` after installing `requirements-voice.txt` and starting `llama-server`).
- **GPU (`CUDA` / Apple Metal `faster-whisper` + GPU GGUF + `edge-tts`):** `not measured` on this host (estimates, not measured).
"""
        doc_path.write_text(md, encoding="utf-8")
    return report


def main() -> None:
    rep = run_benchmark(write_doc=True)
    print(f"Veltn-Core v{rep['version']} Voice Benchmark ({rep['hardware']})")
    print(f"  STT ({rep['real_stt']['backend']}): {rep['real_stt']['ms']}")
    print(f"  LLM ({rep['real_llm']['backend']}): {rep['real_llm']['ms']}")
    print(f"  TTS ({rep['real_tts']['backend']}): {rep['real_tts']['ms']}")
    print(f"  Real E2E mic_end -> first_audio_ms: {rep['real_e2e_mic_end_to_first_audio_ms']}")
    print(f"  Pipeline overhead with stub STT/LLM/TTS: {rep['stub_pipeline_overhead_ms']} ms")


if __name__ == "__main__":
    main()
