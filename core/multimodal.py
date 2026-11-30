"""Offline-first multimodal engine: audio, image, video synthesis, local STT/TTS, Ollama Vision & training export."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from core.veltn_downloader import http_request
import wave
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from core.backends import BackendUnavailableError, CloudGeminiBackend


@dataclass(frozen=True)
class MediaAnalysisResult:
    ok: bool
    mime_type: str
    size_bytes: int
    backend: str
    summary: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class MediaGenerationResult:
    ok: bool
    media_type: str  # "audio" | "image" | "video"
    mime_type: str
    base64_data: str
    filename: str
    note: str


class MultimodalEngine:
    """Offline-capable audio/image/video processing, generation, and training sample export."""

    def __init__(self, cloud_backend: CloudGeminiBackend | None = None) -> None:
        self._cloud = cloud_backend or CloudGeminiBackend()

    @staticmethod
    def transcribe_wav(raw_bytes: bytes, binary: str | None = None, model: Path | None = None,
                       with_language: bool = False) -> str | tuple[str, str | None]:
        binary = binary or shutil.which("whisper-cli")
        model = model or Path(os.environ.get("OMNIEDGE_WHISPER_MODEL", ""))
        if not binary or not model.is_file():
            # Fallback to Python faster-whisper or openai-whisper if installed (works cross-platform for Persian + 99 languages)
            with tempfile.TemporaryDirectory() as directory:
                wav = Path(directory) / "recording.wav"
                wav.write_bytes(raw_bytes)
                try:
                    from faster_whisper import WhisperModel  # type: ignore
                    wm = WhisperModel(os.environ.get("VELTN_WHISPER_SIZE", "small"), device="auto", compute_type="int8")
                    segs, info = wm.transcribe(str(wav), language=None, vad_filter=True)
                    txt = " ".join(s.text.strip() for s in segs if getattr(s, "text", "").strip()).strip()
                    lang_code = str(getattr(info, "language", "") or "").lower()
                    if lang_code == "persian":
                        lang_code = "fa"
                    if txt:
                        return (txt, lang_code or None) if with_language else txt
                except Exception:
                    pass
                try:
                    import whisper as _owhisper  # type: ignore
                    wmod = _owhisper.load_model(os.environ.get("VELTN_WHISPER_SIZE", "small"))
                    wres = wmod.transcribe(str(wav), language=None)
                    txt = str(wres.get("text", "")).strip()
                    lang_code = str(wres.get("language", "") or "").lower()
                    if lang_code == "persian":
                        lang_code = "fa"
                    if txt:
                        return (txt, lang_code or None) if with_language else txt
                except Exception:
                    pass
            raise ValueError("Automatic voice language detection requires whisper-cli (with multilingual model) or faster-whisper.")
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "recording.wav"
            wav.write_bytes(raw_bytes)
            output = Path(directory) / "transcript"
            flags = ["-oj", "-of", str(output)] if with_language else []
            try:
                proc = subprocess.run(
                    [binary, "-m", str(model), "-f", str(wav), "-l", "auto", "-nt", "-np", *flags],
                    capture_output=True, encoding="utf-8", errors="replace", timeout=90,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ValueError("Local voice transcription failed or timed out.") from exc
            text = proc.stdout.strip()
            language = None
            result_path = output.with_suffix(".json")
            if with_language and result_path.is_file():
                try:
                    record = json.loads(result_path.read_text(encoding="utf-8"))
                    code = str(record.get("result", {}).get("language", "")).lower()
                    if code == "persian":
                        code = "fa"
                    if re.fullmatch(r"[a-z]{2,3}", code):
                        language = code
                    text = " ".join(segment["text"].strip() for segment in record["transcription"] if segment["text"].strip()) or text
                except (ValueError, OSError, KeyError, TypeError, AttributeError):
                    pass
        if proc.returncode or not text:
            raise ValueError("The local speech model returned no transcript.")
        return (text, language) if with_language else text

    @staticmethod
    def probe_metadata(raw_bytes: bytes, mime_type: str) -> dict[str, str]:
        meta: dict[str, str] = {"size_bytes": str(len(raw_bytes)), "mime_type": mime_type}
        if shutil.which("ffprobe"):
            suffix = ".mp4" if "mp4" in mime_type else (".wav" if "wav" in mime_type else ".bin")
            with tempfile.TemporaryDirectory() as directory:
                media = Path(directory) / ("input" + suffix)
                media.write_bytes(raw_bytes)
                try:
                    proc = subprocess.run(
                        [
                            "ffprobe", "-v", "error",
                            "-show_entries", "format=duration,format_name",
                            "-of", "default=noprint_wrappers=1", str(media),
                        ],
                        capture_output=True, text=True, timeout=5,
                    )
                    if proc.returncode == 0:
                        for line in proc.stdout.splitlines():
                            if "=" in line:
                                k, v = line.split("=", 1)
                                meta[k.strip()] = v.strip()
                except (OSError, subprocess.TimeoutExpired):
                    pass
        return meta

    def analyze_media(
        self,
        raw_bytes: bytes,
        mime_type: str,
        prompt: str,
        allow_cloud: bool = False,
        local_vision_url: str | None = None,
    ) -> MediaAnalysisResult:
        meta = self.probe_metadata(raw_bytes, mime_type)

        # 1. Offline local STT via whisper-cli if audio
        if mime_type in ("audio/wav", "audio/x-wav", "audio/wave"):
            try:
                text = self.transcribe_wav(raw_bytes)
                return MediaAnalysisResult(
                    ok=True, mime_type=mime_type, size_bytes=len(raw_bytes),
                    backend="local_whisper_cli", summary=text, metadata=meta,
                )
            except ValueError:
                pass

        # 2. Offline local Vision via Ollama (e.g. gemma3:4b / llava) on localhost
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        vision_url = local_vision_url or os.environ.get("OMNIEDGE_LOCAL_URL", "").strip()
        if mime_type.startswith("image/") and vision_url and "/api/generate" in vision_url:
            parsed = urlparse(vision_url)
            if parsed.hostname in ("127.0.0.1", "localhost", "::1"):
                body = json.dumps(
                    {
                        "model": os.environ.get("OMNIEDGE_VISION_MODEL", "gemma3:4b"),
                        "prompt": prompt,
                        "images": [b64],
                        "stream": False,
                    }
                ).encode("utf-8")
                # Localhost-only Ollama Vision endpoint keeps lightweight urlopen
                req = urllib.request.Request(
                    vision_url, data=body, headers={"Content-Type": "application/json"}, method="POST"
                )
                try:
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    txt = str(data.get("response", "")).strip()
                    if txt:
                        return MediaAnalysisResult(
                            ok=True, mime_type=mime_type, size_bytes=len(raw_bytes),
                            backend="local_ollama_vision", summary=txt, metadata=meta,
                        )
                except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
                    pass

        # 3. Cloud Gemini multimodal if enabled
        if allow_cloud:
            try:
                resp = self._cloud.generate_multimodal(prompt=prompt, mime_type=mime_type, base64_data=b64)
                return MediaAnalysisResult(
                    ok=True, mime_type=mime_type, size_bytes=len(raw_bytes),
                    backend=resp.backend, summary=resp.text, metadata=meta,
                )
            except BackendUnavailableError as exc:
                note = f"Offline/local inspection (cloud unavailable: {exc})."
        else:
            note = "Offline local inspection."

        return MediaAnalysisResult(
            ok=True, mime_type=mime_type, size_bytes=len(raw_bytes),
            backend="local_metadata_inspector",
            summary=f"{note} type={mime_type}, size={len(raw_bytes)} bytes.",
            metadata=meta,
        )

    @staticmethod
    def speak_text_offline(text: str, piper_bin: str = "piper", model_path: str | None = None) -> MediaGenerationResult:
        """Synthesize natural offline speech via Piper neural TTS if installed, else fallback to WAV."""
        mpath = model_path or os.environ.get("OMNIEDGE_PIPER_MODEL", "")
        if mpath and shutil.which(piper_bin):
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                try:
                    proc = subprocess.run(
                        [piper_bin, "--model", mpath, "--output_file", tmp.name],
                        input=text,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    if proc.returncode == 0 and Path(tmp.name).stat().st_size > 44:
                        data = Path(tmp.name).read_bytes()
                        return MediaGenerationResult(
                            ok=True, media_type="audio", mime_type="audio/wav",
                            base64_data=base64.b64encode(data).decode("ascii"),
                            filename="omniedge_speech.wav",
                            note="Synthesized offline neural speech via Piper.",
                        )
                except (OSError, subprocess.TimeoutExpired):
                    pass
        return MultimodalEngine.generate_audio_wav(duration_seconds=1.0, frequency_hz=440.0)

    @staticmethod
    def generate_audio_wav(duration_seconds: float = 1.5, frequency_hz: float = 440.0) -> MediaGenerationResult:
        """Synthesize a clean PCM WAV audio clip offline using Python stdlib."""
        sample_rate = 16000
        n_frames = max(1, int(sample_rate * min(10.0, max(0.2, duration_seconds))))
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            with wave.open(tmp.name, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                frames = bytearray()
                for i in range(n_frames):
                    val = int(16000 * math.sin(2.0 * math.pi * frequency_hz * (i / sample_rate)))
                    frames.extend(struct.pack("<h", val))
                wf.writeframes(bytes(frames))
            data = Path(tmp.name).read_bytes()
        return MediaGenerationResult(
            ok=True, media_type="audio", mime_type="audio/wav",
            base64_data=base64.b64encode(data).decode("ascii"),
            filename="omniedge_audio.wav",
            note="Generated offline PCM WAV audio.",
        )

    @staticmethod
    def generate_image_svg(label: str = "OmniEdge-Nexus", width: int = 512, height: int = 320) -> MediaGenerationResult:
        """Generate a crisp vector SVG image completely offline using Python stdlib."""
        safe_label = label.replace("<", "").replace(">", "")[:80]
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
            f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
            f'<stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1e293b"/>'
            f'</linearGradient></defs>'
            f'<rect width="100%" height="100%" fill="url(#g)"/>'
            f'<circle cx="{width // 2}" cy="{height // 2}" r="72" fill="none" stroke="#38bdf8" stroke-width="4"/>'
            f'<text x="50%" y="52%" dominant-baseline="middle" text-anchor="middle" '
            f'fill="#f8fafc" font-family="sans-serif" font-size="22" font-weight="bold">{safe_label}</text>'
            f'</svg>'
        ).encode("utf-8")
        return MediaGenerationResult(
            ok=True, media_type="image", mime_type="image/svg+xml",
            base64_data=base64.b64encode(svg).decode("ascii"),
            filename="omniedge_image.svg",
            note="Generated offline SVG image.",
        )

    @staticmethod
    def generate_video_mp4(duration_seconds: float = 2.0, color: str = "0x0f172a") -> MediaGenerationResult:
        """Render an offline MP4 video via ffmpeg when installed."""
        if not shutil.which("ffmpeg"):
            return MediaGenerationResult(
                ok=False, media_type="video", mime_type="video/mp4",
                base64_data="", filename="omniedge_video.mp4",
                note="ffmpeg not installed on host; install ffmpeg for offline MP4 video rendering.",
            )
        dur = min(10.0, max(0.5, duration_seconds))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.mp4"
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi",
                    "-i", f"color=c={color}:s=640x360:d={dur}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output),
                ],
                capture_output=True, text=True, timeout=15,
            )
            if proc.returncode != 0:
                return MediaGenerationResult(
                    ok=False, media_type="video", mime_type="video/mp4",
                    base64_data="", filename="omniedge_video.mp4",
                    note=f"ffmpeg error: {proc.stderr.strip()}",
                )
            data = output.read_bytes()
        return MediaGenerationResult(
            ok=True, media_type="video", mime_type="video/mp4",
            base64_data=base64.b64encode(data).decode("ascii"),
            filename="omniedge_video.mp4",
            note="Rendered offline MP4 video via ffmpeg.",
        )

    @staticmethod
    def export_training_sample(output_dir: Path, modality: str, prompt: str, artifact_b64: str) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / "multimodal_training.jsonl"
        record = {
            "ts": round(time.time(), 3),
            "modality": modality,
            "prompt": prompt,
            "artifact_b64_len": len(artifact_b64),
        }
        with out_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return out_file
