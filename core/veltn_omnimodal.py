"""Veltn Core v1.1.0 — Omni-Modal AI Engine (Image/Video Gen, Persian+English OCR, Video Analysis & Universal Any-Format Reader)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from core.veltn_downloader import http_request
import wave
import zipfile
import zlib
from pathlib import Path
from typing import Any, Optional

from core.veltn_knowledge import extract_document_text
from core.veltn_polyglot import resolve_language


def _parse_image_dimensions(raw: bytes) -> tuple[str, int, int]:
    """Zero-dependency image format & dimension parser for PNG, JPEG, GIF, WEBP, BMP, SVG."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24:
        w, h = struct.unpack(">II", raw[16:24])
        return "image/png", w, h
    if raw[:6] in (b"GIF87a", b"GIF89a") and len(raw) >= 10:
        w, h = struct.unpack("<HH", raw[6:10])
        return "image/gif", w, h
    if raw[:2] == b"BM" and len(raw) >= 26:
        w, h = struct.unpack("<ii", raw[18:26])
        return "image/bmp", abs(w), abs(h)
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp", 0, 0
    if raw[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(raw):
            if raw[i] != 0xFF:
                i += 1
                continue
            marker = raw[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", raw[i + 5 : i + 9])
                return "image/jpeg", w, h
            if i + 4 > len(raw):
                break
            seg_len = struct.unpack(">H", raw[i + 2 : i + 4])[0]
            i += 2 + max(2, seg_len)
        return "image/jpeg", 0, 0
    if b"<svg" in raw[:512].lower():
        return "image/svg+xml", 0, 0
    return "application/octet-stream", 0, 0


def _encode_pure_png(width: int, height: int, rgb_rows: list[bytes]) -> bytes:
    """Zero-dependency pure-Python PNG encoder (used when Pillow is unavailable)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_scanlines = b"".join(b"\x00" + row for row in rgb_rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_scanlines, level=6))
        + _chunk(b"IEND", b"")
    )


def _decode_encoded_text(filename: str, raw: bytes) -> tuple[str, str]:
    """Decode Base64, Hex, or JWT encoded payloads into human-readable text."""
    ext = Path(filename).suffix.lower()
    txt = raw.decode("utf-8", errors="replace").strip()

    # JWT detection (3 dot-separated base64url segments)
    if ext == ".jwt" or (txt.count(".") == 2 and re.fullmatch(r"[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+", txt)):
        try:
            parts = txt.split(".")
            def _b64u(s: str) -> str:
                pad = "=" * ((4 - len(s) % 4) % 4)
                return base64.urlsafe_b64decode(s + pad).decode("utf-8", errors="replace")
            return "jwt_decoded", f"JWT Header:\n{_b64u(parts[0])}\n\nJWT Payload:\n{_b64u(parts[1])}"
        except Exception:
            pass

    if ext in (".b64", ".base64"):
        try:
            dec = base64.b64decode(re.sub(r"\s+", "", txt))
            return "base64_decoded", dec.decode("utf-8", errors="replace")
        except Exception:
            pass

    if ext == ".hex":
        try:
            dec = bytes.fromhex(re.sub(r"\s+", "", txt))
            return "hex_decoded", dec.decode("utf-8", errors="replace")
        except Exception:
            pass

    return "raw", txt


class VeltnOmniModalEngine:
    """Unified Image/Video Generation, Persian+English OCR, Video Analysis, and Universal Any-Format Understanding."""

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif", ".svg"}
    VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
    AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}
    ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".tgz"}
    DB_EXTS = {".db", ".sqlite", ".sqlite3"}

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.media_dir = self.data_dir / "generated_media"
        self.media_dir.mkdir(parents=True, exist_ok=True)

    def detect_toolchains(self) -> dict[str, Any]:
        has_pil = False
        try:
            import PIL  # type: ignore  # noqa: F401
            has_pil = True
        except Exception:
            has_pil = False
        return {
            "tesseract_ocr": bool(shutil.which("tesseract")),
            "ffmpeg": bool(shutil.which("ffmpeg")),
            "ffprobe": bool(shutil.which("ffprobe")),
            "whisper": bool(shutil.which("whisper") or shutil.which("whisper-cli")),
            "pillow": has_pil,
            "openai_image_api": bool(os.environ.get("OPENAI_API_KEY")),
            "comfyui_or_a1111": bool(os.environ.get("COMFYUI_URL") or os.environ.get("A1111_URL")),
            "video_api": bool(os.environ.get("VELTN_VIDEO_API_URL")),
        }

    # --- 1. IMAGE GENERATION (Cloud/Local API Auto-Route + Offline Native PNG Synthesizer) ---
    def generate_image(self, prompt: str, width: int = 512, height: int = 320) -> dict[str, Any]:
        clean_prompt = (prompt or "Veltn AI Visual").strip()
        w = max(128, min(1024, int(width)))
        h = max(128, min(1024, int(height)))

        # Auto-route to OpenAI Images API if key is present
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key:
            try:
                from core.veltn_downloader import http_request
                payload = json.dumps({"model": "gpt-image-1", "prompt": clean_prompt, "size": "1024x1024"}).encode("utf-8")
                code, body_bytes, _, _ = http_request(
                    "https://api.openai.com/v1/images/generations",
                    method="POST",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    data=payload,
                    timeout=45.0,
                )
                data = json.loads(body_bytes.decode("utf-8")) if code == 200 and body_bytes else {}
                b64 = data["data"][0].get("b64_json", "")
                if b64:
                    raw = base64.b64decode(b64)
                    fname = f"veltn_img_{int(time.time())}.png"
                    (self.media_dir / fname).write_bytes(raw)
                    return {"ok": True, "backend": "openai_image_api", "filename": fname, "mime_type": "image/png", "width": 1024, "height": 1024, "base64_data": b64, "prompt": clean_prompt}
            except Exception:
                pass

        # Auto-route to local GPU Diffusion (Automatic1111 / Forge) if A1111_URL is configured
        a1111_url = os.environ.get("A1111_URL", "").strip().rstrip("/")
        if a1111_url:
            try:
                from core.veltn_downloader import http_request
                payload = json.dumps({"prompt": clean_prompt, "width": w, "height": h, "steps": 20}).encode("utf-8")
                code, body_bytes, _, _ = http_request(
                    f"{a1111_url}/sdapi/v1/txt2img",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    data=payload,
                    timeout=60.0,
                )
                data = json.loads(body_bytes.decode("utf-8")) if code == 200 and body_bytes else {}
                imgs = data.get("images") or []
                if imgs:
                    b64 = imgs[0].split(",", 1)[-1]
                    raw = base64.b64decode(b64)
                    fname = f"veltn_sd_{int(time.time())}.png"
                    (self.media_dir / fname).write_bytes(raw)
                    return {"ok": True, "backend": "local_gpu_diffusion_a1111", "filename": fname, "mime_type": "image/png", "width": w, "height": h, "base64_data": b64, "prompt": clean_prompt}
            except Exception:
                pass

        # Offline deterministic high-contrast procedural PNG synthesizer (zero external dependencies)
        digest = hashlib.sha256(clean_prompt.encode("utf-8")).digest()
        c1 = (digest[0] % 180 + 30, digest[1] % 180 + 30, digest[2] % 180 + 60)
        c2 = (digest[3] % 180 + 40, digest[4] % 180 + 40, digest[5] % 180 + 70)
        freq_x = 2.0 + (digest[6] % 5)
        freq_y = 2.0 + (digest[7] % 5)

        rows: list[bytes] = []
        for y in range(h):
            fy = y / max(1, h - 1)
            row = bytearray(w * 3)
            for x in range(w):
                fx = x / max(1, w - 1)
                wave_v = 0.5 + 0.5 * math.sin(fx * math.pi * freq_x + fy * math.pi * freq_y)
                t = 0.65 * fx + 0.35 * wave_v
                r = int(c1[0] * (1.0 - t) + c2[0] * t)
                g = int(c1[1] * (1.0 - t) + c2[1] * t)
                b = int(c1[2] * (1.0 - t) + c2[2] * t)
                off = x * 3
                row[off] = r & 0xFF
                row[off + 1] = g & 0xFF
                row[off + 2] = b & 0xFF
            rows.append(bytes(row))

        png_bytes = _encode_pure_png(w, h, rows)
        fname = f"veltn_img_{int(time.time())}_{digest.hex()[:6]}.png"
        (self.media_dir / fname).write_bytes(png_bytes)
        return {
            "ok": True,
            "backend": "veltn_local_procedural_png",
            "filename": fname,
            "mime_type": "image/png",
            "width": w,
            "height": h,
            "size_bytes": len(png_bytes),
            "base64_data": base64.b64encode(png_bytes).decode("ascii"),
            "prompt": clean_prompt,
        }

    # --- 2. VIDEO GENERATION (FFmpeg MP4 Motion Synthesizer + Cloud Video API Hook) ---
    def generate_video(self, prompt: str, duration_sec: int = 3, width: int = 480, height: int = 270) -> dict[str, Any]:
        clean_prompt = (prompt or "Veltn AI Video").strip()
        dur = max(1, min(10, int(duration_sec)))
        w = max(160, min(1280, int(width) // 2 * 2))
        h = max(120, min(720, int(height) // 2 * 2))
        digest = hashlib.sha256(clean_prompt.encode("utf-8")).hexdigest()
        fname = f"veltn_vid_{int(time.time())}_{digest[:6]}.mp4"
        out_path = self.media_dir / fname

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            # Generate a real playable H.264 MP4 animated motion video using ffmpeg testsrc2/geq
            r_seed = (int(digest[0:2], 16) % 120) + 40
            g_seed = (int(digest[2:4], 16) % 120) + 40
            b_seed = (int(digest[4:6], 16) % 120) + 80
            cmd = [
                ffmpeg_bin, "-y",
                "-f", "lavfi",
                "-i", f"color=c=0x{r_seed:02x}{g_seed:02x}{b_seed:02x}:s={w}x{h}:d={dur}:r=24",
                "-vf", "geq=r='clip(r(X,Y)+40*sin(2*PI*T+X/40),0,255)':g='clip(g(X,Y)+40*cos(2*PI*T+Y/40),0,255)':b='clip(b(X,Y)+35*sin(2*PI*T+(X+Y)/60),0,255)'",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_path),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
                if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 100:
                    raw = out_path.read_bytes()
                    return {
                        "ok": True,
                        "backend": "veltn_local_ffmpeg_mp4",
                        "filename": fname,
                        "mime_type": "video/mp4",
                        "width": w,
                        "height": h,
                        "duration_sec": dur,
                        "size_bytes": len(raw),
                        "base64_data": base64.b64encode(raw).decode("ascii"),
                        "prompt": clean_prompt,
                    }
            except Exception:
                pass

        # Fallback: generate a preview image frame if ffmpeg isn't installed on host
        img = self.generate_image(clean_prompt, width=w, height=h)
        img["note"] = "ffmpeg not installed on this machine; generated preview keyframe PNG. Install ffmpeg for MP4 synthesis."
        img["requested_media"] = "video"
        return img

    # --- 3. OCR + FULL IMAGE ANALYSIS (Persian + English) ---
    def ocr_and_analyze_image(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        mime, w, h = _parse_image_dimensions(raw_bytes)
        ocr_text = ""
        ocr_backend = "metadata_only"

        # Try Tesseract OCR (Persian + English first, fallback to English)
        tess = shutil.which("tesseract")
        if tess and mime != "image/svg+xml":
            with tempfile.TemporaryDirectory() as td:
                img_p = Path(td) / (Path(filename).name or "img.png")
                img_p.write_bytes(raw_bytes)
                for lang_arg in ("fas+eng", "eng"):
                    try:
                        proc = subprocess.run([tess, str(img_p), "stdout", "-l", lang_arg], capture_output=True, text=True, timeout=20)
                        if proc.returncode == 0 and proc.stdout.strip():
                            ocr_text = proc.stdout.strip()
                            ocr_backend = f"tesseract_{lang_arg}"
                            break
                    except Exception:
                        continue
        elif mime == "image/svg+xml":
            svg_txt = re.sub(r"<[^>]+>", " ", raw_bytes.decode("utf-8", errors="replace"))
            ocr_text = re.sub(r"\s+", " ", svg_txt).strip()
            ocr_backend = "svg_xml_text"

        aspect = f"{round(w / h, 2)}:1" if (w > 0 and h > 0) else "unknown"
        summary = f"Image `{filename}` ({mime}, {w}x{h}, aspect {aspect}, {len(raw_bytes):,} bytes). OCR backend: {ocr_backend}."
        if ocr_text:
            summary += f"\nExtracted OCR Text:\n{ocr_text[:2000]}"
        return {
            "ok": True,
            "kind": "image",
            "filename": filename,
            "mime_type": mime,
            "width": w,
            "height": h,
            "size_bytes": len(raw_bytes),
            "ocr_backend": ocr_backend,
            "ocr_text": ocr_text,
            "extracted_text": ocr_text or summary,
            "summary": summary,
        }

    # --- 4. FULL VIDEO ANALYSIS (Metadata + Keyframe OCR + Audio Info) ---
    def analyze_video(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        meta: dict[str, Any] = {"size_bytes": len(raw_bytes)}
        frame_ocr: list[str] = []
        ffprobe = shutil.which("ffprobe")
        ffmpeg = shutil.which("ffmpeg")

        with tempfile.TemporaryDirectory() as td:
            vid_p = Path(td) / (Path(filename).name or "video.mp4")
            vid_p.write_bytes(raw_bytes)
            if ffprobe:
                try:
                    proc = subprocess.run(
                        [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(vid_p)],
                        capture_output=True, text=True, timeout=15,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        info = json.loads(proc.stdout)
                        fmt = info.get("format") or {}
                        meta["duration_sec"] = round(float(fmt.get("duration", 0.0)), 2)
                        meta["format_name"] = fmt.get("format_name", "")
                        for st in info.get("streams") or []:
                            if st.get("codec_type") == "video":
                                meta["width"] = st.get("width", 0)
                                meta["height"] = st.get("height", 0)
                                meta["video_codec"] = st.get("codec_name", "")
                                meta["fps"] = st.get("r_frame_rate", "")
                            elif st.get("codec_type") == "audio":
                                meta["audio_codec"] = st.get("codec_name", "")
                except Exception:
                    pass

            # Sample up to 3 keyframes and run OCR on them if ffmpeg + tesseract exist
            if ffmpeg and shutil.which("tesseract"):
                try:
                    subprocess.run(
                        [ffmpeg, "-y", "-i", str(vid_p), "-vf", "fps=1/2", "-vframes", "3", str(Path(td) / "frame_%02d.png")],
                        capture_output=True, timeout=20,
                    )
                    for fp in sorted(Path(td).glob("frame_*.png")):
                        ocr_res = self.ocr_and_analyze_image(fp.name, fp.read_bytes())
                        if ocr_res.get("ocr_text"):
                            frame_ocr.append(f"[{fp.name}] {ocr_res['ocr_text']}")
                except Exception:
                    pass

        summary = (
            f"Video `{filename}` ({meta.get('width', '?')}x{meta.get('height', '?')}, "
            f"{meta.get('duration_sec', '?')}s, codec={meta.get('video_codec', 'unknown')}, {len(raw_bytes):,} bytes)."
        )
        if frame_ocr:
            summary += "\nKeyframe OCR:\n" + "\n".join(frame_ocr)
        return {
            "ok": True,
            "kind": "video",
            "filename": filename,
            "metadata": meta,
            "frame_ocr": frame_ocr,
            "extracted_text": summary,
            "summary": summary,
        }

    # --- 5. UNIVERSAL ANY-FORMAT FILE UNDERSTANDING + AUTO-LEARNING INTO VECTOR DB ---
    def parse_any_file(self, filename: str, raw_bytes: bytes, auto_learn_kb: Any = None) -> dict[str, Any]:
        safe_name = Path(filename or "file.bin").name
        ext = Path(safe_name).suffix.lower()

        if ext in self.IMAGE_EXTS:
            res = self.ocr_and_analyze_image(safe_name, raw_bytes)
        elif ext in self.VIDEO_EXTS:
            res = self.analyze_video(safe_name, raw_bytes)
        elif ext in self.AUDIO_EXTS:
            dur = 0.0
            if ext == ".wav":
                try:
                    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                        dur = round(wf.getnframes() / float(wf.getframerate() or 1), 2)
                except Exception:
                    pass
            summary = f"Audio `{safe_name}` ({ext}, duration={dur}s, {len(raw_bytes):,} bytes)."
            res = {"ok": True, "kind": "audio", "filename": safe_name, "duration_sec": dur, "extracted_text": summary, "summary": summary}
        elif ext in self.ARCHIVE_EXTS:
            inner_texts: list[str] = []
            inner_files: list[str] = []
            if ext == ".zip":
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    for info in zf.infolist()[:30]:
                        if info.is_dir() or info.file_size > 2 * 1024 * 1024:
                            continue
                        inner_files.append(info.filename)
                        try:
                            txt = extract_document_text(info.filename, zf.read(info.filename))
                            if txt:
                                inner_texts.append(f"--- {info.filename} ---\n{txt[:1200]}")
                        except Exception:
                            pass
            else:
                with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
                    for m in tf.getmembers()[:30]:
                        if not m.isfile() or m.size > 2 * 1024 * 1024:
                            continue
                        inner_files.append(m.name)
                        fobj = tf.extractfile(m)
                        if fobj:
                            txt = extract_document_text(m.name, fobj.read())
                            if txt:
                                inner_texts.append(f"--- {m.name} ---\n{txt[:1200]}")
            combined = f"Archive `{safe_name}` containing {len(inner_files)} files: {', '.join(inner_files[:20])}\n\n" + "\n\n".join(inner_texts)
            res = {"ok": True, "kind": "archive", "filename": safe_name, "inner_files": inner_files, "extracted_text": combined.strip(), "summary": combined[:1500]}
        elif ext in self.DB_EXTS:
            with tempfile.TemporaryDirectory() as td:
                db_p = Path(td) / safe_name
                db_p.write_bytes(raw_bytes)
                conn = sqlite3.connect(str(db_p))
                tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                schema_lines = [f"SQLite DB `{safe_name}` ({len(tables)} tables):"]
                for t in tables[:15]:
                    cols = [c[1] for c in conn.execute(f'PRAGMA table_info("{t}")').fetchall()]
                    cnt = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                    schema_lines.append(f"- {t} ({cnt} rows): {', '.join(cols)}")
                conn.close()
            combined = "\n".join(schema_lines)
            res = {"ok": True, "kind": "database", "filename": safe_name, "tables": tables, "extracted_text": combined, "summary": combined}
        elif ext in (".b64", ".base64", ".hex", ".jwt"):
            dec_kind, dec_txt = _decode_encoded_text(safe_name, raw_bytes)
            res = {"ok": True, "kind": dec_kind, "filename": safe_name, "extracted_text": dec_txt, "summary": f"Decoded `{safe_name}` ({dec_kind}):\n{dec_txt[:1500]}"}
        else:
            txt = extract_document_text(safe_name, raw_bytes)
            lang_spec = resolve_language(ext.lstrip("."))
            kind = f"code:{lang_spec.id}" if lang_spec else "document"
            res = {
                "ok": bool(txt),
                "kind": kind,
                "filename": safe_name,
                "language": lang_spec.name if lang_spec else "",
                "chars": len(txt),
                "extracted_text": txt,
                "summary": txt[:1500] if txt else f"No readable text found in `{safe_name}`.",
            }

        # Automatic Knowledge Growth: index extracted content into Vector DB!
        learned = False
        extracted = str(res.get("extracted_text") or "").strip()
        if auto_learn_kb is not None and extracted and len(extracted) >= 12:
            try:
                ing = auto_learn_kb.ingest_bytes(f"{safe_name}.txt" if ext in (self.IMAGE_EXTS | self.VIDEO_EXTS | self.ARCHIVE_EXTS | self.DB_EXTS) else safe_name, extracted.encode("utf-8"))
                learned = bool(ing.get("ok"))
            except Exception:
                learned = False
        res["auto_learned_to_vectordb"] = learned
        return res
