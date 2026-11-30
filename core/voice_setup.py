"""Cross-platform local speech-to-text setup using core/veltn_downloader.py + faster-whisper fallback (/core/voice_setup.py)."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from core.dependency_manager import ensure_voice_python_packages
from core.veltn_downloader import download_file_resumable, http_request
from core.version import VERSION

_TAG = "v1.8.4"
_RELEASE = f"https://api.github.com/repos/ggml-org/whisper.cpp/releases/tags/{_TAG}"
_MODEL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"
_MODEL_SHA = "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe"
_MODEL_SIZE = 147_951_465


def select_whisper_asset(system_name: str | None = None, machine_arch: str | None = None) -> dict[str, str]:
    """Select the appropriate whisper.cpp release asset or faster-whisper backend for Windows/macOS/Linux (x64 & arm64)."""
    sys_low = (system_name or platform.system()).strip().lower()
    arch_low = (machine_arch or platform.machine()).strip().lower()
    is_arm = any(tok in arch_low for tok in ("arm64", "aarch64"))

    if sys_low == "windows":
        asset = "whisper-bin-arm64.zip" if is_arm else "whisper-bin-x64.zip"
        return {
            "platform": "windows",
            "arch": "arm64" if is_arm else "x64",
            "strategy": "whisper_cpp_or_faster_whisper",
            "asset": asset,
            "url": f"https://github.com/ggml-org/whisper.cpp/releases/download/{_TAG}/{asset}",
            "binary_name": "whisper-cli.exe",
        }
    if sys_low == "darwin":
        return {
            "platform": "macos",
            "arch": "arm64" if is_arm else "x64",
            "strategy": "faster_whisper",
            "asset": "faster-whisper",
            "url": "",
            "binary_name": "faster-whisper",
        }
    return {
        "platform": "linux",
        "arch": "arm64" if is_arm else "x64",
        "strategy": "faster_whisper",
        "asset": "faster-whisper",
        "url": "",
        "binary_name": "faster-whisper",
    }


def _download(url: str, target: Path, size: int = 0, digest: str = "") -> None:
    """Download a voice asset via shared core/veltn_downloader.py (resume, mirrors, proxy, warn-only hash)."""
    res = download_file_resumable(
        url,
        target,
        expected_sha256=digest or "",
        expected_size=size if size > 0 else 0,
    )
    ok = res.ok if hasattr(res, "ok") else bool(res.get("ok") if isinstance(res, dict) else res)
    if not ok:
        err = getattr(res, "error", None) or (res.get("error") if isinstance(res, dict) else "download failed")
        raise RuntimeError(f"Voice asset download failed for {url}: {err}")


def _install_whisper_cli(runtime_dir: Path, asset_info: dict[str, str]) -> Path:
    asset_name = asset_info["asset"]
    archive_url = asset_info["url"]
    bin_name = asset_info["binary_name"]
    status, raw_body, *_ = http_request(_RELEASE, headers={"User-Agent": f"Veltn-Core/{VERSION}"}, timeout=20.0)
    if status != 200 or not raw_body:
        raise RuntimeError(f"Could not query whisper.cpp release metadata (HTTP {status}).")
    release = json.loads(raw_body.decode("utf-8", errors="replace"))
    entries = [a for a in release.get("assets", []) if a.get("name") == asset_name]
    if not entries:
        raise RuntimeError(f"Whisper release asset '{asset_name}' not found.")
    entry = entries[0]
    dl_url = str(entry.get("browser_download_url") or archive_url)
    size = int(entry.get("size", 0) or 0)
    match = re.search(r"sha256:([0-9a-f]{64})", str(entry.get("digest", "")))
    digest = match.group(1) if match else ""

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / asset_name
        _download(dl_url, archive, size, digest)
        out = Path(tmp) / "out"
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                if not member.is_dir():
                    zf.extract(member, out)
        matches = list(out.rglob(bin_name))
        if not matches:
            raise RuntimeError(f"Extracted archive did not contain {bin_name}.")
        src_dir = matches[0].parent
        runtime_dir.mkdir(parents=True, exist_ok=True)
        for item in src_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, runtime_dir / item.name)
    return runtime_dir / bin_name


def ensure_local_voice_stt(data_dir: Path, progress_cb: Any = None) -> dict[str, Any]:
    """Ensure local STT is ready across Windows, macOS, and Linux (x64 & arm64)."""
    asset_info = select_whisper_asset()
    # 1. Try optional Python voice stack (faster-whisper + ctranslate2 + silero-vad + webrtcvad)
    py_res = ensure_voice_python_packages(progress_cb=progress_cb)
    if asset_info["strategy"] == "faster_whisper":
        return {
            "ok": True,
            "backend": "faster_whisper",
            "platform": asset_info["platform"],
            "arch": asset_info["arch"],
            "packages": py_res,
        }
    # 2. On Windows, also stage whisper.cpp CLI + ggml-base.bin via veltn_downloader
    runtime_dir = data_dir / "voice_runtime"
    model_path = runtime_dir / "ggml-base.bin"
    cli_path = runtime_dir / asset_info["binary_name"]
    try:
        if not cli_path.is_file():
            cli_path = _install_whisper_cli(runtime_dir, asset_info)
        if not model_path.is_file():
            runtime_dir.mkdir(parents=True, exist_ok=True)
            pending = model_path.with_suffix(".partial")
            _download(_MODEL, pending, _MODEL_SIZE, _MODEL_SHA)
            pending.replace(model_path)
        return {
            "ok": True,
            "backend": "whisper_cpp",
            "binary": str(cli_path),
            "model": str(model_path),
            "platform": asset_info["platform"],
            "arch": asset_info["arch"],
            "packages": py_res,
        }
    except Exception as exc:
        return {
            "ok": bool(py_res.get("ok")),
            "backend": "faster_whisper" if py_res.get("ok") else "unavailable",
            "error": str(exc),
            "platform": asset_info["platform"],
            "arch": asset_info["arch"],
            "packages": py_res,
        }


def setup_voice(data_dir: Path, progress_cb: Any = None) -> dict[str, Any]:
    """Backward-compatible entrypoint for ui/server.py voice setup."""
    return ensure_local_voice_stt(data_dir, progress_cb=progress_cb)


_VOICE_FIRST_USE_DONE = False


def get_voice_requirements_path() -> Path:
    return Path(__file__).resolve().parent.parent / "requirements-voice.txt"


def ensure_first_use_voice_ready(
    data_dir: Path,
    progress_cb: Any = None,
    auto_install: bool = True,
) -> dict[str, Any]:
    """Automatically install optional voice packages (requirements-voice.txt) on first voice use with visible progress and errors."""
    global _VOICE_FIRST_USE_DONE
    import importlib.util
    import subprocess
    import sys

    progress: list[dict[str, str]] = []
    errors: list[str] = []

    def _emit(stage: str, detail: str) -> None:
        progress.append({"stage": stage, "detail": detail})
        if callable(progress_cb):
            try:
                progress_cb(stage, detail)
            except Exception:
                pass

    checks = {
        "faster-whisper": "faster_whisper",
        "silero-vad": "silero_vad",
        "edge-tts": "edge_tts",
    }
    missing = [pkg for pkg, mod in checks.items() if importlib.util.find_spec(mod) is None]
    _emit("check", f"Missing voice packages: {', '.join(missing) if missing else 'none'}")

    if not missing:
        _VOICE_FIRST_USE_DONE = True
        return {"ok": True, "already_ready": True, "missing": [], "errors": [], "progress": progress}

    if not auto_install:
        return {"ok": False, "already_ready": False, "missing": missing, "errors": ["auto_install disabled"], "progress": progress}

    req_file = get_voice_requirements_path()
    if req_file.is_file():
        _emit("install", f"Installing from {req_file.name} ({', '.join(missing)})...")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--prefer-binary", "-r", str(req_file)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or f"pip exited {proc.returncode}").strip()[-400:]
                errors.append(err_msg)
                _emit("error", f"pip install -r requirements-voice.txt failed: {err_msg}")
            else:
                _emit("done", "Voice packages installed successfully from requirements-voice.txt")
        except Exception as exc:
            errors.append(str(exc))
            _emit("error", f"Voice auto-install exception: {exc}")
    else:
        _emit("install", "requirements-voice.txt missing; falling back to ensure_voice_python_packages")
        res = ensure_voice_python_packages(progress_cb=progress_cb)
        if not res.get("ok"):
            errors.append(str(res.get("error") or "voice package install failed"))

    still_missing = [pkg for pkg, mod in checks.items() if importlib.util.find_spec(mod) is None]
    _VOICE_FIRST_USE_DONE = (len(still_missing) == 0)
    return {
        "ok": len(still_missing) == 0,
        "already_ready": False,
        "requirements_file": str(req_file),
        "missing": still_missing,
        "errors": errors,
        "progress": progress,
    }
