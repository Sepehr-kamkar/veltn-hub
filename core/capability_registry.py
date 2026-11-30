"""Typed Capability Registry & Verified Capability Handles (/core/capability_registry.py)."""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass(frozen=True)
class CapabilitySpec:
    """Declarative specification for a runtime capability, constraints, and functional probe."""

    capability_id: str
    probe_kind: str  # "binary" | "ocr_lang" | "python_pkg" | "compiler"
    min_version: str = "0.0.0"
    max_version: Optional[str] = None
    supported_os: tuple[str, ...] = ("linux", "windows", "darwin", "any")
    supported_arch: tuple[str, ...] = ("x86_64", "amd64", "arm64", "aarch64", "any")
    accelerator_abi: Optional[str] = None
    install_adapter: str = "managed_artifact"  # "managed_artifact" | "python_wheel" | "tessdata"
    default_language: Optional[str] = None
    approved_publishers: tuple[str, ...] = ()
    version_flag: str = "--version"
    custom_probe: Optional[Callable[[Path], tuple[bool, str]]] = None


@dataclass(frozen=True)
class CapabilityHandle:
    """Verified handle to an active managed or host capability."""

    capability_id: str
    version: str
    publisher: str
    sha256: str
    executable_path: Optional[Path] = None
    data_paths: dict[str, Path] = field(default_factory=dict)
    source_url: str = ""
    verified_at: float = 0.0
    managed: bool = True


def _probe_ffmpeg(path: Path) -> tuple[bool, str]:
    if not path.exists() or not path.is_file() or path.stat().st_size == 0:
        return False, "READINESS_FAILED: ffmpeg binary missing or empty"
    try:
        proc = subprocess.run([str(path), "-version"], capture_output=True, text=True, timeout=5)
        if proc.returncode != 0 or "ffmpeg version" not in (proc.stdout + proc.stderr).lower():
            return False, f"READINESS_FAILED: ffmpeg -version failed (rc={proc.returncode})"
        return True, "Functional ffmpeg -version probe passed"
    except OSError as exc:
        return False, f"READINESS_FAILED: {exc}"


def _probe_tesseract(path: Path) -> tuple[bool, str]:
    if not path.exists() or not path.is_file() or path.stat().st_size == 0:
        return False, "READINESS_FAILED: tesseract binary missing or empty"
    try:
        proc = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return False, f"READINESS_FAILED: tesseract --version failed (rc={proc.returncode})"
        return True, "Functional tesseract --version probe passed"
    except OSError as exc:
        return False, f"READINESS_FAILED: {exc}"


def make_ocr_lang_probe(lang: str) -> Callable[[Path], tuple[bool, str]]:
    def _probe(staged_entry: Path) -> tuple[bool, str]:
        if not staged_entry.exists() or (staged_entry.is_file() and staged_entry.stat().st_size == 0):
            return False, f"READINESS_FAILED: {lang}.traineddata missing or empty"
        tbin = shutil.which("tesseract")
        if not tbin:
            return False, "READINESS_FAILED: tesseract binary unavailable for OCR probe"
        tess_dir = staged_entry.parent if staged_entry.is_file() else staged_entry
        proc = subprocess.run(
            [tbin, "--tessdata-dir", str(tess_dir), "--list-langs"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0 or lang not in proc.stdout.splitlines():
            return False, f"READINESS_FAILED: tesseract failed to list language {lang}"
        try:
            import pytesseract
            from PIL import Image
            pytesseract.image_to_string(Image.new("RGB", (64, 24), "white"), lang=lang, config=f"--tessdata-dir {tess_dir}")
        except Exception as exc:
            return False, f"READINESS_FAILED: tesseract failed to execute OCR with {lang}: {exc}"
        return True, f"Functional OCR execution probe passed for {lang}"
    return _probe


class CapabilityRegistry:
    """Central typed registry of capabilities, compatibility rules, and functional probes."""

    def __init__(self) -> None:
        self._specs: dict[str, CapabilitySpec] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            CapabilitySpec(
                capability_id="ocr_tesseract",
                probe_kind="binary",
                min_version="4.0.0",
                install_adapter="managed_artifact",
                approved_publishers=("tesseract-ocr", "omniedge-official"),
                version_flag="--version",
                custom_probe=_probe_tesseract,
            )
        )
        self.register(
            CapabilitySpec(
                capability_id="ocr_lang_fas",
                probe_kind="ocr_lang",
                min_version="4.0.0",
                supported_os=("any", "linux", "windows", "darwin"),
                supported_arch=("any", "x86_64", "amd64", "arm64", "aarch64"),
                install_adapter="tessdata",
                default_language="fas",
                approved_publishers=("tesseract-ocr", "omniedge-official"),
                custom_probe=make_ocr_lang_probe("fas"),
            )
        )
        self.register(
            CapabilitySpec(
                capability_id="ocr_lang_eng",
                probe_kind="ocr_lang",
                min_version="4.0.0",
                supported_os=("any", "linux", "windows", "darwin"),
                supported_arch=("any", "x86_64", "amd64", "arm64", "aarch64"),
                install_adapter="tessdata",
                default_language="eng",
                approved_publishers=("tesseract-ocr", "omniedge-official"),
                custom_probe=make_ocr_lang_probe("eng"),
            )
        )
        self.register(
            CapabilitySpec(
                capability_id="ffmpeg",
                probe_kind="binary",
                min_version="4.0.0",
                install_adapter="managed_artifact",
                approved_publishers=("ffmpeg-org", "btbn-ffmpeg", "omniedge-official"),
                version_flag="-version",
                custom_probe=_probe_ffmpeg,
            )
        )

    def register(self, spec: CapabilitySpec) -> None:
        self._specs[spec.capability_id] = spec

    def get(self, capability_id: str) -> Optional[CapabilitySpec]:
        if capability_id in self._specs:
            return self._specs[capability_id]
        if capability_id.startswith("ocr_lang_"):
            lang = capability_id.split("ocr_lang_", 1)[1]
            return CapabilitySpec(
                capability_id=capability_id,
                probe_kind="ocr_lang",
                min_version="4.0.0",
                supported_os=("any", "linux", "windows", "darwin"),
                supported_arch=("any", "x86_64", "amd64", "arm64", "aarch64"),
                install_adapter="tessdata",
                default_language=lang,
                approved_publishers=("tesseract-ocr", "omniedge-official"),
                custom_probe=make_ocr_lang_probe(lang),
            )
        if capability_id.startswith("python_pkg:"):
            pkg = capability_id.split(":", 1)[1]
            return CapabilitySpec(
                capability_id=capability_id,
                probe_kind="python_pkg",
                install_adapter="python_wheel",
                approved_publishers=("python-psf", "omniedge-official"),
                custom_probe=lambda _p: self._probe_python_pkg(pkg),
            )
        return None

    @staticmethod
    def _probe_python_pkg(pkg: str) -> tuple[bool, str]:
        try:
            importlib.import_module(pkg)
            return True, f"Python package {pkg} import probe passed"
        except ImportError as exc:
            return False, f"READINESS_FAILED: {exc}"

    @staticmethod
    def current_platform() -> tuple[str, str]:
        return platform.system().lower(), platform.machine().lower()
