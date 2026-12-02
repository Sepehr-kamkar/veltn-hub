"""Transparent native FFI bridge (ctypes) and auditable binary builder (/core/native_bridge.py)."""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from firewall.supervisor import IndependentSupervisor, PromptFirewall


@dataclass(frozen=True)
class BinaryBuildManifest:
    ok: bool
    binary_path: str
    sha256: str
    compiler: str
    source_path: str
    note: str


class NativeLibraryBridge:
    """Safe, audited FFI access to standard system shared libraries via Python ctypes."""

    def __init__(self, supervisor: IndependentSupervisor) -> None:
        self._supervisor = supervisor
        self._loaded: dict[str, ctypes.CDLL] = {}

    def find_library(self, name: str) -> str | None:
        self._supervisor.verify_integrity()
        found = ctypes.util.find_library(name)
        if not found and os.name == "nt" and name in ("m", "c"):
            found = ctypes.util.find_library("msvcrt") or "msvcrt.dll"
        return found

    def load_library(self, name: str) -> ctypes.CDLL:
        self._supervisor.verify_integrity()
        if name in self._loaded:
            return self._loaded[name]
        resolved = ctypes.util.find_library(name)
        if not resolved and os.name == "nt" and name in ("m", "c"):
            resolved = ctypes.util.find_library("msvcrt") or "msvcrt.dll"
        if not resolved:
            raise FileNotFoundError(f"Shared library '{name}' not found on system.")
        lib = ctypes.CDLL(resolved)
        self._loaded[name] = lib
        self._supervisor.record_audit("native_lib_loaded", {"library": name, "resolved": resolved})
        return lib


class TransparentBinaryBuilder:
    """Compiles auditable, un-obfuscated native binaries with SHA-256 provenance manifests."""

    def __init__(self, supervisor: IndependentSupervisor, firewall: PromptFirewall) -> None:
        self._supervisor = supervisor
        self._firewall = firewall

    def compile_c_binary(
        self,
        c_source: str,
        output_dir: Path,
        binary_name: str = "omniedge_tool",
    ) -> BinaryBuildManifest:
        self._supervisor.verify_integrity()
        verdict = self._firewall.inspect_code(c_source)
        if not verdict.allowed:
            self._supervisor.record_audit("binary_build_blocked", {"rule": verdict.matched_rule})
            return BinaryBuildManifest(
                ok=False, binary_path="", sha256="", compiler="", source_path="", note=verdict.reason
            )

        compiler = shutil.which("gcc") or shutil.which("clang")
        if not compiler:
            return BinaryBuildManifest(
                ok=False,
                binary_path="",
                sha256="",
                compiler="",
                source_path="",
                note="No C compiler (gcc/clang) found on host.",
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        src_path = output_dir / f"{binary_name}.c"
        bin_suffix = ".exe" if os.name == "nt" and not binary_name.endswith(".exe") else ""
        bin_path = output_dir / f"{binary_name}{bin_suffix}"
        manifest_path = output_dir / f"{binary_name}.manifest.json"
        src_path.write_text(c_source, encoding="utf-8")

        proc = subprocess.run(
            [compiler, "-O2", "-Wall", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            return BinaryBuildManifest(
                ok=False,
                binary_path="",
                sha256="",
                compiler=compiler,
                source_path=str(src_path),
                note=f"Compilation failed: {proc.stderr.strip()}",
            )

        digest = hashlib.sha256(bin_path.read_bytes()).hexdigest()
        manifest: dict[str, Any] = {
            "binary_name": binary_name,
            "sha256": digest,
            "compiler": compiler,
            "source_file": src_path.name,
            "obfuscated": False,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self._supervisor.record_audit("native_binary_compiled", {"binary": binary_name, "sha256": digest})
        return BinaryBuildManifest(
            ok=True,
            binary_path=str(bin_path),
            sha256=digest,
            compiler=compiler,
            source_path=str(src_path),
            note="Compiled transparent native binary with SHA-256 manifest.",
        )
