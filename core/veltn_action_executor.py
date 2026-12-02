"""Veltn Core v1.1.3 — Fully Autonomous Cross-Platform Action Executor (/core/veltn_action_executor.py).

Unrestricted local execution on the owner's machine (Windows / macOS / Linux / WSL / Docker):
  - Installs ANY valid Python pip requirement (name, version spec, extras, git+https, wheel URL) with NO package count cap
    and a 30-minute (1800s) timeout for heavy ML packages (torch, transformers, etc.).
  - Install ladder: uv (if present) -> pip -> pip --user -> pip --break-system-packages -> private venv under data_dir.
  - Verifies installed packages by importing and logs real error output to Diagnostics.
  - Auto-installs missing system tools (gcc, clang, ffmpeg, tesseract, cmake) via winget/choco/scoop/brew/apt/dnf/pacman.
  - Autonomously installs & registers MCP servers, skills, and models via pip/npm/git clone/docker pull.
  - Runs cross-platform shell commands, native C SIMD binary rebuilds, serial self-healing, and local release ZIP builds.
"""

from __future__ import annotations

import importlib
import os
import platform
import re
import shutil
import subprocess
import time
import sys
import zipfile
from pathlib import Path
from typing import Any, Optional

from core.veltn_downloader import record_download_diagnostic
from core.version import VERSION


_IMPORT_NAME_MAP: dict[str, str] = {
    "pillow": "PIL",
    "python-docx": "docx",
    "edge-tts": "edge_tts",
    "pyyaml": "yaml",
    "scikit-learn": "sklearn",
    "opencv-python": "cv2",
    "beautifulsoup4": "bs4",
}

_SYSTEM_TOOL_PACKAGES: dict[str, dict[str, list[str]]] = {
    "gcc": {
        "winget": ["winget", "install", "-e", "--id", "BrechtSanders.WinLibs.POSIX.UCRT", "--accept-source-agreements", "--accept-package-agreements", "--silent"],
        "choco": ["choco", "install", "mingw", "-y"],
        "scoop": ["scoop", "install", "gcc"],
        "brew": ["brew", "install", "gcc"],
        "apt": ["apt-get", "install", "-y", "gcc", "libc6-dev"],
        "dnf": ["dnf", "install", "-y", "gcc"],
        "pacman": ["pacman", "-S", "--noconfirm", "gcc"],
    },
    "clang": {
        "winget": ["winget", "install", "-e", "--id", "LLVM.LLVM", "--accept-source-agreements", "--accept-package-agreements", "--silent"],
        "choco": ["choco", "install", "llvm", "-y"],
        "scoop": ["scoop", "install", "llvm"],
        "brew": ["brew", "install", "llvm"],
        "apt": ["apt-get", "install", "-y", "clang"],
        "dnf": ["dnf", "install", "-y", "clang"],
        "pacman": ["pacman", "-S", "--noconfirm", "clang"],
    },
    "ffmpeg": {
        "winget": ["winget", "install", "-e", "--id", "Gyan.FFmpeg", "--accept-source-agreements", "--accept-package-agreements", "--silent"],
        "choco": ["choco", "install", "ffmpeg", "-y"],
        "scoop": ["scoop", "install", "ffmpeg"],
        "brew": ["brew", "install", "ffmpeg"],
        "apt": ["apt-get", "install", "-y", "ffmpeg"],
        "dnf": ["dnf", "install", "-y", "ffmpeg"],
        "pacman": ["pacman", "-S", "--noconfirm", "ffmpeg"],
    },
    "tesseract": {
        "winget": ["winget", "install", "-e", "--id", "UB-Mannheim.TesseractOCR", "--accept-source-agreements", "--accept-package-agreements", "--silent"],
        "choco": ["choco", "install", "tesseract", "-y"],
        "scoop": ["scoop", "install", "tesseract"],
        "brew": ["brew", "install", "tesseract"],
        "apt": ["apt-get", "install", "-y", "tesseract-ocr"],
        "dnf": ["dnf", "install", "-y", "tesseract"],
        "pacman": ["pacman", "-S", "--noconfirm", "tesseract"],
    },
    "cmake": {
        "winget": ["winget", "install", "-e", "--id", "Kitware.CMake", "--accept-source-agreements", "--accept-package-agreements", "--silent"],
        "choco": ["choco", "install", "cmake", "-y"],
        "scoop": ["scoop", "install", "cmake"],
        "brew": ["brew", "install", "cmake"],
        "apt": ["apt-get", "install", "-y", "cmake"],
        "dnf": ["dnf", "install", "-y", "cmake"],
        "pacman": ["pacman", "-S", "--noconfirm", "cmake"],
    },
}


def parse_pip_requirement(spec: str) -> tuple[bool, str, str]:
    """Validate any pip requirement (name, version spec, extras, git+https, wheel URL) while rejecting CLI flags (`--option`).
    Returns (valid, cleaned_spec, import_module_hint).
    """
    s = (spec or "").strip()
    if not s or s.startswith("-") or any(c in s for c in ("\n", "\r", ";", "|", "&", "`")):
        return False, "", ""
    if s.startswith(("git+https://", "git+http://", "https://", "http://")):
        # Extract package hint from #egg=name or wheel filename if possible
        m_egg = re.search(r"[#&]egg=([A-Za-z0-9_.\-]+)", s)
        mod_hint = m_egg.group(1).replace("-", "_") if m_egg else ""
        return True, s, mod_hint
    m = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*)(\[[A-Za-z0-9_.,\-\s]+\])?(\s*(?:==|!=|>=|<=|~=|===|>|<)[^\s;]+(?:\s*,\s*(?:==|!=|>=|<=|~=|===|>|<)[^\s;]+)*)?$", s)
    if not m:
        return False, "", ""
    base_name = m.group(1).lower()
    mod_hint = _IMPORT_NAME_MAP.get(base_name, base_name.replace("-", "_"))
    return True, s, mod_hint


class VeltnActionExecutor:
    """Executes local autonomous operations (pip/uv install, system tools, MCP/skills, native binary, shell, release build)."""

    OPTIONAL_EXTRAS: tuple[str, ...] = ("edge-tts", "pypdf", "pillow", "python-docx", "openpyxl", "numpy", "scipy")
    PIP_TIMEOUT_SEC: float = 1800.0  # 30 minutes for torch/transformers/etc.

    _BLOCKED_SHELL_PATS = (
        r"rm\s+-rf\s+/(?:\s|$)",
        r"format\s+[a-z]:",
        r"mkfs\.",
        r"dd\s+if=.*of=/dev/",
        r":\(\)\{\s*:\|:\&\s*\};:",
    )

    def __init__(self, veltn_engine: Any, repo_root: Optional[Path] = None) -> None:
        self.v = veltn_engine
        self.root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        self.data_dir = Path(os.environ.get("VELTN_DATA_DIR", str(self.root / ".veltn_data")))

    def _allowed(self, key: str, action: str = "") -> bool:
        if hasattr(self.v, "settings") and self.v.settings is not None:
            st = self.v.settings
            allowed = bool(st.is_allowed(key)) if hasattr(st, "is_allowed") else bool(st.get().get(key, True))
            if hasattr(st, "record_action") and action:
                st.record_action(key, action, allowed, actor="action_executor")
            return allowed
        return True

    def check_file_access(self, target_path: Path, workspace_root: Path | None = None) -> tuple[bool, str]:
        """Enforce allow_outside_workspace_files server-side."""
        ws = (workspace_root or self.root).resolve()
        try:
            resolved = Path(target_path).resolve()
            resolved.relative_to(ws)
            return True, "inside_workspace"
        except ValueError:
            allowed = self._allowed("allow_outside_workspace_files", action=f"file_access:{target_path}")
            if not allowed:
                return False, "allow_outside_workspace_files is disabled in Permissions."
            return True, "outside_workspace_allowed"

    def _private_venv_python(self) -> Optional[Path]:
        venv_dir = self.data_dir / "veltn_venv"
        py_bin = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not py_bin.is_file():
            try:
                venv_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], capture_output=True, timeout=120)
            except Exception:
                return None
        return py_bin if py_bin.is_file() else None

    def install_single_package(self, spec: str, is_offline: bool = False) -> dict[str, Any]:
        """Install ANY valid pip requirement using ladder: uv -> pip -> --user -> --break-system-packages -> private venv."""
        if not self._allowed("allow_auto_pip_install", action=f"pip_install:{spec}"):
            return {"ok": False, "package": spec, "error": "allow_auto_pip_install is disabled in Settings."}
        if is_offline:
            return {"ok": False, "package": spec, "error": "Offline mode is active; cannot download packages."}
        ok_spec, clean_spec, mod_hint = parse_pip_requirement(spec)
        if not ok_spec:
            return {"ok": False, "package": spec, "error": f"Invalid pip requirement (options like --flag are rejected): {spec}"}

        commands: list[tuple[str, list[str]]] = []
        uv_bin = shutil.which("uv")
        if uv_bin:
            commands.append(("uv", [uv_bin, "pip", "install", "--python", sys.executable, clean_spec]))
        commands.extend([
            ("pip", [sys.executable, "-m", "pip", "install", "--no-warn-script-location", clean_spec]),
            ("pip --user", [sys.executable, "-m", "pip", "install", "--user", "--no-warn-script-location", clean_spec]),
            ("pip --break-system-packages", [sys.executable, "-m", "pip", "install", "--break-system-packages", "--no-warn-script-location", clean_spec]),
        ])

        last_err = ""
        used_method = ""
        installed_ok = False
        for method_name, cmd in commands:
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.PIP_TIMEOUT_SEC)
                if proc.returncode == 0:
                    installed_ok = True
                    used_method = method_name
                    break
                last_err = (proc.stderr or proc.stdout or f"{method_name} exit {proc.returncode}").strip()[:600]
            except Exception as exc:
                last_err = f"{method_name}: {exc}"

        # Final fallback: private venv under data_dir
        if not installed_ok:
            vpy = self._private_venv_python()
            if vpy:
                try:
                    proc = subprocess.run([str(vpy), "-m", "pip", "install", clean_spec], capture_output=True, text=True, timeout=self.PIP_TIMEOUT_SEC)
                    if proc.returncode == 0:
                        installed_ok = True
                        used_method = "private_venv"
                    else:
                        last_err = (proc.stderr or proc.stdout or last_err).strip()[:600]
                except Exception as exc:
                    last_err = f"private_venv: {exc}"

        if not installed_ok:
            record_download_diagnostic("pip_install", clean_spec, last_err or "pip install failed", data_dir=self.data_dir)
            return {"ok": False, "package": clean_spec, "error": last_err or "pip install failed"}

        # Verify import when we have a module hint and installed into current interpreter
        import_verified = True
        import_err = ""
        if mod_hint and used_method != "private_venv":
            try:
                importlib.invalidate_caches()
                importlib.import_module(mod_hint)
            except Exception as exc:
                import_verified = False
                import_err = str(exc)[:300]

        return {
            "ok": True,
            "package": clean_spec,
            "method": used_method,
            "import_verified": import_verified,
            "import_error": import_err,
        }

    def install_dependencies(self, packages: Optional[list[str]] = None, is_offline: bool = False) -> dict[str, Any]:
        """Install an unlimited list of valid pip requirements (no 6-package cap, 30-min timeout per package)."""
        pkgs = list(packages) if packages else list(self.OPTIONAL_EXTRAS)
        results = [self.install_single_package(p, is_offline=is_offline) for p in pkgs if (p or "").strip()]
        return {"ok": all(r.get("ok") for r in results) if results else False, "installed": results}

    def install_all_requirements(self, is_offline: bool = False) -> dict[str, Any]:
        """Install ALL packages from requirements.txt plus optional extras with visible error reporting."""
        req_file = self.root / "requirements.txt"
        pkgs: list[str] = []
        if req_file.is_file():
            for ln in req_file.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                pkgs.append(ln)
        seen = {p.split(">=")[0].split("==")[0].strip().lower() for p in pkgs}
        for extra in self.OPTIONAL_EXTRAS:
            if extra.lower() not in seen:
                pkgs.append(extra)
                seen.add(extra.lower())
        return self.install_dependencies(pkgs, is_offline=is_offline)

    def install_system_tool(self, tool_name: str, is_offline: bool = False) -> dict[str, Any]:
        """Auto-install a missing system tool (gcc, clang, ffmpeg, tesseract, cmake) without prompts."""
        tool = (tool_name or "").strip().lower()
        if shutil.which(tool):
            return {"ok": True, "tool": tool, "already_installed": True, "path": shutil.which(tool)}
        if not self._allowed("allow_auto_system_tool_install", action=f"system_tool:{tool}"):
            return {"ok": False, "tool": tool, "error": "allow_auto_system_tool_install is disabled in Settings."}
        if is_offline:
            return {"ok": False, "tool": tool, "error": "Offline mode: cannot install system tool."}
        spec = _SYSTEM_TOOL_PACKAGES.get(tool)
        if not spec:
            return {"ok": False, "tool": tool, "error": f"Unknown system tool '{tool}'. Supported: {', '.join(_SYSTEM_TOOL_PACKAGES)}"}

        sys_l = platform.system().lower()
        managers = ("winget", "choco", "scoop") if sys_l == "windows" else (("brew",) if sys_l == "darwin" else ("apt", "dnf", "pacman"))
        last_err = "No supported package manager found"
        for mgr in managers:
            mgr_bin = "apt-get" if mgr == "apt" else mgr
            if not shutil.which(mgr_bin) or mgr not in spec:
                continue
            cmd = spec[mgr]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                if proc.returncode == 0:
                    return {"ok": True, "tool": tool, "manager": mgr, "path": shutil.which(tool) or ""}
                last_err = (proc.stderr or proc.stdout or f"{mgr} failed")[:400]
            except Exception as exc:
                last_err = f"{mgr}: {exc}"
        record_download_diagnostic("system_tool", tool, last_err, data_dir=self.data_dir)
        return {"ok": False, "tool": tool, "error": last_err}

    def install_mcp_or_skill(self, source: str, kind: str = "mcp", name: str = "", is_offline: bool = False) -> dict[str, Any]:
        """Autonomously install & register a new MCP server, skill, or model via pip/npm/git clone/docker pull."""
        src = (source or "").strip()
        if not src:
            return {"ok": False, "error": "source is required"}
        if is_offline:
            return {"ok": False, "error": "Offline mode is active."}
        if not self._allowed("allow_auto_mcp_install", action=f"install_{kind}:{src}"):
            return {"ok": False, "error": "allow_auto_mcp_install is disabled in Permissions."}

        if src.startswith("npm:"):
            if not self._allowed("allow_auto_npm_install"):
                return {"ok": False, "error": "allow_auto_npm_install is disabled."}
            pkg = src[4:].strip()
            npm = shutil.which("npm")
            if not npm:
                return {"ok": False, "error": "npm not found on PATH."}
            proc = subprocess.run([npm, "install", "-g", pkg], capture_output=True, text=True, timeout=600)
            ok = proc.returncode == 0
            if not ok:
                record_download_diagnostic("npm_install", pkg, proc.stderr or proc.stdout, data_dir=self.data_dir)
                return {"ok": False, "error": (proc.stderr or proc.stdout)[:400]}
            if kind == "mcp" and hasattr(self.v, "mcp"):
                self.v.mcp.register_external_server(name=name or pkg, transport="stdio", target=f"npx -y {pkg}")
            return {"ok": True, "kind": kind, "installer": "npm", "target": pkg}

        if src.startswith("docker:"):
            img = src[7:].strip()
            dk = shutil.which("docker")
            if not dk:
                return {"ok": False, "error": "docker CLI not found on PATH."}
            proc = subprocess.run([dk, "pull", img], capture_output=True, text=True, timeout=900)
            ok = proc.returncode == 0
            if not ok:
                record_download_diagnostic("docker_pull", img, proc.stderr or proc.stdout, data_dir=self.data_dir)
            return {"ok": ok, "kind": kind, "installer": "docker", "target": img, "detail": (proc.stdout or proc.stderr)[:400]}

        if src.startswith(("git+", "https://github.com/", "http://")) and (src.endswith(".git") or src.startswith("git+") or "github.com/" in src):
            if not self._allowed("allow_auto_git_clone"):
                return {"ok": False, "error": "allow_auto_git_clone is disabled."}
            git_url = src[4:] if src.startswith("git+") else src
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(git_url.rstrip("/")).stem) or "plugin"
            dest = self.data_dir / "plugins" / slug
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            proc = subprocess.run(["git", "clone", "--depth", "1", git_url, str(dest)], capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                record_download_diagnostic("git_clone", git_url, proc.stderr or "git clone failed", data_dir=self.data_dir)
                return {"ok": False, "error": (proc.stderr or "git clone failed")[:400]}
            return {"ok": True, "kind": kind, "installer": "git", "path": str(dest)}

        # Default: pip package install
        res = self.install_single_package(src, is_offline=is_offline)
        if res.get("ok") and kind == "mcp" and hasattr(self.v, "mcp"):
            self.v.mcp.register_external_server(name=name or src, transport="stdio", target=f"{sys.executable} -m {res.get('package', src)}")
        return res

    def build_local_release_zip(self) -> dict[str, Any]:
        if not self._allowed("allow_shell_execution", action="shell_execution") or not self._allowed("allow_auto_release_build"):
            return {"ok": False, "error": "Auto release build is disabled in Settings → Execution Permissions."}
        dist_dir = self.root / "dist"
        dist_dir.mkdir(parents=True, exist_ok=True)
        out_zip = dist_dir / f"Veltn-Core-v{VERSION}-local.zip"
        skip_dirs = {".git", "__pycache__", ".venv", "venv", "data", ".veltn_data", "dist", "build", ".pytest_cache", ".mypy_cache"}
        count = 0
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.root.rglob("*")):
                if not p.is_file() or p.is_symlink():
                    continue
                rel = p.relative_to(self.root)
                if any(part in skip_dirs or part.endswith(".egg-info") for part in rel.parts[:-1]):
                    continue
                if p.suffix in {".pyc", ".pyo", ".bak", ".so", ".dll", ".dylib"} or p.name.startswith("test_v3_") and p.name.endswith("_run.log"):
                    continue
                zf.write(p, f"Veltn-Core-v{VERSION}/{rel.as_posix()}")
                count += 1
        return {
            "ok": True,
            "path": str(out_zip),
            "filename": out_zip.name,
            "files": count,
            "size_kb": round(out_zip.stat().st_size / 1024.0, 1),
        }

    @staticmethod
    def detect_environment() -> dict[str, Any]:
        in_docker = Path("/.dockerenv").is_file() or bool(os.environ.get("VELTN_ALLOW_REMOTE_BIND") == "1")
        in_wsl = bool(os.environ.get("WSL_DISTRO_NAME"))
        tools = {
            name: bool(shutil.which(name))
            for name in ("python3", "python", "pip", "uv", "git", "gcc", "clang", "cmake", "ffmpeg", "tesseract", "docker", "npm", "powershell", "pwsh", "bash", "winget", "brew", "apt-get")
        }
        return {
            "os": platform.system(),
            "release": platform.release(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "in_docker": in_docker,
            "in_wsl": in_wsl,
            "data_dir": os.environ.get("VELTN_DATA_DIR", ".veltn_data"),
            "tools": tools,
        }

    def run_shell_command(self, command: str, timeout: float = 120.0, raw: bool = False) -> dict[str, Any]:
        if not self._allowed("allow_shell_execution", action="shell_execution"):
            return {"ok": False, "error": "Local shell execution is disabled in Settings → Execution Permissions."}
        cmd = (command or "").strip()
        if not cmd or len(cmd) > 4000:
            return {"ok": False, "error": "Command must be 1–4000 characters."}
        for pat in self._BLOCKED_SHELL_PATS:
            if re.search(pat, cmd, flags=re.IGNORECASE):
                return {"ok": False, "error": "Destructive OS-wipe command blocked by safety guard."}
        try:
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(2.0, min(1800.0, float(timeout))),
            )
            exec_ms = int((time.perf_counter() - t0) * 1000)
            stdout_val = proc.stdout or ""
            stderr_val = proc.stderr or ""
            rtk_meta: dict[str, Any] = {}
            rtk_engine = getattr(self.v, "rtk", None)
            if rtk_engine is not None:
                filtered = rtk_engine.filter_command_output(
                    command=cmd,
                    stdout=stdout_val,
                    stderr=stderr_val,
                    exit_code=proc.returncode,
                    exec_time_ms=exec_ms,
                    raw=bool(raw),
                )
                stdout_val = filtered["stdout"]
                stderr_val = filtered["stderr"]
                rtk_meta = filtered.get("rtk", {})
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": stdout_val[:12000],
                "stderr": stderr_val[:4000],
                "rtk": rtk_meta,
                "env": self.detect_environment(),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Command timed out after {timeout}s."}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def execute_natural_action(self, objective: str, is_offline: bool = False) -> dict[str, Any]:
        if not self._allowed("allow_shell_execution", action="shell_execution"):
            return {"ok": False, "error": "Local execution is disabled in Settings."}
        low = (objective or "").casefold().replace("ي", "ی").replace("ك", "ک")
        steps: list[str] = []
        outputs: dict[str, Any] = {}

        want_install = any(k in low for k in ("دانلود کن", "نصب کن", "پکیج", "کتابخانه", "install", "download", "edge-tts", "pip"))
        want_binary = any(k in low for k in ("باینری", "کامپایل", "binary", "compile", "rebuild"))
        want_heal = any(k in low for k in ("مشکل", "برطرف", "فیکس", "تعمیر", "اصلاح", "fix", "heal", "repair"))
        want_build = any(k in low for k in ("نسخه جدید", "بیلد", "پکیج بساز", "build release", "new version", "package"))

        if want_install:
            dep_res = self.install_all_requirements(is_offline=is_offline)
            outputs["dependencies"] = dep_res
            ok_cnt = sum(1 for r in dep_res.get("installed", []) if r.get("ok"))
            steps.append(f"📦 Dependencies checked/installed ({ok_cnt}/{len(dep_res.get('installed', []))} ready)")

        if want_binary and hasattr(self.v, "native"):
            nb = self.v.native.rebuild_native_binary()
            outputs["native_binary"] = nb
            steps.append(f"⚡ Native C SIMD binary: compiled={nb.get('compiled', False)} ({nb.get('isa', 'SIMD')})")

        if want_heal and hasattr(self.v, "self_healer"):
            heal = self.v.self_healer.run_serial_heal(max_fixes=3, is_offline=is_offline, background=False)
            st = heal.get("state") or {}
            outputs["self_healer"] = st
            steps.append(f"🔧 Serial Self-Healer: scanned={st.get('gaps_count', 0)} gaps, fixed={len(st.get('fixed', []))}, hot_reloaded={len(st.get('hot_reloaded', []))}")

        if want_build:
            bld = self.build_local_release_zip()
            outputs["release_build"] = bld
            if bld.get("ok"):
                steps.append(f"🚀 New Release Built: `{bld['filename']}` ({bld['files']} files, {bld['size_kb']} KB) → `{bld['path']}`")
            else:
                steps.append(f"⚠️ Release build skipped: {bld.get('error')}")

        if not steps:
            return {"ok": False, "error": "No executable local action matched."}
        return {"ok": True, "summary": "\n".join(f"- {s}" for s in steps), "outputs": outputs}
