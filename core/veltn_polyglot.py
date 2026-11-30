"""Veltn Core v1.1.0 — Polyglot Software Engineering Engine (24+ Languages, Toolchain Detector & Multi-Language Sandbox Verifier)."""

from __future__ import annotations

import ast
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LanguageSpec:
    id: str
    name: str
    category: str  # "systems" | "web" | "backend" | "mobile" | "data_ai" | "scripting" | "devops"
    aliases: tuple[str, ...]
    ext: str
    frameworks: tuple[str, ...]
    toolchains: tuple[str, ...]
    guidance: str


POLYGLOT_LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec("python", "Python", "data_ai", ("py", "python3", "پایتون"), ".py", ("FastAPI", "Django", "Flask", "PyTorch", "Pandas", "asyncio"), ("python3", "python"), "Use type hints, clean modular functions, stdlib-first patterns, and explicit error handling."),
    LanguageSpec("javascript", "JavaScript", "web", ("js", "node", "nodejs", "جاوااسکریپت", "نود"), ".js", ("Node.js", "React", "Vue", "Express", "Next.js"), ("node",), "Use modern ES2022+ syntax, async/await, strict error handling, and zero-dependency browser/Node APIs when possible."),
    LanguageSpec("typescript", "TypeScript", "web", ("ts", "tsx", "تایپ اسکریپت", "تایپ‌اسکریپت"), ".ts", ("Next.js", "React", "Angular", "NestJS", "Vite"), ("tsc", "node"), "Define strict interfaces/types, avoid `any`, and ensure clean ESM imports/exports."),
    LanguageSpec("c", "C", "systems", ("c", "c99", "c11", "سی"), ".c", ("POSIX", "Win32", "OpenMP", "SIMD/AVX2", "Embedded"), ("gcc", "clang", "cc"), "Write C11-compliant, warning-free (`-Wall -Wextra`) code with explicit memory ownership and bounds checks."),
    LanguageSpec("cpp", "C++", "systems", ("cpp", "c++", "cxx", "سی پلاس پلاس", "سی‌پلاس‌پلاس"), ".cpp", ("STL", "CMake", "Qt", "CUDA", "Unreal"), ("g++", "clang++"), "Use modern C++17/20 RAII, smart pointers, const-correctness, and STL containers."),
    LanguageSpec("csharp", "C#", "backend", ("cs", "csharp", "c#", "dotnet", "سی شارپ", "سی‌شارپ"), ".cs", (".NET 8", "ASP.NET Core", "Unity", "Entity Framework", "MAUI"), ("dotnet",), "Use modern C# 12 records, async/await, dependency injection, and nullable reference safety."),
    LanguageSpec("java", "Java", "backend", ("java", "jvm", "جاوا"), ".java", ("Spring Boot", "Maven", "Gradle", "Android"), ("javac", "java"), "Use modern Java 17/21 records, streams, clean OOP structure, and proper exception handling."),
    LanguageSpec("kotlin", "Kotlin", "mobile", ("kt", "kotlin", "کاتلین"), ".kt", ("Android Jetpack Compose", "Ktor", "Coroutines", "KMP"), ("kotlinc", "gradle"), "Use idiomatic Kotlin null-safety, data classes, coroutines, and concise extension functions."),
    LanguageSpec("go", "Go", "backend", ("go", "golang", "گو", "گولنگ"), ".go", ("net/http", "Gin", "Fiber", "gRPC", "Docker/K8s"), ("go",), "Write idiomatic gofmt-clean Go with explicit error returns, context.Context, and goroutine safety."),
    LanguageSpec("rust", "Rust", "systems", ("rs", "rust", "راست"), ".rs", ("Tokio", "Axum", "Actix", "Serde", "WebAssembly"), ("rustc", "cargo"), "Write safe, ownership-clean Rust using Result/Option, zero-cost abstractions, and minimal unwrap()."),
    LanguageSpec("php", "PHP", "web", ("php", "laravel", "پی اچ پی", "پی‌اچ‌پی", "لاراول"), ".php", ("Laravel", "Symfony", "Composer", "WordPress"), ("php",), "Use PHP 8.2+ strict types (`declare(strict_types=1)`), prepared statements, and PSR-12 style."),
    LanguageSpec("ruby", "Ruby", "backend", ("rb", "ruby", "rails", "روبی"), ".rb", ("Ruby on Rails", "Sinatra", "RSpec"), ("ruby",), "Write idiomatic, readable Ruby with frozen string literals and clean blocks/modules."),
    LanguageSpec("swift", "Swift", "mobile", ("swift", "ios", "سوئیفت"), ".swift", ("SwiftUI", "UIKit", "Combine", "Vapor"), ("swift", "swiftc"), "Use Swift 5.9+ value types, structured concurrency (async/await), and safe optionals."),
    LanguageSpec("dart", "Dart / Flutter", "mobile", ("dart", "flutter", "دارت", "فلاتر"), ".dart", ("Flutter", "Riverpod", "Bloc", "Material 3"), ("dart", "flutter"), "Use sound null-safety, immutable const widgets, and clean state management."),
    LanguageSpec("sql", "SQL", "data_ai", ("sql", "sqlite", "postgres", "postgresql", "mysql", "اس کیو ال", "دیتابیس"), ".sql", ("SQLite", "PostgreSQL", "MySQL", "DuckDB"), ("sqlite3", "psql"), "Use parameterized queries, proper indexes, normalized schemas, and ANSI-compatible SQL."),
    LanguageSpec("html", "HTML / CSS", "web", ("html", "css", "tailwind", "اچ تی ام ال", "سی اس اس", "سایت", "فرانت"), ".html", ("HTML5", "CSS3 Grid/Flex", "Tailwind", "RTL/LTR"), (), "Write semantic HTML5, responsive CSS, accessible ARIA labels, and dir='auto' for Persian/English."),
    LanguageSpec("bash", "Bash / Shell", "scripting", ("bash", "sh", "shell", "zsh", "بش", "لینوکس"), ".sh", ("POSIX sh", "GNU Coreutils", "systemd"), ("bash", "sh"), "Start with `set -euo pipefail`, quote all variable expansions, and avoid fragile parsing."),
    LanguageSpec("powershell", "PowerShell / Batch", "scripting", ("ps1", "powershell", "cmd", "bat", "پاورشل", "ویندوز"), ".ps1", ("Windows Automation", "Active Directory", "WinRM"), ("pwsh", "powershell"), "Use approved Verb-Noun cmdlets, `$ErrorActionPreference = 'Stop'`, and clean parameter blocks."),
    LanguageSpec("r", "R", "data_ai", ("r", "rlang", "rstudio"), ".R", ("tidyverse", "ggplot2", "Shiny", "data.table"), ("Rscript",), "Write vectorized R code with tidyverse pipelines and reproducible seed handling."),
    LanguageSpec("lua", "Lua", "scripting", ("lua", "لوآ"), ".lua", ("Neovim", "Nginx OpenResty", "Roblox/Love2D"), ("lua",), "Use local-scoped variables, clean metatables, and 1-based indexing conventions."),
    LanguageSpec("perl", "Perl", "scripting", ("perl", "pl", "پرل"), ".pl", ("CPAN", "Regex/Text Processing"), ("perl",), "Enable `use strict; use warnings;` and clear lexical scoping."),
    LanguageSpec("scala", "Scala", "backend", ("scala", "اسکالا"), ".scala", ("Apache Spark", "Akka/Pekko", "Play"), ("scala", "scalac"), "Prefer immutable case classes, pattern matching, and functional collections."),
    LanguageSpec("zig", "Zig", "systems", ("zig", "زیگ"), ".zig", ("Systems", "C-Interop", "WebAssembly"), ("zig",), "Use explicit allocators, comptime generics, and errdefer resource cleanup."),
    LanguageSpec("devops", "DevOps (Docker / YAML / CI)", "devops", ("docker", "dockerfile", "yaml", "yml", "kubernetes", "k8s", "terraform", "nginx", "داکر", "دواپس"), ".yaml", ("Docker", "Kubernetes", "GitHub Actions", "Terraform", "Nginx"), ("docker", "git"), "Use multi-stage minimal images, non-root users, pinned versions, and secret-free manifests."),
)

_LANG_BY_KEY: dict[str, LanguageSpec] = {}
for _spec in POLYGLOT_LANGUAGES:
    _LANG_BY_KEY[_spec.id] = _spec
    for _al in _spec.aliases:
        _LANG_BY_KEY[_al.lower()] = _spec

# Unsafe patterns blocked from live execution (syntax check still runs)
_UNSAFE_EXEC_RE = re.compile(
    r"\b(subprocess|shutil\.rmtree|os\.system|os\.remove|os\.unlink|os\.rmdir|socket|urllib|requests|http\.client|"
    r"child_process|fs\.rm|fs\.unlink|rm\s+-rf|curl\b|wget\b|mkfs|dd\s+if=|eval\s*\(|exec\s*\(|open\s*\([^)]*['\"][wa])",
    re.IGNORECASE,
)


def resolve_language(tag: str) -> LanguageSpec | None:
    clean = (tag or "").strip().lower()
    if clean in _LANG_BY_KEY:
        return _LANG_BY_KEY[clean]
    return None


def detect_languages_in_prompt(prompt: str) -> list[LanguageSpec]:
    low = (prompt or "").casefold()
    found: list[LanguageSpec] = []
    seen: set[str] = set()
    for spec in POLYGLOT_LANGUAGES:
        tokens = (spec.id, spec.name.lower(), spec.ext.lstrip(".")) + spec.aliases + tuple(f.lower() for f in spec.frameworks)
        for tok in tokens:
            if len(tok) <= 1:
                if re.search(rf"(?<![a-zA-Z0-9_]){re.escape(tok)}(?![a-zA-Z0-9_])", low):
                    if spec.id not in seen:
                        seen.add(spec.id)
                        found.append(spec)
                    break
            elif tok in low:
                if spec.id not in seen:
                    seen.add(spec.id)
                    found.append(spec)
                break
    return found


def looks_like_coding_request(prompt: str) -> bool:
    low = (prompt or "").casefold()
    if detect_languages_in_prompt(prompt):
        return True
    hints = (
        "code", "script", "program", "function", "class", "api", "bug", "debug", "refactor", "algorithm", "compile",
        "کد", "برنامه", "اسکریپت", "تابع", "دیباگ", "باگ", "الگوریتم", "کامپایل", "اپلیکیشن", "وبسایت", "ربات",
    )
    return any(h in low for h in hints)


class VeltnPolyglotEngine:
    """Universal polyglot coding engine shared by Veltn main agent and all sub-agents."""

    def __init__(self, timeout_sec: float = 10.0) -> None:
        self.timeout_sec = max(1.0, min(30.0, timeout_sec))

    def detect_installed_toolchains(self) -> dict[str, Any]:
        probes = (
            "python3", "python", "node", "npm", "tsc", "gcc", "g++", "clang", "clang++",
            "go", "rustc", "cargo", "javac", "java", "kotlinc", "gradle", "dotnet",
            "php", "ruby", "swift", "swiftc", "dart", "flutter", "bash", "sh",
            "pwsh", "powershell", "Rscript", "lua", "perl", "scala", "scalac", "zig",
            "sqlite3", "psql", "docker", "git",
        )
        installed: dict[str, str] = {}
        for cmd in probes:
            path = shutil.which(cmd)
            if path:
                installed[cmd] = path
        return {
            "installed": installed,
            "installed_count": len(installed),
            "supported_languages": len(POLYGLOT_LANGUAGES),
        }

    def list_capabilities(self) -> dict[str, Any]:
        tc = self.detect_installed_toolchains()
        installed = tc["installed"]
        langs = []
        for spec in POLYGLOT_LANGUAGES:
            available_cmds = [c for c in spec.toolchains if c in installed]
            langs.append({
                "id": spec.id,
                "name": spec.name,
                "category": spec.category,
                "ext": spec.ext,
                "frameworks": list(spec.frameworks),
                "local_runtime_ready": bool(available_cmds) or spec.id in ("sql", "html", "devops"),
                "detected_tools": available_cmds,
            })
        return {
            "total_languages": len(langs),
            "installed_toolchains": sorted(installed.keys()),
            "languages": langs,
        }

    def build_polyglot_system_prompt(self, user_prompt: str, agent_role: str = "veltn_main") -> str:
        detected = detect_languages_in_prompt(user_prompt)
        tc = self.detect_installed_toolchains()["installed"]
        active_tools = ", ".join(sorted(tc.keys())[:14]) or "python3"
        lines = [
            f"POLYGLOT SOFTWARE ENGINEERING MODE (Role: {agent_role}):",
            f"- You are fluent in all {len(POLYGLOT_LANGUAGES)} major programming ecosystems (Python, JS/TS, C/C++, C#, Java, Kotlin, Go, Rust, PHP, Ruby, Swift, Dart/Flutter, SQL, HTML/CSS, Bash, PowerShell, R, Lua, Scala, Zig, Docker/YAML).",
            f"- Local verified toolchains detected on this machine: {active_tools}.",
            "- Always output complete, runnable, production-grade code in properly tagged fenced code blocks (e.g., ```python, ```typescript, ```rust, ```cpp, ```sql). Never use placeholders like `// TODO` or `...`.",
        ]
        for spec in detected[:4]:
            lines.append(f"- [{spec.name}] {spec.guidance} (Ecosystem: {', '.join(spec.frameworks[:4])})")
        return "\n".join(lines)

    @staticmethod
    def extract_code_blocks(text: str) -> list[tuple[str, str]]:
        """Extract all fenced code blocks as (language_tag, code)."""
        matches = re.findall(r"```([a-zA-Z0-9_+#.-]*)\s*\n(.*?)```", text or "", flags=re.DOTALL)
        return [(tag.strip().lower() or "text", body) for tag, body in matches if body.strip()]

    def verify_code(self, language: str, code: str) -> dict[str, Any]:
        """Syntax-check, compile, and safely execute code in an isolated temp directory across languages."""
        stripped = (code or "").strip()
        lang_tag = (language or "").strip().lower()
        spec = resolve_language(lang_tag)
        canonical = spec.id if spec else lang_tag

        if not stripped:
            return {"ok": True, "language": canonical, "method": "empty", "skipped": True, "stdout": "", "stderr": ""}

        # 1. JSON validation
        if canonical == "json":
            try:
                json.loads(stripped)
                return {"ok": True, "language": "json", "method": "json.loads", "skipped": False, "stdout": "Valid JSON", "stderr": ""}
            except Exception as exc:
                return {"ok": False, "language": "json", "method": "json.loads", "skipped": False, "stdout": "", "stderr": str(exc)}

        # 2. SQL validation via in-memory SQLite
        if canonical == "sql":
            if re.search(r"\b(attach\s+database|load_extension)\b", stripped, re.IGNORECASE):
                return {"ok": True, "language": "sql", "method": "static_skip", "skipped": True, "stdout": "", "stderr": "Skipped privileged SQL directive."}
            try:
                conn = sqlite3.connect(":memory:")
                conn.executescript(stripped)
                conn.close()
                return {"ok": True, "language": "sql", "method": "sqlite3_memory", "skipped": False, "stdout": "SQL executed cleanly in-memory", "stderr": ""}
            except Exception as exc:
                # Non-SQLite dialect (e.g. PostgreSQL-specific syntax) still reported transparently
                return {"ok": False, "language": "sql", "method": "sqlite3_memory", "skipped": False, "stdout": "", "stderr": f"SQLError: {exc}"}

        # 3. Python AST + isolated execution
        if canonical == "python":
            try:
                ast.parse(stripped)
            except SyntaxError as exc:
                return {"ok": False, "language": "python", "method": "ast.parse", "skipped": False, "stdout": "", "stderr": f"SyntaxError: {exc}"}
            if _UNSAFE_EXEC_RE.search(stripped):
                return {"ok": True, "language": "python", "method": "ast.parse", "skipped": True, "stdout": "Syntax OK (execution skipped for I/O safety)", "stderr": ""}
            return self._run_cmd([sys.executable, "-I"], stripped, ".py", "python", "python_sandbox")

        # 4. JavaScript via Node.js
        if canonical == "javascript" and shutil.which("node"):
            chk = self._run_cmd(["node", "--check"], stripped, ".js", "javascript", "node_check")
            if not chk["ok"] or _UNSAFE_EXEC_RE.search(stripped):
                return chk
            return self._run_cmd(["node"], stripped, ".js", "javascript", "node_sandbox")

        # 5. C / C++ syntax/compile check via gcc / g++
        if canonical == "c" and (shutil.which("gcc") or shutil.which("clang")):
            cc = shutil.which("gcc") or shutil.which("clang") or "gcc"
            return self._run_cmd([cc, "-fsyntax-only", "-Wall"], stripped, ".c", "c", "c_syntax_check")
        if canonical == "cpp" and (shutil.which("g++") or shutil.which("clang++")):
            cxx = shutil.which("g++") or shutil.which("clang++") or "g++"
            return self._run_cmd([cxx, "-fsyntax-only", "-std=c++17", "-Wall"], stripped, ".cpp", "cpp", "cpp_syntax_check")

        # 6. Bash syntax check (`bash -n`)
        if canonical == "bash" and shutil.which("bash"):
            return self._run_cmd(["bash", "-n"], stripped, ".sh", "bash", "bash_syntax_check")

        # 7. PHP / Ruby / Go / Rust / Java syntax/compile checks when installed
        if canonical == "php" and shutil.which("php"):
            return self._run_cmd(["php", "-l"], stripped, ".php", "php", "php_lint")
        if canonical == "ruby" and shutil.which("ruby"):
            return self._run_cmd(["ruby", "-c"], stripped, ".rb", "ruby", "ruby_check")
        if canonical == "go" and shutil.which("gofmt"):
            return self._run_cmd(["gofmt", "-e"], stripped, ".go", "go", "gofmt_check")
        if canonical == "rust" and shutil.which("rustc"):
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "main.rs"
                src.write_text(stripped, encoding="utf-8")
                return self._exec_proc(["rustc", "--edition=2021", "--emit=metadata", "-o", str(Path(td) / "out.rmeta"), str(src)], td, "rust", "rustc_check")
        if canonical == "java" and shutil.which("javac"):
            m = re.search(r"public\s+class\s+([A-Za-z_][A-Za-z0-9_]*)", stripped)
            cls = m.group(1) if m else "Main"
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / f"{cls}.java"
                src.write_text(stripped, encoding="utf-8")
                return self._exec_proc(["javac", str(src)], td, "java", "javac_check")

        # 8. HTML basic structural sanity
        if canonical == "html":
            opens = len(re.findall(r"<(div|section|main|script|style)\b", stripped, re.IGNORECASE))
            closes = len(re.findall(r"</(div|section|main|script|style)>", stripped, re.IGNORECASE))
            if opens == closes:
                return {"ok": True, "language": "html", "method": "html_tag_balance", "skipped": False, "stdout": "HTML structure balanced", "stderr": ""}
            return {"ok": False, "language": "html", "method": "html_tag_balance", "skipped": False, "stdout": "", "stderr": f"Unbalanced HTML container tags: {opens} opens vs {closes} closes"}

        return {
            "ok": True,
            "language": canonical,
            "method": "static_ready",
            "skipped": True,
            "stdout": f"No local compiler/runtime installed for '{canonical}'; code generated in polyglot mode.",
            "stderr": "",
        }

    def _run_cmd(self, cmd_prefix: list[str], code: str, ext: str, lang: str, method: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / f"snippet{ext}"
            src.write_text(code, encoding="utf-8")
            return self._exec_proc(cmd_prefix + [str(src)], td, lang, method)

    def _exec_proc(self, cmd: list[str], cwd: str, lang: str, method: str) -> dict[str, Any]:
        try:
            proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=self.timeout_sec)
            return {
                "ok": proc.returncode == 0,
                "language": lang,
                "method": method,
                "skipped": False,
                "returncode": proc.returncode,
                "stdout": (proc.stdout or "")[:800],
                "stderr": (proc.stderr or "")[:800],
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "language": lang, "method": method, "skipped": False, "stdout": "", "stderr": f"TimeoutError: exceeded {self.timeout_sec}s"}
        except Exception as exc:
            return {"ok": False, "language": lang, "method": method, "skipped": False, "stdout": "", "stderr": str(exc)}

    def verify_all_blocks(self, markdown_text: str) -> list[dict[str, Any]]:
        blocks = self.extract_code_blocks(markdown_text)
        results: list[dict[str, Any]] = []
        for tag, body in blocks:
            if tag in ("text", "plaintext", "markdown", "md", ""):
                continue
            results.append(self.verify_code(tag, body))
        return results


    def install_runtime(self, lang_id: str) -> dict[str, Any]:
        """Auto-install the local compiler/runtime for `lang_id` using the OS package manager."""
        import platform

        spec = resolve_language(lang_id)
        if spec is None:
            return {"ok": False, "error": f"Unknown language: {lang_id}"}

        # Already installed?
        caps_before = self.list_capabilities()
        entry = next((x for x in caps_before["languages"] if x["id"] == spec.id), None)
        if entry and entry.get("local_runtime_ready"):
            return {"ok": True, "already_installed": True, "language": spec.id, "name": spec.name, "message": f"{spec.name} is already ready.", "capabilities": caps_before}

        os_name = platform.system().lower()
        winget_ids = {
            "python": "Python.Python.3.12",
            "javascript": "OpenJS.NodeJS.LTS",
            "typescript": "OpenJS.NodeJS.LTS",
            "c": "BrechtSanders.WinLibs.POSIX.UCRT",
            "cpp": "BrechtSanders.WinLibs.POSIX.UCRT",
            "csharp": "Microsoft.DotNet.SDK.8",
            "java": "EclipseAdoptium.Temurin.21.JDK",
            "kotlin": "JetBrains.Kotlin.Compiler",
            "go": "GoLang.Go",
            "rust": "Rustlang.Rustup",
            "php": "PHP.PHP",
            "ruby": "RubyInstallerTeam.Ruby.3.3",
            "swift": "Swift.Toolchain",
            "dart": "Google.Flutter",
            "bash": "Git.Git",
            "powershell": "Microsoft.PowerShell",
            "r": "RProject.R",
            "lua": "DEVCOM.Lua",
            "perl": "StrawberryPerl.StrawberryPerl",
            "scala": "VirtusLab.ScalaCLI",
            "zig": "zig.zig",
        }
        brew_pkgs = {
            "javascript": "node", "typescript": "node", "c": "gcc", "cpp": "gcc",
            "csharp": "dotnet", "java": "openjdk", "kotlin": "kotlin", "go": "go",
            "rust": "rust", "php": "php", "ruby": "ruby", "dart": "dart-sdk",
            "powershell": "powershell", "r": "r", "lua": "lua", "perl": "perl",
            "scala": "scala", "zig": "zig",
        }
        apt_pkgs = {
            "javascript": "nodejs", "typescript": "node-typescript", "c": "gcc", "cpp": "g++",
            "java": "default-jdk", "go": "golang-go", "rust": "rustc", "php": "php-cli",
            "ruby": "ruby", "r": "r-base-core", "lua": "lua5.4", "perl": "perl", "scala": "scala",
        }

        cmd: list[str] | None = None
        if os_name == "windows" and shutil.which("winget") and spec.id in winget_ids:
            cmd = [
                "winget", "install", "-e", "--id", winget_ids[spec.id],
                "--silent", "--accept-package-agreements", "--accept-source-agreements",
            ]
        elif os_name == "darwin" and shutil.which("brew") and spec.id in brew_pkgs:
            cmd = ["brew", "install", brew_pkgs[spec.id]]
        elif os_name == "linux" and shutil.which("apt-get") and spec.id in apt_pkgs:
            cmd = ["apt-get", "install", "-y", apt_pkgs[spec.id]]

        if not cmd:
            return {
                "ok": False,
                "language": spec.id,
                "name": spec.name,
                "error": f"No automatic package manager found for {spec.name} on {os_name}.",
                "capabilities": caps_before,
            }

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            # For TypeScript, also install tsc globally if npm is available
            if spec.id == "typescript" and proc.returncode == 0 and shutil.which("npm"):
                subprocess.run(["npm", "install", "-g", "typescript"], capture_output=True, text=True, timeout=180)
            caps_after = self.list_capabilities()
            ok = proc.returncode == 0
            return {
                "ok": ok,
                "language": spec.id,
                "name": spec.name,
                "command": " ".join(cmd),
                "returncode": proc.returncode,
                "message": (
                    f"{spec.name} installed! Restart Veltn if the new PATH is not picked up yet."
                    if ok
                    else f"Install returned exit code {proc.returncode}: {(proc.stderr or proc.stdout or '').strip()[-240:]}"
                ),
                "capabilities": caps_after,
            }
        except Exception as exc:
            return {"ok": False, "language": spec.id, "name": spec.name, "error": str(exc), "capabilities": caps_before}
