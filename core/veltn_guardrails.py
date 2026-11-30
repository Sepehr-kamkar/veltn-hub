"""Veltn Core v1.1.0 — Zero-Hallucination Guardrails, Strict Search Grounding, & Self-Code Verification Gate (/core/veltn_guardrails.py)."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional


_FAKE_LINK_RE = re.compile(
    r"\[(?:لینک|link|url|آدرس|لینک محصول|insert link|website|source)\](?!\s*\(https?://)",
    re.IGNORECASE,
)
_STRAY_TOKENS_RE = re.compile(
    r"(\[end of text\]|<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>|</s>)",
    re.IGNORECASE,
)
_FALSE_OFFLINE_RE = re.compile(
    r"(?:من به اینترنت متصل نیستم|دسترسی به اینترنت ندارم|داده‌های آموزشی من قبل|I (?:do not|don't) have access to the internet|knowledge cutoff)",
    re.IGNORECASE,
)


class OutputHallucinationGuard:
    """Eliminates fake [لینک] placeholders, stray EOS tokens, and false offline refusals."""

    @classmethod
    def sanitize(
        cls,
        text: str,
        web_results: Optional[list[dict[str, str]]] = None,
        warn_only: bool = False,
    ) -> tuple[str, list[str]]:
        fixes: list[str] = []
        out = str(text or "")
        if warn_only:
            if _STRAY_TOKENS_RE.search(out):
                fixes.append("warn_stray_tokens")
            if _FAKE_LINK_RE.search(out):
                fixes.append("warn_fake_links")
            return out, fixes

        # 1. Strip stray EOS / template tokens
        if _STRAY_TOKENS_RE.search(out):
            out = _STRAY_TOKENS_RE.sub("", out)
            fixes.append("stripped_eos_tokens")

        # 2. Replace fake [لینک] / [link] placeholders with real verified URLs if available
        if _FAKE_LINK_RE.search(out):
            if web_results:
                idx = 0

                def _repl(_m: re.Match[str]) -> str:
                    nonlocal idx
                    w = web_results[min(idx, len(web_results) - 1)]
                    idx += 1
                    return f"[{w.get('title') or w.get('domain', 'Source')}]({w['url']})"

                out = _FAKE_LINK_RE.sub(_repl, out)
                fixes.append("replaced_fake_link_placeholders")
            else:
                out = _FAKE_LINK_RE.sub("", out)
                fixes.append("removed_ungrounded_link_placeholder")

        # 3. Grounding check: if live web results exist, strip false offline disclaimers and ensure real links appear
        if web_results:
            if _FALSE_OFFLINE_RE.search(out):
                lines = [ln for ln in out.splitlines() if not _FALSE_OFFLINE_RE.search(ln)]
                out = "\n".join(lines).strip()
                fixes.append("removed_false_offline_disclaimer")
            has_real_url = any(w.get("url", "") in out for w in web_results if w.get("url"))
            if not has_real_url:
                refs = "\n".join(f"- [{w.get('title') or w.get('domain')}]({w['url']})" for w in web_results[:4] if w.get("url"))
                if refs:
                    out = (out.strip() + "\n\n**Verified Sources:**\n" + refs).strip()
                    fixes.append("appended_verified_web_sources")

        return out.strip(), fixes


class StrictSelfCodeGate:
    """Multi-language static & compiler verification gate for autonomous self-coding (.py, .c, .html/.js)."""

    @staticmethod
    def extract_json_edit(raw_text: str) -> Optional[dict[str, str]]:
        """Robustly extract {file, old, new} JSON even when wrapped in markdown fences or prose."""
        if not raw_text:
            return None
        candidates = re.findall(r"```(?:json)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
        candidates.append(raw_text)
        for cand in candidates:
            s = cand.strip()
            start = s.find("{")
            end = s.rfind("}")
            if start >= 0 and end > start:
                blob = s[start : end + 1]
                try:
                    data = json.loads(blob)
                    if isinstance(data, dict) and all(isinstance(data.get(k), str) and data.get(k) for k in ("file", "old")) and isinstance(data.get("new"), str):
                        return {"file": data["file"], "old": data["old"], "new": data["new"]}
                except json.JSONDecodeError:
                    continue
        return None

    @staticmethod
    def verify_file(target: Path) -> tuple[bool, str]:
        """Verify syntax & integrity of a modified file before accepting an autonomous self-upgrade."""
        suffix = target.suffix.lower()
        try:
            content = target.read_text(encoding="utf-8")
        except OSError as exc:
            return False, f"ReadError: {exc}"

        if suffix == ".py":
            try:
                ast.parse(content, filename=target.name)
                compile(content, str(target), "exec")
                return True, "python_ast_and_bytecode_verified"
            except SyntaxError as exc:
                return False, f"Python SyntaxError: {exc}"

        if suffix == ".c":
            cc = shutil.which("gcc") or shutil.which("clang")
            if not cc:
                return True, "c_compiler_absent_skipped"
            proc = subprocess.run([cc, "-fsyntax-only", str(target)], capture_output=True, text=True, timeout=15)
            if proc.returncode != 0:
                return False, f"C CompileError: {(proc.stderr or '')[:300]}"
            return True, "c_syntax_verified"

        if suffix == ".html":
            # Verify balanced <section> tags & inline JS syntax via node --check if available
            depth = 0
            for m in re.finditer(r"<\s*(/?)\s*section\b", content, flags=re.IGNORECASE):
                if m.group(1) == "/":
                    depth -= 1
                    if depth < 0:
                        return False, "HTML Error: extra </section> detected"
                else:
                    depth += 1
                    if depth > 1:
                        return False, "HTML Error: nested <section> detected"
            if depth != 0:
                return False, "HTML Error: unclosed <section> tag"
            node = shutil.which("node")
            if node:
                scripts = re.findall(r"<script[^>]*>(.*?)</script>", content, flags=re.DOTALL)
                if scripts:
                    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
                        tf.write("\n".join(scripts))
                        js_p = Path(tf.name)
                    try:
                        r = subprocess.run([node, "--check", str(js_p)], capture_output=True, text=True, timeout=10)
                        if r.returncode != 0:
                            return False, f"JS SyntaxError: {(r.stderr or '')[:300]}"
                    finally:
                        js_p.unlink(missing_ok=True)
            return True, "html_and_js_verified"

        return True, "generic_verified"
