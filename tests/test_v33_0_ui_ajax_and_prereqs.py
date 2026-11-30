"""Veltn Core v33.0.0 — Automated Audit Tests for Zero-Error AJAX UI, All API Bindings, Dead DOM IDs & Cross-Platform Prerequisites."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from core.version import VERSION


class TestVeltnUIAjaxAndPrereqsV33(unittest.TestCase):
    def test_version_and_zero_dead_dom_ids_or_missing_handlers(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        html = Path("ui/index.html").read_text(encoding="utf-8")
        srv = Path("ui/server.py").read_text(encoding="utf-8")

        # 1. Every onclick handler must exist in <script> or ui/static/*.js
        static_js = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(Path("ui/static").glob("*.js"))
            if p.is_file()
        ) if Path("ui/static").is_dir() else ""
        js_sources = html + "\n" + static_js
        onclicks = set(re.findall(r'onclick="([a-zA-Z0-9_]+)\s*\(', html))
        defined = set(re.findall(r'(?:async\s+)?function\s+([a-zA-Z0-9_]+)\s*\(', js_sources))
        defined |= set(re.findall(r'(?:const|let|var)\s+([a-zA-Z0-9_]+)\s*=\s*(?:async\s*)?\(', js_sources))
        defined |= set(re.findall(r'window\.([a-zA-Z0-9_]+)\s*=', js_sources))
        self.assertEqual(onclicks - defined, set(), f"Missing onclick handlers: {onclicks - defined}")

        # 2. Zero dead getElementById references
        html_ids = set(re.findall(r'\bid="([^"]+)"', html))
        js = "\n".join(re.findall(r"<script[^>]*>([\s\S]*?)</script>", html))
        ref_ids = set(re.findall(r'getElementById\(["\']([^"\']+)["\']\)', js))
        self.assertEqual(ref_ids - html_ids, set(), f"Dead getElementById refs: {ref_ids - html_ids}")

        # 3. Every UI /api/... path must be handled in server.py (exact or prefix)
        html_apis = set(re.findall(r'["\'](/api/[a-zA-Z0-9_/-]+)["\']', html))
        for ep in html_apis:
            if ep.startswith("/api/ai-connections/"):
                self.assertIn('/api/ai-connections/', srv)
            else:
                self.assertIn(ep, srv, f"UI calls missing API route: {ep}")

        # 4. Modern AJAX UX elements present
        self.assertIn('id="veltnAjaxBar"', html)
        self.assertIn('id="veltnToastHost"', html)
        self.assertIn('id="veltnControlStrip"', html)
        self.assertIn('id="themeToggleBtn"', html)

    def test_cross_platform_launchers_utf8_and_requirements(self) -> None:
        cmd = Path("Start_Veltn.cmd").read_text(encoding="utf-8")
        sh = Path("start_veltn.sh").read_text(encoding="utf-8")
        req = Path("requirements.txt").read_text(encoding="utf-8")

        self.assertIn("PYTHONUTF8=1", cmd)
        self.assertIn("ensurepip", cmd)
        self.assertIn("PYTHONUTF8=1", sh)
        self.assertIn("ensurepip", sh)
        self.assertIn("cryptography", req)
        self.assertIn("sympy", req)
        self.assertIn("pypdf", req)


if __name__ == "__main__":
    unittest.main()
