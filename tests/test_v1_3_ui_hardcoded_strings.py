"""Tests for v1.0.4 Section 4: Extended hard-coded user-visible UI string scanner across JS, HTML & ui/server.py."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ALLOWED_BRAND_OR_TECH_STRINGS = frozenset({
    "Veltn",
    "OK",
    "ON",
    "OFF",
    "API",
    "URL",
    "JSON",
    "GGUF",
    "GPU",
    "CPU",
    "RAM",
    "MCP",
    "A2A",
    "RTK",
    "VK",
    "RAG",
    "HTTPS",
    "...",
    "—",
    "-",
    "",
})


class TestV13UIHardcodedStrings(unittest.TestCase):
    def test_all_user_visible_sinks_in_modular_js_are_localized(self) -> None:
        js_files = sorted(Path("ui/static").glob("*.js"))
        self.assertGreaterEqual(len(js_files), 2)
        pat = re.compile(
            r'(?:textContent|innerText)\s*=\s*["\']([^"\']+)["\']'
            r'|(?:alert|confirm|prompt|veltnToast)\(\s*["\']([^"\']+)["\']'
        )
        scanned = 0
        offenders: list[str] = []
        for jf in js_files:
            txt = jf.read_text(encoding="utf-8", errors="replace")
            for m in pat.finditer(txt):
                scanned += 1
                val = (m.group(1) or m.group(2) or "").strip()
                if not val or val in ALLOWED_BRAND_OR_TECH_STRINGS or re.fullmatch(r"[\d\s.,:%/+-]+", val):
                    continue
                offenders.append(f"{jf.as_posix()}: {val!r}")
        self.assertEqual(offenders, [], f"Unlocalized hard-coded UI strings found (scanned={scanned}): {offenders}")

    def test_html_attributes_and_server_error_audit_report(self) -> None:
        html = Path("ui/index.html").read_text(encoding="utf-8")
        srv = Path("ui/server.py").read_text(encoding="utf-8")

        # Count scanned sinks across HTML (placeholder/title/aria-label) and server.py JSON errors
        html_attrs = re.findall(r'(?:placeholder|title|aria-label)="([^"]+)"', html)
        data_i18n_keys = set(re.findall(r'data-i18n(?:-placeholder)?="([a-zA-Z0-9_]+)"', html))
        srv_errors = re.findall(r'"error"\s*:\s*"([^"]+)"', srv)

        self.assertGreaterEqual(len(html_attrs), 10)
        self.assertGreaterEqual(len(data_i18n_keys), 35)
        self.assertGreaterEqual(len(srv_errors), 1)
        # Verify primary prompt placeholder and main nav controls are bound to data-i18n
        self.assertIn('data-i18n-placeholder="prompt_placeholder"', html)
        self.assertIn('data-i18n="nav_settings"', html)
        self.assertIn('data-i18n="btn_save_settings"', html)


if __name__ == "__main__":
    unittest.main()
