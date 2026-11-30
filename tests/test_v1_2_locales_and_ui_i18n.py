"""Tests for v1.0.2 Section 4: >=95% locale key coverage, zero untranslated English duplicates, and UI i18n audit."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ALLOWED_PROPER_NOUNS = frozenset({
    "Veltn",
    "Chat",
    "Local GGUF",
    "GitHub Hub",
    "P2P Mesh",
    "MCP",
    "A2A",
    "OK",
    "API",
    "URL",
    "JSON",
})


class TestV12LocalesAndUII18nAudit(unittest.TestCase):
    def test_all_locales_have_at_least_95pct_keys_and_no_untranslated_english(self) -> None:
        locales_dir = Path("locales")
        en_strings: dict[str, str] = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))["strings"]
        en_keys = set(en_strings.keys())
        self.assertGreaterEqual(len(en_keys), 60)

        locale_files = sorted(p for p in locales_dir.glob("*.json") if p.name != "en.json")
        self.assertGreaterEqual(len(locale_files), 40)

        for p in locale_files:
            data = json.loads(p.read_text(encoding="utf-8"))
            strings: dict[str, str] = data.get("strings", {})
            present = en_keys & set(strings.keys())
            coverage = len(present) / len(en_keys)
            self.assertGreaterEqual(
                coverage,
                0.95,
                f"Locale {p.stem} coverage {coverage:.1%} < 95% (missing {sorted(en_keys - present)[:5]})",
            )
            identical = [
                k for k in present
                if strings[k].strip() == en_strings[k].strip() and en_strings[k].strip() not in ALLOWED_PROPER_NOUNS
            ]
            self.assertEqual(
                identical,
                [],
                f"Locale {p.stem} has untranslated English keys: {identical[:8]}",
            )

    def test_ui_uses_i18n_keys_and_avoids_hardcoded_vk_badge_label(self) -> None:
        vk_js = Path("ui/static/veltn_vk_i18n.js").read_text(encoding="utf-8")
        self.assertIn("veltnT(", vk_js)
        self.assertNotIn('"Backend: "', vk_js)

        html = Path("ui/index.html").read_text(encoding="utf-8")
        data_i18n_keys = set(re.findall(r'data-i18n="([a-zA-Z0-9_]+)"', html))
        self.assertGreaterEqual(len(data_i18n_keys), 35, "UI controls must bind to data-i18n locale keys")


if __name__ == "__main__":
    unittest.main()
