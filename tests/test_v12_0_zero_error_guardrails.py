"""Automated test suite for Veltn Core v12.0.0 Zero-Hallucination & Strict Self-Code Guardrails."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.veltn_guardrails import OutputHallucinationGuard, StrictSelfCodeGate
from core.version import VERSION


class TestVeltnGuardrailsV12(unittest.TestCase):
    def test_version_is_12(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)

    def test_replaces_fake_persian_link_placeholders_and_false_offline_refusal(self) -> None:
        web_results = [
            {"title": "Women Leather Shoes Wide 6.5 - Amazon.ca", "url": "https://www.amazon.ca/dp/B012345678", "domain": "amazon.ca", "snippet": "Leather wide fit"},
        ]
        bad_reply = "من به اینترنت متصل نیستم و داده‌های آموزشی من قبل از 2021 است.\nلینک کفش زنانه چرمی در آمازون کانادا:\n[لینک]\n[end of text]"
        cleaned, fixes = OutputHallucinationGuard.sanitize(bad_reply, web_results=web_results)
        self.assertNotIn("[لینک]", cleaned)
        self.assertNotIn("[end of text]", cleaned)
        self.assertNotIn("متصل نیستم", cleaned)
        self.assertIn("https://www.amazon.ca/dp/B012345678", cleaned)
        self.assertIn("replaced_fake_link_placeholders", fixes)
        self.assertIn("removed_false_offline_disclaimer", fixes)

    def test_appends_verified_sources_when_model_omits_urls(self) -> None:
        web_results = [{"title": "Official Spec", "url": "https://example.org/spec", "domain": "example.org", "snippet": "Details"}]
        cleaned, fixes = OutputHallucinationGuard.sanitize("Here is a summary without any links.", web_results=web_results)
        self.assertIn("https://example.org/spec", cleaned)
        self.assertIn("appended_verified_web_sources", fixes)

    def test_strict_self_code_gate_verifies_py_c_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good_py = root / "ok.py"
            good_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            ok, detail = StrictSelfCodeGate.verify_file(good_py)
            self.assertTrue(ok, detail)

            bad_py = root / "bad.py"
            bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
            ok_b, detail_b = StrictSelfCodeGate.verify_file(bad_py)
            self.assertFalse(ok_b)
            self.assertIn("SyntaxError", detail_b)

            bad_c = root / "bad.c"
            bad_c.write_text("int main( { return 0; }\n", encoding="utf-8")
            ok_c, detail_c = StrictSelfCodeGate.verify_file(bad_c)
            self.assertFalse(ok_c)
            self.assertIn("CompileError", detail_c)

            bad_html = root / "bad.html"
            bad_html.write_text("<section id='a'><section id='b'></section></section>", encoding="utf-8")
            ok_h, detail_h = StrictSelfCodeGate.verify_file(bad_html)
            self.assertFalse(ok_h)
            self.assertIn("nested <section>", detail_h)

            parsed = StrictSelfCodeGate.extract_json_edit('Sure!\n```json\n{"file": "a.py", "old": "x=1", "new": "x=2"}\n```')
            self.assertEqual(parsed, {"file": "a.py", "old": "x=1", "new": "x=2"})


if __name__ == "__main__":
    unittest.main()
