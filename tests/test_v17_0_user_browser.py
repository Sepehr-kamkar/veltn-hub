"""Automated test suite for Veltn Core v17.0.0 User-Controlled Browser Bridge & SSRF Guard."""

from __future__ import annotations

import unittest
from pathlib import Path

from core.veltn_browser import VeltnUserBrowser, is_safe_public_url
from core.version import VERSION


class TestVeltnUserBrowserV17(unittest.TestCase):
    def test_version_and_ssrf_url_guard(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        self.assertTrue(is_safe_public_url("https://example.com/page")[0])
        self.assertFalse(is_safe_public_url("http://127.0.0.1:8787/admin")[0])
        self.assertFalse(is_safe_public_url("http://localhost:8000")[0])
        self.assertFalse(is_safe_public_url("http://169.254.169.254/latest/meta-data/")[0])
        self.assertFalse(is_safe_public_url("http://192.168.1.1/")[0])
        self.assertFalse(is_safe_public_url("file:///etc/passwd")[0])

    def test_read_public_page_and_ui_browser_tab_present(self) -> None:
        res = VeltnUserBrowser.read_public_page(
            "https://example.com/article",
            reader_fn=lambda u: f"Clean article content from {u}",
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["domain"], "example.com")
        self.assertIn("Clean article content", res["excerpt"])

        blocked = VeltnUserBrowser.read_public_page("http://127.0.0.1:8787/")
        self.assertFalse(blocked["ok"])

        ui_html = (Path(__file__).resolve().parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="tab-browser"', ui_html)
        self.assertIn('id="veltnBrowserFrame"', ui_html)


if __name__ == "__main__":
    unittest.main()
