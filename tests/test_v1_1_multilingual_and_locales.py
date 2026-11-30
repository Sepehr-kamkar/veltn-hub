"""Tests for Track A: 40+ Data-Driven Locales, 100+ Language Detector, Text Normalizer Plugins, & Spaceless RAG."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.multilingual.run_eval import run_multilingual_eval
from core.multilingual import LANGUAGE_CATALOG, detect_language, segment_multilingual
from core.rag_multilingual import MultilingualHybridRAG, tokenize_multilingual
from core.text_normalizers import list_registered_normalizers, normalize_text
from core.veltn_i18n import (
    SUPPORTED_LANGUAGES,
    detect_browser_language,
    get_i18n_bundle,
    get_locale_metadata,
    get_text,
    get_translations,
    reload_locales,
)

ROOT = Path(__file__).resolve().parents[1]


class TestTrackAMultilingualPlatform(unittest.TestCase):
    def test_forty_plus_data_driven_locales_and_fallback_chains(self) -> None:
        self.assertGreaterEqual(len(SUPPORTED_LANGUAGES), 40)
        # Fallback chain: fr-CA -> fr -> en
        bundle = get_i18n_bundle("fr-CA")
        self.assertEqual(bundle["language"], "fr-CA")
        self.assertEqual(bundle["fallback_chain"], ["fr-CA", "fr", "en"])
        self.assertEqual(bundle["dir"], "ltr")
        # Missing key in fr-CA falls back to fr or en and never breaks UI
        en_keys = set(get_translations("en").keys())
        self.assertEqual(set(bundle["translations"].keys()), en_keys)
        self.assertEqual(get_text("ko", "nonexistent_key_xyz", "fallback_ok"), "fallback_ok")
        # Generic RTL metadata across diverse RTL scripts (Arabic, Hebrew, Pashto, Kurdish, Dhivehi)
        for rtl_code in ("fa", "ar", "ur", "he", "ps", "ku", "dv"):
            self.assertEqual(get_locale_metadata(rtl_code)["dir"], "rtl", f"{rtl_code} must be rtl")
        # Browser Accept-Language auto-detect
        self.assertEqual(detect_browser_language("de-DE,de;q=0.9,en;q=0.8"), "de")
        self.assertEqual(detect_browser_language("fr-CA,fr;q=0.8,en;q=0.5"), "fr-CA")

    def test_adding_new_locale_requires_only_single_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "en.json").write_text(
                json.dumps({"meta": {"code": "en", "name": "English"}, "strings": {"btn_send": "Send", "hello": "Hello"}}),
                encoding="utf-8",
            )
            (d / "eo.json").write_text(
                json.dumps({"meta": {"code": "eo", "name": "Esperanto", "native_name": "Esperanto"}, "strings": {"btn_send": "Sendi"}}),
                encoding="utf-8",
            )
            try:
                langs = reload_locales(d)
                codes = {x["code"] for x in langs}
                self.assertIn("eo", codes)
                tr = get_translations("eo")
                self.assertEqual(tr["btn_send"], "Sendi")
                self.assertEqual(tr["hello"], "Hello")  # fallback to en
            finally:
                reload_locales()

    def test_hundred_plus_language_detector_and_script_family_accuracy(self) -> None:
        self.assertGreaterEqual(len(LANGUAGE_CATALOG), 100)
        res = run_multilingual_eval()
        self.assertGreaterEqual(res["evaluated_languages"], 30)
        self.assertGreaterEqual(res["overall_lid_accuracy_pct"], 92.0)
        for fam, acc in res["family_lid_accuracy_pct"].items():
            self.assertGreaterEqual(acc, 85.0, f"Low LID accuracy for script family {fam}: {acc}%")
        self.assertTrue(res["mixed_segmentation_ok"])
        segs = segment_multilingual("Hello world. مرحبا بالعالم. 你好世界.")
        self.assertEqual([s.language.code for s in segs], ["en", "ar", "zh"])

    def test_text_normalizers_and_spaceless_rag(self) -> None:
        regs = list_registered_normalizers()
        self.assertGreaterEqual(len(regs), 15)
        for code in ("en", "fa", "ar", "es", "fr", "de", "zh", "ja", "ko", "hi", "ru", "tr", "he", "th", "id"):
            self.assertIn(code, regs)
        self.assertEqual(normalize_text("۱۲۳", "fa"), "123")
        self.assertEqual(normalize_text("$42", "en"), "42 dollars")
        self.assertEqual(normalize_text("१२३।", "hi"), "123.")

        # Spaceless script tokenization & hybrid RAG retrieval (zh, ja, th)
        self.assertGreaterEqual(len(tokenize_multilingual("本地推理引擎性能测试", "zh")), 4)
        rag = MultilingualHybridRAG()
        rag.add_document("本地推理引擎支持量化加速和前缀缓存。", source="zh_doc")
        rag.add_document("ローカル推論エンジンは高速に動作します。", source="ja_doc")
        rag.add_document("ระบบประมวลผลภาษาไทยทำงานแบบออฟไลน์", source="th_doc")
        self.assertEqual(rag.search("推理引擎量化", top_k=1)[0]["source"], "zh_doc")
        self.assertEqual(rag.search("ローカル推論", top_k=1)[0]["source"], "ja_doc")
        self.assertEqual(rag.search("ภาษาไทยออฟไลน์", top_k=1)[0]["source"], "th_doc")

    def test_no_language_specific_persian_first_branding_in_readme(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
        self.assertNotIn("persian-first", readme)


if __name__ == "__main__":
    unittest.main()
