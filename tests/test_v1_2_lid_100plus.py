"""Tests for v1.0.4 Section 1: Honest real-corpus LID evaluation, anti-cheating uniqueness/leakage gates, short-text & mixed-script tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.multilingual.eval_lid_100plus import (
    evaluate_real_records,
    load_real_corpus_jsonl,
    validate_eval_uniqueness,
    write_eval_manifest,
)
from core.multilingual import detect_language, segment_multilingual


class TestV12LID100Plus(unittest.TestCase):
    def test_no_synthetic_prefix_fabricator_remains(self) -> None:
        src = Path("benchmarks/multilingual/eval_lid_100plus.py").read_text(encoding="utf-8")
        self.assertNotIn("build_heldout_50_per_lang", src)
        self.assertNotIn("[2026-Q1]", src)

    def test_offline_missing_corpus_reports_not_evaluated_honestly(self) -> None:
        res = evaluate_real_records([])
        self.assertFalse(res["evaluated"])
        self.assertEqual(res["status"], "not evaluated: no real corpus")
        self.assertIsNone(res["overall_accuracy"])

    def test_uniqueness_gate_fails_below_80pct_and_passes_distinct_corpus(self) -> None:
        # 10 rows with only 2 unique sentences (20% unique) MUST FAIL
        dup_rows = [{"id": str(i), "lang": "en", "text": f"Hello world {i % 2}"} for i in range(10)]
        u_bad = validate_eval_uniqueness(dup_rows, min_unique_ratio=0.80)
        self.assertFalse(u_bad["ok"])
        with self.assertRaises(ValueError):
            evaluate_real_records(dup_rows)

        # Clean distinct held-out sentences (100% unique, zero overlap with core/multilingual.py) MUST PASS
        heldout = [
            {"id": "t1", "lang": "en", "text": "The observatory recorded a faint comet near Jupiter last evening.", "split": "test"},
            {"id": "t2", "lang": "fa", "text": "دانشجویان دانشگاه تهران در نمایشگاه فناوری‌های نوین شرکت کردند.", "split": "test"},
            {"id": "t3", "lang": "ar", "text": "أعلنت المكتبة الوطنية عن افتتاح قاعة جديدة للبحث العلمي والترجمة.", "split": "test"},
            {"id": "t4", "lang": "ur", "text": "لاہور کے باغ میں شام کے وقت ٹھنڈی ہوا چل رہی تھی اور لوگ چہل قدمی کر رہے تھے۔", "split": "test"},
            {"id": "t5", "lang": "id", "text": "Kereta cepat menghubungkan Bandung dengan stasiun utama dalam waktu singkat karena jalur baru sudah dibuka.", "split": "test"},
            {"id": "t6", "lang": "ms", "text": "Pelajar sekolah menengah boleh meminjam buku rujukan daripada perpustakaan negeri di Malaysia setiap minggu.", "split": "test"},
            {"id": "t7", "lang": "hi", "text": "रेलवे स्टेशन के बाहर बारिश के कारण यात्रियों को थोड़ा इंतजार करना पड़ा और फिर बस आ गई।", "split": "test"},
            {"id": "t8", "lang": "mr", "text": "पुण्यात आज संध्याकाळी सांस्कृतिक कार्यक्रम आयोजित करण्यात आला आहे आणि अनेक नागरिक उपस्थित आहेत.", "split": "test"},
            {"id": "t9", "lang": "ne", "text": "काठमाडौं उपत्यकामा बिहानैदेखि बादल लागेको छ र चिसो हावा चलिरहेको छ।", "split": "test"},
            {"id": "t10", "lang": "no", "text": "Toget fra Oslo til Bergen kjører gjennom veldig høye fjell og mange lange tunneler.", "split": "test"},
            {"id": "t11", "lang": "da", "text": "Cykelstierne i København bliver brugt af meget mange mennesker hver eneste morgen.", "split": "test"},
            {"id": "t12", "lang": "sv", "text": "Biblioteket i centrum har öppet varje lördag och erbjuder många böcker för alla åldrar.", "split": "test"},
        ]
        # Verify zero evaluation sentences appear verbatim in core/multilingual.py (no training leakage)
        detector_src = Path("core/multilingual.py").read_text(encoding="utf-8")
        for rec in heldout:
            self.assertNotIn(rec["text"], detector_src, f"Eval sentence leaked into detector source: {rec['id']}")

        with tempfile.TemporaryDirectory() as td:
            jl = Path(td) / "heldout.jsonl"
            jl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in heldout) + "\n", encoding="utf-8")
            loaded = load_real_corpus_jsonl(jl)
            res = evaluate_real_records(loaded)
            self.assertTrue(res["evaluated"])
            self.assertGreaterEqual(res["unique_ratio"], 0.80)
            self.assertGreaterEqual(res["overall_accuracy"], 0.90)
            mf = Path(td) / "manifest.json"
            write_eval_manifest(loaded, mf)
            mdata = json.loads(mf.read_text(encoding="utf-8"))
            self.assertEqual(mdata["total_sentences"], len(heldout))

    def test_short_text_and_mixed_script_code_switching(self) -> None:
        # Short texts (5-20 characters)
        self.assertEqual(detect_language("سلام خوبی؟").code, "fa")
        self.assertEqual(detect_language("مرحبا بك").code, "ar")
        self.assertEqual(detect_language("こんにちは世界").code, "ja")
        self.assertEqual(detect_language("안녕하세요").code, "ko")
        self.assertEqual(detect_language("Привет друг").code, "ru")

        # Mixed-script / code-switching segmentation
        mixed = "Hello friend! سلام دوست من! こんにちは世界!"
        segs = segment_multilingual(mixed)
        codes = [s.language.code for s in segs]
        self.assertIn("en", codes)
        self.assertIn("fa", codes)
        self.assertIn("ja", codes)


if __name__ == "__main__":
    unittest.main()
