"""Veltn Core v26.0.0 — Unit tests for Omni-Modal Studio (Image/Video Gen, OCR, Archive/SQLite/JWT/Base64/Hex Universal Parser & Auto-Learn)."""

from __future__ import annotations

import base64
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path

from core.veltn_autorouter import VeltnAutoRouter
from core.veltn_engine import HybridSemanticRanker
from core.veltn_knowledge import VeltnKnowledgeBase
from core.veltn_omnimodal import VeltnOmniModalEngine
from core.version import VERSION


class TestVeltnOmniModalV26(unittest.TestCase):
    def test_version_and_image_video_generation(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        with tempfile.TemporaryDirectory() as td:
            eng = VeltnOmniModalEngine(Path(td))
            img = eng.generate_image("Futuristic Persian Neon City", width=256, height=160)
            self.assertTrue(img["ok"])
            raw_png = base64.b64decode(img["base64_data"])
            self.assertTrue(raw_png.startswith(b"\x89PNG\r\n\x1a\n"))

            vid = eng.generate_video("Ocean waves sunset", duration_sec=2, width=240, height=160)
            self.assertTrue(vid["ok"])
            self.assertTrue(len(base64.b64decode(vid["base64_data"])) > 100)

    def test_ocr_and_universal_any_format_parser_with_auto_learn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            eng = VeltnOmniModalEngine(d)
            kb = VeltnKnowledgeBase(d, HybridSemanticRanker._cached_embed)

            # 1. SVG Image OCR + Auto-Learn
            svg = b'<svg xmlns="http://www.w3.org/2000/svg"><text>Veltn OCR Invoice #9921</text></svg>'
            img_res = eng.parse_any_file("invoice.svg", svg, auto_learn_kb=kb)
            self.assertTrue(img_res["ok"])
            self.assertIn("9921", img_res["ocr_text"])
            self.assertTrue(img_res["auto_learned_to_vectordb"])

            # 2. ZIP Archive containing Python code
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as zf:
                zf.writestr("app/main.py", "def greet():\n    return 'Hello from ZIP archive!'\n")
            z_res = eng.parse_any_file("bundle.zip", zbuf.getvalue(), auto_learn_kb=kb)
            self.assertTrue(z_res["ok"])
            self.assertEqual(z_res["kind"], "archive")
            self.assertIn("Hello from ZIP archive!", z_res["extracted_text"])

            # 3. SQLite Database schema inspection
            db_file = d / "sample.sqlite"
            conn = sqlite3.connect(str(db_file))
            conn.execute("CREATE TABLE users (id INT, email TEXT)")
            conn.execute("INSERT INTO users VALUES (1, 'ali@veltn.ai')")
            conn.commit()
            conn.close()
            db_res = eng.parse_any_file("sample.sqlite", db_file.read_bytes(), auto_learn_kb=kb)
            self.assertTrue(db_res["ok"])
            self.assertEqual(db_res["kind"], "database")
            self.assertIn("users", db_res["tables"])

            # 4. Encoded JWT & Base64 & Hex files
            hdr = base64.urlsafe_b64encode(json.dumps({"alg": "HS256"}).encode()).decode().rstrip("=")
            pld = base64.urlsafe_b64encode(json.dumps({"sub": "veltn_admin", "role": "master"}).encode()).decode().rstrip("=")
            jwt_res = eng.parse_any_file("token.jwt", f"{hdr}.{pld}.sig123".encode("utf-8"))
            self.assertEqual(jwt_res["kind"], "jwt_decoded")
            self.assertIn("veltn_admin", jwt_res["extracted_text"])

            b64_res = eng.parse_any_file("secret.b64", base64.b64encode(b"Veltn Base64 Payload"))
            self.assertEqual(b64_res["kind"], "base64_decoded")
            self.assertIn("Veltn Base64 Payload", b64_res["extracted_text"])

            hex_res = eng.parse_any_file("dump.hex", b"Veltn Hex Data".hex().encode("ascii"))
            self.assertEqual(hex_res["kind"], "hex_decoded")
            self.assertIn("Veltn Hex Data", hex_res["extracted_text"])

            # Verify Vector DB grew automatically from analyzed files
            self.assertGreaterEqual(kb.list_documents()["total_documents"], 3)

    def test_autorouter_detects_image_and_video_prompts(self) -> None:
        r = VeltnAutoRouter()
        self.assertEqual(r.route("یک عکس از شهر هوشمند بساز").strategy, "image_generation")
        self.assertEqual(r.route("یک ویدیو بساز از طلوع خورشید").strategy, "video_generation")


if __name__ == "__main__":
    unittest.main()
