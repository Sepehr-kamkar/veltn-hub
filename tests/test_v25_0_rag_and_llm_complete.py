"""Veltn Core v25.0.0 — Unit tests for Complete RAG (XLSX/PPTX/HTML, Sentence Chunking, Hybrid RRF Reranker) & Hardware-Tuned LLM."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from core.inference_daemon import LocalInferenceDaemon
from core.veltn_engine import HybridSemanticRanker
from core.veltn_knowledge import VeltnKnowledgeBase, chunk_text, extract_document_text
from core.veltn_native import VeltnNativeCore
from core.version import VERSION


def _make_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>Product</t></si><si><t>Veltn Quantum Pro</t></si><si><t>Revenue</t></si></sst>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c t="s"><v>0</v></c><c t="s"><v>2</v></c></row>'
            '<row r="2"><c t="s"><v>1</v></c><c><v>98500</v></c></row>'
            "</sheetData></worksheet>",
        )
    return buf.getvalue()


def _make_pptx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Veltn Architecture Roadmap 2027</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
        )
    return buf.getvalue()


class TestVeltnCompleteRagAndLlmV25(unittest.TestCase):
    def test_version_and_xlsx_pptx_html_rag_with_reranker(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        native = VeltnNativeCore()

        self.assertIn("Veltn Quantum Pro", extract_document_text("sales.xlsx", _make_xlsx_bytes()))
        self.assertIn("98500", extract_document_text("sales.xlsx", _make_xlsx_bytes()))
        self.assertIn("Veltn Architecture Roadmap 2027", extract_document_text("deck.pptx", _make_pptx_bytes()))
        self.assertEqual(
            extract_document_text("page.html", b"<html><script>bad()</script><body><h1>Hello Veltn</h1></body></html>"),
            "Hello Veltn",
        )

        with tempfile.TemporaryDirectory() as td:
            kb = VeltnKnowledgeBase(Path(td), HybridSemanticRanker._cached_embed)
            r1 = kb.ingest_bytes("sales.xlsx", _make_xlsx_bytes())
            r2 = kb.ingest_bytes("deck.pptx", _make_pptx_bytes())
            self.assertTrue(r1["ok"] and r2["ok"])

            hits = kb.search("Veltn Quantum Pro 98500", native, top_k=2)
            self.assertTrue(hits)
            self.assertEqual(hits[0]["filename"], "sales.xlsx")
            self.assertTrue(hits[0].get("reranked"))

    def test_sentence_aware_chunking_persian_and_english(self) -> None:
        text = "جمله اول درباره سیستم ولن است. جمله دوم درباره دیتابیس برداری است؟ جمله سوم درباره مدل زبانی محلی است!"
        chunks = chunk_text(text, chunk_size=75, overlap=15)
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks:
            self.assertTrue(len(ch) > 0)

    def test_llm_daemon_hardware_tuned_args(self) -> None:
        args = LocalInferenceDaemon.build_server_args(
            server_bin="veltn-engine",
            port=8080,
            model_path="model.gguf",
            context_size=16384,
            gpu_layers=-1,
            threads=6,
        )
        self.assertIn("-ngl", args)
        self.assertIn("99", args)
        self.assertIn("-t", args)
        self.assertIn("6", args)
        self.assertIn("16384", args)
        self.assertIn("--flash-attn", args)


if __name__ == "__main__":
    unittest.main()
