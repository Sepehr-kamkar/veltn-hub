"""Automated test suite for Veltn Core v18.0.0 Local Knowledge Base (C-SIMD RAG) & Fine-Tuning Dataset Builder."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from core.veltn_engine import HybridSemanticRanker
from core.veltn_knowledge import VeltnKnowledgeBase, export_training_dataset
from core.veltn_native import VeltnNativeCore
from core.veltn_skills import VeltnSkillRegistry
from core.version import VERSION


class TestVeltnKnowledgeAndDatasetV18(unittest.TestCase):
    def test_version_and_c_simd_docx_txt_rag_search(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        core = VeltnNativeCore()
        with tempfile.TemporaryDirectory() as td:
            kb = VeltnKnowledgeBase(Path(td), embed_fn=HybridSemanticRanker._cached_embed)

            # 1. Ingest a Persian/English Markdown note
            r1 = kb.ingest_bytes("company_policy.md", "سیاست بازگشت کالا در شرکت ما تا ۳۰ روز بدون قید و شرط است. Return window is 30 days.".encode("utf-8"))
            self.assertTrue(r1["ok"])

            # 2. Ingest a synthetic valid .docx file (pure-Python XML inside zip)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr(
                    "word/document.xml",
                    '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Veltn Quantum Engine runs on AVX2 and ARM NEON with 322x vector speedup.</w:t></w:r></w:p></w:body></w:document>',
                )
            r2 = kb.ingest_bytes("architecture.docx", buf.getvalue())
            self.assertTrue(r2["ok"])
            self.assertEqual(kb.list_documents()["total_documents"], 2)

            # 3. Search using C-ABI1100 SIMD cosine_batch_normed_buffer
            hits_fa = kb.search("سیاست بازگشت کالا چند روز است", core, top_k=2)
            self.assertTrue(hits_fa)
            self.assertEqual(hits_fa[0]["filename"], "company_policy.md")

            hits_en = kb.search("AVX2 ARM NEON vector speedup", core, top_k=2)
            self.assertTrue(hits_en)
            self.assertEqual(hits_en[0]["filename"], "architecture.docx")

            # 4. Export ChatML JSONL training dataset
            skills = VeltnSkillRegistry(Path(td))
            out_jsonl = Path(td) / "veltn_dataset.jsonl"
            ds = export_training_dataset(kb, skills, out_path=out_jsonl)
            self.assertTrue(ds["ok"])
            self.assertGreaterEqual(ds["sample_count"], 6)
            self.assertTrue(out_jsonl.is_file())
            first_row = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(len(first_row["messages"]), 3)


if __name__ == "__main__":
    unittest.main()
