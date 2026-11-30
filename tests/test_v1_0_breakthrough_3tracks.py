"""Tests for Veltn-Core v1.0.0 3-Track Breakthrough Upgrade:
  Track 1: Prefix-Cache-Safe Automatic Context/RAG/Web Compression (C LLMLingua + RTK Dedup)
  Track 2: Two-Stage 1-bit POPCNT -> Exact Float32 Re-Rank + Native C HNSW Graph Search (36 C kernels)
  Track 3: Real Speculative Decoding (--model-draft + --draft-max) in LocalInferenceDaemon & UI
"""
from __future__ import annotations

import array
import tempfile
import unittest
from pathlib import Path

from core.inference_daemon import LocalInferenceDaemon
from core.veltn_context_compressor import VeltnPrefixSafeContextCompressor
from core.veltn_native import VeltnNativeCore
from core.veltn_rtk_compressor import VeltnRTKCompressor
from core.veltn_settings import VeltnGlobalSettings


class TestVeltnBreakthrough3Tracks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native = VeltnNativeCore()
        if cls.native.platform.compiler:
            cls.native.rebuild_native_binary()

    def test_track1_prefix_safe_auto_context_compression_and_sqlite_gain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            settings = VeltnGlobalSettings(data_dir=Path(td))
            rtk = VeltnRTKCompressor(data_dir=Path(td), settings=settings)
            comp = VeltnPrefixSafeContextCompressor(native_core=self.native, rtk_compressor=rtk)

            pinned = "SYSTEM_PROMPT_V1: You are Veltn Sovereign AI. Always answer accurately and concisely.\n\n"
            dynamic = (
                ("This is repetitive low-information filler text from a scraped web page.\n" * 45)
                + "KEY_FACT: core/veltn_core.c exports 36 native SIMD routines with latency=0.07ms.\n"
                + ("Another boilerplate navigation menu cookie banner repeated line.\n" * 30)
            )
            full_ctx = pinned + dynamic
            res = comp.compress_context(full_ctx, target_ratio=0.45, min_chars=500, pinned_prefix_chars=len(pinned) + 10)
            self.assertTrue(res["applied"])
            self.assertTrue(res["prefix_preserved"])
            self.assertTrue(res["compressed"].startswith(pinned))
            self.assertGreater(res["saved_tokens"], 50)
            self.assertGreater(res["savings_pct"], 30.0)
            self.assertIn("KEY_FACT: core/veltn_core.c exports 36", res["compressed"])

            gain = rtk.get_gain_report(days=90)
            self.assertGreaterEqual(gain["total_saved_tokens"], res["saved_tokens"])

    def test_track2_twostage_binary_popcnt_rerank_and_hnsw_graph_search(self) -> None:
        dim = 64
        num_docs = 64
        q_list = [1.0 if i < 32 else -1.0 for i in range(dim)]
        q_f32 = array.array("f", q_list)
        q_bits = self.native.binary_quantize_f32(q_list)

        docs_flat = []
        docs_bits = []
        for d in range(num_docs):
            if d == 42:
                v = [1.0 if i < 32 else -1.0 for i in range(dim)]  # exact match
            elif d == 17:
                v = [0.9 if i < 30 else -0.9 for i in range(dim)]  # close match
            else:
                v = [-1.0 if (i + d) % 2 == 0 else 0.2 for i in range(dim)]
            docs_flat.extend(v)
            docs_bits.extend(self.native.binary_quantize_f32(v))

        d_f32 = array.array("f", docs_flat)
        hits = self.native.twostage_binary_rerank_topk(
            q_f32, q_bits, d_f32, docs_bits, num_docs, dim, len(q_bits), k=2, shortlist_m=16
        )
        self.assertEqual(hits[0][0], 42)
        self.assertEqual(hits[1][0], 17)

        # Native C HNSW CSR graph beam-search finds node 42 from entry node 0
        nb_ids, offsets = [], [0]
        for i in range(num_docs):
            nbs = [(i + 1) % num_docs, (i + 7) % num_docs, (i + 21) % num_docs]
            nb_ids.extend(nbs)
            offsets.append(len(nb_ids))
        hnsw_hits = self.native.hnsw_greedy_search(q_f32, d_f32, num_docs, dim, nb_ids, offsets, entry_node=0, ef_search=32, k=3)
        self.assertEqual(hnsw_hits[0][0], 42)

    def test_track3_real_speculative_decoding_draft_args_and_ui_field(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            draft_file = Path(td) / "qwen-0.5b-draft.gguf"
            draft_file.write_bytes(b"GGUF_FAKE_DRAFT")
            args = LocalInferenceDaemon.build_server_args(
                server_bin="llama-server",
                port=8080,
                model_path="main-14b.gguf",
                context_size=8192,
                gpu_layers=-1,
                draft_model_path=str(draft_file),
                draft_max=6,
            )
            self.assertIn("--model-draft", args)
            self.assertIn(str(draft_file), args)
            self.assertIn("--draft-max", args)
            self.assertEqual(args[args.index("--draft-max") + 1], "6")

        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("tuneDraftModelPath", html)
        self.assertIn("39 native C/ASM routines", html)


if __name__ == "__main__":
    unittest.main()
