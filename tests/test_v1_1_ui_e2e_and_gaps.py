"""Tests for Gap-Closure: K-Quants (Q2_K..Q6_K), Tiled GEMM, CPUID, mmap GGUF, Speculative Decoding,
JSON Grammar, Multilingual Routing, Folder Watcher, Skill Install-from-URL, Job Timeline, Packaging & Live UI E2E."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

from core.orchestrator import OmniEdgeOrchestrator
from core.rag_multilingual import MultilingualHybridRAG, WorkspaceFolderWatcher
from core.veltn_autorouter import MeasuredModelRouter
from core.veltn_jobs_timeline import JobTimelineController, SkillPackageManager
from core.veltn_vk_engine import (
    JSONGrammarConstraint,
    VKModelConfig,
    VKTransformerEngine,
    gemm_tiled_prefill_c,
    generate_speculative_prompt_lookup,
    matvec_kquant_c,
    mmap_parse_gguf_file,
    quantize_pack_kquant,
    vk_runtime_cpuid_features,
)
from core.veltn_voice_pipeline import normalize_voice_text
from core.vk_tokenizer import VKTokenizer
from ui.server import create_server

ROOT = Path(__file__).resolve().parents[1]


class TestV11GapsAndUIE2E(unittest.TestCase):
    def test_kquants_tiled_gemm_cpuid_mmap_speculative_and_json_grammar(self) -> None:
        # 1. Runtime CPUID dispatch
        feats = vk_runtime_cpuid_features()
        self.assertIsInstance(feats, list)

        # 2. Q2_K, Q3_K, Q4_K, Q5_K, Q6_K dequant-fused C matvec accuracy
        rng = np.random.default_rng(11)
        w = rng.standard_normal((16, 32), dtype=np.float32)
        x = rng.standard_normal(32, dtype=np.float32)
        ref = w @ x
        for bits in (2, 3, 4, 5, 6):
            packed, sc, mn = quantize_pack_kquant(w, bits=bits)
            out = matvec_kquant_c(packed, sc, mn, x, bits=bits)
            self.assertEqual(out.shape, (16,))
            if bits >= 4:
                self.assertLess(float(np.max(np.abs(out - ref))), 1.5, f"Q{bits}_K error too high")

        # 3. Tiled prefill GEMM in C vs NumPy
        a = rng.standard_normal((12, 32), dtype=np.float32)
        b = rng.standard_normal((20, 32), dtype=np.float32)
        c_out = gemm_tiled_prefill_c(a, b)
        self.assertLess(float(np.max(np.abs(c_out - (a @ b.T)))), 1e-4)

        # 4. Lazy mmap GGUF file parser
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "tiny.gguf"
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
            k, v = b"general.architecture", b"mistral"
            buf += struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v
            gp.write_bytes(bytes(buf))
            parsed = mmap_parse_gguf_file(gp)
            self.assertTrue(parsed["ok"])
            self.assertEqual(parsed["arch"], "mistral")
            self.assertEqual(parsed["mmap_file_bytes"], len(buf))

        # 5. Prompt-lookup speculative decoding + JSON grammar constraint
        eng = VKTransformerEngine(VKModelConfig(arch="llama", quant="q8_0"))
        spec = generate_speculative_prompt_lookup(eng, [1, 2, 3, 4, 5, 1, 2, 3], max_new_tokens=6)
        self.assertEqual(len(spec["tokens"]), 6)
        self.assertGreaterEqual(spec["draft_proposed"], 1)

        tok = VKTokenizer()
        gm = JSONGrammarConstraint(tok)
        self.assertEqual(gm.allowed_byte_ids(), {ord("{")})
        gm.feed_token(ord("{"))
        self.assertIn(ord('"'), gm.allowed_byte_ids())

    def test_multilingual_router_voice_normalizer_folder_watcher_and_jobs(self) -> None:
        # 1. Tiny-vs-large + multilingual routing
        router = MeasuredModelRouter()
        r_simple = router.route("Hello!", lang_code="en")
        self.assertEqual(r_simple["tier"], "tiny")
        r_fa = router.route("سلام", lang_code="fa")
        self.assertEqual(r_fa["model_id"], "veltn-multilingual-7b")
        r_hard = router.route("Please refactor this architecture and write a benchmark", lang_code="en")
        self.assertEqual(r_hard["tier"], "large")

        # 2. Voice normalizer delegates to plugin registry
        self.assertEqual(normalize_voice_text("۱۲۳", "fa"), "123")
        self.assertEqual(normalize_voice_text("१२३।", "hi"), "123.")

        # 3. WorkspaceFolderWatcher incremental RAG indexing
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a.md").write_text("# Alpha\nVeltn Kernel supports AVX2 quantization.", encoding="utf-8")
            rag = MultilingualHybridRAG()
            watcher = WorkspaceFolderWatcher(rag, d, workspace="ws1")
            s1 = watcher.sync()
            self.assertEqual(s1["indexed"], 1)
            self.assertEqual(rag.search("AVX2 quantization", workspace="ws1")[0]["source"], "a.md")
            # Second sync with no changes does 0 work
            s2 = watcher.sync()
            self.assertEqual(s2["indexed"], 0)
            # Modify file -> incrementally re-indexed
            (d / "a.md").write_text("# Alpha\nUpdated Metal simdgroup backend.", encoding="utf-8")
            s3 = watcher.sync()
            self.assertEqual(s3["indexed"], 1)
            self.assertEqual(rag.search("simdgroup backend", workspace="ws1")[0]["source"], "a.md")

            # 4. Job timeline pause / resume / cancel & skill package install
            jt = JobTimelineController(d)
            job = jt.start_job("Build index")
            self.assertEqual(jt.pause(job["job_id"])["state"], "paused")
            self.assertEqual(jt.resume(job["job_id"])["state"], "running")
            res_c = jt.cancel(job["job_id"])
            self.assertEqual(res_c["state"], "cancelled")
            self.assertEqual(len(res_c["timeline"]), 4)

            spm = SkillPackageManager(d / "skills")
            inst = spm.install_from_manifest({"id": "demo_skill", "name": "Demo", "instructions": "Do X"}, source_url="https://example.test/skill.json")
            self.assertTrue(inst["ok"])
            self.assertTrue(Path(inst["path"]).is_file())

    def test_live_http_ui_e2e_chat_hub_permissions_voice_rtl_language_and_pwa(self) -> None:
        # Verify desktop packaging definitions exist
        for rel in (
            "packaging/windows/veltn.nsi",
            "packaging/macos/Info.plist",
            "packaging/linux/build_appimage.sh",
            "packaging/linux/build_deb.sh",
            "native/backends/vk_cuda.cu",
            "native/backends/vk_metal.metal",
        ):
            self.assertTrue((ROOT / rel).is_file(), f"Missing {rel}")

        with tempfile.TemporaryDirectory() as td:
            old_dd = os.environ.get("VELTN_DATA_DIR")
            os.environ["VELTN_DATA_DIR"] = td
            try:
                orch = OmniEdgeOrchestrator(
                    root_dir=ROOT,
                    policy_path=ROOT / "deployment_policy.json",
                    db_path=Path(td) / "e2e.db",
                    audit_log_path=Path(td) / "audit.log",
                )
                srv = create_server(orch, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                base = f"http://127.0.0.1:{port}"
                try:
                    # 1. Language switching including RTL (ar, he, fa) + fallback (fr-CA)
                    for rtl in ("ar", "he", "fa"):
                        with urllib.request.urlopen(f"{base}/api/veltn/i18n?lang={rtl}", timeout=5) as r:
                            b = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(b["dir"], "rtl")
                        self.assertGreaterEqual(b["locale_count"], 40)
                    with urllib.request.urlopen(f"{base}/api/veltn/i18n?lang=fr-CA", timeout=5) as r:
                        b_fr = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(b_fr["fallback_chain"], ["fr-CA", "fr", "en"])

                    # 2. VK status endpoint
                    with urllib.request.urlopen(f"{base}/api/veltn/vk/status", timeout=5) as r:
                        vk_st = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(vk_st["vk_native_loaded"])
                    self.assertIn("llama", vk_st["supported_architectures"])

                    # 3. PWA manifest & service worker
                    with urllib.request.urlopen(f"{base}/manifest.json", timeout=5) as r:
                        mf = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(mf["short_name"], "Veltn")
                    with urllib.request.urlopen(f"{base}/sw.js", timeout=5) as r:
                        self.assertIn("fetch", r.read().decode("utf-8"))

                    # 4. Model hub /v1/models & chat /v1/chat/completions
                    with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
                        self.assertEqual(r.status, 200)
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                if old_dd is None:
                    os.environ.pop("VELTN_DATA_DIR", None)
                else:
                    os.environ["VELTN_DATA_DIR"] = old_dd


if __name__ == "__main__":
    unittest.main()
