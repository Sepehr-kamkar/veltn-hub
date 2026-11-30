"""Tests for Veltn Core v35.0.0 — Unified Cognitive Fusion Engine, Multi-Backend ThinkPRM Merge, Standalone Autonomous Fallback & Clean UI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from core.veltn_engine import VeltnUnifiedEngine
from core.version import VERSION


class TestVeltnV35CognitiveFusion(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        dummy_orch = SimpleNamespace(
            setup_engine=SimpleNamespace(data_dir=root),
            hardware=SimpleNamespace(cpu_cores=8, total_ram_gb=16.0, total_ram_mb=16384, available_ram_mb=12000, cpu_arch='x86_64', accelerators=[], unified_memory=False),
            policy=SimpleNamespace(allow_network=False),
            registry=SimpleNamespace(list_models=lambda: []),
            ai_connections=None,
            storage=None,
        )
        self.engine = VeltnUnifiedEngine(dummy_orch)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_version_and_fusion_wired(self) -> None:
        self.assertEqual(VERSION, "1.1.0")
        self.assertTrue(hasattr(self.engine, "fusion"))
        st = self.engine.status()
        self.assertIn("cognitive_fusion", st)
        self.assertTrue(st["cognitive_fusion"]["active"])

    def test_build_unified_context_fuses_layers(self) -> None:
        self.engine.engram.learn_engram("veltn fusion test", "Veltn merges memory, RAG, and reasoning.")
        self.engine.chronicle.record_observation(
            title="veltn fusion test",
            detail="Chronicle remembers prior Veltn fusion architecture decisions.",
            obs_type="chat",
            workspace_id="default",
            session_id="s1",
        )
        self.engine.neuro_dna.ingest_with_predictive_gate("veltn fusion test uses hyperdimensional sparse recall")
        fused = self.engine.fusion.build_unified_context(
            "veltn fusion test",
            workspace_id="default",
            web_results=[{"title": "Veltn Docs", "url": "https://veltn.com/docs", "snippet": "Official Veltn platform"}],
        )
        ctx = fused["system_context"]
        self.assertIn("You are Veltn, a unified sovereign AI", ctx)
        self.assertIn("ENGRAM O(1) MEMORY", ctx)
        self.assertIn("LIVE WEB RESEARCH", ctx)
        self.assertIn("engram_o1", fused["layers_used"])
        self.assertIn("live_web", fused["layers_used"])

    def test_merge_candidates_selects_higher_prm_verified_answer(self) -> None:
        weak = "idk maybe"
        strong = (
            "1. First, parse the input.\n"
            "2. Next, compute the verified result:\n"
            "```python\ndef add(a, b):\n    return a + b\nassert add(2, 3) == 5\n```\n"
            "3. Therefore, the final answer is 5."
        )
        res = self.engine.fusion.merge_candidates(
            "Write a Python function to add two numbers and verify 2+3=5",
            [
                ("weak_engine", lambda: weak),
                ("strong_engine", lambda: strong),
            ],
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["merged_count"], 2)
        self.assertEqual(res["winner"], "strong_engine")
        self.assertIn("def add(a, b):", res["text"])

    def test_standalone_native_answer_without_llm(self) -> None:
        self.engine.engram.learn_engram("quantum vault key", "Veltn PQC Vault protects keys using ML-KEM-768.")
        fused = self.engine.fusion.build_unified_context("quantum vault key", workspace_id="default")
        ans = self.engine.fusion.standalone_native_answer(
            "quantum vault key",
            fused,
            web_results=[{"title": "NIST PQC", "url": "https://csrc.nist.gov/projects/post-quantum-cryptography", "snippet": "FIPS 203 ML-KEM"}],
        )
        self.assertIn("ML-KEM-768", ans)
        self.assertIn("https://csrc.nist.gov/projects/post-quantum-cryptography", ans)

    def test_ui_hides_raw_provider_model_footer(self) -> None:
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn(">Veltn v1.0<", html)
        self.assertNotIn("${langInfo.code.toUpperCase()} · ${payload.backend", html)
        self.assertIn(".msg-meta { display: none;", html)


    def test_full_repo_visibility_and_self_inspect(self) -> None:
        from engine.source_repair import available_sources, build_repo_manifest, select_sources, stage_edit
        repo_root = Path(__file__).resolve().parents[1]
        idx = available_sources(repo_root)
        # Full visibility across core, engine, ui, scripts, tests, and pyproject.toml
        self.assertGreater(len(idx), 40)
        self.assertIn("core/veltn_fusion.py", idx)
        self.assertIn("ui/server.py", idx)
        self.assertIn("ui/index.html", idx)
        self.assertIn("pyproject.toml", idx)
        manifest = build_repo_manifest(repo_root)
        self.assertIn("VELTN FULL CODEBASE MANIFEST", manifest)
        # Persian self-inspection detection & source selection
        self.assertTrue(self.engine.fusion.looks_like_self_inspect("میدونم کد های همین سیستم را برسی کن"))
        selected = select_sources(repo_root, "کد های همین سیستم را بررسی کن")
        self.assertGreaterEqual(len(selected), 4)
        # Verify stage_edit supports creating a new module safely inside temp repo
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            (tr / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
            name, patch, content = stage_edit(
                tr, {}, '{"file": "core/auto_mod.py", "create": true, "content": "def ping():\\n    return 42\\n"}'
            )
            self.assertEqual(name, "core/auto_mod.py")
            self.assertIn("return 42", content)


    def test_browser_preview_sanitization_and_gzip(self) -> None:
        import gzip
        from core.veltn_browser import VeltnUserBrowser, _decompress_bytes
        raw = b"<html><head><title>Test</title><script>alert(1)</script></head><body><h1>Hello Veltn</h1></body></html>"
        gz = gzip.compress(raw)
        self.assertEqual(_decompress_bytes(gz, "gzip"), raw)
        ok, doc = VeltnUserBrowser.render_safe_preview_html(
            "https://example.com/page",
            fetcher_fn=lambda u: (raw.decode("utf-8"), "https://example.com/final/"),
        )
        self.assertTrue(ok)
        self.assertNotIn("<script>", doc)
        self.assertNotIn("\x01", doc)
        self.assertNotIn("\x08", doc)
        self.assertIn('<base href="https://example.com/final/" target="_blank">', doc)
        self.assertIn("Hello Veltn", doc)
        # Reader View fallback when HTML fetch is empty
        ok2, doc2 = VeltnUserBrowser.render_safe_preview_html(
            "https://example.com/spa",
            fetcher_fn=lambda u: ("", u),
            reader_fn=lambda u: "Extracted article content from Reader View.",
        )
        self.assertTrue(ok2)
        self.assertIn("Veltn Safe Reader Preview", doc2)
        self.assertIn("Extracted article content", doc2)


    def test_truncated_script_clean_html_and_preview_query_parse(self) -> None:
        from core.veltn_web_research import _clean_html
        truncated_yt = "<html><body><h1>YouTube</h1><script>function ytBootstrapConfig(){window.ytplayer={};"
        cleaned = _clean_html(truncated_yt)
        self.assertIn("YouTube", cleaned)
        self.assertNotIn("ytBootstrapConfig", cleaned)
        self.assertNotIn("ytplayer", cleaned)
        # Verify server.py uses parse_qs(parsed.query) instead of undefined qs
        srv_txt = Path("ui/server.py").read_text(encoding="utf-8")
        self.assertNotIn('(qs.get("url")', srv_txt)
        self.assertIn('parse_qs(parsed.query)', srv_txt)


    def test_unified_settings_and_auto_apply_repair(self) -> None:
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn("⚡ Models &amp; AI Connections", html)
        self.assertNotIn('data-stab="connections"', html)
        self.assertIn('id="aiConnectionsCard"', html)
        self.assertIn('id="onlineZeroDownloadCard"', html)
        self.assertNotIn('id="aiKey" type="password"', html)
        self.assertIn("Self-Upgrade Applied to", html)
        from core.veltn_browser import _sanitize_html_for_iframe
        raw = '<html><head><link rel="preload" as="script" href="x.js"></head><body onload=alert(1)><a href="javascript:void(0)">x</a>Hi</body></html>'
        clean = _sanitize_html_for_iframe(raw, "https://veltn.com/")
        self.assertNotIn('rel="preload"', clean)
        self.assertNotIn("onload=", clean)
        self.assertNotIn("javascript:", clean)
        from core.veltn_web_research import _clean_html
        self.assertEqual(_clean_html('Hello world <div class="pix-feature-title font-wei'), "Hello world")


    def test_launcher_version_and_browser_preloader_fix(self) -> None:
        cmd_txt = Path("Start_Veltn.cmd").read_text(encoding="utf-8")
        self.assertIn("v1.1.0", cmd_txt)
        self.assertNotIn("v18.0.0", cmd_txt)
        html = Path("ui/index.html").read_text(encoding="utf-8")
        self.assertIn('sandbox="allow-scripts allow-forms allow-popups allow-popups-to-escape-sandbox"', html)
        from core.veltn_browser import _sanitize_html_for_iframe
        out = _sanitize_html_for_iframe("<html><head></head><body><div class='pix-page-loader'></div>Hi</body></html>", "https://veltn.com/")
        self.assertIn(".pix-page-loader", out)


    def test_fuzzy_line_stage_edit_and_json_validation(self) -> None:
        import json as _json
        from engine.source_repair import stage_edit
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            (tr / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
            (tr / "core").mkdir()
            f = tr / "core" / "sample.py"
            f.write_text("def greet():  \n    return 'hi'\n", encoding="utf-8")
            payload = _json.dumps({"file": "core/sample.py", "old": "def greet():\n    return 'hi'", "new": "def greet():\n    return 'hello'"})
            name, patch, cand = stage_edit(tr, {"core/sample.py": f.read_text(encoding="utf-8")}, payload)
            self.assertEqual(name, "core/sample.py")
            self.assertIn("return 'hello'", cand)
            jf = tr / "core" / "cfg.json"
            jf.write_text('{"ok": true}', encoding="utf-8")
            with self.assertRaises(ValueError):
                stage_edit(tr, {"core/cfg.json": '{"ok": true}'}, _json.dumps({"file": "core/cfg.json", "old": "true", "new": "NOT_JSON"}))

if __name__ == "__main__":
    unittest.main()
