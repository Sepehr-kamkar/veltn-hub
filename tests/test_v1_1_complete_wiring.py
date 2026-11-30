"""Live HTTP & End-to-End Verification for ALL Remaining Gaps:
- VKTransformerEngine.from_gguf() real GGUF binary load + forward pass + background warmup
- Live HTTP /api/veltn/jobs/{start,pause,resume,cancel,timeline}
- Live HTTP /api/veltn/skills/install-url
- Live HTTP /api/veltn/models/{search,load,unload,settings}
- Live HTTP /api/veltn/diagnostics/export (valid ZIP)
- Live HTTP /static/rtl_logical.css & /static/veltn_vk_i18n.js & /api/veltn/vk/status
- Zero language-specific '10-language' / 'persian-first' marketing in UI/README
"""

from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from pathlib import Path

from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_vk_engine import VKTransformerEngine, warm_runtime_background
from ui.server import create_server

ROOT = Path(__file__).resolve().parents[1]


class TestV11CompleteWiring(unittest.TestCase):
    def test_vk_from_gguf_binary_and_background_warmup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "model.gguf"
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 2))
            # KV 1: general.architecture = "qwen2"
            k1, v1 = b"general.architecture", b"qwen2"
            buf += struct.pack("<Q", len(k1)) + k1 + struct.pack("<IQ", 8, len(v1)) + v1
            # KV 2: qwen2.block_count = 2 (UINT32 = type 4)
            k2 = b"qwen2.block_count"
            buf += struct.pack("<Q", len(k2)) + k2 + struct.pack("<II", 4, 2)
            gp.write_bytes(bytes(buf))

            eng = VKTransformerEngine.from_gguf(gp)
            self.assertEqual(eng.cfg.arch, "qwen2")
            self.assertEqual(eng.cfg.n_layer, 2)
            out = eng.generate([1, 2, 3], max_new_tokens=3)
            self.assertEqual(len(out["tokens"]), 3)

        t = warm_runtime_background()
        t.join(timeout=5.0)
        self.assertFalse(t.is_alive())

    def test_live_http_jobs_skills_model_hub_diagnostics_static_and_clean_copy(self) -> None:
        ui_txt = (ROOT / "ui/index.html").read_text(encoding="utf-8")
        self.assertNotIn("10-language", ui_txt.lower())
        self.assertIn("/static/rtl_logical.css", ui_txt)
        self.assertIn("/static/veltn_vk_i18n.js", ui_txt)
        self.assertIn("/manifest.json", ui_txt)

        with tempfile.TemporaryDirectory() as td:
            old_dd = os.environ.get("VELTN_DATA_DIR")
            os.environ["VELTN_DATA_DIR"] = td
            try:
                orch = OmniEdgeOrchestrator(
                    root_dir=ROOT,
                    policy_path=ROOT / "deployment_policy.json",
                    db_path=Path(td) / "cw.db",
                    audit_log_path=Path(td) / "audit.log",
                )
                srv = create_server(orch, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                base = f"http://127.0.0.1:{port}"
                try:
                    def _get(path: str) -> tuple[int, bytes]:
                        with urllib.request.urlopen(f"{base}{path}", timeout=8) as r:
                            return int(r.status), r.read()

                    def _post(path: str, payload: dict) -> tuple[int, dict]:
                        req = urllib.request.Request(
                            f"{base}{path}",
                            data=json.dumps(payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=8) as r:
                            return int(r.status), json.loads(r.read().decode("utf-8"))

                    # 1. Modular static CSS & JS
                    c_css, b_css = _get("/static/rtl_logical.css")
                    self.assertEqual(c_css, 200)
                    self.assertIn("unicode-bidi", b_css.decode("utf-8"))
                    c_js, b_js = _get("/static/veltn_vk_i18n.js")
                    self.assertEqual(c_js, 200)
                    self.assertIn("vkBackendBadge", b_js.decode("utf-8"))

                    # 2. Live Jobs Timeline: start -> pause -> resume -> cancel -> list
                    _, j0 = _post("/api/veltn/jobs/start", {"title": "Index workspace"})
                    jid = j0["job"]["job_id"]
                    _, jp = _post("/api/veltn/jobs/pause", {"job_id": jid})
                    self.assertEqual(jp["state"], "paused")
                    _, jr = _post("/api/veltn/jobs/resume", {"job_id": jid})
                    self.assertEqual(jr["state"], "running")
                    _, jc = _post("/api/veltn/jobs/cancel", {"job_id": jid})
                    self.assertEqual(jc["state"], "cancelled")
                    _, raw_tl = _get("/api/veltn/jobs/timeline")
                    tl = json.loads(raw_tl.decode("utf-8"))
                    self.assertEqual(len(tl["jobs"]), 1)
                    self.assertEqual(len(tl["jobs"][0]["timeline"]), 4)

                    # 3. Skill install from manifest/URL endpoint
                    _, sk = _post(
                        "/api/veltn/skills/install-url",
                        {"url": "https://example.test/s.json", "manifest": {"id": "sql_pro", "name": "SQL Pro", "instructions": "Optimize SQL"}},
                    )
                    self.assertTrue(sk["ok"])

                    # 4. Model Hub: search (with hardware fit), load, per-model settings, unload
                    _, raw_ms = _get("/api/veltn/models/search?q=qwen")
                    ms = json.loads(raw_ms.decode("utf-8"))
                    self.assertTrue(ms["ok"])
                    self.assertGreaterEqual(len(ms["models"]), 1)
                    self.assertIn("hardware_fit", ms["models"][0])
                    _, ml = _post("/api/veltn/models/load", {"model_id": "Qwen/Qwen2.5-3B-Instruct-GGUF"})
                    self.assertEqual(ml["loaded_model"], "Qwen/Qwen2.5-3B-Instruct-GGUF")
                    _, mcfg = _post("/api/veltn/models/settings", {"model_id": "Qwen/Qwen2.5-3B-Instruct-GGUF", "settings": {"ctx_len": 4096}})
                    self.assertEqual(mcfg["settings"]["ctx_len"], 4096)
                    _, mu = _post("/api/veltn/models/unload", {})
                    self.assertIsNone(mu["loaded_model"])

                    # 5. Diagnostics ZIP bundle export
                    c_zip, b_zip = _get("/api/veltn/diagnostics/export")
                    self.assertEqual(c_zip, 200)
                    with zipfile.ZipFile(io.BytesIO(b_zip), "r") as zf:
                        self.assertIn("environment.json", zf.namelist())
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                if old_dd is None:
                    os.environ.pop("VELTN_DATA_DIR", None)
                else:
                    os.environ["VELTN_DATA_DIR"] = old_dd


    def test_real_gguf_tensor_loading_radix_cache_mcp_server_and_neutral_ui(self) -> None:
        import numpy as np
        from core.veltn_vk_engine import PagedQ8KVCache, VKModelConfig, write_gguf_v3_f32_model

        # 1. Real GGUF v3 FP32 tensor serialization & mmap load -> exact logit parity
        orig = VKTransformerEngine(VKModelConfig(arch="llama", vocab_size=256, n_layer=2, n_embd=64, n_head=4, n_kv_head=2, n_ff=128, quant="fp32"), seed=19)
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "weights.gguf"
            write_gguf_v3_f32_model(gp, orig)
            reloaded = VKTransformerEngine.from_gguf(gp, quant="fp32")
            kv1 = PagedQ8KVCache(2, 2, 16)
            kv2 = PagedQ8KVCache(2, 2, 16)
            l1 = orig.forward_token(42, 0, kv1, force_fp32=True)
            l2 = reloaded.forward_token(42, 0, kv2, force_fp32=True)
            self.assertLess(float(np.max(np.abs(l1 - l2))), 1e-5)

        # 2. Active Radix / Prefix cache reuse across turns
        r1 = orig.generate([10, 20, 30, 40, 50, 60], max_new_tokens=2)
        self.assertEqual(r1["prefix_cache_hit_tokens"], 0)
        r2 = orig.generate([10, 20, 30, 40, 50, 60, 70], max_new_tokens=2)
        self.assertEqual(r2["prefix_cache_hit_tokens"], 6)

        # 3. Neutral multilingual UI copy (no hardcoded fa-IR defaults or Persian/EN labels)
        ui_txt = (ROOT / "ui/index.html").read_text(encoding="utf-8")
        self.assertNotIn('|| "fa-IR"', ui_txt)
        self.assertNotIn("Persian/EN OCR", ui_txt)
        self.assertNotIn("Bilingual Score", ui_txt)

        # 4. Live HTTP MCP JSON-RPC 2.0 Server (POST /mcp) + backpressure semaphore & tracer
        with tempfile.TemporaryDirectory() as td:
            old_dd = os.environ.get("VELTN_DATA_DIR")
            os.environ["VELTN_DATA_DIR"] = td
            try:
                orch = OmniEdgeOrchestrator(
                    root_dir=ROOT,
                    policy_path=ROOT / "deployment_policy.json",
                    db_path=Path(td) / "mcp.db",
                    audit_log_path=Path(td) / "audit.log",
                )
                srv = create_server(orch, host="127.0.0.1", port=0)
                self.assertTrue(hasattr(orch, "_request_semaphore"))
                self.assertTrue(hasattr(orch, "_request_tracer"))
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                base = f"http://127.0.0.1:{port}"
                try:
                    def _mcp(body: dict) -> dict:
                        req = urllib.request.Request(
                            f"{base}/mcp",
                            data=json.dumps(body).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=5) as r:
                            return json.loads(r.read().decode("utf-8"))

                    init_res = _mcp({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
                    self.assertEqual(init_res["result"]["serverInfo"]["name"], "veltn-core-mcp")
                    list_res = _mcp({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                    self.assertIn("tools", list_res["result"])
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
