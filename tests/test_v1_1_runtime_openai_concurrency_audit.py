"""Tests for Tracks C, D & E: Concurrency (Chat+Voice+Agent), OpenAI Audio/JSON/Tools, Auto-Tuner, Observability & Docs."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from benchmarks.agent_rag_eval import run_eval
from core.model_fit import auto_tune_runtime_params
from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_observability import RequestTracer, export_diagnostics_bundle
from ui.server import create_server

ROOT = Path(__file__).resolve().parents[1]


class TestTrackCDERuntimeOpenAIConcurrency(unittest.TestCase):
    def test_hardware_auto_tuner_returns_valid_knobs(self) -> None:
        cfg = auto_tune_runtime_params(model_size_gb=4.5)
        for key in ("gpu_layers", "ctx_len", "threads", "batch_size", "ubatch_size", "flash_attention", "mlock", "kv_quant", "parallel_slots"):
            self.assertIn(key, cfg)
        self.assertGreaterEqual(cfg["threads"], 1)
        self.assertGreaterEqual(cfg["ctx_len"], 2048)

    def test_openai_audio_json_tools_and_concurrent_non_blocking_requests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old_dd = os.environ.get("VELTN_DATA_DIR")
            os.environ["VELTN_DATA_DIR"] = td
            try:
                orch = OmniEdgeOrchestrator(
                    root_dir=ROOT,
                    policy_path=ROOT / "deployment_policy.json",
                    db_path=Path(td) / "t.db",
                    audit_log_path=Path(td) / "audit.log",
                )
                srv = create_server(orch, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                base = f"http://127.0.0.1:{port}"
                try:
                    def _post_json(path: str, body: dict) -> tuple[int, bytes, dict]:
                        req = urllib.request.Request(
                            f"{base}{path}",
                            data=json.dumps(body).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=10) as r:
                            return int(r.status), r.read(), dict(r.headers.items())

                    # 1. /v1/audio/speech (returns valid WAV + auto-selected voice header)
                    code, wav, hdrs = _post_json("/v1/audio/speech", {"input": "Bonjour le monde"})
                    self.assertEqual(code, 200)
                    self.assertEqual(wav[:4], b"RIFF")
                    self.assertEqual(hdrs.get("X-Veltn-Language"), "fr")

                    # 2. /v1/audio/transcriptions
                    code, raw, _ = _post_json(
                        "/v1/audio/transcriptions",
                        {"audio_base64": base64.b64encode(wav).decode("ascii"), "prompt": "Hello Veltn"},
                    )
                    self.assertEqual(code, 200)
                    tr = json.loads(raw.decode("utf-8"))
                    self.assertEqual(tr["text"], "Hello Veltn")

                    # 3. /v1/chat/completions with response_format=json_object
                    code, raw, _ = _post_json(
                        "/v1/chat/completions",
                        {
                            "model": "veltn-default",
                            "messages": [{"role": "user", "content": "Say hello"}],
                            "response_format": {"type": "json_object"},
                        },
                    )
                    self.assertEqual(code, 200)
                    chat_res = json.loads(raw.decode("utf-8"))
                    parsed_content = json.loads(chat_res["choices"][0]["message"]["content"])
                    self.assertIsInstance(parsed_content, dict)

                    # 4. Concurrent chat + voice + status/agent requests do NOT block each other
                    def _worker(idx: int) -> float:
                        t0 = time.perf_counter()
                        if idx % 3 == 0:
                            with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
                                r.read()
                        elif idx % 3 == 1:
                            _post_json("/v1/audio/speech", {"input": "Hello concurrent voice"})
                        else:
                            _post_json(
                                "/v1/chat/completions",
                                {"model": "veltn-default", "messages": [{"role": "user", "content": f"ping {idx}"}]},
                            )
                        return (time.perf_counter() - t0) * 1000.0

                    t_all = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as ex:
                        lats = list(ex.map(_worker, range(12)))
                    total_ms = (time.perf_counter() - t_all) * 1000.0
                    self.assertLess(total_ms, 5000.0, f"Concurrent requests stalled: {total_ms}ms")
                    self.assertLess(max(lats), 2000.0)
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                if old_dd is None:
                    os.environ.pop("VELTN_DATA_DIR", None)
                else:
                    os.environ["VELTN_DATA_DIR"] = old_dd

    def test_observability_tracer_diagnostics_bundle_and_eval_docs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tracer = RequestTracer(d)
            tracer.record("/v1/chat/completions", "POST", 200, 12.4, model="vk")
            self.assertEqual(len(tracer.recent(5)), 1)
            z = export_diagnostics_bundle(d, d / "diag.zip")
            self.assertTrue(z.is_file())

        ev = run_eval()
        self.assertGreaterEqual(ev["total"], 20)
        self.assertGreaterEqual(ev["pass_rate_pct"], 95.0)
        for doc in (
            "docs/PERF_REPORT.md",
            "docs/LANG_DETECTOR_REPORT.md",
            "docs/MULTILINGUAL_EVAL.md",
            "docs/VK_PARITY_REPORT.md",
            "docs/MODULE_AUDIT.md",
        ):
            self.assertTrue((ROOT / doc).is_file(), f"Missing required report: {doc}")


if __name__ == "__main__":
    unittest.main()
