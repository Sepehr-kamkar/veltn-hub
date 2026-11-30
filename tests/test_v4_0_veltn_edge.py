from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from core.ai_connections import AIConnections, ConnectedProviderPool
from core.backends import LocalQuantizedBackend, ModelResponse
from core.inference_daemon import LocalInferenceDaemon
from core.orchestrator import OmniEdgeOrchestrator
from core.router import RoutingDecision


class TestV40VeltnEdgeUnified(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_root = Path(__file__).resolve().parents[1]
        self.policy_path = self.repo_root / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_daemon_flash_attn_q8_kv_and_speculative_draft_args(self) -> None:
        draft_file = self.root / "qwen_draft_1.5b.gguf"
        draft_file.write_bytes(b"GGUF_DRAFT")
        args = LocalInferenceDaemon.build_server_args(
            server_bin="/opt/llama-server",
            port=8085,
            model_path="/models/qwen14b.gguf",
            context_size=16384,
            gpu_layers=-1,
            kv_slots=4,
            draft_model_path=str(draft_file),
            kv_cache_quant="q8_0",
            flash_attn=True,
        )
        self.assertIn("--flash-attn", args)
        self.assertIn("--cache-type-k", args)
        self.assertIn("q8_0", args)
        self.assertIn("--model-draft", args)
        self.assertIn(str(draft_file), args)

    def test_true_sse_streaming_on_chat_completions(self) -> None:
        class _SSEHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                chunks = [
                    b'data: {"choices":[{"delta":{"content":"Veltn "}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"Edge "}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"v4.0"}}]}\n\n',
                    b'data: [DONE]\n\n',
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(c)
                    self.wfile.flush()

        srv = HTTPServer(("127.0.0.1", 0), _SSEHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            bk = LocalQuantizedBackend(local_url=f"http://127.0.0.1:{port}/v1/chat/completions")
            parts = list(bk.stream_generate("Hello"))
            self.assertEqual(parts, ["Veltn ", "Edge ", "v4.0"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_verify_before_reply_code_self_repair_and_moa_synthesis(self) -> None:
        orch = OmniEdgeOrchestrator(self.root / "ws", self.policy_path, self.root / "m.db", self.root / "a.jsonl")
        try:
            # 1. Broken Python code block triggers 1 silent self-repair pass
            def fake_exec(req, context=""):
                return (
                    RoutingDecision("local_quantized", "veltn-edge", "ok", False),
                    ModelResponse("local_quantized", "veltn-edge", "```python\ndef add(a, b):\n    return a + b\n```", 10, 0.0),
                )

            orch.router.execute = fake_exec  # type: ignore[method-assign]
            bad_answer = "Here is code:\n```python\ndef add(a, b)\n    return a + b\n```"
            fixed, repaired = orch.verify_and_repair_code_answer("Write add", bad_answer, is_offline=True)
            self.assertTrue(repaired)
            self.assertIn("def add(a, b):", fixed)

            # 2. Valid Python code block passes without extra LLM call
            clean, repaired2 = orch.verify_and_repair_code_answer("Write add", fixed, is_offline=True)
            self.assertFalse(repaired2)
            self.assertEqual(clean, fixed)

            # 3. Mixture-of-Agents synthesis combines multiple provider answers
            conns = AIConnections(self.root / "conns")
            pool = ConnectedProviderPool(conns)
            res = pool.run_all(
                owner="admin",
                prompt="Explain caching",
                allowed_domains=orch.policy.allowed_domains,
                local_fn=lambda: {"text": "Caching keeps hot data in fast memory."},
                synthesizer_fn=lambda p: "Unified synthesis: " + p[:40],
            )
            self.assertTrue(res["ok"])
            self.assertIn("Caching keeps hot data", str(res["synthesized_answer"]))
        finally:
            orch.close()
