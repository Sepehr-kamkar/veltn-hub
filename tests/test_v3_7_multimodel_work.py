from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from core.hal import AcceleratorDevice, HardwareProfile
from core.orchestrator import OmniEdgeOrchestrator
from ui.server import create_server


def _start_local_llm_server(model_name: str, reply_prefix: str, delay_sec: float = 0.0) -> tuple[HTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="ignore")
            req = json.loads(raw) if raw else {}
            if delay_sec > 0:
                time.sleep(delay_sec)
            body = json.dumps({
                "model": model_name,
                "response": f"{reply_prefix}: {req.get('prompt', '')[:60]}",
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}/api/generate"


class TestV37MultiModelWork(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_root = Path(__file__).resolve().parents[1]
        self.policy_path = self.repo_root / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_three_source_collaborative_trace_and_pilot_guard(self) -> None:
        orch = OmniEdgeOrchestrator(self.root / "ws", self.policy_path, self.root / "m.db", self.root / "a.jsonl")
        s_plan, url_plan = _start_local_llm_server("qwen2.5:14b-instruct-q4_K_M", "PLAN_OK")
        s_code, url_code = _start_local_llm_server("omniedge-coder-14b-lora", "PATCH_OK")
        s_rev, url_rev = _start_local_llm_server("user-reviewer-7b", "REVIEW_OK")
        try:
            # 1. Pilot guard rejects pilot classifiers from LLM registration
            pilot_file = self.root / "pilot.npz"
            pilot_file.write_bytes(b"NPZ")
            with self.assertRaises(ValueError):
                orch.model_registry.register_model_lab_export(
                    "pilot_local", "base", "rev", "sha", pilot_file, is_pilot=True
                )
            with self.assertRaises(ValueError):
                orch.model_registry.import_user_model("bad_pilot", pilot_file)

            # 2. Register all three sources: catalog (endpoint), model_lab export, user_import GGUF
            cat = orch.model_registry.get_registered("qwen2.5:14b-instruct-q4_K_M")
            assert cat is not None
            cat.endpoint_url = url_plan

            ml_art = self.root / "omniedge_coder_lora.safetensors"
            ml_art.write_bytes(b"LORA_WEIGHTS")
            ml_sha = hashlib.sha256(ml_art.read_bytes()).hexdigest()
            ml_reg = orch.model_registry.register_model_lab_export(
                model_id="omniedge-coder-14b-lora",
                base_model_id="qwen2.5:14b-instruct-q4_K_M",
                base_revision="catalog-pinned",
                artifact_digest=ml_sha,
                artifact_path=ml_art,
                adapter_path=ml_art,
                params_b=14.0,
                is_pilot=False,
                verified=True,
                endpoint_url=url_code,
            )
            self.assertEqual(ml_reg.source, "model_lab")

            imp_gguf = self.root / "reviewer_7b.gguf"
            imp_gguf.write_bytes(b"GGUF_REVIEWER")
            imp_reg = orch.model_registry.import_user_model(
                model_id="user-reviewer-7b",
                artifact_path=imp_gguf,
                params_b=7.0,
                min_ram_mb=5500,
                endpoint_url=url_rev,
            )
            self.assertEqual(imp_reg.source, "user_import")

            # Verify base reuse estimate for adapter sharing base with catalog 14B
            est_reuse = orch.multimodel.estimate_slot(ml_reg, [cat], vram_mb=16384)
            self.assertTrue(est_reuse.reused_base)
            self.assertEqual(est_reuse.weights_mb, 512)

            # 3. Execute Collaborative workflow across all 3 real loopback HTTP inference servers
            rtx_hw = HardwareProfile(
                os_name="windows", arch="amd64", cpu_cores=24, total_ram_mb=49152, available_ram_mb=42000,
                gpu_detected=True,
                accelerators=(AcceleratorDevice(device_id="cuda:0", vendor="nvidia", name="RTX 5070 Ti", backend="cuda", memory_total_mb=16384),),
                recommended_threads=12, recommended_local_ctx=8192,
            )
            res = orch.multimodel.run_collaborative(
                prompt="Fix billing rounding bug",
                role_assignments={
                    "planning": "qwen2.5:14b-instruct-q4_K_M",
                    "coding": "omniedge-coder-14b-lora",
                    "reviewing": "user-reviewer-7b",
                },
                hardware=rtx_hw,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(len(res["trace"]), 3)
            self.assertEqual([t["source"] for t in res["trace"]], ["catalog", "model_lab", "user_import"])
            self.assertIn("PLAN_OK", res["trace"][0]["output"])
            self.assertIn("PATCH_OK", res["trace"][1]["output"])
            self.assertIn("REVIEW_OK", res["trace"][2]["output"])
        finally:
            s_plan.shutdown(); s_plan.server_close()
            s_code.shutdown(); s_code.server_close()
            s_rev.shutdown(); s_rev.server_close()
            orch.close()

    def test_parallel_compare_sequential_constrained_and_step_retry(self) -> None:
        orch = OmniEdgeOrchestrator(self.root / "ws2", self.policy_path, self.root / "m2.db", self.root / "a2.jsonl")
        s1, u1 = _start_local_llm_server("m_a", "ANS_A", delay_sec=0.05)
        s2, u2 = _start_local_llm_server("m_b", "ANS_B", delay_sec=0.05)
        try:
            g1 = self.root / "a.gguf"; g1.write_bytes(b"A")
            g2 = self.root / "b.gguf"; g2.write_bytes(b"B")
            orch.model_registry.import_user_model("m_a", g1, params_b=7.0, min_ram_mb=5000, endpoint_url=u1)
            orch.model_registry.import_user_model("m_b", g2, params_b=7.0, min_ram_mb=5000, endpoint_url=u2)

            rtx_hw = HardwareProfile(
                os_name="windows", arch="amd64", cpu_cores=24, total_ram_mb=49152, available_ram_mb=42000,
                gpu_detected=True,
                accelerators=(AcceleratorDevice(device_id="cuda:0", vendor="nvidia", name="RTX 5070 Ti", backend="cuda", memory_total_mb=16384),),
                recommended_threads=12, recommended_local_ctx=8192,
            )
            # 1. Parallel Compare when both fit budget
            cmp_par = orch.multimodel.run_compare("Compare sorting", ["m_a", "m_b"], synthesis_model_id="m_a", hardware=rtx_hw)
            self.assertTrue(cmp_par["ok"])
            self.assertEqual(cmp_par["execution_mode"], "parallel")
            self.assertEqual(cmp_par["synthesis_model_id"], "m_a")
            t0, t1 = cmp_par["responses"]
            # Overlapping execution check
            self.assertLess(t1["started_at"], t0["finished_at"])

            # 2. Constrained budget forces sequential execution of the exact same models
            cmp_seq = orch.multimodel.run_compare("Compare sorting", ["m_a", "m_b"], hardware=rtx_hw, max_budget_mb_override=7000)
            self.assertTrue(cmp_seq["ok"])
            self.assertEqual(cmp_seq["execution_mode"], "sequential")

            # 3. Insufficient memory fails honestly (no cloud fallback)
            insuff = orch.multimodel.run_compare("Compare sorting", ["m_a", "m_b"], hardware=rtx_hw, max_budget_mb_override=1000)
            self.assertFalse(insuff["ok"])
            self.assertIn("INSUFFICIENT_MEMORY", insuff["error"])

            # 4. Failed reviewer step retries without rerunning completed planner/coder steps
            calls: dict[str, int] = {"m_a": 0, "m_b": 0}
            def flaky_infer(reg, prompt, ctx):
                calls[reg.model_id] += 1
                if reg.model_id == "m_b" and calls["m_b"] == 1:
                    raise RuntimeError("Transient reviewer failure")
                return f"OK_{reg.model_id}_{calls[reg.model_id]}", "test_rt"

            collab = orch.multimodel.run_collaborative(
                "Build feature",
                {"planning": "m_a", "reviewing": "m_b"},
                hardware=rtx_hw,
                infer_fn=flaky_infer,
            )
            self.assertFalse(collab["ok"])
            self.assertEqual(collab["status"], "partial_failure")
            retried = orch.multimodel.retry_step(collab["task_id"], "step_2_reviewing", infer_fn=flaky_infer)
            self.assertTrue(retried["ok"])
            self.assertEqual(calls["m_a"], 1)  # Upstream planner NOT rerun
            self.assertEqual(calls["m_b"], 2)  # Failed reviewer retried once
        finally:
            s1.shutdown(); s1.server_close()
            s2.shutdown(); s2.server_close()
            orch.close()

    def test_veltn_edge_profile_and_connected_pool(self) -> None:
        from core.ai_connections import AIConnections, ConnectedProviderPool
        from core.backends import _llama_answer
        self.assertEqual(_llama_answer("سلام خوبی؟ [end of text]"), "سلام خوبی؟")

        orch = OmniEdgeOrchestrator(self.root / "ws_ve", self.policy_path, self.root / "ve.db", self.root / "ve_a.jsonl")
        try:
            prof = orch.model_lab.create_veltn_edge_profile(registry=orch.model_registry)
            self.assertTrue(prof["ok"])
            self.assertEqual(prof["model_id"], "veltn-edge:latest")
            self.assertTrue(Path(prof["modelfile"]).exists())
            reg = orch.model_registry.get_registered("veltn-edge:latest")
            self.assertIsNotNone(reg)

            conns = AIConnections(self.root / "conns")
            pool = ConnectedProviderPool(conns)
            res = pool.run_all("admin", "Hello", orch.policy.allowed_domains, local_fn=lambda: {"text": "Veltn Edge OK"})
            self.assertTrue(res["ok"])
            self.assertEqual(res["total_providers"], 1)
            self.assertEqual(res["results"][0]["text"], "Veltn Edge OK")
        finally:
            orch.close()
