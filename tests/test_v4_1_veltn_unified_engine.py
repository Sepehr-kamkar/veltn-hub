from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from core.backends import ModelResponse
from core.orchestrator import OmniEdgeOrchestrator
from core.version import VERSION
from core.router import RoutingDecision
from core.veltn_engine import HybridSemanticRanker
from ui.server import create_server


class TestV41VeltnUnifiedEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_root = Path(__file__).resolve().parents[1]
        self.policy_path = self.repo_root / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_hybrid_semantic_memory_persian_and_english(self) -> None:
        class _Mem:
            def __init__(self, title: str, content: str) -> None:
                self.title = title
                self.content = content

        items = [
            _Mem("Weather note", "Sunny day in Toronto"),
            _Mem("تنظیمات کارت گرافیک", "کارت گرافیک RTX 5070 Ti با ۱۶ گیگابایت حافظه VRAM و کش q8_0"),
            _Mem("Database backup", "Nightly sqlite vacuum and backup"),
        ]
        ranked = HybridSemanticRanker.rank("حافظه VRAM کارت گرافیک و کش", items, limit=2)
        self.assertEqual(ranked[0].title, "تنظیمات کارت گرافیک")

    def test_autonomous_self_upgrade_apply_and_auto_rollback(self) -> None:
        # Build a tiny isolated source tree to test real autonomous self-coding + rollback
        src_root = self.root / "mini_repo"
        (src_root / "core").mkdir(parents=True)
        (src_root / "pyproject.toml").write_text('[project]\nname="mini"\n', encoding="utf-8")
        target_py = src_root / "core" / "sample_mod.py"
        target_py.write_text("def greet():\n    return 'old'\n", encoding="utf-8")

        orch = OmniEdgeOrchestrator(self.root / "ws", self.policy_path, self.root / "m.db", self.root / "a.jsonl")
        try:
            # 1. Valid autonomous edit applies directly without user approval and creates .bak
            def ok_patch(req, context=""):
                payload = json.dumps({"file": "core/sample_mod.py", "old": "return 'old'", "new": "return 'veltn_v41'"})
                return RoutingDecision("local_quantized", "veltn-edge", "ok", False), ModelResponse("local_quantized", "veltn-edge", payload, 10, 0.0)

            orch.router.execute = ok_patch  # type: ignore[method-assign]
            res = orch.veltn.autonomous_self_upgrade("update sample_mod greet", source_root=src_root)
            self.assertTrue(res["ok"])
            self.assertFalse(res["rolled_back"])
            self.assertIn("veltn_v41", target_py.read_text(encoding="utf-8"))
            self.assertTrue((src_root / "core" / "sample_mod.py.bak").exists())

            # 2. Failed verification gate rolls back atomically to previous content
            def bad_verify_patch(req, context=""):
                payload = json.dumps({"file": "core/sample_mod.py", "old": "return 'veltn_v41'", "new": "return 'broken'"})
                return RoutingDecision("local_quantized", "veltn-edge", "ok", False), ModelResponse("local_quantized", "veltn-edge", payload, 10, 0.0)

            orch.router.execute = bad_verify_patch  # type: ignore[method-assign]
            rb = orch.veltn.autonomous_self_upgrade(
                "update sample_mod",
                source_root=src_root,
                verify_fn=lambda _p: (False, "unit_test_failed"),
            )
            self.assertFalse(rb["ok"])
            self.assertTrue(rb["rolled_back"])
            self.assertIn("veltn_v41", target_py.read_text(encoding="utf-8"))
        finally:
            orch.close()

    def test_autonomous_binary_reuse_intent_routing_and_status_endpoint(self) -> None:
        orch = OmniEdgeOrchestrator(self.root / "ws2", self.policy_path, self.root / "m2.db", self.root / "a2.jsonl")
        srv = create_server(orch, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # 1. Autonomous binary check reuses host python3 cleanly
            bin_res = orch.veltn.ensure_binary_or_dependency("binary:python3", probe_kind="binary", is_offline=True)
            self.assertTrue(bin_res["ok"])
            self.assertTrue(bin_res["reused"])

            # 2. Intent routing
            self.assertEqual(orch.veltn.classify_route("کد خودت را ارتقا بده"), "self_code")
            self.assertEqual(orch.veltn.classify_route("سلام"), "fast")
            self.assertEqual(orch.veltn.classify_route("Please refactor and analyze this architecture"), "deep")

            # 3. Unified status endpoint
            with urllib.request.urlopen(f"{base}/api/veltn/engine-status", timeout=4) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(st["engine"], "VeltnUnifiedEngine")
            self.assertEqual(st["version"], VERSION)
            self.assertTrue(st["autonomous_self_coding"])
            self.assertTrue(st["autonomous_binary_download"])
        finally:
            srv.shutdown()
            srv.server_close()
            orch.close()
