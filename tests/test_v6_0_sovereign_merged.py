"""Automated test suite for Veltn Edge v6.0.0 Sovereign Cross-Platform Merged Engine."""

from __future__ import annotations

import array
import json
import math
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from core.inference_daemon import detect_running_local_server
from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_engine import HybridSemanticRanker, score_answer_quality
from core.veltn_native import (
    PagedKVManager,
    SpeculativeDraftVerifier,
    VeltnNativeCore,
    detect_platform_accel,
)
from core.version import VERSION
from ui.server import create_server


class TestVeltnSovereignMergedV60(unittest.TestCase):
    def test_version_and_abi_600_cross_platform_profile(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        prof = detect_platform_accel()
        self.assertIn(prof.os_name, ("linux", "macos", "windows"))
        self.assertIn(prof.shared_lib_ext, (".so", ".dylib", ".dll"))

        core = VeltnNativeCore()
        self.assertTrue(core.compiled)
        self.assertGreaterEqual(core.abi_version, 600)

    def test_q4_packed_matvec_and_zero_copy_cosine_buffer(self) -> None:
        core = VeltnNativeCore()
        # Pack two 4-bit weights centered at 8: w0=+2 (nibble 10), w1=-1 (nibble 7) => byte = (7<<4)|10 = 0x7A
        packed = bytes([0x7A])
        out = core.matvec_q4(packed, [0.5], [3.0, 2.0], rows=1, cols=2)
        # (2*3.0 + (-1)*2.0) * 0.5 = 2.0
        self.assertAlmostEqual(out[0], 2.0, places=4)

        q = array.array("f", [1.0, 0.0, 0.0, 0.0])
        docs = array.array("f", [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        scores = core.cosine_batch_buffer(q, docs, num_docs=2, dim=4)
        self.assertAlmostEqual(scores[0], 1.0, places=4)
        self.assertAlmostEqual(scores[1], 0.0, places=4)

    def test_paged_kv_manager_cow_and_c_paged_attention_score(self) -> None:
        mgr = PagedKVManager(num_blocks=32, block_tokens=4)
        b1 = mgr.allocate_sequence("seq_a", token_count=8)
        self.assertEqual(len(b1), 2)
        b2 = mgr.fork_sequence("seq_a", "seq_b")
        self.assertEqual(b1, b2)
        self.assertEqual(mgr.stats()["cow_shared_blocks"], 2)

        # Freeing seq_a keeps shared blocks alive for seq_b
        self.assertEqual(mgr.free_sequence("seq_a"), 0)
        self.assertEqual(mgr.free_sequence("seq_b"), 2)
        self.assertEqual(mgr.stats()["used_blocks"], 0)

        # C PagedAttention kernel test: 2 physical blocks, block_size=2, head_dim=2
        core = VeltnNativeCore()
        q = array.array("f", [1.0, 0.0])
        # Block 0: [[1,0],[0,1]], Block 1: [[2,0],[-1,0]]
        pool = array.array("f", [1.0, 0.0, 0.0, 1.0, 2.0, 0.0, -1.0, 0.0])
        scores = core.paged_attention_score(q, pool, block_table=[1, 0], block_size=2, head_dim=2)
        inv_s = 1.0 / math.sqrt(2.0)
        self.assertAlmostEqual(scores[0], 2.0 * inv_s, places=4)
        self.assertAlmostEqual(scores[1], -1.0 * inv_s, places=4)
        self.assertAlmostEqual(scores[2], 1.0 * inv_s, places=4)
        self.assertAlmostEqual(scores[3], 0.0, places=4)

    def test_speculative_verifier_and_quality_scorer(self) -> None:
        spec = SpeculativeDraftVerifier(initial_lookahead=4, min_k=2, max_k=8)
        self.assertEqual(spec.verify_step([10, 20, 30, 40], [10, 20, 30, 40]), 4)
        self.assertEqual(spec.lookahead_k, 5)
        self.assertEqual(spec.verify_step([1, 2, 3, 4], [9, 2, 3, 4]), 0)
        self.assertEqual(spec.lookahead_k, 4)

        good = score_answer_quality("Write Python", "Here is clean code:\n```python\nx = 1 + 2\nprint(x)\n```")
        bad = score_answer_quality("Write Python", "```python\ndef broken(:\n```")
        self.assertTrue(good["python_blocks_valid"])
        self.assertFalse(bad["python_blocks_valid"])
        self.assertGreater(good["score"], bad["score"])

    def test_mlx_lm_optional_discovery_and_v6_status_endpoint(self) -> None:
        def _fake_mlx(url: str, timeout: float = 1.2):
            if ":8095/v1/models" in url:
                return {"data": [{"id": "mlx-community/Qwen2.5-14B-Instruct-4bit"}]}
            return None

        with patch("core.inference_daemon._http_json", side_effect=_fake_mlx):
            found = detect_running_local_server()
            self.assertIsNotNone(found)
            assert found is not None
            self.assertEqual(found.runtime, "mlx_lm")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_p = Path(__file__).resolve().parents[1] / "deployment_policy.json"
            orch = OmniEdgeOrchestrator(root / "ws", policy_p, root / "m.db", root / "a.jsonl")
            srv = create_server(orch, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with urllib.request.urlopen(f"{base}/api/veltn/engine-status", timeout=4) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["version"], VERSION)
                self.assertTrue(st["sovereign_standalone"])
                self.assertGreaterEqual(st["native_core"]["abi_version"], 600)
                self.assertTrue(st["native_core"]["zero_copy_buffers"])
                self.assertIn("paged_kv", st)
                self.assertIn("speculative_verifier", st)
                self.assertIn("platform", st["native_core"])
            finally:
                srv.shutdown()
                srv.server_close()
                orch.close()


if __name__ == "__main__":
    unittest.main()
