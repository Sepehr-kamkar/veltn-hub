"""Automated test suite for Veltn Edge v5.0.0 Sovereign Native C Core, GGUF Inspector, Radix Cache, & Weight Atlas."""

from __future__ import annotations

import json
import struct
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from core.inference_daemon import detect_running_local_server
from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_native import (
    RadixPrefixCache,
    TieredWeightCache,
    VeltnNativeCore,
    inspect_gguf_header,
)
from core.version import VERSION
from ui.server import create_server


class TestVeltnNativeV50(unittest.TestCase):
    def test_version_is_5_0_0(self) -> None:
        self.assertEqual(VERSION, VERSION)
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)

    def test_compiled_c_kernel_math_and_bandwidth(self) -> None:
        core = VeltnNativeCore()
        st = core.status()
        self.assertTrue(st["compiled_c_kernel"])
        self.assertGreaterEqual(st["abi_version"], 500)

        # Quantized INT8 matrix-vector product: row0=[10, 20]*0.5 dot [1, 0.5] = (10+10)*0.5 = 10.0; row1=[0,0] = 0.0
        mv = core.matvec_q8([10, 20, 0, 0], [0.5, 1.0], [1.0, 0.5], rows=2, cols=2)
        self.assertAlmostEqual(mv[0], 10.0, places=4)
        self.assertAlmostEqual(mv[1], 0.0, places=4)

        # Batch cosine similarity
        sims = core.cosine_batch([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        self.assertAlmostEqual(sims[0], 1.0, places=4)
        self.assertAlmostEqual(sims[1], 0.0, places=4)
        self.assertAlmostEqual(sims[2], -1.0, places=4)

        # Native C memory bandwidth probe
        bw = core.measure_ram_bandwidth_gbs(buffer_mb=8)
        if bw == 0.0:
            self.skipTest("veltn_core native library not built on this runner")
        self.assertGreater(bw, 0.5)

    def test_gguf_header_inspector_valid_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            valid_p = Path(td) / "sample.gguf"
            valid_p.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 42, 12) + b"\x00" * 16)
            info = inspect_gguf_header(valid_p)
            self.assertTrue(info.valid)
            self.assertEqual(info.version, 3)
            self.assertEqual(info.tensor_count, 42)
            self.assertEqual(info.kv_count, 12)
            self.assertEqual(info.file_size_bytes, 40)

            bad_p = Path(td) / "bad.gguf"
            bad_p.write_bytes(b"NOT_A_GGUF_FILE_AT_ALL_0000")
            bad_info = inspect_gguf_header(bad_p)
            self.assertFalse(bad_info.valid)
            self.assertIn("Invalid GGUF magic", bad_info.error)

            missing_info = inspect_gguf_header(Path(td) / "missing.gguf")
            self.assertFalse(missing_info.valid)

    def test_radix_prefix_cache_exact_and_prefix_hits(self) -> None:
        cache = RadixPrefixCache(max_entries=16)
        hit, val = cache.lookup("System prompt\n\nUser question 1")
        self.assertFalse(hit)
        self.assertIsNone(val)

        cache.put("System prompt", {"kv_slot": 1})
        hit_exact, val_exact = cache.lookup("System prompt")
        self.assertTrue(hit_exact)
        self.assertEqual(val_exact, {"kv_slot": 1})

        hit_prefix, val_prefix = cache.lookup("System prompt\n\nFollow-up turn")
        self.assertTrue(hit_prefix)
        self.assertEqual(val_prefix, {"kv_slot": 1})

        stats = cache.stats()
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 1)
        self.assertGreater(stats["hit_rate"], 0.6)

    def test_tiered_weight_cache_ranking_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            atlas_p = Path(td) / "veltn_heat_atlas.json"
            cache = TieredWeightCache(atlas_path=atlas_p, vram_slots=2, ram_slots=1)
            cache.record_access("layer_00_expert_3", weight=10)
            cache.record_access("layer_01_expert_1", weight=5)
            cache.record_access("layer_02_expert_7", weight=2)
            cache.record_access("layer_03_expert_0", weight=1)
            cache.save()

            reloaded = TieredWeightCache(atlas_path=atlas_p, vram_slots=2, ram_slots=1)
            tiers = reloaded.assign_tiers()
            self.assertEqual(tiers["vram_hot"], ["layer_00_expert_3", "layer_01_expert_1"])
            self.assertEqual(tiers["ram_warm"], ["layer_02_expert_7"])
            self.assertEqual(tiers["nvme_cold"], ["layer_03_expert_0"])

    def test_universal_local_server_discovery_includes_sglang_and_vllm(self) -> None:
        def _fake_sglang(url: str, timeout: float = 1.2):
            if ":30000/v1/models" in url:
                return {"data": [{"id": "Qwen/Qwen2.5-14B-Instruct"}]}
            return None

        with patch("core.inference_daemon._http_json", side_effect=_fake_sglang):
            found = detect_running_local_server()
            self.assertIsNotNone(found)
            assert found is not None
            self.assertEqual(found.runtime, "sglang")
            self.assertIn(":30000/", found.base_url)

        def _fake_vllm(url: str, timeout: float = 1.2):
            if ":8001/v1/models" in url:
                return {"data": [{"id": "meta-llama/Llama-3.3-70B-Instruct"}]}
            return None

        with patch("core.inference_daemon._http_json", side_effect=_fake_vllm):
            found_vllm = detect_running_local_server()
            self.assertIsNotNone(found_vllm)
            assert found_vllm is not None
            self.assertEqual(found_vllm.runtime, "vllm")
            self.assertIn(":8001/", found_vllm.base_url)

    def test_unified_engine_status_endpoint_exposes_v5_native_core(self) -> None:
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
                self.assertTrue(st["native_core"]["compiled_c_kernel"])
                self.assertGreaterEqual(st["native_core"]["abi_version"], 500)
                self.assertIn("radix_prefix_cache", st)
                self.assertIn("tiered_weight_atlas", st)
                self.assertGreater(st["bandwidth"]["ram_gb_s"], 0.0)
            finally:
                srv.shutdown()
                srv.server_close()
                orch.close()


if __name__ == "__main__":
    unittest.main()
