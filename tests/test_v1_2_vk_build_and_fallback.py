"""Tests for v1.0.2 Section 1: On-demand VK build, VELTN_DATA_DIR source-hash cache & graceful fallback."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core.veltn_vk_engine import (
    VeltnVKLib,
    detect_vk_compiler,
    ensure_vk_native_library,
)


class TestV12VKOnDemandBuildAndFallback(unittest.TestCase):
    def test_on_demand_build_and_source_hash_cache_in_clean_data_dir(self) -> None:
        compiler, _ = detect_vk_compiler()
        if not compiler:
            self.skipTest("No C compiler installed on this host")

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"VELTN_DATA_DIR": td, "VELTN_OFFLINE": "1"}):
                # First call compiles on demand into VELTN_DATA_DIR/vk_cache/<os>-<arch>-<hash>/
                info1 = ensure_vk_native_library(auto_build=True, allow_download=False)
                self.assertTrue(info1["ok"], f"On-demand build failed: {info1}")
                self.assertEqual(info1["source"], "compiled_on_demand")
                self.assertTrue(Path(info1["path"]).is_file())
                self.assertTrue(str(info1["path"]).startswith(td))

                # Second call hits source-hash cache without recompiling
                info2 = ensure_vk_native_library(auto_build=True, allow_download=False)
                self.assertTrue(info2["ok"])
                self.assertEqual(info2["source"], "cache")
                self.assertEqual(info1["path"], info2["path"])

                # Loader binds cleanly from cached binary
                vk = VeltnVKLib(auto_build=True, allow_download=False)
                self.assertTrue(vk.available)

    def test_graceful_numpy_fallback_when_no_compiler_and_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"VELTN_DATA_DIR": td, "VELTN_OFFLINE": "1"}):
                with mock.patch("core.veltn_vk_engine.detect_vk_compiler", return_value=(None, "none")):
                    vk = VeltnVKLib(auto_build=True, allow_download=False)
                    self.assertFalse(vk.available)
                    self.assertEqual(vk.build_info.get("source"), "fallback_numpy")

                    # NumPy fallback matvec still executes accurately without crashing
                    q_mat = np.ones((8, 16), dtype=np.int8)
                    scales = np.full(8, 0.5, dtype=np.float32)
                    x = np.ones(16, dtype=np.float32)
                    out = vk.matvec_q8_0_numpy(q_mat, scales, x)
                    self.assertEqual(out.shape, (8,))
                    self.assertTrue(np.allclose(out, 8.0, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
