"""Tests for verified ModelRegistry and HAL-compatible model selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.hal import HardwareProfile
from core.model_registry import ModelRegistry


class TestModelRegistry(unittest.TestCase):
    def test_lists_all_verified_models_with_sources(self) -> None:
        reg = ModelRegistry()
        all_models = reg.list_all()
        self.assertGreaterEqual(len(all_models), 14)
        for m in all_models:
            self.assertTrue(m.source_url.startswith("https://"))

    def test_filters_local_models_by_available_ram_and_capability(self) -> None:
        reg = ModelRegistry()
        low_ram = HardwareProfile("Linux", "aarch64", 4, 2048, 1600, "CPU-only", 4, 2048)
        fits_low = reg.compatible_local_models(low_ram)
        self.assertTrue(all(m.min_ram_mb <= 1600 for m in fits_low))
        self.assertIn("microsoft/bitnet-b1.58-2B-4T", [m.model_id for m in fits_low])
        self.assertNotIn("qwen3-coder:30b", [m.model_id for m in fits_low])

        coding_7gb = HardwareProfile("Linux", "x86_64", 2, 7947, 6940, "CPU-only", 2, 4096)
        coders = reg.compatible_local_models(coding_7gb, capability="coding")
        self.assertIn("qwen2.5-coder:7b", [m.model_id for m in coders])

    def test_select_active_cloud_and_local_models(self) -> None:
        reg = ModelRegistry()
        reg.select_active("gemini-2.5-pro")
        reg.select_active("deepseek-r1:7b")
        self.assertEqual(reg.active_cloud_id, "gemini-2.5-pro")
        self.assertEqual(reg.active_local_id, "deepseek-r1:7b")


if __name__ == "__main__":
    unittest.main(verbosity=2)
