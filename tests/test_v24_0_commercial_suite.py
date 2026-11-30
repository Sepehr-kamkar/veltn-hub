"""Veltn Core v24.0.0 — Unit tests for Cross-Platform Hardware Accelerator, Binary Auto-Updater, Skill Marketplace & Commercial Builder."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from core.veltn_accelerator import VeltnHardwareAccelerator
from core.veltn_skills import VeltnSkillRegistry
from core.veltn_updater import VeltnAutoUpdater, VeltnSkillMarketplace
from core.version import VERSION


class TestVeltnCommercialSuiteV24(unittest.TestCase):
    def test_version_and_hardware_accelerator_auto_detect(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        acc = VeltnHardwareAccelerator().detect(force=True)
        self.assertIn(acc["active_backend"], ("cuda", "metal", "rocm", "vulkan", "cpu_simd"))
        self.assertGreaterEqual(acc["cpu_threads"], 2)
        self.assertGreater(acc["ram_gb"], 0)
        self.assertTrue(acc["recommended_model"])

    def test_auto_updater_and_sha256_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            upd = VeltnAutoUpdater(d)
            st = upd.status()
            self.assertEqual(st["current_version"], VERSION)
            chk = upd.check_for_updates()
            self.assertTrue(chk["ok"])
            self.assertFalse(chk["update_available"])

            sample_bin = d / "Veltn.exe"
            sample_bin.write_bytes(b"veltn-native-binary-payload")
            good_hash = hashlib.sha256(b"veltn-native-binary-payload").hexdigest()
            self.assertTrue(VeltnAutoUpdater.verify_binary_sha256(sample_bin, good_hash))
            self.assertFalse(VeltnAutoUpdater.verify_binary_sha256(sample_bin, "0" * 64))

    def test_skill_marketplace_1_click_install(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = VeltnSkillRegistry(Path(td))
            mkt = VeltnSkillMarketplace()
            cat = mkt.list_catalog(reg)
            self.assertGreaterEqual(cat["total"], 6)
            res = mkt.install_skill("mkt_persian_seo_copy", reg)
            self.assertTrue(res["ok"])
            cat2 = mkt.list_catalog(reg)
            installed_item = next(x for x in cat2["items"] if x["id"] == "mkt_persian_seo_copy")
            self.assertTrue(installed_item["installed"])

    def test_commercial_closed_source_builder_files_present(self) -> None:
        self.assertTrue(Path("scripts/build_closed_source_release.py").is_file())
        self.assertTrue(Path("Build_Veltn_Commercial.cmd").is_file())


if __name__ == "__main__":
    unittest.main()
