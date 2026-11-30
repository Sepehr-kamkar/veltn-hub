"""Veltn-Core v1.0.1 Tests: Docker User/Volume Paths, Epoch-Aware Updater, CHANGELOG Ordering, & Downloader Consistency."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from core.veltn_updater import VeltnAutoUpdater, infer_version_epoch, is_newer_version
from core.version import RELEASE_CHANNEL, VERSION, VERSION_EPOCH
from scripts.check_version_drift import find_version_drift

ROOT = Path(__file__).resolve().parents[1]


class TestVeltnV101DockerUpdaterDownloader(unittest.TestCase):
    def test_docker_user_home_volumes_and_no_app_shadowing(self) -> None:
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

        # Dockerfile: real container user is omniedge with explicit HOME=/home/omniedge
        self.assertIn("USER omniedge", dockerfile)
        self.assertIn("HOME=/home/omniedge", dockerfile)
        self.assertIn("/home/omniedge/.cache", dockerfile)
        self.assertIn("/home/omniedge/.local", dockerfile)
        self.assertIn(f'version="{VERSION}"', dockerfile)

        # docker-compose.yml: mounts match /home/omniedge, no /home/veltn, no /app shadow volume, no read_only
        self.assertIn("HOME=/home/omniedge", compose)
        self.assertIn("VELTN_DATA_DIR=/app/data", compose)
        self.assertIn("./data:/app/data", compose)
        self.assertIn("veltn_cache:/home/omniedge/.cache", compose)
        self.assertIn("veltn_local:/home/omniedge/.local", compose)
        self.assertNotIn("/home/veltn", compose)
        self.assertNotIn(":/app\n", compose)
        self.assertNotIn("veltn_app:", compose)
        self.assertNotIn("veltn_venv:", compose)
        self.assertNotIn("read_only: true", compose)

    def test_epoch_aware_version_comparison_and_updater_status(self) -> None:
        self.assertEqual(VERSION, "1.1.0")
        self.assertEqual(VERSION_EPOCH, 2)
        self.assertEqual(RELEASE_CHANNEL, "stable")

        # Legacy 41.0.0 (epoch 1) MUST be considered older than 1.0.1 (epoch 2)
        self.assertEqual(infer_version_epoch("41.0.0"), 1)
        self.assertEqual(infer_version_epoch("1.0.1"), 2)
        self.assertTrue(is_newer_version("1.0.1", "41.0.0"))
        self.assertFalse(is_newer_version("41.0.0", "1.0.1"))
        self.assertTrue(is_newer_version("1.0.2", "1.0.1"))
        self.assertFalse(is_newer_version("1.0.1", "1.0.1"))
        self.assertTrue(is_newer_version("1.0.0", "41.0.0", latest_epoch=2, current_epoch=1))

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "veltn_updater_config.json"
            # Simulate a leftover config referencing legacy 41.0.0
            cfg_path.write_text(json.dumps({"latest_version": "41.0.0", "channel": "stable"}), encoding="utf-8")
            upd = VeltnAutoUpdater(Path(td))
            st = upd.status()
            self.assertEqual(st["current_version"], VERSION)
            self.assertEqual(st["current_epoch"], VERSION_EPOCH)
            self.assertEqual(st["latest_epoch"], 1)
            self.assertFalse(st["update_available"])

    def test_changelog_order_and_zero_version_drift(self) -> None:
        changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        lines = [ln.strip() for ln in changelog.splitlines() if ln.strip()]
        self.assertEqual(lines[0], "# Changelog")
        idx_101 = changelog.index("## [1.0.1]")
        idx_100 = changelog.index("## [1.0.0]")
        idx_410 = changelog.index("## [41.0.0]")
        self.assertLess(changelog.index("# Changelog"), idx_101)
        self.assertLess(idx_101, idx_100)
        self.assertLess(idx_100, idx_410)
        self.assertEqual(find_version_drift(ROOT), [])

    def test_downloader_consistency_in_hub_omnimodal_and_multimodal(self) -> None:
        for rel in ("core/veltn_hub.py", "core/veltn_omnimodal.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("http_request", src, f"{rel} should route HTTP via core.veltn_downloader.http_request")
            self.assertIsNone(
                re.search(r"\burlopen\s*\(", src),
                f"{rel} still contains raw urllib.request.urlopen()",
            )
        # core/multimodal.py only calls urlopen inside explicit localhost guard for Ollama Vision
        mm_src = (ROOT / "core/multimodal.py").read_text(encoding="utf-8")
        self.assertIn('("127.0.0.1", "localhost", "::1")', mm_src)


if __name__ == "__main__":
    unittest.main()
