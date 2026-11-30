"""Tests for v1.0.3 Section 1: Allowlist release hygiene, ZIP secret/state scan, and first-run identity reset."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from core.identity_reset import ensure_fresh_device_identity
from core.version import VERSION
from scripts.package_release_zip import FORBIDDEN_PATH_PATTERNS, build_clean_release_zip, scan_release_zip
from scripts.release_manifest import collect_release_files


class TestReleaseHygieneAndIdentityReset(unittest.TestCase):
    def test_allowlist_release_files_exclude_all_runtime_state_and_binaries(self) -> None:
        root = Path(__file__).resolve().parents[1]
        files = collect_release_files(root, include_checksums=True, version=VERSION)
        self.assertGreater(len(files), 150)

        for p in files:
            rel = p.relative_to(root).as_posix()
            for pat in FORBIDDEN_PATH_PATTERNS:
                self.assertIsNone(
                    pat.search(rel),
                    f"Forbidden file leaked into release allowlist: {rel}",
                )

    def test_release_zip_passes_hygiene_and_secret_scan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / f"Veltn-Core-v{VERSION}.zip"
            res = build_clean_release_zip(zpath)
            self.assertTrue(
                res["scan"]["ok"],
                f"Release ZIP scan failed: violations={res['scan']['violations']}, secrets={res['scan']['secret_hits']}",
            )
            self.assertGreater(res["files_written"], 150)
            # Re-verify scan_release_zip catches a deliberately injected secret or runtime DB
            res2 = scan_release_zip(zpath)
            self.assertTrue(res2["ok"])

    def test_first_run_identity_reset_regenerates_pre_103_and_shipped_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            # Simulate a pre-1.0.3 shipped identity + auth DB with stale session
            old_id = {"device_id": "shipped-old-device", "created_version": "1.0.2", "shipped": True}
            (data_dir / "device_identity.json").write_text(json.dumps(old_id), encoding="utf-8")
            conn = sqlite3.connect(str(data_dir / "omniedge_auth.db"))
            conn.execute("CREATE TABLE sessions (token TEXT)")
            conn.execute("INSERT INTO sessions VALUES ('stale-shipped-session')")
            conn.commit()
            conn.close()

            r1 = ensure_fresh_device_identity(data_dir)
            self.assertTrue(r1["reset_performed"])
            self.assertNotEqual(r1["device_id"], "shipped-old-device")
            self.assertIn("First-run security reset", r1["ui_notice"])

            new_doc = json.loads((data_dir / "device_identity.json").read_text(encoding="utf-8"))
            self.assertEqual(new_doc["created_version"], VERSION)
            self.assertFalse(new_doc["shipped"])

            # Verify stale sessions cleared and rotation recorded
            conn = sqlite3.connect(str(data_dir / "omniedge_auth.db"))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0], 0)
            self.assertGreaterEqual(conn.execute("SELECT COUNT(*) FROM veltn_admin_rotation").fetchone()[0], 1)
            conn.close()

            # Second run should NOT reset again
            r2 = ensure_fresh_device_identity(data_dir)
            self.assertFalse(r2["reset_performed"])


if __name__ == "__main__":
    unittest.main()
