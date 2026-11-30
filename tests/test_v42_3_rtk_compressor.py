"""Tests for Veltn RTK-Inspired Token Compression, Recall Store & SQLite Gain Analytics (v1.0.0)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.veltn_rtk_compressor import (
    VeltnRTKCompressor,
    apply_declarative_rule,
    estimate_tokens,
    strip_ansi,
)
from core.veltn_settings import VeltnGlobalSettings


class TestVeltnRTKCompressor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.settings = VeltnGlobalSettings(data_dir=self.data_dir)
        self.rtk = VeltnRTKCompressor(data_dir=self.data_dir, settings=self.settings)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_git_status_and_pytest_achieve_high_token_savings(self) -> None:
        raw_git = (
            "On branch main\n"
            "Your branch is up to date with 'origin/main'.\n\n"
            "Changes not staged for commit:\n"
            "  (use \"git add <file>...\" to update what will be committed)\n"
            "  (use \"git restore <file>...\" to discard changes in working directory)\n"
            "\tmodified:   core/veltn_engine.py\n"
            "\tmodified:   ui/server.py\n"
            "\tmodified:   ui/index.html\n\n"
            "Untracked files:\n"
            "  (use \"git add <file>...\" to include in what will be committed)\n"
            "\t?? core/veltn_rtk_compressor.py\n"
        )
        res = self.rtk.filter_command_output("git status", raw_git, exit_code=0)
        self.assertEqual(res["returncode"], 0)
        self.assertEqual(res["rtk"]["strategy"], "git_stats")
        self.assertGreaterEqual(res["rtk"]["savings_pct"], 40.0)
        self.assertIn("branch: main", res["stdout"])

        raw_pytest = (
            "============================= test session starts ==============================\n"
            + "\n".join(f"tests/test_mod_{i}.py::test_case_{i} PASSED" for i in range(60))
            + "\n============================== 60 passed in 2.41s ==============================\n"
        )
        res_t = self.rtk.filter_command_output("pytest -v", raw_pytest, exit_code=0)
        self.assertEqual(res_t["rtk"]["strategy"], "test_failure_focus")
        self.assertGreaterEqual(res_t["rtk"]["savings_pct"], 80.0)
        self.assertIn("60 passed", res_t["stdout"])

    def test_exit_code_preservation_and_byte_faithful_recall_store(self) -> None:
        failing_out = (
            "FAIL: test_auth_login\n"
            + "\n".join(f"  debug trace line {i} value=0xdeadbeef" for i in range(50))
            + "\nFAILED (failures=1)\n"
        )
        res = self.rtk.filter_command_output("python3 -m unittest", failing_out, exit_code=1)
        self.assertEqual(res["returncode"], 1)
        h = res["rtk"]["recall_hash"]
        self.assertTrue(len(h) >= 12)
        self.assertIn(f"rtk recall {h}", res["stdout"])

        recalled = self.rtk.recall(h)
        self.assertTrue(recalled["ok"])
        self.assertEqual(recalled["exit_code"], 1)
        self.assertEqual(recalled["raw_output"], failing_out)

        gain = self.rtk.get_gain_report(days=90)
        self.assertTrue(gain["ok"])
        self.assertGreaterEqual(gain["total_commands"], 1)
        self.assertGreaterEqual(gain["recall_hits"], 1)

    def test_json_structure_dedup_progress_and_custom_8stage_rule(self) -> None:
        big_json = json.dumps({"items": [{"id": i, "payload": "x" * 120} for i in range(25)]})
        res_j = self.rtk.filter_command_output("curl https://api.local/data", big_json, exit_code=0)
        self.assertEqual(res_j["rtk"]["strategy"], "json_structure")
        self.assertGreaterEqual(res_j["rtk"]["savings_pct"], 80.0)

        ansi_pip = "\x1b[32mRequirement already satisfied: requests\x1b[0m\n" * 30 + "Successfully installed demo-1.0\n"
        res_p = self.rtk.filter_command_output("pip install demo", ansi_pip, exit_code=0)
        self.assertEqual(res_p["rtk"]["strategy"], "progress_strip")
        self.assertIn("Successfully installed demo-1.0", res_p["stdout"])
        self.assertNotIn("\x1b[", res_p["stdout"])

        saved = self.rtk.save_custom_rule({
            "name": "my_deploy",
            "match_command": r"^mydeploy\b",
            "strip_lines": [r"^DEBUG:"],
            "max_lines": 2,
            "on_empty": "ok deploy",
        })
        self.assertTrue(saved["ok"])
        res_c = self.rtk.filter_command_output("mydeploy prod", "DEBUG: noisy\nDEBUG: noisy2\nDEPLOY OK\n", exit_code=0)
        self.assertEqual(res_c["rtk"]["strategy"], "custom:my_deploy")
        self.assertIn("DEPLOY OK", res_c["stdout"])
        self.assertNotIn("DEBUG:", res_c["stdout"])

    def test_raw_bypass_and_ui_contains_rtk_controls(self) -> None:
        raw = "line1\n" * 60
        res = self.rtk.filter_command_output("docker logs app", raw, exit_code=0, raw=True)
        self.assertEqual(res["stdout"], raw)
        self.assertEqual(res["rtk"]["strategy"], "raw_bypass")

        html = Path("ui/index.html").read_text(encoding="utf-8")
        for marker in ("veltnRtkCard", "veltnShellRawChk", "rtkGainBadge", "rtkRecallHashInput", "loadVeltnRtkGain"):
            self.assertIn(marker, html)


if __name__ == "__main__":
    unittest.main()
