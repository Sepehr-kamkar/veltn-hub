"""Tests for v1.0.5 Sections 2, 3 & 4: Strict online benchmark gate, LID CI workflow, desktop installer smoke test & GPU compile-only CI."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from scripts.smoke_test_installer import run_headless_startup_smoke, verify_packaging_templates


class TestV15CIAndInstallers(unittest.TestCase):
    def test_real_bench_and_lid_ci_workflows_exist_with_strict_gates(self) -> None:
        rb = Path(".github/workflows/real-bench.yml").read_text(encoding="utf-8")
        self.assertIn("--strict-online", rb)
        self.assertIn("ubuntu-latest", rb)
        self.assertIn("windows-latest", rb)
        self.assertIn("macos-latest", rb)

        lid = Path(".github/workflows/lid-eval.yml").read_text(encoding="utf-8")
        self.assertIn("eval_lid_100plus.py", lid)
        self.assertIn("0.95", lid)
        self.assertIn("0.90", lid)

        ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("build-and-smoke-installers", ci)
        self.assertIn("compile-gpu-backends", ci)
        self.assertIn("untested at runtime", ci)

    def test_vk_real_model_bench_strict_online_exits_nonzero_when_offline(self) -> None:
        proc = subprocess.run(
            [sys.executable, "scripts/vk_real_model_bench.py", "--strict-online"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(proc.returncode, 0, "strict-online must fail visibly when real GGUF could not run")
        self.assertIn("STRICT_ONLINE_FAIL", proc.stdout)

    def test_installer_templates_and_headless_startup_smoke(self) -> None:
        self.assertEqual(verify_packaging_templates(), [])
        res = run_headless_startup_smoke()
        self.assertTrue(res["ok"])
        self.assertTrue(bool(res["device_id"]))


if __name__ == "__main__":
    unittest.main()
