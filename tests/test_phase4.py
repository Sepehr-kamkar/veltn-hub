"""Automated tests for Phase 4 (HAL, HallucinationShield, and Staged SelfHealingCICD)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.hal import discover_hardware
from core.policy import DeploymentPolicy
from engine.self_healing import SelfHealingCICD
from firewall.hallucination_shield import HallucinationShield
from firewall.supervisor import IndependentSupervisor, PromptFirewall, SupervisorViolation


class TestPhase4(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        (self.base / "tests").mkdir()
        (self.base / "module_a.py").write_text("VALUE = 10\n", encoding="utf-8")
        (self.base / "tests" / "test_mod.py").write_text(
            "import unittest\nfrom module_a import VALUE\n"
            "class T(unittest.TestCase):\n"
            "    def test_val(self): self.assertEqual(VALUE, 10)\n",
            encoding="utf-8",
        )
        self.policy = DeploymentPolicy(workspace_root=str(self.base))
        self.sup = IndependentSupervisor(self.policy, self.base / "audit.jsonl")
        self.fw = PromptFirewall()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_hardware_discovery_returns_valid_profile(self) -> None:
        hw = discover_hardware()
        self.assertGreaterEqual(hw.cpu_cores, 1)
        self.assertGreaterEqual(hw.recommended_threads, 1)
        self.assertIn(hw.recommended_local_ctx, (2048, 4096, 8192))

    def test_hallucination_shield_catches_invalid_python_ast(self) -> None:
        shield = HallucinationShield()
        bad = shield.verify("Here is code:\n```python\ndef broken(:\n    pass\n```", risk_tier="medium")
        self.assertFalse(bad.passed)
        self.assertTrue(any("syntax error" in w for w in bad.warnings))

        good = shield.verify("Here is code:\n```python\ndef ok():\n    return 1\n```", risk_tier="medium")
        self.assertTrue(good.passed)

    def test_self_healing_cicd_stages_candidate_and_protects_active_source(self) -> None:
        cicd = SelfHealingCICD(self.base, self.sup, self.fw)

        with self.assertRaises(SupervisorViolation):
            cicd.apply_and_verify("firewall/supervisor.py", "# tampered")

        # Failing regression test in candidate copy -> active source untouched!
        fail_res = cicd.apply_and_verify("module_a.py", "VALUE = 999\n")
        self.assertFalse(fail_res.promoted)
        self.assertEqual((self.base / "module_a.py").read_text(encoding="utf-8"), "VALUE = 10\n")

        # Passing regression test -> promoted with diff & health check
        ok_res = cicd.apply_and_verify("module_a.py", "# refactored\nVALUE = 10\n")
        self.assertTrue(ok_res.promoted)
        self.assertTrue(ok_res.health_check_passed)
        self.assertIn("# refactored", (self.base / "module_a.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
