"""Tests for offline multimodal synthesis, engineering skill registry, and safe staged self-upgrade."""

from __future__ import annotations

import base64
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.multimodal import MultimodalEngine
from core.policy import DeploymentPolicy
from engine.self_healing import SelfHealingCICD
from engine.self_upgrade import SafeSelfUpgradeEngine
from engine.skill_registry import SkillRegistry
from firewall.supervisor import IndependentSupervisor, PromptFirewall, SupervisorViolation
from memory.sqlite_memory import SQLiteMemoryEngine


class TestOfflineAndSelfUpgrade(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        (self.base / "tests").mkdir()
        (self.base / "helper_mod.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (self.base / "tests" / "test_helper.py").write_text(
            "import unittest\nfrom helper_mod import add\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self): self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False)
        self.sup = IndependentSupervisor(self.policy, self.base / "audit.jsonl")
        self.fw = PromptFirewall()
        self.mem = SQLiteMemoryEngine(self.base / "mem.db")
        self.cicd = SelfHealingCICD(self.base, self.sup, self.fw)

    def tearDown(self) -> None:
        self.mem.close()
        self.tmpdir.cleanup()

    def test_offline_svg_image_wav_audio_and_training_export(self) -> None:
        img = MultimodalEngine.generate_image_svg("Offline Edge AI")
        self.assertTrue(img.ok)
        self.assertEqual(img.mime_type, "image/svg+xml")
        svg_bytes = base64.b64decode(img.base64_data)
        self.assertIn(b"<svg", svg_bytes)

        aud = MultimodalEngine.generate_audio_wav(duration_seconds=0.3)
        self.assertTrue(aud.ok)
        self.assertTrue(base64.b64decode(aud.base64_data).startswith(b"RIFF"))

        jsonl_path = MultimodalEngine.export_training_sample(
            self.base / "training", "image", "Offline Edge AI", img.base64_data
        )
        self.assertTrue(jsonl_path.exists())

    def test_skill_registry_ast_bytecode_and_unittest_gen(self) -> None:
        reg = SkillRegistry()
        ast_res = reg.run_skill("python_ast_analyzer", "def foo(x):\n    return x * 2\n")
        self.assertEqual(ast_res["functions"], ["foo"])
        bc_res = reg.run_skill("python_bytecode_inspector", "x = 1 + 2")
        self.assertGreater(len(bc_res["bytecode_lines"]), 0)
        ut_res = reg.run_skill("unittest_generator", "foo")
        self.assertIn("class Test_foo", ut_res["test_skeleton"])

    def test_safe_self_upgrade_blocks_protected_paths_and_rejects_bad_code(self) -> None:
        upgrader = SafeSelfUpgradeEngine(self.sup, self.cicd, self.mem)

        with self.assertRaises(SupervisorViolation):
            upgrader.propose_and_apply_upgrade("firewall/supervisor.py", "# broken", "bypass")

        bad = upgrader.propose_and_apply_upgrade(
            "helper_mod.py", "def add(a, b):\n    return a - b\n", "broken math"
        )
        self.assertFalse(bad.success)
        self.assertIn("return a + b", (self.base / "helper_mod.py").read_text(encoding="utf-8"))

        good = upgrader.propose_and_apply_upgrade(
            "helper_mod.py", "def add(a: int, b: int) -> int:\n    return a + b\n", "added type hints"
        )
        self.assertTrue(good.success)
        self.assertEqual(self.mem.count("skill"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
