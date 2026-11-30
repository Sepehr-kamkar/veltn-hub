"""Veltn Core v27.0.0 — Unit tests for Safe Hardware-Guarded QLoRA Trainer (Thermal/CPU/Battery/SSD Guard, Auto-Eval Gate & Rollback)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.veltn_engine import HybridSemanticRanker
from core.veltn_knowledge import VeltnKnowledgeBase
from core.veltn_skills import VeltnSkillRegistry
from core.veltn_trainer import HardwareSafetyGovernor, VeltnSafeTrainer
from core.version import VERSION


class TestVeltnSafeTrainerV27(unittest.TestCase):
    def test_version_and_hardware_thermal_battery_guard(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        gov = HardwareSafetyGovernor()

        # Hot GPU + battery + high CPU must block training
        unsafe = gov.check_safe_to_train(override_telemetry={
            "gpu_temp_c": 84.0,
            "cpu_percent": 92.0,
            "free_ram_gb": 1.0,
            "on_ac_power": False,
        })
        self.assertFalse(unsafe["safe"])
        self.assertEqual(len(unsafe["reasons"]), 4)

        # Cool, idle, AC-powered system must pass
        safe = gov.check_safe_to_train(override_telemetry={
            "gpu_temp_c": 52.0,
            "cpu_percent": 18.0,
            "free_ram_gb": 8.5,
            "on_ac_power": True,
        })
        self.assertTrue(safe["safe"])

    def test_safe_training_cycle_eval_gate_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            kb = VeltnKnowledgeBase(d, HybridSemanticRanker._cached_embed)
            skills = VeltnSkillRegistry(d)
            kb.ingest_bytes("veltn_ops.md", b"Veltn uses Zero-Wear SSD QLoRA training with automatic thermal throttling and eval gates.")
            trainer = VeltnSafeTrainer(d, knowledge_kb=kb, skill_registry=skills)

            # 1. Blocked when overheating
            blocked = trainer.run_safe_training_cycle(override_telemetry={"gpu_temp_c": 88.0, "cpu_percent": 20.0, "free_ram_gb": 8.0, "on_ac_power": True})
            self.assertFalse(blocked["ok"])
            self.assertEqual(blocked["status"], "paused_hardware_guard")

            # 2. Promoted when cool & high eval score
            ok1 = trainer.run_safe_training_cycle(
                override_telemetry={"gpu_temp_c": 50.0, "cpu_percent": 15.0, "free_ram_gb": 8.0, "on_ac_power": True},
                force_eval_score=0.82,
            )
            self.assertTrue(ok1["ok"])
            self.assertEqual(ok1["status"], "promoted")
            first_id = ok1["adapter_id"]
            self.assertTrue((d / "veltn_adapters" / "train_qlora_safe.py").is_file())
            self.assertIn('save_strategy="no"', (d / "veltn_adapters" / "train_qlora_safe.py").read_text(encoding="utf-8"))

            # 3. Rejected by Eval Gate if new adapter is worse than baseline (0.82)
            rej = trainer.run_safe_training_cycle(
                override_telemetry={"gpu_temp_c": 50.0, "cpu_percent": 15.0, "free_ram_gb": 8.0, "on_ac_power": True},
                force_eval_score=0.60,
            )
            self.assertEqual(rej["status"], "rejected_by_eval_gate")
            self.assertEqual(trainer.status()["active_adapter_id"], first_id)

            # 4. Promote a better second adapter, then verify atomic rollback
            ok2 = trainer.run_safe_training_cycle(
                override_telemetry={"gpu_temp_c": 49.0, "cpu_percent": 12.0, "free_ram_gb": 8.0, "on_ac_power": True},
                force_eval_score=0.91,
            )
            self.assertEqual(ok2["status"], "promoted")
            self.assertEqual(trainer.status()["active_adapter_id"], ok2["adapter_id"])

            rb = trainer.rollback_adapter()
            self.assertTrue(rb["ok"])
            self.assertEqual(rb["active_adapter_id"], first_id)


if __name__ == "__main__":
    unittest.main()
