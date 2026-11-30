"""Tests for instant learning persistence, WAL checkpointing, and conversation history survival across restarts."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy


class TestPersistenceAndHistory(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)
        self.db_path = self.base / "memory.db"
        self.audit_path = self.base / "audit.jsonl"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_learnings_and_history_survive_stop_and_restart(self) -> None:
        orch1 = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            out = orch1.handle_query("سلام رفیق! Solve x^2 - 5x + 6 = 0", is_offline=True, user_id="reza")
            self.assertTrue(out.accepted)
            orch1.memory.add(
                "skill", "Docker Hardening", "Always use non-root user",
                importance=0.95, is_pinned=True, owner_id="reza",
            )
            orch1.supervisor.emergency_stop("simulated_power_off")
            orch1.memory.checkpoint()
        finally:
            orch1.close()

        orch2 = OmniEdgeOrchestrator(self.base, self.policy_path, self.db_path, self.audit_path)
        try:
            history = orch2.memory.get_history(user_id="reza", limit=10)
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0].role, "user")
            self.assertEqual(history[1].role, "assistant")

            prof_reza = orch2.style_learner.get_profile("reza")
            self.assertEqual(prof_reza.formality, "casual")
            self.assertEqual(prof_reza.preferred_language, "fa")

            skills = orch2.memory.search("Docker Hardening", tier="skill", owner_id="reza")
            self.assertEqual(len(skills), 1)
        finally:
            orch2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
