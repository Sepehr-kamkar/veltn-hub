"""Veltn Core v21.0.0 — Unit tests for Multi-Agent War Room (Coding + Sandbox Auto-Repair, Self-Update Council & Answer Consensus)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.veltn_warroom import VeltnMultiAgentWarRoom
from core.version import VERSION
from engine.agents import AgentRegistry


class TestVeltnMultiAgentWarRoomV21(unittest.TestCase):
    def test_version_and_mode_detection(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        with tempfile.TemporaryDirectory() as td:
            wr = VeltnMultiAgentWarRoom(Path(td))
            self.assertEqual(wr.detect_mode("کد خودت را آپدیت کن و سرعت را ببر بالا"), "self_update")
            self.assertEqual(wr.detect_mode("یک API با پایتون و SQL بنویس"), "coding")
            self.assertEqual(wr.detect_mode("بهترین استراتژی برای رشد کسب‌وکار چیست؟"), "answer")

    def test_coding_warroom_detects_bug_and_repairs_to_consensus(self) -> None:
        reg = AgentRegistry()
        calls: list[str] = []

        def mock_llm(sys_p: str, usr_p: str) -> str:
            calls.append(sys_p[:60])
            if "Coordinator. Frame the goal" in sys_p:
                return "1. Write a Python function.\n2. Verify output in sandbox.\n3. Review edge cases."
            if "Write complete, runnable code" in sys_p:
                # Intentionally broken Python in Round 1
                return "Here is the code:\n```python\nprint(1 / 0)\n```"
            if "Critical Reviewer" in sys_p:
                return "ZeroDivisionError found by Test Sandbox Agent. NEEDS_REVISION."
            if "Fix every issue raised" in sys_p:
                # Fixed Python in Round 2
                return "Fixed code:\n```python\nprint(21 * 2)\n```"
            if "Synthesize the final agreed answer" in sys_p:
                return "Final verified solution:\n```python\nprint(21 * 2)\n```"
            return "Consensus OK."

        with tempfile.TemporaryDirectory() as td:
            wr = VeltnMultiAgentWarRoom(Path(td))
            res = wr.run_session(
                objective="Write a Python script that prints 42",
                mode="coding",
                rounds=2,
                generate_fn=mock_llm,
                agent_registry=reg,
            )
            self.assertTrue(res["consensus_reached"])
            self.assertTrue(res["code_verified"])
            self.assertEqual(res["rounds_completed"], 2)
            self.assertIn("print(21 * 2)", res["final_answer"])
            self.assertTrue(any("42" in m["content"] for m in res["transcript"] if m["speaker_role"] == "test"))
            roles = [m["speaker_role"] for m in res["transcript"]]
            self.assertIn("coordinator", roles)
            self.assertIn("test", roles)
            self.assertIn("review", roles)
            # Ensure history persisted to disk
            wr2 = VeltnMultiAgentWarRoom(Path(td))
            self.assertEqual(len(wr2.list_history()), 1)

    def test_self_update_and_answer_consensus_modes(self) -> None:
        reg = AgentRegistry()
        with tempfile.TemporaryDirectory() as td:
            wr = VeltnMultiAgentWarRoom(Path(td))
            su = wr.run_session("آپدیت خودت برای بهبود کش حافظه", mode="auto", rounds=1, generate_fn=None, agent_registry=reg)
            self.assertEqual(su["mode"], "self_update")
            self.assertTrue(su["consensus_reached"])
            self.assertIn("systems_devops", su["participants"])

            ans = wr.run_session("مقایسه معماری میکروسرویس و مونولیت", mode="answer", rounds=1, generate_fn=None, agent_registry=reg)
            self.assertEqual(ans["mode"], "answer")
            self.assertTrue(ans["consensus_reached"])
            self.assertGreaterEqual(len(ans["transcript"]), 4)


if __name__ == "__main__":
    unittest.main()
