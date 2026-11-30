"""Veltn Core v22.0.0 — Unit tests for Zero-Config Autonomous Model/Service Router & War Room inside Work/Tasks."""

from __future__ import annotations

import unittest
from pathlib import Path

from core.veltn_autorouter import VeltnAutoRouter
from core.version import VERSION


class TestVeltnAutoRouterV22(unittest.TestCase):
    def test_version_and_automatic_routing_decisions(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        router = VeltnAutoRouter()

        # 1. Self-update -> automatically uses Self-Update War Room Council
        d1 = router.route("کد خودت را آپدیت کن و سرعت سیستم را بهتر کن", has_connected_apis=True)
        self.assertEqual(d1.strategy, "self_update_council")
        self.assertTrue(d1.use_warroom)
        self.assertEqual(d1.warroom_mode, "self_update")
        self.assertEqual(d1.service, "hybrid_collective")

        # 2. Coding inside Work Studio -> automatically uses Multi-Agent Coding War Room
        d2 = router.route("یک API با Python و SQLite بنویس", from_work_studio=True, has_connected_apis=False)
        self.assertEqual(d2.strategy, "multi_agent_warroom")
        self.assertTrue(d2.use_warroom)
        self.assertEqual(d2.warroom_mode, "coding")
        self.assertEqual(d2.service, "local_veltn_engine")

        # 3. Direct coding in Chat -> Polyglot Coding Engine
        d3 = router.route("Write a Rust function to parse JSON", from_work_studio=False, has_connected_apis=False)
        self.assertEqual(d3.strategy, "polyglot_coding")
        self.assertFalse(d3.use_warroom)

        # 4. Live web query -> Live Web Research
        d4 = router.route("قیمت امروز بیت کوین چنده؟", needs_web=True, is_offline=False)
        self.assertEqual(d4.strategy, "live_web_research")
        self.assertTrue(d4.wants_web)

        # 5. Simple fast chat -> Fast Local Veltn Engine
        d5 = router.route("سلام، خوبی؟", needs_web=False, is_offline=False)
        self.assertEqual(d5.strategy, "fast_local")
        self.assertEqual(d5.service, "local_veltn_engine")
        self.assertFalse(d5.deep)

    def test_ui_warroom_inside_work_and_no_manual_mode_dropdowns(self) -> None:
        html = Path("ui/index.html").read_text(encoding="utf-8")
        # War Room is embedded inside tab-work, not a separate section
        self.assertNotIn('id="tab-warroom"', html)
        self.assertNotIn('id="navBtnWarRoom"', html)
        self.assertIn('id="workWarRoomCard"', html)
        # Manual mode selectors are hidden (automatic only)
        self.assertIn('<select id="chatModeSelect" hidden>', html)
        self.assertIn('<select id="workRunMode" hidden>', html)
        self.assertNotIn('id="wrModeSelect"', html)


if __name__ == "__main__":
    unittest.main()
