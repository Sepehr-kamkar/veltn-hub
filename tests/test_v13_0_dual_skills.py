"""Automated test suite for Veltn Core v13.0.0 Dual-Track Skills (AI Skills + User Custom Skills)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_skills import VeltnSkillRegistry
from core.version import VERSION
from ui.server import create_server


class TestVeltnDualSkillsV13(unittest.TestCase):
    def test_version_and_separate_ai_vs_user_skills(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        with tempfile.TemporaryDirectory() as td:
            reg = VeltnSkillRegistry(Path(td))
            grouped = reg.list_grouped()
            self.assertGreaterEqual(len(grouped["ai_skills"]), 4)
            self.assertEqual(len(grouped["user_skills"]), 0)

            # Create a custom User Skill
            saved = reg.save_skill(
                name="SEO Title Optimizer",
                description="Generates high-CTR Persian & English SEO titles",
                instructions="Always return 5 concise SEO titles under 60 characters with primary keywords first.",
                triggers=["seo", "سئو", "عنوان"],
                scope="user",
            )
            self.assertTrue(saved["ok"])
            sid = saved["skill"]["id"]

            # Match User Skill on Persian query (User skill prioritized!)
            matched = reg.match_skills("بررسی عنوان سئو برای سایت فروشگاهی")
            self.assertTrue(any(m["id"] == sid for m in matched))
            ctx = reg.build_skill_context(matched)
            self.assertIn("USER SKILL: SEO Title Optimizer", ctx)

            # Toggle off & verify it no longer matches
            tog = reg.toggle_skill(sid, False)
            self.assertTrue(tog["ok"])
            self.assertFalse(tog["skill"]["enabled"])
            matched_after = reg.match_skills("بررسی عنوان سئو")
            self.assertFalse(any(m["id"] == sid for m in matched_after))

            # Built-in AI skill cannot be deleted, custom user skill can
            del_builtin = reg.delete_skill("ai_live_web_research")
            self.assertFalse(del_builtin["ok"])
            del_user = reg.delete_skill(sid)
            self.assertTrue(del_user["ok"])

    def test_skills_http_endpoint_and_ui_has_dual_sections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_p = Path(__file__).resolve().parents[1] / "deployment_policy.json"
            orch = OmniEdgeOrchestrator(root / "ws", policy_p, root / "m.db", root / "a.jsonl")
            srv = create_server(orch, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with urllib.request.urlopen(f"{base}/api/veltn/skills", timeout=4) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("ai_skills", data)
                self.assertIn("user_skills", data)
                self.assertGreaterEqual(len(data["ai_skills"]), 4)

                ui_html = (Path(__file__).resolve().parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
                self.assertIn('id="tab-skills"', ui_html)
                self.assertIn('id="userSkillsList"', ui_html)
                self.assertIn('id="aiSkillsList"', ui_html)
            finally:
                srv.shutdown()
                srv.server_close()
                orch.close()


if __name__ == "__main__":
    unittest.main()
