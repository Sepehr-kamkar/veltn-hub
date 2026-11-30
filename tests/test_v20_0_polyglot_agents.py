"""Veltn Core v20.0.0 — Unit tests for Polyglot Software Engineering Engine & All Sub-Agents."""

from __future__ import annotations

import unittest

from core.veltn_compound import SandboxCodeVerifier
from core.veltn_polyglot import POLYGLOT_LANGUAGES, VeltnPolyglotEngine, detect_languages_in_prompt, looks_like_coding_request
from core.veltn_skills import VeltnSkillRegistry
from core.version import VERSION
from engine.agents import AgentRegistry, CoordinatorAgent
from engine.math_engine import MathEngine
from pathlib import Path
import tempfile


class TestVeltnPolyglotV20(unittest.TestCase):
    def test_version_and_24_languages_supported(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        self.assertGreaterEqual(len(POLYGLOT_LANGUAGES), 24)
        poly = VeltnPolyglotEngine()
        caps = poly.list_capabilities()
        self.assertEqual(caps["total_languages"], len(POLYGLOT_LANGUAGES))
        self.assertIn("python3", caps["installed_toolchains"])

    def test_persian_and_english_language_detection(self) -> None:
        langs = detect_languages_in_prompt("یه API با فلاتر و پایتون و دیتابیس SQL بنویس")
        ids = {l.id for l in langs}
        self.assertIn("python", ids)
        self.assertIn("dart", ids)
        self.assertIn("sql", ids)
        self.assertTrue(looks_like_coding_request("یک اسکریپت بنویس"))

    def test_multi_language_sandbox_verification(self) -> None:
        poly = VeltnPolyglotEngine()
        # Python
        py_ok = poly.verify_code("python", "print(21 * 2)")
        self.assertTrue(py_ok["ok"])
        self.assertIn("42", py_ok["stdout"])

        # JavaScript (Node)
        js_ok = poly.verify_code("javascript", "console.log('veltn_' + (10 + 10));")
        self.assertTrue(js_ok["ok"], js_ok)
        if not js_ok["skipped"]:
            self.assertIn("veltn_20", js_ok["stdout"])

        # C syntax check (gcc)
        c_ok = poly.verify_code("c", "#include <stdio.h>\nint main(void) { printf(\"hi\"); return 0; }")
        self.assertTrue(c_ok["ok"])

        # SQL in-memory execution
        sql_ok = poly.verify_code("sql", "CREATE TABLE items(id INT, name TEXT); INSERT INTO items VALUES (1, 'Veltn');")
        self.assertTrue(sql_ok["ok"])
        sql_bad = poly.verify_code("sql", "CREAT TABL broken(")
        self.assertFalse(sql_bad["ok"])

        # JSON & HTML
        self.assertTrue(poly.verify_code("json", '{"engine": "Veltn", "v": 20}')["ok"])
        self.assertFalse(poly.verify_code("json", '{"broken": }')["ok"])
        self.assertTrue(poly.verify_code("html", "<section><div>OK</div></section>")["ok"])

        # SandboxCodeVerifier multi-language markdown loop
        verifier = SandboxCodeVerifier()
        md = "Here is SQL and Python:\n```sql\nCREATE TABLE t(x INT);\n```\n```python\nprint(123)\n```"
        res = verifier.verify_and_fix_answer("test", md)
        self.assertTrue(res["verified"])
        self.assertEqual(len(res["runs"]), 2)

    def test_all_subagents_have_polyglot_coding_and_prompts(self) -> None:
        reg = AgentRegistry()
        profiles = reg.list_profiles()
        roles = {p.role for p in profiles}
        self.assertTrue({"coordinator", "coding", "test", "review", "math_data", "documentation", "fullstack_web", "systems_devops"}.issubset(roles))
        for p in profiles:
            self.assertIn("polyglot_code", p.tool_permissions, f"Agent {p.role} missing polyglot_code")
            self.assertIn("verify_code", p.tool_permissions, f"Agent {p.role} missing verify_code")
            prompt = reg.get_agent_system_prompt(p.role, "Build a Rust + React app")
            self.assertIn("POLYGLOT SOFTWARE ENGINEERING MODE", prompt)
            self.assertIn("Rust", prompt)

        coord = CoordinatorAgent(MathEngine())
        plan = coord.build_plan("Write a Rust and TypeScript web app")
        self.assertTrue(any(s.agent_role == "coding" for s in plan))

    def test_builtin_polyglot_skills_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            skills = VeltnSkillRegistry(Path(td))
            grouped = skills.list_grouped()
            ai_ids = {s["id"] for s in grouped["ai_skills"]}
            self.assertTrue({"ai_sandbox_coder", "ai_fullstack_web_mobile", "ai_systems_devops_db"}.issubset(ai_ids))


if __name__ == "__main__":
    unittest.main()
