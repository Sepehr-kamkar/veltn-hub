"""Capability-scoped engineering & static-analysis skill registry (/engine/skill_registry.py)."""

from __future__ import annotations

import ast
import dis
import io
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class EngineeringSkill:
    name: str
    category: str  # "programming" | "static_analysis" | "testing" | "refactoring"
    description: str
    handler: Callable[[str], dict[str, Any]]


def _inspect_python_ast(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    imports = [
        ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    return {"functions": funcs, "classes": classes, "imports": imports}


def _disassemble_python_bytecode(source: str) -> dict[str, Any]:
    """Safe read-only bytecode disassembly for debugging and compiler optimization study."""
    code_obj = compile(source, "<omniedge_inspect>", "exec")
    buf = io.StringIO()
    dis.dis(code_obj, file=buf)
    return {"bytecode_lines": buf.getvalue().splitlines()[:40]}


def _generate_unittest_skeleton(func_name: str) -> dict[str, Any]:
    clean = "".join(ch for ch in func_name if ch.isalnum() or ch == "_") or "target_fn"
    skeleton = (
        f"import unittest\n\n"
        f"class Test_{clean}(unittest.TestCase):\n"
        f"    def test_{clean}_basic(self):\n"
        f"        self.assertTrue(True)\n"
    )
    return {"test_skeleton": skeleton}


class SkillRegistry:
    """Registry of safe, verified engineering and static-analysis skills (always under Supervisor policy)."""

    def __init__(self) -> None:
        self._skills: dict[str, EngineeringSkill] = {}
        self.register(
            EngineeringSkill(
                name="python_ast_analyzer",
                category="static_analysis",
                description="Parse Python source AST to list functions, classes, and imports.",
                handler=_inspect_python_ast,
            )
        )
        self.register(
            EngineeringSkill(
                name="python_bytecode_inspector",
                category="static_analysis",
                description="Inspect compiled Python bytecode instructions for debugging & optimization.",
                handler=_disassemble_python_bytecode,
            )
        )
        self.register(
            EngineeringSkill(
                name="unittest_generator",
                category="testing",
                description="Generate a clean unittest skeleton for a target function.",
                handler=_generate_unittest_skeleton,
            )
        )

    def register(self, skill: EngineeringSkill) -> None:
        self._skills[skill.name] = skill

    def list_skills(self) -> list[dict[str, str]]:
        return [
            {"name": s.name, "category": s.category, "description": s.description}
            for s in self._skills.values()
        ]

    def run_skill(self, name: str, payload: str) -> dict[str, Any]:
        if name not in self._skills:
            raise KeyError(f"Unknown skill: {name}")
        return self._skills[name].handler(payload)
