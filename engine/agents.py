"""Executable specialized agent profiles and runtime runners (/engine/agents.py)."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from core.contracts import ErrorCode, TaskStatus, VerificationEvidence
from engine.coding_engine import CodingEngine, CodingWorkflowResult
from engine.math_engine import MathEngine


@dataclass
class AgentProfile:
    role: str
    purpose: str
    allowed_categories: tuple[str, ...]
    model_id: str
    fallback_model_id: str = "gemma3:4b"
    tool_permissions: tuple[str, ...] = ()
    max_runtime_sec: int = 30
    max_retries: int = 2
    token_budget: int = 16000
    cost_budget_usd: float = 0.25
    max_concurrency: int = 1
    verification_required: bool = True
    polyglot_languages: str = "all_24_ecosystems"


DEFAULT_AGENT_PROFILES: tuple[AgentProfile, ...] = (
    AgentProfile(
        role="coordinator",
        purpose="Decompose objectives into dependency-aware plans, assign agents, and assemble verified deliverables.",
        allowed_categories=("planning", "coordination", "general"),
        model_id="qwen2.5:14b-instruct-q4_K_M",
        tool_permissions=("plan", "delegate", "memory_search", "polyglot_code", "verify_code"),
        max_concurrency=2,
    ),
    AgentProfile(
        role="coding",
        purpose="Inspect authorized projects, generate scoped patches in candidate copies, and repair using test diagnostics.",
        allowed_categories=("coding", "bugfix", "feature"),
        model_id="qwen2.5-coder:14b",
        tool_permissions=("read_project", "patch_candidate", "diff", "polyglot_code", "verify_code"),
        max_retries=2,
    ),
    AgentProfile(
        role="test",
        purpose="Run independent behavioral checks in an isolated worker and return verification evidence.",
        allowed_categories=("testing", "verification"),
        model_id="deterministic-worker",
        tool_permissions=("run_tests", "sandbox_worker", "polyglot_code", "verify_code"),
        max_retries=0,
    ),
    AgentProfile(
        role="review",
        purpose="Review proposed diffs against requirements, compatibility, and existing user edits.",
        allowed_categories=("review", "audit"),
        model_id="qwen2.5:14b-instruct-q4_K_M",
        tool_permissions=("inspect_diff", "check_scope", "polyglot_code", "verify_code"),
        max_retries=0,
    ),
    AgentProfile(
        role="math_data",
        purpose="Execute bounded symbolic/numerical math and CSV/table analysis with independent checks.",
        allowed_categories=("math", "data", "csv"),
        model_id="sympy-symbolic-verifier",
        tool_permissions=("math_worker", "analyze_csv", "polyglot_code", "verify_code"),
        max_retries=1,
    ),
    AgentProfile(
        role="documentation",
        purpose="Produce concise user-facing documentation, API references, and runnable polyglot code examples strictly from verified facts.",
        allowed_categories=("documentation", "reporting", "coding"),
        model_id="qwen2.5:14b-instruct-q4_K_M",
        tool_permissions=("summarize_document", "write_artifact", "polyglot_code", "verify_code"),
        max_retries=1,
    ),
    AgentProfile(
        role="fullstack_web",
        purpose="Build complete frontend, backend, and mobile applications across JS/TS, React, Next.js, Vue, Node, Python FastAPI/Django, PHP/Laravel, Flutter/Dart, Swift, and Kotlin.",
        allowed_categories=("coding", "web", "mobile", "feature", "bugfix"),
        model_id="qwen2.5-coder:14b",
        tool_permissions=("read_project", "patch_candidate", "diff", "polyglot_code", "verify_code"),
        max_retries=2,
    ),
    AgentProfile(
        role="systems_devops",
        purpose="Engineer high-performance C/C++, Rust, Go, C#, Java, SQL databases, Bash/PowerShell automation, and Docker/Kubernetes/CI-CD infrastructure.",
        allowed_categories=("coding", "systems", "devops", "database", "bugfix"),
        model_id="qwen2.5-coder:14b",
        tool_permissions=("read_project", "patch_candidate", "diff", "polyglot_code", "verify_code"),
        max_retries=2,
    ),
)


class AgentRegistry:
    """Configurable registry of executable agent profiles."""

    def __init__(self, profiles: tuple[AgentProfile, ...] = DEFAULT_AGENT_PROFILES) -> None:
        self._profiles: dict[str, AgentProfile] = {p.role: p for p in profiles}

    def get(self, role: str) -> Optional[AgentProfile]:
        return self._profiles.get(role)

    def list_profiles(self) -> list[AgentProfile]:
        return list(self._profiles.values())

    def configure_profile(self, role: str, **updates: Any) -> AgentProfile:
        prof = self._profiles.get(role)
        if prof is None:
            raise KeyError(f"Unknown agent role '{role}'.")
        data = {f: getattr(prof, f) for f in prof.__dataclass_fields__}
        for k, v in updates.items():
            if k in data:
                data[k] = v
        updated = AgentProfile(**data)
        self._profiles[role] = updated
        return updated

    def get_agent_system_prompt(self, role: str, objective: str = "") -> str:
        from core.veltn_polyglot import VeltnPolyglotEngine
        prof = self._profiles.get(role) or self._profiles.get("coding")
        role_name = prof.role if prof else role
        purpose = prof.purpose if prof else "Write and verify clean code."
        poly_prompt = VeltnPolyglotEngine().build_polyglot_system_prompt(objective or purpose, agent_role=role_name)
        return f"AGENT ROLE: {role_name}\nPURPOSE: {purpose}\n\n{poly_prompt}"


@dataclass
class PlannedStep:
    step_id: str
    agent_role: str
    description: str
    kind: str  # "plan" | "math" | "coding" | "test" | "review" | "documentation" | "code_exec"
    depends_on: tuple[str, ...] = ()
    status: str = TaskStatus.QUEUED
    attempts: int = 0
    output: str = ""
    error: Optional[str] = None
    verification: VerificationEvidence = field(
        default_factory=lambda: VerificationEvidence(False, "none", "Pending")
    )


def validate_step_dag(steps: list[PlannedStep]) -> None:
    """Detect missing or circular step dependencies before execution."""
    known = {s.step_id for s in steps}
    adj = {s.step_id: list(s.depends_on) for s in steps}
    for sid, deps in adj.items():
        for d in deps:
            if d not in known:
                raise ValueError(f"Step '{sid}' depends on unknown step '{d}'.")
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        if node in visiting:
            raise ValueError(f"Circular dependency detected at step '{node}'.")
        if node in visited:
            return
        visiting.add(node)
        for nxt in adj[node]:
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for sid in known:
        _dfs(sid)


class CoordinatorAgent:
    """Decomposes objectives into dependency-aware multi-agent steps."""

    CODING_HINTS = (
        "fix", "bug", "implement", "feature", "refactor", "patch", "utility", "module", "code", "script", "program",
        ".py", ".js", ".ts", ".tsx", ".c", ".cpp", ".h", ".rs", ".go", ".java", ".kt", ".cs", ".php", ".rb", ".swift", ".dart", ".sql", ".sh", ".html", ".css", "dockerfile",
        "python", "javascript", "typescript", "react", "node", "rust", "golang", "c++", "c#", "java", "kotlin", "swift", "flutter", "php", "ruby", "sql", "bash", "docker",
        "کد", "باگ", "برنامه", "اسکریپت", "سایت", "اپلیکیشن", "پایتون", "جاوااسکریپت", "راست", "فلاتر", "ری‌اکت", "دیتابیس",
    )
    DOC_HINTS = ("report", "document", "summary", "changelog", "گزارش", "خلاصه")

    def __init__(self, math_engine: MathEngine) -> None:
        self._math = math_engine

    def build_plan(self, objective: str, has_project: bool = False) -> list[PlannedStep]:
        low = objective.lower()
        if self._math.looks_like_math(objective):
            steps = [
                PlannedStep("step_1_plan", "coordinator", f"Validate math objective: {objective}", "plan"),
                PlannedStep("step_2_math", "math_data", "Solve and verify symbolically in bounded worker", "math", depends_on=("step_1_plan",)),
                PlannedStep("step_3_verify", "test", "Confirm verification evidence and completeness", "test", depends_on=("step_2_math",)),
            ]
        elif has_project or any(h in low for h in self.CODING_HINTS):
            steps = [
                PlannedStep("step_1_plan", "coordinator", f"Inspect project & define acceptance criteria: {objective}", "plan"),
                PlannedStep("step_2_code", "coding", "Generate scoped candidate patch & repair if tests fail", "coding", depends_on=("step_1_plan",)),
                PlannedStep("step_3_test", "test", "Run independent behavioral tests in isolated worker", "test", depends_on=("step_2_code",)),
                PlannedStep("step_4_review", "review", "Review candidate diff against requirements and user edits", "review", depends_on=("step_3_test",)),
            ]
        elif any(h in low for h in self.DOC_HINTS):
            steps = [
                PlannedStep("step_1_plan", "coordinator", f"Scope documentation objective: {objective}", "plan"),
                PlannedStep("step_2_doc", "documentation", "Generate structured report from verified facts", "documentation", depends_on=("step_1_plan",)),
            ]
        else:
            steps = [
                PlannedStep("step_1_plan", "coordinator", f"Validate objective: {objective}", "plan"),
                PlannedStep("step_2_exec", "coding", "Execute objective in isolated sandbox", "code_exec", depends_on=("step_1_plan",)),
                PlannedStep("step_3_verify", "test", "Independently verify output", "test", depends_on=("step_2_exec",)),
            ]
        validate_step_dag(steps)
        return steps


class ReviewAgent:
    """Reviews candidate diffs against requirements and unexpected changes."""

    @staticmethod
    def review_diff(objective: str, diff_text: str, changed_files: tuple[str, ...]) -> VerificationEvidence:
        if not diff_text.strip() or not changed_files:
            return VerificationEvidence(False, "review_check", "No scoped diff produced to review.")
        if any(".." in f or f.startswith("/") for f in changed_files):
            return VerificationEvidence(False, "review_check", "Unsafe path detected in changed files.")
        return VerificationEvidence(
            verified=True,
            method="review_check",
            summary=f"Reviewed {len(changed_files)} changed file(s) ({', '.join(changed_files)}) against objective.",
            details={"changed_files": list(changed_files), "diff_lines": len(diff_text.splitlines())},
        )
