"""Veltn Core v1.1.3 — Dual-Track Skills Registry (AI System/Learned Skills + User Custom Skills) (/core/veltn_skills.py)."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class VeltnSkill:
    id: str
    name: str
    scope: str  # "ai" | "user"
    description: str
    instructions: str
    triggers: list[str] = field(default_factory=list)
    enabled: bool = True
    origin: str = "user"  # "builtin" | "learned" | "user"
    usage_count: int = 0
    updated_at: float = field(default_factory=time.time)


_BUILTIN_AI_SKILLS: list[dict[str, Any]] = [
    {
        "id": "ai_live_web_research",
        "name": "Live Web Research & Grounding",
        "scope": "ai",
        "origin": "builtin",
        "description": "Searches live web results, extracts page excerpts in parallel, and cites verified clickable Markdown links.",
        "triggers": ["search", "find", "news", "latest", "price", "link", "سرچ", "جستجو", "لینک", "قیمت", "اخبار"],
        "instructions": "Always ground external claims with clickable Markdown links [Title](URL) from retrieved search results. Never write [لینک] or fake placeholders.",
    },
    {
        "id": "ai_sandbox_coder",
        "name": "Polyglot Full-Stack & Systems Engineer (24+ Languages)",
        "scope": "ai",
        "origin": "builtin",
        "description": "Writes production-grade code in Python, JS/TS, C/C++, C#, Java, Kotlin, Go, Rust, PHP, Ruby, Swift, Dart/Flutter, SQL, Bash, PowerShell, R, Lua, Scala, Zig, and Docker/YAML with multi-language sandbox verification.",
        "triggers": ["python", "javascript", "typescript", "react", "node", "rust", "golang", "cpp", "csharp", "java", "kotlin", "swift", "flutter", "dart", "php", "ruby", "sql", "bash", "docker", "code", "script", "bug", "debug", "refactor", "کد", "برنامه", "دیباگ", "اسکریپت", "سایت", "اپلیکیشن", "پایتون", "جاوااسکریپت", "راست", "فلاتر", "ری‌اکت"],
        "instructions": "Write complete, idiomatic, runnable code in properly tagged fenced blocks (```python, ```typescript, ```rust, ```cpp, ```sql, etc.). Never leave TODO placeholders. Handle edge cases, types, and errors cleanly.",
    },
    {
        "id": "ai_fullstack_web_mobile",
        "name": "Full-Stack Web & Mobile Architect",
        "scope": "ai",
        "origin": "builtin",
        "description": "Builds complete Web (React, Next.js, Vue, Angular, FastAPI, Node/Express, Laravel, HTML5/CSS) and Mobile (Flutter/Dart, SwiftUI, Kotlin Compose) apps with responsive RTL/LTR UI.",
        "triggers": ["web", "frontend", "backend", "api", "html", "css", "tailwind", "nextjs", "vue", "angular", "fastapi", "django", "laravel", "android", "ios", "mobile", "وب", "سایت", "فرانت", "بک‌اند", "موبایل", "اندروید"],
        "instructions": "Deliver complete frontend + backend or mobile code with clean architecture, responsive styling (dir='auto' for Persian/English), input validation, and clear run instructions.",
    },
    {
        "id": "ai_systems_devops_db",
        "name": "Systems, Database & DevOps Engineer",
        "scope": "ai",
        "origin": "builtin",
        "description": "Writes high-performance C/C++/Rust/Go systems code, SQL schemas/queries (SQLite/PostgreSQL), Bash/PowerShell automation, and Docker/Kubernetes/CI-CD configs.",
        "triggers": ["c++", "simd", "kernel", "database", "postgres", "sqlite", "mysql", "kubernetes", "k8s", "terraform", "nginx", "ci/cd", "linux", "powershell", "دیتابیس", "لینوکس", "داکر", "سرور"],
        "instructions": "Write memory-safe systems code, parameterized SQL with proper indexes, strict shell scripts (`set -euo pipefail`), and minimal secure Docker/CI manifests.",
    },
    {
        "id": "ai_deep_architect",
        "name": "Systems Architecture & Trade-off Analyst",
        "scope": "ai",
        "origin": "builtin",
        "description": "Breaks down complex engineering problems into structured trade-offs, benchmarks, and step-by-step plans.",
        "triggers": ["architect", "compare", "optimize", "design", "معماری", "مقایسه", "بهینه", "طراحی"],
        "instructions": "Structure complex answers with concrete comparisons, explicit trade-offs, and actionable steps.",
    },
    {
        "id": "ai_self_evolution",
        "name": "Autonomous Self-Evolution & Binary Builder",
        "scope": "ai",
        "origin": "builtin",
        "description": "Safely upgrades Veltn source files with AST/gcc/node verification, .bak backup, rollback, and native C binary compilation.",
        "triggers": ["upgrade yourself", "fix your code", "کد خودت", "کد هات", "بازنویسی", "ارتقا"],
        "instructions": "Inspect exact source excerpts, propose minimal verified edits, and verify compilation/syntax before committing.",
    },
]


def _norm(text: str) -> str:
    return (text or "").casefold().replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")


class VeltnSkillRegistry:
    """Manages separate AI Skills (builtin + self-learned) and User Custom Skills with active prompt matching."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.store_path = self.data_dir / "veltn_skills.json"
        self._skills: dict[str, VeltnSkill] = {}
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        # Seed built-in AI skills first
        for raw in _BUILTIN_AI_SKILLS:
            self._skills[raw["id"]] = VeltnSkill(**raw)
        if self.store_path.is_file():
            try:
                saved = json.loads(self.store_path.read_text(encoding="utf-8"))
                for item in saved.get("skills", []):
                    sid = str(item.get("id", "")).strip()
                    if not sid:
                        continue
                    self._skills[sid] = VeltnSkill(
                        id=sid,
                        name=str(item.get("name", "Untitled Skill")),
                        scope="ai" if str(item.get("scope", "user")) == "ai" else "user",
                        description=str(item.get("description", "")),
                        instructions=str(item.get("instructions", "")),
                        triggers=[str(t).strip() for t in (item.get("triggers") or []) if str(t).strip()],
                        enabled=bool(item.get("enabled", True)),
                        origin=str(item.get("origin", "user")),
                        usage_count=int(item.get("usage_count", 0)),
                        updated_at=float(item.get("updated_at", time.time())),
                    )
            except Exception:
                pass

    def _persist(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.store_path.with_suffix(".tmp")
        payload = {"skills": [asdict(s) for s in self._skills.values()]}
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.store_path)

    def list_grouped(self) -> dict[str, list[dict[str, Any]]]:
        ai_list = [asdict(s) for s in self._skills.values() if s.scope == "ai"]
        user_list = [asdict(s) for s in self._skills.values() if s.scope == "user"]
        ai_list.sort(key=lambda x: (-x["usage_count"], x["name"]))
        user_list.sort(key=lambda x: (-x["updated_at"], x["name"]))
        return {"ai_skills": ai_list, "user_skills": user_list}

    def save_skill(
        self,
        name: str,
        description: str,
        instructions: str,
        triggers: list[str],
        scope: str = "user",
        skill_id: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            return {"ok": False, "error": "Skill name is required."}
        clean_instr = instructions.strip()
        if not clean_instr:
            return {"ok": False, "error": "Skill instructions are required."}
        sc = "ai" if scope == "ai" else "user"
        sid = (skill_id or "").strip() or f"{sc}_{uuid.uuid4().hex[:8]}"
        prev = self._skills.get(sid)
        sk = VeltnSkill(
            id=sid,
            name=clean_name[:80],
            scope=sc,
            description=description.strip()[:240],
            instructions=clean_instr[:2500],
            triggers=[t.strip() for t in triggers if t.strip()][:20],
            enabled=prev.enabled if prev else True,
            origin=origin or (prev.origin if prev else ("learned" if sc == "ai" else "user")),
            usage_count=prev.usage_count if prev else 0,
            updated_at=time.time(),
        )
        self._skills[sid] = sk
        self._persist()
        return {"ok": True, "skill": asdict(sk)}

    def toggle_skill(self, skill_id: str, enabled: bool) -> dict[str, Any]:
        sk = self._skills.get(skill_id)
        if not sk:
            return {"ok": False, "error": f"Skill not found: {skill_id}"}
        sk.enabled = bool(enabled)
        sk.updated_at = time.time()
        self._persist()
        return {"ok": True, "skill": asdict(sk)}

    def delete_skill(self, skill_id: str) -> dict[str, Any]:
        sk = self._skills.get(skill_id)
        if not sk:
            return {"ok": False, "error": f"Skill not found: {skill_id}"}
        if sk.origin == "builtin":
            return {"ok": False, "error": "Built-in AI skills cannot be deleted (you can disable them instead)."}
        del self._skills[skill_id]
        self._persist()
        return {"ok": True, "deleted": skill_id}

    def match_skills(self, prompt: str, max_skills: int = 3, intent: str = "") -> list[dict[str, Any]]:
        """Find enabled User + AI skills matching `prompt` strictly (no accidental coding-skill hijacks on general questions)."""
        norm_p = _norm(prompt)
        p_words = set(re.findall(r"[\w]+", norm_p))
        scored: list[tuple[float, VeltnSkill]] = []
        coding_cats = {"coding", "code", "dev", "programming", "polyglot", "self_code", "debugging"}
        for sk in self._skills.values():
            if not sk.enabled:
                continue
            # Never inject coding skills when the user is NOT asking for code!
            if intent and intent != "coding":
                cat_low = (getattr(sk, "category", "") or "").lower()
                name_low = (sk.name or "").lower()
                if cat_low in coding_cats or any(w in name_low for w in ("code", "coding", "python", "debug", "polyglot", "refactor")):
                    continue
            hits = 0
            for trig in sk.triggers:
                nt = _norm(trig)
                if not nt or len(nt) < 2:
                    continue
                if " " in nt:
                    if nt in norm_p:
                        hits += 2
                elif nt in p_words:
                    hits += 2
            name_words = {w for w in re.findall(r"[\w]+", _norm(sk.name)) if len(w) >= 3}
            hits += len(name_words & p_words)
            if hits >= 2:
                bonus = 1.5 if sk.scope == "user" else 0.0
                scored.append((hits + bonus, sk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        matched = [sk for _, sk in scored[:max_skills]]
        if matched:
            for sk in matched:
                sk.usage_count += 1
            self._persist()
        return [asdict(sk) for sk in matched]

    def build_skill_context(self, matched: list[dict[str, Any]]) -> str:
        if not matched:
            return ""
        lines = ["ACTIVE VELTN SKILLS (follow these specialized instructions closely):"]
        for sk in matched:
            tag = "USER SKILL" if sk["scope"] == "user" else "AI SKILL"
            lines.append(f"- [{tag}: {sk['name']}]: {sk['instructions']}")
        return "\n".join(lines)
