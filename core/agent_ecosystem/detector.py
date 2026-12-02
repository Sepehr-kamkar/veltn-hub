"""Veltn Core v1.0.1 — Package Format Detector, SKILL.md Progressive Disclosure, Categorizer & Dependency Analyzer (/core/agent_ecosystem/detector.py)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

ENTERPRISE_CATEGORIES: tuple[str, ...] = (
    "Software Development",
    "Coding & Debugging",
    "System Administration",
    "Linux & Windows",
    "Cybersecurity",
    "Research & Analysis",
    "Data Science",
    "Machine Learning",
    "Business Intelligence",
    "SEO & Marketing",
    "Content Creation",
    "Document Processing",
    "Image & Media",
    "Automation",
    "Networking",
    "DevOps & Cloud",
    "Productivity",
    "Custom",
)

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Software Development": ("software", "architecture", "sdk", "api", "backend", "frontend", "fullstack", "react", "fastapi", "django", "توسعه نرم"),
    "Coding & Debugging": ("code", "coding", "debug", "refactor", "lint", "test", "pytest", "unittest", "bug", "compiler", "کدنویسی", "دیباگ"),
    "System Administration": ("sysadmin", "systemd", "service", "registry", "cron", "daemon", "admin", "مدیریت سیستم"),
    "Linux & Windows": ("linux", "ubuntu", "debian", "bash", "powershell", "windows", "wsl", "winget", "لینوکس", "ویندوز"),
    "Cybersecurity": ("security", "audit", "pentest", "vulnerability", "cve", "firewall", "malware", "owasp", "threat", "امنیت"),
    "Research & Analysis": ("research", "analysis", "literature", "synthesis", "citation", "benchmark", "investigate", "تحقیق", "تحلیل"),
    "Data Science": ("data", "pandas", "sql", "csv", "analytics", "statistics", "jupyter", "visualization", "دیتا"),
    "Machine Learning": ("machine learning", "ml", "pytorch", "tensorflow", "llm", "rag", "embedding", "fine-tune", "lora", "whisper", "هوش مصنوعی"),
    "Business Intelligence": ("bi", "kpi", "dashboard", "revenue", "finance", "forecast", "executive", "erp", "crm", "هوش تجاری"),
    "SEO & Marketing": ("seo", "marketing", "keyword", "backlink", "campaign", "conversion", "ads", "بازاریابی", "سئو"),
    "Content Creation": ("content", "blog", "copywriting", "story", "script", "social media", "newsletter", "تولید محتوا"),
    "Document Processing": ("pdf", "docx", "word", "excel", "xlsx", "pptx", "slides", "ocr", "markdown", "latex", "سند", "اسناد"),
    "Image & Media": ("image", "video", "audio", "ffmpeg", "pillow", "tts", "stt", "voice", "media", "تصویر", "صوت"),
    "Automation": ("automation", "workflow", "pipeline", "schedule", "bot", "trigger", "scrape", "اتوماسیون"),
    "Networking": ("network", "dns", "http", "tcp", "tls", "ssl", "proxy", "vpn", "websocket", "شبکه"),
    "DevOps & Cloud": ("docker", "kubernetes", "k8s", "ci/cd", "terraform", "aws", "gcp", "azure", "helm", "devops", "داکر"),
    "Productivity": ("productivity", "calendar", "email", "notes", "task", "planner", "summary", "بهره‌وری"),
}

_RECOGNIZED_FILENAMES = {
    "SKILL.md", "AGENTS.md", "CLAUDE.md", "SOUL.md", "SYSTEM.md",
    "MEMORY.md", "TOOLS.md", "agent.yaml", "agent.yml", "agent.json",
    "manifest.json", "workflow.yaml", "workflow.yml", "workflow.json",
    "mcp.json", "mcp_servers.json",
}


def unwrap_package_root(extracted_dir: Path, max_depth: int = 3) -> Path:
    """Unwrap a single nested top-level directory (common in GitHub zipballs & ZIP exports)."""
    cur = extracted_dir.resolve()
    for _ in range(max_depth):
        entries = [e for e in cur.iterdir() if e.name not in ("__MACOSX", ".DS_Store")]
        if len(entries) == 1 and entries[0].is_dir():
            # Stop unwrapping if current dir already contains recognized manifests
            if any((cur / fn).is_file() for fn in _RECOGNIZED_FILENAMES):
                break
            cur = entries[0]
        else:
            break
    return cur


def _parse_simple_yaml(raw: str) -> dict[str, Any]:
    """Dependency-free lightweight YAML parser for frontmatter, agent.yaml, and workflow.yaml."""
    try:
        import yaml  # type: ignore[import-not-found]
        loaded = yaml.safe_load(raw)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass

    result: dict[str, Any] = {}
    current_key: Optional[str] = None
    current_list: Optional[list[Any]] = None
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_key is not None:
            val = stripped[2:].strip().strip("\"'")
            if current_list is None:
                current_list = []
                result[current_key] = current_list
            current_list.append(val)
            continue
        if ":" in stripped and not line.startswith("  "):
            current_list = None
            k, _, v = stripped.partition(":")
            key = k.strip()
            val_s = v.strip()
            current_key = key
            if not val_s:
                result[key] = {}
            elif val_s.startswith("[") and val_s.endswith("]"):
                result[key] = [x.strip().strip("\"'") for x in val_s[1:-1].split(",") if x.strip()]
            elif val_s.lower() in ("true", "false"):
                result[key] = val_s.lower() == "true"
            else:
                result[key] = val_s.strip("\"'")
    return result


def parse_skill_frontmatter(skill_md_path: Path) -> dict[str, Any]:
    """Parse Agent Skills Standard SKILL.md YAML frontmatter and validate required fields (name, description)."""
    text = skill_md_path.read_text(encoding="utf-8", errors="replace")
    m = re.match(r"^\s*---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)(.*)", text, flags=re.DOTALL)
    frontmatter: dict[str, Any] = {}
    body = text
    has_frontmatter = False
    if m:
        has_frontmatter = True
        frontmatter = _parse_simple_yaml(m.group(1))
        body = m.group(2).strip()

    name = str(frontmatter.get("name") or "").strip()
    description = str(frontmatter.get("description") or "").strip()
    errors: list[str] = []
    if not has_frontmatter:
        errors.append("Missing YAML frontmatter block (--- ... ---) in SKILL.md.")
    if not name:
        errors.append("Missing required 'name' field in SKILL.md frontmatter.")
    if not description:
        errors.append("Missing required 'description' field in SKILL.md frontmatter.")

    allowed_tools_raw = frontmatter.get("allowed-tools") or frontmatter.get("allowed_tools") or []
    if isinstance(allowed_tools_raw, str):
        allowed_tools = [t.strip() for t in re.split(r"[,\s]+", allowed_tools_raw) if t.strip()]
    elif isinstance(allowed_tools_raw, list):
        allowed_tools = [str(t).strip() for t in allowed_tools_raw if str(t).strip()]
    else:
        allowed_tools = []

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "name": name or skill_md_path.parent.name,
        "description": description,
        "license": str(frontmatter.get("license") or ""),
        "compatibility": str(frontmatter.get("compatibility") or ""),
        "metadata": frontmatter.get("metadata") if isinstance(frontmatter.get("metadata"), dict) else {},
        "allowed_tools": allowed_tools,
        "body_chars": len(body),
    }


def load_skill_stage2(skill_dir: Path) -> str:
    """Progressive Disclosure Stage 2: load SKILL.md instructions only when a relevant task activates the skill."""
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return ""
    text = skill_md.read_text(encoding="utf-8", errors="replace")
    m = re.match(r"^\s*---\s*\r?\n.*?\r?\n---\s*(?:\r?\n|$)(.*)", text, flags=re.DOTALL)
    return (m.group(1) if m else text).strip()


def load_skill_stage3(skill_dir: Path, resource_rel_paths: Optional[list[str]] = None) -> dict[str, str]:
    """Progressive Disclosure Stage 3: load references/, assets/, or scripts/ lazily only when needed."""
    skill_dir = skill_dir.resolve()
    loaded: dict[str, str] = {}
    allowed_roots = ("references", "assets", "scripts")
    if resource_rel_paths:
        for rel in resource_rel_paths:
            clean_rel = rel.replace("\\", "/").lstrip("/")
            if not any(clean_rel.startswith(r + "/") for r in allowed_roots):
                continue
            target = (skill_dir / clean_rel).resolve()
            if target.is_relative_to(skill_dir) and target.is_file():
                loaded[clean_rel] = target.read_text(encoding="utf-8", errors="replace")[:32_000]
        return loaded

    for sub in allowed_roots:
        sub_dir = skill_dir / sub
        if sub_dir.is_dir():
            for p in sorted(sub_dir.rglob("*"))[:20]:
                if p.is_file():
                    rel = p.relative_to(skill_dir).as_posix()
                    loaded[rel] = p.read_text(encoding="utf-8", errors="replace")[:16_000]
    return loaded


def categorize_package(
    name: str,
    description: str,
    metadata_categories: Optional[list[str]] = None,
    extra_text: str = "",
) -> list[str]:
    """Automatic multi-category classification: metadata first, keyword/AI-assisted second."""
    chosen: list[str] = []
    valid_map = {c.lower(): c for c in ENTERPRISE_CATEGORIES}

    for mc in metadata_categories or []:
        norm = str(mc).strip().lower()
        if norm in valid_map and valid_map[norm] not in chosen:
            chosen.append(valid_map[norm])

    haystack = f"{name} {description} {extra_text}".lower()
    scores: list[tuple[int, str]] = []
    for cat, kws in _CATEGORY_KEYWORDS.items():
        if cat in chosen:
            continue
        hits = sum(1 for kw in kws if kw in haystack)
        if hits > 0:
            scores.append((hits, cat))
    scores.sort(key=lambda x: (-x[0], x[1]))
    for _, cat in scores[:3]:
        if cat not in chosen:
            chosen.append(cat)

    if not chosen:
        chosen.append("Custom")
    return chosen[:4]


def analyze_dependencies(pkg_dir: Path) -> dict[str, Any]:
    """Detect Python, Node.js, binary, model, and API dependencies + simple version conflict checks."""
    pkg_dir = pkg_dir.resolve()
    python_deps: list[str] = []
    node_deps: list[str] = []
    binary_deps: list[str] = []
    model_deps: list[str] = []
    api_deps: list[str] = []
    conflicts: list[str] = []

    req_txt = pkg_dir / "requirements.txt"
    if req_txt.is_file():
        for ln in req_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            clean = ln.split("#", 1)[0].strip()
            if clean:
                python_deps.append(clean)

    pkg_json = pkg_dir / "package.json"
    if pkg_json.is_file():
        try:
            pj = json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore"))
            for section in ("dependencies", "devDependencies"):
                if isinstance(pj.get(section), dict):
                    for k, v in pj[section].items():
                        node_deps.append(f"{k}@{v}")
        except Exception:
            pass

    for mf in ("manifest.json", "agent.json"):
        mp = pkg_dir / mf
        if mp.is_file():
            try:
                md = json.loads(mp.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(md.get("dependencies"), dict):
                    python_deps.extend(str(x) for x in md["dependencies"].get("python", []))
                    node_deps.extend(str(x) for x in md["dependencies"].get("node", []))
                    binary_deps.extend(str(x) for x in md["dependencies"].get("binaries", []))
                    model_deps.extend(str(x) for x in md["dependencies"].get("models", []))
                    api_deps.extend(str(x) for x in md["dependencies"].get("apis", []))
                elif isinstance(md.get("dependencies"), list):
                    python_deps.extend(str(x) for x in md["dependencies"])
                if isinstance(md.get("supported_models"), list):
                    model_deps.extend(str(x) for x in md["supported_models"])
            except Exception:
                pass

    # Detect duplicate Python packages with different version pins
    seen_pkgs: dict[str, str] = {}
    for spec in python_deps:
        pkg_name = re.split(r"[=<>!~\[ ]", spec, maxsplit=1)[0].strip().lower()
        if not pkg_name:
            continue
        if pkg_name in seen_pkgs and seen_pkgs[pkg_name] != spec:
            conflicts.append(f"Conflicting Python requirement for '{pkg_name}': '{seen_pkgs[pkg_name]}' vs '{spec}'")
        else:
            seen_pkgs[pkg_name] = spec

    return {
        "python": list(dict.fromkeys(python_deps)),
        "node": list(dict.fromkeys(node_deps)),
        "binaries": list(dict.fromkeys(binary_deps)),
        "models": list(dict.fromkeys(model_deps)),
        "apis": list(dict.fromkeys(api_deps)),
        "conflicts": conflicts,
        "requires_isolated_env": bool(python_deps or node_deps),
    }


def inspect_extracted_package(extracted_dir: Path, *, fallback_name: str = "package") -> dict[str, Any]:
    """Detect package standard, type, metadata, skills, workflows, categories, and dependencies."""
    root = unwrap_package_root(extracted_dir)
    top_files = {p.name for p in root.iterdir() if p.is_file()}
    all_skill_mds = sorted(root.rglob("SKILL.md"))

    standards: list[str] = []
    detected_types: set[str] = set()
    name = fallback_name
    description = ""
    author = "Unknown"
    version = "1.0.1"
    license_str = ""
    capabilities: list[str] = []
    supported_models: list[str] = []
    meta_categories: list[str] = []
    validation_errors: list[str] = []
    parsed_skills: list[dict[str, Any]] = []
    workflow_spec: Optional[dict[str, Any]] = None

    # 1. Agent Skills Standard (SKILL.md)
    if all_skill_mds:
        standards.append("agent_skills_standard")
        detected_types.add("skill")
        for smd in all_skill_mds[:25]:
            ps = parse_skill_frontmatter(smd)
            ps["rel_dir"] = smd.parent.relative_to(root).as_posix()
            parsed_skills.append(ps)
            if not ps["valid"]:
                validation_errors.extend(ps["errors"])
            capabilities.extend(ps.get("allowed_tools", []))
        primary = parsed_skills[0]
        if primary.get("name"):
            name = primary["name"]
        if primary.get("description"):
            description = primary["description"]
        if primary.get("license"):
            license_str = primary["license"]

    # 2. Structured agent / manifest JSON or YAML
    for mf_name in ("agent.json", "manifest.json", "agent.yaml", "agent.yml"):
        mp = root / mf_name
        if mp.is_file():
            standards.append("omniedge_agent_manifest" if mf_name.startswith("agent.") else "package_manifest")
            detected_types.add("agent")
            raw = mp.read_text(encoding="utf-8", errors="ignore")
            data = json.loads(raw) if mp.suffix == ".json" else _parse_simple_yaml(raw)
            if isinstance(data, dict):
                name = str(data.get("name") or name)
                description = str(data.get("description") or description)
                author = str(data.get("author") or author)
                version = str(data.get("version") or version)
                license_str = str(data.get("license") or license_str)
                if isinstance(data.get("capabilities"), list):
                    capabilities.extend(str(c) for c in data["capabilities"])
                if isinstance(data.get("supported_models"), list):
                    supported_models.extend(str(m) for m in data["supported_models"])
                if isinstance(data.get("categories"), list):
                    meta_categories.extend(str(c) for c in data["categories"])
                if data.get("type") in ("agent", "skill", "instruction_set", "workflow", "tool_integration", "knowledge_package"):
                    detected_types.add(str(data["type"]))
            break

    # 3. Workflow packages (workflow.yaml / workflow.json)
    for wf_name in ("workflow.yaml", "workflow.yml", "workflow.json"):
        wp = root / wf_name
        if wp.is_file():
            standards.append("workflow_package")
            detected_types.add("workflow")
            raw = wp.read_text(encoding="utf-8", errors="ignore")
            workflow_spec = json.loads(raw) if wp.suffix == ".json" else _parse_simple_yaml(raw)
            if isinstance(workflow_spec, dict):
                name = str(workflow_spec.get("name") or name)
                description = str(workflow_spec.get("description") or description)
            break

    # 4. Instruction packages (AGENTS.md, CLAUDE.md, SOUL.md, SYSTEM.md, MEMORY.md, TOOLS.md)
    instr_files = [fn for fn in ("AGENTS.md", "CLAUDE.md", "SOUL.md", "SYSTEM.md", "MEMORY.md", "TOOLS.md") if fn in top_files]
    if not instr_files:
        for special_sub in (".claude", ".codex", ".github/agents", "agents", "prompts"):
            if (root / special_sub).is_dir() and list((root / special_sub).rglob("*.md")):
                standards.append("nested_agent_repo")
                detected_types.add("agent")
                break
    if instr_files:
        if "AGENTS.md" in instr_files:
            standards.append("agents_md_standard")
        if "CLAUDE.md" in instr_files:
            standards.append("claude_code_standard")
        if not ("agent" in detected_types or "skill" in detected_types):
            detected_types.add("instruction_set")
        if not description:
            first_md = (root / instr_files[0]).read_text(encoding="utf-8", errors="ignore")
            for ln in first_md.splitlines():
                s = ln.strip().lstrip("#").strip()
                if len(s) >= 8:
                    description = s[:240]
                    break

    # 5. MCP tool server manifests
    for mcp_fn in ("mcp.json", "mcp_servers.json"):
        if mcp_fn in top_files:
            standards.append("mcp_tool_manifest")
            detected_types.add("tool_integration")

    # 6. Reference / Knowledge packages (do NOT treat random Markdown as executable agent!)
    if not detected_types:
        md_files = list(root.glob("*.md"))
        if md_files and any(f.name.lower() in ("readme.md", "knowledge.md", "guide.md") for f in md_files):
            detected_types.add("knowledge_package")
            standards.append("reference_knowledge")
        else:
            detected_types.add("unknown")

    if len(detected_types) > 1:
        package_type = "mixed"
    else:
        package_type = next(iter(detected_types))

    deps = analyze_dependencies(root)
    categories = categorize_package(name, description, meta_categories, extra_text=" ".join(capabilities + standards))

    compatible = package_type != "unknown" and len(validation_errors) == 0
    compatibility_status = "compatible" if compatible else ("invalid_format" if validation_errors else "unknown_format")

    return {
        "package_root": str(root),
        "name": name,
        "description": description or f"Imported {package_type} package ({name})",
        "author": author,
        "version": version,
        "license": license_str or "Unspecified",
        "package_type": package_type,
        "standards": standards,
        "categories": categories,
        "capabilities": sorted(set(capabilities)),
        "supported_models": sorted(set(supported_models)) or ["default", "local", "online"],
        "dependencies": deps,
        "skills": parsed_skills,
        "workflow_spec": workflow_spec,
        "recognized_files": sorted(top_files & _RECOGNIZED_FILENAMES),
        "compatibility_status": compatibility_status,
        "validation_errors": validation_errors,
    }
