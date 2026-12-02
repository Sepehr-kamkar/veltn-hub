"""Full-repository source inspection, selection, and verified edit/create staging for Veltn self-upgrade."""

import ast
import difflib
import json
import re
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules", "data",
    "dist", "build", ".pytest_cache", ".mypy_cache", ".ruff_cache",
}
ALLOWED_EXTS = {
    ".py", ".html", ".js", ".css", ".c", ".h", ".cpp",
    ".json", ".toml", ".md", ".sh", ".cmd", ".bat", ".txt", ".yaml", ".yml",
}
MAX_FILE_BYTES = 2_000_000

ALIASES = {
    "میکروفون": "microphone voice speech", "دانلود": "download setup",
    "مدل": "model backend router catalog", "چت": "chat query ui stream",
    "تسک": "task work warroom", "خروج": "quit shutdown lifecycle",
    "آموزش": "training model lab trainer", "ویندوز": "windows desktop launch",
    "فایل": "file knowledge", "راه انداز": "launcher lifecycle setup",
    "دانلود نش": "download retry online", "خطا": "error diagnostics",
    "ارور": "error diagnostics", "کند": "performance latency",
    "رابط": "ui dashboard index", "کدنویسی": "coding polyglot source repair",
    "تعمیر": "repair setup source", "ارتقاع": "upgrade self_code veltn_engine source repair",
    "ارتقا": "upgrade self_code veltn_engine source repair",
    "ابدیت": "upgrade update updater self_code veltn_engine",
    "آپدیت": "upgrade update updater self_code veltn_engine",
    "کد": "core veltn_engine orchestrator server index fusion",
    "سیستم": "core veltn_engine orchestrator server fusion",
    "هسته": "core veltn_engine veltn_fusion veltn_native orchestrator",
    "بررسی": "core veltn_engine orchestrator server index",
    "برسی": "core veltn_engine orchestrator server index",
    "ساختار": "core engine ui architecture",
    "معماری": "core engine ui veltn_engine veltn_fusion",
    "حافظه": "memory chronicle engram neuro_dna vectordb hipporag",
    "سرور": "ui server api", "آنلاین": "online model catalog",
    "انلاین": "online model catalog", "اسکیل": "skills veltn_skills",
    "دانش": "knowledge vectordb hipporag", "جستجو": "web search research",
    "خودت": "veltn_engine veltn_fusion source_repair updater",
    "صدا": "veltn_voice_tts voice tts speech language",
    "ویس": "veltn_voice_tts voice tts speech language",
    "زبان": "veltn_voice_tts detect_language_code veltn_intent",
    "فارسی": "veltn_voice_tts detect_language_code veltn_intent persian",
    "نصب": "veltn_action_executor requirements setup",
    "نسخه": "version veltn_action_executor",
}


def available_sources(root: Path) -> dict[str, Path]:
    """Recursively index ALL readable/editable source files across the entire Veltn repository."""
    root = root.resolve()
    if not (root / "pyproject.toml").is_file() and not (root / "core").is_dir():
        raise ValueError("Run Veltn from the extracted source release for full codebase access.")
    found: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts[:-1]):
            continue
        if path.name.endswith(".bak") or path.suffix.lower() not in ALLOWED_EXTS:
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES or not path.resolve().is_relative_to(root):
                continue
        except OSError:
            continue
        found[path.relative_to(root).as_posix()] = path
    return found


def build_repo_manifest(root: Path, max_entries: int = 140) -> str:
    """Return a prioritized compact map of Veltn files (core/veltn_*, ui/, engine/, memory/ first) so key modules are never truncated."""
    index = available_sources(root)
    def _prio(rel: str) -> tuple[int, str]:
        if rel.startswith("core/veltn_"):
            return (0, rel)
        if rel.startswith(("ui/", "engine/", "memory/", "core/")):
            return (1, rel)
        if rel.startswith(("Start_Veltn", "requirements", "pyproject")):
            return (2, rel)
        return (3, rel)
    ordered = sorted(index.keys(), key=_prio)
    shown = ordered[:max_entries]
    header = f"VELTN FULL CODEBASE MANIFEST ({len(index)} total files; showing {len(shown)} key paths):\n"
    return header + ", ".join(shown)


def select_sources(root: Path, goal: str, max_files: int = 8) -> dict[str, str]:
    expanded = goal.casefold().replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
    for word, aliases in ALIASES.items():
        if word in expanded:
            expanded += " " + aliases
    terms = set(re.findall(r"[\w]+", expanded)) - {"the", "and", "for", "this", "fix", "file", "error", "diagnostics"}
    ranked = []
    for relative, path in available_sources(root).items():
        content = path.read_text(encoding="utf-8", errors="replace")
        names = set(re.findall(r"[a-z0-9_]+", relative.casefold()))
        words = set(re.findall(r"[a-z0-9_]+", content[:60000].casefold()))
        score = 10 * len(terms & names) + len(terms & words)
        if score:
            ranked.append((score, relative, content))
    return {name: content for _, name, content in sorted(ranked, key=lambda item: (-item[0], item[1]))[:max_files]}


def resolve_model_selection(files: dict[str, Path], reply: str) -> dict[str, str]:
    cleaned = re.sub(r"<think(?:\s[^>]*)?>.*?</think>", "", reply, flags=re.I | re.S)
    array = re.search(r"\[[^\[\]]*\]", cleaned, flags=re.S)
    names = json.loads(array.group()) if array else []
    selected = {}
    for name in names:
        if isinstance(name, str) and name in files and name not in selected:
            selected[name] = files[name].read_text(encoding="utf-8", errors="replace")
            if len(selected) == 8:
                break
    return selected


def source_excerpt(content: str, goal: str, max_chars: int = 3600) -> str:
    if len(content) <= max_chars:
        return content
    terms = set(re.findall(r"[a-z0-9_]{3,}", goal.casefold()))
    for word, aliases in ALIASES.items():
        if word in goal:
            terms.update(aliases.split())
    lines = content.splitlines(keepends=True)
    if not lines:
        return ""
    anchor = max(range(len(lines)), key=lambda i: len(terms & set(re.findall(r"[a-z0-9_]+", lines[i].casefold().replace("_", " ")))))
    return "".join(lines[max(0, anchor - 12):anchor + 45])[:max_chars]


def stage_edit(root: Path, sources: dict[str, str], raw: str) -> tuple[str, bytes, str]:
    """Validate and stage an edit to ANY file in the repository (or creation of a new file)."""
    root = root.resolve()
    raw = re.sub(r"<think(?:\s[^>]*)?>.*?</think>", "", raw, flags=re.I | re.S).strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.I)
    search_pool = [fence_match.group(1).strip(), raw] if fence_match else [raw]

    def _normalize_edit_dict(obj: Any) -> dict[str, Any] | None:
        if isinstance(obj, list):
            for item in obj:
                norm = _normalize_edit_dict(item)
                if norm is not None:
                    return norm
            return None
        if not isinstance(obj, dict):
            return None
        file_val = obj.get("file") or obj.get("path") or obj.get("filepath") or obj.get("target")
        if not isinstance(file_val, str) or not file_val.strip():
            return None
        old_val = obj.get("old")
        if old_val is None:
            for k in ("search", "find", "before", "original"):
                if k in obj:
                    old_val = obj[k]
                    break
        new_val = obj.get("new")
        if new_val is None:
            for k in ("replace", "after", "updated", "replacement"):
                if k in obj:
                    new_val = obj[k]
                    break
        content_val = obj.get("content")
        if content_val is None:
            for k in ("code", "body"):
                if k in obj:
                    content_val = obj[k]
                    break
        if isinstance(old_val, str) and isinstance(new_val, str):
            return {"file": file_val, "old": old_val, "new": new_val}
        if isinstance(content_val, str):
            return {"file": file_val, "content": content_val, "create": bool(obj.get("create", False))}
        return None

    decoder = json.JSONDecoder()
    edit = None
    for blob in search_pool:
        for start in (match.start() for match in re.finditer(r"[\{\[]", blob)):
            try:
                candidate_obj, _ = decoder.raw_decode(blob[start:])
            except ValueError:
                continue
            norm = _normalize_edit_dict(candidate_obj)
            if norm is not None:
                edit = norm
                break
        if edit is not None:
            break
    if not isinstance(edit, dict):
        raise ValueError("The model did not return a valid edit JSON object.")
    name = edit.get("file")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing target file path in edit.")
    name = name.strip().lstrip("/").replace("\\", "/")
    target = (root / name).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Target path escapes the Veltn repository root.")

    # Allow creating or replacing a full file inside the repo when `content` is supplied
    if isinstance(edit.get("content"), str) and ("old" not in edit or edit.get("create")):
        candidate = edit["content"]
        if target.suffix == ".py":
            ast.parse(candidate, filename=name)
        elif target.suffix == ".json":
            json.loads(candidate)
        orig_lines = target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if target.is_file() else []
        patch = "".join(difflib.unified_diff(orig_lines, candidate.splitlines(keepends=True), fromfile=("a/" + name if orig_lines else "/dev/null"), tofile="b/" + name))
        return name, patch.encode("utf-8"), candidate

    old, new = edit.get("old"), edit.get("new")
    if not isinstance(old, str) or not isinstance(new, str):
        raise ValueError("The edit did not provide valid old/new replacement text.")
    if name in sources:
        text = sources[name]
    elif target.is_file():
        text = target.read_text(encoding="utf-8", errors="replace")
        sources[name] = text
    else:
        raise ValueError(f"Target file `{name}` does not exist in the Veltn repository.")

    if not old.strip() or old == new:
        raise ValueError("The proposed edit does not match one unique location.")
    candidate = ""
    if text.count(old) == 1:
        candidate = text.replace(old, new, 1)
    else:
        norm_old = old.replace("\r\n", "\n").strip()
        if norm_old and text.count(norm_old) == 1:
            candidate = text.replace(norm_old, new, 1)
        else:
            # Trailing-whitespace tolerant line-span matching for real LLM outputs
            t_lines = text.splitlines(keepends=True)
            o_lines = [ln.rstrip() for ln in old.replace("\r\n", "\n").splitlines()]
            while o_lines and not o_lines[0]:
                o_lines.pop(0)
            while o_lines and not o_lines[-1]:
                o_lines.pop()
            hits = []
            if o_lines and len(o_lines) <= len(t_lines):
                t_norm = [ln.rstrip() for ln in t_lines]
                n_o = len(o_lines)
                for idx in range(len(t_lines) - n_o + 1):
                    if t_norm[idx:idx + n_o] == o_lines:
                        hits.append(idx)
            if len(hits) == 1:
                i0 = hits[0]
                rep = new if new.endswith("\n") else (new + "\n")
                candidate = "".join(t_lines[:i0]) + rep + "".join(t_lines[i0 + len(o_lines):])
            else:
                # Indentation-normalized line-span matching (preserves file's base indentation)
                s_o = [ln.strip() for ln in old.replace("\r\n", "\n").splitlines() if ln.strip()]
                s_hits = []
                if s_o and len(s_o) <= len(t_lines):
                    t_stripped = [ln.strip() for ln in t_lines]
                    n_so = len(s_o)
                    for idx in range(len(t_lines) - n_so + 1):
                        if t_stripped[idx:idx + n_so] == s_o:
                            s_hits.append(idx)
                if len(s_hits) == 1:
                    i0 = s_hits[0]
                    orig_indent = len(t_lines[i0]) - len(t_lines[i0].lstrip(" \t"))
                    orig_prefix = t_lines[i0][:orig_indent]
                    new_lines_raw = new.replace("\r\n", "\n").splitlines()
                    non_empty_indents = [len(l) - len(l.lstrip(" \t")) for l in new_lines_raw if l.strip()]
                    min_new_indent = min(non_empty_indents) if non_empty_indents else 0
                    reindented = [
                        (orig_prefix + l[min_new_indent:] if l.strip() else "")
                        for l in new_lines_raw
                    ]
                    rep = "\n".join(reindented) + "\n"
                    candidate = "".join(t_lines[:i0]) + rep + "".join(t_lines[i0 + len(s_o):])
                else:
                    raise ValueError("The proposed edit does not match one unique location.")
    if target.read_text(encoding="utf-8", errors="replace") != text:
        raise ValueError("The source changed during review. Run the request again.")
    if target.suffix == ".py":
        ast.parse(candidate, filename=name)
    elif target.suffix == ".json":
        json.loads(candidate)
    patch = "".join(difflib.unified_diff(text.splitlines(keepends=True), candidate.splitlines(keepends=True),
                                        fromfile="a/" + name, tofile="b/" + name))
    return name, patch.encode("utf-8"), candidate


def apply_verified_edit(
    root: Path,
    name: str,
    candidate: str,
    *,
    original_text: str | None = None,
    actor_username: str = "admin",
    supervisor: Any = None,
    firewall: Any = None,
    verify_fn: Any = None,
    enforce_permission: bool = True,
    settings: Any = None,
) -> dict[str, Any]:
    """Centralized, policy-gated source write with .bak backup, syntax verification, and automatic rollback."""
    root = root.resolve()
    target = (root / name).resolve()
    if not target.is_relative_to(root):
        return {"ok": False, "file": name, "error": "Target path escapes repository root."}

    if enforce_permission:
        try:
            from core.veltn_settings import VeltnGlobalSettings
            _gs = settings if settings is not None else VeltnGlobalSettings(root / ".veltn_data")
            if not _gs.is_allowed("allow_auto_self_upgrade", default=True):
                if supervisor is not None:
                    supervisor.record_audit("self_repair_permission_denied", {"file": name, "actor": actor_username})
                return {"ok": False, "file": name, "error": "Self-edit is disabled in Permission Center (allow_auto_self_upgrade=False)."}
        except Exception:
            pass
    if supervisor is not None and getattr(supervisor, "policy", None) is not None:
        policy = supervisor.policy
        if getattr(policy, "block_self_modification", False):
            supervisor.record_audit("self_repair_policy_denied", {"file": name, "actor": actor_username})
            return {"ok": False, "file": name, "error": "Self-modification blocked by DeploymentPolicy."}

    if firewall is not None and hasattr(firewall, "inspect_code"):
        try:
            judgement = firewall.inspect_code(candidate)
            if not judgement.allowed:
                if supervisor is not None:
                    supervisor.record_audit("self_repair_firewall_blocked", {"file": name, "reason": judgement.reason})
                return {"ok": False, "file": name, "error": f"Firewall blocked edit: {judgement.reason}"}
        except Exception:
            pass

    existed = target.is_file()
    prev_text = original_text if original_text is not None else (target.read_text(encoding="utf-8", errors="replace") if existed else "")
    target.parent.mkdir(parents=True, exist_ok=True)
    bak = target.with_suffix(target.suffix + ".bak")
    if existed:
        bak.write_text(prev_text, encoding="utf-8")
    target.write_text(candidate, encoding="utf-8")

    verified_ok = True
    verify_detail = "syntax_verified"
    try:
        if target.suffix == ".py":
            ast.parse(candidate, filename=name)
        elif target.suffix == ".json":
            json.loads(candidate)
        if verify_fn is not None:
            verified_ok, verify_detail = verify_fn(target)
    except Exception as exc:
        verified_ok = False
        verify_detail = f"VerificationError: {exc}"

    if not verified_ok:
        if existed:
            target.write_text(prev_text, encoding="utf-8")
        else:
            target.unlink(missing_ok=True)
        if supervisor is not None:
            supervisor.record_audit("autonomous_self_upgrade_rolled_back", {"file": name, "reason": verify_detail})
        return {
            "ok": False,
            "rolled_back": True,
            "file": name,
            "error": f"Verification failed ({verify_detail}); automatically rolled back to previous version.",
        }

    if supervisor is not None:
        supervisor.record_audit(
            "autonomous_self_upgrade_applied",
            {"file": name, "actor": actor_username, "backup": bak.name, "verify": verify_detail},
        )
    return {
        "ok": True,
        "rolled_back": False,
        "file": name,
        "backup": bak.name,
        "verify_detail": verify_detail,
    }
