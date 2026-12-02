"""Veltn RTK-Inspired Token-Compression & CLI Proxy Engine (v1.1.3).

Implements the core architectural principles of rtk-ai/rtk (Rust Token Killer):
  1. Six-Phase Lifecycle: PARSE -> ROUTE -> EXECUTE -> FILTER -> RETURN -> TRACK
  2. Exit Code Preservation: never swallows non-zero exit codes.
  3. Fail-Safe Graceful Degradation: filter exceptions fall back to raw output.
  4. Transparent Proxy: unknown commands pass through unchanged (0% reduction).
  5. Multi-Strategy Output Compression (60-90%+ reduction on dev CLI outputs):
     - Progress & ANSI escape stripping (pip, npm, pnpm, yarn, cargo, wget, curl)
     - Git stats extraction (git status, git log, git diff)
     - Test failure focus state-machine (pytest, unittest, vitest, jest, cargo test, go test)
     - Linter & search grouping by file/rule (ruff, eslint, flake8, mypy, tsc, grep, rg)
     - Log deduplication (repeated lines collapsed with xN counts)
     - JSON structure/schema extraction (keys + types, stripping bulky leaf values)
     - Directory tree compression (ls, dir, find, tree)
     - Code filtering (none / minimal comment strip / aggressive body strip)
     - 8-stage declarative custom filter rules (rtk_filters.json)
  6. Content-Addressed Gzip SQLite Recall Store (rtk_recall.db) for zero-rerun raw recovery.
  7. SQLite Token-Savings Analytics (rtk_tracking.db, ceil(chars/4), 90-day retention, `gain`).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~]|\][^\x07]*\x07)")
ENV_PREFIX_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*=(?:\"[^\"]*\"|'[^']*'|\S+)\s+)+")
HISTORY_RETENTION_DAYS = 90
_NATIVE_KERNEL_REF: Any = None


def bind_native_kernel(native_core: Any) -> None:
    global _NATIVE_KERNEL_REF
    _NATIVE_KERNEL_REF = native_core


def estimate_tokens(text: str) -> int:
    """Estimate token count using native C ABI 1300 UTF-8 estimator (or ceil(len/4) fallback)."""
    if not text:
        return 0
    if _NATIVE_KERNEL_REF is not None and getattr(_NATIVE_KERNEL_REF, "compiled", False):
        try:
            return int(_NATIVE_KERNEL_REF.estimate_tokens_utf8(text))
        except Exception:
            pass
    return int(math.ceil(len(text) / 4.0))


def strip_ansi(text: str) -> str:
    """Remove ANSI escape codes and collapse \r progress bars via C ABI 1300 (or Python fallback)."""
    if not text:
        return ""
    if _NATIVE_KERNEL_REF is not None and getattr(_NATIVE_KERNEL_REF, "compiled", False):
        try:
            return str(_NATIVE_KERNEL_REF.rtk_strip_ansi(text))
        except Exception:
            pass
    cleaned = ANSI_ESCAPE_RE.sub("", text)
    # Collapse \r progress bar updates within each line
    out_lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        if "\r" in raw_line:
            parts = [p for p in raw_line.split("\r") if p.strip()]
            out_lines.append(parts[-1] if parts else "")
        else:
            out_lines.append(raw_line)
    return "\n".join(out_lines)


def _normalize_command(cmd: str) -> tuple[str, list[str]]:
    """Strip env prefixes and normalize executable basename for routing."""
    s = (cmd or "").strip()
    s = ENV_PREFIX_RE.sub("", s).strip()
    if not s:
        return "", []
    tokens = s.split()
    exe = os.path.basename(tokens[0]).lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]
    if exe == "rtk" and len(tokens) > 1:
        tokens = tokens[1:]
        exe = os.path.basename(tokens[0]).lower()
        if exe.endswith(".exe"):
            exe = exe[:-4]
    return exe, tokens


# ---------------------------------------------------------------------------
# Strategy 1: Git Stats Extraction
# ---------------------------------------------------------------------------
def filter_git_output(text: str, tokens: list[str]) -> str:
    sub = tokens[1].lower() if len(tokens) > 1 else ""
    lines = [l for l in strip_ansi(text).splitlines() if l.strip()]
    if not lines:
        return ""

    if sub == "status":
        branch = ""
        modified, added, deleted, untracked = [], [], [], []
        for l in lines:
            if l.startswith("On branch ") or l.startswith("## "):
                branch = l.replace("On branch ", "").replace("## ", "").strip()
            elif re.match(r"^\s*modified:\s+", l) or re.match(r"^[ M]M\s+", l):
                modified.append(re.sub(r"^\s*(?:modified:|[ M]M)\s+", "", l).strip())
            elif re.match(r"^\s*new file:\s+", l) or re.match(r"^[ A]A\s+", l):
                added.append(re.sub(r"^\s*(?:new file:|[ A]A)\s+", "", l).strip())
            elif re.match(r"^\s*deleted:\s+", l) or re.match(r"^[ D]D\s+", l):
                deleted.append(re.sub(r"^\s*(?:deleted:|[ D]D)\s+", "", l).strip())
            elif l.startswith("?? "):
                untracked.append(l[3:].strip())
        parts = [f"branch: {branch or 'detached'}"]
        if modified:
            parts.append(f"M:{len(modified)} ({', '.join(modified[:6])}{'…' if len(modified) > 6 else ''})")
        if added:
            parts.append(f"A:{len(added)} ({', '.join(added[:6])}{'…' if len(added) > 6 else ''})")
        if deleted:
            parts.append(f"D:{len(deleted)}")
        if untracked:
            parts.append(f"?:{len(untracked)} ({', '.join(untracked[:6])}{'…' if len(untracked) > 6 else ''})")
        if len(parts) == 1:
            parts.append("clean")
        return "git status | " + " | ".join(parts)

    if sub == "diff":
        files: list[str] = []
        adds = 0
        dels = 0
        hunks: list[str] = []
        for l in lines:
            if l.startswith("diff --git "):
                m = re.search(r" b/(.+)$", l)
                if m:
                    files.append(m.group(1))
            elif l.startswith("+++ ") or l.startswith("--- "):
                continue
            elif l.startswith("+"):
                adds += 1
            elif l.startswith("-"):
                dels += 1
            elif l.startswith("@@ "):
                hunks.append(l[:90])
        if not files:
            return "\n".join(lines[:30])
        summary = [f"git diff: {len(files)} file(s), +{adds}/-{dels}"]
        summary.extend(f"  • {f}" for f in files[:20])
        if len(files) > 20:
            summary.append(f"  … +{len(files) - 20} more files")
        if hunks:
            summary.append(f"hunks: {len(hunks)}")
        return "\n".join(summary)

    if sub == "log":
        commits: list[str] = []
        cur_hash = ""
        for l in lines:
            m = re.match(r"^commit\s+([0-9a-f]{7,40})", l)
            if m:
                cur_hash = m.group(1)[:8]
            elif cur_hash and not l.startswith(("Author:", "Date:", "Merge:")):
                commits.append(f"{cur_hash} {l.strip()[:90]}")
                cur_hash = ""
            elif re.match(r"^[0-9a-f]{7,12}\s+\S+", l):
                commits.append(l[:100])
        if commits:
            head = commits[:15]
            extra = f"\n… +{len(commits) - 15} more commits" if len(commits) > 15 else ""
            return f"git log ({len(commits)} commits):\n" + "\n".join(head) + extra

    return filter_dedup_logs(text)


# ---------------------------------------------------------------------------
# Strategy 2: Test Failure Focus (State Machine)
# ---------------------------------------------------------------------------
def filter_test_output(text: str, exit_code: int = 0) -> str:
    clean = strip_ansi(text)
    lines = clean.splitlines()
    if not lines:
        return ""

    # Detect unittest / pytest / cargo / go / vitest summaries & failures
    summary_lines: list[str] = []
    failure_blocks: list[str] = []
    in_fail = False
    for line in lines:
        st = line.strip()
        if re.match(r"^(={5,}\s*(FAILURES|ERRORS)|FAIL:|ERROR:|FAILED\b|--- FAIL:|✗|×)", st):
            in_fail = True
            failure_blocks.append(line)
            continue
        if re.match(r"^(Ran \d+ tests?|OK$|FAILED \(|\d+ passed|\d+ failed|test result:|Tests:|PASS\b|FAIL\b)", st):
            summary_lines.append(st)
            if st == "OK" or st.startswith("Ran "):
                in_fail = False
            continue
        if in_fail:
            if re.match(r"^-{20,}$", st) and len(failure_blocks) > 4:
                in_fail = False
            else:
                failure_blocks.append(line)

    if exit_code == 0 and not failure_blocks:
        if summary_lines:
            return "✓ " + " | ".join(summary_lines[-3:])
        # Collapse dot-progress lines
        non_dots = [l.strip() for l in lines if l.strip() and not re.fullmatch(r"[.sFxE]+", l.strip())]
        return "✓ tests passed: " + " | ".join(non_dots[-3:]) if non_dots else "✓ tests passed"

    out: list[str] = []
    if summary_lines:
        out.append("SUMMARY: " + " | ".join(summary_lines[-3:]))
    if failure_blocks:
        out.append("\n".join(failure_blocks[:60]))
        if len(failure_blocks) > 60:
            out.append(f"… +{len(failure_blocks) - 60} failure lines omitted")
    if not out:
        return filter_dedup_logs(clean)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Strategy 3: Grouping by Pattern (Linters, Typecheckers, Grep/RG)
# ---------------------------------------------------------------------------
def filter_grouped_diagnostics(text: str, is_grep: bool = False) -> str:
    clean = strip_ansi(text)
    lines = [l for l in clean.splitlines() if l.strip()]
    if not lines:
        return ""

    if is_grep:
        by_file: dict[str, list[str]] = defaultdict(list)
        unmatched: list[str] = []
        for l in lines:
            m = re.match(r"^([^:\s][^:]{0,180}):(\d+):(.*)$", l)
            if m:
                by_file[m.group(1)].append(f"L{m.group(2)}: {m.group(3).strip()[:100]}")
            else:
                unmatched.append(l[:120])
        if by_file:
            out = [f"matches: {sum(len(v) for v in by_file.values())} across {len(by_file)} file(s)"]
            for fname, items in list(by_file.items())[:20]:
                out.append(f"{fname} ({len(items)}):")
                out.extend(f"  {it}" for it in items[:5])
                if len(items) > 5:
                    out.append(f"  … +{len(items) - 5} more in file")
            if len(by_file) > 20:
                out.append(f"… +{len(by_file) - 20} more files")
            return "\n".join(out)
        return filter_dedup_logs(clean)

    # Linter / compiler diagnostics: group by rule code or message signature
    rule_counts: Counter[str] = Counter()
    examples: dict[str, str] = {}
    for l in lines:
        m_rule = re.search(r"\b([A-Z]{1,4}\d{3,4}|TS\d{4}|no-[a-z-]+|@typescript-eslint/[a-z-]+)\b", l)
        key = m_rule.group(1) if m_rule else re.sub(r":\d+:\d+", ":L:C", l[:70])
        rule_counts[key] += 1
        examples.setdefault(key, l[:110])

    out = [f"diagnostics: {len(lines)} issue(s), {len(rule_counts)} unique rule(s)"]
    for rule, cnt in rule_counts.most_common(25):
        out.append(f"  • {rule}: {cnt}×  (e.g. {examples[rule]})")
    if len(rule_counts) > 25:
        out.append(f"  … +{len(rule_counts) - 25} more rules")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Strategy 4: Log Deduplication
# ---------------------------------------------------------------------------
def filter_dedup_logs(text: str, max_lines: int = 80) -> str:
    clean = strip_ansi(text)
    if _NATIVE_KERNEL_REF is not None and getattr(_NATIVE_KERNEL_REF, "compiled", False) and len(clean) >= 2048:
        try:
            return str(_NATIVE_KERNEL_REF.rtk_dedup_lines(clean, max_unique_lines=max_lines))
        except Exception:
            pass
    raw_lines = clean.splitlines()
    if not raw_lines:
        return ""

    # Normalize timestamps/hex IDs only for dedup grouping, keep representative line
    counts: Counter[str] = Counter()
    order: list[str] = []
    rep: dict[str, str] = {}
    for l in raw_lines:
        s = l.rstrip()
        if not s:
            continue
        sig = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b", "<TS>", s)
        sig = re.sub(r"\b0x[0-9a-fA-F]+\b", "<HEX>", sig)
        if sig not in counts:
            order.append(sig)
            rep[sig] = s[:220]
        counts[sig] += 1

    out: list[str] = []
    for sig in order[:max_lines]:
        c = counts[sig]
        out.append(f"{rep[sig]} (×{c})" if c > 1 else rep[sig])
    if len(order) > max_lines:
        out.append(f"… +{len(order) - max_lines} unique lines omitted")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Strategy 5: JSON Structure Only (Schema Extraction)
# ---------------------------------------------------------------------------
def _json_schema_summary(obj: Any, depth: int = 0, max_depth: int = 3) -> Any:
    if depth >= max_depth:
        if isinstance(obj, dict):
            return f"{{...{len(obj)} keys}}"
        if isinstance(obj, list):
            return f"[...{len(obj)} items]"
        return type(obj).__name__
    if isinstance(obj, dict):
        items = list(obj.items())
        res = {str(k): _json_schema_summary(v, depth + 1, max_depth) for k, v in items[:15]}
        if len(items) > 15:
            res["…"] = f"+{len(items) - 15} keys"
        return res
    if isinstance(obj, list):
        if not obj:
            return "[]"
        sample = _json_schema_summary(obj[0], depth + 1, max_depth)
        return [f"len={len(obj)}", sample]
    if isinstance(obj, str):
        return f"str({len(obj)})" if len(obj) > 40 else obj
    return obj


def filter_json_structure(text: str) -> Optional[str]:
    clean = strip_ansi(text).strip()
    if not clean or clean[0] not in "{[":
        return None
    try:
        parsed = json.loads(clean)
    except Exception:
        return None
    if len(clean) < 400:
        return None
    compact = json.dumps(_json_schema_summary(parsed), ensure_ascii=False, separators=(",", ":"))
    return f"json_schema: {compact}"


# ---------------------------------------------------------------------------
# Strategy 6: Directory / Tree Compression
# ---------------------------------------------------------------------------
def filter_tree_listing(text: str) -> str:
    clean = strip_ansi(text)
    lines = [l.strip() for l in clean.splitlines() if l.strip()]
    if len(lines) <= 18:
        return clean
    by_dir: dict[str, list[str]] = defaultdict(list)
    for l in lines:
        if l.startswith("total "):
            continue
        # Handle `ls -la` rows vs path lists
        parts = l.split()
        path = parts[-1] if len(parts) >= 7 and re.match(r"^[drwx-]{10}", parts[0]) else l
        parent = os.path.dirname(path) or "."
        base = os.path.basename(path) or path
        by_dir[parent].append(base)
    out = [f"entries: {len(lines)} across {len(by_dir)} dir(s)"]
    for d, files in list(by_dir.items())[:25]:
        sample = ", ".join(files[:6])
        more = f" +{len(files) - 6} more" if len(files) > 6 else ""
        out.append(f"  {d}/ ({len(files)}): {sample}{more}")
    if len(by_dir) > 25:
        out.append(f"  … +{len(by_dir) - 25} more dirs")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Strategy 7: Progress / Installer Filtering (pip, npm, pnpm, cargo, curl)
# ---------------------------------------------------------------------------
def filter_progress_output(text: str) -> str:
    clean = strip_ansi(text)
    kept: list[str] = []
    skipped = 0
    for l in clean.splitlines():
        st = l.strip()
        if not st:
            continue
        if re.match(r"^(Requirement already satisfied|Collecting |Downloading |Using cached |Preparing metadata|Building wheel|Installing collected|added \d+ packages|Resolving |Fetching |Compiling |━|█|\[\#)", st):
            skipped += 1
            continue
        if re.search(r"(ERROR|WARN|FAIL|Successfully installed|installed|upgraded|error:|warning:)", st, re.I):
            kept.append(st[:200])
        elif len(kept) < 12:
            kept.append(st[:180])
        else:
            skipped += 1
    if skipped > 0:
        kept.append(f"[filtered {skipped} verbose progress/install line(s)]")
    return "\n".join(kept) if kept else "✓ completed"


# ---------------------------------------------------------------------------
# Strategy 8: Code Filtering (none / minimal / aggressive)
# ---------------------------------------------------------------------------
def filter_source_code(text: str, level: str = "minimal") -> str:
    lvl = (level or "minimal").lower().strip()
    if lvl == "none" or not text:
        return text
    lines = text.splitlines()
    out: list[str] = []
    in_block_comment = False
    for l in lines:
        st = l.strip()
        if not st:
            continue
        if "/*" in st:
            in_block_comment = True
        if in_block_comment:
            if "*/" in st:
                in_block_comment = False
            continue
        if st.startswith(("#", "//", "<!--")) and not st.startswith("#!"):
            continue
        if lvl == "aggressive":
            if re.match(r"^(def |async def |class |function |export |import |from |fn |pub |struct |enum |interface |type |const )", st):
                out.append(l)
        else:
            out.append(l)
    return "\n".join(out) if out else text


# ---------------------------------------------------------------------------
# Strategy 9: 8-Stage Declarative Filter Pipeline (RTK TOML-style JSON rules)
# ---------------------------------------------------------------------------
def apply_declarative_rule(text: str, rule: dict[str, Any]) -> str:
    """8-stage RTK declarative pipeline:
    1. strip_ansi -> 2. replace -> 3. match_output -> 4. strip/keep lines ->
    5. truncate_line -> 6. head/tail -> 7. max_lines -> 8. on_empty.
    """
    out = strip_ansi(text) if rule.get("strip_ansi", True) else text
    for rep in rule.get("replace", []):
        pat = rep.get("pattern", "")
        repl = rep.get("to", "")
        if pat:
            out = re.sub(pat, repl, out, flags=re.M)
    for mo in rule.get("match_output", []):
        pat = mo.get("pattern", "")
        if pat and re.search(pat, out, flags=re.M):
            return str(mo.get("message", out))
    lines = out.splitlines()
    strip_pats = [re.compile(p) for p in rule.get("strip_lines", []) if p]
    keep_pats = [re.compile(p) for p in rule.get("keep_lines", []) if p]
    if strip_pats:
        lines = [l for l in lines if not any(p.search(l) for p in strip_pats)]
    if keep_pats:
        lines = [l for l in lines if any(p.search(l) for p in keep_pats)]
    trunc = int(rule.get("truncate_line", 0) or 0)
    if trunc > 0:
        lines = [l[:trunc] + ("…" if len(l) > trunc else "") for l in lines]
    head = int(rule.get("head", 0) or 0)
    tail = int(rule.get("tail", 0) or 0)
    if head > 0 and tail > 0 and len(lines) > head + tail:
        lines = lines[:head] + [f"… +{len(lines) - head - tail} lines omitted …"] + lines[-tail:]
    elif head > 0:
        lines = lines[:head]
    elif tail > 0:
        lines = lines[-tail:]
    max_lines = int(rule.get("max_lines", 0) or 0)
    if max_lines > 0 and len(lines) > max_lines:
        lines = lines[:max_lines] + [f"… +{len(lines) - max_lines} lines omitted"]
    res = "\n".join(lines).strip()
    if not res and rule.get("on_empty"):
        return str(rule["on_empty"])
    return res


# ---------------------------------------------------------------------------
# Main Veltn RTK Compressor + SQLite Tracking + Content-Addressed Recall Store
# ---------------------------------------------------------------------------
class VeltnRTKCompressor:
    """Zero-dependency RTK-style CLI & LLM-context token compressor with SQLite gain & recall."""

    def __init__(self, data_dir: Path, settings: Any = None) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.tracking_db = self.data_dir / "rtk_tracking.db"
        self.recall_db = self.data_dir / "rtk_recall.db"
        self.rules_path = self.data_dir / "rtk_filters.json"
        self._lock = threading.Lock()
        self._custom_rules: list[dict[str, Any]] = []
        self._init_databases()
        self._load_custom_rules()

    def _init_databases(self) -> None:
        with sqlite3.connect(str(self.tracking_db)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    original_cmd TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    saved_tokens INTEGER NOT NULL,
                    savings_pct REAL NOT NULL,
                    exec_time_ms INTEGER DEFAULT 0,
                    exit_code INTEGER DEFAULT 0,
                    recall_hash TEXT DEFAULT '',
                    recalled INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()
        with sqlite3.connect(str(self.recall_db)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recall_blobs (
                    hash TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    command TEXT NOT NULL,
                    exit_code INTEGER DEFAULT 0,
                    raw_size INTEGER NOT NULL,
                    payload_gz BLOB NOT NULL,
                    hits INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()

    def _load_custom_rules(self) -> None:
        if self.rules_path.exists():
            try:
                data = json.loads(self.rules_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self._custom_rules = data
            except Exception:
                self._custom_rules = []

    def save_custom_rule(self, rule: dict[str, Any]) -> dict[str, Any]:
        name = str(rule.get("name", "")).strip()
        match_cmd = str(rule.get("match_command", "")).strip()
        if not name or not match_cmd:
            return {"ok": False, "error": "Rule requires 'name' and 'match_command' regex."}
        try:
            re.compile(match_cmd)
        except re.error as exc:
            return {"ok": False, "error": f"Invalid regex: {exc}"}
        with self._lock:
            self._custom_rules = [r for r in self._custom_rules if r.get("name") != name]
            self._custom_rules.append(rule)
            self.rules_path.write_text(json.dumps(self._custom_rules, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"ok": True, "rules_count": len(self._custom_rules), "rule": rule}

    def list_custom_rules(self) -> list[dict[str, Any]]:
        return list(self._custom_rules)

    def _setting(self, key: str, default: Any) -> Any:
        if self.settings is None:
            return default
        data = self.settings.get() if callable(getattr(self.settings, "get", None)) else {}
        if isinstance(data, dict):
            return data.get(key, default)
        return default

    def is_enabled(self) -> bool:
        return bool(self._setting("rtk_compression_enabled", True))

    def get_code_filter_level(self) -> str:
        return str(self._setting("rtk_code_filter_level", "minimal") or "minimal")

    def get_recall_mode(self) -> str:
        return str(self._setting("rtk_recall_mode", "sqlite") or "sqlite")

    def _store_recall(self, raw_text: str, command: str, exit_code: int) -> str:
        mode = self.get_recall_mode()
        if mode == "disabled" or not raw_text:
            return ""
        raw_bytes = raw_text.encode("utf-8", errors="replace")
        h = hashlib.sha256(raw_bytes).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat()
        gz = gzip.compress(raw_bytes, compresslevel=6)
        with self._lock:
            with sqlite3.connect(str(self.recall_db)) as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO recall_blobs (hash, created_at, command, exit_code, raw_size, payload_gz, hits)
                    VALUES (?, ?, ?, ?, ?, ?, 0)
                    """,
                    (h, now, command[:300], int(exit_code), len(raw_bytes), gz),
                )
                # Keep recall store bounded (last 500 entries)
                conn.execute(
                    """
                    DELETE FROM recall_blobs WHERE hash NOT IN (
                        SELECT hash FROM recall_blobs ORDER BY created_at DESC LIMIT 500
                    )
                    """
                )
                conn.commit()
        return h

    def recall(self, hash_prefix: str) -> dict[str, Any]:
        hp = re.sub(r"[^0-9a-fA-F]", "", (hash_prefix or "").strip()).lower()
        if len(hp) < 6:
            return {"ok": False, "error": "Provide at least 6 hex chars of the recall hash."}
        with self._lock:
            with sqlite3.connect(str(self.recall_db)) as conn:
                row = conn.execute(
                    "SELECT hash, created_at, command, exit_code, raw_size, payload_gz, hits "
                    "FROM recall_blobs WHERE hash LIKE ? LIMIT 1",
                    (hp + "%",),
                ).fetchone()
                if not row:
                    return {"ok": False, "error": f"No recall entry found for hash '{hp}'."}
                full_hash, created_at, cmd, rc, raw_size, gz, hits = row
                conn.execute("UPDATE recall_blobs SET hits = hits + 1 WHERE hash = ?", (full_hash,))
                conn.commit()
            with sqlite3.connect(str(self.tracking_db)) as conn:
                conn.execute("UPDATE commands SET recalled = recalled + 1 WHERE recall_hash = ?", (full_hash,))
                conn.commit()
        raw_text = gzip.decompress(gz).decode("utf-8", errors="replace")
        return {
            "ok": True,
            "hash": full_hash,
            "created_at": created_at,
            "command": cmd,
            "exit_code": rc,
            "raw_size": raw_size,
            "hits": hits + 1,
            "raw_output": raw_text,
        }

    def _record_tracking(
        self,
        command: str,
        strategy: str,
        input_tokens: int,
        output_tokens: int,
        exec_time_ms: int,
        exit_code: int,
        recall_hash: str,
    ) -> None:
        saved = max(0, input_tokens - output_tokens)
        pct = round((saved / input_tokens) * 100.0, 2) if input_tokens > 0 else 0.0
        now = datetime.now(timezone.utc).isoformat()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=HISTORY_RETENTION_DAYS)).isoformat()
        with self._lock:
            with sqlite3.connect(str(self.tracking_db)) as conn:
                conn.execute(
                    """
                    INSERT INTO commands
                    (timestamp, original_cmd, strategy, input_tokens, output_tokens, saved_tokens, savings_pct, exec_time_ms, exit_code, recall_hash, recalled)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (now, command[:300], strategy, input_tokens, output_tokens, saved, pct, int(exec_time_ms), int(exit_code), recall_hash),
                )
                conn.execute("DELETE FROM commands WHERE timestamp < ?", (cutoff,))
                conn.commit()

    def route_and_filter(
        self,
        command: str,
        raw_output: str,
        exit_code: int = 0,
        code_level: Optional[str] = None,
    ) -> tuple[str, str]:
        """Route command to best RTK strategy with fail-safe raw fallback."""
        if not raw_output:
            return "", "empty"
        exe, tokens = _normalize_command(command)
        low_cmd = (command or "").lower()

        # 1. Custom declarative 8-stage rules first
        for rule in self._custom_rules:
            pat = rule.get("match_command", "")
            if pat and re.search(pat, command or "", flags=re.I):
                return apply_declarative_rule(raw_output, rule), f"custom:{rule.get('name', 'rule')}"

        # 2. JSON structure extraction if large JSON
        json_out = filter_json_structure(raw_output)
        if json_out is not None and len(json_out) < len(raw_output) * 0.8:
            return json_out, "json_structure"

        # 3. Git commands
        if exe == "git":
            return filter_git_output(raw_output, tokens), "git_stats"

        # 4. Test runners (Failure Focus state machine)
        if exe in ("pytest", "vitest", "jest", "rspec", "phpunit") or (
            exe in ("python", "python3", "py") and any(k in low_cmd for k in ("unittest", "pytest"))
        ) or (exe in ("cargo", "go", "npm", "pnpm", "yarn", "dotnet") and "test" in low_cmd):
            return filter_test_output(raw_output, exit_code=exit_code), "test_failure_focus"

        # 5. Linters / Typecheckers / Grep
        if exe in ("grep", "rg", "ripgrep", "ag", "findstr"):
            return filter_grouped_diagnostics(raw_output, is_grep=True), "grep_group"
        if exe in ("ruff", "eslint", "flake8", "mypy", "tsc", "golangci-lint", "rubocop", "pylint") or (
            exe == "cargo" and "clippy" in low_cmd
        ):
            return filter_grouped_diagnostics(raw_output, is_grep=False), "lint_group"

        # 6. Installers / Build progress bars
        if exe in ("pip", "pip3", "uv", "npm", "pnpm", "yarn", "wget", "curl", "brew", "apt", "apt-get") or (
            exe == "cargo" and "build" in low_cmd
        ):
            return filter_progress_output(raw_output), "progress_strip"

        # 7. Directory listings & file trees
        if exe in ("ls", "dir", "find", "tree"):
            return filter_tree_listing(raw_output), "tree_compress"

        # 8. Code reader commands
        if exe in ("cat", "head", "tail", "type", "read"):
            lvl = code_level or self.get_code_filter_level()
            return filter_source_code(raw_output, level=lvl), f"code_filter:{lvl}"

        # 9. Logs / Docker / Kubectl / Generic verbose output (>30 lines)
        if exe in ("docker", "kubectl", "journalctl", "tail") or raw_output.count("\n") > 30:
            return filter_dedup_logs(raw_output), "log_dedup"

        # 10. Transparent passthrough (strip ANSI only if present)
        stripped = strip_ansi(raw_output)
        if stripped != raw_output:
            return stripped, "ansi_strip"
        return raw_output, "passthrough"

    def filter_command_output(
        self,
        command: str,
        stdout: str,
        stderr: str = "",
        exit_code: int = 0,
        exec_time_ms: int = 0,
        raw: bool = False,
        code_level: Optional[str] = None,
    ) -> dict[str, Any]:
        """Full RTK 6-phase filter + recall + SQLite tracking wrapper. Never alters exit_code."""
        t0 = time.perf_counter()
        raw_stdout = stdout or ""
        raw_stderr = stderr or ""
        combined_raw = raw_stdout + ("\n[stderr]\n" + raw_stderr if raw_stderr else "")
        in_tok = estimate_tokens(combined_raw)

        if raw or not self.is_enabled():
            out_tok = in_tok
            return {
                "stdout": raw_stdout,
                "stderr": raw_stderr,
                "returncode": exit_code,
                "rtk": {
                    "enabled": False,
                    "strategy": "raw_bypass",
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "saved_tokens": 0,
                    "savings_pct": 0.0,
                    "filter_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "recall_hash": "",
                },
            }

        fallback = False
        try:
            filt_out, strategy = self.route_and_filter(
                command=command,
                raw_output=raw_stdout,
                exit_code=exit_code,
                code_level=code_level,
            )
            filt_err = filter_dedup_logs(raw_stderr, max_lines=35) if raw_stderr else ""
        except Exception:
            # Fail-safe: never break command output if a filter errors
            filt_out = raw_stdout
            filt_err = raw_stderr
            strategy = "fallback_raw"
            fallback = True

        # Never expand output beyond original
        if len(filt_out) > len(raw_stdout) and raw_stdout:
            filt_out = raw_stdout
            strategy = "passthrough"

        combined_filt = filt_out + ("\n[stderr]\n" + filt_err if filt_err else "")
        out_tok = estimate_tokens(combined_filt)
        saved_tok = max(0, in_tok - out_tok)
        savings_pct = round((saved_tok / in_tok) * 100.0, 2) if in_tok > 0 else 0.0

        recall_hash = ""
        if (exit_code != 0 or savings_pct >= 20.0) and combined_raw.strip():
            recall_hash = self._store_recall(combined_raw, command, exit_code)
            if recall_hash:
                hint = (
                    f"\n[full output: rtk recall {recall_hash}]"
                    if exit_code != 0
                    else f"\n[+{saved_tok} tokens saved ({savings_pct}%): rtk recall {recall_hash}]"
                )
                filt_out = (filt_out + hint).strip()

        self._record_tracking(
            command=command,
            strategy=strategy,
            input_tokens=in_tok,
            output_tokens=out_tok,
            exec_time_ms=exec_time_ms,
            exit_code=exit_code,
            recall_hash=recall_hash,
        )

        return {
            "stdout": filt_out,
            "stderr": filt_err,
            "returncode": exit_code,
            "rtk": {
                "enabled": True,
                "strategy": strategy,
                "fallback": fallback,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "saved_tokens": saved_tok,
                "savings_pct": savings_pct,
                "filter_ms": round((time.perf_counter() - t0) * 1000, 2),
                "recall_hash": recall_hash,
            },
        }

    def get_gain_report(self, days: int = 90) -> dict[str, Any]:
        """Return RTK `gain` token-savings analytics dashboard."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(days)))).isoformat()
        with self._lock:
            with sqlite3.connect(str(self.tracking_db)) as conn:
                agg = conn.execute(
                    """
                    SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                           COALESCE(SUM(saved_tokens), 0), COALESCE(AVG(savings_pct), 0.0),
                           COALESCE(SUM(exec_time_ms), 0), COALESCE(AVG(exec_time_ms), 0.0),
                           COALESCE(SUM(recalled), 0)
                    FROM commands WHERE timestamp >= ?
                    """,
                    (cutoff,),
                ).fetchone()
                by_strat = conn.execute(
                    """
                    SELECT strategy, COUNT(*) as cnt, SUM(saved_tokens) as saved, AVG(savings_pct) as avg_pct
                    FROM commands WHERE timestamp >= ?
                    GROUP BY strategy ORDER BY saved DESC LIMIT 12
                    """,
                    (cutoff,),
                ).fetchall()
                recent = conn.execute(
                    """
                    SELECT timestamp, original_cmd, strategy, input_tokens, output_tokens, saved_tokens, savings_pct, exit_code, recall_hash
                    FROM commands ORDER BY id DESC LIMIT 15
                    """
                ).fetchall()

        total_cmds, in_t, out_t, saved_t, avg_pct, tot_ms, avg_ms, recalls = agg
        return {
            "ok": True,
            "enabled": self.is_enabled(),
            "code_filter_level": self.get_code_filter_level(),
            "recall_mode": self.get_recall_mode(),
            "native_rtk_binary": shutil.which("rtk") or "",
            "window_days": days,
            "total_commands": int(total_cmds or 0),
            "total_input_tokens": int(in_t or 0),
            "total_output_tokens": int(out_t or 0),
            "total_saved_tokens": int(saved_t or 0),
            "avg_savings_pct": round(float(avg_pct or 0.0), 1),
            "total_exec_time_ms": int(tot_ms or 0),
            "avg_exec_time_ms": round(float(avg_ms or 0.0), 1),
            "recall_hits": int(recalls or 0),
            "custom_rules_count": len(self._custom_rules),
            "by_strategy": [
                {"strategy": r[0], "count": r[1], "saved_tokens": r[2], "avg_savings_pct": round(float(r[3] or 0.0), 1)}
                for r in by_strat
            ],
            "recent": [
                {
                    "timestamp": r[0],
                    "command": r[1],
                    "strategy": r[2],
                    "input_tokens": r[3],
                    "output_tokens": r[4],
                    "saved_tokens": r[5],
                    "savings_pct": r[6],
                    "exit_code": r[7],
                    "recall_hash": r[8],
                }
                for r in recent
            ],
        }
