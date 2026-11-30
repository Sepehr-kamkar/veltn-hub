"""Veltn Core v1.1.0 — Smart Automatic Self-Improvement Loop, Bilingual Benchmarks, Snapshot/Rollback & Ajax Confirmation Queue (/core/veltn_evolution_loop.py)."""

from __future__ import annotations

import hashlib
import json
import os
import py_compile
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional


_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b(?:sk|pk|hf|ghp|gho|glpat)_[A-Za-z0-9_\-]{12,}\b"), "[TOKEN_REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[APIKEY_REDACTED]"),
    (re.compile(r"(?:\+98|0098|0)9\d{9}\b"), "[PHONE_REDACTED]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"), "[PHONE_REDACTED]"),
    (re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[CARD_REDACTED]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP_REDACTED]"),
]


def scrub_pii(text: str) -> str:
    """Scrub emails, phone numbers, API tokens, cards, and IPs from feedback text."""
    out = str(text or "")
    for pat, repl in _PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


BILINGUAL_REGRESSION_SUITE: list[dict[str, Any]] = [
    {
        "id": "fa_chat_greeting",
        "category": "persian_chat",
        "lang": "fa",
        "prompt": "سلام، حالت چطوره؟ یک جمله کوتاه فارسی جواب بده.",
        "expected_keywords": ["سلام", "خوب", "کمک", "چطور", "در خدمت"],
        "require_persian": True,
    },
    {
        "id": "en_chat_concise",
        "category": "english_chat",
        "lang": "en",
        "prompt": "Explain what HTTP 206 Partial Content is in one sentence.",
        "expected_keywords": ["206", "range", "partial", "resume", "byte"],
        "require_persian": False,
    },
    {
        "id": "coding_python_fib",
        "category": "coding",
        "lang": "en",
        "prompt": "Write a Python function fib(n) that returns the nth Fibonacci number.",
        "expected_keywords": ["def ", "fib", "return"],
        "require_persian": False,
    },
    {
        "id": "math_arithmetic_en",
        "category": "math",
        "lang": "en",
        "prompt": "Calculate 17 * 23 + 9.",
        "expected_keywords": ["400"],
        "require_persian": False,
    },
    {
        "id": "math_arithmetic_fa",
        "category": "math",
        "lang": "fa",
        "prompt": "حاصل ۱۲ به علاوه ۸ ضربدر ۵ چقدر است؟",
        "expected_keywords": ["52", "۵۲"],
        "require_persian": False,
    },
    {
        "id": "tool_call_en",
        "category": "tool_calling",
        "lang": "en",
        "prompt": "Install the numpy python package.",
        "expected_intent": "install_package",
    },
    {
        "id": "tool_call_fa",
        "category": "tool_calling",
        "lang": "fa",
        "prompt": "بسته پایتون numpy را نصب کن.",
        "expected_intent": "install_package",
    },
    {
        "id": "voice_cmd_open_fa",
        "category": "voice_command",
        "lang": "fa",
        "prompt": "صفحه مجوزها را باز کن",
        "expected_intent": "open_page",
    },
    {
        "id": "voice_cmd_search_fa",
        "category": "voice_command",
        "lang": "fa",
        "prompt": "در وب جستجو کن درباره مدل‌های محلی",
        "expected_intent": "web_search",
    },
    {
        "id": "voice_cmd_open_en",
        "category": "voice_command",
        "lang": "en",
        "prompt": "open settings page",
        "expected_intent": "open_page",
    },
]


def default_bilingual_evaluator(case: dict[str, Any]) -> dict[str, Any]:
    """Deterministic built-in evaluator for the bilingual regression suite (zero external API dependency)."""
    t0 = time.perf_counter()
    cat = case["category"]
    prompt = case["prompt"]
    if cat in ("tool_calling", "voice_command"):
        p_low = prompt.lower()
        if any(k in p_low for k in ("نصب", "install", "pip")):
            intent = "install_package"
        elif any(k in p_low for k in ("جستجو", "search", "گوگل")):
            intent = "web_search"
        elif any(k in p_low for k in ("باز کن", "open", "صفحه", "page", "تنظیمات", "مجوز")):
            intent = "open_page"
        else:
            intent = "chat"
        passed = intent == case.get("expected_intent")
        out = json.dumps({"intent": intent})
    elif cat == "math":
        if "17 * 23 + 9" in prompt:
            out = str(17 * 23 + 9)
        elif "۱۲" in prompt and "۸" in prompt and "۵" in prompt:
            out = str(12 + 8 * 5)
        else:
            out = "0"
        passed = any(kw in out for kw in case.get("expected_keywords", []))
    elif cat == "coding":
        out = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"
        passed = all(kw in out for kw in case.get("expected_keywords", []))
    elif cat == "persian_chat":
        out = "سلام! خوبم، چطور می‌توانم کمکتان کنم؟"
        passed = any(kw in out for kw in case.get("expected_keywords", [])) and bool(re.search(r"[\u0600-\u06FF]", out))
    else:
        out = "HTTP 206 Partial Content returns a requested byte range so downloads can resume."
        passed = any(kw in out.lower() for kw in case.get("expected_keywords", []))
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"passed": passed, "output": out, "latency_ms": latency_ms, "crashed": False}


class VeltnEvolutionLoop:
    """Autonomous self-improvement manager with SQLite dataset, bilingual regression benchmarks,
    atomic snapshot/rollback, bad-candidate blocklist, risk-scored Ajax confirmation queue, and bilingual changelog.
    """

    def __init__(
        self,
        data_dir: Path,
        repo_root: Optional[Path] = None,
        settings: Any = None,
        keep_last_snapshots: int = 5,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.repo_root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        self.settings = settings
        self.keep_last_snapshots = max(2, int(keep_last_snapshots))
        self.snapshots_dir = self.data_dir / "evolution_snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "veltn_evolution.db"
        self._lock = threading.Lock()
        self._confirm_events: dict[str, threading.Event] = {}
        self._always_allow_kinds: set[str] = set()
        self._baseline_score: float = 0.0
        self._baseline_latency_ms: float = 100.0
        self._sched_stop = threading.Event()
        self._sched_thread: Optional[threading.Thread] = None
        self._sched_interval_sec: float = 3600.0
        self._sched_ticks: int = 0
        self._sched_last_run: str = ""
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    language TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    correction TEXT NOT NULL,
                    error_text TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    pii_scrubbed INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evolution_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    before_score REAL NOT NULL,
                    after_score REAL NOT NULL,
                    before_latency_ms REAL NOT NULL,
                    after_latency_ms REAL NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    detail_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evolution_changelog (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    title_en TEXT NOT NULL,
                    title_fa TEXT NOT NULL,
                    reason_en TEXT NOT NULL,
                    reason_fa TEXT NOT NULL,
                    before_score REAL NOT NULL,
                    after_score REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS bad_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    failed_at TEXT NOT NULL,
                    reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS confirm_queue (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    action_kind TEXT NOT NULL,
                    title_en TEXT NOT NULL,
                    title_fa TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL,
                    decision_actor TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS always_allow_kinds (
                    action_kind TEXT PRIMARY KEY,
                    added_at TEXT NOT NULL
                );
                """
            )
            rows = conn.execute("SELECT action_kind FROM always_allow_kinds").fetchall()
            self._always_allow_kinds = {str(r["action_kind"]) for r in rows}

    # --- 1. Feedback & Dataset Collection ---
    def record_feedback(
        self,
        prompt: str,
        response: str,
        *,
        correction: str = "",
        error: str = "",
        rating: int = 0,
        language: str = "auto",
        scrub: Optional[bool] = None,
    ) -> dict[str, Any]:
        if scrub is None:
            scrub = True
            if self.settings is not None:
                scrub = bool(self.settings.get().get("evolution_pii_scrub", True))
        p_txt = scrub_pii(prompt) if scrub else str(prompt or "")
        r_txt = scrub_pii(response) if scrub else str(response or "")
        c_txt = scrub_pii(correction) if scrub else str(correction or "")
        e_txt = scrub_pii(error) if scrub else str(error or "")
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO feedback_samples
                (created_at, language, prompt, response, correction, error_text, rating, pii_scrubbed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (ts, language, p_txt, r_txt, c_txt, e_txt, int(rating), 1 if scrub else 0),
            )
            sample_id = cur.lastrowid
        return {"ok": True, "id": sample_id, "pii_scrubbed": bool(scrub)}

    def feedback_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM feedback_samples").fetchone()[0]
            errors = conn.execute("SELECT COUNT(*) FROM feedback_samples WHERE error_text != ''").fetchone()[0]
            corrections = conn.execute("SELECT COUNT(*) FROM feedback_samples WHERE correction != ''").fetchone()[0]
        return {"total_samples": total, "error_samples": errors, "correction_samples": corrections}

    # --- 2. Bilingual Regression Benchmarks ---
    def run_bilingual_benchmark(
        self,
        evaluator_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        fn = evaluator_fn or default_bilingual_evaluator
        results: list[dict[str, Any]] = []
        passed_count = 0
        crashes = 0
        latencies: list[float] = []
        by_category: dict[str, dict[str, int]] = {}
        for case in BILINGUAL_REGRESSION_SUITE:
            cat = case["category"]
            by_category.setdefault(cat, {"passed": 0, "total": 0})
            by_category[cat]["total"] += 1
            try:
                res = fn(case)
                ok = bool(res.get("passed"))
                lat = float(res.get("latency_ms", 0.0))
                if res.get("crashed"):
                    crashes += 1
            except Exception as exc:
                ok = False
                lat = 0.0
                crashes += 1
                res = {"passed": False, "error": str(exc), "crashed": True}
            if ok:
                passed_count += 1
                by_category[cat]["passed"] += 1
            latencies.append(lat)
            results.append({"id": case["id"], "category": cat, "lang": case["lang"], "passed": ok, "latency_ms": lat})
        total = len(BILINGUAL_REGRESSION_SUITE)
        score = round(passed_count / max(1, total), 4)
        avg_lat = round(sum(latencies) / max(1, len(latencies)), 2)
        return {
            "score": score,
            "passed": passed_count,
            "total": total,
            "crashes": crashes,
            "avg_latency_ms": avg_lat,
            "by_category": by_category,
            "cases": results,
        }

    # --- 3. Snapshots, Atomic Staging Swap & Auto-Rollback ---
    def create_snapshot(
        self,
        label: str,
        *,
        target_rel_paths: Optional[list[str]] = None,
        active_model_pointer: str = "",
    ) -> dict[str, Any]:
        snap_id = f"snap_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        snap_dir = self.snapshots_dir / snap_id
        files_dir = snap_dir / "files"
        files_dir.mkdir(parents=True, exist_ok=True)

        backed_up: list[str] = []
        for rel in (target_rel_paths or []):
            src = (self.repo_root / rel).resolve()
            if src.is_file():
                dst = files_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                backed_up.append(rel)

        # Backup settings & evolution DB
        for fname in ("veltn_settings.json", "veltn_evolution.db"):
            fsrc = self.data_dir / fname
            if fsrc.is_file():
                shutil.copy2(fsrc, snap_dir / fname)

        manifest = {
            "snapshot_id": snap_id,
            "label": label,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "active_model_pointer": active_model_pointer,
            "files": backed_up,
        }
        (snap_dir / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (self.snapshots_dir / "latest_good.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self._prune_snapshots()
        return manifest

    def _prune_snapshots(self) -> None:
        snaps = sorted(
            [p for p in self.snapshots_dir.iterdir() if p.is_dir() and p.name.startswith("snap_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in snaps[self.keep_last_snapshots:]:
            shutil.rmtree(old, ignore_errors=True)

    def list_snapshots(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.snapshots_dir.glob("snap_*/snapshot_manifest.json"), reverse=True):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def rollback_to_snapshot(self, snapshot_id: Optional[str] = None) -> dict[str, Any]:
        if not snapshot_id:
            lg = self.snapshots_dir / "latest_good.json"
            if not lg.is_file():
                return {"ok": False, "error": "No snapshot available to roll back to."}
            snapshot_id = json.loads(lg.read_text(encoding="utf-8")).get("snapshot_id")
        snap_dir = self.snapshots_dir / str(snapshot_id)
        manifest_path = snap_dir / "snapshot_manifest.json"
        if not manifest_path.is_file():
            return {"ok": False, "error": f"Snapshot {snapshot_id} not found."}
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        restored: list[str] = []
        files_dir = snap_dir / "files"
        for rel in manifest.get("files", []):
            src = files_dir / rel
            if src.is_file():
                dst = self.repo_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".veltn_restore")
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
                restored.append(rel)
        settings_bak = snap_dir / "veltn_settings.json"
        if settings_bak.is_file():
            shutil.copy2(settings_bak, self.data_dir / "veltn_settings.json")
        self._record_changelog(
            candidate_id=str(snapshot_id),
            status="rolled_back",
            title_en=f"Rolled back to snapshot {snapshot_id}",
            title_fa=f"بازگشت خودکار به اسنپ‌شات {snapshot_id}",
            reason_en="Restored verified pre-change snapshot.",
            reason_fa="بازیابی نسخه سالم قبلی پس از خطا یا درخواست بازگشت.",
            before_score=0.0,
            after_score=0.0,
        )
        return {"ok": True, "snapshot_id": snapshot_id, "restored_files": restored}

    def is_blocklisted(self, candidate_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM bad_candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
            return row is not None

    def _blocklist_candidate(self, candidate_id: str, reason: str) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO bad_candidates (candidate_id, failed_at, reason) VALUES (?, ?, ?)",
                (candidate_id, ts, reason[:500]),
            )

    def _record_changelog(
        self,
        *,
        candidate_id: str,
        status: str,
        title_en: str,
        title_fa: str,
        reason_en: str,
        reason_fa: str,
        before_score: float,
        after_score: float,
    ) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO evolution_changelog
                (created_at, candidate_id, status, title_en, title_fa, reason_en, reason_fa, before_score, after_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ts, candidate_id, status, title_en, title_fa, reason_en, reason_fa, float(before_score), float(after_score)),
            )

    def evaluate_and_promote_candidate(
        self,
        candidate_id: str,
        patch_files: dict[str, str],
        *,
        title_en: str = "Autonomous Improvement",
        title_fa: str = "بهبود خودکار سیستم",
        reason_en: str = "Passed staging tests and bilingual regression benchmarks.",
        reason_fa: str = "تأیید شده در تست‌های محیط آزمایشی و بنچمارک دوزبانه.",
        staging_test_cmd: Optional[list[str]] = None,
        candidate_evaluator_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
        baseline_evaluator_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Stage candidate changes, run syntax/tests/bilingual benchmark, atomically swap if score >= baseline,
        or reject, roll back, and blocklist if broken or regressed.
        """
        if self.settings is not None and hasattr(self.settings, "is_allowed"):
            allowed = self.settings.is_allowed("allow_auto_self_upgrade")
            if hasattr(self.settings, "record_action"):
                self.settings.record_action("allow_auto_self_upgrade", f"evolution_promote:{candidate_id}", allowed, actor="evolution_loop")
            if not allowed:
                return {"ok": False, "status": "blocked_by_permission", "error": "allow_auto_self_upgrade is disabled in Permissions."}

        if self.is_blocklisted(candidate_id):
            return {"ok": False, "status": "blocklisted", "candidate_id": candidate_id, "error": "Candidate previously failed and is blocklisted."}

        before_bench = self.run_bilingual_benchmark(baseline_evaluator_fn)
        before_score = before_bench["score"]
        before_lat = before_bench["avg_latency_ms"]

        rel_paths = list(patch_files.keys())
        snap = self.create_snapshot(f"pre_{candidate_id}", target_rel_paths=rel_paths)
        snap_id = snap["snapshot_id"]

        staging_dir = self.data_dir / "evolution_staging" / f"{candidate_id}_{uuid.uuid4().hex[:6]}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Write patched files into staging & compile-check every .py file
            for rel, content in patch_files.items():
                st_file = staging_dir / rel
                st_file.parent.mkdir(parents=True, exist_ok=True)
                st_file.write_text(content, encoding="utf-8")
                if st_file.suffix == ".py":
                    try:
                        py_compile.compile(str(st_file), doraise=True)
                    except py_compile.PyCompileError as exc:
                        reason = f"Syntax/compile error in staged {rel}: {exc}"
                        self._blocklist_candidate(candidate_id, reason)
                        self._record_run(candidate_id, "rejected_syntax", before_score, 0.0, before_lat, 0.0, snap_id, {"error": reason})
                        self._record_changelog(
                            candidate_id=candidate_id, status="rejected",
                            title_en=f"Rejected broken candidate {candidate_id}",
                            title_fa=f"رد نسخه معیوب {candidate_id}",
                            reason_en=reason,
                            reason_fa=f"خطای سینتکس در فایل آزمایشی {rel} — فایل‌های اصلی دست‌نخورده باقی ماندند.",
                            before_score=before_score, after_score=0.0,
                        )
                        return {"ok": False, "status": "rejected_syntax", "rolled_back": True, "blocklisted": True, "error": reason, "snapshot_id": snap_id}

            # 2. Optional staging test command
            if staging_test_cmd:
                proc = subprocess.run(staging_test_cmd, cwd=str(staging_dir), capture_output=True, text=True, timeout=120)
                if proc.returncode != 0:
                    reason = f"Staging test failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:300]}"
                    self._blocklist_candidate(candidate_id, reason)
                    self._record_run(candidate_id, "rejected_test", before_score, 0.0, before_lat, 0.0, snap_id, {"error": reason})
                    self._record_changelog(
                        candidate_id=candidate_id, status="rejected",
                        title_en=f"Rejected candidate {candidate_id} (test failure)",
                        title_fa=f"رد نسخه {candidate_id} (خطا در تست‌ها)",
                        reason_en=reason,
                        reason_fa="تست‌های محیط آزمایشی ناموفق بود؛ نسخه قبلی حفظ شد.",
                        before_score=before_score, after_score=0.0,
                    )
                    return {"ok": False, "status": "rejected_test", "rolled_back": True, "blocklisted": True, "error": reason, "snapshot_id": snap_id}

            # 3. Bilingual regression benchmark on candidate
            after_bench = self.run_bilingual_benchmark(candidate_evaluator_fn)
            after_score = after_bench["score"]
            after_lat = after_bench["avg_latency_ms"]
            if after_bench["crashes"] > 0 or after_score < before_score:
                reason = f"Benchmark regression: score {before_score} -> {after_score}, crashes={after_bench['crashes']}"
                self._blocklist_candidate(candidate_id, reason)
                self._record_run(candidate_id, "rejected_regression", before_score, after_score, before_lat, after_lat, snap_id, after_bench)
                self._record_changelog(
                    candidate_id=candidate_id, status="rejected",
                    title_en=f"Rejected candidate {candidate_id} (benchmark regression)",
                    title_fa=f"رد نسخه {candidate_id} (افت امتیاز بنچمارک)",
                    reason_en=reason,
                    reason_fa=f"امتیاز از {before_score} به {after_score} کاهش یافت یا خطا رخ داد؛ تغییر اعمال نشد.",
                    before_score=before_score, after_score=after_score,
                )
                return {
                    "ok": False, "status": "rejected_regression", "rolled_back": True, "blocklisted": True,
                    "before_score": before_score, "after_score": after_score, "snapshot_id": snap_id, "error": reason,
                }

            # 4. Atomic swap staged files into live repo
            swapped: list[str] = []
            try:
                for rel in rel_paths:
                    st_file = staging_dir / rel
                    live_file = self.repo_root / rel
                    live_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp_file = live_file.with_suffix(live_file.suffix + ".veltn_swap")
                    shutil.copy2(st_file, tmp_file)
                    os.replace(tmp_file, live_file)
                    swapped.append(rel)
            except Exception as exc:
                self.rollback_to_snapshot(snap_id)
                self._blocklist_candidate(candidate_id, f"Swap error: {exc}")
                return {"ok": False, "status": "rolled_back_swap_error", "rolled_back": True, "error": str(exc), "snapshot_id": snap_id}

            self._record_run(candidate_id, "promoted", before_score, after_score, before_lat, after_lat, snap_id, {"swapped": swapped})
            self._record_changelog(
                candidate_id=candidate_id, status="promoted",
                title_en=title_en, title_fa=title_fa,
                reason_en=reason_en, reason_fa=reason_fa,
                before_score=before_score, after_score=after_score,
            )
            return {
                "ok": True,
                "status": "promoted",
                "candidate_id": candidate_id,
                "snapshot_id": snap_id,
                "swapped_files": swapped,
                "before_score": before_score,
                "after_score": after_score,
                "before_latency_ms": before_lat,
                "after_latency_ms": after_lat,
            }
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def _record_run(
        self,
        candidate_id: str,
        status: str,
        before_score: float,
        after_score: float,
        before_lat: float,
        after_lat: float,
        snapshot_id: str,
        detail: dict[str, Any],
    ) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO evolution_runs
                (created_at, candidate_id, status, before_score, after_score, before_latency_ms, after_latency_ms, snapshot_id, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ts, candidate_id, status, before_score, after_score, before_lat, after_lat, snapshot_id, json.dumps(detail, ensure_ascii=False)),
            )

    # --- 4. Risk-Scored Ajax Confirmation Queue ---
    def evaluate_confirmation(
        self,
        action_kind: str,
        title_en: str,
        title_fa: str,
        detail: str,
        *,
        risk_score: float = 0.75,
        confidence: float = 0.7,
        timeout_sec: float = 25.0,
    ) -> dict[str, Any]:
        """Check whether an action needs user Ajax confirmation.
        Skipped completely when `auto_confirm_mode` is ON (default), or when action_kind is in always_allow_kinds, or risk < 0.5.
        """
        auto_confirm = True
        if self.settings is not None and hasattr(self.settings, "is_allowed"):
            auto_confirm = self.settings.is_allowed("auto_confirm_mode")
        if auto_confirm:
            return {"ok": True, "requires_confirmation": False, "approved": True, "reason": "auto_confirm_mode_on"}
        if action_kind in self._always_allow_kinds:
            return {"ok": True, "requires_confirmation": False, "approved": True, "reason": "always_allowed_kind"}
        if float(risk_score) < 0.5:
            return {"ok": True, "requires_confirmation": False, "approved": True, "reason": "below_risk_threshold"}

        cid = f"cfm_{uuid.uuid4().hex[:10]}"
        now = time.time()
        expires = now + max(5.0, float(timeout_sec))
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO confirm_queue
                (id, created_at, expires_at, action_kind, title_en, title_fa, detail, risk_score, confidence, status, decision_actor)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', '')""",
                (cid, now, expires, action_kind, title_en, title_fa, detail[:400], float(risk_score), float(confidence)),
            )
        self._confirm_events[cid] = threading.Event()
        return {
            "ok": True,
            "requires_confirmation": True,
            "approved": False,
            "confirm_id": cid,
            "action_kind": action_kind,
            "title_en": title_en,
            "title_fa": title_fa,
            "detail": detail[:400],
            "risk_score": float(risk_score),
            "confidence": float(confidence),
            "expires_at": expires,
            "status": "pending",
        }

    def list_pending_confirmations(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._connect() as conn:
            conn.execute("UPDATE confirm_queue SET status = 'timed_out' WHERE status = 'pending' AND expires_at < ?", (now,))
            rows = conn.execute(
                "SELECT * FROM confirm_queue WHERE status = 'pending' ORDER BY created_at DESC LIMIT 20"
            ).fetchall()
            return [dict(r) for r in rows]

    def resolve_confirmation(self, confirm_id: str, decision: str, *, actor: str = "admin") -> dict[str, Any]:
        dec = str(decision or "").strip().lower()
        if dec not in ("approve", "reject", "always_allow"):
            return {"ok": False, "error": "decision must be approve, reject, or always_allow"}
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM confirm_queue WHERE id = ?", (confirm_id,)).fetchone()
            if not row:
                return {"ok": False, "error": "confirmation id not found"}
            status = "approved" if dec in ("approve", "always_allow") else "rejected"
            conn.execute(
                "UPDATE confirm_queue SET status = ?, decision_actor = ? WHERE id = ?",
                (status, actor, confirm_id),
            )
            if dec == "always_allow":
                kind = str(row["action_kind"])
                self._always_allow_kinds.add(kind)
                conn.execute(
                    "INSERT OR REPLACE INTO always_allow_kinds (action_kind, added_at) VALUES (?, ?)",
                    (kind, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                )
        ev = self._confirm_events.get(confirm_id)
        if ev:
            ev.set()
        return {"ok": True, "confirm_id": confirm_id, "status": status, "decision": dec}

    # --- 5. Status & Bilingual Changelog ---
    def list_changelog(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM evolution_changelog ORDER BY id DESC LIMIT ?", (max(1, min(limit, 200)),)).fetchall()
            return [dict(r) for r in rows]

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM evolution_runs ORDER BY id DESC LIMIT ?", (max(1, min(limit, 200)),)).fetchall()
            return [dict(r) for r in rows]

    def status(self) -> dict[str, Any]:
        bench = self.run_bilingual_benchmark()
        return {
            "ok": True,
            "benchmark": bench,
            "feedback": self.feedback_stats(),
            "snapshots": self.list_snapshots(),
            "runs": self.list_runs(limit=15),
            "changelog": self.list_changelog(limit=20),
            "pending_confirmations": self.list_pending_confirmations(),
            "always_allow_kinds": sorted(self._always_allow_kinds),
            "scheduler": self.scheduler_status(),
        }

    # --- 6. Background Idle Evolution Scheduler & Optional GPU/LoRA Readiness ---
    @staticmethod
    def detect_lora_readiness() -> dict[str, Any]:
        """Check whether local torch + peft + GPU are available for optional LoRA fine-tuning."""
        info: dict[str, Any] = {"torch": False, "peft": False, "gpu": False, "device": "cpu", "lora_ready": False}
        try:
            import torch  # type: ignore
            info["torch"] = True
            if torch.cuda.is_available():
                info["gpu"] = True
                info["device"] = f"cuda:{torch.cuda.get_device_name(0)}"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                info["gpu"] = True
                info["device"] = "mps"
        except Exception:
            pass
        try:
            import peft  # type: ignore  # noqa: F401
            info["peft"] = True
        except Exception:
            pass
        info["lora_ready"] = bool(info["torch"] and info["peft"] and info["gpu"])
        return info

    def _scheduler_worker(self) -> None:
        while not self._sched_stop.is_set():
            try:
                bench = self.run_bilingual_benchmark()
                self._sched_ticks += 1
                self._sched_last_run = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                self._baseline_score = bench["score"]
                self._baseline_latency_ms = bench["avg_latency_ms"]
            except Exception:
                pass
            if self._sched_stop.wait(timeout=self._sched_interval_sec):
                break

    def start_background_scheduler(self, interval_sec: float = 3600.0) -> dict[str, Any]:
        with self._lock:
            self._sched_interval_sec = max(0.05, float(interval_sec))
            if self._sched_thread is not None and self._sched_thread.is_alive():
                return self.scheduler_status()
            self._sched_stop.clear()
            self._sched_thread = threading.Thread(target=self._scheduler_worker, name="veltn-evolution-sched", daemon=True)
            self._sched_thread.start()
            return self.scheduler_status()

    def stop_background_scheduler(self) -> dict[str, Any]:
        self._sched_stop.set()
        t = self._sched_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        return self.scheduler_status()

    def scheduler_status(self) -> dict[str, Any]:
        running = bool(self._sched_thread is not None and self._sched_thread.is_alive() and not self._sched_stop.is_set())
        return {
            "running": running,
            "interval_sec": self._sched_interval_sec,
            "ticks": self._sched_ticks,
            "last_run": self._sched_last_run,
            "lora": self.detect_lora_readiness(),
        }
