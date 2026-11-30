"""Veltn Core v1.1.0 — Persistent Cross-Session Long-Term Memory (/core/veltn_long_term_memory.py).

Remembers user facts, identity, preferences, projects, explicit "remember this" instructions,
and rolling conversation summaries across ALL chats & voice sessions in SQLite.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any


_FACT_PATTERNS: list[tuple[re.Pattern[str], str, float]] = [
    # Explicit remember directives (Persian & English)
    (re.compile(r"(?:یادت\s*باشه|به\s*خاطر\s*بسپار|ذخیره\s*کن|فراموش\s*نکن)\s*[:،]?\s*(.+)", re.I), "explicit", 0.98),
    (re.compile(r"(?:remember\s+that|don'?t\s+forget\s+that|keep\s+in\s+mind\s+that|note\s+that)\s*[:,]?\s*(.+)", re.I), "explicit", 0.98),
    # Identity / Name / Role
    (re.compile(r"(?:اسم\s*من|نام\s*من|من\s*اسمش|من\s*هستم)\s*(.+)", re.I), "identity", 0.95),
    (re.compile(r"(?:my\s+name\s+is|i\s+am\s+called|call\s+me)\s+([A-Za-z\u0600-\u06FF0-9_\- ]{2,60})", re.I), "identity", 0.95),
    # Preferences & Projects
    (re.compile(r"(?:دوست\s*دارم|ترجیح\s*می‌?دهم|پروژه\s*من|روی\s*.+\s*کار\s*می‌?کنم|شغل\s*من)\s*(.+)", re.I), "preference", 0.88),
    (re.compile(r"(?:i\s+prefer|i\s+like|i'?m\s+working\s+on|my\s+project\s+is|always\s+respond|always\s+use)\s+(.+)", re.I), "preference", 0.88),
]


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z0-9_\u0600-\u06FF]{2,}", text or "")}


class VeltnLongTermMemory:
    """SQLite-backed cross-session long-term memory with automatic Persian/English fact extraction,
    semantic token+recency+importance recall, and per-conversation rolling summaries.
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "veltn_long_term_memory.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ltm_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    fact_text TEXT NOT NULL,
                    importance REAL NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_accessed REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ltm_user ON ltm_facts(user_id, pinned DESC, importance DESC);
                CREATE TABLE IF NOT EXISTS ltm_summaries (
                    user_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (user_id, conversation_id)
                );
                """
            )

    def extract_facts(self, text: str) -> list[tuple[str, str, float]]:
        """Extract durable user facts from Persian or English utterances."""
        s = (text or "").strip()
        if len(s) < 4:
            return []
        found: list[tuple[str, str, float]] = []
        seen: set[str] = set()
        for pat, cat, imp in _FACT_PATTERNS:
            m = pat.search(s)
            if m:
                cleaned = s[:280].strip()
                if cleaned.lower() not in seen:
                    seen.add(cleaned.lower())
                    found.append((cat, cleaned, imp))
        return found

    def add_fact(
        self,
        fact_text: str,
        *,
        user_id: str = "default",
        conversation_id: str = "default",
        category: str = "general",
        importance: float = 0.85,
        pinned: bool = False,
    ) -> dict[str, Any]:
        txt = (fact_text or "").strip()[:400]
        if not txt:
            return {"ok": False, "error": "fact_text is required"}
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM ltm_facts WHERE user_id = ? AND lower(fact_text) = lower(?)",
                (user_id, txt),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE ltm_facts SET importance = MAX(importance, ?), pinned = MAX(pinned, ?), last_accessed = ? WHERE id = ?",
                    (float(importance), 1 if pinned else 0, now, existing["id"]),
                )
                return {"ok": True, "id": existing["id"], "updated": True}
            cur = conn.execute(
                """INSERT INTO ltm_facts (user_id, conversation_id, category, fact_text, importance, pinned, created_at, last_accessed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, conversation_id, category, txt, float(importance), 1 if pinned else 0, now, now),
            )
            return {"ok": True, "id": cur.lastrowid, "updated": False}

    def remember_turn(
        self,
        user_prompt: str,
        assistant_reply: str = "",
        *,
        user_id: str = "default",
        conversation_id: str = "default",
    ) -> dict[str, Any]:
        """Extract durable facts from the user's message and update the rolling conversation summary."""
        extracted = self.extract_facts(user_prompt)
        stored = 0
        for cat, fact_txt, imp in extracted:
            self.add_fact(
                fact_txt,
                user_id=user_id,
                conversation_id=conversation_id,
                category=cat,
                importance=imp,
                pinned=(cat in ("identity", "explicit")),
            )
            stored += 1

        # Update rolling conversation summary so long threads never lose earlier topic context
        now = time.time()
        snippet = f"U: {(user_prompt or '').strip()[:120]}"
        if assistant_reply:
            snippet += f" | A: {assistant_reply.strip()[:120]}"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT summary_text, turn_count FROM ltm_summaries WHERE user_id = ? AND conversation_id = ?",
                (user_id, conversation_id),
            ).fetchone()
            if row:
                prev = str(row["summary_text"])
                turns = int(row["turn_count"]) + 1
                merged = (prev + "\n" + snippet)[-2400:]
            else:
                turns = 1
                merged = snippet[:2400]
            conn.execute(
                """INSERT OR REPLACE INTO ltm_summaries (user_id, conversation_id, summary_text, turn_count, updated_at)
                VALUES (?, ?, ?, ?, ?)""",
                (user_id, conversation_id, merged, turns, now),
            )
        return {"ok": True, "facts_stored": stored, "turn_count": turns}

    def recall(
        self,
        query: str,
        *,
        user_id: str = "default",
        conversation_id: str = "default",
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Retrieve the highest-scoring cross-session long-term facts for this user."""
        q_tokens = _tokenize(query)
        now = time.time()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ltm_facts WHERE user_id = ? OR user_id = 'default' ORDER BY pinned DESC, importance DESC, last_accessed DESC LIMIT 120",
                (user_id,),
            ).fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for r in rows:
            item = dict(r)
            f_tokens = _tokenize(item["fact_text"])
            overlap = len(q_tokens & f_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            age_days = max(0.0, (now - float(item["last_accessed"])) / 86400.0)
            recency = 1.0 / (1.0 + math.log1p(age_days))
            score = (
                (0.45 * overlap)
                + (0.30 * float(item["importance"]))
                + (0.15 * recency)
                + (0.25 if item["pinned"] else 0.0)
                + (0.10 if item["conversation_id"] == conversation_id else 0.0)
            )
            item["score"] = round(score, 4)
            scored.append((score, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = [item for _, item in scored[:max(1, limit)]]
        if top:
            with self._connect() as conn:
                conn.executemany("UPDATE ltm_facts SET last_accessed = ? WHERE id = ?", [(now, it["id"]) for it in top])
        return top

    def get_conversation_summary(self, user_id: str = "default", conversation_id: str = "default") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT summary_text FROM ltm_summaries WHERE user_id = ? AND conversation_id = ?",
                (user_id, conversation_id),
            ).fetchone()
            return str(row["summary_text"]) if row else ""

    def build_memory_context(
        self,
        query: str,
        *,
        user_id: str = "default",
        conversation_id: str = "default",
        max_facts: int = 8,
    ) -> str:
        """Build a compact prompt block with cross-session user facts + rolling session summary."""
        facts = self.recall(query, user_id=user_id, conversation_id=conversation_id, limit=max_facts)
        summary = self.get_conversation_summary(user_id=user_id, conversation_id=conversation_id)
        parts: list[str] = []
        if facts:
            lines = [f"- [{f['category']}] {f['fact_text']}" for f in facts]
            parts.append("Long-Term User Memory:\n" + "\n".join(lines))
        if summary:
            parts.append("Earlier Session Context:\n" + summary[-900:])
        return "\n\n".join(parts)

    def list_facts(self, user_id: str = "default", limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ltm_facts WHERE user_id = ? OR user_id = 'default' ORDER BY pinned DESC, last_accessed DESC LIMIT ?",
                (user_id, max(1, min(limit, 200))),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_fact(self, fact_id: int) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute("DELETE FROM ltm_facts WHERE id = ?", (int(fact_id),))
        return {"ok": True, "deleted_id": int(fact_id)}
