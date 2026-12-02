"""Crash-safe, multi-tenant isolated SQLite memory & persistent conversation history engine."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from memory.vector_index import cosine_similarity, embed_text


VALID_TIERS = ("working", "episodic", "procedural", "skill")
SCHEMA_VERSION = 2


@dataclass(frozen=True)
class MemoryRecord:
    id: int
    tier: str
    title: str
    content: str
    importance: float
    is_pinned: bool
    access_count: int
    created_at: float
    updated_at: float
    tags: tuple[str, ...]
    owner_id: str = "legacy_global"
    workspace_id: str = "default"
    conversation_id: str = "default"
    shared: bool = False
    provenance: str = "user"
    embedding_model: str = "crc32-ngram-256"
    embedding_version: int = 1


@dataclass(frozen=True)
class HistoryEntry:
    id: int
    user_id: str
    workspace_id: str
    conversation_id: str
    role: str
    message: str
    language_code: str
    backend: str
    ts: float


class SQLiteMemoryEngine:
    """Thread-safe, crash-safe (WAL + synchronous=FULL) SQLite memory with strict owner/workspace isolation."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_and_migrate()

    def _init_and_migrate(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=FULL;")
            cur.execute("BEGIN IMMEDIATE;")
            try:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        tier TEXT NOT NULL CHECK(tier IN ('working', 'episodic', 'procedural', 'skill')),
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        importance REAL NOT NULL DEFAULT 0.5,
                        is_pinned INTEGER NOT NULL DEFAULT 0,
                        access_count INTEGER NOT NULL DEFAULT 0,
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        vector_json TEXT NOT NULL DEFAULT '[]',
                        owner_id TEXT NOT NULL DEFAULT 'legacy_global',
                        workspace_id TEXT NOT NULL DEFAULT 'default',
                        conversation_id TEXT NOT NULL DEFAULT 'default',
                        shared INTEGER NOT NULL DEFAULT 0,
                        provenance TEXT NOT NULL DEFAULT 'user',
                        embedding_model TEXT NOT NULL DEFAULT 'crc32-ngram-256',
                        embedding_version INTEGER NOT NULL DEFAULT 1,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    """
                )

                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS archived_memories (
                        id INTEGER PRIMARY KEY,
                        tier TEXT NOT NULL,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        importance REAL NOT NULL,
                        tags_json TEXT NOT NULL,
                        owner_id TEXT NOT NULL DEFAULT 'legacy_global',
                        archived_at REAL NOT NULL
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversation_meta (
                        user_id TEXT NOT NULL,
                        workspace_id TEXT NOT NULL,
                        conversation_id TEXT NOT NULL,
                        title TEXT DEFAULT '',
                        is_pinned INTEGER NOT NULL DEFAULT 0,
                        updated_at REAL NOT NULL DEFAULT 0,
                        PRIMARY KEY (user_id, workspace_id, conversation_id)
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversation_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL DEFAULT 'legacy_global',
                        workspace_id TEXT NOT NULL DEFAULT 'default',
                        conversation_id TEXT NOT NULL DEFAULT 'default',
                        role TEXT NOT NULL,
                        message TEXT NOT NULL,
                        language_code TEXT NOT NULL DEFAULT 'en',
                        backend TEXT NOT NULL DEFAULT 'local',
                        ts REAL NOT NULL
                    );
                    """
                )
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS removed_conversations (
                        user_id TEXT NOT NULL, workspace_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
                        PRIMARY KEY (user_id, workspace_id, conversation_id)
                    )
                """)
                # Transactional migration for existing v1 tables
                mem_cols = {r["name"] for r in cur.execute("PRAGMA table_info(memories)").fetchall()}
                for col, ddl in (
                    ("owner_id", "TEXT NOT NULL DEFAULT 'legacy_global'"),
                    ("workspace_id", "TEXT NOT NULL DEFAULT 'default'"),
                    ("conversation_id", "TEXT NOT NULL DEFAULT 'default'"),
                    ("shared", "INTEGER NOT NULL DEFAULT 0"),
                    ("provenance", "TEXT NOT NULL DEFAULT 'user'"),
                    ("embedding_model", "TEXT NOT NULL DEFAULT 'crc32-ngram-256'"),
                    ("embedding_version", "INTEGER NOT NULL DEFAULT 1"),
                ):
                    if col not in mem_cols:
                        cur.execute(f"ALTER TABLE memories ADD COLUMN {col} {ddl};")

                hist_cols = {r["name"] for r in cur.execute("PRAGMA table_info(conversation_history)").fetchall()}
                for col, ddl in (
                    ("workspace_id", "TEXT NOT NULL DEFAULT 'default'"),
                    ("conversation_id", "TEXT NOT NULL DEFAULT 'default'"),
                ):
                    if col not in hist_cols:
                        cur.execute(f"ALTER TABLE conversation_history ADD COLUMN {col} {ddl};")

                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS projects (
                        project_id TEXT PRIMARY KEY,
                        workspace_id TEXT NOT NULL,
                        owner_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL DEFAULT '',
                        repo_path TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS task_steps (
                        job_id TEXT NOT NULL,
                        step_id TEXT NOT NULL,
                        agent_role TEXT NOT NULL DEFAULT 'coordinator',
                        description TEXT NOT NULL DEFAULT '',
                        depends_on_json TEXT NOT NULL DEFAULT '[]',
                        status TEXT NOT NULL DEFAULT 'queued',
                        attempts INTEGER NOT NULL DEFAULT 0,
                        output TEXT NOT NULL DEFAULT '',
                        verification_json TEXT NOT NULL DEFAULT '{}',
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (job_id, step_id)
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS task_attempts (
                        attempt_id TEXT PRIMARY KEY,
                        job_id TEXT NOT NULL,
                        step_id TEXT NOT NULL,
                        attempt_num INTEGER NOT NULL,
                        agent_role TEXT NOT NULL,
                        model_id TEXT NOT NULL DEFAULT 'deterministic',
                        tool_calls_json TEXT NOT NULL DEFAULT '[]',
                        output TEXT NOT NULL DEFAULT '',
                        error TEXT,
                        tokens_used INTEGER NOT NULL DEFAULT 0,
                        cost_usd REAL NOT NULL DEFAULT 0.0,
                        verified INTEGER NOT NULL DEFAULT 0,
                        ts REAL NOT NULL
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS task_events (
                        event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        agent_role TEXT NOT NULL DEFAULT 'system',
                        summary TEXT NOT NULL,
                        payload_json TEXT NOT NULL DEFAULT '{}',
                        ts REAL NOT NULL
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS task_revisions (
                        revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL,
                        revision_num INTEGER NOT NULL,
                        user_id TEXT NOT NULL,
                        instruction TEXT NOT NULL,
                        ts REAL NOT NULL
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS artifacts (
                        artifact_id TEXT PRIMARY KEY,
                        job_id TEXT NOT NULL,
                        project_id TEXT NOT NULL DEFAULT '',
                        workspace_id TEXT NOT NULL DEFAULT 'default',
                        owner_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        artifact_type TEXT NOT NULL DEFAULT 'diff',
                        content TEXT NOT NULL,
                        verified INTEGER NOT NULL DEFAULT 0,
                        ts REAL NOT NULL
                    );
                    """
                )
                cur.execute("CREATE INDEX IF NOT EXISTS idx_events_job_seq ON task_events(job_id, event_seq);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_memories_owner_ws ON memories(owner_id, workspace_id, tier, importance DESC);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_history_owner_ws ON conversation_history(user_id, workspace_id, ts DESC);")

                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS workspaces (
                        workspace_id TEXT PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        workspace_id TEXT NOT NULL DEFAULT 'default',
                        objective TEXT NOT NULL,
                        status TEXT NOT NULL,
                        error_code TEXT,
                        result_output TEXT NOT NULL DEFAULT '',
                        steps_json TEXT NOT NULL DEFAULT '[]',
                        artifacts_json TEXT NOT NULL DEFAULT '[]',
                        verification_json TEXT NOT NULL DEFAULT '{}',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    """
                )
                job_cols = {r["name"] for r in cur.execute("PRAGMA table_info(jobs)").fetchall()}
                for col, ddl in (
                    ("project_id", "TEXT NOT NULL DEFAULT ''"),
                    ("parent_job_id", "TEXT NOT NULL DEFAULT ''"),
                    ("revision", "INTEGER NOT NULL DEFAULT 1"),
                    ("budget_tokens", "INTEGER NOT NULL DEFAULT 50000"),
                    ("budget_cost_usd", "REAL NOT NULL DEFAULT 1.0"),
                    ("spent_tokens", "INTEGER NOT NULL DEFAULT 0"),
                    ("spent_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
                    ("idempotency_key", "TEXT NOT NULL DEFAULT ''"),
                    ("claim_owner", "TEXT NOT NULL DEFAULT ''"),
                    ("claim_expires_at", "REAL NOT NULL DEFAULT 0.0"),
                    ("lease_generation", "INTEGER NOT NULL DEFAULT 0"),
                    ("execution_mode", "TEXT NOT NULL DEFAULT 'local'"),
                    ("data_class", "TEXT NOT NULL DEFAULT 'local_only'"),
                    ("is_offline", "INTEGER NOT NULL DEFAULT 0"),
                    ("attachment_refs_json", "TEXT NOT NULL DEFAULT '[]'"),
                    ("workflow_json", "TEXT NOT NULL DEFAULT '{}'"),
                ):
                    if col not in job_cols:
                        cur.execute(f"ALTER TABLE jobs ADD COLUMN {col} {ddl};")

                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS workspace_members (
                        workspace_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'member',
                        added_at REAL NOT NULL,
                        PRIMARY KEY (workspace_id, user_id)
                    );
                    """
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def append_history(
        self,
        user_id: str,
        role: str,
        message: str,
        language_code: str = "en",
        backend: str = "local",
        workspace_id: str = "default",
        conversation_id: str = "default",
    ) -> int:
        now = time.time()
        with self._lock:
            if self._conversation_removed(user_id, workspace_id, conversation_id):
                return 0
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO conversation_history (user_id, workspace_id, conversation_id, role, message, language_code, backend, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, workspace_id, conversation_id, role, message, language_code, backend, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def _conversation_removed(self, user_id: str, workspace_id: str, conversation_id: str) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM removed_conversations WHERE user_id=? AND workspace_id=? AND conversation_id=?",
            (user_id, workspace_id, conversation_id),
        ).fetchone() is not None

    def delete_conversation(self, user_id: str, workspace_id: str, conversation_id: str) -> int:
        scope = (user_id, workspace_id, conversation_id)
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO removed_conversations VALUES (?, ?, ?)", scope)
            count = self._conn.execute(
                "DELETE FROM conversation_history WHERE user_id=? AND workspace_id=? AND conversation_id=?", scope
            ).rowcount
            self._conn.execute(
                "DELETE FROM memories WHERE owner_id=? AND workspace_id=? AND conversation_id=? AND tier='episodic'", scope
            )
            return count

    @staticmethod
    def smart_generate_title(raw_text: str, max_len: int = 44) -> str:
        """Create a crisp, smart chat title from the first user prompt (Persian & English)."""
        import re as _re
        t = (raw_text or "").strip()
        t = _re.sub(r"```[\s\S]*?```", " ", t)
        t = _re.sub(r"https?://\S+", " ", t)
        t = _re.sub(r"\s+", " ", t).strip()
        # Strip common leading filler greetings/polite prefixes
        t = _re.sub(
            r"^(?:(?:سلام|درود|خسته نباشید|لطفا|لطفاً|ببین|میخواستم|میشه|می‌شه|خب|بیا|hi|hello|hey|please|can you|could you|tell me)[\s،,!.:-]+)+",
            "",
            t,
            flags=_re.IGNORECASE,
        ).strip()
        if not t:
            return "New Chat"
        # Take first sentence/clause if concise
        first = _re.split(r"[\n.!؟?]", t, maxsplit=1)[0].strip() or t
        if len(first) <= max_len:
            return first
        cut = first[:max_len].rsplit(" ", 1)[0].strip()
        return (cut or first[:max_len]).rstrip("،,:- ") + "…"

    def set_conversation_meta(
        self,
        user_id: str,
        workspace_id: str,
        conversation_id: str,
        title: str | None = None,
        is_pinned: bool | None = None,
    ) -> dict[str, object]:
        """Persist custom chat title and/or pinned state for a conversation."""
        import time as _t
        with self._lock:
            existing = self._conn.execute(
                "SELECT title, is_pinned FROM conversation_meta WHERE user_id = ? AND workspace_id = ? AND conversation_id = ?",
                (user_id, workspace_id, conversation_id),
            ).fetchone()
            cur_title = existing["title"] if existing else ""
            cur_pin = int(existing["is_pinned"]) if existing else 0
            new_title = (title.strip()[:80] if title is not None else cur_title)
            new_pin = (1 if is_pinned else 0) if is_pinned is not None else cur_pin
            self._conn.execute(
                """
                INSERT INTO conversation_meta (user_id, workspace_id, conversation_id, title, is_pinned, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, workspace_id, conversation_id)
                DO UPDATE SET title = excluded.title, is_pinned = excluded.is_pinned, updated_at = excluded.updated_at
                """,
                (user_id, workspace_id, conversation_id, new_title, new_pin, _t.time()),
            )
            self._conn.commit()
        return {"conversation_id": conversation_id, "title": new_title, "is_pinned": bool(new_pin)}

    def list_conversations(self, user_id: str, workspace_id: str) -> list[dict[str, object]]:
        """Summarize the user's threads with smart auto-titles and pinned-first ordering."""
        with self._lock:
            rows = self._conn.execute(
                """
                WITH thread_messages AS (
                    SELECT conversation_id, id, role, message, ts
                    FROM conversation_history WHERE user_id = ? AND workspace_id = ?
                )
                SELECT thread.conversation_id, MAX(thread.ts) AS updated_at,
                    COALESCE(meta.is_pinned, 0) AS is_pinned,
                    COALESCE(NULLIF(meta.title, ''), '') AS custom_title,
                    (SELECT first.message FROM thread_messages AS first
                     WHERE first.conversation_id = thread.conversation_id AND first.role = 'user'
                     ORDER BY first.id LIMIT 1) AS first_user_msg
                FROM thread_messages AS thread
                LEFT JOIN conversation_meta AS meta
                  ON meta.user_id = ? AND meta.workspace_id = ? AND meta.conversation_id = thread.conversation_id
                GROUP BY thread.conversation_id
                ORDER BY COALESCE(meta.is_pinned, 0) DESC, MAX(thread.id) DESC LIMIT 100
                """, (user_id, workspace_id, user_id, workspace_id),
            ).fetchall()
        out: list[dict[str, object]] = []
        for row in rows:
            d = dict(row)
            custom = str(d.pop("custom_title", "") or "").strip()
            first_msg = str(d.pop("first_user_msg", "") or "").strip()
            d["title"] = custom or self.smart_generate_title(first_msg)
            d["is_pinned"] = bool(d.get("is_pinned", 0))
            out.append(d)
        return out

    def get_history(
        self,
        user_id: str,
        workspace_id: str | None = None,
        conversation_id: str | None = None,
        limit: int = 50,
    ) -> list[HistoryEntry]:
        """Strictly scoped to the authenticated user_id (never falls back to other users' history)."""
        sql = "SELECT * FROM conversation_history WHERE user_id = ?"
        params: list[object] = [user_id]
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        if conversation_id:
            sql += " AND conversation_id = ?"
            params.append(conversation_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            entries = [
                HistoryEntry(
                    id=int(r["id"]),
                    user_id=str(r["user_id"]),
                    workspace_id=str(r["workspace_id"]),
                    conversation_id=str(r["conversation_id"]),
                    role=str(r["role"]),
                    message=str(r["message"]),
                    language_code=str(r["language_code"]),
                    backend=str(r["backend"]),
                    ts=float(r["ts"]),
                )
                for r in rows
            ]
            entries.reverse()
            return entries

    def checkpoint(self) -> None:
        with self._lock:
            self._conn.commit()
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def add(
        self,
        tier: str,
        title: str,
        content: str,
        importance: float = 0.5,
        is_pinned: bool = False,
        tags: Optional[list[str]] = None,
        owner_id: str = "system",
        workspace_id: str = "default",
        conversation_id: str = "default",
        shared: bool = False,
        provenance: str = "user",
    ) -> int:
        if tier not in VALID_TIERS:
            raise ValueError(f"Invalid memory tier '{tier}'. Must be one of {VALID_TIERS}.")
        now = time.time()
        clamped_importance = max(0.0, min(1.0, float(importance)))
        tags_json = json.dumps(tags or [], ensure_ascii=False)
        vector_json = json.dumps(embed_text(f"{title} {content}"))
        with self._lock:
            if self._conversation_removed(owner_id, workspace_id, conversation_id):
                return 0
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO memories (
                    tier, title, content, importance, is_pinned, access_count, tags_json, vector_json,
                    owner_id, workspace_id, conversation_id, shared, provenance,
                    embedding_model, embedding_version, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, 'crc32-ngram-256', 1, ?, ?)
                """,
                (
                    tier, title, content, clamped_importance, int(is_pinned), tags_json, vector_json,
                    owner_id, workspace_id, conversation_id, int(shared), provenance, now, now,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def search(
        self,
        query: str,
        tier: Optional[str] = None,
        limit: int = 5,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        include_shared: bool = False,
        conversation_id: str | None = None,
    ) -> list[MemoryRecord]:
        terms = [t.strip().lower() for t in query.split() if t.strip()]
        query_vec = embed_text(query)
        clauses: list[str] = []
        params: list[object] = []

        if owner_id is not None:
            if include_shared:
                if workspace_id:
                    clauses.append("((owner_id = ? AND workspace_id = ?) OR (shared = 1 AND workspace_id = ?))")
                    params.extend([owner_id, workspace_id, workspace_id])
                else:
                    clauses.append("(owner_id = ? OR (shared = 1 AND workspace_id = 'default'))")
                    params.append(owner_id)
            else:
                clauses.append("owner_id = ?")
                params.append(owner_id)
                if workspace_id:
                    clauses.append("workspace_id = ?")
                    params.append(workspace_id)

        if conversation_id is not None:
            clauses.append("conversation_id = ?")
            params.append(conversation_id)

        if tier:
            if tier not in VALID_TIERS:
                raise ValueError(f"Invalid memory tier '{tier}'.")
            clauses.append("tier = ?")
            params.append(tier)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM memories {where_sql} ORDER BY is_pinned DESC, importance DESC, updated_at DESC LIMIT 200"

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            scored: list[tuple[float, sqlite3.Row]] = []
            for row in rows:
                haystack = f"{row['title']} {row['content']} {row['tags_json']}".lower()
                term_hits = sum(1 for t in terms if t in haystack) if terms else 1
                row_vec = json.loads(row["vector_json"]) if row["vector_json"] else []
                sim = cosine_similarity(query_vec, row_vec) if row_vec else 0.0
                if terms and term_hits == 0 and sim < 0.45:
                    continue
                score = (term_hits * 2.0) + (sim * 3.0) + float(row["importance"]) + (1.5 if row["is_pinned"] else 0.0)
                scored.append((score, row))

            scored.sort(key=lambda item: item[0], reverse=True)
            selected = [row for _, row in scored[:limit]]

            if selected:
                now = time.time()
                ids = [int(r["id"]) for r in selected]
                placeholders = ",".join("?" for _ in ids)
                self._conn.execute(
                    f"UPDATE memories SET access_count = access_count + 1, updated_at = ? WHERE id IN ({placeholders})",
                    [now, *ids],
                )
                self._conn.commit()

            return [self._row_to_record(r) for r in selected]

    def export_user_data(self, owner_id: str) -> dict[str, object]:
        with self._lock:
            mems = [
                self._row_to_record(r).__dict__
                for r in self._conn.execute("SELECT * FROM memories WHERE owner_id = ?", (owner_id,)).fetchall()
            ]
            hist = [
                dict(r)
                for r in self._conn.execute("SELECT * FROM conversation_history WHERE user_id = ?", (owner_id,)).fetchall()
            ]
            return {"owner_id": owner_id, "memories": mems, "conversation_history": hist}

    def delete_user_data(self, owner_id: str) -> dict[str, int]:
        with self._lock:
            c1 = self._conn.execute("DELETE FROM memories WHERE owner_id = ?", (owner_id,)).rowcount
            c2 = self._conn.execute("DELETE FROM conversation_history WHERE user_id = ?", (owner_id,)).rowcount
            self._conn.commit()
            return {"deleted_memories": c1, "deleted_history": c2}

    def prune_low_value(self, min_importance: float = 0.25, archive_before_delete: bool = True) -> int:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE is_pinned = 0 AND importance < ? AND tier IN ('working', 'episodic')",
                (min_importance,),
            ).fetchall()
            if not rows:
                return 0
            now = time.time()
            cur = self._conn.cursor()
            if archive_before_delete:
                for r in rows:
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO archived_memories (id, tier, title, content, importance, tags_json, owner_id, archived_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (r["id"], r["tier"], r["title"], r["content"], r["importance"], r["tags_json"], r["owner_id"], now),
                    )
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            cur.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", ids)
            self._conn.commit()
            return len(ids)

    def consolidate(self, min_episodic_importance: float = 0.7) -> int:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE tier = 'episodic' AND importance >= ?",
                (min_episodic_importance,),
            ).fetchall()
            promoted = 0
            for r in rows:
                skill_title = f"Skill: {r['title']}"
                exists = self._conn.execute(
                    "SELECT 1 FROM memories WHERE tier = 'skill' AND title = ? AND owner_id = ?",
                    (skill_title, r["owner_id"]),
                ).fetchone()
                if not exists:
                    self.add(
                        tier="skill",
                        title=skill_title,
                        content=r["content"],
                        importance=min(1.0, float(r["importance"]) + 0.1),
                        is_pinned=bool(r["is_pinned"]),
                        tags=json.loads(r["tags_json"]),
                        owner_id=str(r["owner_id"]),
                        workspace_id=str(r["workspace_id"]),
                        shared=bool(r["shared"]),
                        provenance="consolidated",
                    )
                    promoted += 1
            return promoted

    def count(self, tier: Optional[str] = None, owner_id: Optional[str] = None) -> int:
        clauses: list[str] = []
        params: list[object] = []
        if tier:
            clauses.append("tier = ?")
            params.append(tier)
        if owner_id:
            clauses.append("owner_id = ?")
            params.append(owner_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            row = self._conn.execute(f"SELECT COUNT(*) AS c FROM memories {where_sql}", params).fetchone()
            return int(row["c"])


    def create_workspace(self, workspace_id: str, owner_id: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO workspaces (workspace_id, owner_id, created_at) VALUES (?, ?, ?)",
                (workspace_id, owner_id, now),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO workspace_members (workspace_id, user_id, role, added_at) VALUES (?, ?, 'owner', ?)",
                (workspace_id, owner_id, now),
            )
            self._conn.commit()

    def add_workspace_member(self, workspace_id: str, user_id: str, role: str = "member") -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO workspace_members (workspace_id, user_id, role, added_at) VALUES (?, ?, ?, ?)",
                (workspace_id, user_id, role, now),
            )
            self._conn.commit()

    def is_workspace_member(self, user_id: str, workspace_id: str) -> bool:
        if workspace_id == f"ws:{user_id}" or workspace_id == "default" and user_id == "system":
            return True
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM workspace_members WHERE workspace_id = ? AND user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
            if row is not None:
                return True
            owner_row = self._conn.execute(
                "SELECT 1 FROM workspaces WHERE workspace_id = ? AND owner_id = ?",
                (workspace_id, user_id),
            ).fetchone()
            return owner_row is not None


    def upsert_job(
        self,
        job_id: str,
        owner_id: str,
        workspace_id: str,
        objective: str,
        status: str,
        error_code: str | None = None,
        result_output: str = "",
        steps_json: str = "[]",
        artifacts_json: str = "[]",
        verification_json: str = "{}",
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, owner_id, workspace_id, objective, status, error_code,
                    result_output, steps_json, artifacts_json, verification_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    error_code = excluded.error_code,
                    result_output = excluded.result_output,
                    steps_json = excluded.steps_json,
                    artifacts_json = excluded.artifacts_json,
                    verification_json = excluded.verification_json,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id, owner_id, workspace_id, objective, status, error_code,
                    result_output, steps_json, artifacts_json, verification_json, now, now,
                ),
            )
            self._conn.commit()

    def update_job_structured_inputs(self, job_id: str, attachment_refs_json: str, workflow_json: str) -> None:
        with self._lock:
            self._conn.execute(
                'UPDATE jobs SET attachment_refs_json = ?, workflow_json = ? WHERE job_id = ?',
                (attachment_refs_json, workflow_json, job_id),
            )
            self._conn.commit()

    def get_job(self, job_id: str, owner_id: str | None = None) -> dict[str, object] | None:
        with self._lock:
            if owner_id:
                row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ? AND owner_id = ?", (job_id, owner_id)).fetchone()
            else:
                row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_jobs(self, owner_id: str, workspace_id: str | None = None, limit: int = 30) -> list[dict[str, object]]:
        sql = "SELECT * FROM jobs WHERE owner_id = ?"
        params: list[object] = [owner_id]
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def list_all_queued_jobs(self, limit: int = 50) -> list[dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def recover_interrupted_jobs(self) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET status = 'failed', error_code = 'INTERRUPTED_RECOVERY', updated_at = ? WHERE status = 'running'",
                (now,),
            )
            self._conn.commit()
            return int(cur.rowcount)


    def revoke_workspace_member(self, workspace_id: str, user_id: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM workspace_members WHERE workspace_id = ? AND user_id = ?",
                (workspace_id, user_id),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def create_project(
        self,
        project_id: str,
        workspace_id: str,
        owner_id: str,
        name: str,
        description: str = "",
        repo_path: str = "",
    ) -> dict[str, object]:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO projects (project_id, workspace_id, owner_id, name, description, repo_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    repo_path = excluded.repo_path,
                    updated_at = excluded.updated_at
                """,
                (project_id, workspace_id, owner_id, name, description, repo_path, now, now),
            )
            self._conn.commit()
            return self.get_project(project_id) or {}

    def get_project(self, project_id: str) -> dict[str, object] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_projects(self, workspace_id: str) -> list[dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM projects WHERE workspace_id = ? ORDER BY updated_at DESC",
                (workspace_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_job_v2(
        self,
        job_id: str,
        owner_id: str,
        workspace_id: str,
        objective: str,
        status: str,
        project_id: str = "",
        parent_job_id: str = "",
        revision: int = 1,
        error_code: str | None = None,
        result_output: str = "",
        steps_json: str = "[]",
        artifacts_json: str = "[]",
        verification_json: str = "{}",
        budget_tokens: int = 50000,
        budget_cost_usd: float = 1.0,
        spent_tokens: int = 0,
        spent_cost_usd: float = 0.0,
        idempotency_key: str = "",
        claim_owner: str = "",
        claim_expires_at: float = 0.0,
        execution_mode: str = "local",
        data_class: str = "local_only",
        is_offline: bool = False,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, owner_id, workspace_id, objective, status, error_code,
                    result_output, steps_json, artifacts_json, verification_json,
                    project_id, parent_job_id, revision, budget_tokens, budget_cost_usd,
                    spent_tokens, spent_cost_usd, idempotency_key, claim_owner, claim_expires_at,
                    execution_mode, data_class, is_offline, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    error_code = excluded.error_code,
                    result_output = excluded.result_output,
                    steps_json = excluded.steps_json,
                    artifacts_json = excluded.artifacts_json,
                    verification_json = excluded.verification_json,
                    revision = excluded.revision,
                    spent_tokens = excluded.spent_tokens,
                    spent_cost_usd = excluded.spent_cost_usd,
                    claim_owner = excluded.claim_owner,
                    claim_expires_at = excluded.claim_expires_at,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id, owner_id, workspace_id, objective, status, error_code,
                    result_output, steps_json, artifacts_json, verification_json,
                    project_id, parent_job_id, revision, budget_tokens, budget_cost_usd,
                    spent_tokens, spent_cost_usd, idempotency_key, claim_owner, claim_expires_at,
                    execution_mode, data_class, int(is_offline), now, now,
                ),
            )
            self._conn.commit()

    def claim_job_lease(self, job_id: str, worker_id: str, lease_seconds: float = 30.0) -> tuple[bool, int]:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE jobs SET claim_owner = ?, claim_expires_at = ?, lease_generation = lease_generation + 1, updated_at = ?
                WHERE job_id = ? AND (claim_owner = '' OR claim_expires_at < ? OR claim_owner = ?)
                """,
                (worker_id, now + lease_seconds, now, job_id, now, worker_id),
            )
            self._conn.commit()
            if cur.rowcount != 1:
                return False, 0
            row = self._conn.execute("SELECT lease_generation FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return True, int(row["lease_generation"]) if row else 0

    def commit_fenced_result(
        self,
        job_id: str,
        generation: int,
        status: str,
        result_output: str,
        verification_json: str,
        error_code: str | None = None,
    ) -> bool:
        """Commit job result only if lease_generation matches (rejects late results from expired leases)."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE jobs SET status = ?, result_output = ?, verification_json = ?, error_code = ?, updated_at = ?
                WHERE job_id = ? AND lease_generation = ?
                """,
                (status, result_output, verification_json, error_code, now, job_id, generation),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def list_child_jobs(self, parent_job_id: str) -> list[dict[str, object]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM jobs WHERE parent_job_id = ?", (parent_job_id,)).fetchall()
            return [dict(r) for r in rows]

    def append_task_event(
        self,
        job_id: str,
        event_type: str,
        summary: str,
        agent_role: str = "system",
        payload: dict[str, object] | None = None,
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO task_events (job_id, event_type, agent_role, summary, payload_json, ts)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, event_type, agent_role, summary, json.dumps(payload or {}, ensure_ascii=False), now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_task_events(self, job_id: str, after_seq: int = 0, limit: int = 200) -> list[dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM task_events WHERE job_id = ? AND event_seq > ? ORDER BY event_seq ASC LIMIT ?",
                (job_id, after_seq, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_task_attempt(
        self,
        attempt_id: str,
        job_id: str,
        step_id: str,
        attempt_num: int,
        agent_role: str,
        model_id: str,
        output: str,
        verified: bool,
        error: str | None = None,
        tool_calls: list[str] | None = None,
        tokens_used: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO task_attempts (
                    attempt_id, job_id, step_id, attempt_num, agent_role, model_id,
                    tool_calls_json, output, error, tokens_used, cost_usd, verified, ts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id, job_id, step_id, attempt_num, agent_role, model_id,
                    json.dumps(tool_calls or [], ensure_ascii=False), output, error,
                    tokens_used, cost_usd, int(verified), now,
                ),
            )
            self._conn.commit()

    def get_task_attempts(self, job_id: str) -> list[dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM task_attempts WHERE job_id = ? ORDER BY ts ASC",
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_task_revision(self, job_id: str, revision_num: int, user_id: str, instruction: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO task_revisions (job_id, revision_num, user_id, instruction, ts) VALUES (?, ?, ?, ?, ?)",
                (job_id, revision_num, user_id, instruction, now),
            )
            self._conn.commit()

    def get_task_revisions(self, job_id: str) -> list[dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM task_revisions WHERE job_id = ? ORDER BY revision_num ASC",
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_artifact(
        self,
        artifact_id: str,
        job_id: str,
        workspace_id: str,
        owner_id: str,
        name: str,
        artifact_type: str,
        content: str,
        verified: bool,
        project_id: str = "",
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO artifacts (
                    artifact_id, job_id, project_id, workspace_id, owner_id, name, artifact_type, content, verified, ts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (artifact_id, job_id, project_id, workspace_id, owner_id, name, artifact_type, content, int(verified), now),
            )
            self._conn.commit()

    def get_artifact(self, artifact_id: str) -> dict[str, object] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_artifacts(self, workspace_id: str, job_id: str | None = None) -> list[dict[str, object]]:
        sql = "SELECT * FROM artifacts WHERE workspace_id = ?"
        params: list[object] = [workspace_id]
        if job_id:
            sql += " AND job_id = ?"
            params.append(job_id)
        sql += " ORDER BY ts DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            try:
                self.checkpoint()
            except sqlite3.Error:
                pass
            self._conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=int(row["id"]),
            tier=str(row["tier"]),
            title=str(row["title"]),
            content=str(row["content"]),
            importance=float(row["importance"]),
            is_pinned=bool(row["is_pinned"]),
            access_count=int(row["access_count"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            tags=tuple(json.loads(row["tags_json"])),
            owner_id=str(row["owner_id"]),
            workspace_id=str(row["workspace_id"]),
            conversation_id=str(row["conversation_id"]),
            shared=bool(row["shared"]),
            provenance=str(row["provenance"]),
            embedding_model=str(row["embedding_model"]),
            embedding_version=int(row["embedding_version"]),
        )
