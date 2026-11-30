"""Veltn Core v1.1.0 — Clean-Room Next-Gen Persistent Session Memory (SQLite WAL + FTS5 + Veltn-C v1.1.0 SIMD + 3-Tier Progressive Disclosure + Anti-Recursion Shield)."""

from __future__ import annotations

import array
import hashlib
import math
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.veltn_vectordb import normalize_text

# Strip any injected memory block before recording to prevent recursive self-observation loops
_RECURSION_TAG_RE = re.compile(r"<veltn-session-memory>[\s\S]*?</veltn-session-memory>", re.IGNORECASE)

_IMPORTANCE_WEIGHTS: dict[str, float] = {
    "decision": 1.00,
    "bugfix": 0.95,
    "code_change": 0.90,
    "preference": 0.88,
    "warroom_consensus": 0.92,
    "fact": 0.78,
    "tool_result": 0.72,
    "chat": 0.55,
}


class VeltnChronicleMemory:
    """In-process zero-IPC persistent memory across sessions with 3-tier token-efficient Progressive Disclosure."""

    def __init__(self, data_dir: Path, embed_fn: Callable[[str], Any]) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "veltn_chronicle_memory.db"
        self._embed_fn = embed_fn
        self._lock = threading.RLock()
        self.fts5_enabled = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL DEFAULT 'default',
                    session_id TEXT NOT NULL DEFAULT 'main',
                    obs_type TEXT NOT NULL DEFAULT 'chat',
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    norm_text TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 0.7,
                    sha256 TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_obs_ws_time ON observations(workspace_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_obs_sha ON observations(workspace_id, sha256);
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS observations_fts
                    USING fts5(obs_id UNINDEXED, workspace_id UNINDEXED, norm_text, tokenize='unicode61')
                    """
                )
                self.fts5_enabled = True
            except sqlite3.OperationalError:
                self.fts5_enabled = False

    @staticmethod
    def _clean_text(text: str) -> str:
        stripped = _RECURSION_TAG_RE.sub("", text or "").strip()
        return re.sub(r"\s+", " ", stripped).strip()

    @staticmethod
    def _compress_to_one_line(text: str, max_chars: int = 135) -> str:
        clean = re.sub(r"\s+", " ", (text or "")).strip()
        if len(clean) <= max_chars:
            return clean
        cut = clean[:max_chars].rsplit(" ", 1)[0].strip()
        return (cut or clean[:max_chars]) + "…"

    def record_observation(
        self,
        *,
        title: str,
        detail: str,
        obs_type: str = "chat",
        workspace_id: str = "default",
        session_id: str = "main",
        importance: Optional[float] = None,
    ) -> dict[str, Any]:
        """Compress, deduplicate, embed, and persist an agent observation across sessions."""
        clean_title = self._clean_text(title)[:140]
        clean_detail = self._clean_text(detail)[:2400]
        if not clean_title and not clean_detail:
            return {"ok": False, "skipped": True, "reason": "Empty observation"}
        if not clean_title:
            clean_title = self._compress_to_one_line(clean_detail, 70)

        summary = self._compress_to_one_line(clean_detail or clean_title, 135)
        combined = f"{clean_title}. {clean_detail}"
        norm = normalize_text(combined)
        sha = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        imp = float(importance if importance is not None else _IMPORTANCE_WEIGHTS.get(obs_type, 0.65))

        raw_vec = self._embed_fn(combined[:1200])
        vec_buf = raw_vec if (isinstance(raw_vec, array.array) and raw_vec.typecode == "f") else array.array("f", raw_vec)
        now = time.time()

        with self._lock, self._connect() as conn:
            dup = conn.execute(
                "SELECT id FROM observations WHERE workspace_id = ? AND sha256 = ?",
                (workspace_id, sha),
            ).fetchone()
            if dup:
                conn.execute("UPDATE observations SET created_at = ?, importance = MAX(importance, ?) WHERE id = ?", (now, imp, int(dup["id"])))
                return {"ok": True, "deduplicated": True, "id": int(dup["id"])}

            cur = conn.execute(
                """
                INSERT INTO observations(workspace_id, session_id, obs_type, title, summary, detail, norm_text, importance, sha256, dim, vec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (workspace_id, session_id, obs_type, clean_title, summary, clean_detail, norm, imp, sha, len(vec_buf), vec_buf.tobytes(), now),
            )
            obs_id = int(cur.lastrowid)
            if self.fts5_enabled:
                conn.execute(
                    "INSERT INTO observations_fts(obs_id, workspace_id, norm_text) VALUES (?, ?, ?)",
                    (obs_id, workspace_id, norm),
                )
        return {"ok": True, "deduplicated": False, "id": obs_id, "summary": summary}

    def _fts_hits(self, query: str, workspace_id: str, limit: int = 30) -> dict[int, float]:
        if not self.fts5_enabled:
            return {}
        toks = [t for t in re.findall(r"[\w]+", normalize_text(query)) if len(t) >= 2][:10]
        if not toks:
            return {}
        fts_q = " OR ".join(f'"{t}"' for t in toks)
        out: dict[int, float] = {}
        try:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    "SELECT obs_id, bm25(observations_fts) AS r FROM observations_fts WHERE workspace_id = ? AND observations_fts MATCH ? ORDER BY r LIMIT ?",
                    (workspace_id, fts_q, int(limit)),
                ).fetchall()
            for r in rows:
                val = abs(float(r["r"]))
                out[int(r["obs_id"])] = min(1.0, val / (val + 2.0)) if val > 0 else 0.5
        except Exception:
            return {}
        return out

    def build_progressive_context(
        self,
        query: str,
        native_core: Any,
        workspace_id: str = "default",
        index_limit: int = 8,
        expand_limit: int = 3,
    ) -> dict[str, Any]:
        """
        3-Tier Progressive Disclosure (Token-Efficient Persistent Context):
          Tier 1: Ultra-compact index table of recent high-value observations (~15 tokens/row)
          Tier 2: Full detail expansion ONLY for top C-SIMD + FTS5 + Time-Decay matches
          Tier 3: Wrapped in <veltn-session-memory> anti-recursion guard tags
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, obs_type, title, summary, detail, importance, dim, vec, created_at FROM observations WHERE workspace_id = ? ORDER BY created_at DESC LIMIT 200",
                (workspace_id,),
            ).fetchall()
        if not rows:
            return {"context": "", "index_count": 0, "expanded_count": 0, "tokens_saved_est": 0}

        now = time.time()
        raw_q = self._embed_fn(query)
        q_buf = raw_q if (isinstance(raw_q, array.array) and raw_q.typecode == "f") else array.array("f", raw_q)
        dim = len(q_buf)

        # Build contiguous C-SIMD float32 matrix for matching-dimension vectors
        valid_rows = []
        mat = array.array("f")
        for r in rows:
            if int(r["dim"]) == dim:
                v = array.array("f")
                v.frombytes(r["vec"])
                if len(v) == dim:
                    valid_rows.append(r)
                    mat.extend(v)

        cos_scores = native_core.cosine_batch_normed_buffer(q_buf, mat, len(valid_rows), dim) if valid_rows else []
        fts_map = self._fts_hits(query, workspace_id, limit=30)

        scored: list[tuple[float, sqlite3.Row]] = []
        for r, cos in zip(valid_rows, cos_scores):
            age_days = max(0.0, (now - float(r["created_at"])) / 86400.0)
            decay = math.exp(-0.04 * age_days)  # Gentle 17-day half-life
            fts = fts_map.get(int(r["id"]), 0.0)
            imp = float(r["importance"])
            score = (0.52 * float(cos) + 0.28 * fts + 0.20 * imp) * (0.75 + 0.25 * decay)
            scored.append((score, r))
        scored.sort(key=lambda x: x[0], reverse=True)

        # Tier 1: Compact index of most recent observations
        recent_index = rows[:index_limit]
        lines = ["<veltn-session-memory>", "## Session Timeline Index (Compact)"]
        for r in recent_index:
            lines.append(f"- #{r['id']} [{r['obs_type']}] {r['title']}: {r['summary']}")

        # Tier 2: Expand full detail ONLY for high-relevance matches
        expanded = [r for sc, r in scored[:expand_limit] if sc >= 0.26]
        if expanded:
            lines.append("\n## Relevant Expanded Context")
            for r in expanded:
                lines.append(f"### #{r['id']} [{r['obs_type']}] {r['title']}\n{r['detail'][:600]}")
        lines.append("</veltn-session-memory>")

        ctx_text = "\n".join(lines)
        full_dump_chars = sum(len(str(r["detail"])) for r in rows[:25])
        saved_tokens = max(0, (full_dump_chars - len(ctx_text)) // 4)
        return {
            "context": ctx_text,
            "index_count": len(recent_index),
            "expanded_count": len(expanded),
            "total_observations": len(rows),
            "tokens_saved_est": saved_tokens,
        }

    def stats(self, workspace_id: str = "default") -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM observations WHERE workspace_id = ?", (workspace_id,)).fetchone()[0])
            recent = conn.execute(
                "SELECT id, obs_type, title, summary, importance, created_at FROM observations WHERE workspace_id = ? ORDER BY created_at DESC LIMIT 8",
                (workspace_id,),
            ).fetchall()
        return {
            "total_observations": cnt,
            "fts5_enabled": self.fts5_enabled,
            "db_bytes": self.db_path.stat().st_size if self.db_path.is_file() else 0,
            "recent": [dict(r) for r in recent],
        }
