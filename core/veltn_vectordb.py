"""Veltn Core v1.1.3 — Persistent Dual-Backend Vector Database (SQLite Binary Float32 + FTS5 + C-SIMD & Qdrant REST HNSW)."""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional


def normalize_text(text: str) -> str:
    return (text or "").casefold().replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")


def _l2_normalize(vec: list[float]) -> array.array:
    buf = array.array("f", (float(x) for x in vec))
    norm = math.sqrt(sum(x * x for x in buf))
    if norm > 1e-12:
        inv = 1.0 / norm
        for i in range(len(buf)):
            buf[i] *= inv
    return buf


class VeltnEmbedder:
    """Pluggable embedder: zero-dependency local float32 vectors OR any OpenAI-compatible /v1/embeddings endpoint."""

    def __init__(
        self,
        local_embed_fn: Callable[[str], Any],
        mode: str = "local",
        endpoint_url: str = "",
        model: str = "bge-m3",
        api_key: str = "",
        timeout_sec: float = 10.0,
    ) -> None:
        self._local_embed_fn = local_embed_fn
        self.mode = mode if mode in ("local", "openai_compat") else "local"
        self.endpoint_url = (endpoint_url or "").strip()
        self.model = (model or "bge-m3").strip()
        self.api_key = (api_key or "").strip()
        self.timeout_sec = timeout_sec
        self.last_error: str = ""

    def _embed_local(self, text: str) -> array.array:
        raw = self._local_embed_fn(text)
        if isinstance(raw, array.array) and raw.typecode == "f":
            return raw
        return _l2_normalize(list(raw))

    def _embed_remote(self, text: str) -> Optional[array.array]:
        if not self.endpoint_url:
            return None
        url = self.endpoint_url
        if not url.rstrip("/").endswith("/embeddings"):
            url = url.rstrip("/") + "/v1/embeddings"
        payload = json.dumps({"model": self.model, "input": text[:8000]}).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            items = data.get("data") or []
            if items and isinstance(items[0], dict) and isinstance(items[0].get("embedding"), list):
                self.last_error = ""
                return _l2_normalize(items[0]["embedding"])
            if isinstance(data.get("embedding"), list):
                self.last_error = ""
                return _l2_normalize(data["embedding"])
        except Exception as exc:
            self.last_error = str(exc)
        return None

    def embed(self, text: str) -> array.array:
        if self.mode == "openai_compat" and self.endpoint_url:
            vec = self._embed_remote(text)
            if vec is not None and len(vec) > 0:
                return vec
        return self._embed_local(text)

    def test_remote(self) -> dict[str, Any]:
        if self.mode != "openai_compat" or not self.endpoint_url:
            v = self._embed_local("veltn test")
            return {"ok": True, "mode": "local", "dim": len(v), "latency_ms": 0.1}
        t0 = time.perf_counter()
        v = self._embed_remote("veltn embedding connectivity test")
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if v is not None:
            return {"ok": True, "mode": "openai_compat", "dim": len(v), "model": self.model, "latency_ms": ms}
        return {"ok": False, "mode": "openai_compat", "error": self.last_error or "Endpoint unreachable", "latency_ms": ms}


class SQLiteVectorStore:
    """Persistent SQLite Vector DB storing raw float32 BLOBs + FTS5 full-text index + in-memory C-SIMD matrix cache."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.fts5_enabled = False
        self._cache_version = 0
        self._cache_loaded_version = -1
        self._cache_dim = 0
        self._cache_meta: list[tuple[int, str, str, int, str]] = []  # (chunk_row_id, doc_id, filename, chunk_idx, text)
        self._cache_buf = array.array("f")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL DEFAULT '',
                    chars INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    added_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    norm_text TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_dim ON chunks(dim);
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                    USING fts5(chunk_id UNINDEXED, doc_id UNINDEXED, norm_text, tokenize='unicode61')
                    """
                )
                self.fts5_enabled = True
            except sqlite3.OperationalError:
                self.fts5_enabled = False

    def _invalidate_cache(self) -> None:
        self._cache_version += 1

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        chars: int,
        sha256: str,
        chunks: list[tuple[int, str, array.array]],
        added_at: Optional[float] = None,
    ) -> dict[str, Any]:
        ts = float(added_at if added_at is not None else time.time())
        with self._lock, self._connect() as conn:
            # Deduplicate identical filename + sha256 if already present
            if sha256:
                existing = conn.execute(
                    "SELECT id FROM documents WHERE filename = ? AND sha256 = ?",
                    (filename, sha256),
                ).fetchone()
                if existing:
                    old_id = str(existing["id"])
                    if self.fts5_enabled:
                        conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (old_id,))
                    conn.execute("DELETE FROM documents WHERE id = ?", (old_id,))

            conn.execute(
                "INSERT OR REPLACE INTO documents(id, filename, sha256, chars, chunk_count, added_at) VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, filename, sha256, int(chars), len(chunks), ts),
            )
            if self.fts5_enabled:
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

            fts_rows: list[tuple[int, str, str]] = []
            for idx, text, vec in chunks:
                buf = vec if (isinstance(vec, array.array) and vec.typecode == "f") else array.array("f", vec)
                norm = normalize_text(text)
                cur = conn.execute(
                    "INSERT INTO chunks(doc_id, chunk_idx, text, norm_text, dim, vec) VALUES (?, ?, ?, ?, ?, ?)",
                    (doc_id, int(idx), text, norm, len(buf), buf.tobytes()),
                )
                if self.fts5_enabled and cur.lastrowid is not None:
                    fts_rows.append((int(cur.lastrowid), doc_id, norm))
            if self.fts5_enabled and fts_rows:
                conn.executemany(
                    "INSERT INTO chunks_fts(chunk_id, doc_id, norm_text) VALUES (?, ?, ?)",
                    fts_rows,
                )
            self._invalidate_cache()
        return {"ok": True, "doc_id": doc_id, "filename": filename, "chunk_count": len(chunks), "chars": chars}

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not row:
                return {"ok": False, "error": f"Document not found: {doc_id}"}
            if self.fts5_enabled:
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self._invalidate_cache()
        return {"ok": True, "deleted": doc_id}

    def list_documents(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, filename, chars, chunk_count, added_at FROM documents ORDER BY added_at DESC"
            ).fetchall()
        docs = [
            {
                "id": str(r["id"]),
                "filename": str(r["filename"]),
                "chars": int(r["chars"]),
                "chunk_count": int(r["chunk_count"]),
                "added_at": float(r["added_at"]),
            }
            for r in rows
        ]
        return {
            "documents": docs,
            "total_documents": len(docs),
            "total_chunks": sum(d["chunk_count"] for d in docs),
        }

    def iter_all_chunks(self, max_per_doc: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.filename, c.chunk_idx, c.text
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.chunk_idx < ?
                ORDER BY d.added_at DESC, c.chunk_idx ASC
                """,
                (int(max_per_doc),),
            ).fetchall()
        return [{"filename": str(r["filename"]), "idx": int(r["chunk_idx"]), "text": str(r["text"])} for r in rows]

    def _ensure_matrix_cache(self, target_dim: int) -> tuple[list[tuple[int, str, str, int, str]], array.array]:
        with self._lock:
            if self._cache_loaded_version == self._cache_version and self._cache_dim == target_dim:
                return self._cache_meta, self._cache_buf
            meta: list[tuple[int, str, str, int, str]] = []
            buf = array.array("f")
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT c.id, c.doc_id, d.filename, c.chunk_idx, c.text, c.vec
                    FROM chunks c
                    JOIN documents d ON d.id = c.doc_id
                    WHERE c.dim = ?
                    ORDER BY c.id ASC
                    """,
                    (int(target_dim),),
                ).fetchall()
            for r in rows:
                row_vec = array.array("f")
                row_vec.frombytes(r["vec"])
                if len(row_vec) == target_dim:
                    meta.append((int(r["id"]), str(r["doc_id"]), str(r["filename"]), int(r["chunk_idx"]), str(r["text"])))
                    buf.extend(row_vec)
            self._cache_meta = meta
            self._cache_buf = buf
            self._cache_dim = target_dim
            self._cache_loaded_version = self._cache_version
            return meta, buf

    def _fts5_scores(self, query: str, limit: int = 60) -> dict[int, float]:
        if not self.fts5_enabled:
            return {}
        tokens = [t for t in re.findall(r"[\w]+", normalize_text(query)) if len(t) >= 2][:12]
        if not tokens:
            return {}
        fts_query = " OR ".join(f'"{t}"' for t in tokens)
        scores: dict[int, float] = {}
        try:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    "SELECT chunk_id, bm25(chunks_fts) AS rank FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                    (fts_query, int(limit)),
                ).fetchall()
            for r in rows:
                # SQLite bm25 returns negative values (more negative = better match)
                raw = abs(float(r["rank"]))
                scores[int(r["chunk_id"])] = min(1.0, raw / (raw + 2.0)) if raw > 0 else 0.5
        except Exception:
            return {}
        return scores

    def search(self, query: str, q_buf: array.array, native_core: Any, top_k: int = 4) -> list[dict[str, Any]]:
        if not (query or "").strip() or len(q_buf) == 0:
            return []
        dim = len(q_buf)
        meta, docs_buf = self._ensure_matrix_cache(dim)
        if not meta:
            return []

        cos_scores = native_core.cosine_batch_normed_buffer(q_buf, docs_buf, len(meta), dim)
        fts_map = self._fts5_scores(query, limit=max(40, top_k * 10))
        q_tokens = set(re.findall(r"[\w]+", normalize_text(query)))

        scored: list[tuple[float, str, int, str]] = []
        for (cid, _doc_id, fname, cidx, text), cos in zip(meta, cos_scores):
            c_tokens = set(re.findall(r"[\w]+", normalize_text(text)))
            lex = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            fts = fts_map.get(cid, 0.0)
            score = 0.60 * float(cos) + 0.25 * fts + 0.15 * lex
            if score > 0.12:
                scored.append((score, fname, cidx, text))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "filename": fname,
                "chunk_idx": cidx,
                "score": round(sc, 3),
                "text": text,
                "backend": "sqlite_simd_fts5" if self.fts5_enabled else "sqlite_simd",
            }
            for sc, fname, cidx, text in scored[:top_k]
        ]

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            doc_cnt = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunk_cnt = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            dim_row = conn.execute("SELECT dim FROM chunks LIMIT 1").fetchone()
            dim = int(dim_row["dim"]) if dim_row else 0
        db_bytes = self.db_path.stat().st_size if self.db_path.is_file() else 0
        return {
            "backend": "sqlite",
            "db_path": str(self.db_path.name),
            "db_bytes": db_bytes,
            "total_documents": doc_cnt,
            "total_vectors": chunk_cnt,
            "vector_dim": dim,
            "fts5_enabled": self.fts5_enabled,
            "storage_format": "SQLite WAL + Binary Float32 BLOB + Veltn-C v1.0.1 SIMD",
        }


class QdrantRestVectorStore:
    """Zero-dependency Qdrant Vector DB client over REST API (HNSW index, Cosine distance)."""

    def __init__(self, url: str = "http://127.0.0.1:6333", collection: str = "veltn_knowledge", api_key: str = "", timeout_sec: float = 8.0) -> None:
        self.url = (url or "http://127.0.0.1:6333").strip().rstrip("/")
        self.collection = re.sub(r"[^a-zA-Z0-9_\-]", "_", (collection or "veltn_knowledge").strip()) or "veltn_knowledge"
        self.api_key = (api_key or "").strip()
        self.timeout_sec = timeout_sec

    def _request(self, method: str, path: str, payload: Optional[dict[str, Any]] = None) -> tuple[int, dict[str, Any]]:
        full_url = f"{self.url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["api-key"] = self.api_key
        req = urllib.request.Request(full_url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else {}
            except Exception:
                body = {"error": raw}
            return int(err.code), body

    def health_check(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            code, data = self._request("GET", f"/collections/{self.collection}")
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if code == 200:
                pts = data.get("result", {}).get("points_count", 0)
                return {"ok": True, "collection": self.collection, "points_count": pts, "latency_ms": ms}
            if code == 404:
                return {"ok": True, "collection": self.collection, "points_count": 0, "note": "Server reachable; collection will be auto-created on first upload.", "latency_ms": ms}
            return {"ok": False, "status_code": code, "error": str(data), "latency_ms": ms}
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"ok": False, "error": str(exc), "latency_ms": ms}

    def ensure_collection(self, dim: int) -> bool:
        code, _ = self._request("GET", f"/collections/{self.collection}")
        if code == 200:
            return True
        code2, _ = self._request(
            "PUT",
            f"/collections/{self.collection}",
            {"vectors": {"size": int(dim), "distance": "Cosine"}},
        )
        return 200 <= code2 < 300

    def upsert_document(self, doc_id: str, filename: str, chunks: list[tuple[int, str, array.array]]) -> bool:
        if not chunks:
            return True
        dim = len(chunks[0][2])
        if not self.ensure_collection(dim):
            return False
        points = []
        for idx, text, vec in chunks:
            pid = int(hashlib.sha256(f"{doc_id}:{idx}".encode("utf-8")).hexdigest()[:15], 16)
            points.append(
                {
                    "id": pid,
                    "vector": [float(x) for x in vec],
                    "payload": {"doc_id": doc_id, "filename": filename, "chunk_idx": int(idx), "text": text},
                }
            )
        # Upsert in batches of 100
        for i in range(0, len(points), 100):
            code, _ = self._request("PUT", f"/collections/{self.collection}/points?wait=true", {"points": points[i : i + 100]})
            if not (200 <= code < 300):
                return False
        return True

    def delete_document(self, doc_id: str) -> bool:
        try:
            code, _ = self._request(
                "POST",
                f"/collections/{self.collection}/points/delete?wait=true",
                {"filter": {"must": [{"key": "doc_id", "match": {"value": doc_id}}]}},
            )
            return 200 <= code < 300
        except Exception:
            return False

    def search(self, q_buf: array.array, top_k: int = 4) -> list[dict[str, Any]]:
        code, data = self._request(
            "POST",
            f"/collections/{self.collection}/points/search",
            {"vector": [float(x) for x in q_buf], "limit": int(top_k), "with_payload": True},
        )
        if code != 200:
            return []
        hits: list[dict[str, Any]] = []
        for item in data.get("result") or []:
            pl = item.get("payload") or {}
            hits.append(
                {
                    "filename": str(pl.get("filename", "doc")),
                    "chunk_idx": int(pl.get("chunk_idx", 0)),
                    "score": round(float(item.get("score", 0.0)), 3),
                    "text": str(pl.get("text", "")),
                    "backend": "qdrant_hnsw",
                }
            )
        return hits
