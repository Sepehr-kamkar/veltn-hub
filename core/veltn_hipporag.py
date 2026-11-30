"""Veltn Core v1.1.0 — HippoRAG 2 Multi-Hop Knowledge Graph + Personalized PageRank (Zero-Dep SQLite WAL)."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from core.veltn_vectordb import normalize_text

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "what", "when", "where", "which", "does", "into",
    "are", "was", "were", "will", "would", "could", "should", "about", "there", "their", "them", "then", "than",
    "است", "هست", "این", "آن", "برای", "با", "از", "در", "به", "که", "را", "یک", "های", "می", "شود", "کرد", "کنند",
    "دارد", "دارند", "بود", "باشد", "چیست", "چگونه", "کدام", "استفاده", "میکند", "می‌کند",
}


def extract_entities(text: str, max_entities: int = 24) -> list[str]:
    """Extract clean normalized concept/entity nodes (English multi-word phrases, technical IDs & Persian terms)."""
    raw = text or ""
    found: list[str] = []
    seen: set[str] = set()

    def _add(cand: str) -> None:
        norm = normalize_text(cand).strip(" .,;:!?()[]{}\"'`«»")
        if len(norm) < 3 or norm in _STOPWORDS or norm.isdigit():
            return
        if norm not in seen:
            seen.add(norm)
            found.append(norm)

    # 1. Capitalized multi-word proper nouns (e.g. "Project Apollo", "Titan Engine", "Liquid Methane")
    for m in re.findall(r"\b[A-Z][a-zA-Z0-9_-]+(?:\s+[A-Z][a-zA-Z0-9_-]+){1,3}\b", raw):
        _add(m)

    # 2. Code/technical identifiers (snake_case, camelCase, dotted names)
    for m in re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_.-]{3,}\b", raw):
        if "_" in m or "." in m or any(c.isupper() for c in m[1:]):
            _add(m)

    # 3. Significant individual tokens (Persian + English >= 4 chars)
    for tok in re.findall(r"[\w]{4,}", normalize_text(raw)):
        _add(tok)

    return found[:max_entities]


class VeltnHippoGraphRAG:
    """Hippocampal Knowledge Graph with Personalized PageRank for single-step multi-hop associative retrieval."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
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
                CREATE TABLE IF NOT EXISTS graph_passages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    text TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_gp_doc ON graph_passages(doc_id);

                CREATE TABLE IF NOT EXISTS graph_nodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL
                );

                CREATE TABLE IF NOT EXISTS graph_node_passages (
                    node_id INTEGER NOT NULL,
                    passage_id INTEGER NOT NULL,
                    doc_id TEXT NOT NULL,
                    PRIMARY KEY (node_id, passage_id)
                );
                CREATE INDEX IF NOT EXISTS idx_gnp_doc ON graph_node_passages(doc_id);

                CREATE TABLE IF NOT EXISTS graph_edges (
                    src INTEGER NOT NULL,
                    dst INTEGER NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    doc_id TEXT NOT NULL,
                    PRIMARY KEY (src, dst, doc_id)
                );
                CREATE INDEX IF NOT EXISTS idx_ge_doc ON graph_edges(doc_id);
                """
            )

    def index_document_chunks(self, doc_id: str, filename: str, chunks: list[tuple[int, str]]) -> dict[str, Any]:
        """Extract entities and co-occurrence edges for every chunk in a document."""
        with self._lock, self._connect() as conn:
            self._delete_doc_locked(conn, doc_id)
            total_nodes = 0
            total_edges = 0
            for chunk_idx, text in chunks:
                cur = conn.execute(
                    "INSERT INTO graph_passages(doc_id, filename, chunk_idx, text) VALUES (?, ?, ?, ?)",
                    (doc_id, filename, int(chunk_idx), text),
                )
                pid = int(cur.lastrowid)
                ents = extract_entities(text)
                node_ids: list[int] = []
                for ent in ents:
                    conn.execute("INSERT OR IGNORE INTO graph_nodes(name) VALUES (?)", (ent,))
                    nid = int(conn.execute("SELECT id FROM graph_nodes WHERE name = ?", (ent,)).fetchone()["id"])
                    node_ids.append(nid)
                    conn.execute(
                        "INSERT OR IGNORE INTO graph_node_passages(node_id, passage_id, doc_id) VALUES (?, ?, ?)",
                        (nid, pid, doc_id),
                    )
                total_nodes += len(node_ids)
                # Connect co-occurring entities inside the same passage bidirectionally
                for i in range(len(node_ids)):
                    for j in range(i + 1, min(len(node_ids), i + 10)):
                        u, v = node_ids[i], node_ids[j]
                        if u == v:
                            continue
                        conn.execute(
                            "INSERT OR REPLACE INTO graph_edges(src, dst, weight, doc_id) VALUES (?, ?, 1.0, ?)",
                            (u, v, doc_id),
                        )
                        conn.execute(
                            "INSERT OR REPLACE INTO graph_edges(src, dst, weight, doc_id) VALUES (?, ?, 1.0, ?)",
                            (v, u, doc_id),
                        )
                        total_edges += 2
        return {"ok": True, "doc_id": doc_id, "nodes_linked": total_nodes, "edges_added": total_edges}

    @staticmethod
    def _delete_doc_locked(conn: sqlite3.Connection, doc_id: str) -> None:
        conn.execute("DELETE FROM graph_edges WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM graph_node_passages WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM graph_passages WHERE doc_id = ?", (doc_id,))

    def delete_document(self, doc_id: str) -> None:
        with self._lock, self._connect() as conn:
            self._delete_doc_locked(conn, doc_id)

    def search_multihop(self, query: str, top_k: int = 4, alpha: float = 0.85, iterations: int = 18) -> list[dict[str, Any]]:
        """Run Personalized PageRank (PPR) from query seed entities to retrieve direct AND multi-hop connected passages."""
        q_ents = extract_entities(query, max_entities=12)
        if not q_ents:
            return []

        with self._lock, self._connect() as conn:
            all_nodes = conn.execute("SELECT id, name FROM graph_nodes").fetchall()
            if not all_nodes:
                return []
            node_name_by_id = {int(r["id"]): str(r["name"]) for r in all_nodes}

            # Match query entities to graph seed nodes (exact + substring)
            seeds: dict[int, float] = {}
            q_norm = normalize_text(query)
            for nid, name in node_name_by_id.items():
                if name in q_ents or (len(name) >= 4 and name in q_norm):
                    # Prefer multi-word specific entities higher than generic single words
                    seeds[nid] = 2.0 if " " in name else 1.0
            if not seeds:
                return []

            seed_sum = sum(seeds.values())
            personal = {nid: w / seed_sum for nid, w in seeds.items()}

            # Load adjacency list
            adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for r in conn.execute("SELECT src, dst, SUM(weight) AS w FROM graph_edges GROUP BY src, dst").fetchall():
                adj[int(r["src"])].append((int(r["dst"]), float(r["w"])))

            # Power iteration for Personalized PageRank
            pr: dict[int, float] = dict(personal)
            for _ in range(iterations):
                nxt: dict[int, float] = {nid: (1.0 - alpha) * w for nid, w in personal.items()}
                for u, score_u in pr.items():
                    nbrs = adj.get(u)
                    if not nbrs:
                        for sn, sw in personal.items():
                            nxt[sn] = nxt.get(sn, 0.0) + alpha * score_u * sw
                        continue
                    out_sum = sum(w for _, w in nbrs)
                    for v, w in nbrs:
                        nxt[v] = nxt.get(v, 0.0) + alpha * score_u * (w / out_sum)
                pr = nxt

            # Aggregate PPR node scores onto connected passages
            passage_scores: dict[int, float] = defaultdict(float)
            passage_bridges: dict[int, list[str]] = defaultdict(list)
            for r in conn.execute("SELECT node_id, passage_id FROM graph_node_passages").fetchall():
                nid, pid = int(r["node_id"]), int(r["passage_id"])
                sc = pr.get(nid, 0.0)
                if sc > 0.005:
                    passage_scores[pid] += sc
                    if len(passage_bridges[pid]) < 4:
                        passage_bridges[pid].append(node_name_by_id.get(nid, ""))

            if not passage_scores:
                return []

            ranked_pids = sorted(passage_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            hits: list[dict[str, Any]] = []
            for pid, psc in ranked_pids:
                prow = conn.execute("SELECT filename, chunk_idx, text FROM graph_passages WHERE id = ?", (pid,)).fetchone()
                if prow:
                    hits.append({
                        "filename": str(prow["filename"]),
                        "chunk_idx": int(prow["chunk_idx"]),
                        "score": round(min(1.0, psc * 1.6), 3),
                        "text": str(prow["text"]),
                        "backend": "hipporag2_ppr_graph",
                        "bridge_entities": passage_bridges.get(pid, []),
                    })
            return hits

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            nodes = int(conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0])
            edges = int(conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0])
            passages = int(conn.execute("SELECT COUNT(*) FROM graph_passages").fetchone()[0])
        return {"nodes": nodes, "edges": edges, "passages": passages, "algorithm": "HippoRAG-2 Personalized PageRank"}
