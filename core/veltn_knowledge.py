"""Veltn Core v1.1.0 — Persistent Vector DB Knowledge Base (SQLite Float32+FTS5+SIMD / Qdrant) & Dataset Builder (/core/veltn_knowledge.py)."""

from __future__ import annotations

import array
import base64
import hashlib
import io
import json
import os
import re
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Optional

from core.veltn_hipporag import VeltnHippoGraphRAG
from core.veltn_vectordb import QdrantRestVectorStore, SQLiteVectorStore, VeltnEmbedder, normalize_text


def _normalize(text: str) -> str:
    return normalize_text(text)


def extract_document_text(filename: str, raw_bytes: bytes) -> str:
    """Extract clean text from TXT, MD, CSV, JSON, Code, HTML, DOCX, XLSX, PPTX (zero-dep XML), and PDF."""
    ext = Path(filename).suffix.lower()
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                xml_data = zf.read("word/document.xml")
            root = ET.fromstring(xml_data)
            texts = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
            return " ".join(texts).strip()
        except Exception:
            return ""
    if ext == ".xlsx":
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                shared: list[str] = []
                if "xl/sharedStrings.xml" in zf.namelist():
                    sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                    for si in sroot.iter():
                        if si.tag.endswith("}si"):
                            parts = [t.text for t in si.iter() if t.tag.endswith("}t") and t.text]
                            shared.append("".join(parts))
                rows_out: list[str] = []
                for name in sorted(zf.namelist()):
                    if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                        wroot = ET.fromstring(zf.read(name))
                        for row in wroot.iter():
                            if row.tag.endswith("}row"):
                                vals: list[str] = []
                                for cell in row:
                                    if not cell.tag.endswith("}c"):
                                        continue
                                    ctype = cell.attrib.get("t", "")
                                    v_el = next((c for c in cell if c.tag.endswith("}v")), None)
                                    if v_el is not None and v_el.text is not None:
                                        if ctype == "s" and v_el.text.isdigit() and int(v_el.text) < len(shared):
                                            vals.append(shared[int(v_el.text)])
                                        else:
                                            vals.append(v_el.text)
                                if vals:
                                    rows_out.append(" | ".join(vals))
                return "\n".join(rows_out).strip()
        except Exception:
            return ""
    if ext == ".pptx":
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                slides_out: list[str] = []
                for name in sorted(zf.namelist()):
                    if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                        sroot = ET.fromstring(zf.read(name))
                        texts = [el.text for el in sroot.iter() if el.tag.endswith("}t") and el.text]
                        if texts:
                            slides_out.append(" ".join(texts))
                return "\n\n".join(slides_out).strip()
        except Exception:
            return ""
    if ext in (".html", ".htm"):
        import html as _html
        raw_txt = raw_bytes.decode("utf-8", errors="replace")
        raw_txt = re.sub(r"<(script|style|noscript)[^>]*>[\s\S]*?</\1>", " ", raw_txt, flags=re.IGNORECASE)
        raw_txt = re.sub(r"<[^>]+>", " ", raw_txt)
        return re.sub(r"\s+", " ", _html.unescape(raw_txt)).strip()
    if ext == ".pdf":
        try:
            import pypdf  # type: ignore
            reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
            return "\n".join((p.extract_text() or "") for p in reader.pages).strip()
        except Exception:
            decoded = raw_bytes.decode("latin-1", errors="ignore")
            chunks = re.findall(r"\(([^()]{4,200})\)", decoded)
            return " ".join(chunks).strip()
    return raw_bytes.decode("utf-8", errors="replace").strip()


def chunk_text(text: str, chunk_size: int = 650, overlap: int = 100) -> list[str]:
    """Sentence- and paragraph-aware chunker preserving Persian/English sentence boundaries."""
    raw = (text or "").strip()
    if not raw:
        return []
    # Split into paragraphs/sentences cleanly
    units = [u.strip() for u in re.split(r"(?:\n\s*\n|(?<=[.!?؟؛])\s+)", raw) if u.strip()]
    if not units:
        return []
    out: list[str] = []
    cur = ""
    for u in units:
        if len(u) > chunk_size:
            if cur:
                out.append(cur.strip())
                cur = ""
            # Split overly long sentence on whitespace boundaries
            words = u.split()
            buf = ""
            for w in words:
                if len(buf) + len(w) + 1 > chunk_size and buf:
                    out.append(buf.strip())
                    buf = (buf[-overlap:] + " " + w).strip() if overlap > 0 else w
                else:
                    buf = (buf + " " + w).strip() if buf else w
            if buf:
                cur = buf
            continue
        if len(cur) + len(u) + 1 <= chunk_size:
            cur = (cur + " " + u).strip() if cur else u
        else:
            if cur:
                out.append(cur.strip())
            tail = cur[-overlap:].strip() if (overlap > 0 and cur) else ""
            # Trim tail to word boundary
            if " " in tail:
                tail = tail.split(" ", 1)[1]
            cur = (tail + " " + u).strip() if tail else u
    if cur:
        out.append(cur.strip())
    return out


class VeltnKnowledgeBase:
    """Persistent Vector DB Knowledge Base (SQLite Binary Float32 + FTS5 + Veltn-C v1.0.1 SIMD, with optional Qdrant HNSW)."""

    def __init__(self, data_dir: Path, embed_fn: Any) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.legacy_index_path = self.data_dir / "veltn_knowledge_index.json"
        self.config_path = self.data_dir / "veltn_vectordb_config.json"
        self.db_path = self.data_dir / "veltn_vectors.db"
        self._local_embed_fn = embed_fn
        self._config: dict[str, Any] = self._load_config()
        self.embedder = self._build_embedder()
        self.sqlite_store = SQLiteVectorStore(self.db_path)
        self.hippo_graph = VeltnHippoGraphRAG(self.data_dir / 'veltn_hippograph.db')
        self.qdrant_store: Optional[QdrantRestVectorStore] = self._build_qdrant()
        self._migrate_legacy_json()

    def _default_config(self) -> dict[str, Any]:
        return {
            "backend": "sqlite",  # "sqlite" | "qdrant"
            "qdrant_url": "http://127.0.0.1:6333",
            "qdrant_collection": "veltn_knowledge",
            "qdrant_api_key": "",
            "embedding_mode": "local",  # "local" | "openai_compat"
            "embedding_url": "http://127.0.0.1:11434/v1/embeddings",
            "embedding_model": "bge-m3",
            "embedding_api_key": "",
        }

    def _load_config(self) -> dict[str, Any]:
        cfg = self._default_config()
        if self.config_path.is_file():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg.update({k: v for k, v in loaded.items() if k in cfg})
            except Exception:
                pass
        return cfg

    def _save_config(self) -> None:
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._config, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.config_path)

    def _build_embedder(self) -> VeltnEmbedder:
        return VeltnEmbedder(
            local_embed_fn=self._local_embed_fn,
            mode=str(self._config.get("embedding_mode", "local")),
            endpoint_url=str(self._config.get("embedding_url", "")),
            model=str(self._config.get("embedding_model", "bge-m3")),
            api_key=str(self._config.get("embedding_api_key", "")),
        )

    def _build_qdrant(self) -> Optional[QdrantRestVectorStore]:
        if self._config.get("backend") == "qdrant":
            return QdrantRestVectorStore(
                url=str(self._config.get("qdrant_url", "http://127.0.0.1:6333")),
                collection=str(self._config.get("qdrant_collection", "veltn_knowledge")),
                api_key=str(self._config.get("qdrant_api_key", "")),
            )
        return None

    def _migrate_legacy_json(self) -> None:
        """One-time automatic migration from v18 veltn_knowledge_index.json into SQLite Binary Float32 Vector DB."""
        if not self.legacy_index_path.is_file():
            return
        try:
            data = json.loads(self.legacy_index_path.read_text(encoding="utf-8"))
            docs = data.get("docs", {}) if isinstance(data, dict) else {}
            for doc_id, d in docs.items():
                chunks_in = []
                for ch in d.get("chunks", []):
                    vec = array.array("f", (float(x) for x in ch.get("vec", [])))
                    if len(vec) > 0:
                        chunks_in.append((int(ch.get("idx", 0)), str(ch.get("text", "")), vec))
                if chunks_in:
                    self.sqlite_store.upsert_document(
                        doc_id=str(doc_id),
                        filename=str(d.get("filename", "migrated.txt")),
                        chars=int(d.get("chars", 0)),
                        sha256="",
                        chunks=chunks_in,
                        added_at=float(d.get("added_at", time.time())),
                    )
            migrated_bak = self.legacy_index_path.with_suffix(".json.migrated")
            os.replace(self.legacy_index_path, migrated_bak)
        except Exception:
            pass

    def get_public_config(self) -> dict[str, Any]:
        return {
            "backend": self._config.get("backend", "sqlite"),
            "qdrant_url": self._config.get("qdrant_url", "http://127.0.0.1:6333"),
            "qdrant_collection": self._config.get("qdrant_collection", "veltn_knowledge"),
            "qdrant_api_key_set": bool(self._config.get("qdrant_api_key")),
            "embedding_mode": self._config.get("embedding_mode", "local"),
            "embedding_url": self._config.get("embedding_url", "http://127.0.0.1:11434/v1/embeddings"),
            "embedding_model": self._config.get("embedding_model", "bge-m3"),
            "embedding_api_key_set": bool(self._config.get("embedding_api_key")),
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        backend = str(updates.get("backend", self._config["backend"])).strip().lower()
        if backend in ("sqlite", "qdrant"):
            self._config["backend"] = backend
        for key in ("qdrant_url", "qdrant_collection", "embedding_url", "embedding_model"):
            if key in updates and updates[key] is not None:
                self._config[key] = str(updates[key]).strip()
        emb_mode = str(updates.get("embedding_mode", self._config["embedding_mode"])).strip().lower()
        if emb_mode in ("local", "openai_compat"):
            self._config["embedding_mode"] = emb_mode
        if updates.get("qdrant_api_key"):
            self._config["qdrant_api_key"] = str(updates["qdrant_api_key"]).strip()
        if updates.get("embedding_api_key"):
            self._config["embedding_api_key"] = str(updates["embedding_api_key"]).strip()
        self._save_config()
        self.embedder = self._build_embedder()
        self.qdrant_store = self._build_qdrant()
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        st = self.sqlite_store.stats()
        st["active_backend"] = self._config.get("backend", "sqlite")
        st["embedding_mode"] = self._config.get("embedding_mode", "local")
        st["embedding_model"] = self._config.get("embedding_model", "bge-m3")
        st["hipporag_graph"] = self.hippo_graph.stats()
        st["config"] = self.get_public_config()
        return st

    def test_connections(self) -> dict[str, Any]:
        emb = self.embedder.test_remote()
        qdrant = None
        if self._config.get("backend") == "qdrant":
            q = self.qdrant_store or QdrantRestVectorStore(
                url=str(self._config.get("qdrant_url", "http://127.0.0.1:6333")),
                collection=str(self._config.get("qdrant_collection", "veltn_knowledge")),
                api_key=str(self._config.get("qdrant_api_key", "")),
            )
            qdrant = q.health_check()
        return {
            "ok": bool(emb.get("ok")) and (qdrant is None or bool(qdrant.get("ok"))),
            "sqlite": self.sqlite_store.stats(),
            "embedding": emb,
            "qdrant": qdrant,
        }

    def ingest_bytes(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        safe_name = Path(filename or "document.txt").name
        text = extract_document_text(safe_name, raw_bytes)
        if not text:
            return {"ok": False, "error": f"Could not extract readable text from {safe_name}."}
        chunks = chunk_text(text)
        if not chunks:
            return {"ok": False, "error": "Document contained no indexable text."}
        doc_id = f"doc_{uuid.uuid4().hex[:8]}"
        sha = hashlib.sha256(raw_bytes).hexdigest()
        entries: list[tuple[int, str, array.array]] = []
        for idx, ch in enumerate(chunks[:2000]):
            vec = self.embedder.embed(ch)
            entries.append((idx, ch, vec))

        res = self.sqlite_store.upsert_document(doc_id, safe_name, len(text), sha, entries)
        self.hippo_graph.index_document_chunks(doc_id, safe_name, [(idx, ch) for idx, ch, _ in entries])
        qdrant_synced = False
        if self.qdrant_store is not None:
            try:
                qdrant_synced = self.qdrant_store.upsert_document(doc_id, safe_name, entries)
            except Exception:
                qdrant_synced = False
        res["backend"] = self._config.get("backend", "sqlite")
        res["qdrant_synced"] = qdrant_synced
        res["vector_dim"] = len(entries[0][2]) if entries else 0
        return res

    def ingest_base64(self, filename: str, content_base64: str) -> dict[str, Any]:
        try:
            raw = base64.b64decode(content_base64)
        except Exception as exc:
            return {"ok": False, "error": f"Invalid base64 file data: {exc}"}
        if len(raw) > 24 * 1024 * 1024:
            return {"ok": False, "error": "File exceeds 24 MiB limit."}
        return self.ingest_bytes(filename, raw)

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        res = self.sqlite_store.delete_document(doc_id)
        self.hippo_graph.delete_document(doc_id)
        if self.qdrant_store is not None:
            self.qdrant_store.delete_document(doc_id)
        return res

    def list_documents(self) -> dict[str, Any]:
        out = self.sqlite_store.list_documents()
        out["vectordb"] = self.get_status()
        return out

    @staticmethod
    def rerank_hits(query: str, hits: list[dict[str, Any]], top_k: int = 4) -> list[dict[str, Any]]:
        """2-stage Hybrid Reranker: Dense/FTS score + exact phrase boost + token coverage + dedup."""
        if not hits:
            return []
        q_norm = _normalize(query).strip()
        q_toks = [t for t in re.findall(r"[\w]+", q_norm) if len(t) >= 2]
        seen_keys: set[str] = set()
        reranked: list[dict[str, Any]] = []
        for rank, h in enumerate(hits):
            txt_norm = _normalize(h.get("text", ""))
            dedup_key = f"{h.get('filename')}:{txt_norm[:80]}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            base_score = float(h.get("score", 0.0))
            phrase_boost = 0.22 if (len(q_norm) >= 4 and q_norm in txt_norm) else 0.0
            cov = (sum(1 for t in q_toks if t in txt_norm) / max(1, len(q_toks))) if q_toks else 0.0
            rrf = 1.0 / (60.0 + rank + 1.0)
            final_score = round(base_score + phrase_boost + 0.15 * cov + 4.0 * rrf, 3)
            item = dict(h)
            item["score"] = final_score
            item["reranked"] = True
            reranked.append(item)
        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked[:top_k]

    def search(self, query: str, native_core: Any, top_k: int = 4) -> list[dict[str, Any]]:
        if not (query or "").strip():
            return []
        q_buf = self.embedder.embed(query)
        cand_k = max(top_k * 3, 8)
        raw_hits: list[dict[str, Any]] = []
        if self.qdrant_store is not None:
            try:
                raw_hits = self.qdrant_store.search(q_buf, top_k=cand_k)
            except Exception:
                raw_hits = []
        if not raw_hits:
            raw_hits = self.sqlite_store.search(query, q_buf, native_core, top_k=cand_k)
        graph_hits = self.hippo_graph.search_multihop(query, top_k=max(top_k, 4))
        return self.rerank_hits(query, raw_hits + graph_hits, top_k=top_k)

    def build_rag_context(self, hits: list[dict[str, Any]]) -> str:
        if not hits:
            return ""
        lines = ["LOCAL KNOWLEDGE BASE EXCERPTS (cite the exact filename when answering from these user documents):"]
        for h in hits:
            lines.append(f"- [{h['filename']} #{h['chunk_idx'] + 1}]: {h['text']}")
        return "\n".join(lines)


def export_training_dataset(
    knowledge_kb: VeltnKnowledgeBase,
    skill_registry: Any,
    memory_engine: Any = None,
    out_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Export Skills, Knowledge Docs, and Verified Memories into standard ChatML JSONL for LoRA / Unsloth / Colab fine-tuning."""
    records: list[dict[str, Any]] = []

    if skill_registry is not None:
        grouped = skill_registry.list_grouped()
        for sk in grouped.get("user_skills", []) + grouped.get("ai_skills", []):
            records.append({
                "messages": [
                    {"role": "system", "content": f"You are Veltn. Apply skill: {sk['name']}."},
                    {"role": "user", "content": f"Explain and apply the {sk['name']} workflow ({sk.get('description', '')})."},
                    {"role": "assistant", "content": sk["instructions"]},
                ]
            })

    for ch in knowledge_kb.sqlite_store.iter_all_chunks(max_per_doc=50):
        records.append({
            "messages": [
                {"role": "system", "content": "You are Veltn, answering accurately from the user's private knowledge base."},
                {"role": "user", "content": f"Summarize key knowledge from {ch['filename']} (section {ch['idx'] + 1})."},
                {"role": "assistant", "content": ch["text"]},
            ]
        })

    if memory_engine is not None and hasattr(memory_engine, "list_recent"):
        try:
            for m in memory_engine.list_recent(limit=60):
                title = str(getattr(m, "title", "") or "").strip()
                content = str(getattr(m, "content", "") or "").strip()
                if title and len(content) >= 40:
                    records.append({
                        "messages": [
                            {"role": "system", "content": "You are Veltn."},
                            {"role": "user", "content": title},
                            {"role": "assistant", "content": content[:1500]},
                        ]
                    })
        except Exception:
            pass

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else "")
    saved_to = ""
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(jsonl_text, encoding="utf-8")
        saved_to = str(out_path)
    return {
        "ok": True,
        "sample_count": len(records),
        "filename": "veltn_dataset.jsonl",
        "saved_path": saved_to,
        "jsonl": jsonl_text,
    }
