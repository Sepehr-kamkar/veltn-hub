"""Veltn Core v19.0.0 — Unit tests for Persistent SQLite Binary Float32 + FTS5 Vector DB, Legacy Migration, Qdrant REST & Neural Embeddings."""

from __future__ import annotations

import http.server
import json
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path

from core.veltn_engine import HybridSemanticRanker
from core.veltn_knowledge import VeltnKnowledgeBase, export_training_dataset
from core.veltn_native import VeltnNativeCore


class _MockVectorServerHandler(http.server.BaseHTTPRequestHandler):
    store: dict[str, list[dict]] = {}

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.startswith("/collections/"):
            col = self.path.split("/collections/")[1].split("/")[0]
            if col in self.store:
                self._send(200, {"result": {"points_count": len(self.store[col])}})
            else:
                self._send(404, {"status": {"error": "Not found"}})
            return
        self._send(404, {})

    def do_PUT(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if "/points" in self.path:
            col = self.path.split("/collections/")[1].split("/")[0]
            self.store.setdefault(col, []).extend(body.get("points", []))
            self._send(200, {"status": "ok"})
            return
        if self.path.startswith("/collections/"):
            col = self.path.split("/collections/")[1].split("/")[0]
            self.store.setdefault(col, [])
            self._send(200, {"result": True})
            return
        self._send(404, {})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path.endswith("/v1/embeddings"):
            txt = str(body.get("input", ""))
            # Deterministic 8-dim mock neural embedding
            vec = [float((ord(c) % 13) + 1) for c in (txt[:8].ljust(8, "a"))]
            self._send(200, {"data": [{"embedding": vec}]})
            return
        if "/points/search" in self.path:
            col = self.path.split("/collections/")[1].split("/")[0]
            pts = self.store.get(col, [])
            res = [{"id": p["id"], "score": 0.91, "payload": p["payload"]} for p in pts[: int(body.get("limit", 4))]]
            self._send(200, {"result": res})
            return
        if "/points/delete" in self.path:
            col = self.path.split("/collections/")[1].split("/")[0]
            target = body.get("filter", {}).get("must", [{}])[0].get("match", {}).get("value")
            self.store[col] = [p for p in self.store.get(col, []) if p.get("payload", {}).get("doc_id") != target]
            self._send(200, {"status": "ok"})
            return
        self._send(404, {})


class TestVeltnVectorDBv19(unittest.TestCase):
    def test_sqlite_binary_float32_fts5_and_persistence(self) -> None:
        native = VeltnNativeCore()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            kb = VeltnKnowledgeBase(d, HybridSemanticRanker._cached_embed)
            r1 = kb.ingest_bytes("veltn_guide.md", "Veltn uses SQLite Binary Float32 Vector DB with FTS5 and AVX2 SIMD. معماری وکتور دیتابیس ولن بسیار سریع است.".encode("utf-8"))
            self.assertTrue(r1["ok"])
            self.assertTrue((d / "veltn_vectors.db").is_file())

            # Re-open from disk to prove persistence
            kb2 = VeltnKnowledgeBase(d, HybridSemanticRanker._cached_embed)
            status = kb2.get_status()
            self.assertEqual(status["total_documents"], 1)
            self.assertGreaterEqual(status["total_vectors"], 1)
            self.assertGreater(status["db_bytes"], 0)
            self.assertTrue(status["fts5_enabled"])

            hits = kb2.search("معماری وکتور دیتابیس ولن", native, top_k=3)
            self.assertTrue(hits)
            self.assertEqual(hits[0]["filename"], "veltn_guide.md")
            self.assertIn("sqlite_simd", hits[0]["backend"])

            ds = export_training_dataset(kb2, skill_registry=None)
            self.assertTrue(ds["ok"])
            self.assertGreaterEqual(ds["sample_count"], 1)

    def test_legacy_json_migration(self) -> None:
        native = VeltnNativeCore()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            vec = list(HybridSemanticRanker._cached_embed("Legacy migrated Veltn document about quantum routing."))
            legacy = {
                "docs": {
                    "doc_legacy1": {
                        "id": "doc_legacy1",
                        "filename": "old_notes.txt",
                        "chars": 54,
                        "chunk_count": 1,
                        "added_at": 1700000000.0,
                        "chunks": [{"idx": 0, "text": "Legacy migrated Veltn document about quantum routing.", "vec": vec}],
                    }
                }
            }
            (d / "veltn_knowledge_index.json").write_text(json.dumps(legacy), encoding="utf-8")
            kb = VeltnKnowledgeBase(d, HybridSemanticRanker._cached_embed)
            self.assertFalse((d / "veltn_knowledge_index.json").exists())
            self.assertTrue((d / "veltn_knowledge_index.json.migrated").is_file())
            self.assertEqual(kb.list_documents()["total_documents"], 1)
            hits = kb.search("quantum routing", native, top_k=2)
            self.assertTrue(hits and hits[0]["filename"] == "old_notes.txt")

    def test_qdrant_rest_and_neural_embedding_api(self) -> None:
        native = VeltnNativeCore()
        _MockVectorServerHandler.store = {}
        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockVectorServerHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                kb = VeltnKnowledgeBase(Path(td), HybridSemanticRanker._cached_embed)
                kb.update_config({
                    "backend": "qdrant",
                    "qdrant_url": f"http://127.0.0.1:{port}",
                    "qdrant_collection": "veltn_test_col",
                    "embedding_mode": "openai_compat",
                    "embedding_url": f"http://127.0.0.1:{port}/v1/embeddings",
                    "embedding_model": "bge-m3",
                })
                chk = kb.test_connections()
                self.assertTrue(chk["ok"])
                self.assertEqual(chk["embedding"]["dim"], 8)

                up = kb.ingest_bytes("qdrant_doc.txt", b"Qdrant HNSW vector search test content for Veltn v19.")
                self.assertTrue(up["ok"])
                self.assertTrue(up["qdrant_synced"])
                self.assertEqual(up["vector_dim"], 8)

                hits = kb.search("Qdrant HNSW", native, top_k=2)
                self.assertTrue(hits)
                self.assertEqual(hits[0]["backend"], "qdrant_hnsw")
                self.assertEqual(hits[0]["filename"], "qdrant_doc.txt")

                dl = kb.delete_document(up["doc_id"])
                self.assertTrue(dl["ok"])
                self.assertEqual(len(_MockVectorServerHandler.store["veltn_test_col"]), 0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
