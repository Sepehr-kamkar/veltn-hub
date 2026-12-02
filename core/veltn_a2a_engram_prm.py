"""Veltn Core v1.1.3 — A2A (Agent2Agent Protocol), Engram O(1) Conditional N-Gram Memory & ThinkPRM Process Reward Verifier."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
from core.veltn_downloader import http_request
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from core.veltn_polyglot import VeltnPolyglotEngine
from core.veltn_vectordb import normalize_text
from core.version import VERSION


# =============================================================================
# 1. A2A (Agent2Agent) Open Protocol — /.well-known/agent.json + JSON-RPC 2.0
# =============================================================================
class VeltnA2AProtocol:
    """Implements the Agent2Agent (A2A) interoperability standard: Agent Card + Task Lifecycle + Remote Delegation."""

    def __init__(self, base_url: str = "http://127.0.0.1:8787") -> None:
        self.base_url = base_url.rstrip("/")
        self._tasks: dict[str, dict[str, Any]] = {}

    def get_agent_card(self, host_url: Optional[str] = None) -> dict[str, Any]:
        url = (host_url or self.base_url).rstrip("/")
        return {
            "name": "Veltn Sovereign AI",
            "description": "Local-first hybrid multi-agent AI platform with 24-language coding sandbox, HippoRAG-2 Knowledge Graph, MCP Hub, Quantum/PQC engine, and Safe QLoRA Trainer.",
            "url": f"{url}/a2a",
            "version": VERSION,
            "protocolVersion": "1.0",
            "capabilities": {
                "streaming": True,
                "pushNotifications": False,
                "stateTransitionHistory": True,
                "mcpInteroperable": True,
            },
            "defaultInputModes": ["text/plain", "application/json"],
            "defaultOutputModes": ["text/plain", "application/json"],
            "skills": [
                {"id": "polyglot_coding", "name": "24-Language Polyglot Coding & Sandbox Verification", "tags": ["code", "python", "rust", "js", "sql", "c++"]},
                {"id": "multihop_rag", "name": "HippoRAG-2 Knowledge Graph & Vector DB Retrieval", "tags": ["rag", "graph", "vectordb", "pdf", "xlsx"]},
                {"id": "multi_agent_warroom", "name": "Multi-Agent War Room Consensus", "tags": ["agents", "debate", "review", "consensus"]},
                {"id": "omnimodal_studio", "name": "Image/Video Generation, OCR & Any-Format Parser", "tags": ["image", "video", "ocr", "zip", "sqlite"]},
                {"id": "hybrid_quantum", "name": "OpenQASM 3.0 Statevector & Post-Quantum Vault", "tags": ["quantum", "qasm", "pqc"]},
            ],
        }

    def handle_jsonrpc(self, payload: dict[str, Any], executor_fn: Optional[Callable[[str], str]] = None) -> dict[str, Any]:
        req_id = payload.get("id", 1)
        method = str(payload.get("method", "")).strip()
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

        if method == "tasks/send":
            task_id = str(params.get("id") or f"a2a_{uuid.uuid4().hex[:10]}")
            msg_obj = params.get("message") or {}
            parts = msg_obj.get("parts") or []
            user_text = " ".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
            if not user_text:
                user_text = str(params.get("input", "")).strip()
            task = {
                "id": task_id,
                "status": {"state": "working", "timestamp": time.time()},
                "input": user_text,
                "artifacts": [],
            }
            self._tasks[task_id] = task
            try:
                answer = executor_fn(user_text) if executor_fn is not None else f"Veltn A2A received task: {user_text}"
                task["status"] = {"state": "completed", "timestamp": time.time()}
                task["artifacts"] = [{"name": "response", "parts": [{"type": "text", "text": answer}]}]
            except Exception as exc:
                task["status"] = {"state": "failed", "error": str(exc), "timestamp": time.time()}
            return {"jsonrpc": "2.0", "id": req_id, "result": task}

        if method == "tasks/get":
            tid = str(params.get("id", ""))
            task = self._tasks.get(tid)
            if not task:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": f"Task not found: {tid}"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": task}

        if method == "tasks/cancel":
            tid = str(params.get("id", ""))
            task = self._tasks.get(tid)
            if not task:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": f"Task not found: {tid}"}}
            task["status"] = {"state": "canceled", "timestamp": time.time()}
            return {"jsonrpc": "2.0", "id": req_id, "result": task}

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unsupported A2A method: {method}"}}

    @staticmethod
    def discover_remote_agent(base_url: str, timeout: float = 8.0) -> dict[str, Any]:
        url = base_url.rstrip("/") + "/.well-known/agent.json"
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": f"Veltn-A2A/{VERSION}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    @staticmethod
    def delegate_task(endpoint_url: str, text: str, timeout: float = 20.0) -> dict[str, Any]:
        rpc = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4().hex[:8]),
            "method": "tasks/send",
            "params": {
                "id": f"del_{uuid.uuid4().hex[:8]}",
                "message": {"role": "user", "parts": [{"type": "text", "text": text}]},
            },
        }
        req = urllib.request.Request(
            endpoint_url,
            data=json.dumps(rpc).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))


# =============================================================================
# 2. Engram O(1) Conditional N-Gram Memory (Inspired by DeepSeek Engram, ACL 2026)
# =============================================================================
class VeltnEngramLookup:
    """O(1) hashed N-gram conditional memory table offloading frequent factual/idiom lookups from GPU compute."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.data_dir / "veltn_engram_table.json"
        self._table: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if self.store_path.is_file():
            try:
                d = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        tmp = self.store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._table, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.store_path)

    @staticmethod
    def _extract_ngrams(text: str) -> list[str]:
        toks = [t for t in re.findall(r"[\w]+", normalize_text(text)) if len(t) >= 2]
        ngrams: list[str] = []
        for n in (3, 2):
            for i in range(len(toks) - n + 1):
                ngrams.append(" ".join(toks[i : i + n]))
        if len(toks) == 1:
            ngrams.append(toks[0])
        return ngrams[:24]

    @staticmethod
    def _hash_ngram(ng: str) -> str:
        return hashlib.blake2b(ng.encode("utf-8"), digest_size=8).hexdigest()

    def learn_engram(self, trigger_phrase: str, fact_value: str, confidence: float = 0.9) -> dict[str, Any]:
        ngrams = self._extract_ngrams(trigger_phrase)
        val = (fact_value or "").strip()[:600]
        if not ngrams or not val:
            return {"ok": False, "stored": 0}
        now = time.time()
        stored = 0
        for ng in ngrams[:6]:
            key = self._hash_ngram(ng)
            self._table[key] = {
                "ngram": ng,
                "value": val,
                "confidence": round(max(0.0, min(1.0, float(confidence))), 3),
                "hits": 0,
                "updated_at": now,
            }
            stored += 1
        # Keep table compact (<= 4000 slots)
        if len(self._table) > 4000:
            oldest = sorted(self._table.items(), key=lambda kv: kv[1].get("updated_at", 0.0))[: len(self._table) - 4000]
            for k, _ in oldest:
                del self._table[k]
        self._save()
        return {"ok": True, "stored": stored, "total_engrams": len(self._table)}

    def lookup_o1(self, query: str, max_hits: int = 3) -> list[dict[str, Any]]:
        """O(1) hash lookup across query 3-grams and 2-grams with zero vector/GPU math."""
        t0 = time.perf_counter()
        ngrams = self._extract_ngrams(query)
        found: list[dict[str, Any]] = []
        seen_vals: set[str] = set()
        for ng in ngrams:
            entry = self._table.get(self._hash_ngram(ng))
            if entry and entry["value"] not in seen_vals:
                seen_vals.add(entry["value"])
                entry["hits"] = int(entry.get("hits", 0)) + 1
                found.append({
                    "ngram": entry["ngram"],
                    "value": entry["value"],
                    "confidence": entry["confidence"],
                    "lookup_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                })
                if len(found) >= max_hits:
                    break
        return found

    def stats(self) -> dict[str, Any]:
        return {"total_engrams": len(self._table), "complexity": "O(1) blake2b hash lookup"}


# =============================================================================
# 3. Process Reward Verifier (Inspired by ThinkPRM / Multi-Verifier Test-Time Compute)
# =============================================================================
class VeltnProcessRewardVerifier:
    """Scores candidate reasoning/code trajectories step-by-step so small local models rival much larger models."""

    _PLACEHOLDER_RE = re.compile(r"(\[لینک\]|\[insert\s|TODO:|FIXME:|TBD\b|\.\.\.\s*#)", re.IGNORECASE)

    def __init__(self, polyglot: Optional[VeltnPolyglotEngine] = None) -> None:
        self.polyglot = polyglot or VeltnPolyglotEngine(timeout_sec=3.0)

    def score_candidate(self, query: str, candidate: str) -> dict[str, Any]:
        txt = (candidate or "").strip()
        if not txt:
            return {"total_score": 0.0, "steps": {"non_empty": 0.0}, "code_verified": False}

        # Step 1: Query alignment (token overlap)
        q_toks = set(re.findall(r"[\w]{3,}", normalize_text(query)))
        c_toks = set(re.findall(r"[\w]{3,}", normalize_text(txt)))
        alignment = len(q_toks & c_toks) / max(1, len(q_toks))

        # Step 2: Hygiene / anti-placeholder check
        placeholders = len(self._PLACEHOLDER_RE.findall(txt))
        hygiene = max(0.0, 1.0 - 0.35 * placeholders)

        # Step 3: Structural completeness
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        structure = min(1.0, 0.4 + 0.12 * len(lines)) if len(txt) >= 24 else 0.25

        # Step 4: Executable Code Sandbox Process Reward (highest signal for coding tasks!)
        blocks = self.polyglot.verify_all_blocks(txt)
        code_score = 0.75  # neutral when no code blocks
        code_verified = True
        if blocks:
            passed = sum(1 for b in blocks if b.get("ok"))
            code_score = passed / len(blocks)
            code_verified = passed == len(blocks)

        total = round(0.20 * alignment + 0.25 * hygiene + 0.15 * structure + 0.40 * code_score, 4)
        return {
            "total_score": total,
            "code_verified": code_verified,
            "code_blocks_checked": len(blocks),
            "steps": {
                "alignment": round(alignment, 3),
                "hygiene": round(hygiene, 3),
                "structure": round(structure, 3),
                "code_sandbox": round(code_score, 3),
            },
        }

    def select_best_candidate(self, query: str, candidates: list[str]) -> dict[str, Any]:
        if not candidates:
            return {"ok": False, "best_index": -1, "best_text": "", "evaluations": []}
        evals = []
        for idx, cand in enumerate(candidates):
            sc = self.score_candidate(query, cand)
            sc["index"] = idx
            evals.append(sc)
        evals.sort(key=lambda x: x["total_score"], reverse=True)
        best = evals[0]
        return {
            "ok": True,
            "best_index": best["index"],
            "best_score": best["total_score"],
            "best_text": candidates[best["index"]],
            "code_verified": best["code_verified"],
            "evaluations": evals,
        }
