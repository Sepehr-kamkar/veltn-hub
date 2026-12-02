"""Veltn Core v1.1.3 — Unified Cognitive Fusion Engine (Merges Local + Online + RAG/HippoRAG + Chronicle/Engram + Live Web + ThinkPRM + Standalone Fallback)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional


class VeltnCognitiveFusion:
    """
    Turns Veltn from a single-model wrapper into an autonomous unified AI system:
      1. Gathers & merges all internal intelligence (Engram O(1), Chronicle 3-Tier, Vector DB + HippoRAG-2, Skills, Live Web).
      2. Merges multiple active backends (Local GGUF + Online Zero-Download + Saved AI Pool) and selects/synthesizes the best verified answer via ThinkPRM.
      3. Works autonomously even without an external LLM when Vector DB, Engram, Chronicle, or Live Web already holds the answer.
    """

    SOVEREIGN_IDENTITY = (
        "You are Veltn, a unified sovereign AI platform running locally on the user's machine with real built-in self-upgrade, "
        "native C SIMD binary compilation, persistent memory, Knowledge Graph, and live web research. "
        "Answer naturally and concisely in the user's language with a warm, human tone. "
        "Never claim you are a text-only assistant without local tools, and NEVER write programming code unless the user explicitly asks for code."
    )

    def __init__(self, veltn_engine: Any) -> None:
        self.v = veltn_engine

    def build_unified_context(
        self,
        prompt: str,
        workspace_id: str = "default",
        web_results: Optional[list[dict[str, Any]]] = None,
        extra_context: str = "",
        intent: str = "",
    ) -> dict[str, Any]:
        """Fuse all 6 Veltn memory & knowledge subsystems into one structured cognitive context."""
        blocks: list[str] = [self.SOVEREIGN_IDENTITY]
        layers_used: list[str] = []

        # 1. Engram O(1) Conditional Memory
        engram_hits = self.v.engram.lookup_o1(prompt, max_hits=3)
        if engram_hits:
            blocks.append("ENGRAM O(1) MEMORY:\n" + "\n".join(f"- [{h['ngram']}]: {h['value']}" for h in engram_hits))
            layers_used.append("engram_o1")

        # 2. Chronicle 3-Tier Progressive Session Memory
        prog = self.v.chronicle.build_progressive_context(prompt, self.v.native, workspace_id=workspace_id)
        if prog.get("context"):
            blocks.append(prog["context"])
            layers_used.append("chronicle_3tier")

        # 3. Vector DB + HippoRAG-2 Multi-Hop Knowledge Graph
        kb_hits = self.v.knowledge.search(prompt, self.v.native, top_k=4)
        if kb_hits:
            blocks.append(self.v.knowledge.build_rag_context(kb_hits))
            layers_used.append("vectordb_hipporag2")

        # 4. Neuro-DNA Sparse Hyperdimensional Recall
        dna_hits = self.v.neuro_dna.recall_sparse(prompt, top_k=2)
        if dna_hits:
            blocks.append("NEURO-DNA ASSOCIATIVE MEMORY:\n" + "\n".join(f"- [{h['layer']}]: {h['text'][:240]}" for h in dna_hits))
            layers_used.append("neuro_dna")

        # 5. Active Skills (AI + User)
        if intent and intent != "coding":
            blocks.append("RESPONSE FORMAT RULE: Answer in clear natural language (short paragraphs, bullets, or a table). Do NOT output Python or any programming code.")
        matched_skills = self.v.skills.match_skills(prompt, max_skills=3, intent=intent)
        if matched_skills:
            blocks.append(self.v.skills.build_skill_context(matched_skills))
            layers_used.append("skills")

        # 6. Live Web Search & Scanned Website Content
        if web_results:
            web_lines = []
            for w in web_results:
                body_txt = (w.get("page_excerpt") or w.get("snippet") or "")[:4500]
                web_lines.append(f"### [{w.get('title') or w.get('domain')}]({w['url']})\n{body_txt}")
            blocks.append(
                "LIVE WEB RESEARCH & SCANNED WEBSITE CONTENT (ALREADY FETCHED LIVE FROM THE INTERNET FOR YOU RIGHT NOW):\n"
                "CRITICAL: You HAVE live internet access via Veltn's built-in web engine and the exact webpage content is provided below. "
                "NEVER claim you cannot browse the web, access URLs, or scan websites. "
                "Read, analyze, and summarize the fetched content accurately in the user's language and cite exact clickable Markdown links.\n\n"
                + "\n\n".join(web_lines)
            )
            layers_used.append("live_web")

        if extra_context:
            blocks.append(extra_context)

        return {
            "system_context": "\n\n".join(blocks),
            "layers_used": layers_used,
            "kb_hits": kb_hits,
            "engram_hits": engram_hits,
            "dna_hits": dna_hits,
        }

    def merge_candidates(
        self,
        prompt: str,
        generators: list[tuple[str, Callable[[], str]]],
    ) -> dict[str, Any]:
        """Run available reasoning engines in parallel and select/merge the highest ThinkPRM-verified response."""
        candidates: list[tuple[str, str]] = []
        if len(generators) == 1:
            name, fn = generators[0]
            try:
                out = (fn() or "").strip()
                if out:
                    candidates.append((name, out))
            except Exception:
                pass
        elif len(generators) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(generators))) as ex:
                futs = [(name, ex.submit(fn)) for name, fn in generators]
                for name, fut in futs:
                    try:
                        out = (fut.result(timeout=40.0) or "").strip()
                        if out:
                            candidates.append((name, out))
                    except Exception:
                        pass

        if not candidates:
            return {"ok": False, "text": "", "merged_count": 0}

        if len(candidates) == 1:
            return {"ok": True, "text": candidates[0][1], "merged_count": 1, "winner": candidates[0][0], "prm_score": 1.0}

        texts = [c[1] for c in candidates]
        best = self.v.prm.select_best_candidate(prompt, texts)
        win_idx = max(0, int(best.get("best_index", 0)))
        return {
            "ok": True,
            "text": candidates[win_idx][1],
            "merged_count": len(candidates),
            "winner": candidates[win_idx][0],
            "prm_score": best.get("best_score", 0.0),
        }

    def standalone_native_answer(self, prompt: str, fused: dict[str, Any], web_results: Optional[list[dict[str, Any]]] = None) -> str:
        """Autonomous Veltn synthesis when no external LLM or local GGUF is active — answers directly from RAG, Engram, DNA, or Live Web."""
        parts: list[str] = []
        kb_hits = fused.get("kb_hits") or []
        eng_hits = fused.get("engram_hits") or []
        if kb_hits:
            parts.append("From your Veltn Knowledge Base & HippoRAG-2 Graph:\n" + "\n".join(f"- **{h['filename']}**: {h['text'][:350]}" for h in kb_hits[:3]))
        if eng_hits:
            parts.append("From Veltn Engram Memory:\n" + "\n".join(f"- {h['value'][:300]}" for h in eng_hits[:2]))
        if web_results:
            parts.append("From Veltn Live Web Research:\n" + "\n".join(f"- [{w.get('title') or w.get('domain')}]({w['url']}): {(w.get('page_excerpt') or w.get('snippet') or '')[:260]}" for w in web_results[:4]))

        dna_hits = fused.get("dna_hits") or []
        if (not parts) and dna_hits:
            parts.append("From Veltn Associative Memory:\n" + "\n".join(f"- {h['text'][:280]}" for h in dna_hits[:2]))
        return "\n\n".join(parts).strip()

    def auto_learn(self, prompt: str, answer: str, workspace_id: str = "default", session_id: str = "main", obs_type: str = "chat") -> None:
        """Feed every verified Veltn answer back into Chronicle, Neuro-DNA, Titans, and Engram."""
        if not answer or len(answer.strip()) < 12:
            return
        try:
            self.v.chronicle.record_observation(
                title=prompt[:120],
                detail=answer[:1200],
                obs_type=obs_type,
                workspace_id=workspace_id,
                session_id=str(session_id or "main"),
            )
        except Exception:
            pass
        try:
            self.v.neuro_dna.ingest_with_predictive_gate(f"{prompt[:120]}: {answer[:400]}")
        except Exception:
            pass
        try:
            from core.veltn_engine import HybridSemanticRanker as _HSR
            self.v.titans.memorize_at_test_time(list(_HSR._cached_embed(prompt)), list(_HSR._cached_embed(answer[:400])))
        except Exception:
            pass
        try:
            if len(answer) >= 24:
                self.v.engram.learn_engram(prompt[:100], answer[:300])
        except Exception:
            pass

    def complete_text(self, prompt: str, system_context: str = "", is_offline: bool = False) -> tuple[bool, str, str]:
        """Unified text completion routed through VeltnSmartRelay (Online + Multi-AI Pool + Local GGUF merged via ThinkPRM)."""
        if hasattr(self.v, "relay"):
            relayed = self.v.relay.relay_and_merge(prompt, system_context=system_context, is_offline=is_offline, include_local=True)
            if relayed.get("ok") and relayed.get("text"):
                return True, str(relayed["text"]), "Veltn"
        generators: list[tuple[str, Callable[[], str]]] = []
        if not is_offline:
            if getattr(self.v, "online_models", None) and self.v.online_models.is_ready():
                def _run_online() -> str:
                    r = self.v.online_models.chat_complete(prompt, system_context=system_context)
                    return str(r.get("text") or "") if r.get("ok") else ""
                generators.append(("veltn_online", _run_online))
            ai_conns = getattr(self.v.orch, "ai_connections", None)
            if ai_conns is not None:
                for conn in (ai_conns.list_connections(enabled_only=True) or [])[:1]:
                    cid = conn.get("id")
                    if cid:
                        def _run_pool(c: str = cid) -> str:
                            full_p = f"{system_context}\n\n{prompt}" if system_context else prompt
                            r = ai_conns.chat(c, full_p, offline=False)
                            return str(r.get("answer") or "") if r.get("ok") else ""
                        generators.append((f"veltn_pool:{cid}", _run_pool))
        if generators:
            merged = self.merge_candidates(prompt, generators)
            if merged.get("ok") and merged.get("text"):
                return True, str(merged["text"]), "Veltn"
        # Fallback to local GGUF router
        try:
            from core.router import RoutingRequest
            _, reply = self.v.orch.router.execute(RoutingRequest(prompt=prompt, is_offline=is_offline), context=system_context)
            txt = (getattr(reply, "text", "") or "").strip()
            if txt:
                return True, txt, str(getattr(reply, "model_id", "Veltn"))
        except Exception:
            pass
        return False, "", "Veltn"

    @staticmethod
    def looks_like_self_inspect(prompt: str) -> bool:
        """Detect when the user asks Veltn to inspect, review, or audit its own source code / core architecture."""
        p = prompt.casefold().replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
        triggers = (
            "کد های همین سیستم", "کدهای همین سیستم", "کد های خودت", "کدهای خودت",
            "کد سیستم را بر", "هسته خودت", "هسته سیستم", "سورس کد خودت", "سورس خودت",
            "inspect your code", "inspect your own", "review your code", "check your core",
            "audit veltn", "veltn codebase", "your source code",
        )
        return any(t in p for t in triggers)
