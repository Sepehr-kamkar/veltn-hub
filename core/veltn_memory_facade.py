"""Veltn Core v1.1.0 — Unified 3-Tier Memory Facade (Session / Long-Term / Graph)."""

from __future__ import annotations

from typing import Any, Optional


class MemoryFacade:
    """Single clean interface over Veltn's three memory tiers: session, long_term, and graph."""

    TIERS = ("session", "long_term", "graph")

    def __init__(
        self,
        *,
        session_memory: Any = None,
        long_term_memory: Any = None,
        graph_memory: Any = None,
    ) -> None:
        self.session = session_memory
        self.long_term = long_term_memory
        self.graph = graph_memory

    def remember(
        self,
        *,
        user_id: str = "default",
        conversation_id: str = "default",
        user_text: str = "",
        assistant_text: str = "",
        tags: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        written: dict[str, bool] = {"session": False, "long_term": False, "graph": False}
        if self.session is not None and hasattr(self.session, "add_turn") and user_text:
            try:
                self.session.add_turn(conversation_id, user_text, assistant_text)
                written["session"] = True
            except Exception:
                pass
        if self.long_term is not None and hasattr(self.long_term, "remember_turn") and user_text:
            try:
                self.long_term.remember_turn(user_text, assistant_text, user_id=user_id, conversation_id=conversation_id)
                written["long_term"] = True
            except Exception:
                pass
        if self.graph is not None and user_text:
            try:
                if hasattr(self.graph, "index_document"):
                    self.graph.index_document(f"{user_text}\n{assistant_text}".strip(), doc_id=f"{conversation_id}:{abs(hash(user_text)) % 100000}")
                    written["graph"] = True
                elif hasattr(self.graph, "add_memory"):
                    self.graph.add_memory(title=user_text[:60], content=assistant_text or user_text, tags=tags or ["facade"], owner_id=user_id)
                    written["graph"] = True
            except Exception:
                pass
        return {"ok": any(written.values()), "tiers_written": written}

    def recall(
        self,
        query: str,
        *,
        user_id: str = "default",
        conversation_id: str = "default",
        tiers: tuple[str, ...] = TIERS,
        limit: int = 5,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {"query": query, "session": [], "long_term": "", "graph": []}
        if "session" in tiers and self.session is not None:
            try:
                if hasattr(self.session, "get_recent"):
                    result["session"] = list(self.session.get_recent(conversation_id, limit=limit))
                elif hasattr(self.session, "search"):
                    result["session"] = list(self.session.search(query, limit=limit))
            except Exception:
                pass
        if "long_term" in tiers and self.long_term is not None:
            try:
                if hasattr(self.long_term, "build_memory_context"):
                    result["long_term"] = str(self.long_term.build_memory_context(query, user_id=user_id, conversation_id=conversation_id))
            except Exception:
                pass
        if "graph" in tiers and self.graph is not None:
            try:
                if hasattr(self.graph, "retrieve"):
                    result["graph"] = list(self.graph.retrieve(query, top_k=limit))
                elif hasattr(self.graph, "search"):
                    result["graph"] = list(self.graph.search(query, limit=limit))
            except Exception:
                pass
        return result

    def stats(self) -> dict[str, Any]:
        return {
            "session_connected": self.session is not None,
            "long_term_connected": self.long_term is not None,
            "graph_connected": self.graph is not None,
        }
