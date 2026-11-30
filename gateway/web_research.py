"""Guarded web research & knowledge updater under Supervisor & PromptFirewall (/gateway/web_research.py)."""

from __future__ import annotations

from core.version import VERSION

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

from firewall.supervisor import IndependentSupervisor, PromptFirewall
from memory.sqlite_memory import SQLiteMemoryEngine


@dataclass(frozen=True)
class WebSearchResult:
    ok: bool
    query: str
    source_url: str
    summary: str
    stored_memory_id: int | None = None
    error: str | None = None


class WebResearchEngine:
    """Fetches public web knowledge through Supervisor allowlists, sanitizes via Firewall, and updates memory."""

    def __init__(
        self,
        supervisor: IndependentSupervisor,
        firewall: PromptFirewall,
        memory: SQLiteMemoryEngine,
    ) -> None:
        self._supervisor = supervisor
        self._firewall = firewall
        self._memory = memory

    def search_and_update(
        self,
        query: str,
        endpoint_url: str = "https://api.duckduckgo.com/",
        timeout_seconds: int = 10,
    ) -> WebSearchResult:
        self._supervisor.verify_integrity()
        verdict_q = self._firewall.inspect_input(query)
        if not verdict_q.allowed:
            return WebSearchResult(ok=False, query=query, source_url="", summary="", error=verdict_q.reason)

        domain = urlparse(endpoint_url).hostname
        self._supervisor.check_network_access(domain)

        url = f"{endpoint_url.rstrip('/')}?q={urllib.parse.quote(query)}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(url, headers={"User-Agent": f"Veltn-Core/{VERSION}"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                data = json.loads(resp.read(65536).decode("utf-8", errors="replace"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            return WebSearchResult(ok=False, query=query, source_url=url, summary="", error=str(exc))

        abstract = str(data.get("AbstractText") or "").strip()
        if not abstract and isinstance(data.get("RelatedTopics"), list):
            snippets = [str(t.get("Text", "")) for t in data["RelatedTopics"][:3] if isinstance(t, dict) and t.get("Text")]
            abstract = " | ".join(snippets).strip()

        source_url = str(data.get("AbstractURL") or url)
        if not abstract:
            # Fallback to Wikipedia REST summary (Persian or English) when DuckDuckGo Instant Answer is empty
            is_fa = any("\u0600" <= ch <= "\u06ff" for ch in query)
            wiki_host = "fa.wikipedia.org" if is_fa else "en.wikipedia.org"
            try:
                self._supervisor.check_network_access(wiki_host)
                slug = urllib.parse.quote(query.strip().replace(" ", "_")[:120])
                w_url = f"https://{wiki_host}/api/rest_v1/page/summary/{slug}"
                w_req = urllib.request.Request(w_url, headers={"User-Agent": f"Veltn-Core/{VERSION}"}, method="GET")
                with urllib.request.urlopen(w_req, timeout=timeout_seconds) as w_resp:
                    w_data = json.loads(w_resp.read(65536).decode("utf-8", errors="replace"))
                    abstract = str(w_data.get("extract") or "").strip()
                    if abstract:
                        source_url = str(w_data.get("content_urls", {}).get("desktop", {}).get("page") or w_url)
                        domain = wiki_host
            except Exception:
                pass
        if not abstract:
            return WebSearchResult(ok=True, query=query, source_url=source_url, summary="No abstract returned.")

        # Treat external web content as untrusted data: inspect before storing in memory
        verdict_web = self._firewall.inspect_input(abstract)
        if not verdict_web.allowed:
            self._supervisor.record_audit("web_research_blocked_payload", {"domain": domain, "rule": verdict_web.matched_rule})
            return WebSearchResult(ok=False, query=query, source_url=source_url, summary="", error=verdict_web.reason)

        mem_id = self._memory.add(
            tier="episodic",
            title=f"Web: {query[:50]}",
            content=f"{abstract} (Source: {source_url})",
            importance=0.75,
            tags=["web_research", f"domain:{domain}"],
        )
        self._supervisor.record_audit("web_research_updated_memory", {"domain": domain, "memory_id": mem_id})
        return WebSearchResult(
            ok=True,
            query=query,
            source_url=source_url,
            summary=abstract,
            stored_memory_id=mem_id,
        )

    def fetch_page_excerpt(self, page_url: str, max_chars: int = 1200, timeout_seconds: int = 8) -> str:
        """Fetch and sanitize readable text from an allowlisted web page under Supervisor & PromptFirewall."""
        import re as _re
        domain = urlparse(page_url).hostname
        if not domain:
            return ""
        self._supervisor.check_network_access(domain)
        req = urllib.request.Request(page_url, headers={"User-Agent": f"Veltn-Core/{VERSION}"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                raw_html = resp.read(131072).decode("utf-8", errors="replace")
        except Exception:
            return ""
        cleaned = _re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", raw_html)
        cleaned = _re.sub(r"(?s)<[^>]+>", " ", cleaned)
        cleaned = _re.sub(r"\s+", " ", cleaned).strip()[:max_chars]
        if not cleaned:
            return ""
        if not self._firewall.inspect_input(cleaned).allowed:
            return ""
        return cleaned
