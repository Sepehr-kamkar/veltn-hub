"""Veltn Core v1.1.3 — ChatGPT/Perplexity-Grade Unrestricted Multi-Engine Web Search & Full Website Scanner (/core/veltn_web_research.py).

Capabilities:
  1. Direct URL & Bare-Domain Scanner: understands full URLs AND bare domains (e.g. "digikala.com", "سایت bbc.com را اسکن کن و خلاصه کن").
  2. Multi-Engine Parallel Search: Bing RSS (CAPTCHA-free XML) + DuckDuckGo HTML/Lite + Google News RSS + Wikipedia (FA & EN).
  3. Resilient Full-Page Reader: gzip/deflate decompression, charset decoding, title/meta/headings extraction (up to 6000 chars), plus automatic r.jina.ai Markdown fallback for JS/SPA/403 pages.
  4. Automatic Knowledge Base Update: saves verified retrieved research summaries + URLs into Veltn's SQLite memory.
"""

from __future__ import annotations

import gzip
import html
import json
import re
import ssl
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Optional


_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.1.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,fa-IR;q=0.8,fa;q=0.8",
    "Accept-Encoding": "gzip, deflate",
    "DNT": "1",
    "Upgrade-Insecure-Requests": "1",
}

_KNOWN_SITE_ALIASES: dict[str, str] = {
    "آمازون کانادا": "amazon.ca",
    "امازون کانادا": "amazon.ca",
    "amazon canada": "amazon.ca",
    "آمازون": "amazon.com",
    "امازون": "amazon.com",
    "دیجی کالا": "digikala.com",
    "دیجی‌کالا": "digikala.com",
    "گیت هاب": "github.com",
    "گیت‌هاب": "github.com",
    "ویکی پدیا": "wikipedia.org",
    "ویکی‌پدیا": "wikipedia.org",
    "ردیت": "reddit.com",
    "یوتیوب": "youtube.com",
}

_DOMAIN_RE = re.compile(
    r"(?<![@/\w-])((?:www\.)?[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com|ca|org|net|io|ai|ir|co|uk|de|fr|dev|app|edu|gov|news|tech|info|me|tv|gg|shop|store|xyz)(?:/[^\s<>\"')،؛]*)?)",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s<>\"')،؛]+", re.IGNORECASE)


def parse_search_intent(prompt: str) -> dict[str, Any]:
    """Extract target site domain, direct URLs (including bare domains), and clean search query from Persian or English prompt."""
    text = (prompt or "").strip()
    direct_urls: list[str] = []
    seen_u: set[str] = set()

    for raw_u in _URL_RE.findall(text):
        u = raw_u.rstrip(".,;:!?)]}>")
        if u and u not in seen_u:
            seen_u.add(u)
            direct_urls.append(u)

    target_site = ""
    m_site = re.search(r"site:([a-z0-9.-]+\.[a-z]{2,})", text, flags=re.IGNORECASE)
    if m_site:
        target_site = m_site.group(1).lower().removeprefix("www.")
    else:
        low = text.casefold().replace("ي", "ی").replace("ك", "ک")
        for alias in sorted(_KNOWN_SITE_ALIASES.keys(), key=len, reverse=True):
            if alias in low:
                target_site = _KNOWN_SITE_ALIASES[alias]
                break
        if not target_site:
            without_urls = _URL_RE.sub(" ", text)
            for m_dom in _DOMAIN_RE.finditer(without_urls):
                cand = m_dom.group(1).rstrip(".,;:!?)]}>")
                if not cand or cand.lower().endswith((".py", ".js", ".ts", ".json", ".md", ".txt", ".html", ".css", ".exe", ".zip")):
                    continue
                dom_only = cand.split("/", 1)[0].lower().removeprefix("www.")
                if not target_site:
                    target_site = dom_only
                norm_url = f"https://{cand}"
                if norm_url not in seen_u:
                    seen_u.add(norm_url)
                    direct_urls.append(norm_url)

    clean_q = _URL_RE.sub("", text)
    clean_q = re.sub(r"site:[a-z0-9.-]+\.[a-z]{2,}", "", clean_q, flags=re.IGNORECASE)
    clean_q = re.sub(
        r"(?:سرچ کن|جستجو کن|در سایت|از سایت|در نت|در اینترنت|پیدا کن|و جواب بده|اسکن کن|خلاصه کن|محتوا(?:ی|ش)?(?: را| رو)? بخوان|بخوان و خلاصه کن|search on|search in|look up on|find on|scan this site|summarize this site|read this website)",
        " ",
        clean_q,
        flags=re.IGNORECASE,
    )
    clean_q = re.sub(r"\s+", " ", clean_q).strip() or text
    scoped_query = f"site:{target_site} {clean_q}".strip() if target_site else clean_q

    return {
        "original": text,
        "clean_query": clean_q,
        "target_site": target_site,
        "scoped_query": scoped_query,
        "direct_urls": direct_urls,
    }


def _clean_html(raw: str, max_chars: int = 2400) -> str:
    txt = re.sub(r"<(script|style|noscript|svg|nav|footer|header|aside)[^>]*>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<(script|style|noscript|svg)[^>]*>[\s\S]*$", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"<[^>]*$", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_chars]


def _extract_structured_page(raw_html: str, max_chars: int = 5500) -> dict[str, Any]:
    """Extract page title, meta description, top headings, and clean readable body text."""
    title_m = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.DOTALL | re.IGNORECASE)
    title = _clean_html(title_m.group(1), max_chars=180) if title_m else ""

    desc_m = re.search(
        r"""<meta[^>]+(?:name|property)=["'](?:description|og:description)["'][^>]+content=["']([^"']+)["']""",
        raw_html,
        flags=re.IGNORECASE,
    )
    if not desc_m:
        desc_m = re.search(
            r"""<meta[^>]+content=["']([^"']+)["'][^>]+(?:name|property)=["'](?:description|og:description)["']""",
            raw_html,
            flags=re.IGNORECASE,
        )
    description = html.unescape(desc_m.group(1)).strip()[:360] if desc_m else ""

    headings = [
        _clean_html(h, max_chars=120)
        for h in re.findall(r"<h[1-3][^>]*>(.*?)</h[1-3]>", raw_html, flags=re.DOTALL | re.IGNORECASE)
    ]
    headings = [h for h in headings if len(h) >= 3][:12]

    body = _clean_html(raw_html, max_chars=max_chars)
    parts: list[str] = []
    if title:
        parts.append(f"Title: {title}")
    if description:
        parts.append(f"Description: {description}")
    if headings:
        parts.append("Headings: " + " | ".join(headings[:8]))
    if body:
        parts.append(body)
    combined = "\n".join(parts)[:max_chars]
    return {
        "title": title,
        "description": description,
        "headings": headings,
        "content": combined,
    }


class VeltnDeepWebResearch:
    """Multi-engine parallel web searcher + resilient full-page scanner + automatic memory updater."""

    @staticmethod
    def _decode_response_bytes(raw_bytes: bytes, content_encoding: str = "") -> str:
        enc = (content_encoding or "").lower()
        data = raw_bytes
        if "gzip" in enc or raw_bytes[:2] == b"\x1f\x8b":
            try:
                data = gzip.decompress(raw_bytes)
            except Exception:
                data = raw_bytes
        elif "deflate" in enc:
            try:
                data = zlib.decompress(raw_bytes)
            except Exception:
                try:
                    data = zlib.decompress(raw_bytes, -zlib.MAX_WBITS)
                except Exception:
                    data = raw_bytes
        return data.decode("utf-8", errors="replace")

    @classmethod
    def _http_get(cls, url: str, timeout: float = 10.0, max_bytes: int = 512_000) -> tuple[int, str]:
        for verify_ssl in (True, False):
            try:
                req = urllib.request.Request(url, headers=_BROWSER_HEADERS, method="GET")
                ctx = None if verify_ssl else ssl._create_unverified_context()
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    raw = resp.read(max_bytes)
                    enc = resp.headers.get("Content-Encoding", "") if resp.headers else ""
                    return int(resp.status), cls._decode_response_bytes(raw, enc)
            except ssl.SSLError:
                if verify_ssl:
                    continue
                return 0, ""
            except Exception:
                return 0, ""
        return 0, ""

    @classmethod
    def _search_bing_rss(cls, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """CAPTCHA-free Bing RSS search supporting both Persian/English and site: queries."""
        q = urllib.parse.quote_plus(query)
        status, body = cls._http_get(f"https://www.bing.com/search?q={q}&format=rss", timeout=8.0, max_bytes=256_000)
        if status != 200 or not body or "<item>" not in body:
            return []
        results: list[dict[str, str]] = []
        try:
            root = ET.fromstring(body)
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc = _clean_html(item.findtext("description") or "", max_chars=280)
                if not link.startswith(("http://", "https://")):
                    continue
                domain = urllib.parse.urlparse(link).netloc.removeprefix("www.")
                results.append({"title": title or domain, "url": link, "snippet": desc, "domain": domain})
                if len(results) >= max_results:
                    break
        except Exception:
            pass
        return results

    @classmethod
    def _search_google_news_rss(cls, query: str, max_results: int = 4) -> list[dict[str, str]]:
        """Google News RSS fallback for fresh news, prices, and current events."""
        q = urllib.parse.quote_plus(query)
        is_fa = bool(re.search(r"[\u0600-\u06FF]", query))
        hl = "fa&gl=IR&ceid=IR:fa" if is_fa else "en-US&gl=US&ceid=US:en"
        status, body = cls._http_get(f"https://news.google.com/rss/search?q={q}&hl={hl}", timeout=8.0, max_bytes=256_000)
        if status != 200 or not body or "<item>" not in body:
            return []
        results: list[dict[str, str]] = []
        try:
            root = ET.fromstring(body)
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                desc = _clean_html(item.findtext("description") or "", max_chars=240)
                if not link.startswith(("http://", "https://")):
                    continue
                domain = urllib.parse.urlparse(link).netloc.removeprefix("www.")
                snippet = f"{desc} ({pub})".strip() if pub else desc
                results.append({"title": title or domain, "url": link, "snippet": snippet[:280], "domain": domain})
                if len(results) >= max_results:
                    break
        except Exception:
            pass
        return results

    @classmethod
    def _search_ddg_html(cls, query: str, max_results: int = 5) -> list[dict[str, str]]:
        q = urllib.parse.quote_plus(query)
        status, body = cls._http_get(f"https://html.duckduckgo.com/html/?q={q}", timeout=7.0)
        if status != 200 or "result__a" not in body:
            status, body = cls._http_get(f"https://lite.duckduckgo.com/lite/?q={q}", timeout=7.0)
        if status != 200 or not body:
            return []

        results: list[dict[str, str]] = []
        for m in re.finditer(r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', body, flags=re.DOTALL | re.IGNORECASE):
            raw_href = html.unescape(m.group(1))
            if "uddg=" in raw_href:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(raw_href).query)
                url = qs.get("uddg", [raw_href])[0]
            else:
                url = raw_href
            if not url.startswith(("http://", "https://")):
                continue
            title = _clean_html(m.group(2), max_chars=140)
            domain = urllib.parse.urlparse(url).netloc.removeprefix("www.")
            results.append({"title": title or domain, "url": url, "snippet": "", "domain": domain})
            if len(results) >= max_results:
                break

        snippets = [_clean_html(s, max_chars=240) for s in re.findall(r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</', body, flags=re.DOTALL | re.IGNORECASE)]
        for i, snip in enumerate(snippets[: len(results)]):
            results[i]["snippet"] = snip
        return results

    @classmethod
    def _search_wikipedia(cls, query: str, max_results: int = 2) -> list[dict[str, str]]:
        is_fa = bool(re.search(r"[\u0600-\u06FF]", query))
        lang = "fa" if is_fa else "en"
        q = urllib.parse.quote(query)
        status, body = cls._http_get(f"https://{lang}.wikipedia.org/w/rest.php/v1/search/page?q={q}&limit={max_results}", timeout=6.0)
        if status != 200 or not body:
            return []
        try:
            data = json.loads(body)
        except Exception:
            return []
        out: list[dict[str, str]] = []
        for page in data.get("pages", [])[:max_results]:
            key = str(page.get("key", ""))
            if not key:
                continue
            url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(key)}"
            out.append({
                "title": str(page.get("title", key)),
                "url": url,
                "snippet": _clean_html(str(page.get("excerpt") or page.get("description") or ""), max_chars=240),
                "domain": f"{lang}.wikipedia.org",
            })
        return out

    @classmethod
    def scan_website(cls, url: str, timeout: float = 11.0, max_chars: int = 5500) -> dict[str, Any]:
        """Directly scan a website URL and extract title, meta description, headings, and readable full text."""
        norm_url = (url or "").strip()
        if norm_url and not norm_url.startswith(("http://", "https://")):
            norm_url = "https://" + norm_url
        if not norm_url.startswith(("http://", "https://")):
            return {"ok": False, "url": url, "error": "Invalid URL."}

        status, body = cls._http_get(norm_url, timeout=timeout, max_bytes=512_000)
        if (status != 200 or not body) and norm_url.startswith("https://"):
            alt_url = "http://" + norm_url[len("https://"):]
            status, body = cls._http_get(alt_url, timeout=timeout, max_bytes=512_000)
            if status == 200 and body:
                norm_url = alt_url

        if status == 200 and body:
            parsed = _extract_structured_page(body, max_chars=max_chars)
            low_c = parsed["content"].lower()
            js_dump = any(tok in low_c for tok in ("ytcfg.set(", "window.ytplayer", "function ytbootstrapconfig", "enable javascript to run this app", "just a moment..."))
            if len(parsed["content"]) >= 160 and not js_dump:
                return {"ok": True, "url": norm_url, "source": "direct_http", "chars": len(parsed["content"]), **parsed}

        # Resilient public Markdown reader fallback for JS-rendered / SPA / Cloudflare / 403 sites
        r_status, r_body = cls._http_get(f"https://r.jina.ai/{norm_url}", timeout=timeout + 4.0, max_bytes=300_000)
        if r_status == 200 and r_body:
            cleaned_md = re.sub(r"\n{3,}", "\n\n", r_body).strip()[:max_chars]
            title_m = re.search(r"^Title:\s*(.+)$", cleaned_md, flags=re.MULTILINE)
            return {
                "ok": True,
                "url": norm_url,
                "source": "jina_reader",
                "title": title_m.group(1).strip() if title_m else urllib.parse.urlparse(norm_url).netloc,
                "description": "",
                "headings": [],
                "content": cleaned_md,
                "chars": len(cleaned_md),
            }
        return {"ok": False, "url": norm_url, "error": f"Could not fetch readable content (HTTP {status})."}

    @classmethod
    def read_page_resilient(cls, url: str, timeout: float = 10.0, max_chars: int = 3600) -> str:
        """Read clean text from a public URL with automatic r.jina.ai readable-text fallback for JS-heavy/403 pages."""
        scanned = cls.scan_website(url, timeout=timeout, max_chars=max_chars)
        return str(scanned.get("content", "")) if scanned.get("ok") else ""

    @classmethod
    def research(
        cls,
        prompt: str,
        max_results: int = 5,
        deep_read_pages: int = 3,
        memory_engine: Any = None,
        fallback_research_fn: Optional[Callable[[str], Any]] = None,
        page_reader_fn: Optional[Callable[[str], str]] = None,
    ) -> dict[str, Any]:
        """Full ChatGPT/Perplexity-style web search + direct website scanning + resilient page reading + memory update."""
        intent = parse_search_intent(prompt)
        cards: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        for u in intent["direct_urls"]:
            dom = urllib.parse.urlparse(u).netloc.removeprefix("www.")
            if u not in seen_urls:
                seen_urls.add(u)
                cards.append({"title": dom, "url": u, "snippet": "Direct website scan", "domain": dom, "is_direct_url": "1"})

        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = [
                ex.submit(cls._search_bing_rss, intent["scoped_query"], max_results),
                ex.submit(cls._search_ddg_html, intent["scoped_query"], max_results),
            ]
            if not intent["target_site"]:
                futs.append(ex.submit(cls._search_wikipedia, intent["clean_query"], 2))
                futs.append(ex.submit(cls._search_google_news_rss, intent["clean_query"], 3))
            if fallback_research_fn is not None:
                futs.append(ex.submit(fallback_research_fn, intent["scoped_query"]))
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                    if isinstance(res, list):
                        items = res
                    elif hasattr(res, "results"):
                        items = getattr(res, "results", [])
                    elif hasattr(res, "source_url") and getattr(res, "summary", ""):
                        s_url = str(getattr(res, "source_url", "")).strip()
                        s_sum = str(getattr(res, "summary", "")).strip()
                        items = [{"title": intent["clean_query"][:100], "url": s_url, "snippet": s_sum}] if (s_url and s_sum and s_sum != "No abstract returned.") else []
                    else:
                        items = []
                    for it in items:
                        url = str(it["url"] if isinstance(it, dict) else getattr(it, "url", "")).strip()
                        if not url.startswith(("http://", "https://")) or url in seen_urls:
                            continue
                        seen_urls.add(url)
                        dom = urllib.parse.urlparse(url).netloc.removeprefix("www.")
                        cards.append({
                            "title": str(it["title"] if isinstance(it, dict) else getattr(it, "title", dom))[:140],
                            "url": url,
                            "snippet": str(it["snippet"] if isinstance(it, dict) else getattr(it, "snippet", ""))[:280],
                            "domain": dom,
                        })
                except Exception:
                    pass

        cards.sort(key=lambda c: (0 if c.get("is_direct_url") else 1, 0 if (intent["target_site"] and intent["target_site"] in c["domain"]) else 1))
        cards = cards[:max_results]

        if cards and deep_read_pages > 0:
            targets = cards[:deep_read_pages]
            with ThreadPoolExecutor(max_workers=min(4, len(targets))) as ex:
                fut_map = {}
                for idx, c in enumerate(targets):
                    if page_reader_fn is not None:
                        fut_map[ex.submit(page_reader_fn, c["url"])] = idx
                    else:
                        budget = 5500 if c.get("is_direct_url") else 2400
                        fut_map[ex.submit(cls.read_page_resilient, c["url"], 10.0, budget)] = idx
                for fut in as_completed(fut_map):
                    idx = fut_map[fut]
                    try:
                        excerpt = fut.result()
                        if excerpt:
                            cards[idx]["page_excerpt"] = excerpt
                            if not cards[idx]["snippet"] or cards[idx]["snippet"] == "Direct website scan":
                                cards[idx]["snippet"] = excerpt[:260]
                    except Exception:
                        pass

        if memory_engine is not None and cards and hasattr(memory_engine, "add"):
            try:
                summary = "\n".join(f"- {c['title']} ({c['url']}): {(c.get('page_excerpt') or c['snippet'])[:260]}" for c in cards[:3])
                memory_engine.add(
                    tier="episodic",
                    title=f"Web Research: {intent['clean_query'][:70]}",
                    content=summary,
                    importance=0.72,
                )
            except Exception:
                pass

        return {"intent": intent, "cards": cards}
