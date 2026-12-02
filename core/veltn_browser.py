"""Veltn Core v1.1.3 — Safe User-Controlled Browser Bridge (/core/veltn_browser.py).

Strictly user-controlled and compliant:
  - Never bypasses logins, paywalls, authentication, or CAPTCHAs.
  - Blocks SSRF to localhost / private RFC1918 / link-local metadata IPs when fetching remote URLs.
  - Properly decompresses gzip/deflate, handles redirects & SSL fallback, strips scripts/frame-busters cleanly,
    and falls back to Veltn Dark Reader View when a site blocks direct HTML fetches.
"""

from __future__ import annotations

import gzip
import html
import ipaddress
import re
import socket
import ssl
import urllib.parse
import urllib.request
import webbrowser
import zlib
from typing import Any, Callable, Optional

from core.veltn_web_research import VeltnDeepWebResearch


def is_safe_public_url(url: str) -> tuple[bool, str]:
    """Validate that `url` is a public http/https URL and not a localhost/private/metadata SSRF target."""
    raw = (url or "").strip()
    if not raw.startswith(("http://", "https://")):
        return False, "Only http:// and https:// URLs are supported."
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "URL is missing a hostname."
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
        return False, "Localhost and internal .local addresses are blocked for security."
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private or link-local IP addresses are blocked."
    except ValueError:
        try:
            resolved = socket.gethostbyname(host)
            ip = ipaddress.ip_address(resolved)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False, "Resolved host points to a private/internal network address."
        except OSError:
            pass
    return True, "OK"


def _decompress_bytes(raw_bytes: bytes, content_encoding: str) -> bytes:
    enc = (content_encoding or "").lower()
    if "gzip" in enc or raw_bytes[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw_bytes)
        except Exception:
            return raw_bytes
    if "deflate" in enc:
        try:
            return zlib.decompress(raw_bytes)
        except Exception:
            try:
                return zlib.decompress(raw_bytes, -zlib.MAX_WBITS)
            except Exception:
                return raw_bytes
    return raw_bytes


def _fetch_html_resilient(url: str, timeout: float = 12.0) -> tuple[str, str]:
    """Fetch public HTML with full browser headers, gzip/deflate decompression, and Windows SSL fallback."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,fa;q=0.8",
        "Accept-Encoding": "gzip, deflate",
        "Upgrade-Insecure-Requests": "1",
    }
    contexts: list[Optional[ssl.SSLContext]] = [None]
    try:
        unverified = ssl._create_unverified_context()
        contexts.append(unverified)
    except Exception:
        pass

    for ctx in contexts:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                final_url = resp.geturl() or url
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if ctype and ("html" not in ctype and "text" not in ctype and "xml" not in ctype):
                    return "", final_url
                raw = resp.read(2_000_000)
                raw = _decompress_bytes(raw, resp.headers.get("Content-Encoding") or "")
                # Detect charset from header or meta tag
                charset = "utf-8"
                m_cs = re.search(r"charset=([a-zA-Z0-9_\-]+)", ctype)
                if m_cs:
                    charset = m_cs.group(1)
                return raw.decode(charset, errors="replace"), final_url
        except ssl.SSLError:
            continue
        except Exception:
            break
    return "", url


def _sanitize_html_for_iframe(raw_html: str, final_url: str) -> str:
    """Strip scripts/frame-busters/CSP meta and inject <base href> so assets & links load cleanly in iframe."""
    safe = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", raw_html, flags=re.IGNORECASE)
    safe = re.sub(r"<iframe\b[^>]*>[\s\S]*?</iframe>", "", safe, flags=re.IGNORECASE)
    safe = re.sub(r"<iframe\b[^>]*>", "", safe, flags=re.IGNORECASE)
    safe = re.sub(r"<noscript\b[^>]*>|</noscript>", "", safe, flags=re.IGNORECASE)
    safe = re.sub(r"<meta[^>]+Content-Security-Policy[^>]*>", "", safe, flags=re.IGNORECASE)
    safe = re.sub(r"<meta[^>]+X-Frame-Options[^>]*>", "", safe, flags=re.IGNORECASE)
    safe = re.sub(r"<meta[^>]+http-equiv\s*=\s*['\"]?refresh['\"]?[^>]*>", "", safe, flags=re.IGNORECASE)
    safe = re.sub(r"""\s+on[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)""", "", safe, flags=re.IGNORECASE)
    safe = re.sub(r"""<link[^>]+rel\s*=\s*['"]?preload['"]?[^>]*>""", "", safe, flags=re.IGNORECASE)
    safe = re.sub(r"""(href|src)\s*=\s*['"]\s*javascript:[^'"]*['"]""", r'\1="#"', safe, flags=re.IGNORECASE)

    # Remove any existing <base> tags so ours wins
    safe = re.sub(r"<base\b[^>]*>", "", safe, flags=re.IGNORECASE)
    preloader_css = "<style>#preloader,.preloader,.page-loader,.pix-page-loader,.loading-screen,.site-preloader,[class*='page-loader']{display:none!important;opacity:0!important;visibility:hidden!important;pointer-events:none!important;}</style>"
    base_tag = f'<base href="{html.escape(final_url, quote=True)}" target="_blank">' + preloader_css
    if re.search(r"<head\b[^>]*>", safe, flags=re.IGNORECASE):
        safe = re.sub(r"(<head\b[^>]*>)", lambda m: m.group(1) + base_tag, safe, count=1, flags=re.IGNORECASE)
    else:
        safe = f"<!doctype html><html><head><meta charset='utf-8'>{base_tag}</head><body>{safe}</body></html>"
    return safe


class VeltnUserBrowser:
    """User-controlled browser helper for reading public pages and launching manual-login system browser tabs."""

    @staticmethod
    def read_public_page(
        url: str,
        max_chars: int = 3200,
        reader_fn: Optional[Callable[[str], str]] = None,
        settings: Any = None,
    ) -> dict[str, Any]:
        if settings is not None and hasattr(settings, "is_allowed"):
            allowed = settings.is_allowed("allow_web_browsing")
            if hasattr(settings, "record_action"):
                settings.record_action("allow_web_browsing", f"browser_read:{url}", allowed, actor="browser")
            if not allowed:
                return {"ok": False, "url": url, "error": "allow_web_browsing is disabled in Permissions."}
        ok, reason = is_safe_public_url(url)
        if not ok:
            return {"ok": False, "url": url, "error": reason}
        reader = reader_fn or (lambda u: VeltnDeepWebResearch.read_page_resilient(u, max_chars=max_chars))
        text = (reader(url) or "").strip()
        if not text:
            return {
                "ok": False,
                "url": url,
                "error": "Could not extract public text (the site may require manual login or block automated access). Open it in your browser, sign in manually, and paste the text you want Veltn to analyze.",
            }
        domain = urllib.parse.urlparse(url).netloc.removeprefix("www.")
        return {
            "ok": True,
            "url": url,
            "domain": domain,
            "chars": len(text),
            "excerpt": text[:max_chars],
        }

    @staticmethod
    def open_in_system_browser(url: str) -> dict[str, Any]:
        ok, reason = is_safe_public_url(url)
        if not ok:
            return {"ok": False, "url": url, "error": reason}
        try:
            opened = bool(webbrowser.open(url))
            return {"ok": opened, "url": url, "note": "Opened in your system browser for manual sign-in and browsing."}
        except Exception as exc:
            return {"ok": False, "url": url, "error": str(exc)}

    @staticmethod
    def render_safe_preview_html(
        url: str,
        fetcher_fn: Optional[Callable[[str], tuple[str, str]]] = None,
        reader_fn: Optional[Callable[[str], str]] = None,
    ) -> tuple[bool, str]:
        """Render a sanitized, X-Frame-Options-free public preview (gzip/SSL-aware, scripts stripped, <base> injected, Reader View fallback)."""
        ok, reason = is_safe_public_url(url)
        if not ok:
            return False, (
                "<!doctype html><html><body style='background:#0f1117;color:#f87171;font-family:system-ui,sans-serif;padding:24px;'>"
                f"<h3>Blocked URL</h3><p>{html.escape(reason)}</p></body></html>"
            )

        # Official embed player for YouTube video links (watch?v=, youtu.be/, shorts/)
        if fetcher_fn is None:
            yt_m = re.search(
                r"(?:youtube\.com/(?:watch\?(?:[^#]*&)?v=|shorts/)|youtu\.be/)([A-Za-z0-9_-]{11})",
                url,
                flags=re.IGNORECASE,
            )
            if yt_m:
                vid = yt_m.group(1)
                embed_url = f"https://www.youtube-nocookie.com/embed/{vid}"
                return True, (
                    "<!doctype html><html><head><meta charset='utf-8'></head>"
                    "<body style='margin:0;background:#0b0e14;display:flex;flex-direction:column;height:100vh;font-family:system-ui,sans-serif;'>"
                    f"<iframe src='{embed_url}' style='flex:1;width:100%;border:0;' allow='accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture' allowfullscreen></iframe>"
                    f"<div style='padding:8px 14px;background:#111827;color:#9ca3af;font-size:12px;display:flex;justify-content:space-between;'><span>Veltn YouTube Embed</span><a href='{html.escape(url, quote=True)}' target='_blank' style='color:#60a5fa;'>↗ Open on YouTube</a></div>"
                    "</body></html>"
                )

        host_l = (urllib.parse.urlparse(url).netloc or "").lower().removeprefix("www.")
        js_only_spas = {
            "youtube.com", "m.youtube.com", "x.com", "twitter.com",
            "instagram.com", "facebook.com", "tiktok.com", "web.whatsapp.com", "mail.google.com",
        }

        raw_html, final_url = (fetcher_fn or _fetch_html_resilient)(url)
        if raw_html and ("<html" in raw_html.lower() or "<body" in raw_html.lower() or "<div" in raw_html.lower()):
            sanitized = _sanitize_html_for_iframe(raw_html, final_url)
            vis = re.sub(r"<(style|head|svg)[^>]*>[\s\S]*?</\1>", " ", sanitized, flags=re.IGNORECASE)
            vis = re.sub(r"<[^>]+>", " ", vis)
            vis = re.sub(r"\s+", " ", html.unescape(vis)).strip()
            if fetcher_fn is not None or (host_l not in js_only_spas and len(vis) >= 350):
                return True, sanitized

        # Clean Dark Reader View fallback if site blocks direct HTML or requires JS rendering
        excerpt = (reader_fn or (lambda u: VeltnDeepWebResearch.read_page_resilient(u, max_chars=8000)))(url) or ""
        if excerpt.strip():
            body_html = "<br><br>".join(html.escape(p) for p in excerpt.splitlines() if p.strip())
            return True, (
                "<!doctype html><html><head><meta charset='utf-8'></head>"
                "<body dir='auto' style='background:#0f1117;color:#e5e7eb;font-family:system-ui,sans-serif;line-height:1.7;padding:24px;max-width:780px;margin:0 auto;'>"
                f"<div style='font-size:12px;color:#60a5fa;margin-bottom:12px;'>Veltn Safe Reader Preview · <a href='{html.escape(url, quote=True)}' target='_blank' style='color:#93c5fd;'>{html.escape(url)}</a></div>"
                f"<div>{body_html}</div></body></html>"
            )

        return False, (
            "<!doctype html><html><head><meta charset='utf-8'></head>"
            "<body style='background:#0f1117;color:#e5e7eb;font-family:system-ui,sans-serif;padding:28px;text-align:center;'>"
            f"<h3>Could not fetch embedded preview for {html.escape(url)}</h3>"
            "<p style='color:#9ca3af;margin:10px 0 18px;'>This site uses JavaScript-only rendering, anti-bot protection, or login. Open it directly in your browser:</p>"
            f"<a href='{html.escape(url, quote=True)}' target='_blank' style='display:inline-block;padding:10px 18px;border-radius:10px;background:#3b82f6;color:#fff;text-decoration:none;font-weight:600;'>↗ Open {html.escape(urllib.parse.urlparse(url).netloc or url)} in New Tab</a>"
            "</body></html>"
        )
