"""User-scoped AI provider credentials and verified HTTPS text requests."""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import socket
import threading
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit

from cryptography.fernet import Fernet

PRESETS = {
    "OpenAI": ("openai", "https://api.openai.com/v1"),
    "Anthropic": ("anthropic", "https://api.anthropic.com/v1"),
    "Google Gemini": ("gemini", "https://generativelanguage.googleapis.com/v1beta"),
    "OpenRouter": ("openai", "https://openrouter.ai/api/v1"),
    "Groq": ("openai", "https://api.groq.com/openai/v1"),
    "DeepSeek": ("openai", "https://api.deepseek.com/v1"),
    "Mistral": ("openai", "https://api.mistral.ai/v1"),
    "Together": ("openai", "https://api.together.xyz/v1"),
    "xAI": ("openai", "https://api.x.ai/v1"),
    "Perplexity": ("openai", "https://api.perplexity.ai"),
}


def _endpoint(value: str):
    url = urlsplit(value)
    if (url.scheme != "https" or not url.hostname or url.port not in (None, 443) or url.username
            or url.password or url.query or url.fragment or not re.fullmatch(r"[A-Za-z0-9.-]+", url.hostname)
            or "." not in url.hostname or not re.fullmatch(r"/?[A-Za-z0-9_./~-]*", url.path)):
        raise ValueError("Use a public HTTPS API base URL without credentials, parameters or a custom port.")
    return url


class AIConnections:
    def __init__(self, root: Path):
        self._root = root
        self._lock = threading.RLock()
        self._records = root / "ai-connections.enc"
        self._key = root / "ai-connections.key"

    def _cipher(self):
        self._root.mkdir(parents=True, exist_ok=True)
        if not self._key.exists():
            try:
                with os.fdopen(os.open(self._key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as key:
                    key.write(Fernet.generate_key())
            except FileExistsError:
                pass
        return Fernet(self._key.read_bytes())

    def _read(self):
        if not self._records.is_file():
            return {}
        return json.loads(self._cipher().decrypt(self._records.read_bytes()))

    def _write(self, data):
        temp = self._root / f".ai-{uuid.uuid4().hex}.tmp"
        try:
            with os.fdopen(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                file.write(self._cipher().encrypt(json.dumps(data).encode("utf-8")))
            temp.replace(self._records)
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    def _public(record):
        return {key: value for key, value in record.items() if key != "key"}

    def list(self, owner):
        with self._lock:
            return [self._public(r) for r in self._read().get(owner, {}).values()]

    def save(self, owner, body):
        ident = str(body.get("id") or uuid.uuid4().hex)
        name, model, protocol, base, key = (
            str(body.get(field, "")).strip() for field in ("name", "model", "protocol", "base", "key")
        )
        if not re.fullmatch(r"[a-f0-9]{32}", ident) or not name or len(name) > 70:
            raise ValueError("Enter a connection name.")
        if protocol not in {"openai", "anthropic", "gemini"} or not re.fullmatch(r"[\w.:/\-]{1,200}", model, re.ASCII):
            raise ValueError("Enter a supported protocol and a valid provider model ID.")
        base = base.rstrip("/")
        _endpoint(base)
        with self._lock:
            data = self._read()
            entries = data.setdefault(owner, {})
            previous = entries.get(ident, {})
            if previous and not key and (base != previous["base"] or protocol != previous["protocol"]):
                raise ValueError("Enter the API key again when changing the destination or protocol.")
            key = key or previous.get("key", "")
            if not key or len(key) > 2048 or any(ord(ch) < 33 or ord(ch) > 126 for ch in key):
                raise ValueError("Enter a valid API key.")
            if len(entries) >= 50 and ident not in entries:
                raise ValueError("The connection limit is 50.")
            entry = dict(id=ident, name=name, model=model, protocol=protocol, base=base, key=key)
            entries[ident] = entry
            self._write(data)
            return self._public(entry)

    def delete(self, owner, ident):
        with self._lock:
            data = self._read()
            if data.get(owner, {}).pop(ident, None) is None:
                raise ValueError("Connection not found.")
            self._write(data)

    def request(self, owner, ident, prompt, allowed_domains, limit=256):
        with self._lock:
            record = self._read().get(owner, {}).get(ident)
        if record is None:
            raise ValueError("Connection not found.")
        url = _endpoint(record["base"])
        if url.hostname not in allowed_domains:
            raise ValueError(f"Add {url.hostname} to Allowed domains in Admin policy before using this connection.")
        addresses = socket.getaddrinfo(url.hostname, 443, type=socket.SOCK_STREAM)
        ips = sorted({entry[4][0] for entry in addresses}, key=lambda ip: ipaddress.ip_address(ip).version)
        if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
            raise ValueError("The API host must resolve only to public IP addresses.")
        headers = {"Content-Type": "application/json"}
        path = url.path.rstrip("/")
        model = record["model"]
        if record["protocol"] == "anthropic":
            path += "/messages"
            headers.update({"x-api-key": record["key"], "anthropic-version": "2023-06-01"})
            body = {"model": model, "max_tokens": limit, "messages": [{"role": "user", "content": prompt}]}
        elif record["protocol"] == "gemini":
            path += f"/models/{quote(model.removeprefix('models/'), safe='')}:generateContent"
            headers["x-goog-api-key"] = record["key"]
            body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": limit}}
        else:
            path += "/chat/completions"
            headers["Authorization"] = "Bearer " + record["key"]
            body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        http = http.client.HTTPSConnection(url.hostname, timeout=20)
        # Connect to the validated IP but retain the original TLS hostname. No redirects.
        http._create_connection = lambda address, timeout, source_address: socket.create_connection(
            (ips[0], address[1]), timeout, source_address
        )
        try:
            http.request("POST", path, json.dumps(body, ensure_ascii=False).encode("utf-8"), headers)
            response = http.getresponse()
            if not 200 <= response.status < 300:
                raise ValueError(f"Provider HTTP {response.status}. Verify the key, model ID, quota and endpoint.")
            raw = response.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise ValueError("Provider response exceeded the allowed size.")
            payload = json.loads(raw)
        finally:
            http.close()
        try:
            if record["protocol"] == "anthropic":
                text = "\n".join(b["text"] for b in payload["content"] if b.get("type") == "text")
            elif record["protocol"] == "gemini":
                text = "\n".join(b["text"] for b in payload["candidates"][0]["content"]["parts"] if "text" in b and not b.get("thought"))
            else:
                text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("The provider returned no compatible text response.") from exc
        if not isinstance(text, str) or not text.strip():
            raise ValueError("The provider returned an empty text response.")
        return text.strip().replace(record["key"], "[redacted]")


class ConnectedProviderPool:
    """Unified container executing a prompt across ALL user-connected external APIs + local Veltn Edge simultaneously."""

    def __init__(self, connections: AIConnections) -> None:
        self.connections = connections

    def run_all(
        self,
        owner: str,
        prompt: str,
        allowed_domains: tuple[str, ...] | list[str],
        local_fn: object = None,
        limit: int = 1024,
        synthesizer_fn: object = None,
    ) -> dict[str, object]:
        import time
        from concurrent.futures import ThreadPoolExecutor

        saved = self.connections.list(owner)
        tasks: list[tuple[str, str, object]] = []
        for rec in saved:
            ident = rec["id"]
            label = f"{rec['name']} ({rec['model']})"
            tasks.append((
                ident,
                label,
                lambda i=ident: self.connections.request(owner, i, prompt, allowed_domains, limit=limit),
            ))
        if callable(local_fn):
            tasks.append(("local_veltn_edge", "Veltn Edge (Local)", local_fn))

        if not tasks:
            return {"ok": False, "error": "No connected APIs or local model available in pool.", "results": []}

        def _exec(item):
            tid, label, fn = item
            t0 = time.perf_counter()
            try:
                res = fn()
                text = res.get("text", "") if isinstance(res, dict) else str(res)
                return {
                    "id": tid,
                    "provider": label,
                    "ok": True,
                    "text": text,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            except Exception as exc:
                return {
                    "id": tid,
                    "provider": label,
                    "ok": False,
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            results = list(pool.map(_exec, tasks))

        good = [r for r in results if r["ok"] and str(r.get("text", "")).strip()]
        synthesized = ""
        if len(good) == 1:
            synthesized = str(good[0]["text"])
        elif len(good) >= 2:
            # Mixture-of-Agents synthesis: use the strongest available local/external synthesizer or merge cleanly
            joined = "\n\n".join(f"[{r['provider']}]: {r['text'][:1200]}" for r in good)
            if callable(synthesizer_fn):
                try:
                    synthesized = str(synthesizer_fn(
                        f"Synthesize one accurate, concise, unified answer for the user's request by combining the best facts and resolving any conflicts.\n\nUser request: {prompt}\n\nCandidate answers:\n{joined}"
                    ))
                except Exception:
                    synthesized = max(good, key=lambda r: len(str(r.get("text", ""))))["text"]
            else:
                synthesized = max(good, key=lambda r: len(str(r.get("text", ""))))["text"]

        return {
            "ok": bool(good),
            "total_providers": len(results),
            "succeeded": len(good),
            "synthesized_answer": synthesized,
            "results": results,
        }
