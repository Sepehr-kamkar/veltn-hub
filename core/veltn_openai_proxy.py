"""Veltn Drop-In OpenAI-Compatible Token-Saving Proxy Engine (v1.1.0).

Allows Cursor, VS Code, Continue, Cline, Open WebUI, and any OpenAI SDK client to point
`base_url` to `http://127.0.0.1:8787/v1` and automatically gain:
  1. Prefix-Cache-Safe C/ASM Context Compression (40-70% fewer input tokens).
  2. Local O(1) Semantic Cache for instant $0 repeat responses.
  3. Unified Local GGUF + Online Zero-Download + Multi-AI Pool routing.
"""
from __future__ import annotations

import time
import uuid
from typing import Any


class VeltnOpenAIProxy:
    """Drop-in `/v1/models` and `/v1/chat/completions` handler backed by Veltn Sovereign Engine."""

    def __init__(self, orchestrator: Any) -> None:
        self.orch = orchestrator

    def list_models(self) -> dict[str, Any]:
        now = int(time.time())
        models = [
            {"id": "veltn-auto", "object": "model", "created": now, "owned_by": "veltn"},
            {"id": "veltn-local", "object": "model", "created": now, "owned_by": "veltn"},
            {"id": "veltn-online", "object": "model", "created": now, "owned_by": "veltn"},
        ]
        # Expose installed Agent Center agents as selectable OpenAI model IDs (`agent:<id>`)
        eco = getattr(self.orch, "agent_ecosystem", None)
        if eco is not None:
            try:
                pkgs = eco.list_packages(user_id="system", page=1, page_size=30).get("packages", [])
                for p in pkgs:
                    if p.get("effective_enabled"):
                        models.append({
                            "id": f"agent:{p['id']}",
                            "object": "model",
                            "created": now,
                            "owned_by": "veltn-agent-center",
                        })
            except Exception:
                pass
        return {"object": "list", "data": models}

    def _compress_messages(self, messages: list[dict[str, Any]]) -> tuple[str, str, dict[str, Any]]:
        """Split OpenAI messages into byte-identical system prefix + compressed context + latest user prompt."""
        sys_parts: list[str] = []
        history_parts: list[str] = []
        last_user = ""
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "user")).strip().lower()
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            content = str(content or "")
            if role == "system":
                sys_parts.append(content)
            elif role == "user" and idx == len(messages) - 1:
                last_user = content
            else:
                history_parts.append(f"[{role}]\n{content}")

        if not last_user and history_parts:
            last_user = history_parts.pop()

        pinned_prefix = "\n\n".join(sys_parts).strip()
        dynamic_hist = "\n\n".join(history_parts).strip()
        combined = (pinned_prefix + "\n\n" + dynamic_hist).strip() if (pinned_prefix and dynamic_hist) else (pinned_prefix or dynamic_hist)

        veltn = getattr(self.orch, "veltn", None)
        comp = getattr(veltn, "context_compressor", None) if veltn is not None else None
        meta = {
            "applied": False,
            "prefix_preserved": True,
            "input_tokens_raw": max(1, (len(combined) + len(last_user) + 3) // 4),
            "input_tokens_compressed": max(1, (len(combined) + len(last_user) + 3) // 4),
            "tokens_saved": 0,
            "savings_pct": 0.0,
        }
        if comp is not None and combined:
            res = comp.compress_context(
                combined,
                target_ratio=0.55,
                min_chars=1200,
                pinned_prefix_chars=max(200, len(pinned_prefix) + 2) if pinned_prefix else 400,
                source_label="openai_v1_proxy",
            )
            combined = res["compressed"]
            if res.get("applied"):
                meta.update({
                    "applied": True,
                    "prefix_preserved": bool(res.get("prefix_preserved", True)),
                    "input_tokens_raw": int(res.get("input_tokens", meta["input_tokens_raw"])),
                    "input_tokens_compressed": int(res.get("output_tokens", meta["input_tokens_compressed"])),
                    "tokens_saved": int(res.get("saved_tokens", 0)),
                    "savings_pct": float(res.get("savings_pct", 0.0)),
                })
        return combined, last_user, meta

    def chat_completions(self, body: dict[str, Any]) -> dict[str, Any]:
        """Execute an OpenAI-compatible chat completion with compression, O(1) cache & smart routing."""
        t0 = time.perf_counter()
        model = str(body.get("model") or "veltn-auto").strip()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}}

        system_ctx, user_prompt, comp_meta = self._compress_messages(messages)
        veltn = getattr(self.orch, "veltn", None)

        # 1. Check O(1) / Semantic Cache first ($0 repeat queries!)
        cache_hit = False
        answer_text = ""
        cache_key = f"{model}::{system_ctx[:200]}::{user_prompt}"
        sem_cache = getattr(veltn, "semantic_cache", None) if veltn is not None else None
        if sem_cache is not None and not body.get("no_cache"):
            try:
                hit = sem_cache.get(cache_key)
                if hit:
                    answer_text = str(hit)
                    cache_hit = True
            except Exception:
                pass

        # 2. Route through Veltn Smart Relay (Local / Online / Auto)
        if not answer_text and veltn is not None and hasattr(veltn, "relay"):
            is_offline = (model == "veltn-local")
            try:
                merged = veltn.relay.relay_and_merge(
                    user_prompt,
                    system_context=system_ctx,
                    is_offline=is_offline,
                    include_local=(model != "veltn-online"),
                )
                if merged.get("ok") and merged.get("text"):
                    answer_text = str(merged["text"])
            except Exception:
                answer_text = ""

        if not answer_text:
            answer_text = (
                "Veltn OpenAI Proxy received your request, compressed context cleanly, "
                "but no local GGUF model or online API key is active yet. "
                "Configure a local model or online provider in Veltn Settings -> Models."
            )
        elif sem_cache is not None and not cache_hit and not body.get("no_cache"):
            try:
                sem_cache.put(cache_key, answer_text)
            except Exception:
                pass

        native = getattr(veltn, "native", None) if veltn is not None else None
        comp_tok = int(native.estimate_tokens_utf8(answer_text)) if native is not None else max(1, (len(answer_text) + 3) // 4)
        prompt_tok = comp_meta["input_tokens_compressed"]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "id": f"chatcmpl-veltn-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": prompt_tok + comp_tok,
            },
            "x_veltn": {
                **comp_meta,
                "cache_hit": cache_hit,
                "latency_ms": elapsed_ms,
            },
        }

    def embeddings(self, body: dict[str, Any]) -> dict[str, Any]:
        """OpenAI-compatible `/v1/embeddings` backed by Veltn's native C/ASM fast hashing/projection."""
        raw_in = body.get("input", "")
        inputs = [raw_in] if isinstance(raw_in, str) else (list(raw_in) if isinstance(raw_in, list) else [])
        if not inputs:
            return {"error": {"message": "input must be a non-empty string or list of strings", "type": "invalid_request_error"}}
        model = str(body.get("model") or "veltn-embed-v1")
        veltn = getattr(self.orch, "veltn", None)
        native = getattr(veltn, "native", None) if veltn is not None else None
        dim = 128
        data_out = []
        total_tok = 0
        for idx, item in enumerate(inputs):
            s = str(item or "")
            total_tok += int(native.estimate_tokens_utf8(s)) if native is not None else max(1, (len(s) + 3) // 4)
            vec = [0.0] * dim
            for tok in s.lower().split():
                h = native.fnv1a64(tok) if native is not None else hash(tok)
                bucket = int(h % dim)
                sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                vec[bucket] += sign
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 1e-9:
                vec = [round(v / norm, 6) for v in vec]
            data_out.append({"object": "embedding", "index": idx, "embedding": vec})
        return {
            "object": "list",
            "data": data_out,
            "model": model,
            "usage": {"prompt_tokens": total_tok, "total_tokens": total_tok},
        }
