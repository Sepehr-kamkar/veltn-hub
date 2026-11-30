"""Veltn Core v1.1.0 — Unified Smart Multi-Model Relay & Best-Path Router (/core/veltn_relay.py).

Combines Online Zero-Download Models + Saved Multi-AI Pool + Local GGUF Runtime into one smart relay:
  1. Classifies the request into the optimal execution path (self_upgrade | coding | research | math | analysis | general).
  2. Runs all active engines in parallel, compares their answers with ThinkPRM + Code Verification,
     and selects/merges the highest-verified sovereign answer.
  3. Powers both Chat and Autonomous Self-Coding / Background Self-Healing.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable


class VeltnSmartRelay:
    """Routes, runs in parallel, compares, and merges answers across Online + Multi-AI Pool + Local GGUF."""

    def __init__(self, veltn_engine: Any) -> None:
        self.v = veltn_engine
        self._last_relay: dict[str, Any] = {
            "task_path": "idle",
            "engines_tried": [],
            "merged_count": 0,
            "winner": "",
            "best_score": 0.0,
        }

    @staticmethod
    def classify_best_path(prompt: str) -> str:
        p = (prompt or "").casefold().replace("ي", "ی").replace("ك", "ک")
        if any(k in p for k in ("upgrade yourself", "self-upgrade", "edit your code", "فیکس کن", "خودت را ارتقا", "خود را ابدیت", "کد های همین سیستم")):
            return "self_upgrade"
        if any(k in p for k in ("```", "def ", "class ", "function ", "python", "javascript", "typescript", "sql", "کد بنویس", "برنامه بنویس", "باگ")):
            return "coding"
        if any(k in p for k in ("http://", "https://", "latest", "news", "price", "compare", "سرچ", "جستجو", "قیمت", "خبر", "مقایسه")):
            return "research"
        if any(k in p for k in ("solve ", "integral", "derivative", "equation", "معادله", "انتگرال", "مشتق")):
            return "math"
        if any(k in p for k in ("analyze", "architecture", "strategy", "plan", "تحلیل", "معماری", "استراتژی", "برنامه ریزی")):
            return "analysis"
        return "general"

    def active_engines_summary(self, is_offline: bool = False) -> list[str]:
        engines: list[str] = []
        if not is_offline:
            if getattr(self.v, "online_models", None) and self.v.online_models.is_ready():
                engines.append("online_zero_download")
            ai_conns = getattr(self.v.orch, "ai_connections", None)
            if ai_conns is not None:
                for conn in (ai_conns.list_connections(enabled_only=True) or [])[:3]:
                    if conn.get("id"):
                        engines.append(f"pool:{conn.get('name') or conn['id']}")
        try:
            st = self.v.orch.setup_engine.load_state()
            if st.get("model_ready"):
                engines.append("local_gguf")
        except Exception:
            pass
        return engines

    def build_generators(
        self,
        prompt: str,
        system_context: str = "",
        is_offline: bool = False,
        include_local: bool = True,
    ) -> list[tuple[str, Callable[[], str]]]:
        """Collect all active reasoning engines (Online + Saved Multi-AI Pool + Local GGUF)."""
        gens: list[tuple[str, Callable[[], str]]] = []
        if not is_offline:
            if getattr(self.v, "online_models", None) and self.v.online_models.is_ready():
                def _run_online() -> str:
                    r = self.v.online_models.chat_complete(prompt, system_context=system_context)
                    return str(r.get("text") or "") if r.get("ok") else ""
                gens.append(("veltn_online", _run_online))
            ai_conns = getattr(self.v.orch, "ai_connections", None)
            if ai_conns is not None:
                for conn in (ai_conns.list_connections(enabled_only=True) or [])[:2]:
                    cid = conn.get("id")
                    if cid:
                        def _run_pool(c: str = cid) -> str:
                            full_p = f"{system_context[:6000]}\n\n{prompt}" if system_context else prompt
                            r = ai_conns.chat(c, full_p, offline=False)
                            return str(r.get("answer") or "") if r.get("ok") else ""
                        gens.append((f"veltn_pool:{cid}", _run_pool))

        if include_local:
            local_ready = False
            try:
                st = self.v.orch.setup_engine.load_state()
                local_ready = bool(st.get("model_ready"))
            except Exception:
                local_ready = False
            if local_ready:
                def _run_local() -> str:
                    try:
                        from core.router import RoutingRequest
                        _, reply = self.v.orch.router.execute(
                            RoutingRequest(prompt=prompt, is_offline=True),
                            context=system_context[:6000],
                        )
                        return str(getattr(reply, "text", "") or "").strip()
                    except Exception:
                        return ""
                gens.append(("veltn_local_gguf", _run_local))
        return gens

    def relay_and_merge(
        self,
        prompt: str,
        system_context: str = "",
        is_offline: bool = False,
        include_local: bool = True,
        extra_generators: list[tuple[str, Callable[[], str]]] | None = None,
    ) -> dict[str, Any]:
        """Run all active engines in parallel, compare via ThinkPRM, and return the best verified answer."""
        task_path = self.classify_best_path(prompt)
        gens = list(extra_generators) if extra_generators is not None else self.build_generators(
            prompt, system_context=system_context, is_offline=is_offline, include_local=include_local
        )
        if not gens:
            return {"ok": False, "text": "", "task_path": task_path, "merged_count": 0, "engines_tried": []}

        candidates: list[tuple[str, str]] = []
        if len(gens) == 1:
            name, fn = gens[0]
            try:
                out = (fn() or "").strip()
                if out:
                    candidates.append((name, out))
            except Exception:
                pass
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(gens))) as ex:
                futs = [(name, ex.submit(fn)) for name, fn in gens]
                for name, fut in futs:
                    try:
                        out = (fut.result(timeout=45.0) or "").strip()
                        if out:
                            candidates.append((name, out))
                    except Exception:
                        pass

        if not candidates:
            return {"ok": False, "text": "", "task_path": task_path, "merged_count": 0, "engines_tried": [g[0] for g in gens]}

        if len(candidates) == 1:
            winner_name, winner_text = candidates[0]
            best_score = 1.0
        else:
            texts = [c[1] for c in candidates]
            best = self.v.prm.select_best_candidate(prompt, texts)
            win_idx = max(0, min(len(candidates) - 1, int(best.get("best_index", 0))))
            winner_name, winner_text = candidates[win_idx]
            best_score = float(best.get("best_score", 0.0))

        result = {
            "ok": True,
            "text": winner_text,
            "task_path": task_path,
            "merged_count": len(candidates),
            "engines_tried": [g[0] for g in gens],
            "winner": winner_name,
            "best_score": round(best_score, 3),
        }
        self._last_relay = {k: v for k, v in result.items() if k != "text"}
        return result


    def maybe_auto_switch_model(self, prompt: str) -> dict[str, Any]:
        """Automatically switch active online/catalog model when the user requests a specific model in Persian or English."""
        p = (prompt or "").casefold().replace("ي", "ی").replace("ك", "ک")
        switch_cues = (
            "سوییچ", "سویچ", "تغییر بده", "عوض کن", "برو روی", "با مدل", "از مدل",
            "switch to", "change model", "use model", "use deepseek", "use qwen",
            "use llama", "use gemini", "use claude", "use gpt", "use mistral", "use grok", "use kimi",
        )
        if not any(c in p for c in switch_cues):
            return {"switched": False}
        catalog = (self.v.online_models.get_public_status().get("models") or []) if getattr(self.v, "online_models", None) else []
        best_match = None
        for m in catalog:
            mid = str(m.get("id", "")).lower()
            label = str(m.get("label", "")).lower()
            prov = str(m.get("provider", "")).lower()
            # Direct model ID or distinctive family match
            if mid and mid in p:
                best_match = m
                break
            tokens = [t for t in (label.split()[0] if label else "", prov) if len(t) >= 4]
            if any(t in p for t in tokens):
                if best_match is None:
                    best_match = m
        if best_match and getattr(self.v, "online_models", None):
            om = self.v.online_models
            om._cfg["model_id"] = best_match["id"]
            if best_match.get("provider") and om._cfg.get("provider") == best_match["provider"]:
                pass
            om._save()
            return {"switched": True, "model_id": best_match["id"], "label": best_match.get("label", best_match["id"]), "provider": om._cfg.get("provider", "")}
        return {"switched": False}

    def status(self) -> dict[str, Any]:
        return {
            "active_engines": self.active_engines_summary(is_offline=False),
            "last_relay": dict(self._last_relay),
        }
