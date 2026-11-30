"""Veltn Core v1.1.0 — Universal Model Catalog (36+ Open & Frontier Models) + Zero-Download Online Cloud Inference Engine."""

from __future__ import annotations

from core.version import VERSION

import json
import os
import time
import urllib.error
from core.veltn_downloader import http_request
from pathlib import Path
from typing import Any, Iterator

from core.veltn_autorouter import get_active_temperature


def load_online_providers() -> dict[str, dict[str, str]]:
    """Load ONLINE_PROVIDERS from core/online_providers.json with optional user overrides in .veltn_data/online_providers.json."""
    providers: dict[str, dict[str, str]] = {}
    base_file = Path(__file__).resolve().with_name("online_providers.json")
    if base_file.is_file():
        try:
            data = json.loads(base_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                providers.update(data)
        except Exception:
            pass
    override_file = Path(__file__).resolve().parents[1] / ".veltn_data" / "online_providers.json"
    if override_file.is_file():
        try:
            extra = json.loads(override_file.read_text(encoding="utf-8"))
            if isinstance(extra, dict):
                providers.update(extra)
        except Exception:
            pass
    return providers

ONLINE_PROVIDERS: dict[str, dict[str, str]] = load_online_providers()

UNIVERSAL_MODEL_CATALOG: tuple[dict[str, Any], ...] = (
    # --- Qwen Family ---
    {"id": "Qwen/Qwen3-32B", "label": "Qwen 3 32B (Reasoning & General)", "family": "Qwen", "modes": ["online", "local"]},
    {"id": "Qwen/Qwen3-14B", "label": "Qwen 3 14B (Balanced Pro)", "family": "Qwen", "modes": ["online", "local"]},
    {"id": "Qwen/Qwen3-8B", "label": "Qwen 3 8B (Fast)", "family": "Qwen", "modes": ["online", "local"]},
    {"id": "Qwen/Qwen2.5-Coder-32B-Instruct", "label": "Qwen 2.5 Coder 32B (Polyglot Coding)", "family": "Qwen", "modes": ["online", "local"]},
    {"id": "Qwen/Qwen2.5-Coder-14B-Instruct", "label": "Qwen 2.5 Coder 14B", "family": "Qwen", "modes": ["online", "local"]},
    {"id": "Qwen/Qwen2.5-72B-Instruct", "label": "Qwen 2.5 72B Instruct (Online)", "family": "Qwen", "modes": ["online"]},
    {"id": "qwen2.5:14b-instruct-q4_K_M", "label": "Qwen 2.5 14B Instruct (Local Q4_K_M)", "family": "Qwen", "modes": ["local"]},
    {"id": "qwen2.5:32b-instruct-q4_K_M", "label": "Qwen 2.5 32B Instruct (Local Q4_K_M)", "family": "Qwen", "modes": ["local"]},
    # --- DeepSeek Family ---
    {"id": "openrouter/free", "label": "OpenRouter Auto-Free (Always Live Free Model)", "family": "OpenRouter", "modes": ["online"]},
    {"id": "openrouter/auto", "label": "OpenRouter Auto (Best Live Model)", "family": "OpenRouter", "modes": ["online"]},
    {"id": "deepseek-reasoner", "label": "DeepSeek R1 (Official API)", "family": "DeepSeek", "modes": ["online"]},
    {"id": "deepseek-chat", "label": "DeepSeek V3 (Fast Online)", "family": "DeepSeek", "modes": ["online"]},
    {"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "label": "DeepSeek R1 Distill Qwen 14B", "family": "DeepSeek", "modes": ["online", "local"]},
    # --- Meta Llama Family ---
    {"id": "meta-llama/Llama-4-Scout-17B-16E-Instruct", "label": "Llama 4 Scout (MoE Multimodal)", "family": "Llama", "modes": ["online", "local"]},
    {"id": "meta-llama/Llama-4-Maverick-17B-128E-Instruct", "label": "Llama 4 Maverick (Frontier MoE)", "family": "Llama", "modes": ["online"]},
    {"id": "llama-3.3-70b-versatile", "label": "Llama 3.3 70B Instruct", "family": "Llama", "modes": ["online"]},
    {"id": "meta-llama/Llama-3.1-8B-Instruct", "label": "Llama 3.1 8B Instruct", "family": "Llama", "modes": ["online", "local"]},
    # --- Google Gemini & Gemma ---
    {"id": "gemini-2.5-pro", "label": "Google Gemini 2.5 Pro (Online)", "family": "Google", "modes": ["online"]},
    {"id": "gemini-2.5-flash", "label": "Google Gemini 2.5 Flash (Fast Online)", "family": "Google", "modes": ["online"]},
    {"id": "google/gemma-3-27b-it", "label": "Gemma 3 27B Instruct", "family": "Google", "modes": ["online", "local"]},
    {"id": "google/gemma-3-12b-it", "label": "Gemma 3 12B Instruct", "family": "Google", "modes": ["online", "local"]},
    {"id": "google/gemma-3-4b-it", "label": "Gemma 3 4B (Ultra-Light)", "family": "Google", "modes": ["online", "local"]},
    # --- Anthropic Claude ---
    {"id": "anthropic/claude-sonnet-4", "label": "Claude Sonnet 4 (Online)", "family": "Claude", "modes": ["online"]},
    {"id": "anthropic/claude-3.7-sonnet", "label": "Claude 3.7 Sonnet (Online)", "family": "Claude", "modes": ["online"]},
    {"id": "anthropic/claude-3.5-haiku", "label": "Claude 3.5 Haiku (Fast Online)", "family": "Claude", "modes": ["online"]},
    # --- OpenAI ---
    {"id": "gpt-4.1", "label": "OpenAI GPT-4.1 (Online)", "family": "OpenAI", "modes": ["online"]},
    {"id": "gpt-4o", "label": "OpenAI GPT-4o (Online)", "family": "OpenAI", "modes": ["online"]},
    {"id": "gpt-4o-mini", "label": "OpenAI GPT-4o Mini (Fast Online)", "family": "OpenAI", "modes": ["online"]},
    {"id": "o3-mini", "label": "OpenAI o3-mini (Reasoning Online)", "family": "OpenAI", "modes": ["online"]},
    # --- Mistral & Codestral ---
    {"id": "mistralai/Mistral-Large-Instruct-2411", "label": "Mistral Large 2 (Online)", "family": "Mistral", "modes": ["online"]},
    {"id": "mistralai/Mistral-Small-3.1-24B-Instruct-2503", "label": "Mistral Small 3.1 24B", "family": "Mistral", "modes": ["online", "local"]},
    {"id": "mistralai/Codestral-25.01", "label": "Codestral 25.01 (Coding)", "family": "Mistral", "modes": ["online", "local"]},
    # --- xAI, Microsoft, BitNet, NVIDIA, Cohere, Kimi, GLM ---
    {"id": "x-ai/grok-3", "label": "xAI Grok 3 (Online)", "family": "xAI", "modes": ["online"]},
    {"id": "microsoft/phi-4", "label": "Microsoft Phi-4 14B", "family": "Microsoft", "modes": ["online", "local"]},
    {"id": "bitnet-b1.58-2B-4T-gguf", "label": "Microsoft BitNet b1.58 2B4T (1.58-Bit CPU)", "family": "BitNet", "modes": ["local"]},
    {"id": "nvidia/Llama-3.1-Nemotron-70B-Instruct", "label": "NVIDIA Nemotron 70B (Online)", "family": "NVIDIA", "modes": ["online"]},
    {"id": "CohereForAI/c4ai-command-r-plus", "label": "Cohere Command R+ (Online RAG)", "family": "Cohere", "modes": ["online"]},
    {"id": "moonshotai/Kimi-K2-Instruct", "label": "Moonshot Kimi K2 (Online)", "family": "Kimi", "modes": ["online"]},
    {"id": "THUDM/glm-4-9b-chat", "label": "Zhipu GLM-4 9B", "family": "GLM", "modes": ["online", "local"]},
)


class VeltnOnlineInferenceManager:
    """Zero-Download Online Cloud Inference manager: streams answers directly from online model hubs without local GGUF downloads."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "veltn_online_inference.json"
        self._cfg = self._load()

    def _default(self) -> dict[str, Any]:
        return {
            "enabled": False,
            "provider": "openrouter",
            "base_url": ONLINE_PROVIDERS["openrouter"]["base_url"],
            "model_id": ONLINE_PROVIDERS["openrouter"]["default_model"],
            "api_key": "",
        }

    def _load(self) -> dict[str, Any]:
        cfg = self._default()
        if self.config_path.is_file():
            try:
                d = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    cfg.update({k: v for k, v in d.items() if k in cfg})
            except Exception:
                pass
        return cfg

    def _save(self) -> None:
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.config_path)

    def get_public_status(self) -> dict[str, Any]:
        return {
            "enabled": bool(self._cfg.get("enabled")),
            "provider": self._cfg.get("provider", "openrouter"),
            "base_url": self._cfg.get("base_url", ""),
            "model_id": self._cfg.get("model_id", ""),
            "api_key_set": bool(self._cfg.get("api_key")),
            "providers": ONLINE_PROVIDERS,
            "catalog_count": len(UNIVERSAL_MODEL_CATALOG),
            "models": list(UNIVERSAL_MODEL_CATALOG),
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        if "enabled" in updates:
            self._cfg["enabled"] = bool(updates["enabled"])
        prov = str(updates.get("provider", self._cfg["provider"])).strip().lower()
        if prov in ONLINE_PROVIDERS:
            self._cfg["provider"] = prov
            if not updates.get("base_url") and ONLINE_PROVIDERS[prov]["base_url"]:
                self._cfg["base_url"] = ONLINE_PROVIDERS[prov]["base_url"]
        if updates.get("base_url"):
            self._cfg["base_url"] = str(updates["base_url"]).strip()
        if updates.get("model_id"):
            self._cfg["model_id"] = str(updates["model_id"]).strip()
        if updates.get("api_key"):
            self._cfg["api_key"] = str(updates["api_key"]).strip()
        self._save()
        return self.get_public_status()

    def is_ready(self) -> bool:
        return bool(self._cfg.get("enabled") and self._cfg.get("base_url") and self._cfg.get("model_id"))

    def _models_endpoint(self) -> str:
        base = str(self._cfg.get("base_url") or "").strip().rstrip("/")
        if "/chat/completions" in base:
            return base.split("/chat/completions", 1)[0] + "/models"
        return base + "/models"

    def fetch_live_models(self, prefer_free: bool = False, timeout: float = 10.0) -> list[str]:
        """Query the provider's live /models endpoint so retired/404 model IDs are auto-healed."""
        url = self._models_endpoint()
        if not url.startswith(("http://", "https://")):
            return []
        headers = {"Accept": "application/json", "User-Agent": f"Veltn-Core/{VERSION}"}
        if self._cfg.get("api_key"):
            headers["Authorization"] = f"Bearer {self._cfg['api_key']}"
        try:
            code, raw_b, _, _err = http_request(url, method="GET", headers=headers, timeout=timeout)
            if code != 200:
                return []
            data = json.loads(raw_b.decode("utf-8", errors="replace"))
            items = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
            ids = [str(m.get("id", "")).strip() for m in items if isinstance(m, dict) and m.get("id")]
            if prefer_free:
                free_ids = [i for i in ids if i.endswith(":free") or i == "openrouter/free"]
                if free_ids:
                    return free_ids[:40]
            return ids[:60]
        except Exception:
            return []

    def _post_chat(self, model_id: str, messages: list[dict[str, str]], timeout: float) -> tuple[int, dict[str, Any], str]:
        payload = json.dumps({
            "model": model_id,
            "messages": messages,
            "temperature": get_active_temperature(0.35),
        }).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "HTTP-Referer": "https://veltn.local",
            "X-Title": "Veltn Sovereign AI",
        }
        if self._cfg.get("api_key"):
            headers["Authorization"] = f"Bearer {self._cfg['api_key']}"
        code, raw_b, _, err_txt = http_request(self._cfg["base_url"], method="POST", headers=headers, data=payload, timeout=timeout)
        if code == 200:
            try:
                return 200, json.loads(raw_b.decode("utf-8", errors="replace")), ""
            except Exception as exc:
                return 200, {}, str(exc)
        return code, {}, err_txt[:300]

    def chat_complete(self, prompt: str, system_context: str = "", timeout: float = 45.0) -> dict[str, Any]:
        if not self.is_ready():
            return {"ok": False, "error": "Online Zero-Download Mode is not enabled or missing endpoint/model."}
        sys_budget = (system_context or "")[:10000]
        user_budget = (prompt or "")[:12000]
        messages: list[dict[str, str]] = []
        if sys_budget:
            messages.append({"role": "system", "content": sys_budget})
        messages.append({"role": "user", "content": user_budget})

        primary_model = str(self._cfg["model_id"]).strip()
        # Build automatic self-healing candidate list (if primary returns 400/404/429/502/503, auto-compact or switch to live model!)
        t0 = time.perf_counter()
        try:
            code, data, raw_err = self._post_chat(primary_model, messages, timeout)
            active_model = primary_model

            if code in (400, 413) and sys_budget:
                # Auto-retry with compact combined user message (for strict/small-context free models)
                compact_msg = [{"role": "user", "content": f"{sys_budget[:4200]}\n\nRequest:\n{user_budget[:4000]}"}]
                code, data, raw_err = self._post_chat(primary_model, compact_msg, timeout)
                if code == 200:
                    messages = compact_msg

            if code in (400, 404, 429, 502, 503):
                wants_free = (":free" in primary_model) or (self._cfg.get("provider") == "openrouter")
                fallbacks: list[str] = []
                if self._cfg.get("provider") == "openrouter":
                    fallbacks.extend(["openrouter/free", "openrouter/auto"])
                live_ids = self.fetch_live_models(prefer_free=wants_free, timeout=8.0)
                for lid in live_ids[:6]:
                    if lid != primary_model and lid not in fallbacks:
                        fallbacks.append(lid)
                for cand in fallbacks[:4]:
                    c_code, c_data, c_err = self._post_chat(cand, messages, timeout)
                    if c_code == 200:
                        code, data, raw_err = c_code, c_data, ""
                        active_model = cand
                        # Auto-heal saved config so future turns work immediately on first try!
                        self._cfg["model_id"] = cand
                        self._save()
                        break

            if code != 200:
                return {"ok": False, "error": f"HTTP {code}: {raw_err}"}

            choices = data.get("choices") or []
            text = ""
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                text = str(msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            if not text:
                return {"ok": False, "error": "Online provider returned an empty response."}
            return {
                "ok": True,
                "text": text,
                "provider": self._cfg["provider"],
                "model_id": active_model,
                "auto_healed_from": (primary_model if active_model != primary_model else ""),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def stream_complete(self, prompt: str, system_context: str = "") -> Iterator[str]:
        res = self.chat_complete(prompt, system_context=system_context)
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "Online Zero-Download inference failed."))
        yield res["text"]
