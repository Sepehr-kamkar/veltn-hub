"""Real cloud (Gemini REST API) and local quantized (Ollama / llama.cpp) backends with truthful errors & streaming."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from core.veltn_autorouter import get_active_temperature
from typing import Any, Iterator, Optional
from urllib.parse import urlparse

from core.inference_daemon import LocalInferenceDaemon, detect_running_local_server
from core.model_registry import ModelRegistry
from core.multilingual import detect_language


def final_answer_text(text: str) -> str:
    """Remove marked reasoning and fenced code from answer-only chat."""
    text = re.sub(r"<think(?:\s[^>]*)?>.*?(?:</think>|\Z)", "", text, flags=re.I | re.S)
    return re.sub(r"(?ms)^\s*(?:```|~~~)[^\n]*\n.*?(?:^\s*(?:```|~~~)\s*$|\Z)", "", text).strip()


def _format_chatml_prompt(system_text: str, user_text: str) -> str:
    """Format prompt in ChatML (<|im_start|>...<|im_end|>) for Qwen2.5/Instruct GGUF models."""
    return (
        f"<|im_start|>system\n{system_text.strip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _llama_answer(stdout: str) -> str:
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", stdout).replace("\r", "")
    if re.search(r"(?m)^build\s*:", text) and "available commands:" in text:
        text = re.sub(r"(?s)\A.*?available commands:\n(?:[ \t]+/[^\n]*\n)+\s*", "", text, count=1)
    text = re.sub(r"(?m)^\s*\[(?: Prompt| Generation| Prompt processing)[^\n]*$", "", text)
    text = re.sub(r"(?:\[end of text\]|<\|im_end\|>|<\|endoftext\|>)", "", text, flags=re.I)
    return re.sub(r"(?mi)^\s*(?:exiting\.\.\.|bye!)\s*$", "", text).strip()


class BackendUnavailableError(RuntimeError):
    """Raised when a backend cannot serve a request (missing key, offline, or server down)."""


@dataclass(frozen=True)
class HealthStatus:
    healthy: bool
    runtime: str
    endpoint: str
    models: tuple[str, ...] = ()
    detail: str = ""


@dataclass
class CancellationToken:
    cancelled: bool = False


@dataclass(frozen=True)
class ModelResponse:
    backend: str
    model_id: str
    text: str
    tokens_used: int
    cost_usd: float
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    tokens_per_sec: float = 0.0
    cold_run: bool = False
    base_revision: str = ""
    adapter_digest: str = ""
    quantization: str = ""
    context_length: int = 0
    runtime: str = ""
    active_slot: str = ""
    fallback_detected: bool = False


class CloudGeminiBackend:
    """Real Google Gemini REST API adapter (text, streaming SSE, multimodal)."""

    API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        registry: Optional[ModelRegistry] = None,
        timeout_seconds: int = 25,
    ) -> None:
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self._explicit_model = model or os.environ.get("OMNIEDGE_GEMINI_MODEL", "")
        self._registry = registry
        self._timeout = timeout_seconds

    @property
    def model_id(self) -> str:
        if self._explicit_model:
            return self._explicit_model
        if self._registry is not None:
            return self._registry.active_cloud_id
        return "gemini-2.5-flash"

    def _post_generate(self, parts: list[dict[str, Any]]) -> ModelResponse:
        if not self._api_key:
            raise BackendUnavailableError("GEMINI_API_KEY is not configured.")

        active_model = self.model_id
        url = f"{self.API_BASE}/{active_model}:generateContent?key={self._api_key}"
        payload = json.dumps(
            {
                "contents": [{"parts": parts}],
                "generationConfig": {"temperature": get_active_temperature(0.2)},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            raise BackendUnavailableError(f"Gemini API request failed: {exc}") from exc

        candidates = data.get("candidates", [])
        if not candidates:
            raise BackendUnavailableError("Gemini API returned no candidates.")
        out_parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in out_parts).strip()

        usage = data.get("usageMetadata", {})
        prompt_tokens = int(usage.get("promptTokenCount", 0))
        output_tokens = int(usage.get("candidatesTokenCount", 0))
        total_tokens = int(usage.get("totalTokenCount", prompt_tokens + output_tokens))
        cost_usd = round((prompt_tokens * 0.00000015) + (output_tokens * 0.0000006), 6)

        return ModelResponse(
            backend="cloud_gemini",
            model_id=active_model,
            text=text,
            tokens_used=total_tokens,
            cost_usd=cost_usd,
        )

    def generate(self, prompt: str, context: str = "") -> ModelResponse:
        lang = detect_language(prompt)
        lang_rule = lang.system_instruction()
        full_prompt = (
            f"{lang_rule}\n\nContext:\n{context}\n\nUser:\n{prompt}"
            if context
            else f"{lang_rule}\n\nUser:\n{prompt}"
        )
        return self._post_generate([{"text": full_prompt}])

    def stream_generate(self, prompt: str, context: str = "") -> Iterator[str]:
        if not self._api_key:
            raise BackendUnavailableError("GEMINI_API_KEY is not configured.")
        lang = detect_language(prompt)
        sys_msg = f"{lang.system_instruction()}\n\n{context}".strip() if context else lang.system_instruction()
        full_prompt = f"{sys_msg}\n\n{prompt}"
        url = f"{self.API_BASE}/{self.model_id}:streamGenerateContent?alt=sse&key={self._api_key}"
        payload = json.dumps({"contents": [{"parts": [{"text": full_prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = json.loads(line[5:].strip())
                    for cand in data.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            chunk = str(part.get("text", ""))
                            if chunk:
                                yield chunk
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            raise BackendUnavailableError(f"Gemini stream failed: {exc}") from exc

    def generate_multimodal(self, prompt: str, mime_type: str, base64_data: str) -> ModelResponse:
        lang = detect_language(prompt)
        return self._post_generate(
            [
                {"text": f"{lang.system_instruction()}\n\n{prompt}"},
                {"inline_data": {"mime_type": mime_type, "data": base64_data}},
            ]
        )



def _auto_resolve_setup_state(state_path: Optional[Path] = None) -> tuple[str, str, str]:
    """Return the runtime and model recorded by successful first-launch setup."""
    if state_path is None:
        from core.runtime_paths import resolve_per_user_locations
        state_path = resolve_per_user_locations()["setup_state_path"]
    try:
        state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return "", "", ""
    if not isinstance(state, dict):
        return "", "", ""
    previous = state.get("previous_healthy")
    candidates = []
    if state.get("model_ready"):
        candidates.append((state.get("actual_runtime") or state.get("runtime_path"), state.get("model_path")))
    if isinstance(previous, dict):
        candidates.append((previous.get("runtime"), previous.get("model_path")))
    for saved_binary, saved_model in candidates:
        binary, model = str(saved_binary or ""), str(saved_model or "")
        if model.startswith("reused:") and os.path.basename(binary).lower() in {"ollama", "ollama.exe"}:
            return "http://127.0.0.1:11434/api/generate", "", model
        if os.path.isfile(binary) and os.path.isfile(model):
            return "", binary, model
    return "", "", ""


class LocalQuantizedBackend:
    """Connects to a real local Ollama / llama-server HTTP endpoint or llama-cli binary; fails honestly if none is active."""

    def __init__(
        self,
        local_url: Optional[str] = None,
        local_bin: Optional[str] = None,
        model_path: Optional[str] = None,
        registry: Optional[ModelRegistry] = None,
        timeout_seconds: int = 180,
        model_lab: Any = None,
        setup_state_path: Optional[Path] = None,
        max_tokens: int = 1024,
        context_size: Optional[int] = None,
    ) -> None:
        self._local_url = local_url or os.environ.get("OMNIEDGE_LOCAL_URL", "")
        self._local_bin = local_bin or os.environ.get("OMNIEDGE_LOCAL_BIN", "")
        self._model_path = model_path or os.environ.get("OMNIEDGE_LOCAL_MODEL", "")
        self._registry = registry
        self._timeout = timeout_seconds
        self._model_lab = model_lab
        self._setup_state_path = setup_state_path
        self._max_tokens = max_tokens
        self._context_size = context_size if context_size is not None else (4096 if setup_state_path else None)
        self._daemon = LocalInferenceDaemon()
        self._use_persistent_daemon = os.environ.get('VELTN_PERSISTENT_SERVER', '1') != '0'

    def active_serving_artifact(self) -> Optional[dict[str, Any]]:
        if self._model_lab is not None and hasattr(self._model_lab, "get_serving_model"):
            return self._model_lab.get_serving_model("default")
        return None

    @property
    def model_id(self) -> str:
        serving = self.active_serving_artifact()
        if serving:
            return str(serving.get("artifact_id") or Path_name(serving["artifact_path"]))
        env_name = os.environ.get("OMNIEDGE_LOCAL_MODEL_NAME", "").strip()
        if env_name:
            return env_name
        if self._model_path:
            return Path_name(self._model_path)
        if not self._local_url:
            _, _, setup_model = _auto_resolve_setup_state(self._setup_state_path)
            if setup_model:
                return setup_model.removeprefix("reused:") if setup_model.startswith("reused:") else Path_name(setup_model)
        if self._registry is not None:
            return self._registry.active_local_id
        return "gemma3:4b"

    def generate(self, prompt: str, context: str = "") -> ModelResponse:
        lang = detect_language(prompt)
        sys_msg = f"{lang.system_instruction()}\n\n{context}".strip() if context else lang.system_instruction()
        full_prompt = _format_chatml_prompt(sys_msg, prompt)

        if self._local_url:
            parsed = urlparse(self._local_url)
            if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise BackendUnavailableError(f"Local URL must bind to localhost, got: {parsed.hostname}")
            return self._call_local_http(self._local_url, full_prompt, sys_msg=sys_msg, user_msg=prompt)

        serving = self.active_serving_artifact()
        resolved_model_path = serving["artifact_path"] if serving else self._model_path
        resolved_bin = self._local_bin
        if not (resolved_bin and resolved_model_path):
            auto_url, auto_bin, auto_model = _auto_resolve_setup_state(self._setup_state_path)
            if auto_url and not (resolved_bin or resolved_model_path):
                return self._call_local_http(auto_url, full_prompt, model_id=auto_model.removeprefix("reused:"))
            resolved_bin = resolved_bin or auto_bin
            resolved_model_path = resolved_model_path or (auto_model if not auto_url else "")
        if resolved_bin and resolved_model_path and (shutil.which(resolved_bin) or os.path.isfile(resolved_bin)):
            if self._use_persistent_daemon:
                srv_info = self._daemon.ensure_started(
                    binary_hint=resolved_bin,
                    model_path=resolved_model_path,
                    context_size=self._context_size or 8192,
                )
                if srv_info is not None:
                    return self._call_local_http(srv_info.base_url, full_prompt, model_id=srv_info.model_id)
            return self._call_local_cli(resolved_bin, resolved_model_path, full_prompt)
        if not self._setup_state_path:
            detected = detect_running_local_server()
            if detected is not None:
                return self._call_local_http(detected.base_url, full_prompt, model_id=detected.model_id)

        raise BackendUnavailableError(
            f"Local runtime or model is unavailable. Check Setup Diagnostics for the active profile "
            f"({self._setup_state_path})." if self._setup_state_path else
            "No local inference runtime is configured or reachable (set OMNIEDGE_LOCAL_URL or OMNIEDGE_LOCAL_BIN)."
        )

    def _stream_http(self, url: str, full_prompt: str, model_id: Optional[str] = None, sys_msg: str = "", user_msg: str = "") -> Iterator[str]:
        parsed = urlparse(url)
        if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise BackendUnavailableError(f"Local URL must bind to localhost, got: {parsed.hostname}")
        active_model = model_id or self.model_id
        if "/v1/chat/completions" in url:
            body = {
                "model": active_model,
                "messages": ([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}] if user_msg else [{"role": "user", "content": full_prompt}]),
                "max_tokens": self._max_tokens,
                "temperature": get_active_temperature(0.3),
                "stream": True,
                "cache_prompt": True,
            }
        elif "/api/generate" in url:
            body = {"model": active_model, "prompt": full_prompt, "stream": True}
        else:
            body = {"prompt": full_prompt, "n_predict": self._max_tokens, "stream": True, "cache_prompt": True}
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        payload_str = line[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        data = json.loads(payload_str)
                        choices = data.get("choices")
                        if isinstance(choices, list) and choices:
                            delta = choices[0].get("delta") or {}
                            chunk = str(delta.get("content") or choices[0].get("text") or "")
                        else:
                            chunk = str(data.get("response") or data.get("content") or "")
                    else:
                        data = json.loads(line)
                        chunk = str(data.get("response") or data.get("content") or "")
                    if chunk:
                        yield chunk
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            raise BackendUnavailableError(f"Local stream failed: {exc}") from exc

    def stream_generate(self, prompt: str, context: str = "") -> Iterator[str]:
        lang = detect_language(prompt)
        sys_msg = f"{lang.system_instruction()}\n\n{context}".strip() if context else lang.system_instruction()
        full_prompt = _format_chatml_prompt(sys_msg, prompt)
        if self._local_url:
            yield from self._stream_http(self._local_url, full_prompt, sys_msg=sys_msg, user_msg=prompt)
            return
        serving = self.active_serving_artifact()
        resolved_model_path = serving["artifact_path"] if serving else self._model_path
        resolved_bin = self._local_bin
        if not (resolved_bin and resolved_model_path):
            auto_url, auto_bin, auto_model = _auto_resolve_setup_state(self._setup_state_path)
            if auto_url and not (resolved_bin or resolved_model_path):
                yield from self._stream_http(auto_url, full_prompt, model_id=auto_model.removeprefix("reused:"), sys_msg=sys_msg, user_msg=prompt)
                return
            resolved_bin = resolved_bin or auto_bin
            resolved_model_path = resolved_model_path or (auto_model if not auto_url else "")
        if resolved_bin and resolved_model_path and (shutil.which(resolved_bin) or os.path.isfile(resolved_bin)) and self._use_persistent_daemon:
            srv_info = self._daemon.ensure_started(
                binary_hint=resolved_bin,
                model_path=resolved_model_path,
                context_size=self._context_size or 8192,
            )
            if srv_info is not None:
                yield from self._stream_http(srv_info.base_url, full_prompt, model_id=srv_info.model_id, sys_msg=sys_msg, user_msg=prompt)
                return
        resp = self.generate(prompt, context=context)
        yield resp.text

    def _call_local_http(self, url: str, full_prompt: str, model_id: Optional[str] = None, sys_msg: str = "", user_msg: str = "") -> ModelResponse:
        active_model = model_id or self.model_id
        if "/v1/chat/completions" in url:
            body = {
                "model": active_model,
                "messages": ([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}] if user_msg else [{"role": "user", "content": full_prompt}]),
                "max_tokens": self._max_tokens,
                "temperature": get_active_temperature(0.3),
                "stream": False,
                "cache_prompt": True,
            }
        elif "/api/generate" in url:
            body = {"model": active_model, "prompt": full_prompt, "stream": False}
        else:
            body = {"prompt": full_prompt, "n_predict": self._max_tokens, "cache_prompt": True}
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            raise BackendUnavailableError(f"Local HTTP server error: {exc}") from exc

        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            text = str((choices[0].get("message") or {}).get("content") or choices[0].get("text") or "").strip()
        else:
            text = str(data.get("response") or data.get("content") or "").strip()
        if not text:
            raise BackendUnavailableError("Local HTTP server returned empty response.")
        serving = self.active_serving_artifact()
        meta = (serving or {}).get("metadata", {})
        reported_model = str(data.get("model") or active_model)
        fallback_detected = bool(serving and reported_model != active_model)
        return ModelResponse(
            backend="local_quantized",
            model_id=reported_model,
            text=text,
            tokens_used=0,
            cost_usd=0.0,
            base_revision=str(meta.get("base_revision", "")),
            adapter_digest=str((serving or {}).get("sha256", "")),
            quantization=str(meta.get("quantization", "")),
            context_length=int(meta.get("context_length", 0) or 0),
            runtime=str(meta.get("runtime", "ollama_or_llama_http")),
            active_slot="default" if serving else "",
            fallback_detected=fallback_detected,
        )

    def check_health(self) -> HealthStatus:
        if self._local_url:
            parsed = urlparse(self._local_url)
            if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                return HealthStatus(False, "local_http", self._local_url, detail="Non-localhost URL rejected.")
            base = f"{parsed.scheme}://{parsed.netloc}"
            probe_url = f"{base}/api/tags" if "/api/generate" in self._local_url else f"{base}/health"
            try:
                with urllib.request.urlopen(urllib.request.Request(probe_url, method="GET"), timeout=2) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                    models = tuple(str(m.get("name", "")) for m in raw.get("models", []) if m.get("name"))
                    return HealthStatus(True, "ollama_or_llama_http", base, models=models, detail="Reachable")
            except Exception as exc:
                return HealthStatus(False, "ollama_or_llama_http", base, detail=str(exc))
        if self._local_bin and shutil.which(self._local_bin):
            return HealthStatus(True, "llama_cli", self._local_bin, models=(self.model_id,), detail="Binary available")
        return HealthStatus(False, "none", "", detail="No local runtime configured.")

    def _call_local_cli(self, binary: str, model_path: str, full_prompt: str) -> ModelResponse:
        completion = Path(binary).with_name("llama-completion" + Path(binary).suffix)
        use_completion = Path(binary).stem.lower() == "llama-cli" and completion.is_file()
        executable = str(completion) if use_completion else binary
        args = [executable, "-m", model_path, "-p", full_prompt, "-n", str(self._max_tokens), "--temp", "0.3", "--repeat-penalty", "1.1", "--no-display-prompt"]
        if self._context_size is not None:
            args += ["-c", str(self._context_size)]
        if Path(binary).stem.lower() == "llama-cli":
            args += ["--no-conversation"] if use_completion else ["--single-turn", "--simple-io"]
        try:
            proc = subprocess.run(
                args,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise BackendUnavailableError(f"Local inference timed out after {self._timeout} seconds.") from exc
        except OSError as exc:
            raise BackendUnavailableError(f"Local runtime could not start (OS error {exc.errno}).") from exc
        answer = _llama_answer(proc.stdout)
        if proc.returncode != 0 or not answer:
            raise BackendUnavailableError(f"Local runtime produced no usable answer (exit {proc.returncode}).")
        serving = self.active_serving_artifact()
        meta = (serving or {}).get("metadata", {})
        return ModelResponse(
            backend="local_quantized",
            model_id=self.model_id,
            text=answer,
            tokens_used=0,
            cost_usd=0.0,
            base_revision=str(meta.get("base_revision", "")),
            adapter_digest=str((serving or {}).get("sha256", "")),
            quantization=str(meta.get("quantization", "")),
            context_length=int(meta.get("context_length", 0) or 0),
            runtime=str(meta.get("runtime", "llama.cpp")),
            active_slot="default" if serving else "",
            fallback_detected=False,
        )


    def close(self) -> None:
        self._daemon.stop()


def Path_name(p: str) -> str:
    return os.path.basename(p)


class OpenAICompatibleBackend:
    """Adapter for configurable OpenAI-compatible endpoints (vLLM, LM Studio, llama.cpp /v1, OpenAI)."""

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        model: str = "gpt-4o-mini",
        timeout_seconds: int = 30,
    ) -> None:
        self._base_url = (base_url or os.environ.get("OMNIEDGE_OPENAI_BASE_URL", "")).rstrip("/")
        self._api_key = api_key or os.environ.get("OMNIEDGE_OPENAI_API_KEY", "")
        self._model = model
        self._timeout = timeout_seconds

    @property
    def model_id(self) -> str:
        return self._model

    def check_health(self) -> HealthStatus:
        if not self._base_url:
            return HealthStatus(False, "openai_compatible", "", detail="Base URL not configured.")
        req = urllib.request.Request(f"{self._base_url}/models", method="GET")
        if self._api_key:
            req.add_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = tuple(str(m.get("id", "")) for m in data.get("data", []) if m.get("id"))
                return HealthStatus(True, "openai_compatible", self._base_url, models=models, detail="OK")
        except Exception as exc:
            return HealthStatus(False, "openai_compatible", self._base_url, detail=str(exc))

    def generate(self, prompt: str, context: str = "") -> ModelResponse:
        if not self._base_url:
            raise BackendUnavailableError("OMNIEDGE_OPENAI_BASE_URL is not configured.")
        import time as _t
        t0 = _t.perf_counter()
        messages = []
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": prompt})
        payload = json.dumps({"model": self._model, "messages": messages, "temperature": get_active_temperature(0.2)}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(f"{self._base_url}/chat/completions", data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise BackendUnavailableError(f"OpenAI-compatible request failed: {exc}") from exc
        choices = data.get("choices", [])
        if not choices:
            raise BackendUnavailableError("OpenAI-compatible API returned no choices.")
        text = str(choices[0].get("message", {}).get("content", "")).strip()
        usage = data.get("usage", {})
        tokens = int(usage.get("total_tokens", 0))
        elapsed_ms = round((_t.perf_counter() - t0) * 1000.0, 2)
        return ModelResponse(
            backend="openai_compatible",
            model_id=self._model,
            text=text,
            tokens_used=tokens,
            cost_usd=0.0,
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
        )
