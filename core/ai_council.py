"""Multi-Provider AI Council: parallel querying, AI-to-AI collaboration, and best-answer selection (/core/ai_council.py)."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from core.backends import BackendUnavailableError, CloudGeminiBackend, LocalQuantizedBackend
from firewall.hallucination_shield import HallucinationShield
from firewall.supervisor import IndependentSupervisor, SupervisorViolation
from sandbox.executor import SandboxExecutor


@dataclass(frozen=True)
class ProviderSpec:
    provider_id: str
    display_name: str
    endpoint: str
    env_key: str
    protocol: str  # "gemini" | "openai" | "anthropic" | "local"
    default_model: str
    source_url: str


AI_PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        provider_id="gemini",
        display_name="Google Gemini",
        endpoint="https://generativelanguage.googleapis.com/v1beta/models",
        env_key="GEMINI_API_KEY",
        protocol="gemini",
        default_model="gemini-2.5-flash",
        source_url="https://aistudio.google.com/docs/models",
    ),
    ProviderSpec(
        provider_id="openai",
        display_name="OpenAI",
        endpoint="https://api.openai.com/v1/chat/completions",
        env_key="OPENAI_API_KEY",
        protocol="openai",
        default_model="gpt-4.1-mini",
        source_url="https://developers.openai.com/api/reference/overview",
    ),
    ProviderSpec(
        provider_id="anthropic",
        display_name="Anthropic Claude",
        endpoint="https://api.anthropic.com/v1/messages",
        env_key="ANTHROPIC_API_KEY",
        protocol="anthropic",
        default_model="claude-sonnet-4-5",
        source_url="https://platform.claude.com/docs/en/api/messages/create",
    ),
    ProviderSpec(
        provider_id="groq",
        display_name="Groq",
        endpoint="https://api.groq.com/openai/v1/chat/completions",
        env_key="GROQ_API_KEY",
        protocol="openai",
        default_model="llama-3.3-70b-versatile",
        source_url="https://console.groq.com/docs/api-reference",
    ),
    ProviderSpec(
        provider_id="openrouter",
        display_name="OpenRouter",
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        env_key="OPENROUTER_API_KEY",
        protocol="openai",
        default_model="qwen/qwen-2.5-coder-32b-instruct",
        source_url="https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion",
    ),
    ProviderSpec(
        provider_id="deepseek",
        display_name="DeepSeek",
        endpoint="https://api.deepseek.com/chat/completions",
        env_key="DEEPSEEK_API_KEY",
        protocol="openai",
        default_model="deepseek-chat",
        source_url="https://api-docs.deepseek.com/",
    ),
    ProviderSpec(
        provider_id="local_ollama",
        display_name="Local Ollama / llama.cpp",
        endpoint="http://127.0.0.1:11434/api/generate",
        env_key="OMNIEDGE_LOCAL_URL",
        protocol="local",
        default_model="qwen2.5-coder:3b",
        source_url="https://ollama.com/library/qwen2.5-coder:7b",
    ),
)


@dataclass(frozen=True)
class AgentOpinion:
    provider_id: str
    role: str
    ok: bool
    text: str
    score: float
    code_verified: bool
    error: Optional[str] = None


@dataclass(frozen=True)
class CouncilVerdict:
    prompt: str
    best_provider: str
    best_response: str
    opinions: tuple[AgentOpinion, ...]


class AICouncil:
    """Queries multiple AI APIs concurrently, evaluates code in Sandbox, and selects the best result."""

    CODE_BLOCK_RE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL | re.IGNORECASE)

    def __init__(
        self,
        supervisor: IndependentSupervisor,
        shield: HallucinationShield,
        sandbox: SandboxExecutor,
        custom_callers: Optional[dict[str, Callable[[str, str], str]]] = None,
    ) -> None:
        self._supervisor = supervisor
        self._shield = shield
        self._sandbox = sandbox
        self._custom_callers = custom_callers or {}

    def list_providers(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in AI_PROVIDERS:
            configured = bool(os.environ.get(p.env_key, "").strip()) or (p.provider_id in self._custom_callers)
            out.append(
                {
                    "provider_id": p.provider_id,
                    "display_name": p.display_name,
                    "endpoint": p.endpoint,
                    "env_key": p.env_key,
                    "configured": configured,
                    "default_model": p.default_model,
                    "source_url": p.source_url,
                }
            )
        return out

    def _call_provider(self, spec: ProviderSpec, system_role: str, prompt: str) -> str:
        if spec.provider_id in self._custom_callers:
            return self._custom_callers[spec.provider_id](system_role, prompt)

        full_prompt = f"[AI-Agent Role: {system_role}]\n{prompt}"

        if spec.protocol == "local":
            return LocalQuantizedBackend().generate(full_prompt).text

        domain = urlparse(spec.endpoint).hostname
        self._supervisor.check_network_access(domain)
        api_key = os.environ.get(spec.env_key, "").strip()
        if not api_key:
            raise BackendUnavailableError(f"{spec.env_key} is not set")

        if spec.protocol == "gemini":
            return CloudGeminiBackend(api_key=api_key, model=spec.default_model).generate(full_prompt).text

        if spec.protocol == "openai":
            body = json.dumps(
                {
                    "model": spec.default_model,
                    "messages": [
                        {"role": "system", "content": system_role},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                spec.endpoint,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()

        if spec.protocol == "anthropic":
            body = json.dumps(
                {
                    "model": spec.default_model,
                    "max_tokens": 1024,
                    "system": system_role,
                    "messages": [{"role": "user", "content": prompt}],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                spec.endpoint,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2026-10-21",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return "".join(str(b.get("text", "")) for b in data.get("content", [])).strip()

        raise BackendUnavailableError(f"Unsupported protocol: {spec.protocol}")

    def _score_response(self, text: str, verify_code: bool) -> tuple[float, bool]:
        shield_res = self._shield.verify(text, risk_tier="medium")
        score = shield_res.confidence
        code_ok = False
        if verify_code:
            blocks = self.CODE_BLOCK_RE.findall(text)
            if blocks:
                sbx = self._sandbox.run_python(blocks[0])
                if sbx.allowed and sbx.exit_code == 0:
                    code_ok = True
                    score += 0.5
                else:
                    score -= 0.4
        return round(score, 3), code_ok

    def ask_council(
        self,
        prompt: str,
        provider_ids: Optional[list[str]] = None,
        verify_code: bool = True,
    ) -> CouncilVerdict:
        """Query multiple AI providers in parallel, verify code in Sandbox, and pick the highest-scoring answer."""
        self._supervisor.verify_integrity()
        roles = ("Architect", "Senior Coder", "Security Reviewer", "Optimizer")
        selected = [
            p for p in AI_PROVIDERS if provider_ids is None or p.provider_id in provider_ids
        ]

        opinions: list[AgentOpinion] = []

        def _worker(idx: int, spec: ProviderSpec) -> AgentOpinion:
            role = roles[idx % len(roles)]
            try:
                text = self._call_provider(spec, role, prompt)
                score, code_ok = self._score_response(text, verify_code=verify_code)
                return AgentOpinion(
                    provider_id=spec.provider_id,
                    role=role,
                    ok=True,
                    text=text,
                    score=score,
                    code_verified=code_ok,
                )
            except (BackendUnavailableError, SupervisorViolation, urllib.error.URLError, KeyError, ValueError) as exc:
                return AgentOpinion(
                    provider_id=spec.provider_id,
                    role=role,
                    ok=False,
                    text="",
                    score=-1.0,
                    code_verified=False,
                    error=str(exc),
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(selected)))) as pool:
            futures = [pool.submit(_worker, i, spec) for i, spec in enumerate(selected)]
            for fut in concurrent.futures.as_completed(futures):
                opinions.append(fut.result())

        successful = [o for o in opinions if o.ok]
        if not successful:
            best = AgentOpinion("local_ollama", "Fallback", True, LocalQuantizedBackend().generate(prompt).text, 0.5, False)
            opinions.append(best)
        else:
            successful.sort(key=lambda o: (o.code_verified, o.score, len(o.text)), reverse=True)
            best = successful[0]

        self._supervisor.record_audit(
            "ai_council_verdict",
            {"best_provider": best.provider_id, "agents_queried": len(selected), "agents_ok": len(successful)},
        )
        return CouncilVerdict(
            prompt=prompt,
            best_provider=best.provider_id,
            best_response=best.text,
            opinions=tuple(opinions),
        )
