"""Hybrid model router with authoritative model selection and truthful fallback/unavailability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Protocol
import uuid

from core.contracts import RoutingDecision, RoutingReason

from core.backends import (
    BackendUnavailableError,
    CloudGeminiBackend,
    LocalQuantizedBackend,
    ModelResponse,
)
from core.model_registry import ModelRegistry
from firewall.supervisor import IndependentSupervisor


@dataclass(frozen=True)
class RoutingRequest:
    prompt: str
    complexity: str = "auto"  # "low", "medium", "high", "auto"
    requires_multimodal: bool = False
    max_latency_ms: int = 5000
    is_offline: bool = False
    estimated_tokens: int = 1000
    estimated_cost_usd: float = 0.002
    request_id: str = ""




class ModelBackend(Protocol):
    @property
    def model_id(self) -> str: ...
    def generate(self, prompt: str, context: str = "") -> ModelResponse: ...


class HybridRouter:
    """Routes tasks between cloud Gemini API and local quantized execution."""

    HIGH_COMPLEXITY_HINTS = ("architecture", "refactor", "design", "prove", "analyze", "معماری", "تحلیل", "بهینه‌سازی")

    def __init__(
        self,
        supervisor: IndependentSupervisor,
        registry: ModelRegistry | None = None,
        local_backend: ModelBackend | None = None,
        cloud_backend: ModelBackend | None = None,
        model_lab: Any = None,
    ) -> None:
        self._supervisor = supervisor
        self._registry = registry or ModelRegistry()
        self._local = local_backend or LocalQuantizedBackend(registry=self._registry, model_lab=model_lab)
        self._cloud = cloud_backend or CloudGeminiBackend(registry=self._registry)

    def decide(self, req: RoutingRequest) -> RoutingDecision:
        self._supervisor.verify_integrity()
        req_id = req.request_id or uuid.uuid4().hex[:12]
        complexity = req.complexity
        if complexity == "auto":
            lowered = req.prompt.lower()
            if req.requires_multimodal or len(req.prompt) > 300 or any(h in lowered for h in self.HIGH_COMPLEXITY_HINTS):
                complexity = "high"
            else:
                complexity = "low"

        if req.is_offline or not self._supervisor.policy.allow_network:
            return RoutingDecision(
                target_backend="local_quantized",
                requested_model=self._local.model_id,
                reason="Offline mode or network disabled by deployment policy.",
                fallback_used=True,
                reason_code=RoutingReason.OFFLINE_OR_POLICY,
                request_id=req_id,
            )

        if complexity == "high" and req.max_latency_ms >= 1500:
            if self._supervisor.authorize_cloud_usage(req.estimated_tokens, req.estimated_cost_usd):
                return RoutingDecision(
                    target_backend="cloud_gemini",
                    requested_model=self._cloud.model_id,
                    reason="High-complexity task within cloud budget.",
                    fallback_used=False,
                    reason_code=RoutingReason.MULTIMODAL_CLOUD if req.requires_multimodal else RoutingReason.HIGH_COMPLEXITY_CLOUD,
                    request_id=req_id,
                )
            return RoutingDecision(
                target_backend="local_quantized",
                requested_model=self._local.model_id,
                reason="Cloud budget exhausted; falling back to local quantized model.",
                fallback_used=True,
                reason_code=RoutingReason.CLOUD_ERROR_LOCAL_FALLBACK,
                request_id=req_id,
            )

        return RoutingDecision(
            target_backend="local_quantized",
            requested_model=self._local.model_id,
            reason="Low-complexity or low-latency task routed locally.",
            fallback_used=False,
            reason_code=RoutingReason.LOW_COMPLEXITY_LOCAL,
            request_id=req_id,
        )

    def execute(self, req: RoutingRequest, context: str = "") -> tuple[RoutingDecision, ModelResponse]:
        decision = self.decide(req)
        if decision.target_backend == "cloud_gemini":
            try:
                self._supervisor.check_network_access("generativelanguage.googleapis.com")
                resp = self._cloud.generate(req.prompt, context=context)
                self._supervisor.record_cloud_usage(resp.tokens_used, resp.cost_usd)
                return decision, resp
            except BackendUnavailableError as exc:
                self._supervisor.record_audit("cloud_fallback_triggered", {"reason": str(exc)})
                fallback_decision = RoutingDecision(
                    target_backend="local_quantized",
                    requested_model=self._local.model_id,
                    reason=f"Cloud unavailable ({exc}); fell back to local quantized engine.",
                    fallback_used=True,
                )
                resp = self._local.generate(req.prompt, context=context)
                return fallback_decision, resp

        resp = self._local.generate(req.prompt, context=context)
        return decision, resp

    def stream(self, req: RoutingRequest, context: str = "") -> tuple[RoutingDecision, Iterator[str]]:
        decision = self.decide(req)
        if decision.target_backend == "cloud_gemini" and hasattr(self._cloud, "stream_generate"):
            try:
                self._supervisor.check_network_access("generativelanguage.googleapis.com")
                return decision, self._cloud.stream_generate(req.prompt, context=context)  # type: ignore[attr-defined]
            except BackendUnavailableError as exc:
                fallback_decision = RoutingDecision(
                    target_backend="local_quantized",
                    requested_model=self._local.model_id,
                    reason=f"Cloud stream unavailable ({exc}); fell back to local.",
                    fallback_used=True,
                )
                if hasattr(self._local, "stream_generate"):
                    return fallback_decision, self._local.stream_generate(req.prompt, context=context)  # type: ignore[attr-defined]
                return fallback_decision, iter([self._local.generate(req.prompt, context=context).text])

        if hasattr(self._local, "stream_generate"):
            return decision, self._local.stream_generate(req.prompt, context=context)  # type: ignore[attr-defined]
        return decision, iter([self._local.generate(req.prompt, context=context).text])
