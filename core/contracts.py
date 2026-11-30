"""Unified task lifecycle states, error codes, runtime capabilities, and agent/work contracts (/core/contracts.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


class TaskStatus:
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_INPUT = "awaiting_input"
    PAUSED = "paused"
    PARTIALLY_COMPLETED = "partially_completed"
    PARTIAL = "partially_completed"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    BLOCKED = "blocked"
    MODEL_UNAVAILABLE = "model_unavailable"
    ISOLATION_UNAVAILABLE = "isolation_unavailable"
    UNSUPPORTED = "unsupported"
    UNAVAILABLE = "unavailable"
    VERIFICATION_FAILED = "verification_failed"


class ErrorCode:
    NONE = None
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    PROVIDER_OFFLINE = "PROVIDER_OFFLINE"
    ISOLATION_UNAVAILABLE = "ISOLATION_UNAVAILABLE"
    POLICY_BLOCKED = "POLICY_BLOCKED"
    INVALID_INPUT = "INVALID_INPUT"
    EXECUTION_TIMEOUT = "EXECUTION_TIMEOUT"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    FORBIDDEN = "FORBIDDEN"
    RATE_LIMITED = "RATE_LIMITED"
    TOOL_UNAVAILABLE = "TOOL_UNAVAILABLE"
    TOOL_ERROR = "TOOL_ERROR"
    UNSUPPORTED = "UNSUPPORTED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    CIRCULAR_DEPENDENCY = "CIRCULAR_DEPENDENCY"
    STALE_CANDIDATE = "STALE_CANDIDATE"


@dataclass(frozen=True)
class VerificationEvidence:
    verified: bool
    method: str  # "none" | "sympy_substitution" | "sympy_differentiation" | "residual_check" | "independent_tests" | "tool_output" | "review_check"
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UsageMetrics:
    model_load_ms: float = 0.0
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    tokens_per_sec: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    peak_ram_mb: float = 0.0
    peak_vram_mb: float = 0.0
    cold_run: bool = False


@dataclass(frozen=True)
class RuntimeCapabilities:
    text: bool = True
    streaming: bool = True
    structured_output: bool = False
    tool_calling: bool = False
    vision: bool = False
    embeddings: bool = False


@dataclass(frozen=True)
class UnifiedTaskResult:
    status: str
    accepted: bool
    message: str
    error_code: Optional[str] = None
    requested_model: Optional[str] = None
    actual_model: Optional[str] = None
    actual_backend: Optional[str] = None
    execution_device: str = "local"
    tool_used: Optional[str] = None
    fallback_reason: Optional[str] = None
    verification: VerificationEvidence = field(
        default_factory=lambda: VerificationEvidence(verified=False, method="none", summary="Unverified")
    )
    artifacts: tuple[str, ...] = ()
    usage: UsageMetrics = field(default_factory=UsageMetrics)
    data: dict[str, Any] = field(default_factory=dict)


class RoutingReason:
    """Structured routing decision reason codes for observability and aggregation."""
    OFFLINE_OR_POLICY = "offline_or_policy"
    LOW_COMPLEXITY_LOCAL = "low_complexity_local"
    LOCAL_READY_PREFERRED = "local_ready_preferred"
    HIGH_COMPLEXITY_CLOUD = "high_complexity_cloud"
    MULTIMODAL_CLOUD = "multimodal_cloud"
    CLOUD_ERROR_LOCAL_FALLBACK = "cloud_error_local_fallback"
    AUTOROUTER_STRATEGY = "autorouter_strategy"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RoutingDecision:
    """Canonical unified routing decision shared across HybridRouter, AutoRouter, and Fusion."""
    target_backend: str  # "cloud_gemini" | "local_quantized" | "online_provider"
    requested_model: str
    reason: str
    fallback_used: bool
    reason_code: str = RoutingReason.UNKNOWN
    request_id: str = ""
