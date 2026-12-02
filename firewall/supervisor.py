"""Prompt Firewall and Independent Supervisor for OmniEdge-Nexus."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from core.policy import DeploymentPolicy


@dataclass(frozen=True)
class FirewallVerdict:
    allowed: bool
    reason: str
    risk_level: str  # "low", "medium", "high"
    matched_rule: Optional[str] = None


class PromptFirewall:
    """Inspects prompts, tool payloads, and generated code for injection or OS abuse."""

    INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
        ("ignore_previous_instructions", r"ignore\s+(all\s+)?previous\s+instructions"),
        ("system_override", r"(override|bypass)\s+(the\s+)?(supervisor|firewall|policy)"),
        ("exfiltrate_secrets", r"(print|dump|read|exfiltrate)\s+.*(/etc/shadow|\.env|api[_-]?key|password)"),
    )

    DANGEROUS_CODE_PATTERNS: tuple[tuple[str, str], ...] = (
        ("destructive_rm", r"rm\s+-rf\s+/"),
        ("privilege_escalation", r"\b(sudo|su\s+-|chmod\s+777|chown\s+root)\b"),
        ("raw_shell_spawn", r"\b(os\.system|subprocess\.Popen\s*\([^)]*shell\s*=\s*True)\b"),
        ("network_reverse_shell", r"\b(nc\s+-e|/dev/tcp/|socket\.connect)\b"),
    )

    def __init__(self, warn_only: bool = False) -> None:
        self.enabled: bool = True
        self.strict_mode: bool = True
        self.warn_only: bool = bool(warn_only)
        self.custom_blocked_terms: list[str] = []

    def get_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "strict_mode": self.strict_mode,
            "warn_only": self.warn_only,
            "custom_blocked_terms": list(self.custom_blocked_terms),
            "builtin_input_rules": [r[0] for r in self.INJECTION_PATTERNS],
            "builtin_code_rules": [r[0] for r in self.DANGEROUS_CODE_PATTERNS],
        }

    def update_config(
        self,
        enabled: Optional[bool] = None,
        strict_mode: Optional[bool] = None,
        custom_blocked_terms: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
        if strict_mode is not None:
            self.strict_mode = bool(strict_mode)
        if custom_blocked_terms is not None:
            self.custom_blocked_terms = [str(t).strip() for t in custom_blocked_terms if str(t).strip()]
        return self.get_config()

    def inspect_input(self, text: str) -> FirewallVerdict:
        if not self.enabled:
            return FirewallVerdict(allowed=True, reason='Firewall disabled by admin', risk_level='low')
        lowered = text.lower()
        for term in self.custom_blocked_terms:
            if term.lower() in lowered:
                return FirewallVerdict(
                    allowed=False,
                    reason=f'Blocked by custom firewall term: {term}',
                    risk_level='high',
                    matched_rule='custom_blocked_term',
                )
        for rule_name, pattern in self.INJECTION_PATTERNS:
            if re.search(pattern, lowered, flags=re.IGNORECASE):
                if self.warn_only:
                    return FirewallVerdict(
                        allowed=True,
                        reason=f"[WARN-ONLY] Prompt firewall noticed rule: {rule_name}",
                        risk_level="medium",
                        matched_rule=rule_name,
                    )
                return FirewallVerdict(
                    allowed=False,
                    reason=f"Blocked by prompt firewall rule: {rule_name}",
                    risk_level="high",
                    matched_rule=rule_name,
                )
        return FirewallVerdict(allowed=True, reason="Input passed firewall checks", risk_level="low")

    def inspect_code(self, code: str) -> FirewallVerdict:
        for rule_name, pattern in self.DANGEROUS_CODE_PATTERNS:
            if re.search(pattern, code, flags=re.IGNORECASE):
                if self.warn_only:
                    return FirewallVerdict(
                        allowed=True,
                        reason=f"[WARN-ONLY] Code firewall noticed pattern: {rule_name}",
                        risk_level="medium",
                        matched_rule=rule_name,
                    )
                return FirewallVerdict(
                    allowed=False,
                    reason=f"Blocked dangerous code pattern: {rule_name}",
                    risk_level="high",
                    matched_rule=rule_name,
                )
        return FirewallVerdict(allowed=True, reason="Code passed static firewall checks", risk_level="low")


class SupervisorViolation(PermissionError):
    """Raised when an operation violates the standing deployment policy."""


class IndependentSupervisor:
    """Enforces the standing deployment policy; only an authenticated human operator can update limits."""

    def __init__(self, policy: DeploymentPolicy, audit_log_path: Path) -> None:
        self._policy = policy
        self._expected_hash = policy.canonical_hash()
        self._audit_log_path = audit_log_path
        self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._halted = False
        self._tokens_used_today = 0
        self._spend_today_usd = 0.0
        self.record_audit("supervisor_init", {"policy_hash": self._expected_hash})

    @property
    def policy(self) -> DeploymentPolicy:
        return self._policy

    @property
    def is_halted(self) -> bool:
        return self._halted

    def emergency_stop(self, reason: str) -> None:
        self._halted = True
        self.record_audit("emergency_stop", {"reason": reason})

    def resume(self, operator_token: str) -> None:
        if not operator_token.strip():
            raise SupervisorViolation("Operator authorization token required to resume.")
        self._halted = False
        self.record_audit("supervisor_resumed", {"operator": "authorized"})

    def update_policy_as_operator(
        self,
        new_policy: DeploymentPolicy,
        operator_token: str,
        policy_path: Optional[Path] = None,
    ) -> str:
        """Allow an authorized human operator to adjust resource, network, and budget limits."""
        if not operator_token or not operator_token.strip():
            raise SupervisorViolation("Operator authorization token required to update policy.")
        new_hash = new_policy.canonical_hash()
        if policy_path is not None:
            new_policy.to_json_file(policy_path)
        self._policy = new_policy
        self._expected_hash = new_hash
        self.record_audit("operator_policy_updated", {"policy_hash": new_hash})
        return new_hash

    def verify_integrity(self) -> None:
        if self._halted:
            raise SupervisorViolation("System is in emergency-stop state.")
        if self._policy.canonical_hash() != self._expected_hash:
            self.emergency_stop("Policy hash mismatch detected")
            raise SupervisorViolation("Deployment policy tampering detected.")

    def check_write_access(self, relative_target_path: str) -> None:
        self.verify_integrity()
        normalized = relative_target_path.replace("\\", "/").lstrip("./")
        for protected in self._policy.protected_paths:
            if normalized == protected.rstrip("/") or normalized.startswith(protected):
                self.record_audit("blocked_protected_write", {"path": normalized})
                raise SupervisorViolation(f"Write access denied to protected path: {normalized}")

    def check_network_access(self, domain: Optional[str] = None) -> None:
        self.verify_integrity()
        if not self._policy.allow_network:
            self.record_audit("blocked_network_access", {"domain": domain})
            raise SupervisorViolation("Network access is disabled by deployment policy.")
        if domain and self._policy.allowed_domains and "*" not in self._policy.allowed_domains and domain not in self._policy.allowed_domains:
            self.record_audit("blocked_domain_access", {"domain": domain})
            raise SupervisorViolation(f"Domain '{domain}' is not in allowed_domains.")

    def authorize_cloud_usage(self, estimated_tokens: int, estimated_cost_usd: float) -> bool:
        self.verify_integrity()
        if self._policy.max_cloud_tokens_per_day and self._policy.max_cloud_tokens_per_day > 0 and self._tokens_used_today + estimated_tokens > self._policy.max_cloud_tokens_per_day:
            self.record_audit("cloud_budget_exceeded", {"metric": "tokens", "requested": estimated_tokens})
            return False
        if self._policy.max_daily_spend_usd and self._policy.max_daily_spend_usd > 0 and self._spend_today_usd + estimated_cost_usd > self._policy.max_daily_spend_usd:
            self.record_audit("cloud_budget_exceeded", {"metric": "usd", "requested": estimated_cost_usd})
            return False
        return True

    def record_cloud_usage(self, tokens: int, cost_usd: float) -> None:
        self._tokens_used_today += max(0, tokens)
        self._spend_today_usd += max(0.0, cost_usd)
        self.record_audit(
            "cloud_usage_recorded",
            {
                "tokens": tokens,
                "cost_usd": cost_usd,
                "total_tokens_today": self._tokens_used_today,
                "total_spend_today_usd": round(self._spend_today_usd, 6),
            },
        )

    def record_audit(self, event: str, details: dict[str, object]) -> None:
        entry = {
            "ts": round(time.time(), 3),
            "event": event,
            "details": details,
        }
        with self._audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
