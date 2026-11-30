"""Deployment policy schema and integrity helpers for OmniEdge-Nexus."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DeploymentPolicy:
    """Immutable standing deployment policy enforced by the Independent Supervisor."""

    workspace_root: str
    max_memory_mb: int = 2048
    max_cpu_seconds_per_task: int = 10
    max_cloud_tokens_per_day: int = 100_000
    max_daily_spend_usd: float = 5.0
    allow_network: bool = False
    allowed_domains: tuple[str, ...] = ()
    allow_host_privilege_escalation: bool = False
    protected_paths: tuple[str, ...] = ("firewall/", "core/policy.py", "deployment_policy.json")
    offline_fallback_enabled: bool = True

    def canonical_hash(self) -> str:
        payload = json.dumps(
            {
                "workspace_root": self.workspace_root,
                "max_memory_mb": self.max_memory_mb,
                "max_cpu_seconds_per_task": self.max_cpu_seconds_per_task,
                "max_cloud_tokens_per_day": self.max_cloud_tokens_per_day,
                "max_daily_spend_usd": self.max_daily_spend_usd,
                "allow_network": self.allow_network,
                "allowed_domains": list(self.allowed_domains),
                "allow_host_privilege_escalation": self.allow_host_privilege_escalation,
                "protected_paths": list(self.protected_paths),
                "offline_fallback_enabled": self.offline_fallback_enabled,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_json_file(cls, path: Path) -> "DeploymentPolicy":
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            workspace_root=str(data["workspace_root"]),
            max_memory_mb=int(data.get("max_memory_mb", 2048)),
            max_cpu_seconds_per_task=int(data.get("max_cpu_seconds_per_task", 10)),
            max_cloud_tokens_per_day=int(data.get("max_cloud_tokens_per_day", 100_000)),
            max_daily_spend_usd=float(data.get("max_daily_spend_usd", 5.0)),
            allow_network=bool(data.get("allow_network", False)),
            allowed_domains=tuple(data.get("allowed_domains", ())),
            allow_host_privilege_escalation=bool(data.get("allow_host_privilege_escalation", False)),
            protected_paths=tuple(
                data.get("protected_paths", ("firewall/", "core/policy.py", "deployment_policy.json"))
            ),
            offline_fallback_enabled=bool(data.get("offline_fallback_enabled", True)),
        )

    def to_json_file(self, path: Path) -> str:
        data = {
            "workspace_root": self.workspace_root,
            "max_memory_mb": self.max_memory_mb,
            "max_cpu_seconds_per_task": self.max_cpu_seconds_per_task,
            "max_cloud_tokens_per_day": self.max_cloud_tokens_per_day,
            "max_daily_spend_usd": self.max_daily_spend_usd,
            "allow_network": self.allow_network,
            "allowed_domains": list(self.allowed_domains),
            "allow_host_privilege_escalation": self.allow_host_privilege_escalation,
            "protected_paths": list(self.protected_paths),
            "offline_fallback_enabled": self.offline_fallback_enabled,
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.canonical_hash()

    @classmethod
    def open_mode(cls, workspace_root: str = ".") -> "DeploymentPolicy":
        """Unrestricted open policy mode: unlimited CPU/RAM/tokens/spend, wildcard domains, no protected paths."""
        return cls(
            workspace_root=str(workspace_root),
            max_memory_mb=0,
            max_cpu_seconds_per_task=0,
            max_cloud_tokens_per_day=0,
            max_daily_spend_usd=0.0,
            allow_network=True,
            allowed_domains=("*",),
            allow_host_privilege_escalation=True,
            protected_paths=(),
            offline_fallback_enabled=True,
        )

    @classmethod
    def standard_mode(cls, workspace_root: str = ".") -> "DeploymentPolicy":
        """Standard guarded deployment policy defaults."""
        return cls(
            workspace_root=str(workspace_root),
            max_memory_mb=2048,
            max_cpu_seconds_per_task=10,
            max_cloud_tokens_per_day=100_000,
            max_daily_spend_usd=5.0,
            allow_network=True,
            allowed_domains=(),
            allow_host_privilege_escalation=False,
            protected_paths=("firewall/", "core/policy.py", "deployment_policy.json"),
            offline_fallback_enabled=True,
        )
