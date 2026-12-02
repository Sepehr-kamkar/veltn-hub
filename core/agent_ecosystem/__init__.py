"""Veltn Core v1.0.1 — Universal Agent & Skills Manager (OmniEdge-Nexus Enterprise Agent Ecosystem)."""

from __future__ import annotations

from core.agent_ecosystem.detector import (
    ENTERPRISE_CATEGORIES,
    analyze_dependencies,
    categorize_package,
    inspect_extracted_package,
    load_skill_stage2,
    load_skill_stage3,
    parse_skill_frontmatter,
)
from core.agent_ecosystem.manager import AgentEcosystemManager
from core.agent_ecosystem.registry import AgentEcosystemRegistry
from core.agent_ecosystem.security import (
    ArchiveSecurityError,
    SSRFSecurityError,
    compute_directory_integrity,
    safe_extract_zip,
    scan_package_security,
    validate_github_url,
    validate_remote_url,
)

__all__ = [
    "AgentEcosystemManager",
    "AgentEcosystemRegistry",
    "ArchiveSecurityError",
    "ENTERPRISE_CATEGORIES",
    "SSRFSecurityError",
    "analyze_dependencies",
    "categorize_package",
    "compute_directory_integrity",
    "inspect_extracted_package",
    "load_skill_stage2",
    "load_skill_stage3",
    "parse_skill_frontmatter",
    "safe_extract_zip",
    "scan_package_security",
    "validate_github_url",
    "validate_remote_url",
]
