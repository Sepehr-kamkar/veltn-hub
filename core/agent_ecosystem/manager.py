"""Veltn Core v1.0.1 — Universal Agent & Skills Manager: Import Center, Runtime, Workflows, Updates & Rollback (/core/agent_ecosystem/manager.py)."""

from __future__ import annotations

import base64
import json
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

from core.agent_ecosystem.detector import (
    ENTERPRISE_CATEGORIES,
    inspect_extracted_package,
    load_skill_stage2,
    load_skill_stage3,
    unwrap_package_root,
)
from core.agent_ecosystem.registry import AgentEcosystemRegistry
from core.agent_ecosystem.security import (
    ArchiveSecurityError,
    DEFAULT_MAX_ARCHIVE_BYTES,
    SSRFSecurityError,
    safe_extract_zip,
    scan_package_security,
    validate_github_url,
    validate_remote_url,
)
from core.veltn_downloader import http_request
from core.version import VERSION


class AgentEcosystemManager:
    """Enterprise Agent & Skills Manager natively integrated with OmniEdgeOrchestrator."""

    def __init__(
        self,
        data_dir: Path,
        orchestrator: Any = None,
        *,
        max_upload_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    ) -> None:
        self.registry = AgentEcosystemRegistry(data_dir)
        self.orch = orchestrator
        self.max_upload_bytes = max_upload_bytes
        self._previews: dict[str, dict[str, Any]] = {}
        self._pending_approvals: dict[str, dict[str, Any]] = {}
        self._active_runs: dict[str, int] = {}
        self._lock = threading.RLock()

    def _storage_bucket(self, package_type: str) -> Path:
        if package_type == "agent":
            return self.registry.root_dir / "agents"
        if package_type == "skill":
            return self.registry.root_dir / "skills"
        if package_type == "workflow":
            return self.registry.root_dir / "workflows"
        return self.registry.root_dir / "packages"

    def _build_preview(
        self,
        zip_bytes: bytes,
        *,
        source_type: str,
        filename: str,
        repo_url: str = "",
        branch: str = "",
        subdir: str = "",
        commit_hash: str = "",
        actor: str = "admin",
    ) -> dict[str, Any]:
        preview_id = f"prev_{uuid.uuid4().hex[:12]}"
        q_dir = self.registry.root_dir / "quarantine" / preview_id
        q_dir.mkdir(parents=True, exist_ok=True)
        archive_cache = self.registry.root_dir / "cache" / f"{preview_id}.zip"

        try:
            extract_info = safe_extract_zip(zip_bytes, q_dir, max_archive_bytes=self.max_upload_bytes)
        except ArchiveSecurityError as exc:
            shutil.rmtree(q_dir, ignore_errors=True)
            self.registry.record_audit(actor, "import_archive_blocked", severity="high", details={"source": filename, "error": str(exc)})
            return {"ok": False, "error": str(exc), "security_blocked": True}

        archive_cache.write_bytes(zip_bytes)
        pkg_root = unwrap_package_root(q_dir, max_depth=1 if subdir else 3)
        if subdir:
            sub_clean = subdir.strip("/").replace("\\", "/")
            sub_target = (pkg_root / sub_clean).resolve()
            if not sub_target.is_relative_to(pkg_root) or not sub_target.is_dir():
                shutil.rmtree(q_dir, ignore_errors=True)
                archive_cache.unlink(missing_ok=True)
                return {"ok": False, "error": f"Requested subdirectory '{subdir}' not found in repository."}
            pkg_root = sub_target

        meta = inspect_extracted_package(pkg_root, fallback_name=Path(filename).stem)
        sec = scan_package_security(pkg_root, suspicious_files=extract_info.get("suspicious_files", []))
        dup = self.registry.find_duplicate(
            name=meta["name"],
            repo_url=repo_url,
            integrity_sha256=sec["integrity_sha256"],
        )

        preview = {
            "ok": True,
            "preview_id": preview_id,
            "source_type": source_type,
            "filename": filename,
            "repo_url": repo_url,
            "branch": branch,
            "subdir": subdir,
            "commit_hash": commit_hash,
            "name": meta["name"],
            "package_type": meta["package_type"],
            "description": meta["description"],
            "author": meta["author"],
            "version": meta["version"],
            "license": meta["license"],
            "standards": meta["standards"],
            "categories": meta["categories"],
            "capabilities": meta["capabilities"],
            "dependencies": meta["dependencies"],
            "permissions": sec["detected_permissions"],
            "scripts": sec["scripts"],
            "supported_models": meta["supported_models"],
            "compatibility_status": meta["compatibility_status"],
            "validation_errors": meta["validation_errors"],
            "security_report": sec,
            "duplicate_of": {"id": dup["id"], "name": dup["name"], "version": dup["version"]} if dup else None,
            "requires_confirmation": True,
            "extract_stats": extract_info,
            "_quarantine_dir": str(q_dir),
            "_package_root": str(pkg_root),
            "_archive_cache": str(archive_cache),
            "_created_at": time.time(),
        }
        with self._lock:
            self._previews[preview_id] = preview
        self.registry.record_audit(
            actor,
            "import_preview_created",
            severity="medium" if sec["risk_level"] in ("high", "critical") else "info",
            details={"preview_id": preview_id, "name": meta["name"], "type": meta["package_type"], "risk": sec["risk_level"]},
        )
        return {k: v for k, v in preview.items() if not k.startswith("_")}

    def preview_zip(self, zip_bytes: bytes, *, filename: str = "upload.zip", actor: str = "admin") -> dict[str, Any]:
        return self._build_preview(zip_bytes, source_type="zip", filename=filename, actor=actor)

    def preview_github(
        self,
        repo_url: str,
        *,
        branch: str = "",
        tag: str = "",
        commit: str = "",
        subdir: str = "",
        token: str = "",
        actor: str = "admin",
        http_fetch_fn: Optional[Callable[..., tuple[int, bytes, dict[str, str]]]] = None,
    ) -> dict[str, Any]:
        """Fetch a public or private GitHub repository (branch/tag/commit/subdir), pin commit SHA, and build an Import Preview."""
        try:
            gh = validate_github_url(repo_url)
        except SSRFSecurityError as exc:
            self.registry.record_audit(actor, "github_ssrf_blocked", severity="high", details={"url": repo_url, "error": str(exc)})
            return {"ok": False, "error": str(exc), "security_blocked": True}

        owner, repo = gh["owner"], gh["repo"]
        ref = (commit or tag or branch or gh["branch"] or "").strip()
        target_subdir = (subdir or gh["subdir"] or "").strip()
        fetcher = http_fetch_fn or http_request

        headers = {
            "User-Agent": f"Veltn-Core/{VERSION}",
            "Accept": "application/vnd.github+json",
        }
        if token and token.strip():
            headers["Authorization"] = f"Bearer {token.strip()}"

        def _do_fetch(target_url: str, req_headers: dict[str, str], req_timeout: float) -> tuple[int, bytes]:
            res = fetcher(target_url, headers=req_headers, timeout=req_timeout)
            return int(res[0]), bytes(res[1] or b"")

        # 1. Resolve default branch & commit hash via GitHub API (pins imported version!)
        pinned_sha = commit.strip()
        if not ref:
            st_repo, body_repo = _do_fetch(f"https://api.github.com/repos/{owner}/{repo}", headers, 15.0)
            if st_repo == 200 and body_repo:
                try:
                    ref = str(json.loads(body_repo.decode("utf-8", errors="replace")).get("default_branch") or "main")
                except Exception:
                    ref = "main"
            else:
                ref = "main"

        if not pinned_sha:
            st_com, body_com = _do_fetch(f"https://api.github.com/repos/{owner}/{repo}/commits/{ref}", headers, 15.0)
            if st_com == 200 and body_com:
                try:
                    pinned_sha = str(json.loads(body_com.decode("utf-8", errors="replace")).get("sha") or "")
                except Exception:
                    pinned_sha = ""

        # 2. Download zipball via GitHub API + codeload HEAD/branch/tag fallbacks (branch-agnostic & rate-limit resilient)
        cdn_headers = {"User-Agent": f"Veltn-Core/{VERSION}", "Accept": "application/zip, */*"}
        if token and token.strip():
            cdn_headers["Authorization"] = f"Bearer {token.strip()}"

        explicit_ref = bool(commit or tag or branch or gh["branch"])
        candidate_urls: list[tuple[str, dict[str, str]]] = []
        if explicit_ref:
            candidate_urls.extend([
                (f"https://api.github.com/repos/{owner}/{repo}/zipball/{pinned_sha or ref}", headers),
                (f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{ref}", cdn_headers),
                (f"https://codeload.github.com/{owner}/{repo}/zip/refs/tags/{ref}", cdn_headers),
                (f"https://github.com/{owner}/{repo}/archive/{pinned_sha or ref}.zip", cdn_headers),
            ])
        else:
            candidate_urls.extend([
                (f"https://api.github.com/repos/{owner}/{repo}/zipball", headers),
                (f"https://codeload.github.com/{owner}/{repo}/zip/HEAD", cdn_headers),
                (f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{ref}", cdn_headers),
                (f"https://github.com/{owner}/{repo}/archive/refs/heads/{ref}.zip", cdn_headers),
                (f"https://github.com/{owner}/{repo}/archive/refs/heads/master.zip", cdn_headers),
            ])

        st_zip, zip_bytes = 0, b""
        attempts: list[dict[str, Any]] = []
        for zip_url, req_hdrs in candidate_urls:
            validate_remote_url(zip_url)
            st_zip, zip_bytes = _do_fetch(zip_url, req_hdrs, 45.0)
            attempts.append({"url": zip_url, "status": st_zip, "is_zip": bool(zip_bytes and zip_bytes[:2] == b"PK")})
            if st_zip == 200 and zip_bytes and zip_bytes[:2] == b"PK":
                break
        if st_zip != 200 or not zip_bytes or zip_bytes[:2] != b"PK":
            return {
                "ok": False,
                "error": f"Failed to download GitHub repository archive for {gh['canonical_url']} (HTTP {st_zip}). If this is a private repository, enter a GitHub Personal Access Token; otherwise verify the repo URL and branch.",
                "canonical_url": gh["canonical_url"],
                "branch": ref,
                "attempts": attempts,
            }

        return self._build_preview(
            zip_bytes,
            source_type="github",
            filename=f"{repo}.zip",
            repo_url=gh["canonical_url"],
            branch=ref,
            subdir=target_subdir,
            commit_hash=pinned_sha,
            actor=actor,
        )

    def confirm_install(
        self,
        preview_id: str,
        *,
        actor: str = "admin",
        actor_role: str = "admin",
        allow_duplicate: bool = False,
        approve_high_risk: bool = False,
        categories_override: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Explicitly confirm and install a previewed package after security & duplicate checks."""
        with self._lock:
            prev = self._previews.get(preview_id)
        if not prev:
            return {"ok": False, "error": "Import preview expired or not found."}

        if prev["compatibility_status"] == "unknown_format":
            return {"ok": False, "error": "Unknown package format; cannot silently install unrecognized archives."}
        if prev["compatibility_status"] == "invalid_format":
            return {"ok": False, "error": "Package failed format validation: " + "; ".join(prev.get("validation_errors", []))}

        sec = prev["security_report"]
        if sec.get("critical_count", 0) > 0:
            self.registry.record_audit(actor, "install_blocked_critical_security", severity="critical", details={"preview_id": preview_id, "findings": sec.get("findings", [])[:5]})
            return {"ok": False, "error": "Installation blocked: critical security findings detected.", "security_report": sec}

        if sec.get("requires_admin_approval") and not approve_high_risk:
            if actor_role not in ("admin", "master_admin"):
                return {"ok": False, "error": "Administrator approval is required for packages with high-risk permissions or scripts."}

        if prev.get("duplicate_of") and not allow_duplicate:
            return {
                "ok": False,
                "error": f"Duplicate package detected (already installed as '{prev['duplicate_of']['name']}' v{prev['duplicate_of']['version']}). Pass allow_duplicate=true or use Update.",
                "duplicate_of": prev["duplicate_of"],
            }

        pkg_id = f"{prev['package_type'][:3]}_{uuid.uuid4().hex[:10]}"
        bucket = self._storage_bucket(prev["package_type"])
        install_dir = bucket / pkg_id
        if install_dir.exists():
            shutil.rmtree(install_dir, ignore_errors=True)
        shutil.copytree(Path(prev["_package_root"]), install_dir)

        archive_dst = self.registry.root_dir / "packages" / f"{pkg_id}.zip"
        src_arc = Path(prev["_archive_cache"])
        if src_arc.is_file():
            shutil.copy2(src_arc, archive_dst)

        # Cleanup quarantine
        shutil.rmtree(Path(prev["_quarantine_dir"]), ignore_errors=True)
        src_arc.unlink(missing_ok=True)
        with self._lock:
            self._previews.pop(preview_id, None)

        record = self.registry.upsert_package(
            {
                "id": pkg_id,
                "name": prev["name"],
                "description": prev["description"],
                "version": prev["version"],
                "author": prev["author"],
                "license": prev["license"],
                "package_type": prev["package_type"],
                "standards": prev["standards"],
                "categories": categories_override or prev["categories"],
                "source_type": prev["source_type"],
                "repo_url": prev["repo_url"],
                "branch": prev["branch"],
                "subdir": prev["subdir"],
                "commit_hash": prev["commit_hash"],
                "dependencies": prev["dependencies"],
                "capabilities": prev["capabilities"],
                "supported_models": prev["supported_models"],
                "permissions": prev["permissions"],
                "execution_config": {"model_policy": "auto", "shutdown_policy": "graceful"},
                "global_enabled": True,
                "health_status": "healthy",
                "integrity_sha256": sec["integrity_sha256"],
                "install_path": str(install_dir),
                "archive_path": str(archive_dst),
                "security_report": sec,
                "changelog": f"Initial installation ({prev['source_type']})",
            }
        )
        self.registry.record_audit(actor, "package_installed", package_id=pkg_id, details={"name": record["name"], "type": record["package_type"], "commit": record["commit_hash"]})
        return {"ok": True, "package": record}

    # ------------------------------------------------------------
    # Enable / Disable / Configure / Skills / Update / Rollback / Uninstall
    # ------------------------------------------------------------
    def set_package_enabled(
        self,
        package_id: str,
        enabled: bool,
        *,
        scope: str = "user",
        user_id: str = "admin",
        user_role: str = "admin",
        workspace_id: str = "default",
        project_id: str = "default",
    ) -> dict[str, Any]:
        pkg = self.registry.get_package(package_id)
        if not pkg:
            return {"ok": False, "error": "Package not found."}
        if scope == "global":
            if user_role not in ("admin", "master_admin"):
                return {"ok": False, "error": "Admin role required to change global activation state."}
            self.registry.set_global_enabled(package_id, enabled)
            self.registry.record_audit(user_id, "global_enable" if enabled else "global_disable", package_id=package_id)
            return {"ok": True, "package_id": package_id, "scope": "global", "enabled": enabled, "active_runs": self._active_runs.get(package_id, 0)}

        # Per-user override (never deletes files)
        state = self.registry.set_user_state(
            package_id, user_id, enabled=enabled, workspace_id=workspace_id, project_id=project_id
        )
        self.registry.record_audit(user_id, "user_enable" if enabled else "user_disable", package_id=package_id, details={"workspace_id": workspace_id, "project_id": project_id})
        return {"ok": True, "scope": "user", **state, "active_runs": self._active_runs.get(package_id, 0)}

    def configure_package(
        self,
        package_id: str,
        config: dict[str, Any],
        *,
        scope: str = "user",
        user_id: str = "admin",
        user_role: str = "admin",
        workspace_id: str = "default",
        project_id: str = "default",
    ) -> dict[str, Any]:
        pkg = self.registry.get_package(package_id)
        if not pkg:
            return {"ok": False, "error": "Package not found."}
        if scope == "global":
            if user_role not in ("admin", "master_admin"):
                return {"ok": False, "error": "Admin role required for global package configuration."}
            merged = dict(pkg.get("execution_config", {}))
            merged.update(config)
            pkg["execution_config"] = merged
            self.registry.upsert_package(pkg)
            return {"ok": True, "package_id": package_id, "execution_config": merged}
        state = self.registry.set_user_state(package_id, user_id, workspace_id=workspace_id, project_id=project_id, user_config=config)
        return {"ok": True, **state}

    def update_categories(self, package_id: str, categories: list[str], *, actor: str = "admin", actor_role: str = "admin") -> dict[str, Any]:
        if actor_role not in ("admin", "master_admin"):
            return {"ok": False, "error": "Admin role required to edit categories."}
        pkg = self.registry.get_package(package_id)
        if not pkg:
            return {"ok": False, "error": "Package not found."}
        valid = [c for c in categories if c in ENTERPRISE_CATEGORIES] or ["Custom"]
        pkg["categories"] = valid
        updated = self.registry.upsert_package(pkg)
        return {"ok": True, "package": updated}

    def assign_skill(self, agent_id: str, skill_id: str, *, actor: str = "admin") -> dict[str, Any]:
        if not self.registry.get_package(agent_id) or not self.registry.get_package(skill_id):
            return {"ok": False, "error": "Agent or skill not found."}
        self.registry.assign_skill(agent_id, skill_id)
        self.registry.record_audit(actor, "skill_assigned", package_id=agent_id, details={"skill_id": skill_id})
        return {"ok": True, "agent_id": agent_id, "skills": self.registry.list_agent_skills(agent_id)}

    def unassign_skill(self, agent_id: str, skill_id: str, *, actor: str = "admin") -> dict[str, Any]:
        self.registry.unassign_skill(agent_id, skill_id)
        return {"ok": True, "agent_id": agent_id, "skills": self.registry.list_agent_skills(agent_id)}

    def apply_update_from_zip(
        self,
        package_id: str,
        new_zip_bytes: bytes,
        *,
        new_version: str = "",
        commit_hash: str = "",
        changelog: str = "",
        actor: str = "admin",
    ) -> dict[str, Any]:
        """Safely update an installed package with automatic backup snapshot for rollback."""
        pkg = self.registry.get_package(package_id)
        if not pkg:
            return {"ok": False, "error": "Package not found."}

        prev = self.preview_zip(new_zip_bytes, filename=f"{pkg['name']}.zip", actor=actor)
        if not prev.get("ok"):
            return prev
        if prev["security_report"].get("critical_count", 0) > 0:
            return {"ok": False, "error": "Update rejected: critical security findings detected.", "security_report": prev["security_report"]}

        # Backup active version before overwriting
        backup_dir = self.registry.root_dir / "cache" / f"backup_{package_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        install_dir = Path(pkg["install_path"])
        if install_dir.is_dir():
            shutil.copytree(install_dir, backup_dir)
        self.registry.record_version_backup(
            package_id, pkg["version"], pkg["commit_hash"], str(backup_dir), pkg["integrity_sha256"], pkg.get("changelog", "")
        )

        with self._lock:
            internal_prev = self._previews.pop(prev["preview_id"], None)
        if not internal_prev:
            return {"ok": False, "error": "Update staging lost."}

        if install_dir.exists():
            shutil.rmtree(install_dir, ignore_errors=True)
        shutil.copytree(Path(internal_prev["_package_root"]), install_dir)
        shutil.rmtree(Path(internal_prev["_quarantine_dir"]), ignore_errors=True)
        Path(internal_prev["_archive_cache"]).unlink(missing_ok=True)

        pkg["version"] = new_version or prev["version"]
        pkg["commit_hash"] = commit_hash or pkg["commit_hash"]
        pkg["description"] = prev["description"]
        pkg["dependencies"] = prev["dependencies"]
        pkg["integrity_sha256"] = prev["security_report"]["integrity_sha256"]
        pkg["security_report"] = prev["security_report"]
        pkg["changelog"] = changelog or f"Updated to {pkg['version']}"
        updated = self.registry.upsert_package(pkg)
        self.registry.record_audit(actor, "package_updated", package_id=package_id, details={"version": updated["version"], "backup": str(backup_dir)})
        return {"ok": True, "package": updated, "backup_path": str(backup_dir)}

    def rollback_package(self, package_id: str, *, actor: str = "admin") -> dict[str, Any]:
        """Restore the most recent backed-up version of a package."""
        pkg = self.registry.get_package(package_id)
        if not pkg:
            return {"ok": False, "error": "Package not found."}
        versions = self.registry.list_versions(package_id)
        if not versions:
            return {"ok": False, "error": "No previous version backup available for rollback."}
        prev_v = versions[0]
        b_dir = Path(prev_v["backup_path"])
        if not b_dir.is_dir():
            return {"ok": False, "error": "Backup directory missing on disk."}

        install_dir = Path(pkg["install_path"])
        if install_dir.exists():
            shutil.rmtree(install_dir, ignore_errors=True)
        shutil.copytree(b_dir, install_dir)

        pkg["version"] = prev_v["version"]
        pkg["commit_hash"] = prev_v["commit_hash"]
        pkg["integrity_sha256"] = prev_v["integrity_sha256"]
        pkg["changelog"] = f"Rolled back to {prev_v['version']}"
        restored = self.registry.upsert_package(pkg)
        self.registry.record_audit(actor, "package_rolled_back", package_id=package_id, details={"restored_version": prev_v["version"]})
        return {"ok": True, "package": restored}

    def uninstall_package(self, package_id: str, *, actor: str = "admin", actor_role: str = "admin") -> dict[str, Any]:
        if actor_role not in ("admin", "master_admin"):
            return {"ok": False, "error": "Admin role required to uninstall packages."}
        pkg = self.registry.get_package(package_id)
        if not pkg:
            return {"ok": False, "error": "Package not found."}
        if pkg.get("install_path"):
            shutil.rmtree(Path(pkg["install_path"]), ignore_errors=True)
        if pkg.get("archive_path"):
            Path(pkg["archive_path"]).unlink(missing_ok=True)
        self.registry.delete_package(package_id)
        self.registry.record_audit(actor, "package_uninstalled", package_id=package_id, details={"name": pkg["name"]})
        return {"ok": True, "uninstalled": package_id}

    # ------------------------------------------------------------
    # Progressive Disclosure Skill Loading & Agent Runtime Integration
    # ------------------------------------------------------------
    def get_skill_stage2_instructions(self, skill_id: str) -> str:
        pkg = self.registry.get_package(skill_id)
        if not pkg or not pkg.get("install_path"):
            return ""
        return load_skill_stage2(Path(pkg["install_path"]))

    def get_skill_stage3_resources(self, skill_id: str, rel_paths: Optional[list[str]] = None) -> dict[str, str]:
        pkg = self.registry.get_package(skill_id)
        if not pkg or not pkg.get("install_path"):
            return {}
        return load_skill_stage3(Path(pkg["install_path"]), rel_paths)

    def _resolve_model(self, pkg: dict[str, Any], model_policy: str, user_model: str = "") -> str:
        if model_policy == "user" and user_model:
            return user_model
        if model_policy == "agent":
            cfg_m = str(pkg.get("execution_config", {}).get("model") or "")
            if cfg_m:
                return cfg_m
            if pkg.get("supported_models"):
                return str(pkg["supported_models"][0])
        if self.orch is not None and getattr(self.orch, "model_registry", None) is not None:
            return str(self.orch.model_registry.active_local_id or self.orch.model_registry.active_cloud_id or "veltn-default")
        return "veltn-default"

    def execute_agent(
        self,
        package_id: str,
        task_prompt: str,
        *,
        user_id: str = "admin",
        workspace_id: str = "default",
        project_id: str = "default",
        model_policy: str = "auto",
        user_model: str = "",
        load_stage3: bool = False,
        max_retries: int = 1,
        runner_fn: Optional[Callable[[str, str, str], str]] = None,
    ) -> dict[str, Any]:
        """Execute an installed agent/skill through the existing OmniEdge runtime with progressive disclosure & audit trail."""
        pkg = self.registry.get_package(package_id)
        if not pkg:
            return {"ok": False, "status": "not_found", "error": "Package not found."}
        if not self.registry.is_enabled_for_user(package_id, user_id=user_id, workspace_id=workspace_id, project_id=project_id):
            return {"ok": False, "status": "disabled", "error": f"Agent '{pkg['name']}' is disabled for user '{user_id}'."}

        exec_id = f"exec_{uuid.uuid4().hex[:12]}"
        t0 = time.time()
        with self._lock:
            self._active_runs[package_id] = self._active_runs.get(package_id, 0) + 1

        try:
            # Progressive Disclosure: Stage 2 instructions for agent + assigned skills
            ctx_parts = [f"Agent: {pkg['name']} ({pkg['package_type']})\nDescription: {pkg['description']}"]
            install_dir = Path(pkg["install_path"])
            for instr_fn in ("SKILL.md", "AGENTS.md", "SYSTEM.md", "CLAUDE.md", "SOUL.md"):
                fp = install_dir / instr_fn
                if fp.is_file():
                    ctx_parts.append(f"=== {instr_fn} ===\n{fp.read_text(encoding='utf-8', errors='replace')[:8000]}")

            assigned_skills = self.registry.list_agent_skills(package_id)
            loaded_skills: list[str] = []
            for sid in assigned_skills:
                if not self.registry.is_enabled_for_user(sid, user_id=user_id, workspace_id=workspace_id, project_id=project_id):
                    continue
                s_instr = self.get_skill_stage2_instructions(sid)
                if s_instr:
                    ctx_parts.append(f"=== Skill ({sid}) Instructions ===\n{s_instr[:6000]}")
                    loaded_skills.append(sid)
                if load_stage3:
                    res_map = self.get_skill_stage3_resources(sid)
                    for rname, rtxt in res_map.items():
                        ctx_parts.append(f"=== Skill ({sid}) Resource {rname} ===\n{rtxt[:3000]}")

            system_ctx = "\n\n".join(ctx_parts)
            chosen_model = self._resolve_model(pkg, model_policy, user_model)

            output = ""
            last_err = ""
            for attempt in range(max(1, max_retries + 1)):
                try:
                    if runner_fn is not None:
                        output = str(runner_fn(task_prompt, system_ctx, chosen_model))
                    elif self.orch is not None and getattr(self.orch, "veltn", None) is not None and hasattr(self.orch.veltn, "fusion"):
                        ok_c, txt_c, used_m = self.orch.veltn.fusion.complete_text(
                            f"{system_ctx}\n\nUSER TASK:\n{task_prompt}", is_offline=False
                        )
                        if ok_c and txt_c:
                            output = txt_c
                            chosen_model = used_m or chosen_model
                        else:
                            raise RuntimeError("No active LLM backend returned output for agent execution.")
                    else:
                        raise RuntimeError("No runtime executor configured.")
                    last_err = ""
                    break
                except Exception as exc:
                    last_err = str(exc)

            t1 = time.time()
            dur_ms = round((t1 - t0) * 1000.0, 2)
            status = "completed" if not last_err else "failed"
            self.registry.record_execution(
                {
                    "execution_id": exec_id,
                    "package_id": package_id,
                    "user_id": user_id,
                    "workspace_id": workspace_id,
                    "model_policy": model_policy,
                    "model_used": chosen_model,
                    "status": status,
                    "started_at": t0,
                    "finished_at": t1,
                    "duration_ms": dur_ms,
                    "result_summary": output[:1800],
                    "error": last_err,
                    "artifacts": [],
                }
            )
            return {
                "ok": not last_err,
                "execution_id": exec_id,
                "package_id": package_id,
                "status": status,
                "model_used": chosen_model,
                "loaded_skills": loaded_skills,
                "duration_ms": dur_ms,
                "output": output,
                "error": last_err,
            }
        finally:
            with self._lock:
                self._active_runs[package_id] = max(0, self._active_runs.get(package_id, 1) - 1)

    # ------------------------------------------------------------
    # Multi-Agent Workflow Engine (Sequential / Parallel / Conditional / Human Approval)
    # ------------------------------------------------------------
    def execute_workflow(
        self,
        workflow_name: str,
        steps: list[dict[str, Any]],
        initial_input: str,
        *,
        user_id: str = "admin",
        workspace_id: str = "default",
        runner_fn: Optional[Callable[[str, str, str], str]] = None,
        approved_tokens: Optional[set[str]] = None,
    ) -> dict[str, Any]:
        """Run a multi-agent workflow supporting sequential, parallel, conditional, retry, and human_approval steps."""
        wf_id = f"wf_{uuid.uuid4().hex[:10]}"
        approved = set(approved_tokens or ())
        step_outputs: dict[str, str] = {}
        prev_output = initial_input
        trace: list[dict[str, Any]] = []

        for idx, step in enumerate(steps):
            step_id = str(step.get("id") or f"step_{idx + 1}")
            mode = str(step.get("mode") or "sequential").lower()

            # Conditional execution check
            cond = step.get("when_contains")
            if cond and str(cond).lower() not in prev_output.lower():
                trace.append({"step_id": step_id, "status": "skipped", "reason": f"Condition '{cond}' not matched"})
                continue

            # Human approval gate
            if mode == "human_approval" or step.get("requires_approval"):
                tok = str(step.get("approval_token") or f"appr_{wf_id}_{step_id}")
                if tok not in approved:
                    with self._lock:
                        self._pending_approvals[tok] = {"workflow_id": wf_id, "step_id": step_id, "prev_output": prev_output}
                    trace.append({"step_id": step_id, "status": "awaiting_approval", "approval_token": tok})
                    return {
                        "ok": True,
                        "workflow_id": wf_id,
                        "workflow_name": workflow_name,
                        "status": "awaiting_approval",
                        "approval_token": tok,
                        "trace": trace,
                        "outputs": step_outputs,
                    }

            if mode == "parallel" and isinstance(step.get("branches"), list):
                branches = step["branches"]
                branch_results: list[str] = []
                with ThreadPoolExecutor(max_workers=min(4, max(1, len(branches)))) as ex:
                    futs = {}
                    for b in branches:
                        b_prompt = str(b.get("prompt") or "{prev_output}").replace("{prev_output}", prev_output)
                        futs[ex.submit(
                            self.execute_agent,
                            str(b["agent_id"]),
                            b_prompt,
                            user_id=user_id,
                            workspace_id=workspace_id,
                            max_retries=int(b.get("max_retries", 1)),
                            runner_fn=runner_fn,
                        )] = b
                    for fut in as_completed(futs):
                        res = fut.result()
                        if res.get("ok"):
                            branch_results.append(str(res.get("output", "")))
                        elif step.get("on_error", "stop") == "stop":
                            trace.append({"step_id": step_id, "status": "failed", "error": res.get("error", "")})
                            return {"ok": False, "workflow_id": wf_id, "status": "failed", "error": res.get("error", ""), "trace": trace, "outputs": step_outputs}
                combined = "\n\n".join(branch_results)
                step_outputs[step_id] = combined
                prev_output = combined
                trace.append({"step_id": step_id, "status": "completed", "mode": "parallel", "branches": len(branches)})
                continue

            # Sequential step
            agent_id = str(step.get("agent_id") or "")
            prompt_tpl = str(step.get("prompt") or "{prev_output}").replace("{prev_output}", prev_output)
            res = self.execute_agent(
                agent_id,
                prompt_tpl,
                user_id=user_id,
                workspace_id=workspace_id,
                max_retries=int(step.get("max_retries", 1)),
                runner_fn=runner_fn,
            )
            if not res.get("ok"):
                trace.append({"step_id": step_id, "agent_id": agent_id, "status": "failed", "error": res.get("error", "")})
                if step.get("on_error", "stop") == "stop":
                    return {"ok": False, "workflow_id": wf_id, "status": "failed", "error": res.get("error", ""), "trace": trace, "outputs": step_outputs}
                continue
            step_outputs[step_id] = str(res.get("output", ""))
            prev_output = step_outputs[step_id]
            trace.append({"step_id": step_id, "agent_id": agent_id, "status": "completed", "execution_id": res["execution_id"]})

        return {
            "ok": True,
            "workflow_id": wf_id,
            "workflow_name": workflow_name,
            "status": "completed",
            "final_output": prev_output,
            "trace": trace,
            "outputs": step_outputs,
        }

    def get_overview(self, *, user_id: str = "admin") -> dict[str, Any]:
        pkgs = self.registry.list_packages(user_id=user_id)
        by_type: dict[str, int] = {}
        by_cat: dict[str, int] = {}
        enabled_count = 0
        for p in pkgs:
            by_type[p["package_type"]] = by_type.get(p["package_type"], 0) + 1
            if p.get("effective_enabled"):
                enabled_count += 1
            for c in p.get("categories", []):
                by_cat[c] = by_cat.get(c, 0) + 1
        return {
            "total_packages": len(pkgs),
            "enabled_packages": enabled_count,
            "by_type": by_type,
            "by_category": by_cat,
            "recent_executions": self.registry.list_executions(limit=10),
            "recent_audits": self.registry.list_audit(limit=10),
            "categories": list(ENTERPRISE_CATEGORIES),
        }
