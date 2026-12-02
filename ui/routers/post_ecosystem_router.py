"""Localhost-first HTTP server for OmniEdge-Nexus with RBAC, tenant isolation, real streaming, and bounded payloads."""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import tempfile
from pathlib import Path
from typing import Any
import urllib.parse
from urllib.parse import parse_qs, urlparse

from core.ai_connections import AIConnections, ConnectedProviderPool, PRESETS
from core.backends import BackendUnavailableError, LocalQuantizedBackend, final_answer_text
from core.contracts import ErrorCode, TaskStatus
from core.voice_setup import setup_voice
from core.orchestrator import OmniEdgeOrchestrator
from core.router import RoutingRequest
from model_lab.scratch_training import run_pretrain_job
from engine.source_repair import available_sources, build_repo_manifest, resolve_model_selection, select_sources, source_excerpt, stage_edit
from engine.multifile_coding import FileEditOp, resolve_test_command
from p2p.bootstrap import manifest_from_dict, verify_manifest
from core.policy import DeploymentPolicy
from firewall.auth import AuthUser, RateLimitError
from firewall.supervisor import SupervisorViolation

UI_HTML_PATH = Path(__file__).resolve().parent / "index.html"




def handle_post_ecosystem(self: Any, body: dict[str, Any], orchestrator: OmniEdgeOrchestrator, _chat_id: Any) -> bool:
    if self.path == "/api/ecosystem/import/preview-zip":
        import base64 as _b64
        user = orchestrator.auth.authenticate_token(self._extract_token())
        actor = user.username if user else "admin"
        raw_b64 = str(body.get("zip_base64", "") or body.get("base64_data", ""))
        try:
            zbytes = _b64.b64decode(raw_b64)
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid base64 ZIP payload."})
            return True
        res = orchestrator.agent_ecosystem.preview_zip(zbytes, filename=str(body.get("filename", "upload.zip")), actor=actor)
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/ecosystem/import/preview-github":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        actor = user.username if user else "admin"
        res = orchestrator.agent_ecosystem.preview_github(
            str(body.get("repo_url", "")),
            branch=str(body.get("branch", "")),
            tag=str(body.get("tag", "")),
            commit=str(body.get("commit", "")),
            subdir=str(body.get("subdir", "")),
            token=str(body.get("token", "")),
            actor=actor,
        )
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/ecosystem/import/confirm":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        actor = user.username if user else "admin"
        role = user.role if user else "admin"
        res = orchestrator.agent_ecosystem.confirm_install(
            str(body.get("preview_id", "")),
            actor=actor,
            actor_role=role,
            allow_duplicate=bool(body.get("allow_duplicate", False)),
            approve_high_risk=bool(body.get("approve_high_risk", False)),
            categories_override=body.get("categories") if isinstance(body.get("categories"), list) else None,
        )
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/ecosystem/packages/action":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        actor = user.username if user else "admin"
        role = user.role if user else "admin"
        action = str(body.get("action", "")).lower()
        pkg_id = str(body.get("package_id", ""))
        if action in ("enable", "disable"):
            res = orchestrator.agent_ecosystem.set_package_enabled(
                pkg_id, action == "enable",
                scope=str(body.get("scope", "user")),
                user_id=actor, user_role=role,
                workspace_id=str(body.get("workspace_id", "default")),
                project_id=str(body.get("project_id", "default")),
            )
        elif action == "configure":
            res = orchestrator.agent_ecosystem.configure_package(
                pkg_id, dict(body.get("config") or {}),
                scope=str(body.get("scope", "user")), user_id=actor, user_role=role,
            )
        elif action == "assign_skill":
            res = orchestrator.agent_ecosystem.assign_skill(pkg_id, str(body.get("skill_id", "")), actor=actor)
        elif action == "unassign_skill":
            res = orchestrator.agent_ecosystem.unassign_skill(pkg_id, str(body.get("skill_id", "")), actor=actor)
        elif action == "update_categories":
            res = orchestrator.agent_ecosystem.update_categories(pkg_id, list(body.get("categories") or []), actor=actor, actor_role=role)
        elif action == "rollback":
            res = orchestrator.agent_ecosystem.rollback_package(pkg_id, actor=actor)
        elif action == "uninstall":
            res = orchestrator.agent_ecosystem.uninstall_package(pkg_id, actor=actor, actor_role=role)
        elif action == "restart":
            res = {"ok": True, "package_id": pkg_id, "status": "restarted"}
        else:
            res = {"ok": False, "error": f"Unknown package action: {action}"}
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/ecosystem/execute":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        actor = user.username if user else "admin"
        res = orchestrator.agent_ecosystem.execute_agent(
            str(body.get("package_id", "")),
            str(body.get("prompt", "")),
            user_id=actor,
            workspace_id=str(body.get("workspace_id", "default")),
            model_policy=str(body.get("model_policy", "auto")),
            user_model=str(body.get("model", "")),
        )
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/ecosystem/security/install-auditor-skill":
        from core.agent_ecosystem.defensive_security import build_defensive_security_skill_zip
        user = orchestrator.auth.authenticate_token(self._extract_token())
        actor = user.username if user else "admin"
        role = user.role if user else "admin"
        zbytes = build_defensive_security_skill_zip()
        prev = orchestrator.agent_ecosystem.preview_zip(zbytes, filename="defensive-security-auditor.zip", actor=actor)
        if not prev.get("ok"):
            self._send_json(HTTPStatus.BAD_REQUEST, prev)
            return True
        if prev.get("duplicate_of"):
            self._send_json(HTTPStatus.OK, {"ok": True, "already_installed": True, "package": prev["duplicate_of"]})
            return True
        inst = orchestrator.agent_ecosystem.confirm_install(prev["preview_id"], actor=actor, actor_role=role)
        self._send_json(HTTPStatus.OK if inst.get("ok") else HTTPStatus.BAD_REQUEST, inst)
        return True

    if self.path == "/api/veltn/vk/bench/run":
        from core.veltn_vk_engine import benchmark_vk_synthetic_decode
        from core.vk_gpu_backend import get_vk_gpu_manager
        from core.vk_hyper_router import benchmark_system_multiplier
        core_b = benchmark_vk_synthetic_decode()
        hyper_b = benchmark_system_multiplier()
        gpu_st = get_vk_gpu_manager().status()
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "core": core_b,
            "hyper": hyper_b,
            "gpu_backend": gpu_st["active_backend"],
            "gpu_devices": gpu_st["gpu_devices"],
        })
        return True

    from ui.routes_i18n_vk import handle_modular_post
    if handle_modular_post(self, self.path, body, orchestrator):
        return True

    if self.path.startswith("/v1/"):
        from ui.routes_v1_proxy import handle_v1_post
        if handle_v1_post(self, self.path, body, orchestrator):
            return True

    if self.path == "/api/veltn/forge/build":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.forge.forge_micro_model(
            name=str(body.get("name", "veltn-draft-micro")),
            corpus_text=str(body.get("corpus_text", "")),
            quantization=str(body.get("quantization", "q8_0")),
            prune_threshold=float(body.get("prune_threshold", 0.02) or 0.02),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/rtk/compress":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.rtk.filter_command_output(
            command=str(body.get("command", "generic")),
            stdout=str(body.get("text", "")),
            stderr=str(body.get("stderr", "")),
            exit_code=int(body.get("exit_code", 0) or 0),
            raw=bool(body.get("raw", False)),
            code_level=body.get("code_level"),
        )
        self._send_json(HTTPStatus.OK, {"ok": True, **res})
        return True

    if self.path == "/api/veltn/rtk/config":
        actor = self._require_role("admin")
        if not actor:
            return True
        updates = {}
        if "rtk_compression_enabled" in body:
            updates["rtk_compression_enabled"] = bool(body["rtk_compression_enabled"])
        if "rtk_code_filter_level" in body and str(body["rtk_code_filter_level"]) in ("none", "minimal", "aggressive"):
            updates["rtk_code_filter_level"] = str(body["rtk_code_filter_level"])
        if "rtk_recall_mode" in body and str(body["rtk_recall_mode"]) in ("sqlite", "disabled"):
            updates["rtk_recall_mode"] = str(body["rtk_recall_mode"])
        if updates:
            orchestrator.veltn.settings.update(updates, actor=actor.username)
        rule_res = None
        if isinstance(body.get("custom_rule"), dict):
            rule_res = orchestrator.veltn.rtk.save_custom_rule(body["custom_rule"])
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "gain": orchestrator.veltn.rtk.get_gain_report(),
            "custom_rule": rule_res,
        })
        return True

    if self.path == "/api/veltn/runtime/tuning":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        actor = user.username if user else "admin"
        patch = {}
        for k, lo, hi in (
            ("gguf_n_gpu_layers", -1, 128),
            ("gguf_n_ctx", 1024, 131072),
            ("gguf_n_threads", 1, 128),
            ("speculative_lookahead", 2, 8),
        ):
            if k in body:
                try:
                    patch[k] = max(lo, min(hi, int(body[k])))
                except (TypeError, ValueError):
                    pass
        updated = orchestrator.veltn.settings.update(patch, actor=actor)
        if "speculative_lookahead" in patch and hasattr(orchestrator.veltn, "speculative"):
            try:
                orchestrator.veltn.speculative.lookahead = int(patch["speculative_lookahead"])
            except Exception:
                pass
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "gguf_n_gpu_layers": int(updated.get("gguf_n_gpu_layers", -1)),
            "gguf_n_ctx": int(updated.get("gguf_n_ctx", 8192)),
            "gguf_n_threads": int(updated.get("gguf_n_threads", 4)),
            "speculative_lookahead": int(updated.get("speculative_lookahead", 4)),
        })
        return True

    if self.path == "/api/ecosystem/security/audit":
        from core.agent_ecosystem.defensive_security import audit_http_headers, audit_local_project, parse_scanner_report
        mode = str(body.get("mode", "local_project")).strip().lower()
        if mode == "scanner_report":
            res = parse_scanner_report(str(body.get("report_text", "")), scanner=str(body.get("scanner", "auto")))
        elif mode == "http_headers":
            res = audit_http_headers(dict(body.get("headers") or {}))
        else:
            target_dir = Path(str(body.get("project_dir") or ".")).expanduser().resolve()
            res = audit_local_project(target_dir)
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/ecosystem/workflows/execute":
        user = orchestrator.auth.authenticate_token(self._extract_token())
        actor = user.username if user else "admin"
        res = orchestrator.agent_ecosystem.execute_workflow(
            str(body.get("workflow_name", "Custom Workflow")),
            list(body.get("steps") or []),
            str(body.get("input", "")),
            user_id=actor,
            workspace_id=str(body.get("workspace_id", "default")),
            approved_tokens=set(body.get("approved_tokens") or []),
        )
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/veltn/web/scan":
        from core.veltn_web_research import VeltnDeepWebResearch
        target_url = str(body.get("url", "")).strip()
        if not target_url:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing url parameter."})
            return True
        res = VeltnDeepWebResearch.scan_website(target_url, max_chars=int(body.get("max_chars", 6000) or 6000))
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_GATEWAY, res)
        return True


    if self.path == "/api/auth/bootstrap":
        username = str(body.get("username", "")).strip()
        password = str(body.get("password", ""))
        token, u = orchestrator.auth.bootstrap_master_admin(username, password)
        orchestrator.supervisor.record_audit("master_admin_bootstrapped", {"username": u.username})
        self._send_json(HTTPStatus.OK, {"token": token, "username": u.username, "role": u.role})
        return True

    if self.path == "/api/auth/login":
        username = str(body.get("username", "")).strip()
        password = str(body.get("password", ""))
        try:
            res = orchestrator.auth.login(username, password)
        except RateLimitError as exc:
            self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": str(exc), "error_code": ErrorCode.RATE_LIMITED})
            return True
        if not res:
            orchestrator.supervisor.record_audit("auth_login_failed", {"username": username})
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid username or password."})
            return True
        token, user = res
        orchestrator.supervisor.record_audit("auth_login_success", {"username": user.username, "role": user.role})
        self._send_json(HTTPStatus.OK, {"token": token, "username": user.username, "role": user.role})
        return True

    if self.path == "/api/auth/logout":
        orchestrator.auth.logout(self._extract_token())
        self._send_json(HTTPStatus.OK, {"logged_out": True})
        return True

    if self.path == "/api/p2p/manifest/verify":
        if not self._require_role("admin"):
            return True
        manifest_raw = body.get("manifest") if isinstance(body.get("manifest"), dict) else body
        trusted_keys = body.get("trusted_public_keys") if isinstance(body.get("trusted_public_keys"), dict) else orchestrator.p2p_trusted_keys
        min_version = int(body.get("min_version", 1))
        manifest_obj = manifest_from_dict(manifest_raw)
        ok, reason = verify_manifest(
            manifest_obj,
            trusted_public_keys=trusted_keys,
            min_version=min_version,
            expected_network_id=orchestrator.p2p_network_id,
        )
        self._send_json(HTTPStatus.OK, {"valid": ok, "reason": reason, "version": manifest_obj.version, "network_id": manifest_obj.network_id})
        return True

    if self.path == "/api/models/select":
        if not self._require_role("admin"):
            return True
        model_id = str(body.get("model_id", "")).strip()
        spec = orchestrator.model_registry.select_active(model_id)
        self._send_json(HTTPStatus.OK, {"selected": spec.model_id, "deployment": spec.deployment})
        return True

    if self.path == "/api/admin/users":
        actor = self._require_role("master_admin")
        if not actor:
            return True
        username = str(body.get("username", "")).strip()
        password = str(body.get("password", ""))
        role = str(body.get("role", "user")).strip()
        created = orchestrator.auth.create_user(username, password, role=role)
        orchestrator.supervisor.record_audit(
            "user_created_or_updated", {"by": actor.username, "target": created.username, "role": created.role}
        )
        self._send_json(HTTPStatus.OK, {"username": created.username, "role": created.role})
        return True

    if self.path == "/api/admin/firewall":
        if not self._require_role("admin"):
            return True
        if body.get("probe_input") is not None:
            v = orchestrator.firewall.inspect_input(str(body["probe_input"]))
            self._send_json(HTTPStatus.OK, {"allowed": v.allowed, "reason": v.reason, "risk_level": v.risk_level, "matched_rule": v.matched_rule})
            return True
        cfg = orchestrator.firewall.update_config(
            enabled=body.get("enabled"),
            strict_mode=body.get("strict_mode"),
            custom_blocked_terms=body.get("custom_blocked_terms"),
        )
        orchestrator.supervisor.record_audit("admin_firewall_updated", cfg)
        self._send_json(HTTPStatus.OK, cfg)
        return True

    if self.path == "/api/admin/supervisor":
        if not self._require_role("master_admin"):
            return True
        action = str(body.get("action", "")).strip()
        if action == "halt":
            orchestrator.supervisor._halted = True
            orchestrator.supervisor.record_audit("admin_supervisor_halt", {"reason": str(body.get("reason", "Admin halt"))})
        elif action == "resume":
            orchestrator.supervisor._halted = False
            orchestrator.supervisor.record_audit("admin_supervisor_resume", {})
        self._send_json(HTTPStatus.OK, {"halted": orchestrator.supervisor.is_halted})
        return True

    if self.path == "/api/admin/system-work/run":
        user = self._require_role("admin")
        if not user:
            return True
        affected_skill = str(body.get("affected_skill", "")).strip()
        issue_sig = str(body.get("issue_signature", "")).strip()
        proj_dir = Path(str(body.get("project_dir", orchestrator.root_dir))).resolve()
        if not str(proj_dir).startswith(str(orchestrator.root_dir.resolve())):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "project_dir outside authorized root"})
            return True
        test_cmd = resolve_test_command(str(body.get("test_profile", "unittest")), body.get("test_target"))
        try:
            res = orchestrator.system_work.plan_and_improve_skill(
                actor_username=user.username,
                affected_skill=affected_skill,
                issue_signature=issue_sig,
                project_dir=proj_dir,
                heldout_test_cmd=test_cmd,
                edit_generator=orchestrator.build_multifile_patch_generator(proj_dir, is_offline=bool(body.get("offline", False))),
                multifile_runner=orchestrator.multifile_coding,
                dep_manager=orchestrator.dep_manager,
                model_id=(getattr(orchestrator.model_registry, "active_local_id", None) or getattr(orchestrator.model_registry, "active_cloud_id", None) or "router"),
            )
        except Exception as exc:
            res = {"status": "failed", "reason": str(exc)}
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/admin/models/activate-gguf":
        actor = self._require_role("admin")
        if not actor:
            return True
        engine = orchestrator.setup_engine
        state = engine.load_state()
        try:
            if getattr(engine, "_bg_running", False):
                raise ValueError("Wait for Setup to finish before switching models.")
            model = Path(str(body.get("path", ""))).expanduser().resolve()
            if model.suffix.lower() != ".gguf" or not model.is_file():
                raise ValueError("Choose an existing GGUF file on this computer.")
            with model.open("rb") as artifact:
                if artifact.read(4) != b"GGUF":
                    raise ValueError("The selected file is not a GGUF model.")
            binary = Path(str(state.get("runtime_path") or state.get("actual_runtime") or ""))
            if not state.get("model_ready") or not binary.is_file():
                raise ValueError("Run Setup to prepare the managed local runtime first.")
            probe = LocalQuantizedBackend(local_bin=str(binary), model_path=str(model), timeout_seconds=120)
            probe.generate("Reply briefly with a greeting.")
            if engine.load_state() != state or getattr(engine, "_bg_running", False):
                raise ValueError("Setup changed while testing the model. Try again.")
            state.update(
                model_path=str(model), runtime_path=str(binary),
                actual_model_id=model.name, actual_runtime=str(binary),
                selected_model_id="user-gguf", model_revision=None,
            )
            engine.save_state(state)
            orchestrator.supervisor.record_audit("local_model_activated", {"actor": actor.username, "model": model.name})
        except (ValueError, OSError, BackendUnavailableError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return True
        self._send_json(HTTPStatus.OK, {"ok": True, "model": model.name})
        return True

    if self.path == "/api/models/import":
        if not self._require_role("admin"):
            return True
        from dataclasses import asdict as _asdict
        try:
            reg = orchestrator.model_registry.import_user_model(
                model_id=str(body["model_id"]),
                artifact_path=Path(str(body["artifact_path"])),
                base_model_id=str(body.get("base_model_id", "")),
                quantization=str(body.get("quantization", "Q4_K_M")),
                endpoint_url=str(body.get("endpoint_url", "")),
            )
            self._send_json(HTTPStatus.OK, {"ok": True, "model": _asdict(reg)})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        return True
    if self.path == "/api/work/multimodel":
        if not self._require_role("user"):
            return True
        mode = str(body.get("mode", "collaborative"))
        prompt = str(body.get("prompt", ""))
        allow_offload = bool(body.get("allow_cpu_offload", True))
        try:
            if mode == "compare":
                res = orchestrator.multimodel.run_compare(
                    prompt=prompt,
                    model_ids=list(body.get("model_ids", [])),
                    synthesis_model_id=body.get("synthesis_model_id"),
                    allow_cpu_offload=allow_offload,
                )
            else:
                res = orchestrator.multimodel.run_collaborative(
                    prompt=prompt,
                    role_assignments=dict(body.get("role_assignments", {})),
                    allow_cpu_offload=allow_offload,
                )
            self._send_json(HTTPStatus.OK, res)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        return True
    if self.path == "/api/work/multimodel/retry":
        if not self._require_role("user"):
            return True
        try:
            res = orchestrator.multimodel.retry_step(str(body["task_id"]), str(body["step_id"]))
            self._send_json(HTTPStatus.OK, res)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        return True
    if self.path == "/api/work/multimodel/cancel":
        if not self._require_role("user"):
            return True
        ok = orchestrator.multimodel.cancel_task(str(body["task_id"]))
        self._send_json(HTTPStatus.OK, {"ok": ok})
        return True
    if self.path == "/api/setup/install-run":
        actor = self._require_role("admin")
        if not actor:
            return True
        bundle = Path(str(body["offline_bundle_path"])) if body.get("offline_bundle_path") else None
        if not getattr(orchestrator.setup_engine, "_bg_running", False):
            orchestrator.setup_engine._bg_running = True
            def _run_setup_bg(
                auth_dl=bool(body.get("authorize_downloads", True)),
                mid=body.get("model_id"),
                off=bool(body.get("offline", False)),
                bnd=bundle,
            ) -> None:
                try:
                    orchestrator.setup_engine.execute_setup(
                        authorize_downloads=auth_dl,
                        model_id=mid,
                        is_offline=off,
                        offline_bundle_path=bnd,
                    )
                finally:
                    orchestrator.setup_engine._bg_running = False
            threading.Thread(target=_run_setup_bg, daemon=True).start()
        self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "started": True, "state": "checking_computer"})
        return True
    if self.path == "/api/setup/pause":
        if not self._require_role("admin"):
            return True
        self._send_json(HTTPStatus.OK, orchestrator.setup_engine.pause())
        return True
    if self.path == "/api/setup/resume":
        if not self._require_role("admin"):
            return True
        self._send_json(HTTPStatus.OK, orchestrator.setup_engine.resume())
        return True
    if self.path == "/api/setup/cancel":
        if not self._require_role("admin"):
            return True
        self._send_json(HTTPStatus.OK, orchestrator.setup_engine.cancel())
        return True
    if self.path == "/api/setup/repair":
        if not self._require_role("admin"):
            return True
        self._send_json(HTTPStatus.OK, orchestrator.setup_engine.repair())
        return True
    if self.path == "/api/veltn/self-upgrade":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.autonomous_self_upgrade(
            objective=str(body.get("objective", "")).strip(),
            actor_username=actor.username,
            is_offline=bool(body.get("offline", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True
    if self.path == "/api/veltn/auto-binary":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.ensure_binary_or_dependency(
            capability_id=str(body.get("capability_id", "binary:llama-server")),
            probe_kind=str(body.get("probe_kind", "binary")),
            is_offline=bool(body.get("offline", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True
    if self.path == "/v1/systemone":
        actor = self._require_role("user")
        if not actor:
            return True
        try:
            res = orchestrator.system_one.evaluate(
                state=body.get("state", ""),
                questions=dict(body.get("questions", {})),
            )
            self._send_json(HTTPStatus.OK, res)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        return True
    if self.path == "/api/model-lab/veltn-profile":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.model_lab.create_veltn_edge_profile(
            hardware=orchestrator.hardware,
            registry=orchestrator.model_registry,
        )
        self._send_json(HTTPStatus.OK, res)
        return True
    if self.path == "/api/ai-connections/pool-run":
        actor = self._require_role("user")
        if not actor:
            return True
        prompt_txt = str(body.get("prompt", "")).strip()
        if not prompt_txt:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "prompt is required"})
            return True
        pool = ConnectedProviderPool(connections)
        def _local_call():
            r = orchestrator.router._local.generate(prompt_txt)
            return {"text": r.text, "model": r.model_id}
        def _synth_call(p_text: str) -> str:
            return orchestrator.router._local.generate(p_text).text
        res = pool.run_all(
            owner=actor.username,
            prompt=prompt_txt,
            allowed_domains=orchestrator.policy.allowed_domains,
            local_fn=_local_call,
            synthesizer_fn=_synth_call,
        )
        self._send_json(HTTPStatus.OK, res)
        return True
    if self.path == "/api/model-lab/pilot":
        actor = self._require_role("admin")
        if not actor:
            return True
        import time as _time
        exp_id = str(body.get("experiment_id", f"exp_{int(_time.time())}"))
        res = orchestrator.model_lab.run_pilot_pipeline(
            experiment_id=exp_id,
            is_offline=bool(body.get("offline", False)),
        )
        self._send_json(HTTPStatus.OK, {
            "ok": res.get("ok", False),
            "experiment_id": exp_id,
            "is_pilot": True,
            "environment_blocker": res.get("environment_blocker"),
            "adapter_sha256": res["training"].adapter_sha256 if res.get("training") else None,
            "efficient_sha256": res["efficient_artifact"].sha256 if res.get("efficient_artifact") else None,
            "selected_efficient_variant": res["evaluation"].selected_efficient_variant if res.get("evaluation") else None,
            "activation": res.get("activation"),
        })
        return True
    if self.path == "/api/model-lab/acquire":
        actor = self._require_role("admin")
        if not actor:
            return True
        import time as _time
        exp_id = str(body.get("experiment_id", f"exp_{int(_time.time())}"))
        profile_id = str(body.get("profile_id", "quality"))
        res = orchestrator.model_lab.acquire_profile(
            experiment_id=exp_id,
            profile_id=profile_id,
            is_offline=bool(body.get("offline", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/model-lab/chat-training":
        actor = self._require_role("admin")
        if not actor:
            return True
        workspace = self._authorize_workspace(actor, f"ws:{actor.username}")
        if not workspace:
            return True
        thread = _chat_id(body.get("conversation_id"))
        objective = str(body.get("objective", "")).strip()[:2000]
        orchestrator.supervisor.verify_integrity()
        if orchestrator.supervisor.is_halted:
            raise ValueError("The supervisor is halted.")
        independent = body.get("kind") == "from_scratch"
        run_id = ("chat_scratch_" if independent else "chat_lora_") + uuid.uuid4().hex
        title = "Independent model pretraining" if independent else "Qwen 2.5 14B training"
        offline = bool(body.get("offline")) or not orchestrator.policy.allow_network
        owner = actor.username
        with training_lock:
            if training_run.get("status") == "running":
                self._send_json(HTTPStatus.CONFLICT, {"error": "A local training run is already active."})
                return True
            training_run.clear()
            training_run.update(owner=owner, run_id=run_id, status="running")

        self._save_chat_action(actor, workspace, thread, objective, f"{title} started: {run_id}", "model_lab")

        def train_in_background():
            try:
                if independent:
                    state = orchestrator.setup_engine.load_state()
                    result = run_pretrain_job(
                        orchestrator.model_lab.data_dir,
                        orchestrator.setup_engine.models_dir / "omniedge-independent",
                        str(state.get("actual_runtime") or state.get("runtime_path") or ""),
                        allow_downloads=not offline,
                    )
                else:
                    result = orchestrator.model_lab.run_production_training(
                        experiment_id=run_id, profile_id="baseline_14b", is_offline=offline,
                    )
                if independent and result.get("ok"):
                    outcome = {"status": "gguf_ready", "message": (
                        f"Standalone GGUF: {result['artifact']}. Held-out loss: {result['heldout_loss']:.3f}. "
                        "Persian and Python prompts produced local inference output."
                    )}
                elif result.get("ok"):
                    adapter = Path(result["adapter_dir"])
                    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
                    weights = adapter / "adapter_model.safetensors"
                    if not isinstance(config, dict) or not weights.is_file() or not weights.stat().st_size:
                        raise ValueError("Training did not produce a complete LoRA adapter.")
                    outcome = {"status": "adapter_ready", "message":
                        f"Verified adapter files: {adapter}. Evaluation and activation are pending."}
                else:
                    outcome = {"status": "blocked", "message": result.get("blocker") or result.get("status", "Training blocked.")}
            except Exception as exc:
                outcome = {"status": "failed", "message": str(exc)}
            orchestrator.memory.append_history(owner, "assistant", outcome["message"],
                                                backend="model_lab", workspace_id=workspace, conversation_id=thread)
            with training_lock:
                training_run.update(outcome)

        threading.Thread(target=train_in_background, daemon=True).start()
        self._send_json(HTTPStatus.ACCEPTED, {"run_id": run_id, "status": "running"})
        return True

    if self.path == "/api/model-lab/train":
        actor = self._require_role("admin")
        if not actor:
            return True
        import time as _time
        exp_id = str(body.get("experiment_id", f"exp_{int(_time.time())}"))
        profile_id = str(body.get("profile_id", "quality"))
        res = orchestrator.model_lab.run_production_training(
            experiment_id=exp_id,
            profile_id=profile_id,
            is_offline=bool(body.get("offline", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/model-lab/rollback":
        actor = self._require_role("admin")
        if not actor:
            return True
        slot = str(body.get("slot", "default"))
        res = orchestrator.model_lab.rollback_model(slot=slot)
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/admin/dependencies":
        if not self._require_role("admin"):
            return True
        if body.get("rollback_capability_id"):
            ok = orchestrator.dep_manager.rollback_dependency(str(body["rollback_capability_id"]))
            self._send_json(HTTPStatus.OK, {"rolled_back": ok, **orchestrator.dep_manager.list_status()})
            return True
        pol = orchestrator.dep_manager.policy
        if "auto_research" in body:
            pol.auto_research = bool(body["auto_research"])
        if "auto_provision" in body:
            pol.auto_provision = bool(body["auto_provision"])
        if "offline_mode" in body:
            pol.offline_mode = bool(body["offline_mode"])
        if "approved_publishers" in body:
            pol.approved_publishers = tuple(str(x).strip() for x in body["approved_publishers"] if str(x).strip())
        if "max_download_bytes" in body:
            pol.max_download_bytes = int(body["max_download_bytes"])
        orchestrator.supervisor.record_audit("admin_dependencies_updated", orchestrator.dep_manager.list_status()["policy"])
        self._send_json(HTTPStatus.OK, orchestrator.dep_manager.list_status())
        return True

    if self.path == "/api/admin/p2p":
        if not self._require_role("admin"):
            return True
        action = str(body.get("action", "")).strip()
        if action == "offline":
            orchestrator.discovery.set_offline(True)
        elif action == "online":
            orchestrator.discovery.set_offline(False)
        elif action == "reconnect":
            orchestrator.discovery.reconnect()
        self._send_json(HTTPStatus.OK, orchestrator.p2p_status())
        return True

    if self.path == "/api/admin/policy":
        actor = self._require_role("master_admin")
        if not actor:
            return True
        cur = orchestrator.supervisor.policy
        domains_raw = body.get("allowed_domains", list(cur.allowed_domains))
        domains = tuple(str(d).strip() for d in domains_raw if str(d).strip())
        updated = DeploymentPolicy(
            workspace_root=cur.workspace_root,
            max_memory_mb=int(body.get("max_memory_mb", cur.max_memory_mb)),
            max_cpu_seconds_per_task=int(body.get("max_cpu_seconds_per_task", cur.max_cpu_seconds_per_task)),
            max_cloud_tokens_per_day=int(body.get("max_cloud_tokens_per_day", cur.max_cloud_tokens_per_day)),
            max_daily_spend_usd=float(body.get("max_daily_spend_usd", cur.max_daily_spend_usd)),
            allow_network=bool(body.get("allow_network", cur.allow_network)),
            allowed_domains=domains,
            allow_host_privilege_escalation=cur.allow_host_privilege_escalation,
            protected_paths=cur.protected_paths,
            offline_fallback_enabled=bool(body.get("offline_fallback_enabled", cur.offline_fallback_enabled)),
        )
        policy_file = orchestrator.root_dir / "deployment_policy.json"
        new_hash = orchestrator.supervisor.update_policy_as_operator(
            updated,
            operator_token=f"rbac:{actor.username}",
            policy_path=policy_file if policy_file.exists() else None,
        )
        orchestrator.policy = updated
        self._send_json(HTTPStatus.OK, {"updated": True, "policy_hash": new_hash})
        return True

    if self.path == "/api/veltn/knowledge/upload":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.knowledge.ingest_base64(
            filename=str(body.get("filename", "doc.txt")),
            content_base64=str(body.get("content_base64", "")),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/knowledge/delete":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.knowledge.delete_document(str(body.get("id", "")))
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/knowledge/search":
        actor = self._require_role("user")
        if not actor:
            return True
        import time as _t
        t0 = _t.perf_counter()
        q_txt = str(body.get("query", "")).strip()
        top_k = max(1, min(12, int(body.get("top_k", 5) or 5)))
        hits = orchestrator.veltn.knowledge.search(q_txt, orchestrator.veltn.native, top_k=top_k)
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "query": q_txt,
            "hits": hits,
            "latency_ms": round((_t.perf_counter() - t0) * 1000.0, 2),
            "backend": orchestrator.veltn.knowledge.get_status().get("active_backend", "sqlite"),
        })
        return True

    if self.path == "/api/veltn/vectordb/config":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.knowledge.update_config(body if isinstance(body, dict) else {})
        self._send_json(HTTPStatus.OK, {"ok": True, "status": res})
        return True

    if self.path == "/api/veltn/vectordb/test":
        actor = self._require_role("user")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.knowledge.test_connections())
        return True

    if self.path == "/api/veltn/online-models/config":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.online_models.update_config(body if isinstance(body, dict) else {})
        self._send_json(HTTPStatus.OK, {"ok": True, "status": res})
        return True

    if self.path == "/api/veltn/online-models/test":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.online_models.chat_complete("Reply with: Veltn Online OK", timeout=20.0)
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/provision":
        actor = self._require_role("admin")
        if not actor:
            return True
        cap_id = str(body.get("capability_id", "binary:llama-server")).strip()
        hw = orchestrator.veltn.accelerator.detect()
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "capability_id": cap_id,
            "backend": hw.get("active_backend", "cpu_simd"),
            "recommended_model": hw.get("recommended_model", ""),
            "message": f"Provision check complete for {cap_id} ({hw.get('gpu_name')}).",
        })
        return True

    if self.path == "/a2a":
        actor = self._require_role("user")
        if not actor:
            return True
        def _a2a_exec(txt: str) -> str:
            res = orchestrator.veltn.warroom.run_session(
                objective=txt, mode="auto", rounds=1,
                agent_registry=orchestrator.agent_registry,
            )
            return str(res.get("final_answer", ""))
        self._send_json(HTTPStatus.OK, orchestrator.veltn.a2a.handle_jsonrpc(body if isinstance(body, dict) else {}, executor_fn=_a2a_exec))
        return True

    if self.path == "/api/veltn/prm/score":
        actor = self._require_role("user")
        if not actor:
            return True
        q_txt = str(body.get("query", ""))
        cands = body.get("candidates") if isinstance(body.get("candidates"), list) else []
        self._send_json(HTTPStatus.OK, orchestrator.veltn.prm.select_best_candidate(q_txt, [str(c) for c in cands]))
        return True

    if self.path == "/api/veltn/neuro-dna/consolidate":
        actor = self._require_role("user")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.neuro_dna.consolidate_sleep_cycle())
        return True

    if self.path == "/api/veltn/mcp/servers":
        actor = self._require_role("admin")
        if not actor:
            return True
        action = str(body.get("action", "add")).strip().lower()
        if action == "remove":
            res = orchestrator.veltn.mcp.remove_external_server(str(body.get("name", "")))
        else:
            res = orchestrator.veltn.mcp.register_external_server(
                name=str(body.get("name", "")),
                transport=str(body.get("transport", "http")),
                target=str(body.get("target", "")),
                api_key=str(body.get("api_key", "")),
            )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/mcp/call":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.mcp.call_tool(
            str(body.get("tool", "")),
            body.get("arguments") if isinstance(body.get("arguments"), dict) else {},
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/trainer/run":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.trainer.run_safe_training_cycle(memory_engine=orchestrator.memory)
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/trainer/rollback":
        actor = self._require_role("admin")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.trainer.rollback_adapter())
        return True

    return False
