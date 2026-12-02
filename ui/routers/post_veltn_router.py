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




def handle_post_veltn(self: Any, body: dict[str, Any], orchestrator: OmniEdgeOrchestrator, _chat_id: Any) -> bool:
    if self.path == "/api/veltn/omnimodal/generate-image":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.omnimodal.generate_image(
            prompt=str(body.get("prompt", "")),
            width=int(body.get("width", 512) or 512),
            height=int(body.get("height", 320) or 320),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/omnimodal/generate-video":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.omnimodal.generate_video(
            prompt=str(body.get("prompt", "")),
            duration_sec=int(body.get("duration_sec", 3) or 3),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/omnimodal/analyze":
        actor = self._require_role("user")
        if not actor:
            return True
        import base64 as _b64
        fname = str(body.get("filename", "file.bin"))
        raw = _b64.b64decode(str(body.get("content_base64", "")))
        auto_learn = bool(body.get("auto_learn", True))
        res = orchestrator.veltn.omnimodal.parse_any_file(
            fname, raw,
            auto_learn_kb=(orchestrator.veltn.knowledge if auto_learn else None),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/updater/check":
        actor = self._require_role("user")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.updater.check_for_updates(str(body.get("manifest_url", ""))))
        return True

    if self.path == "/api/veltn/marketplace/install":
        actor = self._require_role("user")
        if not actor:
            return True
        sid = str(body.get("id", "")).strip()
        self._send_json(HTTPStatus.OK, orchestrator.veltn.marketplace.install_skill(sid, orchestrator.veltn.skills))
        return True

    if self.path == "/api/veltn/quantum/run":
        actor = self._require_role("user")
        if not actor:
            return True
        nq = int(body.get("num_qubits", 2) or 2)
        gates = body.get("gates") or [{"gate": "H", "target": 0}, {"gate": "CX", "control": 0, "target": 1}]
        shots = int(body.get("shots", 1024) or 1024)
        res = orchestrator.veltn.quantum.run_circuit(nq, gates, shots=shots)
        res.pop("_raw_state", None)
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/autoroute/preview":
        actor = self._require_role("user")
        if not actor:
            return True
        p_txt = str(body.get("prompt", "")).strip()
        has_apis_p = bool(getattr(orchestrator, "ai_connections", None) and orchestrator.ai_connections.list_connections(enabled_only=True))
        dec = orchestrator.veltn.autorouter.route(
            p_txt,
            is_offline=bool(body.get("is_offline", False)),
            needs_web=orchestrator.veltn.needs_live_web_search(p_txt),
            has_connected_apis=has_apis_p,
            from_work_studio=bool(body.get("from_work_studio", False)),
        )
        self._send_json(HTTPStatus.OK, {"ok": True, "route": dec.to_dict()})
        return True

    if self.path == "/api/veltn/sentinel/toggle":
        actor = self._require_role("user")
        if not actor:
            return True
        en = bool(body.get("enabled", True))
        self._send_json(HTTPStatus.OK, orchestrator.veltn.sentinel.set_enabled(en))
        return True

    if self.path == "/api/veltn/sentinel/llm-rotation":
        actor = self._require_role("user")
        if not actor:
            return True
        profs = body.get("profiles") or []
        rot = bool(body.get("rotate", True))
        self._send_json(HTTPStatus.OK, orchestrator.veltn.sentinel.configure_llm_rotation(list(profs), rotate=rot))
        return True

    if self.path == "/api/veltn/sentinel/approvals/decide":
        actor = self._require_role("user")
        if not actor:
            return True
        req_id = str(body.get("req_id", "")).strip()
        approved = bool(body.get("approved", False))
        self._send_json(HTTPStatus.OK, orchestrator.veltn.sentinel.decide_approval(req_id, approved))
        return True

    if self.path == "/api/veltn/sentinel/scope":
        actor = self._require_role("user")
        if not actor:
            return True
        hosts = body.get("hosts") or []
        if isinstance(hosts, str):
            hosts = [h.strip() for h in hosts.split(",") if h.strip()]
        allow_lb = body.get("allow_loopback")
        scoped = orchestrator.veltn.sentinel.guard.set_scope(list(hosts), allow_loopback=allow_lb)
        self._send_json(HTTPStatus.OK, {"ok": True, "scope_hosts": scoped, "allow_loopback": orchestrator.veltn.sentinel.guard.allow_loopback_for_local_tests})
        return True

    if self.path == "/api/veltn/sentinel/audit":
        actor = self._require_role("user")
        if not actor:
            return True
        mode = str(body.get("mode", "http")).strip().lower()
        target = str(body.get("target", "")).strip()
        if mode != "posture" and not target:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "target is required"})
            return True
        if mode == "posture":
            res = orchestrator.veltn.sentinel.audit_veltn_posture({
                "policy_mode": getattr(orchestrator.policy, "policy_mode", "open"),
                "allow_remote_bind": bool(os.environ.get("VELTN_ALLOW_REMOTE_BIND") == "1"),
                "https_enabled": bool(os.environ.get("VELTN_HTTPS") == "1"),
            })
        elif mode == "local":
            res = orchestrator.veltn.sentinel.audit_local_directory(Path(target))
        else:
            res = orchestrator.veltn.sentinel.audit_http_target(target)
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/veltn/polyglot/install":
        actor = self._require_role("user")
        if not actor:
            return True
        lang = str(body.get("language") or body.get("id") or "").strip()
        if not lang:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "language is required"})
            return True
        res = orchestrator.veltn.polyglot.install_runtime(lang)
        self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        return True

    if self.path == "/api/veltn/polyglot/verify":
        actor = self._require_role("user")
        if not actor:
            return True
        lang = str(body.get("language", "python")).strip()
        code = str(body.get("code", ""))
        self._send_json(HTTPStatus.OK, orchestrator.veltn.polyglot.verify_code(lang, code))
        return True

    if self.path == "/api/veltn/warroom/run":
        actor = self._require_role("user")
        if not actor:
            return True
        objective = str(body.get("objective", "")).strip()
        if not objective:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Objective is required."})
            return True
        has_apis = bool(getattr(orchestrator, "ai_connections", None) and orchestrator.ai_connections.list_connections(enabled_only=True))
        auto_dec = orchestrator.veltn.autorouter.route(
            objective, is_offline=bool(body.get("is_offline", False)),
            needs_web=orchestrator.veltn.needs_live_web_search(objective),
            has_connected_apis=has_apis, from_work_studio=True,
        )
        req_mode = str(body.get("mode", "auto")).strip()
        mode = auto_dec.warroom_mode if req_mode in ("", "auto") else req_mode
        rounds = max(1, min(3, int(body.get("rounds") or auto_dec.warroom_rounds)))
        ws_id = str(body.get("workspace_id", "default"))
        is_offline = bool(body.get("is_offline", False))

        # Gather shared context (Vector DB Knowledge + Live Web when needed)
        shared_parts = []
        kb_hits = orchestrator.veltn.knowledge.search(objective, orchestrator.veltn.native, top_k=3)
        if kb_hits:
            shared_parts.append(orchestrator.veltn.knowledge.build_rag_context(kb_hits))
        if (not is_offline) and orchestrator.veltn.needs_live_web_search(objective):
            wres = orchestrator.veltn.run_live_web_search(objective, max_results=4)
            if wres:
                shared_parts.append("WEB RESULTS:\n" + "\n".join(f"- [{w['title']}]({w['url']}): {w.get('page_excerpt') or w['snippet']}" for w in wres))
        shared_ctx = "\n\n".join(shared_parts)

        def _warroom_llm(sys_p: str, usr_p: str) -> str:
            try:
                _dec, _lng, it = orchestrator.stream_query(
                    usr_p, is_offline=is_offline, user_id=actor.username, workspace_id=ws_id,
                    deep=False, reference=sys_p, conversation_id=None,
                )
                return "".join(ch for ch in it if ch).replace("[end of text]", "").replace("<|im_end|>", "").strip()
            except Exception:
                return ""

        res = orchestrator.veltn.warroom.run_session(
            objective=objective,
            mode=mode,
            rounds=rounds,
            generate_fn=_warroom_llm,
            agent_registry=orchestrator.agent_registry,
            context_block=shared_ctx,
        )
        self._send_json(HTTPStatus.OK, {"ok": True, "session": res})
        return True

    if self.path == "/api/veltn/dataset/export":
        actor = self._require_role("admin")
        if not actor:
            return True
        from core.veltn_knowledge import export_training_dataset
        out_p = orchestrator.veltn.knowledge.data_dir / "veltn_dataset.jsonl"
        res = export_training_dataset(
            orchestrator.veltn.knowledge,
            orchestrator.veltn.skills,
            memory_engine=orchestrator.memory,
            out_path=out_p,
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/browser/read":
        actor = self._require_role("user")
        if not actor:
            return True
        from core.veltn_browser import VeltnUserBrowser
        url = str(body.get("url", "")).strip()
        self._send_json(HTTPStatus.OK, VeltnUserBrowser.read_public_page(url))
        return True

    if self.path == "/api/veltn/browser/open-external":
        actor = self._require_role("user")
        if not actor:
            return True
        from core.veltn_browser import VeltnUserBrowser
        url = str(body.get("url", "")).strip()
        self._send_json(HTTPStatus.OK, VeltnUserBrowser.open_in_system_browser(url))
        return True

    if self.path == "/api/veltn/self-healer/scan":
        actor = self._require_role("admin")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.self_healer.scan_system_gaps())
        return True

    if self.path == "/api/veltn/settings":
        actor = self._require_role("admin")
        if not actor:
            return True
        patch_body = body if isinstance(body, dict) else {}
        saved_cfg = orchestrator.veltn.settings.update(
            patch_body,
            actor=actor.username,
            reason="ui_permissions_update",
        )
        applied_policy = None
        if "policy_mode" in patch_body:
            from core.veltn_settings import apply_policy_mode_to_runtime
            applied_policy = apply_policy_mode_to_runtime(
                str(saved_cfg.get("policy_mode", "open")), orchestrator
            )
        resp_obj = {"ok": True, "settings": saved_cfg}
        if applied_policy is not None:
            resp_obj["applied_policy"] = applied_policy
        self._send_json(HTTPStatus.OK, resp_obj)
        return True

    if self.path == "/api/veltn/permissions/preset":
        actor = self._require_role("admin")
        if not actor:
            return True
        preset = str((body or {}).get("preset", "")).strip()
        try:
            from core.veltn_settings import apply_policy_mode_to_runtime
            saved_cfg = orchestrator.veltn.settings.apply_preset(preset, actor=actor.username)
            applied_policy = apply_policy_mode_to_runtime(
                str(saved_cfg.get("policy_mode", "open")), orchestrator
            )
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "preset": preset, "settings": saved_cfg, "applied_policy": applied_policy},
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        return True

    if self.path == "/api/veltn/evolution/scheduler":
        actor = self._require_role("admin")
        if not actor:
            return True
        action = str((body or {}).get("action", "start")).strip().lower()
        if action == "stop":
            res = orchestrator.veltn.evolution_loop.stop_background_scheduler()
        else:
            interval = float((body or {}).get("interval_sec", 3600.0))
            res = orchestrator.veltn.evolution_loop.start_background_scheduler(interval_sec=interval)
        self._send_json(HTTPStatus.OK, {"ok": True, "scheduler": res})
        return True

    if self.path == "/api/veltn/evolution/benchmark":
        res = orchestrator.veltn.evolution_loop.run_bilingual_benchmark()
        self._send_json(HTTPStatus.OK, {"ok": True, "benchmark": res})
        return True

    if self.path == "/api/veltn/memory/long-term":
        action = str((body or {}).get("action", "add")).strip().lower()
        if action == "delete":
            res = orchestrator.veltn.long_term_memory.delete_fact(int((body or {}).get("id", 0)))
        else:
            res = orchestrator.veltn.long_term_memory.add_fact(
                str((body or {}).get("fact_text", "")),
                category=str((body or {}).get("category", "explicit")),
                importance=float((body or {}).get("importance", 0.95)),
                pinned=bool((body or {}).get("pinned", True)),
            )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/evolution/feedback":
        res = orchestrator.veltn.evolution_loop.record_feedback(
            prompt=str((body or {}).get("prompt", "")),
            response=str((body or {}).get("response", "")),
            correction=str((body or {}).get("correction", "")),
            error=str((body or {}).get("error", "")),
            rating=int((body or {}).get("rating", 0)),
            language=str((body or {}).get("language", "auto")),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/evolution/rollback":
        actor = self._require_role("admin")
        if not actor:
            return True
        snap_id = (body or {}).get("snapshot_id")
        res = orchestrator.veltn.evolution_loop.rollback_to_snapshot(snap_id)
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/confirm/evaluate":
        res = orchestrator.veltn.evolution_loop.evaluate_confirmation(
            action_kind=str((body or {}).get("action_kind", "generic")),
            title_en=str((body or {}).get("title_en", "Confirm Action")),
            title_fa=str((body or {}).get("title_fa", "تأیید عملیات")),
            detail=str((body or {}).get("detail", "")),
            risk_score=float((body or {}).get("risk_score", 0.75)),
            confidence=float((body or {}).get("confidence", 0.7)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/confirm/resolve":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.evolution_loop.resolve_confirmation(
            confirm_id=str((body or {}).get("confirm_id", "")),
            decision=str((body or {}).get("decision", "")),
            actor=actor.username,
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/voice/install-libs":
        actor = self._require_role("admin")
        if not actor:
            return True
        from core.veltn_voice_tts import install_voice_libraries
        res = install_voice_libraries(executor=orchestrator.veltn.executor, is_offline=bool((body or {}).get("offline", False)))
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/voice/barge-in":
        sid = str((body or {}).get("session_id", "default"))
        sess = orchestrator.veltn.voice_sessions.get(sid)
        cancelled = sess.barge_in() if sess else False
        self._send_json(HTTPStatus.OK, {"ok": True, "cancelled": cancelled, "session_id": sid})
        return True

    if self.path == "/api/veltn/voice/stream-turn":
        if not orchestrator.veltn.settings.is_allowed("allow_microphone"):
            orchestrator.veltn.settings.record_action("allow_microphone", "voice_stream_turn", False, actor="server")
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "allow_microphone is disabled in Permissions."})
            return True
        from core.veltn_voice_pipeline import RealtimeVoiceSession, normalize_persian_for_tts
        sid = str((body or {}).get("session_id", "default"))
        transcript = str((body or {}).get("transcript", "")).strip()
        stt_lang = str((body or {}).get("lang_hint", ""))
        if not transcript:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "transcript is required"})
            return True
        sess = orchestrator.veltn.voice_sessions.setdefault(sid, RealtimeVoiceSession(session_id=sid))

        def _llm_stream(text: str, lang: str, hist: list[dict[str, str]]):
            from core.veltn_voice_pipeline import extract_reply_text
            try:
                outcome = orchestrator.handle_query(text, workspace_id=sid, conversation_id=sid, is_voice=True)
                reply = extract_reply_text(outcome)
            except Exception:
                reply = ""
            if not reply:
                reply = "دریافت شد! چطور می‌توانم کمکتان کنم؟" if lang == "fa" else "Got it! How can I help you next?"
            for word in reply.split(" "):
                yield word + " "

        def _tts_synth(sentence: str, lang: str) -> bytes:
            try:
                if hasattr(orchestrator.veltn, "voice_tts") and orchestrator.veltn.voice_tts is not None:
                    res_tts = orchestrator.veltn.voice_tts.synthesize(sentence, lang=lang)
                    if isinstance(res_tts, dict) and res_tts.get("audio_bytes"):
                        return bytes(res_tts["audio_bytes"])
            except Exception:
                pass
            return b""

        events = list(sess.stream_turn(
            transcript,
            stt_lang_hint=stt_lang,
            llm_token_stream=_llm_stream,
            tts_synth_sentence=_tts_synth,
        ))
        self._send_json(HTTPStatus.OK, {
            "ok": True,
            "session_id": sid,
            "events": events,
            "mic_end_to_first_audio_ms": sess.last_latency_ms,
        })
        return True

    if self.path == "/api/veltn/diagnostics/retry":
        actor = self._require_role("admin")
        if not actor:
            return True
        kind = str(body.get("kind", "")).strip()
        target = str(body.get("target", "")).strip()
        if kind == "pip_install":
            res = orchestrator.veltn.executor.install_single_package(target, is_offline=False)
        elif kind == "system_tool":
            res = orchestrator.veltn.executor.install_system_tool(target, is_offline=False)
        elif kind in ("git_update", "update_rollback"):
            res = orchestrator.veltn.updater.apply_update_from_source(target, UI_HTML_PATH.parent.parent.resolve(), settings=orchestrator.veltn.settings)
        else:
            from core.veltn_downloader import download_file_resumable
            dest = orchestrator.setup_engine.models_dir / (Path(target.split("?")[0]).name or "retry_artifact.bin")
            res = download_file_resumable(target, dest, data_dir=orchestrator.veltn.executor.data_dir)
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/install-tool":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.executor.install_system_tool(str(body.get("tool", "")), is_offline=bool(body.get("offline", False)))
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/install-mcp":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.executor.install_mcp_or_skill(
            source=str(body.get("source", "")),
            kind=str(body.get("kind", "mcp")),
            name=str(body.get("name", "")),
            is_offline=bool(body.get("offline", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/updater/apply":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.updater.apply_update_from_source(
            str(body.get("source_url", "")),
            UI_HTML_PATH.parent.parent.resolve(),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/shell":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.executor.run_shell_command(
            command=str(body.get("command", "")),
            timeout=float(body.get("timeout", 45.0) or 45.0),
            raw=bool(body.get("raw", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/execute-action":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.executor.execute_natural_action(
            objective=str(body.get("objective", "")),
            is_offline=bool(body.get("offline", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/rsi/benchmark":
        actor = self._require_role("user")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.rsi.measure_fitness())
        return True

    if self.path == "/api/veltn/rsi/run":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.rsi.run_rsi_cycle(
            objective=str(body.get("objective") or "Improve Veltn code quality, speed, and reliability with zero regressions"),
            max_generations=int(body.get("max_generations", 2)),
            is_offline=bool(body.get("offline", False)),
            actor_username=actor.username,
            background=True,
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/self-healer/run":
        actor = self._require_role("admin")
        if not actor:
            return True
        self._send_json(
            HTTPStatus.OK,
            orchestrator.veltn.self_healer.run_serial_heal(
                max_fixes=int(body.get("max_fixes", 5)),
                is_offline=bool(body.get("offline", False)),
                background=True,
            ),
        )
        return True

    if self.path == "/api/veltn/autopilot/start":
        actor = self._require_role("admin")
        if not actor:
            return True
        obj = str(body.get("objective", "")).strip()
        if not obj:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "objective is required"})
            return True
        raw_pkgs = body.get("packages", "")
        pkgs = [p.strip() for p in raw_pkgs.split(",") if p.strip()] if isinstance(raw_pkgs, str) else list(raw_pkgs or [])
        res = orchestrator.veltn.autopilot.start(
            objective=obj,
            max_cycles=int(body.get("max_cycles", 3)),
            allow_pip_install=bool(body.get("allow_pip_install", True)),
            allow_web_research=bool(body.get("allow_web_research", True)),
            allow_self_code=bool(body.get("allow_self_code", True)),
            allow_binary_rebuild=bool(body.get("allow_binary_rebuild", True)),
            required_packages=pkgs,
            actor_username=actor.username,
            is_offline=bool(body.get("is_offline", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/autopilot/stop":
        actor = self._require_role("admin")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.autopilot.stop())
        return True

    if self.path == "/api/veltn/autopilot/install-lib":
        actor = self._require_role("admin")
        if not actor:
            return True
        pkg = str(body.get("package", "")).strip()
        self._send_json(HTTPStatus.OK, orchestrator.veltn.autopilot.ensure_python_library(pkg, is_offline=bool(body.get("is_offline", False))))
        return True

    if self.path == "/api/veltn/skills/save":
        actor = self._require_role("user")
        if not actor:
            return True
        scope = str(body.get("scope", "user")).strip().lower()
        if scope == "ai" and actor.role not in ("admin", "master_admin"):
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Admin role required to edit AI skills."})
            return True
        raw_trigs = body.get("triggers", [])
        if isinstance(raw_trigs, str):
            trigs = [t.strip() for t in raw_trigs.split(",") if t.strip()]
        else:
            trigs = [str(t).strip() for t in (raw_trigs or []) if str(t).strip()]
        res = orchestrator.veltn.skills.save_skill(
            name=str(body.get("name", "")),
            description=str(body.get("description", "")),
            instructions=str(body.get("instructions", "")),
            triggers=trigs,
            scope=scope,
            skill_id=str(body.get("id", "")).strip() or None,
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/skills/toggle":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.skills.toggle_skill(str(body.get("id", "")), bool(body.get("enabled", True)))
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/skills/delete":
        actor = self._require_role("user")
        if not actor:
            return True
        res = orchestrator.veltn.skills.delete_skill(str(body.get("id", "")))
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/hub/config":
        actor = self._require_role("admin")
        if not actor:
            return True
        from core.veltn_hub import VeltnHubConfig
        prev = orchestrator.veltn.hub.load_config()
        tok = str(body.get("token", "")).strip() or prev.token
        cfg = VeltnHubConfig(
            repo=str(body.get("repo", prev.repo)).strip(),
            branch=str(body.get("branch", prev.branch or "main")).strip() or "main",
            edition="hub" if str(body.get("edition", prev.edition)).lower() == "hub" else "edge",
            token=tok,
            manifest_path=str(body.get("manifest_path", prev.manifest_path or "veltn_hub_manifest.json")).strip() or "veltn_hub_manifest.json",
            auto_sync=bool(body.get("auto_sync", prev.auto_sync)),
        )
        self._send_json(HTTPStatus.OK, {"ok": True, "config": orchestrator.veltn.hub.save_config(cfg)})
        return True

    if self.path == "/api/veltn/hub/pull":
        actor = self._require_role("admin")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.hub.pull_from_hub())
        return True

    if self.path == "/api/veltn/hub/push":
        actor = self._require_role("admin")
        if not actor:
            return True
        res = orchestrator.veltn.hub.push_to_hub(
            engine_status=orchestrator.veltn.status(),
            notes=str(body.get("notes", "")).strip(),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    if self.path == "/api/veltn/rebuild-binary":
        actor = self._require_role("admin")
        if not actor:
            return True
        self._send_json(HTTPStatus.OK, orchestrator.veltn.native.rebuild_native_binary())
        return True

    if self.path == "/api/veltn/evolve":
        actor = self._require_role("admin")
        if not actor:
            return True
        obj = str(body.get("objective", "")).strip()
        if not obj:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "objective is required"})
            return True
        res = orchestrator.veltn.evolution.evolve(
            objective=obj,
            actor_username=actor.username,
            allow_web_research=bool(body.get("allow_web_research", True)),
            allow_binary_rebuild=bool(body.get("allow_binary_rebuild", True)),
            allow_hub_push=bool(body.get("allow_hub_push", False)),
            is_offline=bool(body.get("is_offline", False)),
        )
        self._send_json(HTTPStatus.OK, res)
        return True

    return False
