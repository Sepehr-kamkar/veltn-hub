"""Orchestrator connecting all OmniEdge-Nexus subsystems with truthful states, RBAC, and tenant isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import os
from typing import Any, Iterator

_SUBSYSTEM_IMPORT_STATUS: dict[str, str] = {"p2p": "available", "compute": "available", "firewall": "available"}
try:
    from p2p.bootstrap import BootstrapClient
    from p2p.discovery_service import DiscoveryService
    from p2p.identity import load_or_create_identity
    from p2p.kademlia import DhtClient, KademliaRoutingTable, OMNIEDGE_KAD_PROTOCOL
    from p2p.relay import PeerTransport
except ImportError:  # pragma: no cover - optional P2P subsystem
    BootstrapClient = DiscoveryService = load_or_create_identity = DhtClient = KademliaRoutingTable = PeerTransport = None  # type: ignore[assignment]
    OMNIEDGE_KAD_PROTOCOL = "/omniedge/kad/1.0.1"
    _SUBSYSTEM_IMPORT_STATUS["p2p"] = "unavailable"

from core.ai_council import AICouncil, CouncilVerdict
try:
    from compute.adaptive_admission import AdaptiveAdmissionController
    from compute.coordinator import ComputeCoordinator
except ImportError:  # pragma: no cover - optional compute subsystem
    AdaptiveAdmissionController = ComputeCoordinator = None  # type: ignore[assignment]
    _SUBSYSTEM_IMPORT_STATUS["compute"] = "unavailable"
from core.lifecycle import ComponentLifecycleManager
from core.model_manager import ModelReadinessManager
from core.backends import BackendUnavailableError, LocalQuantizedBackend
from core.attachments import AttachmentStore
from core.dependency_manager import DependencyManager
from core.dependency_resolver import DependencyResolver
from core.contracts import ErrorCode, TaskStatus, VerificationEvidence
from core.hal import HardwareProfile, discover_hardware
from core.model_registry import ModelRegistry
from core.multilingual import LanguageInfo, detect_language
from core.multimodal import MediaAnalysisResult, MediaGenerationResult, MultimodalEngine
from core.policy import DeploymentPolicy
from core.router import HybridRouter, ModelResponse, RoutingDecision, RoutingRequest
from core.style_learner import StyleLearner
from engine.coding_engine import CodingEngine
from engine.advanced_math import AdvancedMathEngine
from engine.math_engine import MathEngine
from engine.multifile_coding import FileEditOp, MultiFileCodingRunner
from workflows.document_engine import DocumentEngine
from workflows.spreadsheet_engine import SpreadsheetEngine
from engine.planner import AutonomousPlanner, ExecutionPlan
from engine.agents import AgentRegistry
from engine.system_work import SystemWorkEngine
from model_lab.lab import ModelLab
from core.first_launch_setup import FirstLaunchSetupEngine
from core.multimodel_executor import MultiModelWorkExecutor
from core.system_one import SystemOneEngine
from core.veltn_engine import VeltnUnifiedEngine
from engine.task_engine import SharedTaskEngine
from engine.self_healing import SelfHealingCICD
from engine.self_upgrade import SafeSelfUpgradeEngine
from engine.skill_registry import SkillRegistry
from firewall.auth import AuthManager
from firewall.hallucination_shield import HallucinationShield, ShieldReport
from firewall.supervisor import IndependentSupervisor, PromptFirewall
from gateway.mcp_gateway import MCPGateway
from gateway.web_research import WebResearchEngine, WebSearchResult
from memory.sqlite_memory import MemoryRecord, SQLiteMemoryEngine
from sandbox.executor import SandboxExecutor, SandboxResult


@dataclass(frozen=True)
class TaskOutcome:
    accepted: bool
    status: str
    reason: str
    error_code: str | None = None
    language: LanguageInfo | None = None
    tts_config: dict[str, object] | None = None
    routing: RoutingDecision | None = None
    response: ModelResponse | None = None
    retrieved_memories: tuple[MemoryRecord, ...] = ()
    shield_report: ShieldReport | None = None
    verification: VerificationEvidence = field(
        default_factory=lambda: VerificationEvidence(verified=False, method="none", summary="Unverified")
    )
    sandbox_result: SandboxResult | None = None


class OmniEdgeOrchestrator:
    """Coordinates all OmniEdge-Nexus subsystems under Independent Supervisor & strict tenant isolation."""

    def __init__(self, root_dir: Path, policy_path: Path, db_path: Path, audit_log_path: Path) -> None:
        self.root_dir = root_dir
        self.policy = DeploymentPolicy.from_json_file(policy_path)
        self.supervisor = IndependentSupervisor(self.policy, audit_log_path=audit_log_path)
        self.firewall = PromptFirewall()
        self.shield = HallucinationShield()
        self.memory = SQLiteMemoryEngine(db_path=db_path)
        self.attachments = AttachmentStore(db_path=db_path.parent / "attachments.db", storage_root=db_path.parent / "attachments")
        self.auth = AuthManager(db_path=db_path.parent / "omniedge_auth.db")
        self.auth.ensure_master_admin_from_env()
        self.hardware: HardwareProfile = discover_hardware()
        self.model_registry = ModelRegistry()
        self.style_learner = StyleLearner(memory=self.memory)
        self.multimodal = MultimodalEngine()
        self.math_engine = MathEngine()
        self.advanced_math = AdvancedMathEngine()
        self.doc_engine = DocumentEngine()
        self.sheet_engine = SpreadsheetEngine()
        self.coding_engine = CodingEngine(supervisor=self.supervisor, firewall=self.firewall)
        self.multifile_coding = MultiFileCodingRunner(self.coding_engine)
        self.sandbox = SandboxExecutor(supervisor=self.supervisor, firewall=self.firewall)
        self.council = AICouncil(supervisor=self.supervisor, shield=self.shield, sandbox=self.sandbox)
        self.gateway = MCPGateway(supervisor=self.supervisor, firewall=self.firewall, sandbox=self.sandbox)
        self.research = WebResearchEngine(supervisor=self.supervisor, firewall=self.firewall, memory=self.memory)
        self.planner = AutonomousPlanner(
            supervisor=self.supervisor,
            firewall=self.firewall,
            memory=self.memory,
            sandbox=self.sandbox,
            math_engine=self.math_engine,
            coding_engine=self.coding_engine,
            project_dir=root_dir,
        )
        self.skills = SkillRegistry()
        root_dir = Path(root_dir).resolve()
        self.cicd = SelfHealingCICD(workspace_root=root_dir, supervisor=self.supervisor, firewall=self.firewall)
        self.self_upgrader = SafeSelfUpgradeEngine(supervisor=self.supervisor, cicd=self.cicd, memory=self.memory)
        self.lifecycle = ComponentLifecycleManager()
        self.admission = AdaptiveAdmissionController()
        self.model_manager = ModelReadinessManager(data_dir=db_path.parent, registry=self.model_registry)
        self.dep_manager = DependencyManager(data_dir=db_path.parent)
        self.setup_engine = FirstLaunchSetupEngine(data_dir=db_path.parent)
        self.multimodel = MultiModelWorkExecutor(self.model_registry, data_dir=db_path.parent)
        self.system_one = SystemOneEngine()
        self.veltn = VeltnUnifiedEngine(self)
        from core.veltn_settings import apply_policy_mode_to_runtime
        _persisted_mode = str(self.veltn.settings.get().get("policy_mode", "open") or "open")
        apply_policy_mode_to_runtime(_persisted_mode, self)
        from core.agent_ecosystem.manager import AgentEcosystemManager
        _eco_dir = Path(os.environ.get('VELTN_DATA_DIR', '').strip() or str(getattr(getattr(self, 'setup_engine', None), 'data_dir', db_path.parent))).expanduser().resolve()
        self.agent_ecosystem = AgentEcosystemManager(data_dir=_eco_dir, orchestrator=self)
        self.model_lab = ModelLab(data_dir=db_path.parent / 'model_lab', dep_manager=self.dep_manager)
        self.router = HybridRouter(
            supervisor=self.supervisor,
            registry=self.model_registry,
            local_backend=LocalQuantizedBackend(
                registry=self.model_registry,
                model_lab=self.model_lab,
                setup_state_path=self.setup_engine.state_path,
            ),
        )
        dep_idx = [u.strip() for u in os.environ.get('OMNIEDGE_DEP_INDEX_URLS', '').split(',') if u.strip()]
        self.dep_resolver = DependencyResolver(index_urls=dep_idx)
        self.coordinator = ComputeCoordinator(db_path=db_path.parent / "coordinator.db")
        self.device_identity = load_or_create_identity(db_path.parent)
        self.p2p_network_id = os.environ.get("OMNIEDGE_P2P_NETWORK", "omniedge-prod-v1")
        trusted_keys_env = os.environ.get("OMNIEDGE_TRUSTED_KEYS_JSON", "")
        self.p2p_trusted_keys: dict[str, str] = json.loads(trusted_keys_env) if trusted_keys_env else {}
        mirrors_env = os.environ.get("OMNIEDGE_BOOTSTRAP_MIRRORS", "")
        mirror_urls = [u.strip() for u in mirrors_env.split(",") if u.strip()]
        self.bootstrap_client = BootstrapClient(
            data_dir=db_path.parent,
            trusted_public_keys=self.p2p_trusted_keys,
            network_id=self.p2p_network_id,
        )
        self.kademlia_table = KademliaRoutingTable(
            local_peer_id=self.device_identity.peer_id,
            network_id=self.p2p_network_id,
        )
        self.dht_client = DhtClient(identity=self.device_identity, table=self.kademlia_table)
        self.peer_transport = PeerTransport(identity=self.device_identity)
        self.discovery = DiscoveryService(
            identity=self.device_identity,
            bootstrap_client=self.bootstrap_client,
            kademlia_table=self.kademlia_table,
            dht_client=self.dht_client,
            mirror_urls=mirror_urls,
        )
        self.agent_registry = AgentRegistry()
        self.task_engine = SharedTaskEngine(planner=self.planner, memory=self.memory, agent_registry=self.agent_registry, coordinator=self.coordinator, patch_gen_factory=self.build_router_patch_generator, attachment_store=self.attachments, doc_engine=self.doc_engine, sheet_engine=self.sheet_engine, dep_manager=self.dep_manager, dep_resolver=self.dep_resolver)
        self.system_work = SystemWorkEngine(
            supervisor=self.supervisor,
            memory=self.memory,
            task_engine=self.task_engine,
            cicd=self.cicd,
            upgrader=self.self_upgrader,
        )
        self.task_engine.recover_on_startup()
        self.task_engine.recover_and_resume_queued_jobs()
        self.cicd.recover_interrupted_activations()
        self.discovery.start(is_offline=not self.policy.allow_network)



    def verify_and_repair_code_answer(self, prompt: str, answer_text: str, is_offline: bool = False) -> tuple[str, bool]:
        """Verify Python fenced blocks with ast.parse; if syntax fails, run 1 silent self-repair pass."""
        import ast as _ast
        import re as _re
        blocks = list(_re.finditer(r"```(?:python|py)\s*\n(.*?)```", answer_text, flags=_re.S | _re.I))
        if not blocks:
            return answer_text, False
        errors: list[str] = []
        for idx, m in enumerate(blocks, 1):
            code = m.group(1)
            try:
                _ast.parse(code)
            except SyntaxError as exc:
                errors.append(f"Block {idx} SyntaxError at line {exc.lineno}: {exc.msg}")
        if not errors:
            return answer_text, False
        try:
            repair_prompt = (
                f"Your previous answer had Python syntax error(s): {'; '.join(errors)}.\n"
                f"Original user request: {prompt}\n"
                f"Fix the code and return only the corrected complete answer.\n\nPrevious answer:\n{answer_text[:2500]}"
            )
            _, repaired = self.router.execute(RoutingRequest(prompt=repair_prompt, is_offline=is_offline))
            if repaired and repaired.text.strip():
                return repaired.text.strip(), True
        except Exception:
            pass
        return answer_text, False

    def _maybe_web_learn(self, prompt: str, is_offline: bool) -> str:
        if is_offline or not self.policy.allow_network:
            return ""
        lowered = prompt.lower()
        triggers = ("search", "web", "internet", "latest", "news", "update", "learn", "today", "2026", "سرچ", "جستجو", "اینترنت", "خبر", "جدید", "یاد بگیر", "آپدیت", "ابدیت", "امروز", "الآن", "العان")
        if not any(t in lowered for t in triggers):
            return ""
        try:
            res = self.research.search_and_update(prompt)
            if res and res.summary:
                return f"Web Search & Learned Context ({res.source_url}):\n{res.summary}"
        except Exception:
            pass
        return ""

    def handle_query(
        self,
        prompt: str,
        is_offline: bool = False,
        importance: float = 0.6,
        risk_tier: str = "medium",
        user_id: str = "system",
        workspace_id: str = "default",
        conversation_id: str = "default",
        is_voice: bool = False,
        speech_rate_wpm: float | None = None,
    ) -> TaskOutcome:
        verdict = self.firewall.inspect_input(prompt)
        if not verdict.allowed:
            self.supervisor.record_audit("firewall_blocked_prompt", {"rule": verdict.matched_rule})
            return TaskOutcome(
                accepted=False,
                status=TaskStatus.FAILED,
                reason=verdict.reason,
                error_code=ErrorCode.POLICY_BLOCKED,
            )

        lang = detect_language(prompt)
        earlier = self.memory.get_history(user_id, workspace_id, conversation_id, limit=32)
        self.memory.append_history(
            user_id=user_id,
            role="user",
            message=prompt,
            language_code=lang.code,
            backend="input",
            workspace_id=workspace_id,
            conversation_id=conversation_id,
        )
        style = self.style_learner.observe(
            prompt, user_id=user_id, is_voice=is_voice, speech_rate_wpm=speech_rate_wpm
        )

        # Deterministic verified Math tool path (works offline and online!)
        if self.math_engine.looks_like_math(prompt):
            sol = self.math_engine.solve(prompt)
            if sol.isolation_unavailable:
                return TaskOutcome(
                    accepted=True,
                    status=TaskStatus.ISOLATION_UNAVAILABLE,
                    reason=sol.error or "Worker isolation unavailable",
                    error_code=ErrorCode.ISOLATION_UNAVAILABLE,
                    language=lang,
                )
            if sol.timed_out:
                return TaskOutcome(
                    accepted=True,
                    status=TaskStatus.TIMED_OUT,
                    reason=sol.error or "Symbolic computation timed out",
                    error_code=ErrorCode.EXECUTION_TIMEOUT,
                    language=lang,
                )
            if (sol.ok or sol.partial) and sol.verification.verified:
                status_val = TaskStatus.PARTIALLY_COMPLETED if sol.partial else TaskStatus.COMPLETED
                err_val = ErrorCode.UNSUPPORTED if sol.partial else None
                reason_val = (
                    f"Partial math solution; unresolved clause(s): {', '.join(sol.unresolved_clauses)}"
                    if sol.partial
                    else "Verified mathematical solution"
                )
                resp = ModelResponse(
                    backend="math_engine",
                    model_id="sympy-symbolic-verifier",
                    text=f"{sol.result_text}\nVerification: {sol.verification.summary}",
                    tokens_used=0,
                    cost_usd=0.0,
                )
                self.memory.append_history(
                    user_id=user_id, role="assistant", message=resp.text,
                    language_code=lang.code, backend=resp.backend,
                    workspace_id=workspace_id, conversation_id=conversation_id,
                )
                return TaskOutcome(
                    accepted=True,
                    status=status_val,
                    reason=reason_val,
                    error_code=err_val,
                    language=lang,
                    tts_config=style.tts_config(lang.bcp47),
                    routing=RoutingDecision("math_engine", "sympy-symbolic-verifier", "Solved via SymPy", False),
                    response=resp,
                    verification=sol.verification,
                )

        memories = self.veltn.search_semantic_memory(prompt, user_id=user_id, workspace_id=workspace_id, conversation_id=conversation_id, limit=4)
        mem_ctx = "\n".join(f"[{m.tier}] {m.title}: {m.content}" for m in memories)
        import datetime as _dt
        _now_str = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        _net_str = "ONLINE (live web search & learning enabled)" if (not is_offline and self.policy.allow_network) else "OFFLINE (local-only mode)"
        _sys_meta = f"Assistant identity: Veltn Edge. Current local date/time: {_now_str}. Network status: {_net_str}."
        context = f"{_sys_meta}\n{style.style_instruction()}\n{mem_ctx}".strip()
        if earlier:
            recent = "\n".join(f"{entry.role}: {entry.message[:600]}" for entry in earlier)
            context = f"{context}\nRecent messages in this chat:\n{recent}".strip()

        web_ctx = self._maybe_web_learn(prompt, is_offline)
        if web_ctx:
            context = f"{context}\n{web_ctx}".strip()
        req = RoutingRequest(prompt=prompt, is_offline=is_offline)
        try:
            decision, response = self.router.execute(req, context=context)
        except BackendUnavailableError as exc:
            return TaskOutcome(
                accepted=True,
                status=TaskStatus.MODEL_UNAVAILABLE,
                reason=str(exc),
                error_code=ErrorCode.MODEL_UNAVAILABLE,
                language=lang,
                tts_config=style.tts_config(lang.bcp47),
                routing=self.router.decide(req),
                retrieved_memories=tuple(memories),
            )

        shield_report = self.shield.verify(response.text, risk_tier=risk_tier, retrieved_memories=memories)
        self.memory.add(
            tier="episodic",
            title=prompt[:60],
            content=response.text,
            importance=importance,
            tags=[decision.target_backend, f"lang:{lang.code}"],
            owner_id=user_id,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            provenance=response.model_id,
        )
        if hasattr(self.veltn, "long_term_memory"):
            try:
                self.veltn.long_term_memory.remember_turn(prompt, response.text, user_id=user_id, conversation_id=conversation_id)
            except Exception:
                pass
        self.memory.append_history(
            user_id=user_id,
            role="assistant",
            message=response.text,
            language_code=lang.code,
            backend=decision.target_backend,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
        )
        return TaskOutcome(
            accepted=True,
            status=TaskStatus.COMPLETED,
            reason="Completed",
            language=lang,
            tts_config=style.tts_config(lang.bcp47),
            routing=decision,
            response=response,
            retrieved_memories=tuple(memories),
            shield_report=shield_report,
            verification=VerificationEvidence(
                verified=shield_report.passed,
                method="hallucination_shield",
                summary=f"Shield confidence {shield_report.confidence} (not an independent factual proof).",
            ),
        )

    def stream_query(
        self,
        prompt: str,
        is_offline: bool = False,
        user_id: str = "system",
        workspace_id: str = "default",
        deep: bool = False,
        reference: str = "",
        conversation_id: str = "default",
    ) -> tuple[RoutingDecision, LanguageInfo, Iterator[str]]:
        verdict = self.firewall.inspect_input(prompt)
        if not verdict.allowed:
            raise PermissionError(verdict.reason)
        lang = detect_language(prompt)
        earlier = self.memory.get_history(user_id, workspace_id, conversation_id, limit=32)
        self.memory.append_history(user_id=user_id, role="user", message=prompt, language_code=lang.code, backend="input", workspace_id=workspace_id, conversation_id=conversation_id)
        if hasattr(self.veltn, "long_term_memory"):
            try:
                self.veltn.long_term_memory.remember_turn(prompt, "", user_id=user_id, conversation_id=conversation_id)
            except Exception:
                pass
        style = self.style_learner.observe(prompt, user_id=user_id)
        memories = self.veltn.search_semantic_memory(prompt, user_id=user_id, workspace_id=workspace_id, conversation_id=conversation_id, limit=4)
        mem_ctx = "\n".join(f"[{m.tier}] {m.title}: {m.content}" for m in memories)
        import datetime as _dt
        _now_str = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        _net_str = "ONLINE (live web search & learning enabled)" if (not is_offline and self.policy.allow_network) else "OFFLINE (local-only mode)"
        _sys_meta = f"Assistant identity: Veltn Edge. Current local date/time: {_now_str}. Network status: {_net_str}."
        context = f"{_sys_meta}\n{style.style_instruction()}\n{mem_ctx}".strip()
        if earlier:
            recent = "\n".join(f"{entry.role}: {entry.message[:600]}" for entry in earlier)
            context = f"{context}\nRecent messages in this chat:\n{recent}".strip()
        if reference:
            context = f"{context}\n{reference}".strip()
        web_ctx = self._maybe_web_learn(prompt, is_offline)
        if web_ctx:
            context = f"{context}\n{web_ctx}".strip()
        if deep:
            draft_request = RoutingRequest(
                prompt=f"Draft a concise solution and identify any assumptions to verify.\n\n{prompt}",
                is_offline=is_offline,
            )
            _, draft = self.router.execute(draft_request, context=context)
            context += f"\nReview this provisional draft for mistakes and return only the final answer:\n{draft.text}"
        decision, iterator = self.router.stream(RoutingRequest(prompt=prompt, is_offline=is_offline), context=context)
        return decision, lang, iterator

    def record_completed_stream(
        self,
        prompt: str,
        assistant_text: str,
        backend: str,
        model_id: str,
        language_code: str,
        user_id: str = "system",
        workspace_id: str = "default",
        conversation_id: str = "default",
    ) -> None:
        if not assistant_text.strip():
            return
        self.memory.add(
            tier="episodic",
            title=prompt[:60],
            content=assistant_text,
            importance=0.6,
            tags=[backend, f"lang:{language_code}"],
            owner_id=user_id,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            provenance=model_id,
        )
        self.memory.append_history(
            user_id=user_id,
            role="assistant",
            message=assistant_text,
            language_code=language_code,
            backend=backend,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
        )

    def search_web_and_learn(self, query: str) -> WebSearchResult:
        return self.research.search_and_update(query)

    def ask_ai_council(self, prompt: str, verify_code: bool = True) -> CouncilVerdict:
        verdict = self.firewall.inspect_input(prompt)
        if not verdict.allowed:
            raise PermissionError(verdict.reason)
        return self.council.ask_council(prompt, verify_code=verify_code)

    def analyze_media(self, raw_bytes: bytes, mime_type: str, prompt: str, is_offline: bool = False) -> MediaAnalysisResult:
        self.supervisor.verify_integrity()
        verdict = self.firewall.inspect_input(prompt)
        if not verdict.allowed:
            raise PermissionError(verdict.reason)
        allow_cloud = (not is_offline) and self.policy.allow_network
        return self.multimodal.analyze_media(raw_bytes=raw_bytes, mime_type=mime_type, prompt=prompt, allow_cloud=allow_cloud)

    def generate_media(
        self,
        media_type: str,
        duration_seconds: float = 1.5,
        frequency_hz: float = 440.0,
        label: str = "OmniEdge-Nexus",
    ) -> MediaGenerationResult:
        self.supervisor.verify_integrity()
        if media_type == "video":
            return self.multimodal.generate_video_mp4(duration_seconds=duration_seconds)
        if media_type == "image":
            return self.multimodal.generate_image_svg(label=label)
        return self.multimodal.generate_audio_wav(duration_seconds=duration_seconds, frequency_hz=frequency_hz)

    def run_autonomous_goal(
        self,
        objective: str,
        owner_id: str = "system",
        workspace_id: str = "default",
        code_generator=None,
        patch_generator=None,
        project_dir: Path | None = None,
    ) -> ExecutionPlan:
        _, plan = self.task_engine.submit_and_run(
            objective=objective,
            owner_id=owner_id,
            workspace_id=workspace_id,
            code_generator=code_generator,
            patch_generator=patch_generator,
            project_dir=project_dir,
        )
        return plan

    def analyze_csv(
        self,
        csv_text: str,
        group_by: str | None = None,
        value_col: str | None = None,
    ) -> dict[str, object]:
        import csv as _csv
        import io as _io
        reader = _csv.DictReader(_io.StringIO(csv_text.strip()))
        rows = list(reader)
        if not rows:
            return {"ok": False, "row_count": 0, "error": "Empty CSV"}
        groups: dict[str, dict[str, float]] = {}
        total = 0.0
        for r in rows:
            g_key = str(r.get(group_by, "all")) if group_by else "all"
            entry = groups.setdefault(g_key, {"count": 0.0, "sum": 0.0, "avg": 0.0})
            entry["count"] += 1.0
            if value_col and value_col in r and r[value_col] != "":
                v = float(r[value_col])
                entry["sum"] += v
                total += v
        for entry in groups.values():
            if entry["count"] > 0:
                entry["avg"] = round(entry["sum"] / entry["count"], 4)
        return {
            "ok": True,
            "row_count": len(rows),
            "columns": list(reader.fieldnames or []),
            "total": round(total, 4),
            "groups": groups,
        }

    def summarize_document(self, text: str, max_bullets: int = 5) -> dict[str, object]:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        bullets = lines[:max(1, max_bullets)]
        return {"ok": bool(bullets), "bullet_count": len(bullets), "bullets": bullets}

    def run_verified_code(self, code: str) -> SandboxResult:
        return self.sandbox.run_python(code)


    def build_router_patch_generator(self, project_dir: Path, is_offline: bool = False):
        """Return a model-driven patch generator backed by self.router when a live LLM is available."""
        def _gen(step, attempt: int, last_err: str | None):
            ctx = self.coding_engine.inspect_project_context(project_dir)
            prompt = (
                f"Objective: {step.description}\nAttempt: {attempt}\n"
                f"Previous test diagnostics: {last_err or 'None'}\n\n"
                f"Project files:\n{ctx}\n\n"
                'Respond with JSON: {"relative_file": "...", "new_content": "..."}'
            )
            _, resp = self.router.execute(RoutingRequest(prompt=prompt, complexity="high", is_offline=is_offline))
            import json as _json
            data = _json.loads(resp.text)
            return str(data["relative_file"]), str(data["new_content"]), None
        return _gen

    def close(self) -> None:
        self.discovery.stop()
        if hasattr(self.router._local, 'close'):
            self.router._local.close()
        self.model_lab.close()
        self.dep_manager.close()
        self.attachments.close()
        self.memory.close()
        if hasattr(self, 'veltn') and hasattr(self.veltn, 'sentinel'):
            self.veltn.sentinel.close()
        self.auth.close()

    def p2p_status(self) -> dict[str, Any]:
        cached = self.bootstrap_client.load_cached_state()
        st = self.discovery.status()
        st.update({
            "allow_network": self.policy.allow_network,
            "offline_blocked": not self.policy.allow_network,
            "routing_table_peers": st["reachable_peers"],
            "cached_manifest_version": (cached.get("manifest") or {}).get("version") if isinstance(cached, dict) else None,
            "migrated_from_peer_id": self.device_identity.migrated_from_peer_id,
        })
        return st

    def p2p_peers(self) -> dict[str, Any]:
        contacts = self.kademlia_table.find_closest(self.device_identity.peer_id, k=256)
        hints = self.kademlia_table.get_active_hints()
        return {
            "self_peer_id": self.device_identity.peer_id,
            "network_id": self.p2p_network_id,
            "contacts": [{"peer_id": c.peer_id, "host": c.host, "port": c.port, "last_seen": c.last_seen} for c in contacts],
            "capability_hints": [{"peer_id": h.peer_id, "capabilities": list(h.capabilities), "host": h.host, "port": h.port, "seq": h.seq, "expires_at": h.expires_at} for h in hints],
        }

    def promote_chat_to_work(
        self,
        objective: str,
        owner_id: str = "system",
        workspace_id: str = "default",
        conversation_id: str = "default",
        attached_files: list[str] | None = None,
        attachment_ids: list[str] | None = None,
        is_offline: bool = False,
    ) -> dict[str, Any]:
        resolved_ids: list[str] = []
        attachment_refs: list[dict[str, Any]] = []
        resolved_names: list[str] = list(attached_files or [])
        for aid in (attachment_ids or []):
            rec = self.attachments.get_authorized(aid, workspace_id=workspace_id, expected_kind="attachment")
            resolved_ids.append(rec.file_id)
            resolved_names.append(rec.filename)
            attachment_refs.append({"attachment_id": rec.file_id, "filename": rec.filename, "sha256": rec.sha256})
        history = self.memory.get_history(user_id=owner_id, workspace_id=workspace_id, conversation_id=conversation_id, limit=6)
        context_note = " | ".join(f"{getattr(h, 'role', '')}: {str(getattr(h, 'content', getattr(h, 'text', '')))[:120]}" for h in history)
        enriched = objective if not context_note else f"{objective}\n[Chat context: {context_note[:400]}]"
        job_id = self.task_engine.submit_async(
            enriched,
            owner_id=owner_id,
            workspace_id=workspace_id,
            is_offline=is_offline,
            attachment_refs=attachment_refs,
        )
        return {
            "job_id": job_id,
            "promoted_from_conversation": conversation_id,
            "attached_files": resolved_names,
            "attachment_ids": resolved_ids,
            "status": TaskStatus.QUEUED,
        }

    def build_multifile_patch_generator(self, project_dir: Path, is_offline: bool = False):
        """Return a router-backed multi-file edit generator returning list[FileEditOp]."""
        def _gen(attempt: int, last_err: str):
            ctx = self.coding_engine.inspect_project_context(project_dir)
            prompt = (
                f"Attempt: {attempt}\n"
                f"Previous test diagnostics: {last_err or 'None'}\n\n"
                f"Project files:\n{ctx}\n\n"
                'Respond with JSON: {"edits": [{"action": "modify", "relative_file": "...", "new_content": "..."}]}'
            )
            _, resp = self.router.execute(RoutingRequest(prompt=prompt, complexity="high", is_offline=is_offline))
            data = json.loads(resp.text)
            return [
                FileEditOp(str(e.get("action", "modify")), str(e.get("relative_file", e.get("relative_path", ""))), e.get("new_content", e.get("content")))
                for e in data.get("edits", [])
            ]
        return _gen


    def get_health_report(self) -> dict[str, Any]:
        """Return live readiness and subsystem health from ComponentLifecycleManager + optional import registry."""
        from core.version import VERSION
        lifecycle_data: dict[str, Any] = {}
        lc = getattr(self, "lifecycle", None)
        if lc is not None:
            if hasattr(lc, "snapshot"):
                lifecycle_data = lc.snapshot()
            elif hasattr(lc, "summary"):
                lifecycle_data = lc.summary()
        subsystems = dict(_SUBSYSTEM_IMPORT_STATUS)
        subsystems["local_model"] = "ready" if getattr(self, "model_registry", None) and getattr(self.model_registry, "active_local_id", None) else "standby"
        subsystems["memory"] = "available" if getattr(self, "memory", None) is not None else "unavailable"
        return {
            "ok": not bool(getattr(getattr(self, "supervisor", None), "is_halted", False)),
            "version": VERSION,
            "halted": bool(getattr(getattr(self, "supervisor", None), "is_halted", False)),
            "subsystems": subsystems,
            "lifecycle": lifecycle_data,
        }
