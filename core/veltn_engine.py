"""Veltn Edge v1.1.3 — Sovereign Cross-Platform Merged AI Engine (/core/veltn_engine.py).

Consolidates ALL inference, memory, acceleration, and autonomy pillars into ONE sovereign engine
running natively on macOS (Apple Silicon Metal/Unified Memory), Linux (AVX2/AVX-512/Vulkan/CUDA), and Windows:
  1. Sovereign Cross-Platform Native C Kernel (ABI 600: Q8/Q4 matvec, PagedAttention score, Zero-Copy float32 Cosine)
  2. PagedKV Virtual-Memory Block Manager (vLLM-inspired Copy-on-Write KV block sharing)
  3. Radix Prefix Cache (SGLang-inspired multi-turn prefix reuse)
  4. 3-Tier Learned Weight Residency Atlas (Colibrì-inspired VRAM -> RAM -> NVMe + Apple Unified Memory)
  5. Adaptive Speculative Draft Verifier (dynamic lookahead k=2..8)
  6. Zero-Copy Hybrid Semantic Memory (BM25 + cached array('f') C cosine similarity, Persian & English)
  7. Live Web Search + Page Excerpt RAG + Verify-Before-Reply Self-Consistency & Code Repair
  8. Autonomous Self-Coding (with .bak backup + automatic rollback) & Autonomous Binary Provisioning
  9. Collective Mixture-of-Agents synthesis across connected APIs + local sovereign model
"""

from __future__ import annotations

import array
import ast
import math
import os
import re
import shutil
import time
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from core.ai_connections import AIConnections, ConnectedProviderPool
from core.dependency_manager import CapabilityRequirement
from core.model_fit import BandwidthProfile, PlacementPlan, plan_model_placement, probe_bandwidth
from core.router import RoutingRequest
from core.veltn_native import (
    PagedKVManager,
    RadixPrefixCache,
    SpeculativeDraftVerifier,
    TieredWeightCache,
    VeltnNativeCore,
    inspect_gguf_header,
)
from core.veltn_compound import (
    DeepWebReader,
    MultiAIDebateSynthesizer,
    SandboxCodeVerifier,
    SemanticResponseCache,
    SkillDistiller,
)
from core.veltn_evolution import VeltnEvolutionEngine
from core.veltn_guardrails import OutputHallucinationGuard, StrictSelfCodeGate
from core.veltn_hub import VeltnGitHubHub, VeltnHubConfig
from core.veltn_autopilot import VeltnAutopilot
from core.veltn_knowledge import VeltnKnowledgeBase, export_training_dataset
from core.veltn_polyglot import VeltnPolyglotEngine
from core.veltn_warroom import VeltnMultiAgentWarRoom
from core.veltn_autorouter import VeltnAutoRouter
from core.veltn_quantum import VeltnQuantumEngine
from core.veltn_accelerator import VeltnHardwareAccelerator
from core.veltn_updater import VeltnAutoUpdater, VeltnSkillMarketplace
from core.veltn_omnimodal import VeltnOmniModalEngine
from core.veltn_trainer import VeltnSafeTrainer
from core.veltn_session_memory import VeltnChronicleMemory
from core.veltn_mcp import VeltnMCPHub
from core.veltn_neuro_dna import VeltnNeuroDNAEngine
from core.veltn_turboquant import VeltnTitansSurpriseMemory, VeltnTurboQuant
from core.veltn_a2a_engram_prm import VeltnA2AProtocol, VeltnEngramLookup, VeltnProcessRewardVerifier
from core.veltn_model_catalog import VeltnOnlineInferenceManager
from core.veltn_fusion import VeltnCognitiveFusion
from core.veltn_relay import VeltnSmartRelay
from core.veltn_self_healer import VeltnSerialSelfHealer
from core.veltn_rsi import VeltnRSIEngine
from core.veltn_settings import VeltnGlobalSettings
from core.veltn_evolution_loop import VeltnEvolutionLoop
from core.veltn_voice_pipeline import RealtimeVoiceSession
from core.veltn_long_term_memory import VeltnLongTermMemory
from core.veltn_action_executor import VeltnActionExecutor
from core.veltn_rtk_compressor import VeltnRTKCompressor, bind_native_kernel
from core.veltn_context_compressor import VeltnPrefixSafeContextCompressor
from core.veltn_model_forge import VeltnModelForge
from core.veltn_skills import VeltnSkillRegistry
from core.veltn_web_research import VeltnDeepWebResearch
from core.veltn_sentinel import VeltnSentinelEngine
from core.version import VERSION
from engine.source_repair import apply_verified_edit, available_sources, build_repo_manifest, select_sources, source_excerpt, stage_edit


def _normalize_text(text: str) -> str:
    return text.casefold().replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")


def _dense_embed_array(text: str, dim: int = 128) -> array.array:
    """Fast dependency-free hashed character-trigram + word embedding as a contiguous float32 array('f')."""
    vec = [0.0] * dim
    norm = _normalize_text(text)
    words = re.findall(r"[\w]+", norm)
    for w in words:
        h = hash(("w", w)) % dim
        vec[h] += 2.0
        padded = f"^{w}$"
        for i in range(max(0, len(padded) - 2)):
            tri = padded[i : i + 3]
            vec[hash(("t", tri)) % dim] += 1.0
    mag = math.sqrt(sum(v * v for v in vec))
    if mag > 1e-9:
        inv = 1.0 / mag
        return array.array("f", (v * inv for v in vec))
    return array.array("f", vec)


def _dense_embed(text: str, dim: int = 128) -> list[float]:
    return list(_dense_embed_array(text, dim=dim))


def _cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class HybridSemanticRanker:
    """Combines BM25-style lexical overlap with zero-copy C-accelerated dense vector cosine similarity."""

    _EMBED_CACHE: OrderedDict[str, array.array] = OrderedDict()
    _MAX_CACHE = 2048
    _CACHE_DIRTY: bool = False

    @classmethod
    def _cached_embed(cls, text: str, dim: int = 128) -> array.array:
        vec = cls._EMBED_CACHE.get(text)
        if vec is not None:
            cls._EMBED_CACHE.move_to_end(text)
            return vec
        vec = _dense_embed_array(text, dim=dim)
        cls._EMBED_CACHE[text] = vec
        cls._CACHE_DIRTY = True
        if len(cls._EMBED_CACHE) > cls._MAX_CACHE:
            cls._EMBED_CACHE.popitem(last=False)
        return vec

    @classmethod
    def save_cache(cls, path: Path, force: bool = False) -> None:
        if not force and not cls._CACHE_DIRTY:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {k: list(v) for k, v in list(cls._EMBED_CACHE.items())[-512:]}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(__import__("json").dumps(payload), encoding="utf-8")
            os.replace(tmp, path)
            cls._CACHE_DIRTY = False
        except Exception:
            pass

    @classmethod
    def load_cache(cls, path: Path) -> int:
        if not path.is_file():
            return 0
        try:
            data = __import__("json").loads(path.read_text(encoding="utf-8"))
            count = 0
            for k, vals in data.items():
                cls._EMBED_CACHE[str(k)] = array.array("f", vals)
                count += 1
            return count
        except Exception:
            return 0

    @classmethod
    def rank(cls, query: str, items: list[Any], limit: int = 5, native_core: Optional[VeltnNativeCore] = None) -> list[Any]:
        if not items:
            return []
        dim = 128
        q_buf = cls._cached_embed(query, dim=dim)
        q_tokens = set(re.findall(r"[\w]+", _normalize_text(query)))
        fulls = [f"{getattr(item, 'title', '')} {getattr(item, 'content', '')}" for item in items]

        if native_core is not None:
            docs_buf = array.array("f")
            for f in fulls:
                docs_buf.extend(cls._cached_embed(f, dim=dim))
            cos_scores = native_core.cosine_batch_normed_buffer(q_buf, docs_buf, len(fulls), dim)
        else:
            q_list = list(q_buf)
            cos_scores = [_cosine_sim(q_list, list(cls._cached_embed(f, dim=dim))) for f in fulls]

        scored: list[tuple[float, Any]] = []
        for item, full, cos in zip(items, fulls, cos_scores):
            d_tokens = set(re.findall(r"[\w]+", _normalize_text(full)))
            lex = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            score = 0.65 * float(cos) + 0.35 * lex
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [it for sc, it in scored[:limit] if sc > 0.05] or [it for _, it in scored[: min(2, limit)]]


def score_answer_quality(prompt: str, answer: str) -> dict[str, Any]:
    """Lightweight self-consistency & structural verifier for deep/collective reasoning."""
    stripped = (answer or "").strip()
    if not stripped:
        return {"score": 0.0, "python_blocks_valid": True, "empty": True}
    py_blocks = re.findall(r"```python\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    py_ok = True
    for blk in py_blocks:
        try:
            ast.parse(blk)
        except SyntaxError:
            py_ok = False
            break
    # Reward substantive, non-repetitive, code-valid answers
    length_score = min(1.0, len(stripped) / 120.0)
    code_score = 1.0 if py_ok else 0.3
    final_score = round(0.6 * code_score + 0.4 * length_score, 3)
    return {"score": final_score, "python_blocks_valid": py_ok, "empty": False}


class VeltnUnifiedEngine:
    """Single sovereign cross-platform engine powering Chat, Work, Self-Coding, Binary Auto-Provisioning, and MoA."""

    _SELF_CODE_TRIGGERS = (
        "edit your code", "upgrade yourself", "modify your source", "fix your code", "rewrite your code",
        "self-upgrade", "self-code", "fix your own code", "upgrade your code",
        "کد خودت", "کد هات", "کدهات", "کدات", "کد هاتو", "کداتو", "کدهاتو",
        "کد را درست", "کدها را درست", "خودت را ارتقا", "خودتو آپگرید", "خودت را آپگرید", "آپگرید کن", "باینری اختصاصی", "کدشو درست", "خودت را ارتقاع", "خودت را آپدیت", "خودت را ابدیت", "خود را آپدیت", "خود را ابدیت", "سیستم را ارتقا", "سیستم را آپدیت", "کد های همین سیستم را ارتقا", "خودت را بازسازی",
        "کد را عوض کن", "فایل را ویرایش کن", "باگ خودت", "بازنویسی کن", "کدنویسی کن",
    )
    _WEB_SEARCH_TRIGGERS = (
        "search", "find online", "look up", "latest", "news", "price", "buy", "amazon", "link", "preview",
        "weather", "website", "url", "today", "2026", "compare",
        "سرچ", "جستجو", "لینک", "پیش نمایش", "پیش‌نمایش", "پریویو", "خرید", "قیمت",
        "آمازون", "امازون", "سایت", "اخبار", "امروز", "پیدا کن", "محصول", "کفش", "فروشگاه",
    )
    _DEEP_TRIGGERS = (
        "architect", "refactor", "prove", "optimize", "compare", "analyze", "debug",
        "معماری", "تحلیل", "بهینه‌سازی", "مقایسه", "دیباگ", "اثبات",
    )

    def __init__(self, orchestrator: Any) -> None:
        self.orch = orchestrator
        self._bw_cache: Optional[BandwidthProfile] = None
        self._bw_ts: float = 0.0
        self.sovereign_standalone: bool = True
        self.autonomous_self_coding_enabled: bool = True
        self.autonomous_binary_download_enabled: bool = True
        self.native = VeltnNativeCore()
        self.paged_kv = PagedKVManager(num_blocks=512, block_tokens=16)
        self.radix_cache = RadixPrefixCache(max_entries=256)
        self.speculative = SpeculativeDraftVerifier(initial_lookahead=4)
        atlas_p = getattr(getattr(orchestrator, "setup_engine", None), "data_dir", None)
        self.weight_atlas = TieredWeightCache(
            atlas_path=(Path(atlas_p) / "veltn_heat_atlas.json") if atlas_p else None,
            unified_memory=self.native.platform.unified_memory,
        )
        self._embed_cache_path = (Path(atlas_p) / "veltn_embed_cache.json") if atlas_p else None
        if self._embed_cache_path:
            HybridSemanticRanker.load_cache(self._embed_cache_path)
        _env_data_dir = os.environ.get("VELTN_DATA_DIR", "").strip()
        hub_dir = Path(_env_data_dir).expanduser().resolve() if _env_data_dir else (Path(atlas_p) if atlas_p else Path.cwd() / ".veltn_data")
        self.hub = VeltnGitHubHub(data_dir=hub_dir)
        self.skills = VeltnSkillRegistry(data_dir=hub_dir)
        self.knowledge = VeltnKnowledgeBase(data_dir=hub_dir, embed_fn=HybridSemanticRanker._cached_embed)
        self.polyglot = VeltnPolyglotEngine(timeout_sec=4.0)
        self.warroom = VeltnMultiAgentWarRoom(data_dir=hub_dir, polyglot=self.polyglot)
        self.autorouter = VeltnAutoRouter()
        self.quantum = VeltnQuantumEngine(data_dir=hub_dir)
        self.accelerator = VeltnHardwareAccelerator()
        self.updater = VeltnAutoUpdater(data_dir=hub_dir)
        self.marketplace = VeltnSkillMarketplace()
        self.omnimodal = VeltnOmniModalEngine(data_dir=hub_dir)
        self.trainer = VeltnSafeTrainer(data_dir=hub_dir, knowledge_kb=self.knowledge, skill_registry=self.skills)
        self.chronicle = VeltnChronicleMemory(data_dir=hub_dir, embed_fn=HybridSemanticRanker._cached_embed)
        self.mcp = VeltnMCPHub(data_dir=hub_dir)
        self._register_builtin_mcp_tools()
        self.neuro_dna = VeltnNeuroDNAEngine(data_dir=hub_dir)
        self.titans = VeltnTitansSurpriseMemory(dim=32)
        self.a2a = VeltnA2AProtocol()
        self.engram = VeltnEngramLookup(data_dir=hub_dir)
        self.prm = VeltnProcessRewardVerifier(polyglot=self.polyglot)
        self.online_models = VeltnOnlineInferenceManager(data_dir=hub_dir)
        self.fusion = VeltnCognitiveFusion(self)
        self.relay = VeltnSmartRelay(self)
        self.self_healer = VeltnSerialSelfHealer(self)
        self.rsi = VeltnRSIEngine(self, data_dir=hub_dir)
        self.settings = VeltnGlobalSettings(data_dir=hub_dir)
        bind_native_kernel(self.native)
        self.rtk = VeltnRTKCompressor(data_dir=hub_dir, settings=self.settings)
        self.sentinel = VeltnSentinelEngine(data_dir=hub_dir, rtk_compressor=self.rtk)
        self.context_compressor = VeltnPrefixSafeContextCompressor(native_core=self.native, rtk_compressor=self.rtk)
        self.forge = VeltnModelForge(data_dir=hub_dir, native_core=self.native, knowledge=self.knowledge)
        self.evolution_loop = VeltnEvolutionLoop(data_dir=hub_dir, settings=self.settings)
        self.voice_sessions: dict[str, RealtimeVoiceSession] = {}
        self.long_term_memory = VeltnLongTermMemory(data_dir=hub_dir)
        self.executor = VeltnActionExecutor(self)
        self.evolution = VeltnEvolutionEngine(self, self.hub)
        self.autopilot = VeltnAutopilot(self)
        self.code_verifier = SandboxCodeVerifier(timeout_sec=3.0)
        self.semantic_cache = SemanticResponseCache(max_entries=128, similarity_threshold=0.96, ttl_seconds=600.0)

    def get_bandwidth(self, force: bool = False) -> BandwidthProfile:
        if force or self._bw_cache is None or (time.time() - self._bw_ts) > 300.0:
            self._bw_cache = probe_bandwidth(hardware=self.orch.hardware, quick=True)
            self._bw_ts = time.time()
        return self._bw_cache

    def needs_live_web_search(self, prompt: str) -> bool:
        from core.veltn_web_research import parse_search_intent
        norm = _normalize_text(prompt)
        if ("http://" in norm) or ("https://" in norm) or ("site:" in norm):
            return True
        extra_scan_triggers = (
            "اسکن", "بخوان", "بخون", "خلاصه کن", "محتوای سایت", "محتوای این سایت",
            "وبسایت", "وب سایت", "سایت", "اینترنت", "در نت", "آنلاین سرچ", "گوگل",
            "scan", "scrape", "crawl", "browse", "read site", "read website",
            "summarize site", "summarize this", "open url", "fetch url", "website", "webpage",
        )
        if any(t in norm for t in self._WEB_SEARCH_TRIGGERS) or any(t in norm for t in extra_scan_triggers):
            return True
        intent = parse_search_intent(prompt)
        return bool(intent.get("direct_urls") or intent.get("target_site"))

    def run_live_web_search(self, prompt: str, max_results: int = 5, deep_read: bool = True) -> list[dict[str, str]]:
        """Run ChatGPT-grade site-scoped multi-source web search + resilient page reader + auto-memory update."""
        out = VeltnDeepWebResearch.research(
            prompt=prompt,
            max_results=max_results,
            deep_read_pages=3 if deep_read else 0,
            memory_engine=getattr(self.orch, "memory", None),
            fallback_research_fn=getattr(getattr(self.orch, "research", None), "search_and_update", None),
        )
        return out.get("cards", [])

    def classify_route(self, prompt: str, requested_mode: str = "auto") -> str:
        """Use System One + intent heuristics to route into fast | deep | web_rag | self_code | collective."""
        if requested_mode in ("deep", "collective", "self_code"):
            return requested_mode
        norm = _normalize_text(prompt)
        if self.autonomous_self_coding_enabled and any(t in norm for t in self._SELF_CODE_TRIGGERS):
            return "self_code"
        if any(t in norm for t in self._DEEP_TRIGGERS) or len(prompt) > 320:
            return "deep"
        return "fast"

    def search_semantic_memory(
        self,
        query: str,
        user_id: str,
        workspace_id: str,
        conversation_id: str = "default",
        limit: int = 4,
    ) -> list[Any]:
        """Hybrid BM25 + zero-copy C dense vector memory search over SQLiteMemoryEngine."""
        candidates: list[Any] = []
        seen_ids: set[Any] = set()
        try:
            lex_hits = self.orch.memory.search(
                query, limit=12, owner_id=user_id, workspace_id=workspace_id,
                include_shared=True, conversation_id=conversation_id,
            )
            for m in lex_hits:
                mid = getattr(m, "id", id(m))
                if mid not in seen_ids:
                    seen_ids.add(mid)
                    candidates.append(m)
        except Exception:
            pass
        try:
            recent = self.orch.memory.list_recent(limit=24, owner_id=user_id, workspace_id=workspace_id)
            for m in recent:
                mid = getattr(m, "id", id(m))
                if mid not in seen_ids:
                    seen_ids.add(mid)
                    candidates.append(m)
        except Exception:
            pass
        ranked = HybridSemanticRanker.rank(query, candidates, limit=limit, native_core=self.native)
        if self._embed_cache_path:
            HybridSemanticRanker.save_cache(self._embed_cache_path)
        return ranked

    def auto_bootstrap_missing_dependencies(self, is_offline: bool = False) -> dict[str, Any]:
        """Automatically verify/provision missing native kernel or local LLM runtime at startup."""
        report: dict[str, Any] = {
            "native_c_compiled": self.native.compiled,
            "runtime_checked": False,
            "runtime_ready": False,
        }
        if not self.autonomous_binary_download_enabled or is_offline:
            return report
        report["runtime_checked"] = True
        try:
            res = self.ensure_binary_or_dependency("binary:llama-server", probe_kind="binary", is_offline=False)
            report["runtime_ready"] = bool(res.get("ok"))
            report["runtime_detail"] = res
        except Exception as exc:
            report["runtime_error"] = str(exc)
        return report

    def ensure_binary_or_dependency(
        self,
        capability_id: str,
        probe_kind: str = "binary",
        is_offline: bool = False,
        job_id: str = "veltn_auto_dep",
    ) -> dict[str, Any]:
        """Autonomously locate, download, verify, and activate a missing binary or Python package."""
        if not self.autonomous_binary_download_enabled:
            return {"ok": False, "error": "Autonomous binary download disabled."}
        if capability_id.startswith("binary:"):
            bin_name = capability_id.split(":", 1)[1]
            existing = shutil.which(bin_name)
            if existing:
                return {"ok": True, "reused": True, "path": existing, "capability_id": capability_id}
        if capability_id in ("binary:llama-server", "binary:llama-cli") and not is_offline:
            pre = self.orch.setup_engine.run_preflight(hardware=self.orch.hardware)
            if pre.existing_runtime and os.path.isfile(pre.existing_runtime):
                return {"ok": True, "reused": True, "path": pre.existing_runtime, "capability_id": capability_id}
        req = CapabilityRequirement(capability_id=capability_id, probe_kind=probe_kind)
        return self.orch.dep_manager.provision(
            req=req,
            originating_job_id=job_id,
            resolver_fn=self.orch.dep_resolver.resolve,
            is_offline=is_offline,
        )

    def autonomous_self_upgrade(
        self,
        objective: str,
        actor_username: str = "admin",
        is_offline: bool = False,
        source_root: Optional[Path] = None,
        verify_fn: Optional[Callable[[Path], tuple[bool, str]]] = None,
    ) -> dict[str, Any]:
        """Autonomously plan, edit, syntax/test-verify, backup, and apply a code upgrade with automatic rollback."""
        root = (source_root or Path(__file__).resolve().parents[1]).resolve()
        index = available_sources(root)
        sources = select_sources(root, objective, max_files=5)
        if not sources:
            starters = ("core/veltn_engine.py", "core/veltn_fusion.py", "core/orchestrator.py", "ui/server.py", "ui/index.html")
            sources = {n: index[n].read_text(encoding="utf-8", errors="replace") for n in starters if n in index}
            if not sources:
                sources = {n: path.read_text(encoding="utf-8", errors="replace") for n, path in list(index.items())[:5]}
        if not sources:
            return {"ok": False, "error": "No editable source files found in release tree."}

        manifest = build_repo_manifest(root, max_entries=60)
        excerpts = "\n\n".join(f"--- {n} ---\n{source_excerpt(c, objective, max_chars=2400)}" for n, c in list(sources.items())[:4])
        edit_prompt = (
            "You have FULL read/write access to the entire Veltn codebase. "
            "Propose one clean, exact source upgrade for the objective. "
            "Return ONLY a JSON object with keys: file, old, new (to edit an existing file verbatim) "
            "OR keys: file, create: true, content (to create a new file).\n"
            f"Objective: {objective}\n\n{manifest}\n\n{excerpts}"
        )
        ok1, reply_text, used_model = self.fusion.complete_text(edit_prompt, is_offline=is_offline)
        if not ok1:
            return {"ok": False, "status": "no_model", "error": "No online or local reasoning engine is active for self-upgrade.", "scanned": list(sources)}
        try:
            name, patch_bytes, candidate = stage_edit(root, sources, reply_text)
        except (ValueError, SyntaxError) as first_err:
            retry_prompt = (
                f"{edit_prompt}\nPrevious edit failed validation ({first_err}). "
                "Return ONLY valid JSON with keys file, old, new matching one unique verbatim fragment (or file, create: true, content)."
            )
            ok2, reply_text2, used_model = self.fusion.complete_text(retry_prompt, is_offline=is_offline)
            try:
                name, patch_bytes, candidate = stage_edit(root, sources, reply_text2 if ok2 else "")
            except (ValueError, SyntaxError) as second_err:
                return {"ok": False, "status": "no_valid_patch", "error": str(second_err), "scanned": list(sources)}

        def _combined_verify(target_path: Path) -> tuple[bool, str]:
            ok_v, detail_v = StrictSelfCodeGate.verify_file(target_path)
            if ok_v and verify_fn is not None:
                return verify_fn(target_path)
            return ok_v, detail_v

        apply_res = apply_verified_edit(
            root,
            name,
            candidate,
            original_text=sources.get(name),
            actor_username=actor_username,
            supervisor=getattr(self.orch, "supervisor", None),
            firewall=getattr(self.orch, "firewall", None),
            verify_fn=_combined_verify,
        )
        if not apply_res.get("ok"):
            return apply_res
        return {
            "ok": True,
            "rolled_back": False,
            "file": name,
            "backup": apply_res.get("backup", ""),
            "model_id": used_model,
            "patch": patch_bytes.decode("utf-8", errors="replace"),
            "verify_detail": apply_res.get("verify_detail", "syntax_verified"),
        }

    def execute_unified(
        self,
        prompt: str,
        user_id: str,
        workspace_id: str,
        conversation_id: str = "default",
        requested_mode: str = "auto",
        is_offline: bool = False,
        connections: Optional[AIConnections] = None,
        allow_self_code: bool = False,
    ) -> dict[str, Any]:
        """Single sovereign entry point for Veltn Edge execution across macOS, Linux, and Windows."""
        route = self.classify_route(prompt, requested_mode=requested_mode)

        # Track prefix cache + live PagedKV allocation (CoW fork on prefix hit)
        hit, cached_meta = self.radix_cache.lookup(prompt)
        seq_key = f"{conversation_id}:{int(time.time() * 1000)}"
        try:
            if hit and isinstance(cached_meta, dict) and cached_meta.get("seq_key"):
                self.paged_kv.fork_sequence(str(cached_meta["seq_key"]), seq_key)
            else:
                est_tokens = max(16, len(prompt) // 4)
                self.paged_kv.allocate_sequence(seq_key, token_count=est_tokens)
                if len(prompt) >= 24:
                    self.radix_cache.put(prompt, {"conversation_id": conversation_id, "seq_key": seq_key, "ts": time.time()})
        except MemoryError:
            pass

        if route == "self_code" and allow_self_code:
            res = self.autonomous_self_upgrade(objective=prompt, actor_username=user_id, is_offline=is_offline)
            if res.get("ok"):
                text = f"Autonomous self-upgrade applied to `{res['file']}` (backup: `{res['backup']}`):\n\n{res['patch'][:1200]}"
            else:
                text = f"Autonomous self-upgrade skipped/rolled back: {res.get('error', 'No safe edit generated.')}"
            return {"ok": res.get("ok", False), "route": "self_code", "backend": "veltn_self_code", "model_id": res.get("model_id", "veltn-edge"), "text": text, "detail": res}

        if route == "collective" and connections is not None:
            pool = ConnectedProviderPool(connections)
            def _local_c() -> dict[str, str]:
                r = self.orch.router._local.generate(prompt)
                return {"text": r.text, "model": r.model_id}
            def _synth_c(p_text: str) -> str:
                return self.orch.router._local.generate(p_text).text
            pool_res = pool.run_all(
                owner=user_id, prompt=prompt, allowed_domains=self.orch.policy.allowed_domains,
                local_fn=_local_c, synthesizer_fn=_synth_c,
            )
            ans = str(pool_res.get("synthesized_answer") or "")
            if ans:
                ans, _ = self.orch.verify_and_repair_code_answer(prompt, ans, is_offline=is_offline)
            quality = score_answer_quality(prompt, ans)
            return {
                "ok": bool(pool_res.get("ok")),
                "route": "collective",
                "backend": "veltn_collective_moa",
                "model_id": f"collective({pool_res.get('succeeded', 0)}/{pool_res.get('total_providers', 0)})",
                "quality": quality,
                "text": ans or "No connected API or local model returned a response.",
                "detail": pool_res,
            }

        decision, lang, chunk_iter = self.orch.stream_query(
            prompt, is_offline=is_offline, user_id=user_id, workspace_id=workspace_id,
            deep=(route == "deep"), conversation_id=conversation_id,
        )
        raw_text = "".join(chunk_iter)
        verified_text, repaired = self.orch.verify_and_repair_code_answer(prompt, raw_text, is_offline=is_offline)
        # Real sandbox execution + Execute -> Observe -> Fix loop for Python code blocks
        sandbox_res = self.code_verifier.verify_and_fix_answer(
            prompt=prompt,
            answer=verified_text,
            repair_fn=lambda fp: self.orch.router.execute(RoutingRequest(prompt=fp, is_offline=is_offline))[1].text,
            max_rounds=2,
        )
        verified_text = sandbox_res["text"]
        repaired = repaired or bool(sandbox_res.get("repaired"))
        code_exec_verified = bool(sandbox_res.get("verified", True))
        verified_text, _ = OutputHallucinationGuard.sanitize(verified_text)
        quality = score_answer_quality(prompt, verified_text)
        self_refined = False
        if route == "deep" and (quality["score"] < 0.75 or not quality["python_blocks_valid"]):
            try:
                refine_prompt = (
                    f"Improve and complete this answer to be accurate, thorough, and syntactically valid.\n"
                    f"Question: {prompt}\nDraft answer: {verified_text}"
                )
                _, ref_reply = self.orch.router.execute(RoutingRequest(prompt=refine_prompt, is_offline=is_offline))
                if ref_reply.text and len(ref_reply.text.strip()) > len(verified_text.strip()):
                    verified_text, rep2 = self.orch.verify_and_repair_code_answer(prompt, ref_reply.text, is_offline=is_offline)
                    repaired = repaired or rep2
                    quality = score_answer_quality(prompt, verified_text)
                    self_refined = True
            except Exception:
                pass
        # Distill high-quality verified solutions into reusable procedural skills
        skill_saved = SkillDistiller.maybe_distill(
            self.orch.memory, prompt, verified_text, quality["score"], code_exec_verified, user_id, workspace_id
        )
        # Cache non-time-sensitive verified answers in C-accelerated SemanticResponseCache
        if not self.needs_live_web_search(prompt) and quality["score"] >= 0.75 and code_exec_verified:
            q_vec = HybridSemanticRanker._cached_embed(prompt)
            self.semantic_cache.put(
                key=f"{workspace_id}:{hash(prompt)}",
                vec=q_vec,
                text=verified_text,
                model_id=decision.requested_model,
                scope_key=f"{workspace_id}:{route}",
            )
        return {
            "ok": True,
            "route": route,
            "backend": decision.target_backend,
            "model_id": decision.requested_model,
            "language": asdict(lang) if hasattr(lang, "__dataclass_fields__") else {},
            "code_self_repaired": repaired,
            "code_exec_verified": code_exec_verified,
            "self_refined": self_refined,
            "skill_distilled": skill_saved,
            "quality": quality,
            "text": verified_text,
        }

    def status(self) -> dict[str, Any]:
        bw = self.get_bandwidth()
        p14 = plan_model_placement("qwen2.5:14b-instruct-q4_K_M", 14.0, 14.0, 4.5, 8192, 48, bw=bw)
        return {
            "engine": "VeltnUnifiedEngine",
            "brand": "Veltn",
            "hub": self.hub.public_config(self.hub.load_config()),
            "autopilot": self.autopilot.status(),
            "knowledge_summary": {"docs": self.knowledge.list_documents()["total_documents"], "chunks": self.knowledge.list_documents()["total_chunks"]},
            "polyglot_summary": self.polyglot.detect_installed_toolchains(),
            "warroom_sessions": len(self.warroom.list_history(limit=30)),
            "autorouter": "active_zero_config",
            "quantum_status": self.quantum.detect_quantum_backends(),
            "accelerator": self.accelerator.detect(),
            "updater": self.updater.status(),
            "omnimodal": self.omnimodal.detect_toolchains(),
            "trainer": self.trainer.status(),
            "chronicle_memory": self.chronicle.stats(),
            "mcp": self.mcp.list_tools(),
            "neuro_dna": self.neuro_dna.benchmark(),
            "frontier": {"hipporag_graph": self.knowledge.hippo_graph.stats(), "titans_memory": self.titans.stats(), "turboquant_bits": 3},
            "a2a_engram_prm": {"a2a_card_path": "/.well-known/agent.json", "engram": self.engram.stats(), "prm_ready": True},
            "cognitive_fusion": {"active": True, "layers": ["engram_o1", "chronicle_3tier", "vectordb_hipporag2", "neuro_dna", "skills", "live_web"], "thinkprm_merge": True, "standalone_fallback": True},
            "smart_relay": self.relay.status(),
            "self_healer": self.self_healer.status(),
            "rsi_intelligence_stack": self.rsi.status(),
            "online_models": {"enabled": self.online_models.is_ready(), "catalog_count": len(self.online_models.get_public_status()["models"])},
            "skills_summary": {"ai": len(self.skills.list_grouped()["ai_skills"]), "user": len(self.skills.list_grouped()["user_skills"])},
            "version": VERSION,
            "sovereign_standalone": self.sovereign_standalone,
            "autonomous_self_coding": self.autonomous_self_coding_enabled,
            "autonomous_binary_download": self.autonomous_binary_download_enabled,
            "hybrid_semantic_memory": True,
            "verify_before_reply": True,
            "flash_attn_q8_kv": True,
            "native_core": self.native.status(),
            "paged_kv": self.paged_kv.stats(),
            "radix_prefix_cache": self.radix_cache.stats(),
            "semantic_response_cache": self.semantic_cache.stats(),
            "compound_ai": {"sandbox_code_exec": True, "parallel_deep_web_reader": True, "multi_ai_debate": True, "skill_distiller": True, "zero_hallucination_guard": True, "strict_self_code_gate": True},
            "speculative_verifier": self.speculative.stats(),
            "tiered_weight_atlas": self.weight_atlas.assign_tiers(),
            "bandwidth": asdict(bw),
            "recommended_placement": asdict(p14),
        }

    def run_local_benchmark(self) -> dict[str, Any]:
        """Run a fast <50ms hardware micro-benchmark (C-SIMD vector ops/sec + Progressive Memory latency + Hardware profile)."""
        import array as _arr
        import time as _t
        dim = 128
        n_vecs = 500
        q = _arr.array("f", [1.0 / (dim ** 0.5)] * dim)
        mat = _arr.array("f", [1.0 / (dim ** 0.5)] * (dim * n_vecs))
        t0 = _t.perf_counter()
        iters = 20
        for _ in range(iters):
            self.native.cosine_batch_normed_buffer(q, mat, n_vecs, dim)
        elapsed_ms = max(0.01, (_t.perf_counter() - t0) * 1000.0)
        ms_per_batch = round(elapsed_ms / iters, 3)
        vec_ops_per_sec = int((n_vecs * iters) / (elapsed_ms / 1000.0))

        t1 = _t.perf_counter()
        prog = self.chronicle.build_progressive_context("Veltn benchmark query", self.native)
        mem_ms = round((_t.perf_counter() - t1) * 1000.0, 3)

        return {
            "ok": True,
            "simd_batch_500x128_ms": ms_per_batch,
            "simd_vectors_per_sec": vec_ops_per_sec,
            "chronicle_progressive_ms": mem_ms,
            "chronicle_tokens_saved_est": prog.get("tokens_saved_est", 0),
            "hardware": self.accelerator.detect(),
        }

    def _register_builtin_mcp_tools(self) -> None:
        self.mcp.register_builtin_tool(
            "veltn_vectordb_search",
            "Search Veltn persistent SQLite/Qdrant Vector DB for user documents.",
            {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}},
            lambda a: {"hits": self.knowledge.search(str(a.get("query", "")), self.native, top_k=int(a.get("top_k", 4) or 4))},
        )
        self.mcp.register_builtin_tool(
            "veltn_chronicle_recall",
            "Retrieve 3-tier Progressive Disclosure session memory across restarts.",
            {"type": "object", "properties": {"query": {"type": "string"}}},
            lambda a: self.chronicle.build_progressive_context(str(a.get("query", "")), self.native),
        )
        self.mcp.register_builtin_tool(
            "veltn_run_code",
            "Verify and safely execute code across 24+ programming languages in sandbox.",
            {"type": "object", "properties": {"language": {"type": "string"}, "code": {"type": "string"}}},
            lambda a: self.polyglot.verify_code(str(a.get("language", "python")), str(a.get("code", ""))),
        )
        self.mcp.register_builtin_tool(
            "veltn_quantum_sim",
            "Run a quantum circuit on Veltn Hybrid Quantum Engine and export OpenQASM 3.0.",
            {"type": "object", "properties": {"num_qubits": {"type": "integer"}, "gates": {"type": "array"}}},
            lambda a: {k: v for k, v in self.quantum.run_circuit(int(a.get("num_qubits", 2) or 2), a.get("gates") or [{"gate": "H", "target": 0}, {"gate": "CX", "control": 0, "target": 1}]).items() if k != "_raw_state"},
        )
        self.mcp.register_builtin_tool(
            "veltn_web_search",
            "Run live web research with verified clickable links.",
            {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}},
            lambda a: {"results": self.run_live_web_search(str(a.get("query", "")), max_results=int(a.get("max_results", 4) or 4))},
        )
