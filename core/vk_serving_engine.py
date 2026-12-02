"""Veltn-Core v1.1.3 — Unified High-Throughput Serving Pipeline.

Integrates all Veltn-Core inference subsystems into a single cohesive serving engine:
  1. RadixPrefixCache & DisaggregatedPDCluster (prefix reuse + P/D routing)
  2. ContinuousBatchScheduler (iteration-level slot admission + chunked prefill)
  3. VKSpeculativeDecoder (zero-VRAM n-gram suffix speculation + lossless verification)
  4. VKPagedKVCache (CoW prefix page sharing)
  5. VKGPUModelSession (CUDA/Metal/Vulkan GPU-resident execution when available)
"""

from __future__ import annotations

from typing import Any, Sequence

from core.vk_datacenter import ContinuousBatchScheduler
from core.vk_disagg_router import DisaggregatedPDCluster
from core.vk_gpu_backend import VKGPUModelSession, get_vk_gpu_manager
from core.vk_hyper_router import FastPromptCache, cascade_route_tier
from core.vk_speculative import VKSpeculativeDecoder


class VeltnUnifiedServingEngine:
    """Single-entry serving orchestrator uniting Radix, P/D Disagg, Continuous Batching & Speculative Decode."""

    def __init__(
        self,
        *,
        prefill_workers: list[str] | None = None,
        decode_workers: list[str] | None = None,
        max_num_seqs: int = 256,
        chunked_prefill_tokens: int = 2048,
        spec_ngram_order: int = 3,
        spec_max_draft: int = 4,
    ) -> None:
        self.cluster = DisaggregatedPDCluster(
            prefill_workers=prefill_workers or ["prefill-0"],
            decode_workers=decode_workers or ["decode-0"],
        )
        self.scheduler = ContinuousBatchScheduler(
            max_num_seqs=max_num_seqs,
            chunked_prefill_tokens=chunked_prefill_tokens,
        )
        self.speculative = VKSpeculativeDecoder(
            ngram_order=spec_ngram_order,
            max_draft_len=spec_max_draft,
        )
        self.gpu_session = VKGPUModelSession(get_vk_gpu_manager())
        self.prompt_cache = FastPromptCache()
        self.total_requests = 0
        self.total_saved_prefill_tokens = 0

    def submit_request(self, req_id: str, prompt_tokens: Sequence[int], max_new_tokens: int = 128) -> dict[str, Any]:
        self.total_requests += 1
        cached = self.prompt_cache.lookup(prompt_tokens)
        tier_info = cascade_route_tier(prompt_tokens)
        route = self.cluster.route_request(prompt_tokens)
        route["cascade_tier"] = tier_info
        route["exact_cache_hit"] = cached is not None
        self.total_saved_prefill_tokens += int(route["prefix_matched_tokens"])
        self.speculative.ingest_tokens(prompt_tokens)
        uncached = max(1, int(route["prefill_compute_tokens"]))
        self.scheduler.submit(req_id, prompt_tokens=uncached, max_new_tokens=max_new_tokens)
        # Cache newly prefilled prefix in the assigned worker's Radix tree
        pw = route["prefill_worker"]
        self.cluster.radix_caches[pw].insert(prompt_tokens, list(range(len(prompt_tokens))))
        return route

    def step_iteration(self) -> dict[str, Any]:
        sched_res = self.scheduler.step()
        return {
            **sched_res,
            "speculative": self.speculative.stats(),
            "total_requests": self.total_requests,
            "total_saved_prefill_tokens": self.total_saved_prefill_tokens,
        }

    def status(self) -> dict[str, Any]:
        return {
            "gpu_backend": get_vk_gpu_manager().status()["active_backend"],
            "gpu_resident_ready": self.gpu_session.is_gpu_resident_ready(),
            "enterprise_libs": self.gpu_session.enterprise_libs_available(),
            "total_requests": self.total_requests,
            "total_saved_prefill_tokens": self.total_saved_prefill_tokens,
            "active_seqs": len(self.scheduler.active),
            "waiting_seqs": len(self.scheduler.waiting),
            "completed_seqs": len(self.scheduler.completed),
            "speculative": self.speculative.stats(),
        }


_UNIFIED_ENGINE = VeltnUnifiedServingEngine()


def get_unified_serving_engine() -> VeltnUnifiedServingEngine:
    return _UNIFIED_ENGINE
