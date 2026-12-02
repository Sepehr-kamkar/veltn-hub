"""Veltn-Core v1.1.3 — Datacenter Cluster Parallelism (TP/PP/DP/EP), NCCL/RDMA Tuning & Continuous Batching.

Designed for enterprise/datacenter AI servers (8x H100/H200/B200 NVSwitch, AMD Instinct MI300X,
and multi-node InfiniBand/RoCEv2 clusters) as well as workstation multi-GPU setups.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from core.vk_gpu_backend import estimate_model_vram_mb, estimate_roofline_tok_s

DATACENTER_GPU_PROFILES: dict[str, dict[str, Any]] = {
    "b200_192gb": {
        "name": "NVIDIA B200 SXM (192 GB)",
        "vram_mb": 196608.0,
        "bandwidth_gbps": 8000.0,
        "intra_node_fabric": "nvlink",
        "nvlink_gbps": 1800.0,
        "supports_fp8": True,
        "supports_fp4": True,
    },
    "h200_141gb": {
        "name": "NVIDIA H200 SXM5 (141 GB)",
        "vram_mb": 144384.0,
        "bandwidth_gbps": 4800.0,
        "intra_node_fabric": "nvlink",
        "nvlink_gbps": 900.0,
        "supports_fp8": True,
        "supports_fp4": False,
    },
    "h100_80gb": {
        "name": "NVIDIA H100 SXM5 (80 GB)",
        "vram_mb": 81920.0,
        "bandwidth_gbps": 3350.0,
        "intra_node_fabric": "nvlink",
        "nvlink_gbps": 900.0,
        "supports_fp8": True,
        "supports_fp4": False,
    },
    "mi300x_192gb": {
        "name": "AMD Instinct MI300X (192 GB)",
        "vram_mb": 196608.0,
        "bandwidth_gbps": 5300.0,
        "intra_node_fabric": "xgmi",
        "nvlink_gbps": 896.0,
        "supports_fp8": True,
        "supports_fp4": False,
    },
    "l40s_48gb": {
        "name": "NVIDIA L40S PCIe (48 GB)",
        "vram_mb": 49152.0,
        "bandwidth_gbps": 864.0,
        "intra_node_fabric": "pcie",
        "nvlink_gbps": 64.0,
        "supports_fp8": True,
        "supports_fp4": False,
    },
    "rtx4090_24gb": {
        "name": "NVIDIA RTX 4090 (24 GB)",
        "vram_mb": 24576.0,
        "bandwidth_gbps": 1008.0,
        "intra_node_fabric": "pcie",
        "nvlink_gbps": 64.0,
        "supports_fp8": True,
        "supports_fp4": False,
    },
}


def plan_datacenter_cluster(
    *,
    gpu_profile: str = "h200_141gb",
    gpus_per_node: int = 8,
    num_nodes: int = 1,
    inter_node_fabric: str = "infiniband_ndr",
    params_b: float = 405.0,
    n_layers: int = 126,
    quant: str = "q4_k_m",
    n_kv_head: int = 8,
    head_dim: int = 128,
    context_len: int = 32768,
    kv_quant: str = "q8_0",
    is_moe: bool = False,
    num_experts: int = 16,
) -> dict[str, Any]:
    """Plan 3D Parallelism (TP x PP x DP + MoE Expert Parallelism) and NCCL/RDMA tuning for large clusters."""
    prof = DATACENTER_GPU_PROFILES.get(gpu_profile, DATACENTER_GPU_PROFILES["h200_141gb"])
    g_per_node = max(1, int(gpus_per_node))
    nodes = max(1, int(num_nodes))
    total_gpus = g_per_node * nodes
    intra_fabric = str(prof["intra_node_fabric"])
    inter_fabric = str(inter_node_fabric or "infiniband_ndr").strip().lower()

    est = estimate_model_vram_mb(
        params_b=params_b,
        quant=quant,
        n_layers=n_layers,
        n_kv_head=n_kv_head,
        head_dim=head_dim,
        context_len=context_len,
        kv_quant=kv_quant,
        runtime_overhead_mb=1024.0,
    )
    node_usable_mb = g_per_node * float(prof["vram_mb"]) * 0.90
    cluster_usable_mb = nodes * node_usable_mb
    fits_single_node = est["total_vram_mb"] <= node_usable_mb
    fits_cluster = est["total_vram_mb"] <= cluster_usable_mb

    # Cap TP at intra-node high-speed domain (NVSwitch/XGMI); never span TP across slow Ethernet/PCIe
    if intra_fabric in ("nvlink", "xgmi"):
        min_gpus_needed = max(1, int((est["total_vram_mb"] // max(1.0, float(prof["vram_mb"]) * 0.90)) + 1))
        tp = min(g_per_node, max(1, min_gpus_needed))
        # Round TP up to power of 2 within g_per_node if needed
        p2 = 1
        while p2 < tp and p2 * 2 <= g_per_node:
            p2 *= 2
        tp = p2 if (p2 * float(prof["vram_mb"]) * 0.90 >= est["total_vram_mb"] or p2 == g_per_node) else min(g_per_node, p2 * 2)
    else:
        tp = 1  # PCIe intra-node avoids TP all-reduce penalty

    if fits_single_node:
        pp = 1
        dp = total_gpus // tp
    else:
        pp = min(nodes, max(1, int((est["total_vram_mb"] // max(1.0, node_usable_mb)) + 1)))
        dp = max(1, total_gpus // (tp * pp))

    ep = (tp * dp) if is_moe else 1
    comm_overhead = 5.0 if (pp == 1 and intra_fabric in ("nvlink", "xgmi")) else (14.0 if "infiniband" in inter_fabric or "roce" in inter_fabric else 32.0)

    roofline = estimate_roofline_tok_s(
        memory_bandwidth_gbps=float(prof["bandwidth_gbps"]) * max(1, tp),
        params_b=params_b,
        quant=quant,
        n_layers=n_layers,
        n_kv_head=n_kv_head,
        head_dim=head_dim,
        context_len=context_len,
        kv_quant=kv_quant,
        full_offload=fits_cluster,
        comm_overhead_pct=comm_overhead,
    )

    nccl_env = {
        "NCCL_P2P_LEVEL": "NVL" if intra_fabric == "nvlink" else "SYS",
        "NCCL_ALGO": "Ring,Tree",
        "NCCL_IB_DISABLE": "0" if ("infiniband" in inter_fabric or "roce" in inter_fabric) else "1",
        "NCCL_NET_GDR_LEVEL": "5" if "infiniband" in inter_fabric else "2",
    }

    notes: list[str] = [
        f"TP={tp} bounded inside intra-node {intra_fabric.upper()} domain to avoid inter-node decode all-reduce latency.",
    ]
    if pp > 1:
        notes.append(f"PP={pp} stages across {nodes} nodes via {inter_fabric.upper()} (GDRDMA enabled).")
    if is_moe:
        notes.append(
            f"MoE Expert Parallelism EP={ep} across {num_experts} experts: use Low-Latency Dispatch (CUDA Graph safe) for decode and Normal Dispatch for prefill."
        )
    if not fits_cluster:
        notes.append("Model + KV footprint exceeds cluster VRAM; reduce context_len, switch quant to Q4_K_M/FP8, or add nodes.")

    return {
        "gpu_profile": prof["name"],
        "total_gpus": total_gpus,
        "gpus_per_node": g_per_node,
        "num_nodes": nodes,
        "inter_node_fabric": inter_fabric,
        "parallelism": {"tp": tp, "pp": pp, "dp": dp, "ep": ep},
        "fits_single_node": fits_single_node,
        "fits_cluster": fits_cluster,
        "cluster_usable_vram_gb": round(cluster_usable_mb / 1024.0, 1),
        "model_total_vram_gb": round(est["total_vram_mb"] / 1024.0, 1),
        "roofline": roofline,
        "nccl_env": nccl_env,
        "notes": notes,
    }


@dataclass
class BatchSequence:
    req_id: str
    prompt_tokens: int
    max_new_tokens: int
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    finished: bool = False


@dataclass
class ContinuousBatchScheduler:
    """Iteration-level Continuous Batching + Chunked Prefill scheduler for high-throughput GPU serving."""

    max_num_seqs: int = 256
    chunked_prefill_tokens: int = 2048
    waiting: deque[BatchSequence] = field(default_factory=deque)
    active: list[BatchSequence] = field(default_factory=list)
    completed: list[BatchSequence] = field(default_factory=list)

    def submit(self, req_id: str, prompt_tokens: int, max_new_tokens: int = 128) -> None:
        self.waiting.append(BatchSequence(req_id=req_id, prompt_tokens=max(1, int(prompt_tokens)), max_new_tokens=max(1, int(max_new_tokens))))

    def step(self) -> dict[str, Any]:
        """Run one iteration-level scheduling step: admit waiting sequences, advance chunked prefill & decode."""
        while self.waiting and len(self.active) < self.max_num_seqs:
            self.active.append(self.waiting.popleft())

        prefill_budget = self.chunked_prefill_tokens
        prefilled_this_step = 0
        decoded_this_step = 0
        next_active: list[BatchSequence] = []

        for seq in self.active:
            if seq.prefilled_tokens < seq.prompt_tokens:
                need = seq.prompt_tokens - seq.prefilled_tokens
                take = min(need, prefill_budget)
                if take > 0:
                    seq.prefilled_tokens += take
                    prefill_budget -= take
                    prefilled_this_step += take
            else:
                seq.generated_tokens += 1
                decoded_this_step += 1

            if seq.prefilled_tokens >= seq.prompt_tokens and seq.generated_tokens >= seq.max_new_tokens:
                seq.finished = True
                self.completed.append(seq)
            else:
                next_active.append(seq)

        self.active = next_active
        return {
            "active_seqs": len(self.active),
            "waiting_seqs": len(self.waiting),
            "completed_seqs": len(self.completed),
            "prefilled_tokens": prefilled_this_step,
            "decoded_tokens": decoded_this_step,
        }


class DistributedKVDirectory:
    """Cluster-wide RDMA KV-Cache directory (Mooncake/NIXL style) for cross-node prefix reuse."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[str, int]] = {}  # prefix_hash -> (node_id, n_tokens)
        self.remote_hits = 0

    def register(self, prefix_hash: int, node_id: str, n_tokens: int) -> None:
        self._entries[int(prefix_hash)] = (str(node_id), int(n_tokens))

    def locate(self, prefix_hash: int) -> tuple[str, int] | None:
        hit = self._entries.get(int(prefix_hash))
        if hit is not None:
            self.remote_hits += 1
        return hit


def plan_4d_elastic_cluster(
    *,
    total_gpus: int = 32,
    per_gpu_vram_gb: float = 141.0,
    context_len: int = 262144,
    params_b: float = 405.0,
    prefill_queue_depth: int = 12,
    decode_active_streams: int = 64,
    is_moe: bool = True,
) -> dict[str, Any]:
    """4D Parallelism (TP x PP x CP x DP + EP) with Ring-Attention Context Parallelism & Elastic P/D Split."""
    g = max(1, int(total_gpus))
    # Context Parallelism (CP) scales KV-cache across GPUs for 128K–1M+ ultra-long contexts
    cp = 1
    if context_len >= 131072 and g >= 8:
        cp = 4 if context_len >= 262144 else 2
    tp = min(8, max(1, g // cp))
    remaining = max(1, g // (tp * cp))
    pp = 2 if (params_b * 0.6 > tp * per_gpu_vram_gb * 0.85 and remaining >= 2) else 1
    dp = max(1, g // (tp * cp * pp))
    ep = (tp * dp) if is_moe else 1

    # Elastic Prefill:Decode GPU ratio based on live TTFT vs ITL queue pressure
    prefill_pressure = max(1, int(prefill_queue_depth)) * max(1, context_len // 4096)
    decode_pressure = max(1, int(decode_active_streams))
    p_frac = min(0.75, max(0.20, prefill_pressure / (prefill_pressure + decode_pressure)))
    prefill_gpus = max(1, min(g - 1, int(round(g * p_frac)))) if g >= 2 else 1
    decode_gpus = max(1, g - prefill_gpus) if g >= 2 else 1

    return {
        "parallelism_4d": {"tp": tp, "pp": pp, "cp_ring_attn": cp, "dp": dp, "ep": ep},
        "elastic_pd_split": {"prefill_gpus": prefill_gpus, "decode_gpus": decode_gpus},
        "effective_kv_capacity_per_gpu_ctx": context_len // cp,
        "rdma_kv_sharing": True,
    }
