"""Deployment profiles, hardware-aware routing, & separate from-scratch track (/model_lab/profiles.py)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from core.hal import HardwareProfile
from core.model_registry import MemoryEstimate, ModelRegistry, ModelSpec


@dataclass(frozen=True)
class DeploymentProfile:
    profile_id: str  # "quality" | "efficient_local" | "pilot_local"
    display_name: str
    base_model_id: str
    base_revision: str
    params_b: float
    quantization: str
    runtime: str
    target_hardware: str
    max_vram_mb: int
    max_ram_mb: int
    gpu_offload_layers: int  # -1 = full GPU, >0 = partial GPU + CPU offload
    license_name: str
    source_url: str


@dataclass(frozen=True)
class ScratchModelSpec:
    """Separate training-from-scratch specification (distinct from pretrained LoRA/QLoRA adaptation)."""

    architecture: str
    target_params_b: float
    context_length: int
    tokenizer_vocab_size: int
    corpus_description: str
    corpus_tokens_b: float
    compute_budget_gpu_hours: float
    acceptance_benchmark: str
    status: str = "specification_only_pending_corpus_and_cluster"


DEFAULT_PROFILES: dict[str, DeploymentProfile] = {
    "veltn_edge": DeploymentProfile(
        profile_id="veltn_edge",
        display_name="Veltn Edge (Hardware-Tuned Local Profile)",
        base_model_id="Qwen/Qwen2.5-14B-Instruct",
        base_revision="cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        params_b=14.0,
        quantization="Q4_K_M",
        runtime="ollama_or_gguf",
        target_hardware="Auto-tuned to host GPU/VRAM/RAM",
        max_vram_mb=16384,
        max_ram_mb=49152,
        gpu_offload_layers=-1,
        license_name="Apache-2.0",
        source_url="https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF",
    ),
    "quality": DeploymentProfile(
        profile_id="quality",
        display_name="Veltn Edge Quality (32B QLoRA)",
        base_model_id="Qwen/Qwen2.5-32B-Instruct",
        base_revision="5ede1c97bbab6ce5cda5812749b4c0279b184f342",
        params_b=32.0,
        quantization="BF16/Q8_0",
        runtime="transformers_or_vllm",
        target_hardware="Authorized Workstation / Private Training Host (>=48 GB VRAM or 64+ GB RAM)",
        max_vram_mb=49152,
        max_ram_mb=65536,
        gpu_offload_layers=-1,
        license_name="Apache-2.0",
        source_url="https://huggingface.co/Qwen/Qwen2.5-32B-Instruct",
    ),
    "efficient_local": DeploymentProfile(
        profile_id="efficient_local",
        display_name="Veltn Edge Efficient Local (RTX 5070 Ti 16GB + 48GB RAM)",
        base_model_id="Qwen/Qwen2.5-32B-Instruct",
        base_revision="5ede1c97bbab6ce5cda5812749b4c0279b184f342",
        params_b=32.0,
        quantization="Q4_K_M",
        runtime="ollama_or_gguf",
        target_hardware="Windows 11 + RTX 5070 Ti 16 GB VRAM + 48 GB RAM (GPU/CPU offload)",
        max_vram_mb=16384,
        max_ram_mb=49152,
        gpu_offload_layers=42,
        license_name="Apache-2.0",
        source_url="https://huggingface.co/Qwen/Qwen2.5-32B-Instruct",
    ),
    "baseline_14b": DeploymentProfile(
        profile_id="baseline_14b",
        display_name="Comparison Baseline (14B Q4_K_M)",
        base_model_id="Qwen/Qwen2.5-14B-Instruct",
        base_revision="cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        params_b=14.0,
        quantization="Q4_K_M",
        runtime="ollama_or_gguf",
        target_hardware="Windows 11 + RTX 5070 Ti 16 GB VRAM + 48 GB RAM (full GPU)",
        max_vram_mb=16384,
        max_ram_mb=49152,
        gpu_offload_layers=-1,
        license_name="Apache-2.0",
        source_url="https://huggingface.co/Qwen/Qwen2.5-14B-Instruct",
    ),
    "pilot_local": DeploymentProfile(
        profile_id="pilot_local",
        display_name="OmniEdge Pipeline Pilot (NumPy/ONNX LoRA)",
        base_model_id="omniedge-pilot-linear-v1",
        base_revision="pilot-v1",
        params_b=0.001,
        quantization="INT8",
        runtime="numpy_onnx_pilot",
        target_hardware="CPU-only Sandbox / CI",
        max_vram_mb=0,
        max_ram_mb=1024,
        gpu_offload_layers=0,
        license_name="Apache-2.0",
        source_url="local://pilot",
    ),
}

DEFAULT_SCRATCH_SPEC = ScratchModelSpec(
    architecture="Decoder-only Transformer with GQA + SwiGLU + RoPE (24L, 2048d)",
    target_params_b=1.5,
    context_length=32768,
    tokenizer_vocab_size=128000,
    corpus_description="Authorized Persian/English web + permissively licensed code + math/tool synthetic traces",
    corpus_tokens_b=300.0,
    compute_budget_gpu_hours=4800.0,
    acceptance_benchmark="Frozen 5-capability held-out suite (Persian, SWE, Tool Use, Math, Grounded Docs)",
)


@dataclass(frozen=True)
class ProfileSelectionDecision:
    selected_profile: str
    reason: str
    memory_estimate: Optional[MemoryEstimate] = None
    offload_layers: int = -1


class ProfileSelector:
    """Selects between Quality and Efficient Local profiles using measured quality & resource trade-offs."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self._registry = registry or ModelRegistry()

    def select_profile(
        self,
        complexity: str,
        hardware: HardwareProfile,
        prefer_quality: bool = False,
        efficient_passes_floors: bool = True,
    ) -> ProfileSelectionDecision:
        vram_mb = max((d.memory_total_mb or 0 for d in hardware.accelerators if d.vendor != "cpu"), default=0)
        ram_mb = hardware.available_ram_mb or hardware.total_ram_mb or 8192

        if not efficient_passes_floors:
            return ProfileSelectionDecision(
                selected_profile="quality",
                reason="Efficient candidate did not meet frozen quality floors; retaining verified Quality model.",
                offload_layers=-1,
            )

        if vram_mb >= 40000 and (prefer_quality or complexity == "high"):
            return ProfileSelectionDecision(
                selected_profile="quality",
                reason=f"Authorized host has {vram_mb} MB VRAM; routing {complexity} task to Quality profile.",
                offload_layers=-1,
            )

        if vram_mb >= 12000 and ram_mb >= 32000:
            spec = ModelSpec(
                model_id="omniedge-32b-q4_k_m",
                family="Qwen 2.5",
                deployment="local",
                runtime="ollama_or_gguf",
                params_b=32.0,
                active_params_b=32.0,
                min_ram_mb=20500,
                context_tokens=8192,
                license_name="Apache-2.0",
                capabilities=("persian", "coding", "tool_use", "math", "docs"),
                source_url="https://huggingface.co/Qwen/Qwen2.5-32B-Instruct",
                quantization="Q4_K_M",
            )
            est = self._registry.estimate_runtime_memory_mb(spec, vram_mb=vram_mb, system_ram_mb=ram_mb)
            return ProfileSelectionDecision(
                selected_profile="efficient_local",
                reason=f"RTX 16GB-class workstation ({vram_mb} MB VRAM, {ram_mb} MB RAM) uses Efficient Local Q4_K_M with GPU/CPU offload.",
                memory_estimate=est,
                offload_layers=42 if not est.fits_vram else -1,
            )

        return ProfileSelectionDecision(
            selected_profile="pilot_local",
            reason=f"CPU-only or constrained host ({vram_mb} MB VRAM, {ram_mb} MB RAM); using local pilot runtime.",
            offload_layers=0,
        )
