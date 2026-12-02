"""Authoritative model catalog, memory estimator, and HAL-aware selector (/core/model_registry.py)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from core.hal import HardwareProfile


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    family: str
    deployment: str  # "cloud" | "local"
    runtime: str  # "gemini_api" | "ollama_or_gguf" | "bitnet_cpp"
    params_b: float
    active_params_b: float
    min_ram_mb: int
    context_tokens: int
    license_name: str
    capabilities: tuple[str, ...]
    source_url: str
    quantization: str = "Q4_K_M"


@dataclass(frozen=True)
class MemoryEstimate:
    weights_mb: int
    kv_cache_mb: int
    runtime_overhead_mb: int
    total_required_mb: int
    fits_vram: bool
    fits_system_ram: bool
    explanation: str


@dataclass
class RuntimeSettings:
    gpu_layers: int = -1  # -1 = auto/full GPU offload
    context_length: int = 8192
    num_threads: int = 8
    concurrency: int = 2
    keep_alive: str = "10m"


VERIFIED_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="gemini-2.5-pro",
        family="Gemini 2.5",
        deployment="cloud",
        runtime="gemini_api",
        params_b=0.0,
        active_params_b=0.0,
        min_ram_mb=0,
        context_tokens=1000000,
        license_name="Commercial API",
        capabilities=("reasoning", "coding", "multimodal", "multilingual", "streaming"),
        source_url="https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/google-models",
        quantization="cloud",
    ),
    ModelSpec(
        model_id="gemini-2.5-flash",
        family="Gemini 2.5",
        deployment="cloud",
        runtime="gemini_api",
        params_b=0.0,
        active_params_b=0.0,
        min_ram_mb=0,
        context_tokens=1000000,
        license_name="Commercial API",
        capabilities=("fast", "reasoning", "audio", "video", "image", "multilingual", "streaming"),
        source_url="https://aistudio.google.com/docs/models",
        quantization="cloud",
    ),
    # 14B & 32B Target Workstation Profiles (RTX 5070 Ti 16GB VRAM + 48GB RAM)
    ModelSpec(
        model_id="qwen2.5:14b-instruct-q4_K_M",
        family="Qwen 2.5",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=14.0,
        active_params_b=14.0,
        min_ram_mb=9500,
        context_tokens=32768,
        license_name="Apache-2.0",
        capabilities=("reasoning", "coding", "multilingual", "persian", "streaming"),
        source_url="https://ollama.com/library/qwen2.5",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="qwen2.5-coder:14b",
        family="Qwen2.5-Coder",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=14.0,
        active_params_b=14.0,
        min_ram_mb=9500,
        context_tokens=32768,
        license_name="Apache-2.0",
        capabilities=("coding", "refactoring", "multilingual", "streaming"),
        source_url="https://ollama.com/library/qwen2.5-coder:14b",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="qwen2.5:32b-instruct-q4_K_M",
        family="Qwen 2.5",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=32.0,
        active_params_b=32.0,
        min_ram_mb=20500,
        context_tokens=32768,
        license_name="Apache-2.0",
        capabilities=("reasoning", "coding", "multilingual", "persian", "streaming", "cpu_offload"),
        source_url="https://ollama.com/library/qwen2.5",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="gemma3:4b",
        family="Gemma 3",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=4.0,
        active_params_b=4.0,
        min_ram_mb=3500,
        context_tokens=131072,
        license_name="Gemma Terms",
        capabilities=("multilingual", "persian", "multimodal", "image", "streaming"),
        source_url="https://ai.google.dev/gemma/docs/core/model_card_3",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="qwen2.5-coder:7b",
        family="Qwen2.5-Coder",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=7.0,
        active_params_b=7.0,
        min_ram_mb=5500,
        context_tokens=131072,
        license_name="Apache-2.0",
        capabilities=("coding", "refactoring", "multilingual", "streaming"),
        source_url="https://ollama.com/library/qwen2.5-coder:7b",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="deepseek-r1:7b",
        family="DeepSeek-R1-Distill",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=7.0,
        active_params_b=7.0,
        min_ram_mb=5500,
        context_tokens=131072,
        license_name="MIT",
        capabilities=("reasoning", "math", "coding", "streaming"),
        source_url="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="microsoft/Phi-4-mini-instruct",
        family="Phi-4",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=3.8,
        active_params_b=3.8,
        min_ram_mb=3200,
        context_tokens=131072,
        license_name="MIT",
        capabilities=("reasoning", "math", "compact", "streaming"),
        source_url="https://huggingface.co/microsoft/Phi-4-mini-instruct",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="meta-llama/Llama-3.2-3B-Instruct",
        family="Llama 3.2",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=3.0,
        active_params_b=3.0,
        min_ram_mb=2600,
        context_tokens=131072,
        license_name="Llama 3.2 Community",
        capabilities=("multilingual", "tool_use", "dialogue", "streaming"),
        source_url="https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="HuggingFaceTB/SmolLM3-3B",
        family="SmolLM3",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=3.0,
        active_params_b=3.0,
        min_ram_mb=2400,
        context_tokens=65536,
        license_name="Apache-2.0",
        capabilities=("reasoning", "multilingual", "long_context", "streaming"),
        source_url="https://huggingface.co/HuggingFaceTB/SmolLM3-3B",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="deepseek-r1:1.5b",
        family="DeepSeek-R1-Distill",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=1.5,
        active_params_b=1.5,
        min_ram_mb=1500,
        context_tokens=131072,
        license_name="MIT",
        capabilities=("reasoning", "math", "compact", "streaming"),
        source_url="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="qwen2.5-coder:1.5b",
        family="Qwen2.5-Coder",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=1.5,
        active_params_b=1.5,
        min_ram_mb=1500,
        context_tokens=32768,
        license_name="Apache-2.0",
        capabilities=("coding", "fast", "compact", "streaming"),
        source_url="https://ollama.com/library/qwen2.5-coder:7b",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="gemma3:1b",
        family="Gemma 3",
        deployment="local",
        runtime="ollama_or_gguf",
        params_b=1.0,
        active_params_b=1.0,
        min_ram_mb=1200,
        context_tokens=131072,
        license_name="Gemma Terms",
        capabilities=("multilingual", "persian", "compact", "streaming"),
        source_url="https://huggingface.co/google/gemma-3-1b-it",
        quantization="Q4_K_M",
    ),
    ModelSpec(
        model_id="microsoft/bitnet-b1.58-2B-4T",
        family="BitNet b1.58",
        deployment="local",
        runtime="bitnet_cpp",
        params_b=2.0,
        active_params_b=2.0,
        min_ram_mb=512,
        context_tokens=4096,
        license_name="MIT",
        capabilities=("ultra_low_energy", "cpu_native", "reasoning"),
        source_url="https://huggingface.co/microsoft/bitnet-b1.58-2B-4T",
        quantization="1.58-bit",
    ),
)




@dataclass
class RegisteredModel:
    """Unified model entry across catalog, user-imported, and Model Lab sources."""

    model_id: str
    source: str  # "catalog" | "user_import" | "model_lab"
    base_model_id: str
    base_revision: str
    artifact_digest: str
    artifact_format: str  # "gguf" | "safetensors" | "lora_adapter" | "ollama" | "cloud"
    quantization: str
    runtime_compatibility: tuple[str, ...]
    capabilities: tuple[str, ...]
    params_b: float
    min_ram_mb: int
    context_tokens: int = 8192
    artifact_path: str = ""
    adapter_path: str = ""
    endpoint_url: str = ""
    is_pilot: bool = False
    verified: bool = True
    supports_cpu_offload: bool = True
    offload_layers: int = 0
    last_probe_ok: Optional[bool] = None
    last_probe_detail: str = ""
    last_probe_at: Optional[float] = None


class ModelRegistry:
    """Single authoritative configuration & capability registry for cloud and local models."""

    def __init__(self, models: tuple[ModelSpec, ...] = VERIFIED_MODELS) -> None:
        self._models = {m.model_id: m for m in models}
        self._active_cloud_id = "gemini-2.5-flash"
        self._active_local_id = "gemma3:4b"
        self.runtime_settings = RuntimeSettings()
        self._capability_models: dict[str, str] = {
            "general": self._active_local_id,
            "coding": "qwen2.5-coder:14b" if "qwen2.5-coder:14b" in self._models else self._active_local_id,
            "math": "qwen2.5:14b-instruct-q4_K_M" if "qwen2.5:14b-instruct-q4_K_M" in self._models else self._active_local_id,
        }

    def set_capability_model(self, capability: str, model_id: str) -> ModelSpec:
        spec = self.get(model_id)
        if spec is None:
            raise KeyError(f"Unknown model_id '{model_id}'.")
        self._capability_models[capability] = model_id
        return spec

    def get_model_for_capability(self, capability: str = "general") -> str:
        return self._capability_models.get(capability, self._active_local_id)

    def capability_map(self) -> dict[str, str]:
        return dict(self._capability_models)

    def list_all(self) -> list[ModelSpec]:
        return list(self._models.values())

    def get(self, model_id: str) -> Optional[ModelSpec]:
        return self._models.get(model_id)

    def compatible_local_models(self, hardware: HardwareProfile, capability: Optional[str] = None) -> list[ModelSpec]:
        avail = hardware.available_ram_mb if hardware.available_ram_mb > 0 else 2048
        matches = [
            m
            for m in self._models.values()
            if m.deployment == "local"
            and m.min_ram_mb <= avail
            and (capability is None or capability in m.capabilities)
        ]
        matches.sort(key=lambda m: m.min_ram_mb, reverse=True)
        return matches

    @staticmethod
    def estimate_runtime_memory_mb(
        spec: ModelSpec,
        context_tokens: int = 8192,
        concurrency: int = 1,
        vram_mb: int = 0,
        system_ram_mb: int = 4096,
    ) -> MemoryEstimate:
        if spec.deployment == "cloud":
            return MemoryEstimate(0, 0, 0, 0, True, True, "Cloud API model uses zero local VRAM/RAM.")
        bpp = 0.25 if spec.quantization == "1.58-bit" else 0.62  # ~5 bits effective w/ scales for Q4_K_M
        weights_mb = max(256, int(spec.params_b * 1000 * bpp))
        kv_per_k = max(8, int(spec.params_b * 4))
        kv_cache_mb = int((context_tokens / 1024) * kv_per_k * max(1, concurrency))
        overhead_mb = 512
        total_mb = weights_mb + kv_cache_mb + overhead_mb
        fits_vram = vram_mb >= total_mb
        fits_ram = system_ram_mb >= total_mb
        if fits_vram:
            expl = f"Fits fully in VRAM ({total_mb} MB <= {vram_mb} MB)."
        elif fits_ram:
            expl = f"Requires CPU/RAM offload ({total_mb} MB > {vram_mb} MB VRAM, fits in {system_ram_mb} MB RAM)."
        else:
            expl = f"Insufficient memory ({total_mb} MB required > {system_ram_mb} MB RAM)."
        return MemoryEstimate(weights_mb, kv_cache_mb, overhead_mb, total_mb, fits_vram, fits_ram, expl)

    def select_active(self, model_id: str) -> ModelSpec:
        if model_id not in self._models:
            raise KeyError(f"Unknown model_id: {model_id}")
        spec = self._models[model_id]
        if spec.deployment == "cloud":
            self._active_cloud_id = model_id
        else:
            self._active_local_id = model_id
        return spec

    @property
    def active_cloud_id(self) -> str:
        return self._active_cloud_id

    @property
    def active_local_id(self) -> str:
        return self._active_local_id

    def _ensure_registered_store(self) -> dict[str, RegisteredModel]:
        if not hasattr(self, "_registered"):
            self._registered: dict[str, RegisteredModel] = {}
            for spec in self._models.values():
                self._registered[spec.model_id] = RegisteredModel(
                    model_id=spec.model_id,
                    source="catalog",
                    base_model_id=spec.model_id,
                    base_revision="catalog-pinned",
                    artifact_digest="",
                    artifact_format="cloud" if spec.deployment == "cloud" else "gguf",
                    quantization=spec.quantization,
                    runtime_compatibility=(spec.runtime,),
                    capabilities=spec.capabilities,
                    params_b=spec.params_b,
                    min_ram_mb=spec.min_ram_mb,
                    context_tokens=spec.context_tokens,
                    is_pilot=False,
                    verified=True,
                )
        return self._registered

    def list_registered(self, include_unverified: bool = False) -> list[RegisteredModel]:
        store = self._ensure_registered_store()
        items = list(store.values())
        if not include_unverified:
            items = [m for m in items if m.verified and not m.is_pilot]
        return items

    def get_registered(self, model_id: str) -> Optional[RegisteredModel]:
        return self._ensure_registered_store().get(model_id)

    def import_user_model(
        self,
        model_id: str,
        artifact_path: Path,
        base_model_id: str = "",
        base_revision: str = "user-imported",
        artifact_format: str = "gguf",
        quantization: str = "Q4_K_M",
        runtime_compatibility: tuple[str, ...] = ("llama.cpp", "ollama"),
        capabilities: tuple[str, ...] = ("coding", "review", "multilingual"),
        params_b: float = 7.0,
        min_ram_mb: int = 5500,
        context_tokens: int = 8192,
        endpoint_url: str = "",
    ) -> RegisteredModel:
        import hashlib
        ap = Path(artifact_path)
        if not ap.exists():
            raise FileNotFoundError(f"Imported model artifact not found: {ap}")
        if ap.suffix == ".npz":
            raise ValueError("PILOT_OR_UNVERIFIED_REJECTED: .npz classifier artifacts cannot be imported as LLM models.")
        digest = hashlib.sha256(ap.read_bytes()).hexdigest()
        reg = RegisteredModel(
            model_id=model_id,
            source="user_import",
            base_model_id=base_model_id or model_id,
            base_revision=base_revision,
            artifact_digest=digest,
            artifact_format=artifact_format,
            quantization=quantization,
            runtime_compatibility=runtime_compatibility,
            capabilities=capabilities,
            params_b=params_b,
            min_ram_mb=min_ram_mb,
            context_tokens=context_tokens,
            artifact_path=str(ap),
            endpoint_url=endpoint_url,
            is_pilot=False,
            verified=True,
        )
        self._ensure_registered_store()[model_id] = reg
        return reg

    def register_model_lab_export(
        self,
        model_id: str,
        base_model_id: str,
        base_revision: str,
        artifact_digest: str,
        artifact_path: Path,
        artifact_format: str = "lora_adapter",
        quantization: str = "Q4_K_M",
        adapter_path: Optional[Path] = None,
        params_b: float = 14.0,
        min_ram_mb: int = 9500,
        context_tokens: int = 8192,
        is_pilot: bool = False,
        verified: bool = True,
        endpoint_url: str = "",
        capabilities: tuple[str, ...] = ("coding", "persian", "tool_use"),
    ) -> RegisteredModel:
        if is_pilot or "pilot" in model_id.lower() or Path(artifact_path).suffix == ".npz":
            raise ValueError("PILOT_OR_UNVERIFIED_REJECTED: pilot classifiers cannot be registered for LLM Work roles.")
        if not verified:
            raise ValueError("PILOT_OR_UNVERIFIED_REJECTED: unverified Model Lab exports cannot be registered for LLM Work roles.")
        reg = RegisteredModel(
            model_id=model_id,
            source="model_lab",
            base_model_id=base_model_id,
            base_revision=base_revision,
            artifact_digest=artifact_digest,
            artifact_format=artifact_format,
            quantization=quantization,
            runtime_compatibility=("llama.cpp", "peft", "ollama"),
            capabilities=capabilities,
            params_b=params_b,
            min_ram_mb=min_ram_mb,
            context_tokens=context_tokens,
            artifact_path=str(artifact_path),
            adapter_path=str(adapter_path) if adapter_path else "",
            endpoint_url=endpoint_url,
            is_pilot=False,
            verified=True,
        )
        self._ensure_registered_store()[model_id] = reg
        return reg

    def record_probe(self, model_id: str, ok: bool, detail: str = "") -> None:
        import time
        reg = self.get_registered(model_id)
        if reg is not None:
            reg.last_probe_ok = ok
            reg.last_probe_detail = detail
            reg.last_probe_at = time.time()

    @staticmethod
    def can_reuse_loaded_base(loaded_models: list[RegisteredModel], candidate: RegisteredModel) -> bool:
        if not candidate.adapter_path:
            return False
        return any(
            m.base_model_id == candidate.base_model_id and m.base_revision == candidate.base_revision
            for m in loaded_models
        )
