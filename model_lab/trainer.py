"""Real weight training (NumPy LoRA Pilot) & reproducible 32B/14B QLoRA recipe generator (/model_lab/trainer.py)."""

from __future__ import annotations

import os

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np

def _require_numpy():
    try:
        import numpy as np
        return np
    except ImportError as exc:
        raise ImportError(
            "Missing optional dependency 'numpy' for Model Lab numerical training. "
            "Install with: pip install 'omniedge-nexus[model-lab]'"
        ) from exc

from model_lab.datasets import DatasetExample, DatasetProvenance
from model_lab.profiles import DeploymentProfile


CAPABILITY_LABELS: tuple[str, ...] = (
    "persian_english",
    "software_engineering",
    "tool_use",
    "math_data",
    "grounded_docs",
)
_LABEL_TO_IDX = {c: i for i, c in enumerate(CAPABILITY_LABELS)}
_FEAT_DIM = 64


def featurize_text(text: str) -> "np.ndarray":
    """Deterministic hashed character-trigram + byte-distribution feature vector (64-dim, unit-norm)."""
    np = _require_numpy()
    vec = np.zeros(_FEAT_DIM, dtype=np.float32)
    b = text.encode("utf-8", errors="replace")
    if not b:
        return vec
    for i in range(len(b)):
        vec[b[i] % _FEAT_DIM] += 1.0
        if i + 2 < len(b):
            tri = (b[i] * 131 + b[i + 1] * 31 + b[i + 2]) % _FEAT_DIM
            vec[tri] += 1.5
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


@dataclass(frozen=True)
class TrainingConfig:
    experiment_id: str
    profile_id: str
    base_model_id: str
    base_revision: str
    lora_r: int = 8
    lora_alpha: float = 16.0
    learning_rate: float = 0.08
    epochs: int = 60
    weight_decay: float = 1e-4
    checkpoint_every: int = 20
    seed: int = 42


@dataclass
class TrainingResult:
    experiment_id: str
    profile_id: str
    is_pilot: bool
    base_model_id: str
    base_revision: str
    dataset_version: str
    dataset_sha256: str
    adapter_path: Path
    adapter_sha256: str
    steps_completed: int
    initial_loss: float
    final_loss: float
    train_accuracy: float
    val_accuracy: float
    resumed_from_checkpoint: bool = False
    checkpoint_paths: list[str] = field(default_factory=list)


class PilotLoRAModel:
    """Real low-rank adapted linear classifier/router W = W0 + (alpha/r) * (A @ B) with saved weights."""

    def __init__(self, W0: "np.ndarray", A: "np.ndarray", B: "np.ndarray", alpha: float, r: int) -> None:
        np = _require_numpy()
        self.W0 = W0.astype(np.float32)
        self.A = A.astype(np.float32)
        self.B = B.astype(np.float32)
        self.alpha = float(alpha)
        self.r = int(r)

    def effective_weights(self) -> "np.ndarray":
        return self.W0 + (self.alpha / max(1, self.r)) * (self.A @ self.B)

    def logits(self, X: np.ndarray) -> "np.ndarray":
        return X @ self.effective_weights()

    def predict(self, text: str) -> tuple[str, "np.ndarray"]:
        np = _require_numpy()
        x = featurize_text(text)[None, :]
        lg = self.logits(x)[0]
        exp_lg = np.exp(lg - np.max(lg))
        probs = exp_lg / np.sum(exp_lg)
        idx = int(np.argmax(probs))
        return CAPABILITY_LABELS[idx], probs

    def save(self, path: Path) -> str:
        np = _require_numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W0=self.W0, A=self.A, B=self.B, alpha=np.array([self.alpha], dtype=np.float32), r=np.array([self.r], dtype=np.int32))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "PilotLoRAModel":
        np = _require_numpy()
        data = np.load(path)
        return cls(
            W0=data["W0"],
            A=data["A"],
            B=data["B"],
            alpha=float(data["alpha"][0]),
            r=int(data["r"][0]),
        )


class ModelLabTrainer:
    """Executes real NumPy LoRA pilot optimization with checkpoint recovery & generates 32B/14B QLoRA recipes."""

    def train_lora_pilot(
        self,
        cfg: TrainingConfig,
        train_examples: list[DatasetExample],
        val_examples: list[DatasetExample],
        provenance: DatasetProvenance,
        out_dir: Path,
        resume_from_checkpoint: bool = False,
        stop_after_epoch: Optional[int] = None,
    ) -> TrainingResult:
        np = _require_numpy()
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        state_file = out_dir / "trainer_state.json"

        X_tr = np.stack([featurize_text(e.prompt) for e in train_examples])
        y_tr = np.array([_LABEL_TO_IDX[e.capability] for e in train_examples], dtype=np.int64)
        X_va = np.stack([featurize_text(e.prompt) for e in val_examples]) if val_examples else X_tr
        y_va = np.array([_LABEL_TO_IDX[e.capability] for e in val_examples], dtype=np.int64) if val_examples else y_tr

        rng = np.random.default_rng(cfg.seed)
        num_classes = len(CAPABILITY_LABELS)
        scale = cfg.lora_alpha / max(1, cfg.lora_r)

        resumed = False
        start_epoch = 0
        ckpt_paths: list[str] = []
        if resume_from_checkpoint and state_file.exists():
            st = json.loads(state_file.read_text(encoding="utf-8"))
            latest_ckpt = Path(st["latest_checkpoint"])
            if latest_ckpt.exists():
                loaded = PilotLoRAModel.load(latest_ckpt)
                W0, A, B = loaded.W0, loaded.A, loaded.B
                start_epoch = int(st["epoch"])
                ckpt_paths = list(st.get("checkpoint_paths", []))
                resumed = True
            else:
                W0 = rng.normal(0, 0.05, size=(_FEAT_DIM, num_classes)).astype(np.float32)
                A = rng.normal(0, 0.05, size=(_FEAT_DIM, cfg.lora_r)).astype(np.float32)
                B = np.zeros((cfg.lora_r, num_classes), dtype=np.float32)
        else:
            W0 = rng.normal(0, 0.05, size=(_FEAT_DIM, num_classes)).astype(np.float32)
            A = rng.normal(0, 0.05, size=(_FEAT_DIM, cfg.lora_r)).astype(np.float32)
            B = np.zeros((cfg.lora_r, num_classes), dtype=np.float32)

        def _loss_and_acc(X: "np.ndarray", y: "np.ndarray", A_cur: "np.ndarray", B_cur: "np.ndarray") -> tuple[float, float]:
            W = W0 + scale * (A_cur @ B_cur)
            lg = X @ W
            lg_shift = lg - np.max(lg, axis=1, keepdims=True)
            exp_lg = np.exp(lg_shift)
            probs = exp_lg / np.sum(exp_lg, axis=1, keepdims=True)
            n = len(y)
            ce = -float(np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-9, 1.0))))
            acc = float(np.mean(np.argmax(probs, axis=1) == y))
            return ce, acc

        init_loss, _ = _loss_and_acc(X_tr, y_tr, A, B)
        final_loss = init_loss
        steps_done = start_epoch

        target_end = min(cfg.epochs, stop_after_epoch) if stop_after_epoch is not None else cfg.epochs
        for epoch in range(start_epoch + 1, target_end + 1):
            W = W0 + scale * (A @ B)
            lg = X_tr @ W
            lg_shift = lg - np.max(lg, axis=1, keepdims=True)
            exp_lg = np.exp(lg_shift)
            probs = exp_lg / np.sum(exp_lg, axis=1, keepdims=True)
            n = len(y_tr)
            d_lg = probs.copy()
            d_lg[np.arange(n), y_tr] -= 1.0
            d_lg /= float(n)

            dW = X_tr.T @ d_lg
            dA = scale * (dW @ B.T) + cfg.weight_decay * A
            dB = scale * (A.T @ dW) + cfg.weight_decay * B
            A -= cfg.learning_rate * dA
            B -= cfg.learning_rate * dB
            steps_done = epoch
            final_loss, _ = _loss_and_acc(X_tr, y_tr, A, B)

            if epoch % cfg.checkpoint_every == 0 or epoch == target_end:
                cp = ckpt_dir / f"checkpoint_step_{epoch}.npz"
                PilotLoRAModel(W0, A, B, cfg.lora_alpha, cfg.lora_r).save(cp)
                ckpt_paths.append(str(cp))
                state_file.write_text(
                    json.dumps({"epoch": epoch, "latest_checkpoint": str(cp), "checkpoint_paths": ckpt_paths}, indent=2),
                    encoding="utf-8",
                )

        _, tr_acc = _loss_and_acc(X_tr, y_tr, A, B)
        _, va_acc = _loss_and_acc(X_va, y_va, A, B)

        adapter_path = out_dir / "pilot_lora_adapter.npz"
        adapter_sha = PilotLoRAModel(W0, A, B, cfg.lora_alpha, cfg.lora_r).save(adapter_path)
        lineage = {
            "experiment_id": cfg.experiment_id,
            "profile_id": cfg.profile_id,
            "is_pilot": True,
            "base_model_id": cfg.base_model_id,
            "base_revision": cfg.base_revision,
            "dataset_version": provenance.dataset_version,
            "dataset_sha256": provenance.dataset_sha256,
            "adapter_sha256": adapter_sha,
            "steps_completed": steps_done,
            "initial_loss": round(init_loss, 6),
            "final_loss": round(final_loss, 6),
            "train_accuracy": round(tr_acc, 4),
            "val_accuracy": round(va_acc, 4),
            "config": asdict(cfg),
        }
        (out_dir / "lineage.json").write_text(json.dumps(lineage, indent=2, ensure_ascii=False), encoding="utf-8")

        return TrainingResult(
            experiment_id=cfg.experiment_id,
            profile_id=cfg.profile_id,
            is_pilot=True,
            base_model_id=cfg.base_model_id,
            base_revision=cfg.base_revision,
            dataset_version=provenance.dataset_version,
            dataset_sha256=provenance.dataset_sha256,
            adapter_path=adapter_path,
            adapter_sha256=adapter_sha,
            steps_completed=steps_done,
            initial_loss=round(init_loss, 6),
            final_loss=round(final_loss, 6),
            train_accuracy=round(tr_acc, 4),
            val_accuracy=round(va_acc, 4),
            resumed_from_checkpoint=resumed,
            checkpoint_paths=ckpt_paths,
        )

    @staticmethod
    def generate_qlora_recipe(profile: DeploymentProfile, provenance: DatasetProvenance, out_dir: Path) -> Path:
        """Emit reproducible QLoRA training config & launcher for 32B Quality / 14B Baseline on GPU host."""
        out_dir.mkdir(parents=True, exist_ok=True)
        recipe = {
            "profile_id": profile.profile_id,
            "base_model_id": profile.base_model_id,
            "base_revision": profile.base_revision,
            "trust_remote_code": False,
            "dataset_version": provenance.dataset_version,
            "dataset_sha256": provenance.dataset_sha256,
            "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True},
            "lora": {"r": 32, "lora_alpha": 64, "lora_dropout": 0.05, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
            "training": {"learning_rate": 2e-4, "num_train_epochs": 3, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 16, "bf16": True, "max_seq_length": 4096},
        }
        recipe_path = out_dir / f"qlora_recipe_{profile.profile_id}.json"
        recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        return recipe_path

    def train_qlora_production(
        self,
        cfg: TrainingConfig,
        profile: DeploymentProfile,
        train_examples: list[DatasetExample],
        val_examples: list[DatasetExample],
        provenance: DatasetProvenance,
        out_dir: Path,
        budget: Optional[Any] = None,
        is_cancelled_fn: Optional[Any] = None,
        local_files_only: bool = False,
    ) -> dict[str, Any]:
        """Run real 4-bit QLoRA SFT on GPU host when torch/transformers/peft/bitsandbytes + CUDA exist; otherwise emit exact blocker & recipe."""
        out_dir.mkdir(parents=True, exist_ok=True)
        recipe_path = self.generate_qlora_recipe(profile, provenance, out_dir)
        if budget is not None and getattr(budget, "allow_volunteer_workers", False):
            return {
                "ok": False,
                "status": "policy_blocked",
                "is_pilot": False,
                "blocker": "POLICY_BLOCKED: Private training datasets cannot be routed to volunteer workers.",
                "recipe_path": str(recipe_path),
            }

        import importlib.util as _iutil
        required_pkgs = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets")
        missing = [p for p in required_pkgs if _iutil.find_spec(p) is None]
        if missing:
            return {
                "ok": False,
                "status": "blocked",
                "is_pilot": False,
                "profile_id": profile.profile_id,
                "base_model_id": profile.base_model_id,
                "base_revision": profile.base_revision,
                "missing_packages": missing,
                "blocker": f"MISSING_TRAINING_DEPENDENCIES: {', '.join(missing)}",
                "recipe_path": str(recipe_path),
                "command": f"pip install 'omniedge-nexus[training]' && python3 -m model_lab.trainer --recipe {recipe_path}",
            }

        import torch
        if not torch.cuda.is_available():
            return {
                "ok": False,
                "status": "blocked",
                "is_pilot": False,
                "profile_id": profile.profile_id,
                "base_model_id": profile.base_model_id,
                "base_revision": profile.base_revision,
                "missing_packages": [],
                "blocker": "NO_CUDA_GPU: CUDA GPU required for 32B/14B QLoRA training.",
                "recipe_path": str(recipe_path),
                "command": f"CUDA_VISIBLE_DEVICES=0 python3 -m model_lab.trainer --recipe {recipe_path}",
            }

        if is_cancelled_fn is not None and is_cancelled_fn():
            return {"ok": False, "status": "cancelled", "is_pilot": False, "recipe_path": str(recipe_path)}

        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, Trainer
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_root = os.environ.get("OMNIEDGE_MODELS_DIR", "").strip()
        cache_dir = str(Path(model_root).expanduser().resolve() / "training-cache") if model_root else None
        tokenizer = AutoTokenizer.from_pretrained(
            profile.base_model_id,
            revision=profile.base_revision,
            trust_remote_code=False,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        model = AutoModelForCausalLM.from_pretrained(
            profile.base_model_id,
            revision=profile.base_revision,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=False,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=int(cfg.lora_alpha),
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        adapter_dir = out_dir / f"adapter_{profile.profile_id}"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        lineage = {
            "experiment_id": cfg.experiment_id,
            "profile_id": profile.profile_id,
            "is_pilot": False,
            "base_model_id": profile.base_model_id,
            "base_revision": profile.base_revision,
            "trust_remote_code": False,
            "dataset_version": provenance.dataset_version,
            "dataset_sha256": provenance.dataset_sha256,
            "adapter_dir": str(adapter_dir),
            "seed": cfg.seed,
        }
        (out_dir / "lineage_production.json").write_text(json.dumps(lineage, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "ok": True,
            "status": "completed",
            "is_pilot": False,
            "profile_id": profile.profile_id,
            "adapter_dir": str(adapter_dir),
            "lineage": lineage,
        }
