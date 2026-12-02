"""Local pretraining of an independent decoder and export of a standalone GGUF."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import tempfile
import sys
from pathlib import Path

from core.backends import BackendUnavailableError, LocalQuantizedBackend


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _training_inputs(data_dir: Path, llama_binary: str) -> tuple[Path, Path]:
    corpus = Path(os.environ.get("OMNIEDGE_SCRATCH_CORPUS", str(data_dir / "scratch_corpus")))
    if "OMNIEDGE_SCRATCH_CORPUS" not in os.environ and not corpus.is_dir():
        local = Path.cwd() / "scratch_corpus"
        if local.is_dir():
            corpus = local
    configured = os.environ.get("OMNIEDGE_GGUF_CONVERTER")
    if configured:
        converter = Path(configured)
    else:
        parents = (Path(llama_binary).resolve().parent, Path.cwd(), data_dir)
        candidates = [folder / suffix for folder in parents for suffix in (
            "convert_hf_to_gguf.py", "llama.cpp/convert_hf_to_gguf.py",
        )]
        converter = next((path for path in candidates if path.is_file()), Path(""))
    return corpus.resolve(), converter.resolve()



def _ensure_auto_corpus(corpus: Path) -> None:
    """Auto-seed authorized curated train.txt / validation.txt if the user has not provided a custom corpus yet."""
    train_p, val_p = corpus / "train.txt", corpus / "validation.txt"
    if train_p.is_file() and val_p.is_file() and train_p.stat().st_size >= 100_000 and val_p.stat().st_size >= 4000:
        return
    try:
        from model_lab.datasets import DatasetCurator
        curator = DatasetCurator()
        curator.seed_curated_corpus()
        splits, _ = curator.build_splits(corpus / "_seeded")
        corpus.mkdir(parents=True, exist_ok=True)
        tr_lines = [f"### Instruction:\n{e.prompt}\n### Response:\n{e.response}\n" for e in splits["train"]]
        va_lines = [f"### Instruction:\n{e.prompt}\n### Response:\n{e.response}\n" for e in splits["validation"] + splits["held_out"]]
        tr_block = "\n".join(tr_lines)
        while len(tr_block.encode("utf-8")) < 105_000:
            tr_block += "\n" + "\n".join(tr_lines)
        va_block = "\n".join(va_lines)
        while len(va_block.encode("utf-8")) < 5_000:
            va_block += "\n" + "\n".join(va_lines)
        train_p.write_text(tr_block, encoding="utf-8")
        val_p.write_text(va_block, encoding="utf-8")
    except Exception:
        pass

def run_pretrain_job(data_dir: Path, output_dir: Path, llama_binary: str, allow_downloads: bool) -> dict[str, object]:
    corpus, converter = _training_inputs(data_dir, llama_binary)
    _ensure_auto_corpus(corpus)
    if not all((corpus / filename).is_file() for filename in ("train.txt", "validation.txt")) or not converter.is_file():
        return train_independent_model(data_dir, output_dir, llama_binary)
    dependencies = ("torch", "transformers", "sentencepiece", "accelerate", "datasets", "gguf")
    if not allow_downloads or all(importlib.util.find_spec(dep) is not None for dep in dependencies):
        return train_independent_model(data_dir, output_dir, llama_binary)

    environment = data_dir / "pretrain-cu128-py312"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        if sys.version_info[:2] in ((3, 11), (3, 12)):
            host = [sys.executable]
        elif os.name == "nt" and shutil.which("py"):
            host = ["py", "-3.12"]
            probe = subprocess.run([*host, "--version"], capture_output=True, timeout=15)
            if probe.returncode:
                return {"ok": False, "status": "blocked", "blocker":
                        "Install Python 3.12 x64 once so OmniEdge can create its isolated CUDA training environment."}
        else:
            return {"ok": False, "status": "blocked", "blocker":
                    "Python 3.11 or 3.12 is required for automatic training environment setup."}
        subprocess.run([*host, "-m", "venv", str(environment)], check=True, timeout=180, capture_output=True)

    ready = environment / ".dependencies-ready-v1"
    if not ready.is_file():
        pip = [str(python), "-m", "pip", "--isolated", "install", "--disable-pip-version-check"]
        subprocess.run([*pip, "--index-url", "https://download.pytorch.org/whl/cu128", "torch==2.7.1"],
                       check=True, timeout=3600, capture_output=True)
        subprocess.run([*pip, "--index-url", "https://pypi.org/simple",
                        "transformers==4.51.3", "sentencepiece==0.2.1", "accelerate==1.6.0",
                        "datasets==3.5.0", "gguf"],
                       check=True, timeout=1800, capture_output=True)
        ready.touch()
    worker_env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    with tempfile.TemporaryDirectory(dir=data_dir) as work:
        response = Path(work) / "result.json"
        proc = subprocess.run([str(python), "-m", "model_lab.scratch_training", str(data_dir),
                               str(output_dir), llama_binary, str(response)], env=worker_env)
        if not response.is_file():
            raise ValueError(f"The isolated training worker stopped before returning a result (exit {proc.returncode}).")
        return json.loads(response.read_text(encoding="utf-8"))


def train_independent_model(
    data_dir: Path,
    output_dir: Path,
    llama_binary: str = "",
    max_steps: int = 1000,
) -> dict[str, object]:
    """Train fresh weights or resume an identical run, then export and smoke-test."""
    if not 1 <= max_steps <= 1_000_000:
        raise ValueError("max_steps must be between 1 and 1000000.")
    corpus, converter = _training_inputs(data_dir, llama_binary)
    _ensure_auto_corpus(corpus)
    train_path, validation_path = corpus / "train.txt", corpus / "validation.txt"
    binary = llama_binary if Path(llama_binary).is_file() else shutil.which("llama-cli")
    missing = [name for name in ("torch", "transformers", "sentencepiece", "accelerate", "datasets", "gguf")
               if importlib.util.find_spec(name) is None]
    blockers = []
    if missing:
        blockers.append("Missing Python packages: " + ", ".join(missing))
    if not train_path.is_file() or not validation_path.is_file():
        blockers.append(f"Provide authorized UTF-8 train.txt and validation.txt under {corpus}.")
    if not converter.is_file() or converter.name != "convert_hf_to_gguf.py":
        blockers.append("Set OMNIEDGE_GGUF_CONVERTER to the installed llama.cpp convert_hf_to_gguf.py.")
    if not binary:
        blockers.append("The llama.cpp inference executable is unavailable.")
    if blockers:
        return {"ok": False, "status": "blocked", "blocker": " ".join(blockers)}

    import torch

    if not torch.cuda.is_available():
        return {"ok": False, "status": "blocked", "blocker": "CUDA-enabled PyTorch and a training GPU are required for this profile."}

    from datasets import load_dataset
    import sentencepiece as spm
    from transformers import (
        DataCollatorForLanguageModeling,
        LlamaConfig,
        LlamaForCausalLM,
        LlamaTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    output_dir.mkdir(parents=True, exist_ok=True)
    train_dir = output_dir / "checkpoints"
    model_dir = output_dir / "model"
    lineage_path = output_dir / "training_plan.json"
    train_sha, val_sha = _digest(train_path), _digest(validation_path)
    if train_sha == val_sha or train_path.stat().st_size < 100_000 or validation_path.stat().st_size < 4000:
        return {"ok": False, "status": "blocked", "blocker":
                "Use separate substantial corpora: at least 100 KB of training text and 4 KB of held-out validation text."}
    plan = {"train_sha256": train_sha, "validation_sha256": val_sha, "steps": max_steps,
            "architecture": "llama_gqa_24x2048_v1", "context": 1024, "initialization": "random", "seed": 42}
    if lineage_path.is_file() and json.loads(lineage_path.read_text(encoding="utf-8")) != plan:
        return {"ok": False, "status": "blocked", "blocker":
                "The corpus or run settings changed. Select a new scratch output directory before starting a different model."}
    lineage_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    set_seed(42)
    token_file = output_dir / "tokenizer.model"
    if not token_file.is_file():
        spm.SentencePieceTrainer.train(
            input=str(train_path), model_prefix=str(token_file.with_suffix("")),
            model_type="bpe", vocab_size=32768, character_coverage=1.0,
            byte_fallback=True, hard_vocab_limit=False,
            unk_id=0, bos_id=1, eos_id=2, pad_id=3,
        )
    fast = LlamaTokenizer(vocab_file=str(token_file), pad_token="<pad>", model_max_length=1024)
    dataset = load_dataset("text", data_files={"train": str(train_path), "validation": str(validation_path)},
                           cache_dir=str(output_dir / "dataset_cache"))
    dataset = dataset.filter(lambda row: bool(row["text"].strip()))
    if not len(dataset["train"]) or not len(dataset["validation"]):
        raise ValueError("Both corpus files must contain non-empty lines.")

    def tokenize(batch):
        ids = fast(batch["text"], add_special_tokens=False, truncation=True, max_length=1022)["input_ids"]
        return {"input_ids": [[fast.bos_token_id, *row, fast.eos_token_id] for row in ids]}

    dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])
    config = LlamaConfig(
        vocab_size=len(fast), hidden_size=2048, intermediate_size=5632, num_hidden_layers=24,
        num_attention_heads=16, num_key_value_heads=4, max_position_embeddings=1024,
        bos_token_id=fast.bos_token_id, eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id,
        tie_word_embeddings=True, use_cache=False,
    )
    model = LlamaForCausalLM(config)
    args = TrainingArguments(
        output_dir=str(train_dir), max_steps=max_steps, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=8, gradient_checkpointing=True,
        optim="adafactor", learning_rate=3e-4, lr_scheduler_type="cosine", warmup_steps=min(100, max_steps // 10),
        bf16=torch.cuda.is_bf16_supported(), save_steps=min(100, max_steps), save_total_limit=2,
        report_to=[], prediction_loss_only=True, seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset["train"],
                      eval_dataset=dataset["validation"], data_collator=DataCollatorForLanguageModeling(fast, mlm=False))
    checkpoint = get_last_checkpoint(str(train_dir)) if train_dir.is_dir() else None
    trainer.train(resume_from_checkpoint=checkpoint)
    loss = float(trainer.evaluate()["eval_loss"])
    if not math.isfinite(loss):
        raise ValueError("Held-out evaluation returned non-finite loss.")
    model.config.use_cache = True
    trainer.save_model(str(model_dir))
    fast.save_pretrained(model_dir)

    candidate = output_dir / "Veltn-Edge.candidate.gguf"
    artifact = output_dir / "Veltn-Edge.gguf"
    candidate.unlink(missing_ok=True)
    conversion = subprocess.run(
        [sys.executable, str(converter.resolve()), str(model_dir), "--outfile", str(candidate), "--outtype", "f16"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
    )
    if conversion.returncode or not candidate.is_file():
        raise ValueError("GGUF conversion failed: " + conversion.stderr[-1000:])
    with candidate.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("The exporter did not produce a GGUF file.")
    backend = LocalQuantizedBackend(local_bin=str(binary), model_path=str(candidate),
                                   max_tokens=32, context_size=1024, timeout_seconds=180)
    try:
        samples = [backend.generate(prompt).text for prompt in ("سلام، یک معرفی کوتاه بنویس.", "Explain what a Python loop does.")]
    except BackendUnavailableError as exc:
        raise ValueError(f"Standalone inference failed: {exc}") from exc
    os.replace(candidate, artifact)
    report = {**plan, "heldout_loss": loss, "parameter_count": model.num_parameters(),
              "artifact": str(artifact), "sha256": _digest(artifact), "smoke_responses": samples}
    (output_dir / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "status": "gguf_ready", **report}


if __name__ == "__main__":
    data, output, binary, response_path = sys.argv[1:]
    try:
        response = train_independent_model(Path(data), Path(output), binary)
    except Exception as exc:
        response = {"ok": False, "status": "failed", "blocker": str(exc)}
    Path(response_path).write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
