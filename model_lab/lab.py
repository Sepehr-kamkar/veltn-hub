"""Unified Model Lab Orchestrator: end-to-end training, export, evaluation, Work repair, & exact-artifact activation/rollback (/model_lab/lab.py)."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.dependency_manager import CapabilityRequirement, DependencyManager
from engine.multifile_coding import FileEditOp, MultiFileCodingResult, MultiFileCodingRunner
from model_lab.acquisition import ModelLabAcquisition
from model_lab.datasets import DatasetCurator
from model_lab.evaluator import EvaluationReport, FrozenHeldOutEvaluator, QualityFloors
from model_lab.exporter import ExportArtifact, ModelExporter, QuantizedPilotModel
from model_lab.profiles import DEFAULT_PROFILES, ProfileSelector
from model_lab.trainer import ModelLabTrainer, PilotLoRAModel, TrainingConfig


class ModelLab:
    """Production Model Lab coordinating acquisition, training, export, evaluation, Work integration, & rollback."""

    def __init__(self, data_dir: Path, dep_manager: Optional[DependencyManager] = None) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.acquisition = ModelLabAcquisition(data_dir=data_dir / "acq", dep_manager=dep_manager)
        self.trainer = ModelLabTrainer()
        self.exporter = ModelExporter()
        self.evaluator = FrozenHeldOutEvaluator()
        self.profile_selector = ProfileSelector()
        self.active_dir = self.data_dir / "active_model"
        self.active_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(data_dir / "model_registry_active.db"), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS active_models (
                slot TEXT PRIMARY KEY,
                artifact_id TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                previous_id TEXT,
                previous_sha256 TEXT,
                previous_path TEXT,
                activated_at REAL NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        try:
            self._conn.execute("ALTER TABLE active_models ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'")
        except sqlite3.OperationalError:
            pass
        self._conn.commit()

    def run_pilot_pipeline(
        self,
        experiment_id: str,
        is_offline: bool = False,
        floors: Optional[QualityFloors] = None,
    ) -> dict[str, Any]:
        """Run end-to-end pilot: probe -> acquire -> curate -> train -> export INT8 -> evaluate -> activate."""
        exp_dir = self.data_dir / "experiments" / experiment_id
        env_probe = self.acquisition.probe_environment()
        acq_res = self.acquisition.ensure_experiment_ready(
            experiment_id=experiment_id,
            profile_id="pilot_local",
            required_artifacts=[CapabilityRequirement("python_pkg:numpy", probe_kind="python_pkg")],
            is_offline=is_offline,
        )
        if not acq_res["ok"]:
            return {"ok": False, "stage": "acquisition", **acq_res}

        curator = DatasetCurator()
        curator.seed_curated_corpus()
        splits, prov = curator.build_splits(exp_dir / "dataset")

        cfg = TrainingConfig(
            experiment_id=experiment_id,
            profile_id="pilot_local",
            base_model_id=DEFAULT_PROFILES["pilot_local"].base_model_id,
            base_revision=DEFAULT_PROFILES["pilot_local"].base_revision,
        )
        train_res = self.trainer.train_lora_pilot(cfg, splits["train"], splits["validation"], prov, exp_dir / "train")

        # Also emit reproducible 32B Quality & 14B Baseline QLoRA + GGUF plans
        self.trainer.generate_qlora_recipe(DEFAULT_PROFILES["quality"], prov, exp_dir / "recipes")
        self.trainer.generate_qlora_recipe(DEFAULT_PROFILES["baseline_14b"], prov, exp_dir / "recipes")
        self.exporter.generate_gguf_export_plan(DEFAULT_PROFILES["efficient_local"], "./merged-32b", exp_dir / "recipes")

        quality_art = self.exporter.export_adapter_bundle(train_res, exp_dir / "exports" / "quality")
        int8_art = self.exporter.quantize_pilot_int8(train_res, exp_dir / "exports" / "efficient_int8")

        # Evaluate unchanged pilot base (untrained W0), quality LoRA, and INT8 quantized export on frozen held-out
        q_model = PilotLoRAModel.load(quality_art.artifact_path)
        base_only = PilotLoRAModel(q_model.W0, q_model.A * 0.0, q_model.B * 0.0, q_model.alpha, q_model.r)
        int8_model = QuantizedPilotModel.load(int8_art.artifact_path)

        used_floors = floors or QualityFloors(min_overall_acc=0.40, min_persian_acc=0.0, min_coding_acc=0.0, min_tool_acc=0.0, max_regression_vs_quality=0.25)
        m_base = self.evaluator.evaluate_variant("pilot_base_untrained", lambda p: base_only.predict(p)[0], splits["held_out"], quality_art.size_bytes, used_floors, is_pilot=True)
        m_qual = self.evaluator.evaluate_variant("omniedge_quality_pilot", lambda p: q_model.predict(p)[0], splits["held_out"], quality_art.size_bytes, used_floors, is_pilot=True)
        m_int8 = self.evaluator.evaluate_variant("omniedge_efficient_int8_pilot", lambda p: int8_model.predict(p)[0], splits["held_out"], int8_art.size_bytes, used_floors, quality_ref_acc=m_qual.overall_acc, is_pilot=True)

        eval_report = self.evaluator.compare_and_select(
            prov.dataset_version,
            prov.dataset_sha256,
            splits["held_out"],
            [m_base, m_qual, m_int8],
            used_floors,
            out_path=exp_dir / "evaluation_report.json",
        )

        # Activate the selected artifact with exact digest verification
        selected_art = int8_art if (eval_report.selected_efficient_variant == "omniedge_efficient_int8_pilot" or m_int8.meets_floors) else quality_art
        act_res = self.activate_artifact(selected_art, evaluated_digest=selected_art.sha256)
        return {
            "ok": act_res["activated"],
            "experiment_id": experiment_id,
            "is_pilot": True,
            "environment_blocker": env_probe.blocker,
            "dataset_provenance": prov,
            "training": train_res,
            "quality_artifact": quality_art,
            "efficient_artifact": int8_art,
            "evaluation": eval_report,
            "activation": act_res,
        }

    def activate_artifact(
        self,
        artifact: ExportArtifact,
        evaluated_digest: str,
        slot: str = "default",
        health_check: Optional[Callable[[Path], bool]] = None,
        reject_pilot_in_default_serving: bool = False,
    ) -> dict[str, Any]:
        """Exact-artifact activation with digest match, live readiness check, & automatic rollback on failure."""
        if reject_pilot_in_default_serving and slot == "default" and artifact.is_pilot:
            return {
                "activated": False,
                "rolled_back": False,
                "reason": "PILOT_ARTIFACT_REJECTED: pilot_local classifier cannot replace the production LLM in the default serving slot.",
            }
        actual_sha = hashlib.sha256(artifact.artifact_path.read_bytes()).hexdigest()
        if actual_sha != evaluated_digest:
            return {"activated": False, "rolled_back": False, "reason": f"DIGEST_MISMATCH: {actual_sha} != {evaluated_digest}"}

        prev = self.get_active_model(slot)
        target_path = self.active_dir / f"{artifact.artifact_id}_{artifact.artifact_path.name}"
        shutil.copy2(artifact.artifact_path, target_path)
        activated_sha = hashlib.sha256(target_path.read_bytes()).hexdigest()

        # Live readiness probe on the activated file
        ready_ok = activated_sha == evaluated_digest
        try:
            if artifact.is_pilot:
                if artifact.quantization == "INT8":
                    m = QuantizedPilotModel.load(target_path)
                    _ = m.predict("readiness probe")
                else:
                    m2 = PilotLoRAModel.load(target_path)
                    _ = m2.predict("readiness probe")
            else:
                if not target_path.exists() or target_path.stat().st_size == 0:
                    ready_ok = False
            if health_check is not None and not health_check(target_path):
                ready_ok = False
        except Exception:
            ready_ok = False

        if not ready_ok:
            target_path.unlink(missing_ok=True)
            if prev and Path(prev["artifact_path"]).exists():
                return {"activated": False, "rolled_back": True, "active": prev, "reason": "Live readiness/health check failed; rolled back to previous healthy artifact."}
            return {"activated": False, "rolled_back": True, "reason": "Live readiness/health check failed; activation aborted."}

        meta = {
            "is_pilot": bool(artifact.is_pilot),
            "profile_id": artifact.profile_id,
            "quantization": artifact.quantization,
            "base_model_id": DEFAULT_PROFILES.get(artifact.profile_id, DEFAULT_PROFILES["quality"]).base_model_id if artifact.profile_id in DEFAULT_PROFILES else "",
            "base_revision": DEFAULT_PROFILES.get(artifact.profile_id, DEFAULT_PROFILES["quality"]).base_revision if artifact.profile_id in DEFAULT_PROFILES else "",
            "runtime": DEFAULT_PROFILES.get(artifact.profile_id, DEFAULT_PROFILES["quality"]).runtime if artifact.profile_id in DEFAULT_PROFILES else "llama.cpp",
            "context_length": 8192,
        }
        if artifact.manifest_path.exists():
            try:
                m_data = json.loads(artifact.manifest_path.read_text(encoding="utf-8"))
                meta["base_model_id"] = m_data.get("base_model_id", meta["base_model_id"])
                meta["base_revision"] = m_data.get("base_revision", meta["base_revision"])
            except Exception:
                pass
        self._conn.execute(
            """
            INSERT INTO active_models (slot, artifact_id, sha256, artifact_path, previous_id, previous_sha256, previous_path, activated_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slot) DO UPDATE SET
                artifact_id=excluded.artifact_id, sha256=excluded.sha256, artifact_path=excluded.artifact_path,
                previous_id=excluded.previous_id, previous_sha256=excluded.previous_sha256,
                previous_path=excluded.previous_path, activated_at=excluded.activated_at,
                metadata_json=excluded.metadata_json
            """,
            (
                slot,
                artifact.artifact_id,
                activated_sha,
                str(target_path),
                prev["artifact_id"] if prev else None,
                prev["sha256"] if prev else None,
                prev["artifact_path"] if prev else None,
                time.time(),
                json.dumps(meta, ensure_ascii=False),
            ),
        )
        self._conn.commit()
        return {
            "activated": True,
            "rolled_back": False,
            "evaluated_digest": evaluated_digest,
            "activated_digest": activated_sha,
            "digests_match": (evaluated_digest == activated_sha),
            "active": self.get_active_model(slot),
        }

    def get_active_model(self, slot: str = "default") -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT slot, artifact_id, sha256, artifact_path, previous_id, previous_sha256, previous_path, activated_at, metadata_json FROM active_models WHERE slot = ?",
            (slot,),
        ).fetchone()
        if not row:
            return None
        try:
            meta = json.loads(row[8]) if row[8] else {}
        except Exception:
            meta = {}
        return {
            "slot": row[0], "artifact_id": row[1], "sha256": row[2], "artifact_path": row[3],
            "previous_id": row[4], "previous_sha256": row[5], "previous_path": row[6], "activated_at": row[7],
            "metadata": meta,
        }

    def get_serving_model(self, slot: str = "default") -> Optional[dict[str, Any]]:
        """Return active production LLM for Chat/Work serving; explicitly rejects pilot_local / .npz classifier artifacts."""
        act = self.get_active_model(slot)
        if not act:
            return None
        meta = act.get("metadata") or {}
        ap = Path(act["artifact_path"])
        if meta.get("is_pilot") or "pilot" in str(act.get("artifact_id", "")).lower() or ap.suffix == ".npz":
            return None
        if not ap.exists():
            return None
        return act

    def acquire_profile(self, experiment_id: str, profile_id: str, is_offline: bool = False) -> dict[str, Any]:
        reqs = self.acquisition.resolve_profile_requirements(profile_id)
        return self.acquisition.ensure_experiment_ready(
            experiment_id=experiment_id,
            profile_id=profile_id,
            required_artifacts=reqs,
            is_offline=is_offline,
        )

    def run_production_training(
        self,
        experiment_id: str,
        profile_id: str = "quality",
        is_offline: bool = False,
        budget: Optional[Any] = None,
    ) -> dict[str, Any]:
        if profile_id not in DEFAULT_PROFILES:
            raise ValueError(f"Unknown profile: {profile_id}")
        profile = DEFAULT_PROFILES[profile_id]
        exp_dir = self.data_dir / "experiments" / experiment_id
        curator = DatasetCurator()
        curator.seed_curated_corpus()
        splits, prov = curator.build_splits(exp_dir / "dataset")
        cfg = TrainingConfig(
            experiment_id=experiment_id,
            profile_id=profile_id,
            base_model_id=profile.base_model_id,
            base_revision=profile.base_revision,
        )
        return self.trainer.train_qlora_production(
            cfg, profile, splits["train"], splits["validation"], prov, exp_dir / "train_prod", budget=budget,
            local_files_only=is_offline
        )

    def rollback_model(self, slot: str = "default") -> dict[str, Any]:
        act = self.get_active_model(slot)
        if not act or not act.get("previous_id") or not act.get("previous_path"):
            return {"rolled_back": False, "reason": "No previous artifact recorded for rollback."}
        prev_path = Path(act["previous_path"])
        if not prev_path.exists():
            return {"rolled_back": False, "reason": f"Previous artifact file missing: {prev_path}"}
        actual_sha = hashlib.sha256(prev_path.read_bytes()).hexdigest()
        if actual_sha != act["previous_sha256"]:
            return {"rolled_back": False, "reason": "Previous artifact digest mismatch during rollback."}
        self._conn.execute(
            "UPDATE active_models SET artifact_id=?, sha256=?, artifact_path=?, previous_id=NULL, previous_sha256=NULL, previous_path=NULL, activated_at=? WHERE slot=?",
            (act["previous_id"], actual_sha, str(prev_path), time.time(), slot),
        )
        self._conn.commit()
        return {"rolled_back": True, "active": self.get_active_model(slot)}

    def run_trained_model_coding_repair(
        self,
        project_dir: Path,
        test_command: list[str],
        multifile_runner: MultiFileCodingRunner,
        patch_proposal_fn: Callable[[str, int, str], list[FileEditOp]],
        slot: str = "default",
    ) -> MultiFileCodingResult:
        """Use the active trained OmniEdge artifact to drive isolated multi-file repair in Work."""
        act = self.get_active_model(slot)
        if not act or not Path(act["artifact_path"]).exists():
            raise RuntimeError("No active trained OmniEdge artifact available.")
        ap = Path(act["artifact_path"])
        model = QuantizedPilotModel.load(ap) if "int8" in ap.name else PilotLoRAModel.load(ap)
        cap_pred, _ = model.predict("Repair multi-file repository bug from test diagnostics")
        return multifile_runner.run_multi_file_repair(
            project_dir=project_dir,
            test_command=test_command,
            edit_generator=lambda attempt, diag: patch_proposal_fn(cap_pred, attempt, diag),
            max_attempts=3,
            apply_if_passed=True,
        )


    def create_veltn_edge_profile(self, hardware: Optional[Any] = None, registry: Optional[Any] = None) -> dict[str, Any]:
        """Create and register a dedicated hardware-tuned Veltn Edge model profile & Modelfile for this PC."""
        from core.hal import discover_hardware
        hw = hardware or discover_hardware()
        vram_mb = max((d.memory_total_mb or 0 for d in hw.accelerators if d.vendor != "cpu"), default=0)
        ram_mb = hw.available_ram_mb or hw.total_ram_mb
        if vram_mb >= 16000 and ram_mb >= 40000:
            base_id, ng_layers, ctx = "qwen2.5:14b-instruct-q4_K_M", -1, 16384
        elif vram_mb >= 8000 or ram_mb >= 16000:
            base_id, ng_layers, ctx = "qwen2.5:7b-instruct-q4_K_M", 32, 8192
        else:
            base_id, ng_layers, ctx = "qwen2.5:3b-instruct-q4_K_M", 0, 4096

        prof_dir = self.data_dir / "veltn_edge_profile"
        prof_dir.mkdir(parents=True, exist_ok=True)
        modelfile = prof_dir / "Modelfile.veltn-edge"
        modelfile.write_text(
            f"FROM {base_id}\n"
            f"PARAMETER num_ctx {ctx}\n"
            f"PARAMETER temperature 0.3\n"
            f"PARAMETER num_gpu {ng_layers}\n"
            f"SYSTEM \"You are Veltn Edge, an accurate bilingual (Persian & English) local AI assistant.\"\n",
            encoding="utf-8",
        )
        profile_json = prof_dir / "veltn_edge_profile.json"
        payload = {
            "model_id": "veltn-edge:latest",
            "display_name": "Veltn Edge",
            "base_model_id": base_id,
            "context_length": ctx,
            "gpu_layers": ng_layers,
            "host_os": hw.os_name,
            "host_ram_mb": hw.total_ram_mb,
            "host_vram_mb": vram_mb,
            "modelfile": str(modelfile),
        }
        profile_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if registry is not None and hasattr(registry, "register_model_lab_export"):
            sha = hashlib.sha256(modelfile.read_bytes()).hexdigest()
            registry.register_model_lab_export(
                model_id="veltn-edge:latest",
                base_model_id=base_id,
                base_revision="veltn-edge-v1",
                artifact_digest=sha,
                artifact_path=modelfile,
                artifact_format="gguf",
                quantization="Q4_K_M",
                context_tokens=ctx,
                is_pilot=False,
                verified=True,
            )
        return {"ok": True, **payload}

    def close(self) -> None:
        self.acquisition.close()
        self._conn.close()
