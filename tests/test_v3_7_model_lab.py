from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

from core.dependency_manager import CapabilityRequirement
from core.hal import AcceleratorDevice, HardwareProfile
from core.orchestrator import OmniEdgeOrchestrator
from ui.server import create_server
from engine.multifile_coding import FileEditOp
from model_lab.acquisition import PrivateTrainingBudget
from model_lab.datasets import DatasetCurator, DatasetExample
from model_lab.evaluator import QualityFloors
from model_lab.lab import ModelLab
from model_lab.profiles import ProfileSelector
from model_lab.trainer import TrainingConfig


class TestV37ModelLab(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_dataset_leakage_redaction_and_system_work_eligibility(self) -> None:
        curator = DatasetCurator()
        curator.seed_curated_corpus()
        # Inject secret and PII that must be redacted
        curator.add_example(
            DatasetExample(
                "sec_1",
                "tool_use",
                "grp_sec_1",
                "Apache-2.0",
                "Use api_key='sk-1234567890abcdef123456' on /home/alice/proj",
                "Done",
            )
        )
        # Unverified System Work outcome must be rejected
        self.assertFalse(
            curator.admit_system_work_outcome("j1", "skills/a.py", "fix", "diff", eligible_for_training=True, independently_verified=False)
        )
        # Eligible AND verified outcome must be admitted
        self.assertTrue(
            curator.admit_system_work_outcome("j2", "skills/a.py", "fix", "diff", eligible_for_training=True, independently_verified=True)
        )
        splits, prov = curator.build_splits(self.root / "ds")
        self.assertGreaterEqual(prov.redactions_applied, 2)
        self.assertEqual(prov.system_work_admitted, 1)
        self.assertEqual(prov.system_work_rejected, 1)

        # Verify zero source_group leakage across splits
        tr_groups = {e.source_group for e in splits["train"]}
        va_groups = {e.source_group for e in splits["validation"]}
        ho_groups = {e.source_group for e in splits["held_out"]}
        self.assertFalse(tr_groups & ho_groups)
        self.assertFalse(tr_groups & va_groups)
        self.assertFalse(va_groups & ho_groups)

        # Verify secrets redacted in persisted jsonl
        raw_all = (self.root / "ds" / "train.jsonl").read_text(encoding="utf-8") + (self.root / "ds" / "held_out.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("sk-1234567890abcdef123456", raw_all)
        self.assertNotIn("/home/alice", raw_all)

    def test_acquisition_private_budget_and_checkpoint_recovery(self) -> None:
        lab = ModelLab(self.root / "lab")
        try:
            # 1. Remote code disabled by default
            with self.assertRaises(PermissionError):
                lab.acquisition.ensure_experiment_ready("exp_rc", "pilot_local", [], trust_remote_code=True)

            # 2. Private dataset blocked from volunteer workers
            ok_v, msg_v = lab.acquisition.authorize_private_training(
                PrivateTrainingBudget(True, "priv_cluster", "ca-central", 4.0, 20.0, allow_volunteer_workers=True),
                data_class="trusted_private",
            )
            self.assertFalse(ok_v)
            self.assertIn("volunteer", msg_v.lower())

            # 3. Same experiment_id resumes cleanly
            r1 = lab.acquisition.ensure_experiment_ready(
                "exp_resume_1",
                "pilot_local",
                [CapabilityRequirement("python_pkg:numpy", probe_kind="python_pkg")],
            )
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["experiment_id"], "exp_resume_1")
            self.assertEqual(r1["state"], "resumed")

            # 4. Checkpoint recovery during training
            curator = DatasetCurator()
            curator.seed_curated_corpus()
            splits, prov = curator.build_splits(self.root / "ds_ckpt")
            cfg = TrainingConfig("exp_ckpt", "pilot_local", "omniedge-pilot-linear-v1", "pilot-v1", epochs=60, checkpoint_every=20)
            part = lab.trainer.train_lora_pilot(cfg, splits["train"], splits["validation"], prov, self.root / "trn", stop_after_epoch=20)
            self.assertEqual(part.steps_completed, 20)
            full = lab.trainer.train_lora_pilot(cfg, splits["train"], splits["validation"], prov, self.root / "trn", resume_from_checkpoint=True)
            self.assertTrue(full.resumed_from_checkpoint)
            self.assertEqual(full.steps_completed, 60)
            self.assertLess(full.final_loss, full.initial_loss)
        finally:
            lab.close()

    def test_full_pilot_pipeline_compression_activation_rollback_and_work_repair(self) -> None:
        proj = self.root / "ws_proj"
        (proj / "skills").mkdir(parents=True)
        (proj / "skills" / "calc.py").write_text("def mul_two(x):\n    return x\n", encoding="utf-8")
        (proj / "test_calc.py").write_text(
            "import unittest\nfrom skills.calc import mul_two\n"
            "class T(unittest.TestCase):\n    def test_m(self): self.assertEqual(mul_two(7), 14)\n",
            encoding="utf-8",
        )
        orch = OmniEdgeOrchestrator(proj, self.policy_path, self.root / "m.db", self.root / "a.jsonl")
        try:
            # 1. Run full pilot pipeline (probe -> acquire -> curate -> train -> INT8 quant -> eval -> activate)
            res = orch.model_lab.run_pilot_pipeline("exp_pilot_full")
            self.assertTrue(res["ok"])
            self.assertTrue(res["is_pilot"])
            self.assertTrue(res["activation"]["digests_match"])
            self.assertEqual(res["activation"]["evaluated_digest"], res["activation"]["activated_digest"])
            self.assertLessEqual(res["efficient_artifact"].size_bytes, res["quality_artifact"].size_bytes)

            # 2. Failed post-activation health check rolls back to previous healthy artifact
            rb = orch.model_lab.activate_artifact(
                res["quality_artifact"],
                evaluated_digest=res["quality_artifact"].sha256,
                health_check=lambda _p: False,
            )
            self.assertFalse(rb["activated"])
            self.assertTrue(rb["rolled_back"])
            self.assertEqual(orch.model_lab.get_active_model()["sha256"], res["activation"]["activated_digest"])

            # 3. Trained model drives isolated multi-file coding repair in Work
            mf_res = orch.model_lab.run_trained_model_coding_repair(
                project_dir=proj,
                test_command=["python3", "-m", "unittest", "test_calc.py"],
                multifile_runner=orch.multifile_coding,
                patch_proposal_fn=lambda cap, att, diag: [
                    FileEditOp("modify", "skills/calc.py", "def mul_two(x):\n    return x * 2\n")
                ],
            )
            self.assertEqual(mf_res.status, "completed")
            self.assertIn(mf_res.isolation_backend, ("linux_unshare_net_mnt_rlimit", "posix_rlimit_pgroup"))
            self.assertIn("return x * 2", (proj / "skills" / "calc.py").read_text(encoding="utf-8"))

            # 4. ProfileSelector routes RTX 5070 Ti 16GB + 48GB RAM to efficient_local with GPU/CPU offload
            win_hw = HardwareProfile(
                os_name="windows",
                arch="amd64",
                cpu_cores=16,
                total_ram_mb=49152,
                available_ram_mb=42000,
                gpu_detected=True,
                accelerators=(AcceleratorDevice(device_id="cuda:0", vendor="nvidia", name="RTX 5070 Ti", backend="cuda", memory_total_mb=16384),),
                recommended_threads=8,
                recommended_local_ctx=8192,
            )
            sel = ProfileSelector().select_profile("high", win_hw)
            self.assertEqual(sel.selected_profile, "efficient_local")
            self.assertGreater(sel.offload_layers, 0)
            # If efficient fails quality floors, retain Quality model
            sel_fail = ProfileSelector().select_profile("high", win_hw, efficient_passes_floors=False)
            self.assertEqual(sel_fail.selected_profile, "quality")
        finally:
            orch.close()

    def test_model_lab_http_endpoints_and_rbac(self) -> None:
        orch = OmniEdgeOrchestrator(self.root, self.policy_path, self.root / "ui_m.db", self.root / "ui_a.jsonl")
        admin_tok, _ = orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        orch.auth.create_user("std", "StdPass!2026", role="user")
        std_tok = orch.auth.login("std", "StdPass!2026")[0]
        srv = create_server(orch, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # GET status
            r_get = urllib.request.Request(f"{base}/api/model-lab/status", headers={"Authorization": f"Bearer {std_tok}"})
            with urllib.request.urlopen(r_get, timeout=4) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            self.assertIn("quality", st["profiles"])
            self.assertIn("efficient_local", st["profiles"])
            self.assertFalse(st["environment"]["trust_remote_code_default"])

            # Standard user blocked on POST /api/model-lab/pilot
            r_std = urllib.request.Request(
                f"{base}/api/model-lab/pilot",
                data=json.dumps({"experiment_id": "exp_std"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {std_tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(r_std, timeout=4)
            self.assertEqual(ctx.exception.code, 403)

            # Admin succeeds
            r_adm = urllib.request.Request(
                f"{base}/api/model-lab/pilot",
                data=json.dumps({"experiment_id": "exp_http_pilot"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {admin_tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r_adm, timeout=10) as resp:
                pdata = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(pdata["ok"])
            self.assertTrue(pdata["is_pilot"])
            self.assertTrue(pdata["activation"]["digests_match"])
        finally:
            srv.shutdown()
            srv.server_close()
            orch.close()
