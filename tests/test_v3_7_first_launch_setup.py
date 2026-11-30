from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from core.first_launch_setup import FirstLaunchSetupEngine, RECOMMENDED_CATALOG, SETUP_STATES
from core.hal import AcceleratorDevice, HardwareProfile
from core.orchestrator import OmniEdgeOrchestrator
from core.runtime_paths import resolve_per_user_locations
from ui.server import create_server


class TestV37FirstLaunchSetup(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_root = Path(__file__).resolve().parents[1]
        self.policy_path = self.repo_root / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_failed_32b_probe_restores_previously_ready_model(self) -> None:
        from core.backends import _auto_resolve_setup_state
        setup = FirstLaunchSetupEngine(self.root / "profile")
        runtime = setup.runtimes_dir / "llama-cli.exe"
        spec = RECOMMENDED_CATALOG["qwen2.5:32b-instruct-q4_K_M"]
        candidate = setup.models_dir / spec.pinned_revision / spec.exact_artifact
        previous = setup.models_dir / "previous-14b.gguf"
        for path in (runtime, candidate, previous):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        state = setup.load_state()
        state.update(model_ready=True, model_path=str(previous), actual_runtime=str(runtime), actual_model_id="14b")
        setup.save_state(state)
        result = setup.execute_setup(model_id=spec.model_id, is_offline=True,
                                     inference_probe_fn=lambda *_: (False, "", "Local inference timed out after 240 seconds."))
        self.assertEqual(result["error_code"], "INFERENCE_TIMEOUT")
        self.assertEqual(_auto_resolve_setup_state(setup.state_path), ("", str(runtime), str(previous)))
        self.assertTrue(setup.load_state()["model_ready"])

    def test_setup_checkpoint_retries_windows_style_sharing_failure(self) -> None:
        import os
        setup = FirstLaunchSetupEngine(self.root / "state")
        real_replace = os.replace
        attempts = []

        def replace_once_blocked(source, target):
            attempts.append(source)
            if len(attempts) == 1:
                raise PermissionError("simulated Windows sharing conflict")
            real_replace(source, target)

        with patch("core.first_launch_setup.os.replace", side_effect=replace_once_blocked):
            setup.save_state({"bytes_downloaded": 42})
        self.assertEqual(setup.load_state()["bytes_downloaded"], 42)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(list(setup.data_dir.glob("setup_state.*.tmp")), [])

    def test_retry_reuses_saved_windows_runtime_and_previous_model_folder(self) -> None:
        with patch.dict("os.environ", {"OMNIEDGE_MODELS_DIR": str(self.root / "portable" / "models")}):
            setup = FirstLaunchSetupEngine(self.root / "profile")
        spec = RECOMMENDED_CATALOG["qwen2.5:14b-instruct-q4_K_M"]
        runtime = setup.runtimes_dir / "b11870_vulkan" / "llama-cli.exe"
        model = setup.locations["models_dir"] / spec.pinned_revision / spec.exact_artifact
        for path in (runtime, model):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        setup.save_state({"state": "error", "actual_runtime": str(runtime), "model_path": str(model)})
        with patch("core.first_launch_setup._resolve_github_llama_asset", side_effect=AssertionError("runtime fetched")), patch(
            "core.first_launch_setup._resolve_http_head_meta", side_effect=AssertionError("model fetched")
        ):
            result = setup.execute_setup(model_id=spec.model_id, is_offline=True,
                                         inference_probe_fn=lambda _, binary: (binary == str(runtime), spec.model_id, "ok"))
        self.assertTrue(result["ok"], result)
        self.assertEqual(setup.load_state()["model_path"], str(model))

    def test_windows_per_user_locations_and_rtx5070ti_preflight(self) -> None:
        win_locs = resolve_per_user_locations(platform_name="nt")
        self.assertIn("OmniEdge-Nexus", str(win_locs["data_dir"]))
        self.assertIn("Workspaces", str(win_locs["workspaces_dir"]))
        self.assertIn("setup_state.json", str(win_locs["setup_state_path"]))

        setup = FirstLaunchSetupEngine(self.root / "setup_data")
        rtx_hw = HardwareProfile(
            os_name="windows",
            arch="amd64",
            cpu_cores=24,
            total_ram_mb=49152,
            available_ram_mb=42000,
            gpu_detected=True,
            accelerators=(AcceleratorDevice(device_id="cuda:0", vendor="nvidia", name="RTX 5070 Ti", backend="cuda", memory_total_mb=16384),),
            recommended_threads=12,
            recommended_local_ctx=8192,
        )
        pre = setup.run_preflight(hardware=rtx_hw, free_disk_mb_override=100000, runtime_probe_fn=lambda: (False, None, []))
        self.assertEqual(pre.recommended.model_id, "qwen2.5:14b-instruct-q4_K_M")
        self.assertTrue(any(m.model_id == "qwen2.5:32b-instruct-q4_K_M" for m in pre.advanced_options))
        self.assertTrue(pre.disk_sufficient)

        # Low-disk machine blocks gracefully
        low_disk = setup.run_preflight(hardware=rtx_hw, free_disk_mb_override=500, runtime_probe_fn=lambda: (False, None, []))
        self.assertFalse(low_disk.disk_sufficient)

        # Low-RAM CPU machine recommends 4B with explanation
        cpu_hw = HardwareProfile(os_name="windows", arch="amd64", cpu_cores=8, total_ram_mb=8192, available_ram_mb=6000, gpu_detected=False, accelerators=(), recommended_threads=4, recommended_local_ctx=4096)
        pre_cpu = setup.run_preflight(hardware=cpu_hw, free_disk_mb_override=50000, runtime_probe_fn=lambda: (False, None, []))
        self.assertEqual(pre_cpu.recommended.model_id, "qwen2.5:3b-instruct-q4_K_M")
        self.assertIsNotNone(pre_cpu.hardware_warning)

    def test_resumable_partial_download_pause_cancel_and_sha256(self) -> None:
        setup = FirstLaunchSetupEngine(self.root / "dl_data")
        payload = b"MODEL_WEIGHTS_CHUNK_1_" + b"MODEL_WEIGHTS_CHUNK_2_"
        expected_sha = hashlib.sha256(payload).hexdigest()
        dest = self.root / "models" / "qwen14b.gguf"

        # Part 1: Interrupted after chunk 1
        r1 = setup.resumable_download(
            "https://example.invalid/qwen14b.gguf",
            dest,
            expected_sha256=expected_sha,
            expected_bytes=len(payload), chunk_fetcher=lambda _u, off: (206, payload[:22], len(payload), 'etag1'),
        )
        self.assertFalse(r1["ok"])
        self.assertTrue(r1["partial"])
        self.assertEqual(r1["bytes_downloaded"], 22)

        # Part 2: Resumes from offset 22 and verifies SHA-256
        r2 = setup.resumable_download(
            "https://example.invalid/qwen14b.gguf",
            dest,
            expected_sha256=expected_sha,
            expected_bytes=len(payload), chunk_fetcher=lambda _u, off: (206, payload[off:], len(payload), 'etag1'),
        )
        self.assertTrue(r2["ok"])
        self.assertEqual(dest.read_bytes(), payload)

        # Pause & Cancel state checks
        st_p = setup.pause()
        self.assertTrue(st_p["paused"])
        st_c = setup.cancel()
        self.assertTrue(st_c["cancelled"])

    def test_reuse_existing_runtime_and_no_silent_cloud_fallback(self) -> None:
        setup = FirstLaunchSetupEngine(self.root / "exec_data")
        rtx_hw = HardwareProfile(
            os_name="windows", arch="amd64", cpu_cores=24, total_ram_mb=49152, available_ram_mb=42000, gpu_detected=True,
            accelerators=(AcceleratorDevice(device_id="cuda:0", vendor="nvidia", name="RTX 5070 Ti", backend="cuda", memory_total_mb=16384),),
            recommended_threads=12, recommended_local_ctx=8192,
        )
        # 1. Failed inference probe must fail honestly (never silent cloud fallback)
        fail_res = setup.execute_setup(
            authorize_downloads=True,
            hardware=rtx_hw,
            runtime_probe_fn=lambda: (True, "ollama", ["qwen2.5:14b-instruct-q4_K_M"]),
            inference_probe_fn=lambda _m, _r: (False, "", "Local runtime exited 1"),
        )
        self.assertFalse(fail_res["ok"])
        self.assertEqual(fail_res["state"], "error")
        self.assertIn("MODEL_PROBE_FAILED", fail_res["error"])

        # 2. Healthy reused runtime & model succeeds and records actual model + runtime
        ok_res = setup.execute_setup(
            authorize_downloads=True,
            hardware=rtx_hw,
            runtime_probe_fn=lambda: (True, "ollama", ["qwen2.5:14b-instruct-q4_K_M"]),
            inference_probe_fn=lambda m, r: (True, m, "سلام! آماده کمک هستم."),
        )
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["state"], "opening_work")
        self.assertTrue(ok_res["reused_runtime"])
        self.assertTrue(ok_res["reused_model"])
        self.assertEqual(ok_res["actual_model_id"], "qwen2.5:14b-instruct-q4_K_M")

        # 3. Defaults: contribution off & launch_at_signin off
        st = setup.load_state()
        self.assertEqual(st["contribution_profile"], "off")
        self.assertFalse(st["launch_at_signin"])
        self.assertEqual(len(SETUP_STATES), 5)

    def test_setup_http_endpoints_and_repair(self) -> None:
        orch = OmniEdgeOrchestrator(self.root / "ws", self.policy_path, self.root / "s.db", self.root / "a.jsonl")
        admin_tok, _ = orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        srv = create_server(orch, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with patch("core.first_launch_setup.discover_hardware", side_effect=AssertionError("status re-probed hardware")):
                for _ in range(2):
                    with urllib.request.urlopen(f"{base}/api/setup/status", timeout=4) as resp:
                        st = json.loads(resp.read().decode("utf-8"))
            self.assertIn("recommended", st["preflight"])
            self.assertIn("download_size_mb", st["preflight"]["recommended"])

            req_rep = urllib.request.Request(
                f"{base}/api/setup/repair",
                data=b"{}",
                headers={"Authorization": f"Bearer {admin_tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_rep, timeout=4) as resp:
                rep = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(rep["state"], "idle")
            req_ir = urllib.request.Request(
                f"{base}/api/setup/install-run",
                data=json.dumps({"authorize_downloads": True, "offline": True}).encode("utf-8"),
                headers={"Authorization": f"Bearer {admin_tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ir, timeout=4) as resp:
                ir = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(ir["started"])
        finally:
            srv.shutdown()
            srv.server_close()
            orch.close()

    def test_online_runtime_model_download_200_restart_and_catalog_validation(self) -> None:
        from core.first_launch_setup import SetupModelRecommendation, validate_catalog_integrity
        bad_entry = SetupModelRecommendation(
            model_id="bad", display_name="Bad", params_b=1.0, quantization="Q4", download_size_mb=1,
            required_free_mb=2, expected_bytes=0, expected_performance="", reason="", pinned_revision="r1",
            sha256="malformed_short_hash", exact_artifact="bad.gguf", source_url="https://example.invalid/bad.gguf",
        )
        ok_bad, _ = validate_catalog_integrity(bad_entry)
        self.assertFalse(ok_bad)

        setup = FirstLaunchSetupEngine(self.root / "online_data")
        payload = b"FULL_GGUF_ARTIFACT_BYTES"
        sha = hashlib.sha256(payload).hexdigest()
        dest = self.root / "online_models" / "m.gguf"
        # First chunk partial
        r1 = setup.resumable_download(
            "https://example.invalid/m.gguf", dest, expected_sha256=sha, expected_bytes=len(payload),
            revision="v1", chunk_fetcher=lambda _u, off: (206, payload[:10], len(payload), "e1"),
        )
        self.assertTrue(r1["partial"])
        # Server returns 200 instead of 206 -> must restart partial cleanly and complete
        r2 = setup.resumable_download(
            "https://example.invalid/m.gguf", dest, expected_sha256=sha, expected_bytes=len(payload),
            revision="v1", chunk_fetcher=lambda _u, off: (200, payload, len(payload), "e1"),
        )
        self.assertTrue(r2["ok"])
        self.assertEqual(dest.read_bytes(), payload)
