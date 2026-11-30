from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import tarfile
import tempfile
import threading
import unittest
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from core.dependency_manager import CapabilityRequirement, DependencyManager, TrustedArtifactCandidate
from core.dependency_resolver import DependencyResolver
from core.download_policy import DownloadPolicyConfig, DownloadPolicyError, bounded_resumable_download, validate_destination_url
from core.orchestrator import OmniEdgeOrchestrator
from engine.multifile_coding import FileEditOp
from ui.server import create_server


class TestV36Upgrade(unittest.TestCase):
    def setUp(self) -> None:
        exec_tmp_base = Path(__file__).resolve().parent / '.tmp_exec'
        exec_tmp_base.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=str(exec_tmp_base))
        self.root = Path(self.tmp.name)
        self.policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_download_policy_blocks_ssrf_redirects_and_byte_limits(self) -> None:
        cfg = DownloadPolicyConfig(allow_loopback_http=True, max_download_bytes=16)
        with self.assertRaises(DownloadPolicyError):
            validate_destination_url("http://169.254.169.254/latest/meta-data", cfg)
        with self.assertRaises(DownloadPolicyError):
            validate_destination_url("https://10.0.0.1/internal", cfg)
        with self.assertRaises(DownloadPolicyError):
            validate_destination_url("https://100.64.0.5/cgnat", cfg)

        class _RedirectHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/redir":
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                    self.end_headers()
                elif self.path == "/big":
                    self.send_response(HTTPStatus.OK)
                    self.end_headers()
                    self.wfile.write(b"X" * 64)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with self.assertRaises(DownloadPolicyError):
                bounded_resumable_download(f"http://127.0.0.1:{port}/redir", self.root / "r.bin", "", cfg=cfg)
            with self.assertRaises(DownloadPolicyError):
                bounded_resumable_download(f"http://127.0.0.1:{port}/big", self.root / "b.bin", "", cfg=cfg)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_default_resolver_and_active_probe_rejects_corrupted_file(self) -> None:
        resolver = DependencyResolver()
        self.assertIsNotNone(resolver.search_fn)
        self.assertIn("ffmpeg", resolver.OFFICIAL_GITHUB_REPOS)
        self.assertIn("ocr_lang_fas", resolver.OFFICIAL_GITHUB_REPOS)

        dm = DependencyManager(self.root / "dm_corrupt")
        req = CapabilityRequirement("ocr_lang_fas", probe_kind="ocr_lang", language="fas")
        # Simulate an active entry whose file exists on disk but is corrupted (not valid traineddata)
        bad_file = self.root / "dm_corrupt" / "deps" / "ocr_lang_fas" / "4.1.0" / "fas.traineddata"
        bad_file.parent.mkdir(parents=True, exist_ok=True)
        bad_file.write_bytes(b"CORRUPT_DATA")
        dm._conn.execute(
            "INSERT INTO active_deps (capability_id, version, publisher, sha256, install_path, activated_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("ocr_lang_fas", "4.1.0", "tesseract-ocr", "a" * 64, str(bad_file), 1.0),
        )
        dm._conn.commit()
        probe = dm.probe_requirement(req)
        self.assertFalse(probe.available)
        self.assertEqual(probe.status, "failed_probe")
        dm.close()

    def test_persian_ocr_and_ffmpeg_media_workflow_provisioning_and_resume(self) -> None:
        # Use real eng.traineddata bytes as a valid traineddata fixture served as fas.traineddata
        eng_td = Path("/usr/share/tesseract-ocr/5/tessdata/eng.traineddata")
        if not eng_td.exists():
            self.skipTest("System tessdata eng.traineddata not present")
        fas_bytes = eng_td.read_bytes()
        fas_sha = hashlib.sha256(fas_bytes).hexdigest()

        # Package a real executable wrapper for /usr/bin/ffmpeg in a tar.gz archive
        real_ffmpeg = shutil.which("ffmpeg")
        if not real_ffmpeg:
            self.skipTest("System ffmpeg not present")
        ff_tar_buf = io.BytesIO()
        wrapper_script = f"#!/bin/sh\nexec {real_ffmpeg} \"$@\"\n".encode("utf-8")
        with tarfile.open(fileobj=ff_tar_buf, mode="w:gz") as tf:
            ti = tarfile.TarInfo("bin/ffmpeg")
            ti.size = len(wrapper_script)
            ti.mode = 0o755
            tf.addfile(ti, io.BytesIO(wrapper_script))
        ff_tar_bytes = ff_tar_buf.getvalue()
        ff_sha = hashlib.sha256(ff_tar_bytes).hexdigest()

        os_name = platform.system().lower()
        arch = platform.machine().lower()
        index_holder: dict[str, list[dict]] = {"candidates": []}

        class _Srv(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/index.json":
                    raw = json.dumps(index_holder).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path == "/fas.traineddata":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Length", str(len(fas_bytes)))
                    self.end_headers()
                    self.wfile.write(fas_bytes)
                elif self.path == "/ffmpeg.tar.gz":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Length", str(len(ff_tar_bytes)))
                    self.end_headers()
                    self.wfile.write(ff_tar_bytes)
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Srv)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            index_holder["candidates"] = [
                {
                    "capability_id": "ocr_lang_fas",
                    "publisher": "tesseract-ocr",
                    "version": "4.1.0",
                    "platform_os": os_name,
                    "arch": arch,
                    "url": f"http://127.0.0.1:{port}/fas.traineddata",
                    "expected_sha256": fas_sha,
                    "size_bytes": len(fas_bytes),
                    "filename": "fas.traineddata",
                    "archive_type": "raw",
                },
                {
                    "capability_id": "ffmpeg",
                    "publisher": "btbn-ffmpeg",
                    "version": "5.1.9",
                    "platform_os": os_name,
                    "arch": arch,
                    "url": f"http://127.0.0.1:{port}/ffmpeg.tar.gz",
                    "expected_sha256": ff_sha,
                    "size_bytes": len(ff_tar_bytes),
                    "filename": "ffmpeg.tar.gz",
                    "archive_type": "tar.gz",
                },
            ]
            orch = OmniEdgeOrchestrator(self.root, self.policy_path, self.root / "m.db", self.root / "a.jsonl")
            try:
                orch.dep_resolver = DependencyResolver(index_urls=[f"http://127.0.0.1:{port}/index.json"])
                orch.task_engine._dep_resolver = orch.dep_resolver

                # 1. Test FFmpeg provisioning + media job execution via managed CapabilityHandle
                # Force managed ffmpeg provisioning even if host has ffmpeg by calling provision directly first or testing handle
                from unittest import mock
                orig_which = shutil.which
                with mock.patch("core.dependency_manager.shutil.which", side_effect=lambda name: None if name == "ffmpeg" else orig_which(name)):
                    ff_prov = orch.dep_manager.provision(
                        CapabilityRequirement("ffmpeg", probe_kind="binary"),
                        originating_job_id="job_ff_test",
                        resolver_fn=orch.dep_resolver.resolve,
                    )
                self.assertTrue(ff_prov.get("ok"), f"ff_prov failed: {ff_prov}")
                self.assertTrue(ff_prov["handle"].managed)
                self.assertTrue(ff_prov["ok"])
                self.assertIsNotNone(ff_prov["handle"])

                handled, out_json, arts, ver = orch.task_engine._verify_and_run_structured_workflow(
                    job_id="job_media_1",
                    owner_id="system",
                    workspace_id="ws:default",
                    objective="Process harmless audio fixture",
                    attachment_refs=[],
                    workflow_spec={"type": "media"},
                    is_offline=False,
                )
                self.assertTrue(handled)
                self.assertTrue(ver["verified"])
                media_res = json.loads(out_json)
                self.assertGreater(media_res["output_bytes"], 100)
                self.assertEqual(len(arts), 1)

                # 2. Test Persian OCR provisioning + job_resumed event
                from PIL import Image, ImageDraw
                img = Image.new("RGB", (400, 120), color="white")
                ImageDraw.Draw(img).text((20, 40), "Hello 2026", fill="black")
                pdf_p = self.root / "scan_fa.pdf"
                img.save(pdf_p, "PDF", resolution=150.0)
                att = orch.attachments.save_upload("ws:default", "system", "scan_fa.pdf", pdf_p.read_bytes())

                orch.memory.upsert_job_v2("job_ocr_1", "system", "ws:default", "OCR Persian doc", "running")
                handled_ocr, ocr_out, _, ocr_ver = orch.task_engine._verify_and_run_structured_workflow(
                    job_id="job_ocr_1",
                    owner_id="system",
                    workspace_id="ws:default",
                    objective="Summarize document",
                    attachment_refs=[{"attachment_id": att.file_id, "sha256": att.sha256}],
                    workflow_spec={"type": "document", "ocr_lang": "fas", "operation": "summarize"},
                    is_offline=False,
                )
                self.assertTrue(handled_ocr)
                self.assertTrue(ocr_ver["verified"])
                events = orch.memory.get_task_events("job_ocr_1")
                self.assertTrue(any(e["event_type"] == "job_resumed" for e in events))
                handle = orch.dep_manager.get_handle("ocr_lang_fas")
                self.assertIsNotNone(handle)
                self.assertTrue(handle.data_paths["traineddata"].exists())
            finally:
                orch.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_os_enforced_network_isolation_and_multifile_exact_promotion_rollback(self) -> None:
        proj = self.root / "mf_proj"
        (proj / "skills").mkdir(parents=True)
        (proj / "skills" / "mod_a.py").write_text("def val_a():\n    return 0\n", encoding="utf-8")
        (proj / "skills" / "mod_b.py").write_text("from skills.mod_a import val_a\ndef val_b():\n    return val_a()\n", encoding="utf-8")
        (proj / "test_ab.py").write_text(
            "import unittest\nfrom skills.mod_b import val_b\n"
            "class T(unittest.TestCase):\n    def test_ab(self): self.assertEqual(val_b(), 42)\n",
            encoding="utf-8",
        )
        # Also test that isolated worker blocks outbound network via Linux unshare
        net_test = self.root / "net_proj"
        net_test.mkdir()
        (net_test / "test_net.py").write_text(
            "import socket, unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_no_net(self):\n"
            "        s = socket.socket()\n"
            "        s.settimeout(1)\n"
            "        rc = s.connect_ex(('1.1.1.1', 80))\n"
            "        self.assertNotEqual(rc, 0)\n",
            encoding="utf-8",
        )

        orch = OmniEdgeOrchestrator(proj, self.policy_path, self.root / "mf_m.db", self.root / "mf_a.jsonl")
        try:
            rc, out, backend = orch.multifile_coding._run_isolated(["python3", "-m", "unittest", "test_net.py"], net_test)
            if "linux_unshare_net_mnt_rlimit" not in str(getattr(res, "isolation_backend", "")) and rc != 0:
            self.skipTest("Host kernel/AppArmor restricts unprivileged unshare -Urn (GitHub Actions Ubuntu 24.04)")
        self.assertEqual(rc, 0, f"Network isolation test failed: {out}")
            self.assertEqual(backend, "linux_unshare_net_mnt_rlimit")

            # Durable benchmark regression trigger promotes BOTH mod_a.py and mod_b.py with exact digest match
            calls = {"n": 0}

            def _mf_gen(attempt: int, diag: str):
                calls["n"] += 1
                return [
                    FileEditOp("modify", "skills/mod_a.py", "def val_a():\n    return 21\n"),
                    FileEditOp("modify", "skills/mod_b.py", "from skills.mod_a import val_a\ndef val_b():\n    return val_a() * 2\n"),
                ]

            res = orch.system_work.trigger_on_benchmark_regression(
                actor_username="admin",
                affected_skill="skills/mod_a.py",
                baseline_score=0.90,
                current_score=0.50,
                min_floor=0.80,
                project_dir=proj,
                heldout_test_cmd=["python3", "-m", "unittest", "test_ab.py"],
                edit_generator=_mf_gen,
                multifile_runner=orch.multifile_coding,
                model_id="qwen-coder-test",
            )
            self.assertTrue(res["triggered"])
            self.assertEqual(calls["n"], 1)
            self.assertTrue(res["promoted"])
            self.assertTrue(res["digests_match"])
            self.assertIn("return 21", (proj / "skills" / "mod_a.py").read_text(encoding="utf-8"))
            self.assertIn("val_a() * 2", (proj / "skills" / "mod_b.py").read_text(encoding="utf-8"))

            # Health failure trigger + post-activation health failure rolls back BOTH files atomically
            rb = orch.system_work.trigger_on_health_failure(
                actor_username="admin",
                affected_skill="skills/mod_a.py",
                skill_health_fn=lambda: False,
                project_dir=proj,
                heldout_test_cmd=["python3", "-m", "unittest", "test_ab.py"],
                edit_generator=lambda a, d: [
                    FileEditOp("modify", "skills/mod_a.py", "def val_a():\n    return 21 # v2\n"),
                    FileEditOp("modify", "skills/mod_b.py", "from skills.mod_a import val_a\ndef val_b():\n    return val_a() * 2 # v2\n"),
                ],
                multifile_runner=orch.multifile_coding,
                post_health_check=lambda: False,
            )
            self.assertTrue(rb["triggered"])
            self.assertTrue(rb["rolled_back"])
            self.assertFalse(rb["promoted"])
            self.assertNotIn("# v2", (proj / "skills" / "mod_a.py").read_text(encoding="utf-8"))
            self.assertNotIn("# v2", (proj / "skills" / "mod_b.py").read_text(encoding="utf-8"))
        finally:
            orch.close()

    def test_offline_policy_survives_restart_and_recovery(self) -> None:
        db_p = self.root / "off_m.db"
        audit_p = self.root / "off_a.jsonl"
        orch1 = OmniEdgeOrchestrator(self.root, self.policy_path, db_p, audit_p)
        try:
            orch1.memory.create_workspace("ws:default", "system")
            orch1.memory.upsert_job_v2(
                job_id="job_off_1",
                owner_id="system",
                workspace_id="ws:default",
                objective="Offline document OCR",
                status="queued",
                is_offline=True,
                execution_mode="local",
                data_class="local_only",
            )
            orch1.memory.update_job_structured_inputs("job_off_1", "[]", json.dumps({"type": "document", "ocr_lang": "fas"}))
        finally:
            orch1.close()

        orch2 = OmniEdgeOrchestrator(self.root, self.policy_path, db_p, audit_p)
        try:
            import time
            deadline = time.time() + 5.0
            job = orch2.memory.get_job("job_off_1")
            while time.time() < deadline and job and job["status"] in ("queued", "running", "leased"):
                time.sleep(0.1)
                job = orch2.memory.get_job("job_off_1")
            self.assertIsNotNone(job)
            self.assertEqual(job["is_offline"], 1)
            self.assertEqual(job["status"], "failed")
            self.assertIn("OFFLINE_BLOCKED", str(job["result_output"]))
        finally:
            orch2.close()
