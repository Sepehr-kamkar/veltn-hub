from __future__ import annotations

import hashlib
import io
import json
import platform
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from core.dependency_manager import CapabilityRequirement, DependencyManager, TrustedArtifactCandidate
from core.dependency_resolver import DependencyResolver
from core.orchestrator import OmniEdgeOrchestrator
from engine.multifile_coding import FileEditOp
from ui.server import create_server


class TestV34ProvisioningAndSelfProg(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_missing_capability_research_resumable_download_probe_and_rollback(self) -> None:
        # Serve a release index and binary/language artifacts over loopback HTTP with Range support
        fas_v1 = b"PERSIAN_TESSDATA_V1"
        fas_v2 = b"PERSIAN_TESSDATA_V2"
        sha_v1 = hashlib.sha256(fas_v1).hexdigest()
        sha_v2 = hashlib.sha256(fas_v2).hexdigest()
        arch = platform.machine().lower()
        os_name = platform.system().lower()

        index_holder: dict[str, list[dict]] = {"candidates": []}

        class _RepoHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/index.json":
                    raw = json.dumps(index_holder).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path in ("/fas_v1.traineddata", "/fas_v2.traineddata"):
                    data = fas_v1 if "v1" in self.path else fas_v2
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        start = int(rng.split("=")[1].split("-")[0])
                        chunk = data[start:]
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                    else:
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _RepoHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            index_holder["candidates"] = [{
                "capability_id": "ocr_lang_fas",
                "publisher": "tesseract-ocr",
                "version": "4.1.0",
                "platform_os": os_name,
                "arch": arch,
                "url": f"http://127.0.0.1:{port}/fas_v1.traineddata",
                "expected_sha256": sha_v1,
                "size_bytes": len(fas_v1),
                "filename": "fas.traineddata",
                "archive_type": "raw",
            }]
            dm = DependencyManager(self.root / "dm")
            resolver = DependencyResolver(index_urls=[f"http://127.0.0.1:{port}/index.json"])

            # 1. Simulate interrupted partial download before provision
            part = dm.cache_dir / "fas.traineddata"
            part.write_bytes(fas_v1[:6])

            # 2. Minimized query check (no private data)
            req = CapabilityRequirement("ocr_lang_fas", probe_kind="ocr_lang", language="fas")
            q = resolver.build_minimized_query(req)
            self.assertIn("ocr_lang_fas", q)
            self.assertNotIn("secret", q)

            # 3. Provision v1 via resolver + Range resume + readiness probe
            res1 = dm.provision(req, originating_job_id="job_1", resolver_fn=resolver.resolve, probe_fn=lambda p: (p.read_bytes() == fas_v1, "fas probe ok"))
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["state"], "ready")
            self.assertEqual(res1["active"]["version"], "4.1.0")

            # 4. Upgrade to v2 and test rollback to v1
            c2 = TrustedArtifactCandidate("ocr_lang_fas", "tesseract-ocr", "4.2.0", os_name, arch, f"http://127.0.0.1:{port}/fas_v2.traineddata", sha_v2, len(fas_v2), "fas_v2.traineddata")
            dm.catalog.append(c2)
            # Clear active to force upgrade test via _stage_probe_activate
            dm._conn.execute("DELETE FROM active_deps WHERE capability_id = 'ocr_lang_fas'")
            dm._conn.commit()
            dm.provision(req, originating_job_id="job_1b", probe_fn=lambda p: (True, "ok"))
            # Manually record v1 as previous for rollback test
            dm._conn.execute("UPDATE active_deps SET previous_version = '4.1.0', previous_path = ? WHERE capability_id = 'ocr_lang_fas'", (res1["active"]["install_path"],))
            dm._conn.commit()
            self.assertTrue(dm.rollback_dependency("ocr_lang_fas"))
            self.assertEqual(dm.get_active("ocr_lang_fas")["version"], "4.1.0")
            dm.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_untrusted_wrong_digest_wrong_arch_offline_and_cancel(self) -> None:
        dm = DependencyManager(self.root / "dm_sec")
        req = CapabilityRequirement("nonexistent_custom_tool", probe_kind="binary")

        # Wrong publisher
        bad_pub = TrustedArtifactCandidate("nonexistent_custom_tool", "evil-repo", "1.0", req.platform_os, req.arch, "http://127.0.0.1:1/x", "a" * 64, 10, "x")
        self.assertFalse(dm.validate_candidate(bad_pub, req)[0])

        # Wrong arch
        bad_arch = TrustedArtifactCandidate("nonexistent_custom_tool", "ffmpeg-org", "1.0", req.platform_os, "sparc64", "http://127.0.0.1:1/x", "a" * 64, 10, "x")
        self.assertFalse(dm.validate_candidate(bad_arch, req)[0])

        # Path traversal zip rejected
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("../escape.txt", "bad")
        zp = self.root / "bad.zip"
        zp.write_bytes(zbuf.getvalue())
        with self.assertRaises(ValueError):
            dm._safe_extract(zp, self.root / "stage", "zip")

        # Offline blocks provisioning
        off_res = dm.provision(req, is_offline=True)
        self.assertEqual(off_res["state"], "offline_blocked")

        # Cancelled task stops before download/activation
        dm.catalog.append(TrustedArtifactCandidate("nonexistent_custom_tool", "ffmpeg-org", "1.0", req.platform_os, req.arch, "http://127.0.0.1:1/x", "a" * 64, 10, "ff.bin"))
        can_res = dm.provision(req, is_cancelled_fn=lambda: True)
        self.assertEqual(can_res["state"], "cancelled")
        dm.close()

    def test_system_work_self_programming_repair_activation_and_rollback(self) -> None:
        proj = self.root / "ws_proj"
        (proj / "skills").mkdir(parents=True)
        (proj / "skills" / "sample_skill.py").write_text("def compute_sum(nums):\n    return 0\n", encoding="utf-8")
        (proj / "test_skill.py").write_text(
            "import unittest\nfrom skills.sample_skill import compute_sum\n"
            "class T(unittest.TestCase):\n    def test_sum(self): self.assertEqual(compute_sum([1, 2, 3]), 6)\n",
            encoding="utf-8",
        )

        orch = OmniEdgeOrchestrator(proj, self.policy_path, self.root / "sw_m.db", self.root / "sw_a.jsonl")
        try:
            # Attempt 1 produces wrong return (triggers real diagnostic failure), Attempt 2 repairs it
            def _model_edit_gen(attempt: int, diag: str):
                if attempt == 1:
                    return [FileEditOp("modify", "skills/sample_skill.py", "def compute_sum(nums):\n    return 1\n")]
                return [FileEditOp("modify", "skills/sample_skill.py", "def compute_sum(nums):\n    return sum(nums)\n")]

            res = orch.system_work.plan_and_improve_skill(
                actor_username="admin",
                affected_skill="skills/sample_skill.py",
                issue_signature="compute_sum returns 0",
                project_dir=proj,
                heldout_test_cmd=["python3", "-m", "unittest", "test_skill.py"],
                edit_generator=_model_edit_gen,
                multifile_runner=orch.multifile_coding,
                model_id="qwen2.5-coder-14b-test-fixture",
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["attempts"], 2)
            self.assertTrue(res["promoted"])
            self.assertIn("return sum(nums)", (proj / "skills" / "sample_skill.py").read_text(encoding="utf-8"))

            # Protected core file must be blocked
            blk = orch.system_work.plan_and_improve_skill(
                actor_username="admin",
                affected_skill="core/policy.py",
                issue_signature="disable policy",
                project_dir=proj,
                heldout_test_cmd=["python3", "-m", "unittest", "test_skill.py"],
                edit_generator=_model_edit_gen,
                multifile_runner=orch.multifile_coding,
            )
            self.assertEqual(blk["status"], "blocked")

            # Failed post-activation health check rolls back to previous healthy code
            rb = orch.system_work.plan_and_improve_skill(
                actor_username="admin",
                affected_skill="skills/sample_skill.py",
                issue_signature="health_fail_rollback",
                project_dir=proj,
                heldout_test_cmd=["python3", "-m", "unittest", "test_skill.py"],
                edit_generator=lambda att, d: [FileEditOp("modify", "skills/sample_skill.py", "def compute_sum(nums):\n    return sum(nums) + 0\n")],
                multifile_runner=orch.multifile_coding,
                health_check=lambda: False,
            )
            self.assertTrue(rb["rolled_back"])
            self.assertFalse(rb["promoted"])
        finally:
            orch.close()

    def test_admin_dependencies_http_api(self) -> None:
        orch = OmniEdgeOrchestrator(self.root, self.policy_path, self.root / "ui_m.db", self.root / "ui_a.jsonl")
        tok, _ = orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        srv = create_server(orch, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(
                f"{base}/api/admin/dependencies",
                data=json.dumps({"auto_research": False, "offline_mode": True}).encode("utf-8"),
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertFalse(data["policy"]["auto_research"])
            self.assertTrue(data["policy"]["offline_mode"])
        finally:
            srv.shutdown()
            srv.server_close()
            orch.close()
