"""Tests for Veltn Core v1.0.1 — Shared Downloader (Loopback HTTP Server), Warn-and-Keep Hash, Open Policy & Autonomy."""

from __future__ import annotations

import hashlib
import http.server
import re
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path

from core.download_policy import DownloadPolicyConfig, load_shared_download_policy, validate_destination_url
from core.first_launch_setup import RECOMMENDED_CATALOG, RUNTIME_CATALOG
from core.veltn_downloader import download_file_resumable


class _LoopbackTestHandler(http.server.BaseHTTPRequestHandler):
    payload: bytes = b""

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self) -> None:
        if self.path == "/hop1":
            self.send_response(302)
            self.send_header("Location", "/hop2")
            self.end_headers()
            return
        if self.path == "/hop2":
            self.send_response(302)
            self.send_header("Location", "/file.bin")
            self.end_headers()
            return
        if self.path == "/file.bin":
            rng = self.headers.get("Range", "")
            start = 0
            if rng.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-", rng)
                if m:
                    start = int(m.group(1))
            data = self.payload[start:]
            if start > 0:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(self.payload) - 1}/{len(self.payload)}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(404)
        self.end_headers()


class TestVeltnV41DownloaderAndAutonomy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._large_payload = (b"VELTN-STREAM-BLOCK-0123456789ABCDEF" * 70_000)  # ~2.45 MB
        cls._large_sha = hashlib.sha256(cls._large_payload).hexdigest()

        class _BoundHandler(_LoopbackTestHandler):
            payload = cls._large_payload

        cls._httpd = socketserver.TCPServer(("127.0.0.1", 0), _BoundHandler)
        cls._port = cls._httpd.server_address[1]
        cls._thread = threading.Thread(target=cls._httpd.serve_forever, daemon=True)
        cls._thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._httpd.shutdown()
        cls._httpd.server_close()

    def test_catalog_commits_are_valid_40_hex_and_no_fake_sha(self) -> None:
        for mid, entry in RECOMMENDED_CATALOG.items():
            self.assertRegex(entry.pinned_revision, r"^[0-9a-f]{40}$", f"Invalid commit for {mid}")
            self.assertIn(f"/resolve/{entry.pinned_revision}/", entry.source_url)
            self.assertEqual(entry.sha256, "")
            self.assertEqual(entry.expected_bytes, 0)
        for rid, rentry in RUNTIME_CATALOG.items():
            self.assertEqual(rentry.sha256, "", f"Fake sha256 left in {rid}")
            self.assertEqual(rentry.expected_bytes, 0)

    def test_open_network_policy_defaults(self) -> None:
        pol = load_shared_download_policy()
        self.assertFalse(pol.enforce_allowlist)
        self.assertEqual(pol.max_download_bytes, 0)
        self.assertGreaterEqual(pol.max_redirects, 10)
        # Any https/http CDN host must be allowed by default
        validate_destination_url("https://cas-bridge.xethub.hf.co/model.gguf", pol)
        validate_destination_url("https://hf-mirror.com/org/repo/resolve/main/a.gguf", pol)
        validate_destination_url("https://any-custom-host.example.org/file.zip", pol)

    def test_no_direct_urlopen_in_download_modules(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        for rel in ("core/first_launch_setup.py", "core/veltn_model_catalog.py", "core/veltn_updater.py"):
            txt = (repo / rel).read_text(encoding="utf-8")
            self.assertNotIn("urllib.request.urlopen(", txt, f"Direct urlopen found in {rel}")

    def test_loopback_range_resume_redirects_large_stream_and_hash_warn_keep(self) -> None:
        base_url = f"http://127.0.0.1:{self._port}"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Pre-seed partial file (first 500 KB) to test HTTP 206 Range resume + multi-hop redirect chain
            dest = root / "resumed.bin"
            partial = dest.with_name(dest.name + ".partial")
            partial.write_bytes(self._large_payload[:500_000])

            progress_calls: list[tuple[int, int]] = []
            res = download_file_resumable(
                f"{base_url}/hop1",
                dest,
                expected_sha256=self._large_sha,
                progress_cb=lambda d, t: progress_calls.append((d, t)),
                data_dir=root / "diag",
                allow_cli_fallback=False,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(dest.read_bytes(), self._large_payload)
            self.assertEqual(res["sha256"], self._large_sha)
            self.assertEqual(res["warning"], "")
            self.assertTrue(len(progress_calls) >= 1)

            # 2. Hash mismatch MUST warn and KEEP the file (never delete, never fail)
            dest2 = root / "mismatch.bin"
            wrong_sha = "0" * 64
            res2 = download_file_resumable(
                f"{base_url}/file.bin",
                dest2,
                expected_sha256=wrong_sha,
                data_dir=root / "diag",
                allow_cli_fallback=False,
            )
            self.assertTrue(res2["ok"])
            self.assertTrue(dest2.is_file())
            self.assertEqual(dest2.stat().st_size, len(self._large_payload))
            self.assertIn("SHA-256 mismatch", res2["warning"])


    def test_pip_requirement_parser_and_open_settings(self) -> None:
        from core.veltn_action_executor import VeltnActionExecutor, parse_pip_requirement
        from core.veltn_settings import DEFAULT_SETTINGS
        # Reject CLI option flags
        for bad in ("--index-url", "-e", "--break-system-packages", "pkg; rm -rf /"):
            ok, _, _ = parse_pip_requirement(bad)
            self.assertFalse(ok, f"Should reject {bad}")
        # Accept valid PEP 508, extras, git+https, wheel URLs
        for good in ("torch>=2.2", "transformers[torch]>=4.40", "git+https://github.com/org/repo.git#egg=mypkg", "https://example.org/a-1.0-py3-none-any.whl"):
            ok, _, _ = parse_pip_requirement(good)
            self.assertTrue(ok, f"Should accept {good}")
        self.assertGreaterEqual(VeltnActionExecutor.PIP_TIMEOUT_SEC, 1800.0)
        for key in (
            "allow_shell_execution", "allow_auto_pip_install", "allow_auto_self_upgrade",
            "allow_auto_release_build", "allow_auto_git_clone", "allow_auto_npm_install",
            "allow_auto_model_download", "allow_auto_system_tool_install", "allow_auto_mcp_install",
        ):
            self.assertTrue(DEFAULT_SETTINGS[key], f"{key} must default to True")

    def test_launchers_docker_and_diagnostics_panel(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        cmd = (repo / "Start_Veltn.cmd").read_text(encoding="utf-8")
        self.assertIn("setlocal EnableExtensions", cmd)
        self.assertNotIn('"utf-8" EnableExtensions', cmd)
        self.assertIn("Python 3.11+", cmd)
        sh = (repo / "start_veltn.sh").read_text(encoding="utf-8")
        self.assertNotIn("requirements.txt || true", sh)
        dk = (repo / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("VELTN_DATA_DIR=/app/data", dk)
        self.assertIn("USER omniedge", dk)
        html = (repo / "ui/index.html").read_text(encoding="utf-8")
        self.assertIn('id="veltnDiagPanel"', html)
        self.assertIn("loadVeltnDiagnostics()", html)


if __name__ == "__main__":
    unittest.main()


class VersionSyncTests(unittest.TestCase):
    def test_version_41_unified_everywhere(self) -> None:
        from core.version import VERSION
        self.assertEqual(VERSION, "1.1.0")
        root = Path(__file__).resolve().parent.parent
        checks = {
            "pyproject.toml": 'version = {attr = "core.version.VERSION"}',
            "requirements.txt": f"v{VERSION}",
            "Dockerfile": f'LABEL version="{VERSION}"',
            "CHANGELOG.md": f"## [{VERSION}]",
            "Start_Veltn.cmd": f"v{VERSION}",
            "start_veltn.sh": f"v{VERSION}",
            "Start_Veltn.command": f"v{VERSION}",
            "scripts/build_closed_source_release.py": f"v{VERSION}",
        }
        for rel, needle in checks.items():
            content = (root / rel).read_text(encoding="utf-8")
            self.assertIn(needle, content, f"{rel} is missing version marker {needle!r}")
        for stale_file in ("core/dependency_resolver.py", "core/veltn_model_catalog.py", "core/veltn_compound.py", "gateway/web_research.py"):
            content = (root / stale_file).read_text(encoding="utf-8")
            self.assertNotIn("OmniEdge-Nexus/", content, f"Stale UA in {stale_file}")
            self.assertNotIn("Veltn/34.0", content, f"Stale UA in {stale_file}")
            self.assertNotIn("VeltnEdge/", content, f"Stale UA in {stale_file}")
