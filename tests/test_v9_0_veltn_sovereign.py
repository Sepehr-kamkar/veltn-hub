"""Automated test suite for Veltn Core v9.0.0 (ABI 900 RoPE/SwiGLU/Rebuild, GitHub Dual-Edition Hub, Autonomous Evolution, Pure Veltn API)."""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from core.orchestrator import OmniEdgeOrchestrator
from core.veltn_hub import VeltnGitHubHub, VeltnHubConfig
from core.veltn_native import VeltnNativeCore
from core.version import APP_NAME, VERSION
from ui.server import create_server


class TestVeltnSovereignV90(unittest.TestCase):
    def test_version_brand_and_abi_900_kernels(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        self.assertEqual(APP_NAME, "Veltn")

        core = VeltnNativeCore()
        self.assertTrue(core.compiled)
        self.assertGreaterEqual(core.abi_version, 900)

        rope_out = core.rope_apply([1.0, 0.0, 1.0, 0.0], pos=1)
        self.assertAlmostEqual(rope_out[0], 0.5403, places=3)
        self.assertAlmostEqual(rope_out[1], 0.8415, places=3)

        swiglu_out = core.swiglu([0.0, 2.0], [1.0, 3.0])
        self.assertAlmostEqual(swiglu_out[0], 0.0, places=4)
        self.assertGreater(swiglu_out[1], 5.0)
        import array
        sb = core.swiglu_buffer(array.array("f", [0.0, 2.0]), array.array("f", [1.0, 3.0]))
        self.assertGreater(sb[1], 5.0)

        rb = core.rebuild_native_binary()
        self.assertTrue(rb["ok"])
        self.assertGreaterEqual(rb["abi_version"], 900)

    def test_github_dual_edition_hub_push_and_edge_pull(self) -> None:
        store: dict[str, str] = {}

        def _fake_github(method: str, url: str, token: str, payload=None):
            if method == "PUT":
                store["content"] = payload["content"]
                return 201, {"commit": {"sha": "abc123def4567890"}}
            if method == "GET":
                if "content" in store:
                    return 200, {"sha": "deadbeef", "content": store["content"]}
                return 404, {"message": "Not Found"}
            return 400, {"message": "Bad Request"}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hub_node = VeltnGitHubHub(root / "hub_data", http_fn=_fake_github)
            pub_cfg = hub_node.save_config(VeltnHubConfig(repo="veltn-org/veltn-hub", branch="main", edition="hub", token="ghp_secret_token"))
            self.assertTrue(pub_cfg["token_configured"])
            self.assertNotIn("token", pub_cfg)

            push_res = hub_node.push_to_hub(engine_status={"native_core": {"abi_version": 900}, "tiered_weight_atlas": {"vram_hot": ["layer0"]}}, notes="v9 sync")
            self.assertTrue(push_res["ok"])
            self.assertEqual(push_res["edition"], "hub")

            edge_node = VeltnGitHubHub(root / "edge_data", http_fn=_fake_github)
            edge_node.save_config(VeltnHubConfig(repo="veltn-org/veltn-hub", branch="main", edition="edge"))
            pull_res = edge_node.pull_from_hub()
            self.assertTrue(pull_res["ok"])
            self.assertEqual(pull_res["hub_version"], VERSION)
            self.assertGreaterEqual(pull_res["manifest"]["native_abi"], 900)

    def test_evolution_engine_and_http_hub_status_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            policy_p = Path(__file__).resolve().parents[1] / "deployment_policy.json"
            orch = OmniEdgeOrchestrator(root / "ws", policy_p, root / "m.db", root / "a.jsonl")
            srv = create_server(orch, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with urllib.request.urlopen(f"{base}/api/veltn/engine-status", timeout=4) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["version"], VERSION)
                self.assertEqual(st["brand"], "Veltn")
                self.assertGreaterEqual(st["native_core"]["abi_version"], 900)
                self.assertIn("hub", st)

                with urllib.request.urlopen(f"{base}/api/veltn/hub/config", timeout=4) as resp2:
                    hcfg = json.loads(resp2.read().decode("utf-8"))
                self.assertEqual(hcfg["edition"], "edge")

                # Test autonomous evolution pipeline with binary rebuild
                with patch.object(orch.veltn, "autonomous_self_upgrade", return_value={"ok": True, "file": "core/veltn_engine.py", "backup": "veltn_engine.py.bak"}):
                    ev = orch.veltn.evolution.evolve("optimize cosine kernel", allow_web_research=False, allow_binary_rebuild=True, allow_hub_push=False)
                self.assertTrue(ev["ok"])
                self.assertTrue(ev["binary_rebuild"]["ok"])
                self.assertGreaterEqual(ev["binary_rebuild"]["abi_version"], 900)
            finally:
                srv.shutdown()
                srv.server_close()
                orch.close()


if __name__ == "__main__":
    unittest.main()
