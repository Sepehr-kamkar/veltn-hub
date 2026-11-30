"""Veltn Core v32.0.0 — Unit tests for A2A (Agent2Agent /.well-known/agent.json), Engram O(1) Lookup & ThinkPRM Process Reward Verifier."""

from __future__ import annotations

import http.server
import json
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path

from core.veltn_a2a_engram_prm import VeltnA2AProtocol, VeltnEngramLookup, VeltnProcessRewardVerifier
from core.version import VERSION


class _MockA2AHandler(http.server.BaseHTTPRequestHandler):
    proto = VeltnA2AProtocol()

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/.well-known/agent.json":
            host = self.headers.get("Host", "127.0.0.1")
            self._send(200, self.proto.get_agent_card(host_url=f"http://{host}"))
            return
        self._send(404, {})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/a2a":
            self._send(200, self.proto.handle_jsonrpc(body, executor_fn=lambda t: f"A2A_DONE: {t}"))
            return
        self._send(404, {})


class TestVeltnA2AEngramPRMv32(unittest.TestCase):
    def test_version_and_a2a_agent_card_discovery_and_task_lifecycle(self) -> None:
        self.assertGreaterEqual(int(VERSION.split(".")[0]), 1)
        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockA2AHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            card = VeltnA2AProtocol.discover_remote_agent(f"http://127.0.0.1:{port}")
            self.assertEqual(card["name"], "Veltn Sovereign AI")
            self.assertEqual(card["protocolVersion"], "1.0")
            self.assertGreaterEqual(len(card["skills"]), 5)

            resp = VeltnA2AProtocol.delegate_task(card["url"], "Build a fast Python parser")
            self.assertEqual(resp["result"]["status"]["state"], "completed")
            self.assertIn("A2A_DONE: Build a fast Python parser", resp["result"]["artifacts"][0]["parts"][0]["text"])

            # Verify tasks/get & tasks/cancel lifecycle
            tid = resp["result"]["id"]
            got = _MockA2AHandler.proto.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": tid}})
            self.assertEqual(got["result"]["id"], tid)
            can = _MockA2AHandler.proto.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": {"id": tid}})
            self.assertEqual(can["result"]["status"]["state"], "canceled")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_engram_o1_conditional_lookup_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            eng = VeltnEngramLookup(d)
            r = eng.learn_engram("Veltn default server port", "Veltn runs on http://127.0.0.1:8787 by default.", confidence=0.98)
            self.assertTrue(r["ok"])

            # Re-open from disk and test O(1) lookup
            eng2 = VeltnEngramLookup(d)
            hits = eng2.lookup_o1("What is the Veltn default server port?")
            self.assertTrue(hits)
            self.assertIn("8787", hits[0]["value"])
            self.assertLess(hits[0]["lookup_ms"], 5.0)

    def test_thinkprm_selects_verified_runnable_candidate_over_broken_one(self) -> None:
        prm = VeltnProcessRewardVerifier()
        bad_cand = "Here is code:\n```python\nprint(1 / 0)\n```\nTODO: fix [لینک]"
        good_cand = "Here is the verified Python factorial calculation:\n```python\nimport math\nprint(math.factorial(5))\n```\nOutput is 120."
        res = prm.select_best_candidate("Write Python factorial code", [bad_cand, good_cand])
        self.assertTrue(res["ok"])
        self.assertEqual(res["best_index"], 1)
        self.assertTrue(res["code_verified"])
        self.assertGreater(res["evaluations"][0]["total_score"], res["evaluations"][1]["total_score"])


if __name__ == "__main__":
    unittest.main()
