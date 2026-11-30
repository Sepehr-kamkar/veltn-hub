"""Tests for hardened container manifests and HMAC-signed distributed node sync."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.node_sync import DistributedNodeSync, PeerNode, SignedEnvelope
from core.policy import DeploymentPolicy
from firewall.supervisor import IndependentSupervisor, SupervisorViolation
from memory.sqlite_memory import SQLiteMemoryEngine


class TestDistributedAndContainer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(
            workspace_root=str(self.base),
            allow_network=True,
            allowed_domains=("node-b.internal",),
        )
        self.sup_a = IndependentSupervisor(self.policy, self.base / "audit_a.jsonl")
        self.sup_b = IndependentSupervisor(self.policy, self.base / "audit_b.jsonl")
        self.mem_a = SQLiteMemoryEngine(self.base / "mem_a.db")
        self.mem_b = SQLiteMemoryEngine(self.base / "mem_b.db")

    def tearDown(self) -> None:
        self.mem_a.close()
        self.mem_b.close()
        self.tmpdir.cleanup()

    def test_signed_node_sync_and_tamper_replay_protections(self) -> None:
        secret = "super-secret-peer-key-32bytes!!"
        sync_a = DistributedNodeSync("node-a", self.sup_a, self.mem_a, max_skew_seconds=60)
        sync_b = DistributedNodeSync("node-b", self.sup_b, self.mem_b, max_skew_seconds=60)

        sync_a.enroll_peer(PeerNode("node-b", "https://node-b.internal:8787", secret))
        sync_b.enroll_peer(PeerNode("node-a", "https://node-b.internal:8787", secret))

        # Unapproved domain blocked by Supervisor
        with self.assertRaises(SupervisorViolation):
            sync_a.enroll_peer(PeerNode("rogue", "https://rogue.example.com", secret))

        self.mem_a.add("skill", "Edge Quantization", "Use 4-bit GGUF on 4GB RAM", importance=0.9)
        env = sync_a.create_skill_sync_envelope("node-b")

        # Valid signed envelope accepted
        imported = sync_b.ingest_signed_envelope(env, now=env.timestamp + 5)
        self.assertEqual(imported, 1)
        self.assertEqual(self.mem_b.count("skill"), 1)

        # Tampered signature rejected
        bad_sig = SignedEnvelope(env.sender_id, env.timestamp, env.payload, "0" * 64)
        with self.assertRaises(PermissionError):
            sync_b.ingest_signed_envelope(bad_sig, now=env.timestamp + 5)

        # Replay outside time window rejected
        with self.assertRaises(PermissionError):
            sync_b.ingest_signed_envelope(env, now=env.timestamp + 300)

    def test_container_manifests_enforce_non_root_and_limits(self) -> None:
        dockerfile = (ROOT_DIR / "Dockerfile").read_text(encoding="utf-8")
        compose = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("USER omniedge", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("HOME=/home/omniedge", compose)
        self.assertIn("no-new-privileges:true", compose)
        self.assertIn("memory: 2048M", compose)
        self.assertIn("127.0.0.1:8787:8787", compose)


if __name__ == "__main__":
    unittest.main(verbosity=2)
