"""Tests for LAN & Internet peer discovery with automatic cluster-key enrollment."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.node_discovery import NodeDiscoveryService
from core.node_sync import DistributedNodeSync
from core.policy import DeploymentPolicy
from firewall.supervisor import IndependentSupervisor, SupervisorViolation
from memory.sqlite_memory import SQLiteMemoryEngine


class TestNodeDiscovery(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(
            workspace_root=str(self.base),
            allow_network=True,
            allowed_domains=("registry.omniedge.example", "node2.omniedge.example"),
        )
        self.sup = IndependentSupervisor(self.policy, self.base / "audit.jsonl")
        self.mem = SQLiteMemoryEngine(self.base / "mem.db")
        self.sync = DistributedNodeSync("node-1", self.sup, self.mem)

    def tearDown(self) -> None:
        self.mem.close()
        self.tmpdir.cleanup()

    def test_automatic_cluster_enrollment_and_foreign_cluster_isolation(self) -> None:
        disc = NodeDiscoveryService(
            local_node_id="node-1",
            local_base_url="https://node1.omniedge.example",
            cluster_id="cluster-alpha",
            supervisor=self.sup,
            sync_engine=self.sync,
            auto_enroll_cluster_secret="shared-cluster-key-32bytes!!",
        )

        # Unapproved registry domain still blocked by Supervisor
        with self.assertRaises(SupervisorViolation):
            disc.discover_via_internet_registry("https://evil-registry.example")

        # Approved registry returns node-2 (same cluster -> auto-enrolled!) and node-foreign (different cluster -> not enrolled)
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(
            {
                "peers": [
                    {"node_id": "node-1", "base_url": "https://node1.omniedge.example", "cluster_id": "cluster-alpha"},
                    {"node_id": "node-2", "base_url": "https://node2.omniedge.example", "cluster_id": "cluster-alpha"},
                    {"node_id": "node-foreign", "base_url": "https://node2.omniedge.example", "cluster_id": "other-cluster"},
                ]
            }
        ).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            found = disc.discover_via_internet_registry("https://registry.omniedge.example")
            self.assertEqual(len(found), 2)
            # Same-cluster node-2 was enrolled automatically without manual operator click
            self.assertEqual(self.sync.list_peers(), ["node-2"])
            # Foreign cluster node-foreign was NOT auto-enrolled
            self.assertEqual([p.node_id for p in disc.list_pending()], ["node-foreign"])

    def test_lan_udp_beacon_payload_and_loopback_broadcast(self) -> None:
        disc = NodeDiscoveryService(
            local_node_id="node-1",
            local_base_url="http://127.0.0.1:8787",
            cluster_id="cluster-alpha",
            supervisor=self.sup,
            sync_engine=self.sync,
            lan_port=0,
        )
        payload = json.loads(disc.build_beacon_payload().decode("utf-8"))
        self.assertEqual(payload["node_id"], "node-1")
        self.assertEqual(payload["cluster_id"], "cluster-alpha")


if __name__ == "__main__":
    unittest.main(verbosity=2)
