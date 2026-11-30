from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from compute.adaptive_admission import AdaptiveAdmissionController, SystemSignals
from core.orchestrator import OmniEdgeOrchestrator
from p2p.bootstrap import BootstrapManifest, SeedEndpoint, generate_authority_keypair, sign_manifest
from p2p.identity import load_or_create_identity
from p2p.kademlia import KademliaRoutingTable, create_dht_server
from p2p.relay import PeerTransport, RelayServer, create_relay_http_server, derive_x25519_keypair, seal_peer_envelope
from p2p.work_bridge import RelayedWorkDispatcher, RelayedWorkerNode


class TestV210RepairGates(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.priv_hex, self.pub_hex = generate_authority_keypair()
        self.policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_trust01_v29_hmac_identity_migrates_to_ed25519(self) -> None:
        id_dir = self.root / "legacy_id"
        id_dir.mkdir(parents=True, exist_ok=True)
        legacy = {
            "peer_id": "12D3KooWLegacyHMACPeer000000000000000000",
            "public_key_hex": "aa" * 32,
            "private_key_hex": "bb" * 32,
            "created_at": 1700000000.0,
            "rotation_seq": 1,
        }
        (id_dir / "device_identity.json").write_text(json.dumps(legacy), encoding="utf-8")
        migrated = load_or_create_identity(id_dir)
        self.assertEqual(migrated.key_type, "ed25519")
        self.assertEqual(migrated.rotation_seq, 2)
        self.assertEqual(migrated.migrated_from_peer_id, legacy["peer_id"])
        self.assertTrue((id_dir / "device_identity.v29.bak.json").exists())

    def test_join01_startup_auto_discovery_two_fresh_clients_failover_and_reconnect(self) -> None:
        seed1_id = load_or_create_identity(self.root / "seed1")
        seed2_id = load_or_create_identity(self.root / "seed2")
        seed1_tbl = KademliaRoutingTable(seed1_id.peer_id, network_id="omniedge-prod-v1")
        seed2_tbl = KademliaRoutingTable(seed2_id.peer_id, network_id="omniedge-prod-v1")
        srv1 = create_dht_server(seed1_tbl, host="127.0.0.1", port=0)
        srv2 = create_dht_server(seed2_tbl, host="127.0.0.1", port=0)
        p1, p2 = srv1.server_address[1], srv2.server_address[1]
        threading.Thread(target=srv1.serve_forever, daemon=True).start()
        threading.Thread(target=srv2.serve_forever, daemon=True).start()

        now = time.time()
        manifest = sign_manifest(
            BootstrapManifest(
                network_id="omniedge-prod-v1",
                version=1,
                issued_at=now,
                expires_at=now + 3600,
                seeds=(
                    SeedEndpoint(peer_id=seed1_id.peer_id, host="127.0.0.1", port=p1),
                    SeedEndpoint(peer_id=seed2_id.peer_id, host="127.0.0.1", port=p2),
                ),
                signer_id="omniedge-root-v1",
            ),
            self.priv_hex,
        )
        m_bytes = json.dumps(asdict(manifest)).encode("utf-8")

        class _Mirror(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(m_bytes)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        mirror_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Mirror)
        m_port = mirror_srv.server_address[1]
        threading.Thread(target=mirror_srv.serve_forever, daemon=True).start()

        prev_keys = os.environ.get("OMNIEDGE_TRUSTED_KEYS_JSON")
        prev_mirrors = os.environ.get("OMNIEDGE_BOOTSTRAP_MIRRORS")
        os.environ["OMNIEDGE_TRUSTED_KEYS_JSON"] = json.dumps({"omniedge-root-v1": self.pub_hex})
        os.environ["OMNIEDGE_BOOTSTRAP_MIRRORS"] = f"http://127.0.0.1:{m_port}/.well-known/omniedge/bootstrap.json"
        try:
            c1 = OmniEdgeOrchestrator(self.root / "c1", self.policy_path, self.root / "c1/m.db", self.root / "c1/a.jsonl")
            c2 = OmniEdgeOrchestrator(self.root / "c2", self.policy_path, self.root / "c2/m.db", self.root / "c2/a.jsonl")
            try:
                # Wait briefly for background discovery
                for _ in range(25):
                    if c1.p2p_status()["state"] == "online" and c2.p2p_status()["state"] == "online":
                        break
                    time.sleep(0.05)
                self.assertEqual(c1.p2p_status()["state"], "online")
                self.assertEqual(c2.p2p_status()["state"], "online")

                # Disable seed 1 and verify failover + reconnect under same Peer ID
                orig_peer = c1.device_identity.peer_id
                srv1.shutdown()
                srv1.server_close()
                rec = c1.discovery.reconnect()
                self.assertTrue(rec["joined"])
                self.assertEqual(c1.device_identity.peer_id, orig_peer)
                self.assertIn(str(p2), c1.p2p_status()["last_successful_seed"])
            finally:
                c1.close()
                c2.close()
        finally:
            if prev_keys is None:
                os.environ.pop("OMNIEDGE_TRUSTED_KEYS_JSON", None)
            else:
                os.environ["OMNIEDGE_TRUSTED_KEYS_JSON"] = prev_keys
            if prev_mirrors is None:
                os.environ.pop("OMNIEDGE_BOOTSTRAP_MIRRORS", None)
            else:
                os.environ["OMNIEDGE_BOOTSTRAP_MIRRORS"] = prev_mirrors
            mirror_srv.shutdown()
            mirror_srv.server_close()
            try:
                srv1.shutdown()
                srv1.server_close()
            except Exception:
                pass
            srv2.shutdown()
            srv2.server_close()

    def test_relay01_rejects_unauthenticated_and_wrong_recipient(self) -> None:
        relay = RelayServer(max_payload_bytes=4096, max_concurrent=4)
        srv = create_relay_http_server(relay, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # Legacy unauthenticated mailbox disabled (404)
            req_legacy = urllib.request.Request(f"{base}/relay/send", data=b"{}", method="POST")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_legacy, timeout=3)
            self.assertEqual(ctx.exception.code, 404)

            # Unauthenticated /omniedge/relay/poll rejected (401)
            req_unauth = urllib.request.Request(
                f"{base}/omniedge/relay/poll",
                data=json.dumps({"peer_id": "12D3KooWFake"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx2:
                urllib.request.urlopen(req_unauth, timeout=3)
            self.assertEqual(ctx2.exception.code, 401)

            # Wrong recipient cannot drain another peer's frames
            sender = load_or_create_identity(self.root / "s")
            target = load_or_create_identity(self.root / "t")
            other = load_or_create_identity(self.root / "o")
            _, target_x = derive_x25519_keypair(target)
            env = seal_peer_envelope(sender, target.peer_id, target_x, {"hello": "secret"})
            PeerTransport(sender).send_frame(target.peer_id, env, relay_url=f"{base}/omniedge/relay", force_relay=True)
            self.assertEqual(PeerTransport(other).poll_relay(f"{base}/omniedge/relay"), [])
            self.assertEqual(len(PeerTransport(target).poll_relay(f"{base}/omniedge/relay")), 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_work01_end_to_end_relayed_work_verification_and_yield(self) -> None:
        relay = RelayServer()
        relay_srv = create_relay_http_server(relay, host="127.0.0.1", port=0)
        relay_url = f"http://127.0.0.1:{relay_srv.server_address[1]}/omniedge/relay"
        threading.Thread(target=relay_srv.serve_forever, daemon=True).start()

        orch = OmniEdgeOrchestrator(self.root / "coord", self.policy_path, self.root / "coord/m.db", self.root / "coord/a.jsonl")
        try:
            worker_id = load_or_create_identity(self.root / "worker")
            worker_transport = PeerTransport(worker_id)
            worker_token = orch.coordinator.enroll_worker(
                worker_id=worker_id.peer_id,
                owner_id="volunteer-b",
                pool_type="public",
                capabilities=("math_eval",),
                opted_in=True,
            )

            # 1. Submit real bounded math Work task via coordinator
            task = orch.coordinator.submit_task(
                task_id="work-relayed-100",
                owner_id="user-a",
                data_class="shareable",
                workload_type="math_eval",
                payload={"prompt": "solve x**2 - 5*x + 6 = 0"},
                required_capabilities=("math_eval",),
            )
            dispatcher = RelayedWorkDispatcher(orch.coordinator, orch.device_identity, orch.peer_transport)
            worker_node = RelayedWorkerNode(worker_id, worker_transport, opted_in=True)

            # 2. Dispatch over forced relay
            disp = dispatcher.dispatch_to_peer(
                task_id=task.task_id,
                worker_peer_id=worker_id.peer_id,
                worker_token=worker_token,
                worker_x25519_pub_hex=worker_node.x25519_pub_hex,
                relay_url=relay_url,
                force_relay=True,
            )
            self.assertTrue(disp["dispatched"])
            self.assertEqual(disp["transport"], "relayed")

            # 3. Worker polls relay, executes actual expression, and relays E2E result back
            proc = worker_node.process_relay_once(relay_url=relay_url, force_relay=True)
            self.assertEqual(len(proc), 1)
            self.assertTrue(proc[0]["sent"])

            # 4. Coordinator polls relay, independently verifies (385), and commits terminal state
            outcomes = dispatcher.collect_and_verify_from_relay(
                relay_url=relay_url,
                worker_token=worker_token,
                expected_worker_peer_id=worker_id.peer_id,
            )
            self.assertEqual(len(outcomes), 1)
            self.assertTrue(outcomes[0]["accepted"])
            self.assertTrue(outcomes[0]["verified"])
            final_task = orch.coordinator.get_task("work-relayed-100")
            self.assertEqual(final_task.status, "completed")
            self.assertIn("x = 2, x = 3", final_task.result["result"])
            self.assertEqual(final_task.result["transport"], "relayed")

            # 5. Stale/duplicate lease submission rejected
            dup = orch.coordinator.submit_result(worker_id.peer_id, worker_token, "work-relayed-100", 1, {"result": "5050"}, True)
            self.assertFalse(dup)

            # 6. Contribution off by default
            off_worker = RelayedWorkerNode(worker_id, worker_transport, opted_in=False)
            self.assertEqual(off_worker.process_relay_once(relay_url=relay_url), [])

            # 7. Foreground admission yield when CPU busy
            busy_adm = AdaptiveAdmissionController(profile="balanced")
            yield_worker = RelayedWorkerNode(worker_id, worker_transport, opted_in=True, admission=busy_adm)
            res_yield = yield_worker.process_relay_once(
                relay_url=relay_url,
                signals=SystemSignals(user_idle_seconds=5.0, cpu_load_pct=92.0, available_ram_mb=4096, owner_local_task_active=True),
            )
            self.assertTrue(res_yield[0]["yielded"])
        finally:
            orch.close()
            relay_srv.shutdown()
            relay_srv.server_close()
