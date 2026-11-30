from __future__ import annotations

import json
import os
import random
import stat
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import asdict, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from compute.coordinator import ComputeCoordinator
from core.orchestrator import OmniEdgeOrchestrator
from p2p import manifest_cli
from p2p.bootstrap import (
    BootstrapClient,
    BootstrapManifest,
    OfflineBlockedError,
    RelayEndpoint,
    SeedEndpoint,
    generate_authority_keypair,
    is_literal_ip,
    sign_manifest,
    verify_manifest,
)
from p2p.identity import load_or_create_identity, rotate_identity
from p2p.kademlia import (
    OMNIEDGE_KAD_PROTOCOL,
    DhtClient,
    KademliaRoutingTable,
    PeerContact,
    create_dht_server,
    create_signed_hint,
    verify_signed_hint,
)
from p2p.relay import (
    PeerTransport,
    RelayServer,
    create_relay_http_server,
    derive_x25519_keypair,
    open_peer_envelope,
    seal_peer_envelope,
)
from ui.server import create_server


class TestV29P2P(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.priv_hex, self.pub_hex = generate_authority_keypair()
        self.trusted_keys = {"omniedge-root-v1": self.pub_hex}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_persistent_device_identity_and_rotation(self) -> None:
        d = self.root / "id_dir"
        ident1 = load_or_create_identity(d)
        self.assertTrue(ident1.peer_id.startswith("12D3KooW"))
        self.assertEqual(ident1.key_type, "ed25519")
        self.assertEqual(ident1.rotation_seq, 1)

        id_file = d / "device_identity.json"
        if os.name != "nt":
            mode = stat.S_IMODE(os.stat(id_file).st_mode)
            self.assertEqual(mode, 0o600)

        ident2 = load_or_create_identity(d)
        self.assertEqual(ident1.peer_id, ident2.peer_id)
        self.assertEqual(ident1.public_key_hex, ident2.public_key_hex)

        rotated = rotate_identity(d)
        self.assertEqual(rotated.rotation_seq, 2)
        self.assertNotEqual(rotated.peer_id, ident1.peer_id)

    def test_bootstrap_manifest_signing_dns_free_and_mirror_fetch(self) -> None:
        now = time.time()
        manifest = BootstrapManifest(
            network_id="omniedge-prod-v1",
            version=2,
            issued_at=now,
            expires_at=now + 3600,
            seeds=(
                SeedEndpoint(peer_id="12D3KooWSeedA", host="198.51.100.10", port=41001),
                SeedEndpoint(peer_id="12D3KooWSeedB", host="2001:db8::10", port=41001),
                SeedEndpoint(peer_id="12D3KooWSeedDNS", host="bootstrap.example.com", port=41001),
            ),
            relays=(RelayEndpoint(peer_id="12D3KooWRelay1", endpoint="https://relay.example.com/omniedge/relay", dns_free=False),),
            signer_id="omniedge-root-v1",
        )
        signed = sign_manifest(manifest, self.priv_hex)
        ok, reason = verify_manifest(signed, self.trusted_keys, min_version=2, expected_network_id="omniedge-prod-v1")
        self.assertTrue(ok, reason)

        # Reject stale version, wrong network, expired, tampered, revoked
        self.assertFalse(verify_manifest(signed, self.trusted_keys, min_version=3)[0])
        self.assertFalse(verify_manifest(signed, self.trusted_keys, expected_network_id="omniedge-dev-v1")[0])
        self.assertFalse(verify_manifest(signed, self.trusted_keys, now=now + 4000)[0])
        self.assertFalse(verify_manifest(signed, self.trusted_keys, revoked_signers={"omniedge-root-v1"})[0])
        tampered = replace(signed, version=99)
        self.assertFalse(verify_manifest(tampered, self.trusted_keys)[0])

        # DNS-free filter keeps only literal IPv4/IPv6
        client = BootstrapClient(self.root / "boot", self.trusted_keys, network_id="omniedge-prod-v1")
        eligible = client.get_eligible_seeds(bundled_manifest=signed, strict_dns_free=True)
        self.assertEqual([s.host for s in eligible], ["198.51.100.10", "2001:db8::10"])
        self.assertTrue(is_literal_ip("198.51.100.10"))
        self.assertTrue(is_literal_ip("2001:db8::10"))
        self.assertFalse(is_literal_ip("bootstrap.example.com"))

        payload = json.dumps(asdict(signed)).encode("utf-8")

        class _MirrorHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/.well-known/omniedge/bootstrap.json":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MirrorHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            fetched = client.fetch_from_mirror(f"http://127.0.0.1:{port}/.well-known/omniedge/bootstrap.json")
            self.assertEqual(fetched.version, 2)
            cached = client.load_cached_state()
            self.assertEqual(cached["manifest"]["version"], 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_manifest_cli_generate_verify_rotate(self) -> None:
        out_file = self.root / "bootstrap.json"
        rc = manifest_cli.main([
            "generate",
            "--network-id", "omniedge-prod-v1",
            "--version", "1",
            "--signer-id", "omniedge-root-v1",
            "--seed", "198.51.100.20:41001",
            "--relay", "https://relay.example.com/omniedge/relay",
            "--signing-private-key", self.priv_hex,
            "--out", str(out_file),
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(manifest_cli.main(["verify", str(out_file), "--public-key", self.pub_hex]), 0)
        self.assertEqual(manifest_cli.main(["rotate", str(out_file), "--signing-private-key", self.priv_hex]), 0)
        rotated = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(rotated["version"], 2)

    def test_offline_mode_blocks_p2p_but_preserves_local_work(self) -> None:
        ident = load_or_create_identity(self.root / "off_id")
        client = BootstrapClient(self.root / "off_boot", self.trusted_keys)
        with self.assertRaises(OfflineBlockedError):
            client.fetch_from_mirror("http://127.0.0.1:1/.well-known/omniedge/bootstrap.json", is_offline=True)
        with self.assertRaises(OfflineBlockedError):
            client.get_eligible_seeds(is_offline=True)

        table = KademliaRoutingTable(ident.peer_id)
        dht_client = DhtClient(ident, table)
        with self.assertRaises(OfflineBlockedError):
            dht_client.join_via_seeds([], "127.0.0.1", 41001, is_offline=True)

        transport = PeerTransport(ident)
        with self.assertRaises(OfflineBlockedError):
            transport.send_frame("12D3KooWTarget", {"hello": 1}, is_offline=True)

        policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"
        orch = OmniEdgeOrchestrator(
            root_dir=self.root,
            policy_path=policy_path,
            db_path=self.root / "mem.db",
            audit_log_path=self.root / "audit.jsonl",
        )
        try:
            plan = orch.run_autonomous_goal("Calculate the sum of the first 100 positive integers and return the result", owner_id="u1")
            self.assertTrue(plan.completed)
            self.assertIn("5050", plan.result_output)
        finally:
            orch.close()

    def test_kademlia_dht_seed_failover_hints_and_withdrawal(self) -> None:
        self.assertEqual(OMNIEDGE_KAD_PROTOCOL, "/omniedge/kad/1.0.0")
        seed_id = load_or_create_identity(self.root / "seed_id")
        node_id = load_or_create_identity(self.root / "node_id")
        seed_table = KademliaRoutingTable(seed_id.peer_id, network_id="omniedge-prod-v1")
        seed_srv = create_dht_server(seed_table, host="127.0.0.1", port=0)
        seed_port = seed_srv.server_address[1]
        threading.Thread(target=seed_srv.serve_forever, daemon=True).start()

        try:
            node_table = KademliaRoutingTable(node_id.peer_id, network_id="omniedge-prod-v1")
            dht_client = DhtClient(node_id, node_table)
            res = dht_client.join_via_seeds(
                [
                    SeedEndpoint(peer_id="12D3KooWDeadSeed", host="127.0.0.1", port=1),
                    SeedEndpoint(peer_id=seed_id.peer_id, host="127.0.0.1", port=seed_port),
                ],
                local_host="127.0.0.1",
                local_port=41999,
            )
            self.assertTrue(res["joined"])
            self.assertEqual(len(seed_table.find_closest(node_id.peer_id, k=5)), 1)

            hint = create_signed_hint(node_id, "omniedge-prod-v1", ("cpu", "math_eval"), "127.0.0.1", 41999, seq=1)
            ok, _ = verify_signed_hint(hint, expected_network_id="omniedge-prod-v1")
            self.assertTrue(ok)
            self.assertTrue(seed_table.put_hint(hint)[0])
            self.assertEqual(len(seed_table.get_active_hints(capability="math_eval")), 1)

            # Tampered signature rejected
            bad_hint = replace(hint, host="203.0.113.99")
            self.assertFalse(verify_signed_hint(bad_hint, expected_network_id="omniedge-prod-v1")[0])

            dev_hint = create_signed_hint(node_id, "omniedge-dev-v1", ("cpu",), "127.0.0.1", 41999, seq=2)
            self.assertFalse(seed_table.put_hint(dev_hint)[0])

            seed_table.withdraw_hint(node_id.peer_id)
            self.assertEqual(len(seed_table.get_active_hints()), 0)
        finally:
            seed_srv.shutdown()
            seed_srv.server_close()

    def test_forced_relay_e2e_encrypted_exchange(self) -> None:
        relay = RelayServer(max_payload_bytes=262144, max_concurrent=16)
        relay_srv = create_relay_http_server(relay, host="127.0.0.1", port=0)
        relay_port = relay_srv.server_address[1]
        relay_url = f"http://127.0.0.1:{relay_port}/omniedge/relay"
        threading.Thread(target=relay_srv.serve_forever, daemon=True).start()

        try:
            req_id = load_or_create_identity(self.root / "req_id")
            wrk_id = load_or_create_identity(self.root / "wrk_id")
            _, wrk_x_pub = derive_x25519_keypair(wrk_id)
            transport_req = PeerTransport(req_id)
            transport_wrk = PeerTransport(wrk_id)

            secret_msg = {"task_id": "task-relay-001", "secret_note": "PRIVATE_WORK_PAYLOAD"}
            envelope = seal_peer_envelope(req_id, wrk_id.peer_id, wrk_x_pub, secret_msg)
            self.assertNotIn("PRIVATE_WORK_PAYLOAD", json.dumps(envelope))

            send_res = transport_req.send_frame(
                wrk_id.peer_id,
                envelope,
                direct_url="http://127.0.0.1:1/unreachable",
                relay_url=relay_url,
                force_relay=True,
            )
            self.assertEqual(send_res["transport"], "relayed")

            # Authenticated poll succeeds for recipient
            frames = transport_wrk.poll_relay(relay_url)
            self.assertEqual(len(frames), 1)
            opened = open_peer_envelope(wrk_id, frames[0], expected_sender_peer_id=req_id.peer_id)
            self.assertEqual(opened["secret_note"], "PRIVATE_WORK_PAYLOAD")
        finally:
            relay_srv.shutdown()
            relay_srv.server_close()

    def test_100_node_dht_simulation_with_churn_and_outages(self) -> None:
        rng = random.Random(2026)
        nodes = []
        tables: dict[str, KademliaRoutingTable] = {}
        for i in range(100):
            ident = load_or_create_identity(self.root / f"sim_{i}")
            tbl = KademliaRoutingTable(ident.peer_id, network_id="omniedge-prod-v1", max_peers=256)
            nodes.append(ident)
            tables[ident.peer_id] = tbl

        base_now = time.time()
        t0 = time.perf_counter()
        for idx, ident in enumerate(nodes):
            caps = ("cpu", "math_eval") if idx % 2 == 0 else ("gpu", "csv_summary")
            hint = create_signed_hint(ident, "omniedge-prod-v1", caps, "198.51.100.1", 41000 + idx, seq=1, ttl_seconds=300.0)
            for peer in rng.sample(nodes, 8):
                tables[peer.peer_id].upsert_peer(PeerContact(peer_id=ident.peer_id, host="198.51.100.1", port=41000 + idx, public_key_hex=ident.public_key_hex))
                tables[peer.peer_id].put_hint(hint, now=base_now)
        discovery_ms = (time.perf_counter() - t0) * 1000.0

        churned = {n.peer_id for n in nodes[:20]}
        for pid in churned:
            for tbl in tables.values():
                tbl.withdraw_hint(pid)

        expired_hint = create_signed_hint(nodes[25], "omniedge-prod-v1", ("gpu",), "198.51.100.1", 41025, seq=2, ttl_seconds=1.0)
        tables[nodes[0].peer_id].put_hint(expired_hint, now=base_now)

        active = tables[nodes[0].peer_id].get_active_hints(now=base_now + 10.0)
        active_ids = {h.peer_id for h in active}
        self.assertTrue(active_ids.isdisjoint(churned))
        self.assertNotIn(nodes[25].peer_id, active_ids)
        self.assertGreater(len(tables[nodes[0].peer_id].find_closest(nodes[50].peer_id, k=10)), 0)
        self.assertLess(discovery_ms, 10000.0)

    def test_ui_p2p_endpoints(self) -> None:
        policy_path = Path(__file__).resolve().parents[1] / "deployment_policy.json"
        orch = OmniEdgeOrchestrator(
            root_dir=self.root,
            policy_path=policy_path,
            db_path=self.root / "ui_mem.db",
            audit_log_path=self.root / "ui_audit.jsonl",
        )
        token, _ = orch.auth.bootstrap_master_admin("admin", "StrongPass!2026")
        srv = create_server(orch, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/p2p/status",
                headers={"Authorization": f"Bearer {token}"},
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                status = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(status["kad_protocol"], OMNIEDGE_KAD_PROTOCOL)
            self.assertFalse(status["public_contribution_default"])

            req_peers = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/p2p/peers",
                headers={"Authorization": f"Bearer {token}"},
            )
            with urllib.request.urlopen(req_peers, timeout=3) as resp:
                peers = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(peers["self_peer_id"], status["peer_id"])
        finally:
            srv.shutdown()
            srv.server_close()
            orch.close()
