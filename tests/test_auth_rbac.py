"""Tests for PBKDF2-SHA256 authentication, RBAC roles (user, admin, master_admin), and UI route enforcement."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.orchestrator import OmniEdgeOrchestrator
from core.policy import DeploymentPolicy
from firewall.auth import AuthManager
from ui.server import create_server


class TestAuthAndRBAC(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.policy = DeploymentPolicy(workspace_root=str(self.base), allow_network=False)
        self.policy_path = self.base / "deployment_policy.json"
        self.policy.to_json_file(self.policy_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_auth_manager_pbkdf2_sessions_and_last_master_protection(self) -> None:
        auth = AuthManager(self.base / "auth.db")
        try:
            auth.create_user("master1", "MasterPass#2026", role="master_admin")
            auth.create_user("alice", "AlicePass#2026", role="user")

            self.assertIsNone(auth.login("master1", "wrong-password"))
            tok_master, u_master = auth.login("master1", "MasterPass#2026")
            self.assertEqual(u_master.role, "master_admin")
            self.assertEqual(auth.authenticate_token(tok_master).username, "master1")

            # Cannot delete the last master_admin
            with self.assertRaises(PermissionError):
                auth.delete_user("master1")

            self.assertTrue(auth.delete_user("alice"))
            auth.logout(tok_master)
            self.assertIsNone(auth.authenticate_token(tok_master))
        finally:
            auth.close()

    def test_http_rbac_enforces_user_admin_and_master_admin_roles(self) -> None:
        orch = OmniEdgeOrchestrator(
            self.base,
            self.policy_path,
            self.base / "memory.db",
            self.base / "audit.jsonl",
        )
        orch.auth.create_user("master", "MasterPass#2026", role="master_admin")
        orch.auth.create_user("stduser", "UserPass#2026", role="user")

        server = create_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def call(method: str, path: str, body: dict | None = None, token: str | None = None) -> tuple[int, dict]:
                headers = {"Content-Type": "application/json"}
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(body).encode("utf-8") if body is not None else None,
                    headers=headers,
                    method=method,
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            # Unauthenticated request to protected route -> 401
            code_unauth, _ = call("POST", "/api/query", {"prompt": "hi"})
            self.assertEqual(code_unauth, 401)

            # Login as standard user -> can chat, cannot access admin/users or policy update (403)
            _, u_login = call("POST", "/api/auth/login", {"username": "stduser", "password": "UserPass#2026"})
            u_tok = u_login["token"]
            code_chat, _ = call("POST", "/api/query", {"prompt": "Hello", "is_offline": True}, token=u_tok)
            self.assertEqual(code_chat, 200)
            code_forbidden, _ = call("GET", "/api/admin/users", token=u_tok)
            self.assertEqual(code_forbidden, 403)

            # Login as master_admin -> can create new admin user & update policy
            _, m_login = call("POST", "/api/auth/login", {"username": "master", "password": "MasterPass#2026"})
            m_tok = m_login["token"]
            code_create, _ = call(
                "POST",
                "/api/admin/users",
                {"username": "sec_admin", "password": "AdminPass#2026", "role": "admin"},
                token=m_tok,
            )
            self.assertEqual(code_create, 200)
            code_list, list_data = call("GET", "/api/admin/users", token=m_tok)
            self.assertEqual(code_list, 200)
            self.assertEqual(len(list_data["users"]), 3)
        finally:
            server.shutdown()
            server.server_close()
            orch.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
