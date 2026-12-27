from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.desktop_policy import DesktopPolicyStore
from core.task_run_storage import TaskRunStore
from server.http.common.auth import _owner_principal_id
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage

from .fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent


def test_private_engine_roots_and_foreign_workspace_refused_by_http(tmp_path, monkeypatch):
    state = tmp_path / "rootless-state"
    state.mkdir(mode=0o700)
    (state / "storage").mkdir(mode=0o700)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLAVIK_COMPUTER_BACKEND", "container")
    monkeypatch.setenv("SLAVIK_COMPUTER_CONTAINER_ENGINE", "podman")
    # Неизвестный image должен сохранить fence, не обращаться к engine/registry.
    monkeypatch.setenv("SLAVIK_COMPUTER_CONTAINER_IMAGE", "unqualified-synthetic")
    monkeypatch.setenv("SLAVIK_COMPUTER_CONTAINER_WORKSPACE", "/workspace")
    monkeypatch.setenv("SLAVIK_COMPUTER_ROOTLESS_STATE", str(state))
    monkeypatch.setenv("SLAVIK_COMPUTER_STAGING_SLOT_BYTES", "2097152")
    monkeypatch.setenv("SLAVIK_COMPUTER_STAGING_SLOT_INODES", "64")
    monkeypatch.setenv("SLAVIK_COMPUTER_STAGING_SLOTS", "2")
    for suffix, value in {
        "FILE_BYTES": "1024",
        "TOTAL_BYTES": "4096",
        "ENTRIES": "20",
        "DEPTH": "8",
        "OUTPUT_BYTES": "1024",
    }.items():
        monkeypatch.setenv("SLAVIK_COMPUTER_CAPTURE_" + suffix, value)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    original_connect = sqlite3.connect
    opened = []

    def guarded_connect(database, *args, **kwargs):
        raw = str(database)
        assert not raw.startswith("file:")
        assert raw == ":memory:" or Path(raw).resolve().is_relative_to(tmp_path)
        opened.append(raw)
        return original_connect(database, *args, **kwargs)

    def forbidden_engine(*args, **kwargs):
        raise AssertionError("unqualified image must not contact engine")

    monkeypatch.setattr(sqlite3, "connect", guarded_connect)
    monkeypatch.setattr("subprocess.run", forbidden_engine)
    monkeypatch.setattr("subprocess.Popen", forbidden_engine)

    async def run():
        auth = HttpAuthConfig(
            api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
        )
        app = create_app(
            agent=DummyAgent(),
            auth_config=auth,
            ui_storage=InMemoryUISessionStorage(),
            task_run_store=TaskRunStore(tmp_path / "task-runs.db"),
            desktop_policy_store=DesktopPolicyStore(tmp_path / "desktop.json"),
        )
        pool = app["managed_workspace_pool"]
        own = pool.for_principal(_owner_principal_id(auth))
        foreign = pool.for_principal("synthetic-foreign")
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            response = await client.post("/ui/api/sessions")
            assert response.status == 200
            session_id = (await response.json())["session"]["session_id"]
            headers = {"X-Slavik-Session": session_id}
            for root in (state, state / "storage", foreign.root):
                denied = await client.post(
                    "/ui/api/workspace/root/select",
                    headers=headers,
                    json={"root_path": str(root)},
                )
                assert denied.status == 409, await denied.text()
                assert (await denied.json())["error"]["code"] == "workspace_unavailable"
            allowed = await client.post(
                "/ui/api/workspace/root/select",
                headers=headers,
                json={"root_path": str(own.root)},
            )
            assert allowed.status == 200, await allowed.text()
            assert (await allowed.json())["root_path"] == str(own.root)
            assert await app["ui_hub"].get_workspace_root(session_id) == str(own.root)
        finally:
            await client.close()
        assert not pool.owns(_owner_principal_id(auth), own)

    asyncio.run(run())
    assert opened


def test_file_only_default_roots_and_legacy_selection_without_process_admission(
    tmp_path, monkeypatch
):
    from server.http.app import create_app
    from server.http.common.request_identity import VerifiedAccessClaims
    from shared.identity import principal_id_for_email
    from tests.test_cloudflare_access import StubAccessVerifier

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    persistent_state = tmp_path / "persistent"
    persistent_state.mkdir(mode=0o700)
    (tmp_path / ".run").symlink_to(persistent_state, target_is_directory=True)
    legacy = tmp_path / "sandbox" / "project"
    legacy.mkdir(parents=True)
    (legacy / "historic.txt").write_text("historical bytes")
    monkeypatch.setattr("server.http_api.WORKSPACE_ROOT", legacy)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    for name in (
        "SLAVIK_COMPUTER_BACKEND",
        "SLAVIK_COMPUTER_ROOTLESS_STATE",
        "SLAVIK_COMPUTER_CONTAINER_ENGINE",
        "SLAVIK_COMPUTER_CONTAINER_IMAGE",
    ):
        monkeypatch.delenv(name, raising=False)

    async def run():
        auth = HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            browser_auth_mode="cloudflare",
            cloudflare_access_issuer="https://example.cloudflareaccess.com",
            cloudflare_access_aud="test",
            owner_email="owner@example.com",
        )
        app = create_app(
            auth_config=auth,
            ui_storage=InMemoryUISessionStorage(),
            cloudflare_access_verifier=StubAccessVerifier(
                {
                    who: VerifiedAccessClaims(email=who + "@example.com")
                    for who in ("owner", "member")
                }
            ),
        )
        async with TestClient(TestServer(app)) as client:
            assert app["workspace_execution_startup"]["state"] == "not_configured"
            pool = app["managed_workspace_pool"]
            assert pool is not None
            assert pool.root == persistent_state / "file-workspace-state" / "workspaces"
            expected = {
                who: pool.for_principal(principal_id_for_email(who + "@example.com")).root
                for who in ("owner", "member")
            }
            assert expected["owner"] != expected["member"]
            sessions = {}
            for who in ("owner", "member"):
                headers = {"Cf-Access-Jwt-Assertion": who}
                created = await client.post("/ui/api/sessions", headers=headers)
                assert created.status == 200, await created.text()
                session = (await created.json())["session"]
                sid = session["session_id"]
                sessions[who] = {**headers, "X-Slavik-Session": sid}
                assert session["workspace_root"] == str(expected[who])
                root = await client.get("/ui/api/workspace/root", headers=sessions[who])
                assert root.status == 200
                data = await root.json()
                assert data["managed_root_path"] == str(expected[who])
                assert data["file_operations"] == "managed"
            # Explicit Desktop entry uses the separate displayed default;
            # returning to Agent restores the same protected managed root.
            desktop = await client.post(
                "/ui/api/mode", headers=sessions["owner"], json={"mode": "desktop"}
            )
            assert desktop.status == 200
            assert (await desktop.json())["workspace_root"] == str(legacy)
            actual = await client.get("/ui/api/workspace/root", headers=sessions["owner"])
            desktop_root = await actual.json()
            assert desktop_root["root_path"] == str(legacy)
            assert desktop_root["file_operations"] == "desktop"
            assert desktop_root["managed_root_path"] is None
            denied = await client.post(
                "/ui/api/workspace/root/select",
                headers=sessions["owner"],
                json={"root_path": str(expected["owner"])},
            )
            assert denied.status == 409
            back = await client.post(
                "/ui/api/mode", headers=sessions["owner"], json={"mode": "ask"}
            )
            assert back.status == 200, await back.text()
            assert (await back.json())["workspace_root"] == str(expected["owner"])
            # Foreign managed namespace and legacy owner root both refused.
            for path in (expected["owner"], legacy):
                denied = await client.post(
                    "/ui/api/workspace/root/select",
                    headers=sessions["member"],
                    json={"root_path": str(path)},
                )
                assert denied.status in (400, 409)
            # Selecting existing legacy data does not move it or grant mutation.
            old = await client.post(
                "/ui/api/workspace/root/select",
                headers=sessions["owner"],
                json={"root_path": str(legacy)},
            )
            assert old.status == 200, await old.text()
            status = await client.get("/ui/api/workspace/root", headers=sessions["owner"])
            assert (await status.json())["file_operations"] == "legacy_read_only"
            old_file = await client.get(
                "/ui/api/workspace/file?path=historic.txt", headers=sessions["owner"]
            )
            assert (await old_file.json())["content"] == "historical bytes"
            switch = await client.post(
                "/ui/api/workspace/root/select",
                headers=sessions["owner"],
                json={"root_path": str(expected["owner"])},
            )
            assert switch.status == 200, await switch.text()
            assert (legacy / "historic.txt").read_text() == "historical bytes"
            assert not (expected["owner"] / "historic.txt").exists()

    asyncio.run(run())
