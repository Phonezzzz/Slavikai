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


def test_rootless_configuration_keeps_existing_file_workspace_without_migration(
    tmp_path, monkeypatch
):
    from core.managed_workspace import ManagedWorkspacePool
    from server.http.app import create_app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    desktop_root = tmp_path / "sandbox" / "project"
    desktop_root.mkdir(parents=True)
    monkeypatch.setattr("server.http_api.WORKSPACE_ROOT", desktop_root)
    rootless_state = tmp_path / "engine"
    rootless_state.mkdir(mode=0o700)
    file_state = tmp_path / ".run" / "file-workspace-state"
    file_state.mkdir(mode=0o700, parents=True)
    auth = HttpAuthConfig(
        api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
    )
    principal = _owner_principal_id(auth)
    previous = ManagedWorkspacePool(file_state / "workspaces", protected_root=file_state)
    file_root = previous.for_principal(principal).root
    (file_root / "saved.txt").write_text("existing files")
    previous.close()
    monkeypatch.setenv("SLAVIK_COMPUTER_BACKEND", "container")
    monkeypatch.setenv("SLAVIK_COMPUTER_CONTAINER_ENGINE", "podman")
    monkeypatch.setenv("SLAVIK_COMPUTER_CONTAINER_IMAGE", "unqualified-synthetic")
    monkeypatch.setenv("SLAVIK_COMPUTER_ROOTLESS_STATE", str(rootless_state))
    monkeypatch.setenv("SLAVIK_COMPUTER_STAGING_SLOT_BYTES", "2097152")
    monkeypatch.setenv("SLAVIK_COMPUTER_STAGING_SLOT_INODES", "64")
    monkeypatch.setenv("SLAVIK_COMPUTER_STAGING_SLOTS", "2")
    for suffix in ("FILE_BYTES", "TOTAL_BYTES", "ENTRIES", "DEPTH", "OUTPUT_BYTES"):
        monkeypatch.setenv("SLAVIK_COMPUTER_CAPTURE_" + suffix, "1024")

    async def verify(*, ambiguous):
        app = create_app(auth_config=auth, ui_storage=InMemoryUISessionStorage())
        pool = app["managed_workspace_pool"]
        assert pool.root == file_state / "workspaces"
        assert pool.execution_state_root == rootless_state
        assert pool.for_principal(principal).root == file_root
        expected = "workspace_migration_required" if ambiguous else "sandbox_execution_unavailable"
        assert app["workspace_execution_startup"]["reason_code"] == expected
        async with TestClient(TestServer(app), headers=TEST_AUTH_HEADERS) as client:
            response = await client.post("/ui/api/sessions")
            assert response.status == 200
            session = (await response.json())["session"]
            headers = {"X-Slavik-Session": session["session_id"]}
            assert session["workspace_root"] == str(file_root)
            read = await client.get("/ui/api/workspace/file?path=saved.txt", headers=headers)
            assert (await read.json())["content"] == "existing files"
            if ambiguous:
                assert app["workspace_execution_probe"]()["reason_code"] == expected
                root = await client.get("/ui/api/workspace/root", headers=headers)
                assert (await root.json())["readonly_root_path"] == str(other_root)
                alias = tmp_path / "inactive-alias"
                alias.symlink_to(other_root, target_is_directory=True)
                selected = await client.post(
                    "/ui/api/workspace/root/select",
                    headers=headers,
                    json={"root_path": str(alias)},
                )
                assert selected.status == 200, await selected.text()
                assert (await selected.json())["root_path"] == str(other_root)
                read = await client.get("/ui/api/workspace/file?path=old.txt", headers=headers)
                assert (await read.json())["content"] == "configured files"
                # An inactive workspace remains read-only even when the owner
                # changes to the host Desktop target. Mode projection must
                # not lend its path to Desktop; switching back restores it.
                desktop = await client.post(
                    "/ui/api/mode", headers=headers, json={"mode": "desktop"}
                )
                assert desktop.status == 200, await desktop.text()
                assert (await desktop.json())["workspace_root"] == str(desktop_root)
                root = await client.get("/ui/api/workspace/root", headers=headers)
                assert (await root.json())["root_path"] == str(desktop_root)
                for protected_root in (rootless_state, other_root, alias):
                    deny = await client.post(
                        "/ui/api/workspace/root/select",
                        headers=headers,
                        json={"root_path": str(protected_root)},
                    )
                    assert deny.status == 409, await deny.text()
                back = await client.post("/ui/api/mode", headers=headers, json={"mode": "ask"})
                assert back.status == 200, await back.text()
                assert (await back.json())["workspace_root"] == str(other_root)
                read = await client.get("/ui/api/workspace/file?path=old.txt", headers=headers)
                assert (await read.json())["content"] == "configured files"
                deny = await client.post(
                    "/ui/api/workspace/root/select",
                    headers=headers,
                    json={"root_path": str(foreign_root)},
                )
                assert deny.status == 409
        assert (file_root / "saved.txt").read_text() == "existing files"

    asyncio.run(verify(ambiguous=False))
    assert not (rootless_state / "workspaces").exists()

    legacy = ManagedWorkspacePool(rootless_state / "workspaces", protected_root=rootless_state)
    other_root = legacy.for_principal(principal).root
    foreign_root = legacy.for_principal("foreign").root
    (other_root / "old.txt").write_text("configured files")
    legacy.close()
    asyncio.run(verify(ambiguous=True))
    assert (other_root / "old.txt").read_text() == "configured files"


def test_retired_rootless_namespace_stays_fenced_across_configuration_changes(
    tmp_path, monkeypatch
):
    from server.http.app import create_app
    from server.http.common.request_identity import VerifiedAccessClaims
    from tests.test_cloudflare_access import StubAccessVerifier

    from .fakes import _session_security_headers

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http_api.WORKSPACE_ROOT", tmp_path / "sandbox" / "project")
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    rootless_state = tmp_path / "old-engine"
    rootless_state.mkdir(mode=0o700)
    new_state = tmp_path / "new-engine"
    new_state.mkdir(mode=0o700)
    outside = tmp_path / "external"
    outside.mkdir()
    for key, value in {
        "BACKEND": "container",
        "CONTAINER_ENGINE": "podman",
        "CONTAINER_IMAGE": "unqualified-synthetic",
        "ROOTLESS_STATE": str(rootless_state),
        "STAGING_SLOT_BYTES": "2097152",
        "STAGING_SLOT_INODES": "64",
        "STAGING_SLOTS": "2",
    }.items():
        monkeypatch.setenv("SLAVIK_COMPUTER_" + key, value)
    for suffix in ("FILE_BYTES", "TOTAL_BYTES", "ENTRIES", "DEPTH", "OUTPUT_BYTES"):
        monkeypatch.setenv("SLAVIK_COMPUTER_CAPTURE_" + suffix, "1024")

    auth = HttpAuthConfig(
        api_token=TEST_API_TOKEN,
        browser_auth_mode="cloudflare",
        cloudflare_access_issuer="https://example.cloudflareaccess.com",
        cloudflare_access_aud="test",
        owner_email="owner@example.com",
    )

    def make_app():
        return create_app(
            auth_config=auth,
            ui_storage=InMemoryUISessionStorage(),
            cloudflare_access_verifier=StubAccessVerifier(
                {
                    "owner": VerifiedAccessClaims(email="owner@example.com"),
                    "member": VerifiedAccessClaims(email="member@example.com"),
                }
            ),
        )

    async def open_session(client, who):
        headers = {"Cf-Access-Jwt-Assertion": who, "Sec-Fetch-Site": "same-origin"}
        response = await client.post("/ui/api/sessions", headers=headers)
        assert response.status == 200, await response.text()
        session = (await response.json())["session"]
        headers["X-Slavik-Session"] = session["session_id"]
        return headers, Path(session["workspace_root"])

    async def select(client, headers, path):
        return await client.post(
            "/ui/api/workspace/root/select", headers=headers, json={"root_path": str(path)}
        )

    async def verify():
        async with TestClient(TestServer(make_app())) as client:
            owner, old_owner_root = await open_session(client, "owner")
            member, old_member_root = await open_session(client, "member")
            assert old_owner_root.parent == rootless_state / "workspaces"
            assert old_member_root.parent == rootless_state / "workspaces"
            for who, root in (("owner", old_owner_root), ("member", old_member_root)):
                (root / "private.txt").write_text(who)
                (root / "private-directory").mkdir()
        for config in (None, new_state):
            if config is None:
                for key in ("BACKEND", "CONTAINER_ENGINE", "CONTAINER_IMAGE", "ROOTLESS_STATE"):
                    monkeypatch.delenv("SLAVIK_COMPUTER_" + key)
                for key in (
                    "STAGING_SLOT_BYTES",
                    "STAGING_SLOT_INODES",
                    "STAGING_SLOTS",
                    "CAPTURE_FILE_BYTES",
                    "CAPTURE_TOTAL_BYTES",
                    "CAPTURE_ENTRIES",
                    "CAPTURE_DEPTH",
                    "CAPTURE_OUTPUT_BYTES",
                ):
                    monkeypatch.delenv("SLAVIK_COMPUTER_" + key)
            else:
                for key, value in {
                    "BACKEND": "container",
                    "CONTAINER_ENGINE": "podman",
                    "CONTAINER_IMAGE": "unqualified-synthetic",
                    "ROOTLESS_STATE": str(config),
                    "STAGING_SLOT_BYTES": "2097152",
                    "STAGING_SLOT_INODES": "64",
                    "STAGING_SLOTS": "2",
                }.items():
                    monkeypatch.setenv("SLAVIK_COMPUTER_" + key, value)
                for suffix in ("FILE_BYTES", "TOTAL_BYTES", "ENTRIES", "DEPTH", "OUTPUT_BYTES"):
                    monkeypatch.setenv("SLAVIK_COMPUTER_CAPTURE_" + suffix, "1024")
            async with TestClient(TestServer(make_app())) as client:
                for who, own, foreign in (
                    ("owner", old_owner_root, old_member_root),
                    ("member", old_member_root, old_owner_root),
                ):
                    headers, current = await open_session(client, who)
                    assert current != own
                    profile = "yolo" if who == "owner" else "index"
                    policy = {"profile": profile}
                    if profile == "yolo":
                        policy.update({"yolo_confirm": True, "yolo_confirm_text": "YOLO"})
                    security = await client.post(
                        "/ui/api/session/security",
                        headers=await _session_security_headers(client, headers),
                        json={"policy": policy},
                    )
                    assert security.status == 200, await security.text()
                    assert (await select(client, headers, foreign)).status == 409
                    browse = await client.get(
                        "/ui/api/workspace/browse", headers=headers, params={"path": str(foreign)}
                    )
                    assert browse.status == 400
                    if who == "member":
                        assert (await select(client, headers, outside)).status == 409
                    if who == "owner":
                        security = await client.post(
                            "/ui/api/session/security",
                            headers=await _session_security_headers(client, headers),
                            json={"policy": {"profile": "sandbox"}},
                        )
                        assert security.status == 200, await security.text()
                    result = await select(client, headers, own)
                    assert result.status == 200, await result.text()
                    read = await client.get(
                        "/ui/api/workspace/file?path=private.txt", headers=headers
                    )
                    assert read.status == 200, await read.text()
                    assert (await read.json())["content"] == who
                    if who == "owner":
                        # The remembered state can be older than the active
                        # configuration. It is still never a host target.
                        desktop = await client.post(
                            "/ui/api/mode", headers=headers, json={"mode": "desktop"}
                        )
                        assert desktop.status == 200, await desktop.text()
                        assert (await desktop.json())["workspace_root"] == str(
                            tmp_path / "sandbox" / "project"
                        )
                        assert (await select(client, headers, own)).status == 409
                        back = await client.post(
                            "/ui/api/mode", headers=headers, json={"mode": "ask"}
                        )
                        assert back.status == 200, await back.text()
                        assert (await back.json())["workspace_root"] == str(own)
        assert (old_owner_root / "private.txt").read_text() == "owner"
        assert (old_member_root / "private.txt").read_text() == "member"

    asyncio.run(verify())
