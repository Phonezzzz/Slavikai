"""Independent regressions: restoring connected state must not revive backend effects."""

import asyncio

from aiohttp.test_utils import TestClient, TestServer

import server.http_api as api
from config.http_server_config import HttpAuthConfig
from server.http.app import create_app
from server.http.common.trace_views import _extract_files_from_tool_calls
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage
from shared.project_pin import ProjectPin


def test_connected_download_never_reads_backend_workspace(tmp_path, monkeypatch):
    root = tmp_path / "local-server-root"
    root.mkdir()
    (root / "demo.txt").write_text("SYNTHETIC-SERVER-CONTENT")
    monkeypatch.setattr(api, "WORKSPACE_ROOT", root)
    monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
    store = InMemoryUISessionStorage()

    async def run():
        hub = UIHub(storage=store, legacy_principal_id="local_unauth")
        sid = await hub.create_session("local_unauth", connected_pin=ProjectPin("home", "a" * 64))
        paths = _extract_files_from_tool_calls(
            [{"tool": "workspace_write", "ok": True, "args": {"path": "demo.txt"}}]
        )
        assert paths == ["demo.txt"]
        await hub.merge_session_files(sid, paths)
        app = create_app(
            ui_storage=store, auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True)
        )
        assert app["connected_only"] is True
        from server.http.handlers.sessions import _workspace_root_for_session

        actual = await _workspace_root_for_session(app["ui_hub"], sid)
        assert actual.is_relative_to(tmp_path)
        actual.mkdir(parents=True, exist_ok=True)
        (actual / "demo.txt").write_text("SYNTHETIC-SERVER-CONTENT")
        async with TestClient(TestServer(app)) as client:
            r = await client.get(f"/ui/api/sessions/{sid}/files/download?path=demo.txt")
            body = await r.text()
            assert "SYNTHETIC-SERVER-CONTENT" not in body and r.status != 200

    asyncio.run(run())


def test_connected_legacy_pending_import_never_resumes_server(tmp_path, monkeypatch):
    calls = []

    async def clone(**kwargs):
        calls.append(kwargs)
        return False, "synthetic refusal"

    monkeypatch.setattr("server.http.handlers.decision._clone_github_repository", clone)
    monkeypatch.setattr(
        "server.http.handlers.decision._resolve_github_target",
        lambda *args, **kwargs: (tmp_path / "import", "import"),
    )

    async def run():
        store = InMemoryUISessionStorage()
        hub = UIHub(storage=store, legacy_principal_id="local_unauth")
        sid = await hub.create_session("local_unauth")
        await hub.create_session("local_unauth", connected_pin=ProjectPin("home", "a" * 64))
        await hub.set_session_decision(
            sid,
            {
                "id": "synthetic-project-import",
                "kind": "approval",
                "decision_type": "tool_approval",
                "status": "pending",
                "blocking": True,
                "reason": "approval_required",
                "summary": "GitHub import",
                "proposed_action": {},
                "options": [],
                "default_option_id": None,
                "context": {
                    "session_id": sid,
                    "source_endpoint": "project.command",
                    "resume_payload": {
                        "source_request": {
                            "command": "github_import",
                            "args": "https://github.com/example/repo",
                        },
                        "user_message_id": None,
                    },
                },
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "resolved_at": None,
            },
        )
        app = create_app(
            ui_storage=store, auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True)
        )
        assert app["connected_only"] is True
        async with TestClient(TestServer(app)) as client:
            r = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": sid, "Origin": str(client.make_url("/")).rstrip("/")},
                json={
                    "session_id": sid,
                    "decision_id": "synthetic-project-import",
                    "choice": "approve_once",
                },
            )
            assert r.status == 409
            assert (await r.json())["error"]["code"] == "connected_decision_unavailable"
            assert not calls

    asyncio.run(run())
