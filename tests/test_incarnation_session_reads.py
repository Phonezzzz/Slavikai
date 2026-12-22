"""Incarnation-bound session reads/downloads (Interaction identity).

The session read handlers (get/history/output/files, file and
artifact downloads, paused-model-request) verified ownership, then
read by session id alone. A successor incarnation installed
between the ownership check and the read was served to the stale
caller: an own successor's messages/output/files/artifacts
answered without a replaced fact, and a foreign principal's
successor leaked its session, history, output, file list, file
bytes (read from the successor workspace root) and artifacts to
the previous owner; session get could also expire the successor's
pending decision. Bound to the incarnation ownership verified
now: own successor 409 session_replaced, foreign/absent 404
session_not_found, no successor data in the answer, refusal
expires no decision and does not recreate an absent session.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.app import create_app
from server.http.handlers import sessions as sessions_handlers
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from shared.models import JSONValue
from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent

MARKER = "SUCCESSOR-MARKER"
PREDECESSOR = "PREDECESSOR-MARKER"
FOREIGN = "email:member@test.invalid"


def _artifact(content: str) -> dict[str, JSONValue]:
    return {
        "id": "art-1",
        "kind": "output",
        "artifact_kind": "file",
        "title": "result.txt",
        "content": content,
        "file_name": "result.txt",
        "file_ext": "txt",
        "language": "txt",
        "file_content": content,
        "created_at": "2026-12-22T00:00:00+00:00",
        "display_target": "canvas",
    }


def _persisted(
    session_id: str,
    marker: str,
    *,
    workspace_root: str | None = None,
    decision: dict[str, JSONValue] | None = None,
) -> PersistedSession:
    return PersistedSession(
        session_id=session_id,
        created_at="2026-12-22T00:00:00+00:00",
        updated_at="2026-12-22T00:00:00+00:00",
        status="ok",
        decision=decision,
        messages=[{"role": "user", "content": marker}],
        output_text=marker,
        files=["marker.txt"],
        artifacts=[_artifact(marker)],
        workspace_root=workspace_root,
    )


async def _client_and_session(
    tmp_path: Path,
) -> tuple[TestClient, UIHub, str, str, Path, Path]:
    pred_root = tmp_path / "pred"
    succ_root = tmp_path / "succ"
    pred_root.mkdir()
    succ_root.mkdir()
    (pred_root / "marker.txt").write_text(PREDECESSOR, encoding="utf-8")
    (succ_root / "marker.txt").write_text(MARKER, encoding="utf-8")
    app = create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=False,
    )
    hub = UIHub()
    app["ui_hub"] = hub
    client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
    await client.start_server()
    status = await client.get("/ui/api/status")
    session_id = (await status.json())["session_id"]
    principal = await hub.get_session_principal_id(session_id)
    assert principal is not None
    await hub.import_sessions(
        [_persisted(session_id, PREDECESSOR, workspace_root=str(pred_root))],
        principal_id=principal,
        mode="merge",
    )
    return client, hub, session_id, principal, pred_root, succ_root


async def _install_successor(
    hub: UIHub,
    session_id: str,
    principal: str,
    kind: str,
    succ_root: Path,
    *,
    decision: dict[str, JSONValue] | None = None,
) -> None:
    if kind == "own":
        await hub.import_sessions(
            [_persisted(session_id, MARKER, workspace_root=str(succ_root), decision=decision)],
            principal_id=principal,
            mode="merge",
        )
    elif kind == "foreign":
        assert await hub.delete_session(session_id) is True
        await hub.get_or_create_session(session_id, FOREIGN)
        await hub.import_sessions(
            [_persisted(session_id, MARKER, workspace_root=str(succ_root), decision=decision)],
            principal_id=FOREIGN,
            mode="merge",
        )
    else:
        assert kind == "absent"
        assert await hub.delete_session(session_id) is True


def _assert_refusal(kind: str, status: int, text: str) -> None:
    if kind == "own":
        assert status == 409, text
        assert "session_replaced" in text
    else:
        assert status == 404, text
        assert "session_not_found" in text
    assert MARKER not in text


# endpoint -> hub read method wrapped to install the successor in
# the window between the ownership check and the read itself.
_ENDPOINTS: dict[str, tuple[str, str]] = {
    "get": ("/ui/api/sessions/{sid}", "get_session"),
    "history": ("/ui/api/sessions/{sid}/history", "get_session_history"),
    "output": ("/ui/api/sessions/{sid}/output", "get_session_output"),
    "files": ("/ui/api/sessions/{sid}/files", "get_session_files"),
    "file_download": (
        "/ui/api/sessions/{sid}/files/download?path=marker.txt",
        "get_session_files",
    ),
    "artifact_download": (
        "/ui/api/sessions/{sid}/artifacts/art-1/download",
        "get_session_artifacts",
    ),
    "download_all": (
        "/ui/api/sessions/{sid}/artifacts/download-all",
        "get_session_artifacts",
    ),
    "paused": ("/ui/api/session/paused-model-request", "get_session_decision"),
}


@pytest.mark.parametrize("endpoint", sorted(_ENDPOINTS))
@pytest.mark.parametrize("kind", ["own", "foreign", "absent"])
def test_session_reads_refuse_successors_in_read_window(
    endpoint: str, kind: str, tmp_path: Path
) -> None:
    async def run() -> None:
        client, hub, session_id, principal, _pred, succ_root = await _client_and_session(tmp_path)
        path_template, method_name = _ENDPOINTS[endpoint]
        original = getattr(hub, method_name)

        async def successor_then_read(*args: Any, **kwargs: Any) -> Any:
            await _install_successor(hub, session_id, principal, kind, succ_root)
            return await original(*args, **kwargs)

        setattr(hub, method_name, successor_then_read)
        try:
            headers = {"X-Slavik-Session": session_id} if endpoint == "paused" else {}
            resp = await client.get(path_template.format(sid=session_id), headers=headers)
            text = await resp.text()
            _assert_refusal(kind, resp.status, text)
            if kind == "absent":
                assert hub._sessions.get(session_id) is None
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["own", "foreign", "absent"])
def test_session_get_refuses_successor_before_workspace_root_and_expiry(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Successor after the snapshot: no successor root, no expiry write."""

    async def run() -> None:
        client, hub, session_id, principal, pred_root, succ_root = await _client_and_session(
            tmp_path
        )
        # Predecessor carries a pending decision past its deadline,
        # so the handler would expire it; the successor carries
        # the same decision id still pending (future deadline, so
        # the hub expiry timer does not fire on its own).
        await hub.import_sessions(
            [
                _persisted(
                    session_id,
                    PREDECESSOR,
                    workspace_root=str(pred_root),
                    decision={
                        "id": "succ-decision",
                        "status": "pending",
                        "expires_at": "2020-01-01T00:00:00+00:00",
                    },
                )
            ],
            principal_id=principal,
            mode="merge",
        )
        # Keep the predecessor decision pending past its deadline:
        # only the handler expiry path may transition it.
        expiry_task = hub._decision_expiry_tasks.pop(session_id, None)
        if expiry_task is not None:
            expiry_task.cancel()
        expired_decision: dict[str, JSONValue] = {
            "id": "succ-decision",
            "status": "pending",
            "expires_at": "2999-01-01T00:00:00+00:00",
        }
        original_root = sessions_handlers._workspace_root_for_session

        async def successor_then_root(hub_arg: Any, sid: str) -> Any:
            await _install_successor(
                hub, session_id, principal, kind, succ_root, decision=expired_decision
            )
            return await original_root(hub_arg, sid)

        monkeypatch.setattr(sessions_handlers, "_workspace_root_for_session", successor_then_root)
        try:
            resp = await client.get(f"/ui/api/sessions/{session_id}")
            text = await resp.text()
            _assert_refusal(kind, resp.status, text)
            assert str(succ_root) not in text
            if kind != "absent":
                decision = await hub.get_session_decision(session_id)
                assert decision is not None
                assert decision.get("status") == "pending", decision
            else:
                assert hub._sessions.get(session_id) is None
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["own", "foreign", "absent"])
def test_file_download_refuses_successor_before_workspace_root(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Successor after the file list: bytes never read from its root."""

    async def run() -> None:
        client, hub, session_id, principal, _pred, succ_root = await _client_and_session(tmp_path)
        original_root = sessions_handlers._workspace_root_for_session

        async def successor_then_root(hub_arg: Any, sid: str) -> Any:
            await _install_successor(hub, session_id, principal, kind, succ_root)
            return await original_root(hub_arg, sid)

        monkeypatch.setattr(sessions_handlers, "_workspace_root_for_session", successor_then_root)
        try:
            resp = await client.get(f"/ui/api/sessions/{session_id}/files/download?path=marker.txt")
            text = await resp.text()
            _assert_refusal(kind, resp.status, text)
            if kind == "absent":
                assert hub._sessions.get(session_id) is None
        finally:
            await client.close()

    asyncio.run(run())


def test_session_reads_current_incarnation_still_serve(tmp_path: Path) -> None:
    async def run() -> None:
        client, _hub, session_id, _principal, _pred, _succ = await _client_and_session(tmp_path)
        try:
            for endpoint, (path_template, _method) in sorted(_ENDPOINTS.items()):
                headers = {"X-Slavik-Session": session_id} if endpoint == "paused" else {}
                resp = await client.get(path_template.format(sid=session_id), headers=headers)
                text = await resp.text()
                assert resp.status == 200, (endpoint, text)
                if endpoint != "paused":
                    assert PREDECESSOR in text or "marker.txt" in text, (endpoint, text)
        finally:
            await client.close()

    asyncio.run(run())


def test_hub_bound_reads_refuse_successors() -> None:
    """Hub seam: every bound read refuses own/foreign/absent alike."""
    from server.ui_hub import SessionReplacedError

    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", "owner")
        incarnation = await hub.capture_owned_session_incarnation("s1", "owner")
        assert incarnation is not None
        bound = {"principal_id": "owner", "expected_incarnation": incarnation}
        # Current incarnation reads fine.
        assert await hub.get_session("s1", **bound) is not None
        assert await hub.get_session_history("s1", **bound) == []
        assert await hub.get_session_output("s1", **bound) is not None
        assert await hub.get_session_files("s1", **bound) == []
        assert await hub.get_session_artifacts("s1", **bound) == []
        assert await hub.get_session_decision("s1", **bound) is None
        # Own successor: typed refusal on every read.
        await hub.import_sessions([_persisted("s1", MARKER)], principal_id="owner", mode="merge")
        for read in (
            hub.get_session,
            hub.get_session_history,
            hub.get_session_output,
            hub.get_session_files,
            hub.get_session_artifacts,
            hub.get_session_decision,
        ):
            with pytest.raises(SessionReplacedError):
                await read("s1", **bound)
        # Foreign successor and absent: missing, no oracle.
        assert await hub.delete_session("s1") is True
        await hub.get_or_create_session("s1", FOREIGN)
        for read in (
            hub.get_session,
            hub.get_session_history,
            hub.get_session_output,
            hub.get_session_files,
            hub.get_session_artifacts,
            hub.get_session_decision,
        ):
            assert await read("s1", **bound) is None
        assert await hub.delete_session("s1") is True
        assert await hub.get_session("s1", **bound) is None
        assert hub._sessions.get("s1") is None

    asyncio.run(run())
