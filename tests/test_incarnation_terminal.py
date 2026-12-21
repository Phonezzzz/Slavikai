"""Incarnation-bound terminal handlers (Interaction identity).

Terminal create/get/input/resize/close/stream verified session
ownership at resolve and then awaited (security load, request body,
workspace-root read, snapshot, subscribe) before acting by session
id. Import replace/merge-overwrite and delete+recreate take no
handler lock, so a successor incarnation installed in that window
received the stale terminal operation: its terminal was closed by
the stale close, its output snapshot/stream was served to the
predecessor's caller (including a foreign principal's), and the
yolo gate answered from the successor's security profile.

The handlers are now bound to the incarnation whose ownership was
verified: a same-principal successor refuses typed
(409 session_replaced), a foreign or absent successor reads
404 session_not_found (no existence oracle, no successor terminal
state, output, root or profile in the answer), and a refusal
closes/subscribes/serves nothing of the successor. A close that
committed on the captured incarnation is reported to an own
successor from the predecessor snapshot without inviting a
duplicate; a foreign/absent successor answers 404 at the end.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from server.http.handlers import terminal as terminal_handler
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from tools.terminal_tool import _EventRecord, _TerminalState

PRINCIPAL = "local_unauth"
HEADERS = {"X-Slavik-Session": "s1"}


def _state(terminal_id: str, output: str) -> _TerminalState:
    state = _TerminalState(
        terminal_id=terminal_id,
        session_id="s1",
        workspace_root="/predecessor-root",
        spawn_cwd="/predecessor-root",
        rows=24,
        cols=80,
        status="closed",
        output=output,
    )
    state.event_buffer.append(
        _EventRecord(
            event_id=f"ev-{terminal_id}",
            event={
                "id": f"ev-{terminal_id}",
                "type": "terminal.output",
                "payload": {"session_id": "s1", "data": output},
            },
        )
    )
    return state


def _persisted() -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        created_at="2026-12-21T00:00:00+00:00",
        updated_at="2026-12-21T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[],
    )


async def _install_successor(app: Any, kind: str) -> _TerminalState | None:
    """Install an own/foreign successor (or absence) under s1,
    with a successor terminal state where the kind has one."""
    hub = app["ui_hub"]
    manager = app["terminal_manager"]
    if kind == "own":
        await hub.import_sessions([_persisted()], principal_id=PRINCIPAL, mode="merge")
    elif kind == "foreign":
        assert await hub.delete_session("s1") is True
        await hub.get_or_create_session("s1", "other_principal")
    else:
        assert kind == "absent"
        assert await hub.delete_session("s1") is True
        manager._states.pop("s1", None)
        return None
    successor = _state("t-new", "SUCCESSOR-OUTPUT")
    successor.workspace_root = "/successor-root"
    successor.spawn_cwd = "/successor-root"
    manager._states["s1"] = successor
    return successor


async def _make_app() -> Any:
    from config.http_server_config import HttpAuthConfig
    from server.http_api import create_app

    app = create_app(
        agent=None,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )
    await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
    app["terminal_manager"]._states["s1"] = _state("t-old", "PREDECESSOR-OUTPUT")
    return app


async def _request(
    app: Any,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    before_close: Any = None,
) -> tuple[int, str, Any]:
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        response = await client.request(method, path, headers=HEADERS, json=json_body)
        if "text/event-stream" in response.headers.get("Content-Type", ""):
            chunks: list[bytes] = []
            try:
                while True:
                    chunk = await asyncio.wait_for(response.content.readany(), timeout=2)
                    if not chunk:
                        break
                    chunks.append(chunk)
            except TimeoutError:
                pass
            text = b"".join(chunks).decode("utf-8", "replace")
        else:
            text = await asyncio.wait_for(response.text(), timeout=5)
        response.close()
        if before_close is not None:
            before_close()
        return response.status, text, app
    finally:
        await client.close()


def _assert_refusal(status: int, text: str, kind: str) -> None:
    if kind == "own":
        assert status == 409, text
        assert "session_replaced" in text
    else:
        assert status == 404, text
        assert "session_not_found" in text
    assert "SUCCESSOR-OUTPUT" not in text
    assert "t-new" not in text
    assert "successor-root" not in text
    assert "terminal_yolo_required" not in text


# --- get / close: successor in the workspace-root window ---


def test_terminal_get_refuses_successors_in_root_window() -> None:
    async def run() -> None:
        async def case(kind: str) -> None:
            app = await _make_app()
            installed: dict[str, Any] = {}
            original = terminal_handler._workspace_root_for_session

            async def root_then_successor(hub: Any, session_id: str) -> Path:
                installed["state"] = await _install_successor(app, kind)
                return Path("/successor-root")

            terminal_handler._workspace_root_for_session = root_then_successor
            try:
                status, text, _ = await _request(app, "GET", "/ui/api/terminal")
            finally:
                terminal_handler._workspace_root_for_session = original
            _assert_refusal(status, text, kind)

        for kind in ("own", "foreign", "absent"):
            await case(kind)

    asyncio.run(run())


def test_terminal_close_refuses_successors_in_root_window() -> None:
    async def run() -> None:
        async def case(kind: str) -> None:
            app = await _make_app()
            installed: dict[str, Any] = {}
            original = terminal_handler._workspace_root_for_session

            async def root_then_successor(hub: Any, session_id: str) -> Path:
                state = await _install_successor(app, kind)
                if state is not None:
                    state.status = "running"
                installed["state"] = state
                return Path("/successor-root")

            terminal_handler._workspace_root_for_session = root_then_successor
            manager = app["terminal_manager"]
            original_close = manager.close
            close_calls: list[str] = []

            async def counting_close(session_id: str) -> Any:
                close_calls.append(session_id)
                return await original_close(session_id)

            manager.close = counting_close
            try:
                observed: list[str] = []
                status, text, _ = await _request(
                    app,
                    "POST",
                    "/ui/api/terminal/close",
                    before_close=lambda: observed.extend(close_calls),
                )
            finally:
                terminal_handler._workspace_root_for_session = original
                manager.close = original_close
            _assert_refusal(status, text, kind)
            # The stale close never reached the manager: the
            # successor terminal was not closed by this request
            # (app shutdown on client close is a separate path,
            # excluded by the before_close snapshot).
            assert observed == []

        for kind in ("own", "foreign", "absent"):
            await case(kind)

    asyncio.run(run())


def test_terminal_get_refuses_successor_in_snapshot_window() -> None:
    async def run() -> None:
        async def case(kind: str) -> None:
            app = await _make_app()
            manager = app["terminal_manager"]
            original_root = terminal_handler._workspace_root_for_session

            async def root(hub: Any, session_id: str) -> Path:
                return Path("/predecessor-root")

            terminal_handler._workspace_root_for_session = root
            original_snapshot = manager.get_snapshot

            async def snapshot_then_successor(session_id: str) -> Any:
                snapshot = await original_snapshot(session_id)
                await _install_successor(app, kind)
                return snapshot

            manager.get_snapshot = snapshot_then_successor
            try:
                status, text, _ = await _request(app, "GET", "/ui/api/terminal")
            finally:
                terminal_handler._workspace_root_for_session = original_root
                manager.get_snapshot = original_snapshot
            _assert_refusal(status, text, kind)
            assert "PREDECESSOR-OUTPUT" not in text

        for kind in ("own", "foreign"):
            await case(kind)

    asyncio.run(run())


def test_terminal_close_committed_reports_own_refuses_foreign() -> None:
    async def run() -> None:
        async def case(kind: str) -> None:
            app = await _make_app()
            manager = app["terminal_manager"]
            original_root = terminal_handler._workspace_root_for_session

            async def root(hub: Any, session_id: str) -> Path:
                return Path("/predecessor-root")

            terminal_handler._workspace_root_for_session = root
            original_close = manager.close

            async def close_then_successor(session_id: str) -> Any:
                snapshot = await original_close(session_id)
                await _install_successor(app, kind)
                return snapshot

            manager.close = close_then_successor
            try:
                status, text, _ = await _request(app, "POST", "/ui/api/terminal/close")
            finally:
                terminal_handler._workspace_root_for_session = original_root
                manager.close = original_close
            if kind == "own":
                # Committed on the captured incarnation: reported
                # from the predecessor snapshot, no duplicate invite,
                # no successor state.
                assert status == 200, text
                assert "t-old" in text
                assert "SUCCESSOR-OUTPUT" not in text
                assert "t-new" not in text
            else:
                _assert_refusal(status, text, kind)

        for kind in ("own", "foreign", "absent"):
            await case(kind)

    asyncio.run(run())


# --- create / input / resize: successor in security/body windows ---

_MUTATIONS = [
    ("/ui/api/terminal", {}),
    ("/ui/api/terminal/input", {"input": "echo stale\n"}),
    ("/ui/api/terminal/resize", {"rows": 30, "cols": 90}),
]


def test_terminal_mutations_refuse_successor_profile_in_security_window() -> None:
    async def run() -> None:
        async def case(path: str, body: dict[str, Any], kind: str) -> None:
            app = await _make_app()
            original = terminal_handler._load_effective_session_security

            async def security_then_successor(*, hub: Any, session_id: str) -> Any:
                await _install_successor(app, kind)
                # The profile the load now reads is the
                # successor's: it must not answer the stale
                # request (no yolo oracle, no fence dispatch).
                return {}, {"profile": "sandbox"}

            terminal_handler._load_effective_session_security = security_then_successor
            try:
                status, text, _ = await _request(app, "POST", path, json_body=body)
            finally:
                terminal_handler._load_effective_session_security = original
            _assert_refusal(status, text, kind)

        for path, body in _MUTATIONS:
            for kind in ("own", "foreign", "absent"):
                await case(path, body, kind)

    asyncio.run(run())


def test_terminal_mutations_refuse_successors_in_body_window() -> None:
    async def run() -> None:
        async def case(path: str, body: dict[str, Any], kind: str) -> None:
            app = await _make_app()
            original_security = terminal_handler._load_effective_session_security

            async def yolo_security(*, hub: Any, session_id: str) -> Any:
                return {}, {"profile": "yolo"}

            terminal_handler._load_effective_session_security = yolo_security
            original_body = terminal_handler.json_object_or_error

            async def body_then_successor(request: Any, **kwargs: Any) -> Any:
                result = await original_body(request, **kwargs)
                await _install_successor(app, kind)
                return result

            terminal_handler.json_object_or_error = body_then_successor
            try:
                status, text, _ = await _request(app, "POST", path, json_body=body)
            finally:
                terminal_handler._load_effective_session_security = original_security
                terminal_handler.json_object_or_error = original_body
            _assert_refusal(status, text, kind)
            assert "sandbox_execution_unavailable" not in text

        for path, body in _MUTATIONS:
            for kind in ("own", "foreign"):
                await case(path, body, kind)

    asyncio.run(run())


# --- stream: successor in snapshot/subscribe windows ---


def test_terminal_stream_refuses_successors_in_snapshot_window() -> None:
    async def run() -> None:
        async def case(kind: str) -> None:
            app = await _make_app()
            manager = app["terminal_manager"]
            original_snapshot = manager.get_snapshot

            async def snapshot_then_successor(session_id: str) -> Any:
                snapshot = await original_snapshot(session_id)
                await _install_successor(app, kind)
                return snapshot

            manager.get_snapshot = snapshot_then_successor
            try:
                status, text, _ = await _request(app, "GET", "/ui/api/terminal/stream")
            finally:
                manager.get_snapshot = original_snapshot
            _assert_refusal(status, text, kind)
            successor = manager._states.get("s1")
            if successor is not None:
                assert successor.subscribers == {}

        for kind in ("own", "foreign", "absent"):
            await case(kind)

    asyncio.run(run())


def test_terminal_stream_refuses_successors_in_subscribe_window() -> None:
    async def run() -> None:
        async def case(kind: str) -> None:
            app = await _make_app()
            manager = app["terminal_manager"]
            original_subscribe = manager.subscribe_with_replay

            async def subscribe_then_successor(session_id: str, **kwargs: Any) -> Any:
                result = await original_subscribe(session_id, **kwargs)
                await _install_successor(app, kind)
                return result

            manager.subscribe_with_replay = subscribe_then_successor
            try:
                status, text, _ = await _request(app, "GET", "/ui/api/terminal/stream")
            finally:
                manager.subscribe_with_replay = original_subscribe
            _assert_refusal(status, text, kind)
            assert "PREDECESSOR-OUTPUT" not in text
            # The stale subscription was released, not left holding
            # a slot on either incarnation.
            assert manager._subscriber_states == {}

        for kind in ("own", "foreign"):
            await case(kind)

    asyncio.run(run())


# --- current incarnation: unchanged behaviour ---


def test_terminal_current_incarnation_unchanged() -> None:
    async def run() -> None:
        app = await _make_app()
        original_root = terminal_handler._workspace_root_for_session

        async def root(hub: Any, session_id: str) -> Path:
            return Path("/predecessor-root")

        terminal_handler._workspace_root_for_session = root
        try:
            status, text, _ = await _request(app, "GET", "/ui/api/terminal")
            assert status == 200, text
            assert "t-old" in text
            assert "PREDECESSOR-OUTPUT" in text

            status, text, _ = await _request(app, "POST", "/ui/api/terminal/close")
            assert status == 200, text
            assert "t-old" in text
        finally:
            terminal_handler._workspace_root_for_session = original_root

        # Stream serves the current incarnation's replay.
        app = await _make_app()
        status, text, _ = await _request(app, "GET", "/ui/api/terminal/stream")
        assert status == 200, text
        assert "PREDECESSOR-OUTPUT" in text

        # Yolo gate and sandbox fence unchanged for the current
        # incarnation.
        for path, body in _MUTATIONS:
            app = await _make_app()
            original_security = terminal_handler._load_effective_session_security

            async def sandbox_security(*, hub: Any, session_id: str) -> Any:
                return {}, {"profile": "sandbox"}

            terminal_handler._load_effective_session_security = sandbox_security
            try:
                status, text, _ = await _request(app, "POST", path, json_body=body)
            finally:
                terminal_handler._load_effective_session_security = original_security
            assert status == 403, text
            assert "terminal_yolo_required" in text

            app = await _make_app()

            async def yolo_security(*, hub: Any, session_id: str) -> Any:
                return {}, {"profile": "yolo"}

            terminal_handler._load_effective_session_security = yolo_security
            try:
                status, text, _ = await _request(app, "POST", path, json_body=body)
            finally:
                terminal_handler._load_effective_session_security = original_security
            assert status == 503, text
            assert "sandbox_execution_unavailable" in text

    asyncio.run(run())


def test_terminal_stream_cancellation_in_subscribe_recheck_releases_slot(
    monkeypatch: Any,
) -> None:
    """Codex P2 on #616: cancellation while the post-subscribe
    incarnation recheck waits on the hub lock must not leak the
    registered subscription (subscriber capacity)."""
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    unsubscribed: list[Any] = []
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    class _Manager:
        async def get_snapshot(self, session_id: str) -> dict[str, Any]:
            return {"session_id": session_id, "status": "closed"}

        async def subscribe_with_replay(
            self, session_id: str, **kwargs: Any
        ) -> tuple[Any, list[Any], bool]:
            return queue, [], False

        async def unsubscribe(self, session_id: str, q: Any) -> None:
            unsubscribed.append(q)

    class _Binding:
        session_id = "s1"

        def __init__(self) -> None:
            self.calls = 0

        async def recheck(self) -> None:
            self.calls += 1
            if self.calls > 1:
                raise asyncio.CancelledError

    async def _resolve(request: Any) -> tuple[Any, None]:
        return _Binding(), None

    monkeypatch.setattr(terminal_handler, "_resolve_terminal_binding", _resolve)
    request = make_mocked_request("GET", "/ui/api/terminal/stream", app=web.Application())
    request.app["terminal_manager"] = _Manager()
    request.app["ui_hub"] = object()

    async def run() -> None:
        try:
            await terminal_handler.handle_ui_terminal_stream(request)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("cancellation must propagate")

    asyncio.run(run())
    assert unsubscribed == [queue]
