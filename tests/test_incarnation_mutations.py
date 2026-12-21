"""Incarnation-bound session mutations (Interaction identity).

Title, folder-assign and delete-last-message handlers verified
ownership and then awaited (request body, hub lock) before
mutating by session id. Import replace/merge-overwrite does not
take any handler lock, so a successor incarnation installed in
that window received the stale mutation -- including a foreign
principal's session, which broke principal isolation, and the
successor's last message pair, which the stale delete removed.

The mutations are now bound to the incarnation whose ownership
was verified: a same-principal successor refuses typed
(409 session_replaced), a foreign or absent successor reads
404 session_not_found (no existence oracle), and a refusal
mutates nothing of the successor. The delete-last response
messages are snapshotted under the same hub lock section as
the removal instead of refetched by id.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

PRINCIPAL = "local_unauth"


def _persisted(session_id: str, messages: list[dict[str, Any]]) -> PersistedSession:
    return PersistedSession(
        session_id=session_id,
        created_at="2026-12-21T00:00:00+00:00",
        updated_at="2026-12-21T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=messages,
    )


def _pair(suffix: str) -> list[dict[str, Any]]:
    return [
        {
            "id": f"u{suffix}",
            "message_id": f"u{suffix}",
            "role": "user",
            "content": f"q{suffix}",
        },
        {
            "id": f"a{suffix}",
            "message_id": f"a{suffix}",
            "role": "assistant",
            "content": f"a{suffix}",
            "parent_user_message_id": f"u{suffix}",
        },
    ]


async def _request_with_window(
    method: str,
    path: str,
    scenario: Callable[[Any], Awaitable[None]] | None,
    *,
    json_body: dict[str, Any] | Callable[[], dict[str, Any]] | None = None,
    seed: Callable[[Any], Awaitable[None]] | None = None,
) -> tuple[int, dict[str, Any], Any]:
    """Run one mutation request with ``scenario(app)`` executed
    after the handler captured the owned incarnation -- the
    await window in which a successor can be installed."""
    from aiohttp.test_utils import TestClient, TestServer

    from config.http_server_config import HttpAuthConfig
    from server.http_api import create_app

    app = create_app(
        agent=None,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", PRINCIPAL)
    if seed is not None:
        await seed(app)
    if scenario is not None:
        original = hub.capture_owned_session_incarnation

        async def capture_then_scenario(session_id: str, principal_id: str) -> Any:
            incarnation = await original(session_id, principal_id)
            await scenario(app)
            return incarnation

        hub.capture_owned_session_incarnation = capture_then_scenario
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        body = json_body() if callable(json_body) else json_body
        response = await client.request(method, path, json=body)
        return response.status, await response.json(), app
    finally:
        await client.close()


async def _own_successor(app: Any) -> None:
    await app["ui_hub"].import_sessions(
        [_persisted("s1", _pair("2"))],
        principal_id=PRINCIPAL,
        mode="merge",
    )


async def _foreign_successor(app: Any) -> None:
    hub = app["ui_hub"]
    assert await hub.delete_session("s1") is True
    await hub.get_or_create_session("s1", "other_principal")
    await hub.import_sessions(
        [_persisted("s1", _pair("2"))],
        principal_id="other_principal",
        mode="merge",
    )


def test_title_refuses_own_and_foreign_successors() -> None:
    async def run() -> None:
        status, payload, app = await _request_with_window(
            "PATCH",
            "/ui/api/sessions/s1/title",
            _own_successor,
            json_body={"title": "STALE"},
        )
        assert status == 409
        assert payload["error"]["code"] == "session_replaced"
        hub = app["ui_hub"]
        assert hub._sessions["s1"].title_override is None
        assert [m["content"] for m in await hub.get_messages("s1")] == ["q2", "a2"]

        status, payload, app = await _request_with_window(
            "PATCH",
            "/ui/api/sessions/s1/title",
            _foreign_successor,
            json_body={"title": "STALE"},
        )
        # Same refusal as an absent session: no existence oracle,
        # and the foreign session is not renamed.
        assert status == 404
        assert payload["error"]["code"] == "session_not_found"
        hub = app["ui_hub"]
        assert hub._sessions["s1"].principal_id == "other_principal"
        assert hub._sessions["s1"].title_override is None

    asyncio.run(run())


def test_folder_assign_refuses_own_and_foreign_successors() -> None:
    async def run() -> None:
        folder_ids: dict[str, str] = {}

        async def seed(app: Any) -> None:
            folder = await app["ui_hub"].create_folder("F", PRINCIPAL)
            folder_ids["id"] = str(folder["folder_id"])

        for scenario, expected_status, expected_code in (
            (_own_successor, 409, "session_replaced"),
            (_foreign_successor, 404, "session_not_found"),
        ):
            status, payload, app = await _request_with_window(
                "PUT",
                "/ui/api/sessions/s1/folder",
                scenario,
                json_body=lambda: {"folder_id": folder_ids["id"]},
                seed=seed,
            )
            assert status == expected_status
            assert payload["error"]["code"] == expected_code
            assert app["ui_hub"]._sessions["s1"].folder_id is None

    asyncio.run(run())


def test_delete_last_refuses_own_and_foreign_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in (
            (_own_successor, 409, "session_replaced"),
            (_foreign_successor, 404, "session_not_found"),
        ):
            status, payload, app = await _request_with_window(
                "DELETE",
                "/ui/api/sessions/s1/messages/last",
                scenario,
            )
            assert status == expected_status
            assert payload["error"]["code"] == expected_code
            # The successor pair survives the stale delete.
            messages = await app["ui_hub"].get_messages("s1")
            assert [m["content"] for m in messages] == ["q2", "a2"]

    asyncio.run(run())


def test_current_incarnation_mutations_still_apply() -> None:
    async def run() -> None:
        folder_ids: dict[str, str] = {}

        async def seed(app: Any) -> None:
            hub = app["ui_hub"]
            folder = await hub.create_folder("F", PRINCIPAL)
            folder_ids["id"] = str(folder["folder_id"])
            await hub.import_sessions(
                [_persisted("s1", _pair("1") + _pair("2"))],
                principal_id=PRINCIPAL,
                mode="merge",
            )

        status, payload, app = await _request_with_window(
            "PATCH",
            "/ui/api/sessions/s1/title",
            None,
            json_body={"title": "Fresh"},
            seed=seed,
        )
        assert status == 200
        assert payload["title"] == "Fresh"
        assert app["ui_hub"]._sessions["s1"].title_override == "Fresh"

        status, payload, app = await _request_with_window(
            "PUT",
            "/ui/api/sessions/s1/folder",
            None,
            json_body=lambda: {"folder_id": folder_ids["id"]},
            seed=seed,
        )
        assert status == 200
        assert payload["folder_id"] == folder_ids["id"]
        assert app["ui_hub"]._sessions["s1"].folder_id == folder_ids["id"]

        status, payload, app = await _request_with_window(
            "DELETE",
            "/ui/api/sessions/s1/messages/last",
            None,
            seed=seed,
        )
        assert status == 200
        assert payload["removed_message_ids"] == ["u2", "a2"]
        # Remaining messages come from the removal snapshot.
        assert [m["content"] for m in payload["messages"]] == ["q1", "a1"]
        messages = await app["ui_hub"].get_messages("s1")
        assert [m["content"] for m in messages] == ["q1", "a1"]

    asyncio.run(run())
