"""Incarnation-bound model/policy switches (Interaction identity).

The model switch verified ownership inside the agent lock and
then awaited (decision/workflow reads, runtime resolution, plan
grant validation) before writing the hub model and the runtime
override by session id. Import replace/merge-overwrite takes no
agent lock, so a successor installed in that window -- including
a foreign principal's session -- received the stale model and
override, and an absent id was recreated as a legacy session.
The policy/tools switch was revision-CAS bound, but a
same-principal successor read as a revision conflict instead of
the typed session_replaced refusal of the other incarnation
mutations.

Both switches now capture the owned incarnation before their
await windows and check principal+incarnation atomically at the
mutation point (the runtime override commits synchronously
inside the hub-lock section): a same-principal successor refuses
409 session_replaced, a foreign or absent successor reads 404
session_not_found (no existence oracle), and a refusal mutates
nothing of the successor -- model, policy, runtime override or
existence.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

PRINCIPAL = "local_unauth"
HEADERS = {"X-Slavik-Session": "s1", "Sec-Fetch-Site": "same-origin"}


def _persisted_successor() -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        created_at="2026-12-21T00:00:00+00:00",
        updated_at="2026-12-21T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[],
        model_provider="deepseek",
        model_id="m-successor",
        policy_profile="index",
    )


async def _own_successor(app: Any) -> None:
    await app["ui_hub"].import_sessions(
        [_persisted_successor()], principal_id=PRINCIPAL, mode="merge"
    )


async def _foreign_successor(app: Any) -> None:
    hub = app["ui_hub"]
    assert await hub.delete_session("s1") is True
    await hub.get_or_create_session("s1", "other_principal")
    await hub.import_sessions(
        [_persisted_successor()], principal_id="other_principal", mode="merge"
    )


async def _absent(app: Any) -> None:
    assert await app["ui_hub"].delete_session("s1") is True


def _make_app() -> Any:
    from config.http_server_config import HttpAuthConfig
    from server.http_api import create_app

    return create_app(
        agent=None,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


async def _model_switch(
    scenario: Callable[[Any], Awaitable[None]] | None,
    *,
    window: str = "decision",
) -> tuple[int, dict[str, Any], Any]:
    """POST a model switch with ``scenario(app)`` installing a
    successor in one of the handler's await windows: after the
    incarnation capture (catalog window) or after the ownership
    recheck inside the agent lock (decision window)."""
    from aiohttp.test_utils import TestClient, TestServer

    app = _make_app()
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", PRINCIPAL)
    await hub.set_session_model("s1", "deepseek", "m-orig")
    if scenario is not None and window == "capture":
        original_capture = hub.capture_owned_session_incarnation
        done = [False]

        async def capture_then_scenario(session_id: str, principal_id: str) -> Any:
            incarnation = await original_capture(session_id, principal_id)
            if not done[0]:
                done[0] = True
                await scenario(app)
            return incarnation

        hub.capture_owned_session_incarnation = capture_then_scenario
    if scenario is not None and window == "decision":
        original_decision = hub.get_session_decision
        done = [False]

        async def decision_then_scenario(session_id: str) -> Any:
            value = await original_decision(session_id)
            if not done[0]:
                done[0] = True
                await scenario(app)
            return value

        hub.get_session_decision = decision_then_scenario
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        response = await client.post(
            "/ui/api/session-model",
            json={"provider": "deepseek", "model": "m-stale"},
            headers=HEADERS,
        )
        return response.status, await response.json(), app
    finally:
        await client.close()


@pytest.fixture(autouse=True)
def _catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["m-stale"], None),
    )


@pytest.mark.parametrize("window", ["capture", "decision"])
def test_model_switch_refuses_successors(window: str) -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in (
            (_own_successor, 409, "session_replaced"),
            (_foreign_successor, 404, "session_not_found"),
            (_absent, 404, "session_not_found"),
        ):
            status, payload, app = await _model_switch(scenario, window=window)
            assert status == expected_status, (window, payload)
            assert payload["error"]["code"] == expected_code
            hub = app["ui_hub"]
            state = hub._sessions.get("s1")
            if scenario is _absent:
                # The stale switch does not recreate the session.
                assert state is None
            else:
                assert state is not None
                # Successor model untouched, no runtime override
                # landed on the shared session id.
                assert (state.model_provider, state.model_id) == ("deepseek", "m-successor")
            assert await app["runtime_model_state"].get_session_override("s1") is None

    asyncio.run(run())


def test_model_switch_current_incarnation_still_applies() -> None:
    async def run() -> None:
        status, payload, app = await _model_switch(None)
        assert status == 200, payload
        state = app["ui_hub"]._sessions["s1"]
        assert (state.model_provider, state.model_id) == ("deepseek", "m-stale")
        override = await app["runtime_model_state"].get_session_override("s1")
        assert override is not None
        assert (override.provider, override.model) == ("deepseek", "m-stale")

    asyncio.run(run())


async def _policy_switch(
    scenario: Callable[[Any], Awaitable[None]] | None,
) -> tuple[int, dict[str, Any], Any]:
    from aiohttp.test_utils import TestClient, TestServer

    app = _make_app()
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", PRINCIPAL)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        current = await client.get("/ui/api/session/security", headers=HEADERS)
        assert current.status == 200
        etag = current.headers["ETag"]
        if scenario is not None:
            original_capture = hub.capture_owned_session_incarnation
            done = [False]

            async def capture_then_scenario(session_id: str, principal_id: str) -> Any:
                incarnation = await original_capture(session_id, principal_id)
                if not done[0]:
                    done[0] = True
                    await scenario(app)
                return incarnation

            hub.capture_owned_session_incarnation = capture_then_scenario
        response = await client.post(
            "/ui/api/session/security",
            json={"policy": {"profile": "sandbox"}},
            headers={**HEADERS, "If-Match": etag},
        )
        return response.status, await response.json(), app
    finally:
        await client.close()


def test_policy_switch_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in (
            (_own_successor, 409, "session_replaced"),
            (_foreign_successor, 404, "session_not_found"),
            (_absent, 404, "session_not_found"),
        ):
            status, payload, app = await _policy_switch(scenario)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            state = app["ui_hub"]._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                # The successor keeps its imported policy.
                assert state.policy_profile == "index"

    asyncio.run(run())


def test_policy_switch_current_incarnation_still_applies() -> None:
    async def run() -> None:
        status, payload, app = await _policy_switch(None)
        assert status == 200, payload
        assert payload["policy"]["profile"] == "sandbox"
        assert app["ui_hub"]._sessions["s1"].policy_profile == "sandbox"

    asyncio.run(run())


def test_incarnation_survives_security_and_workflow_commits() -> None:
    """A policy/workflow commit replaces the state object of the
    same incarnation; it must not read as a successor."""

    async def run() -> None:
        app = _make_app()
        hub = app["ui_hub"]
        await hub.get_or_create_session("s1", PRINCIPAL)
        before = await hub.capture_owned_session_incarnation("s1", PRINCIPAL)
        assert before is not None
        snapshot = await hub.get_session_security_snapshot("s1", principal_id=PRINCIPAL)
        assert snapshot is not None
        await hub.compare_and_set_session_security(
            "s1",
            principal_id=PRINCIPAL,
            expected_revision=snapshot.revision,
            profile="index",
            expected_incarnation=before,
        )
        assert await hub.capture_owned_session_incarnation("s1", PRINCIPAL) == before
        await _own_successor(app)
        assert await hub.capture_owned_session_incarnation("s1", PRINCIPAL) != before

    asyncio.run(run())
