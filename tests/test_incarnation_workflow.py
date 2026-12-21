"""Incarnation-bound workflow mutations and status/state reads.

The mode switch and plan draft CAS compared only workflow
identity (mode/plan/task), runtime init wrote workflow/decision/
status unconditionally by id, and plan approve/edit CAS compared
only the exact plan. A successor installed in an await window
(import replace/merge-overwrite takes no agent lock) therefore
received the stale write -- a fresh successor with the default
mode matches the identity, an imported copy matches the plan --
including a foreign principal's session, and an absent id was
recreated as a legacy session. Status/state reads by id over
several awaits could likewise lend a foreign successor's
decision/model to the response, and the desktop-exit generation
cancel addressed the id before the CAS.

All of these now capture the owned incarnation after resolve,
before snapshot reads, and check principal+incarnation
atomically at the mutation point under the hub lock (the
desktop-exit cancel token commits synchronously inside that
section; status/state recheck before responding): a
same-principal successor refuses 409 session_replaced, a foreign
or absent successor reads 404 session_not_found (no existence
oracle, no successor workflow in details), and a refusal mutates
nothing of the successor.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

import pytest

from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

PRINCIPAL = "local_unauth"
HEADERS = {"X-Slavik-Session": "s1", "Sec-Fetch-Site": "same-origin"}
SUCCESSOR_DECISION = {"id": "d-succ", "status": "pending", "title": "successor"}


def _persisted_successor(**overrides: Any) -> PersistedSession:
    fields: dict[str, Any] = {
        "session_id": "s1",
        "created_at": "2026-12-21T00:00:00+00:00",
        "updated_at": "2026-12-21T00:00:00+00:00",
        "status": "error",
        "decision": dict(SUCCESSOR_DECISION),
        "messages": [],
        "mode": "ask",
    }
    fields.update(overrides)
    return PersistedSession(**fields)


async def _own_successor(app: Any, **overrides: Any) -> None:
    await app["ui_hub"].import_sessions(
        [_persisted_successor(**overrides)], principal_id=PRINCIPAL, mode="merge"
    )


async def _foreign_successor(app: Any, **overrides: Any) -> None:
    hub = app["ui_hub"]
    assert await hub.delete_session("s1") is True
    await hub.get_or_create_session("s1", "other_principal")
    await hub.import_sessions(
        [_persisted_successor(**overrides)],
        principal_id="other_principal",
        mode="merge",
    )


async def _absent(app: Any, **_overrides: Any) -> None:
    assert await app["ui_hub"].delete_session("s1") is True


SCENARIOS = (
    (_own_successor, 409, "session_replaced"),
    (_foreign_successor, 404, "session_not_found"),
    (_absent, 404, "session_not_found"),
)


def _make_app() -> Any:
    from config.http_server_config import HttpAuthConfig
    from server.http_api import create_app

    return create_app(
        agent=None,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


def _install_after_workflow_snapshot(
    app: Any, scenario: Callable[..., Awaitable[None]], **overrides: Any
) -> None:
    """Install the successor after the handler's workflow snapshot,
    the window the probe reproduced on main."""
    hub = app["ui_hub"]
    original = hub.get_session_workflow
    done = [False]

    async def workflow_then_scenario(session_id: str) -> Any:
        value = await original(session_id)
        if not done[0]:
            done[0] = True
            await scenario(app, **overrides)
        return value

    hub.get_session_workflow = workflow_then_scenario


async def _request(
    app: Any, method: str, path: str, body: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        response = await getattr(client, method)(path, json=body, headers=HEADERS)
        return response.status, await response.json()
    finally:
        await client.close()


def _assert_successor_untouched(app: Any, scenario: Any, **expected: Any) -> None:
    state = app["ui_hub"]._sessions.get("s1")
    if scenario is _absent:
        # The stale request does not recreate the session.
        assert state is None
        return
    assert state is not None
    assert state.mode == expected.get("mode", "ask")
    assert state.status_state == "error"
    assert state.decision_packet == SUCCESSOR_DECISION
    if "active_plan" in expected:
        assert state.active_plan == expected["active_plan"]


def test_mode_switch_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
            _install_after_workflow_snapshot(app, scenario)
            status, payload = await _request(app, "post", "/ui/api/mode", {"mode": "auto"})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            # No successor workflow leaks in refusal details.
            assert "workflow" not in payload["error"].get("details", {})
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_mode_switch_current_incarnation_still_applies() -> None:
    async def run() -> None:
        app = _make_app()
        await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
        status, payload = await _request(app, "post", "/ui/api/mode", {"mode": "auto"})
        assert status == 200, payload
        assert payload["mode"] == "auto"
        assert app["ui_hub"]._sessions["s1"].mode == "auto"

    asyncio.run(run())


def test_desktop_exit_cancel_refuses_successor_generation() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            await hub.set_session_workflow("s1", mode="desktop")
            generation = await app["chat_cancellation_registry"].start(
                session_id="s1", stream_id="stream-1"
            )
            _install_after_workflow_snapshot(app, scenario)
            status, payload = await _request(app, "post", "/ui/api/mode", {"mode": "ask"})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            # The generation registered under the id (the
            # successor's, from the stale request's view) is not
            # cancelled by the refused switch: no retained cancel
            # was recorded (app cleanup sets the token on close,
            # so the retained entry is the observable fact).
            assert generation.stream_id == "stream-1"
            assert "s1" not in app["chat_cancellation_registry"]._cancelled
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_desktop_exit_current_incarnation_still_cancels() -> None:
    async def run() -> None:
        app = _make_app()
        hub = app["ui_hub"]
        await hub.get_or_create_session("s1", PRINCIPAL)
        await hub.set_session_workflow("s1", mode="desktop")
        generation = await app["chat_cancellation_registry"].start(
            session_id="s1", stream_id="stream-1"
        )
        status, payload = await _request(app, "post", "/ui/api/mode", {"mode": "ask"})
        assert status == 200, payload
        assert payload["mode"] == "ask"
        assert generation.token.is_set()

    asyncio.run(run())


def test_runtime_init_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
            _install_after_workflow_snapshot(app, scenario, mode="plan")
            status, payload = await _request(app, "post", "/ui/api/runtime/init", {"confirm": True})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_successor_untouched(app, scenario, mode="plan")

    asyncio.run(run())


def test_runtime_init_current_incarnation_still_resets() -> None:
    async def run() -> None:
        app = _make_app()
        hub = app["ui_hub"]
        await hub.get_or_create_session("s1", PRINCIPAL)
        await hub.set_session_workflow("s1", mode="plan")
        await hub.set_session_decision("s1", dict(SUCCESSOR_DECISION))
        await hub.set_session_status("s1", "error")
        status, payload = await _request(app, "post", "/ui/api/runtime/init", {"confirm": True})
        assert status == 200, payload
        state = hub._sessions["s1"]
        assert (state.mode, state.status_state, state.decision_packet) == (
            "ask",
            "ok",
            None,
        )

    asyncio.run(run())


@pytest.mark.parametrize("path", ["/ui/api/status", "/ui/api/state"])
def test_status_state_refuse_successor_snapshot(path: str) -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
            _install_after_workflow_snapshot(app, scenario)
            status, payload = await _request(app, "get", path)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert "decision" not in payload

    asyncio.run(run())


@pytest.mark.parametrize("path", ["/ui/api/status", "/ui/api/state"])
def test_status_state_current_incarnation_still_reads(path: str) -> None:
    async def run() -> None:
        app = _make_app()
        await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
        status, payload = await _request(app, "get", path)
        assert status == 200, payload
        assert payload["session_id"] == "s1"

    asyncio.run(run())


def _draft_plan() -> dict[str, Any]:
    from server.http_api import _build_plan_draft

    return _build_plan_draft(
        goal="Bound plan",
        audit_log=[],
        steps=[
            {
                "step_id": "step-1",
                "title": "One",
                "description": "First step",
                "allowed_tool_kinds": ["workspace_list"],
                "inputs": {"operation": "workspace_list", "tool_args": {"path": "."}},
                "expected_outputs": ["done"],
                "acceptance_checks": ["ok"],
                "status": "todo",
                "evidence": None,
            }
        ],
        verifier={},
    )


async def _plan_app() -> tuple[Any, dict[str, Any]]:
    app = _make_app()
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", PRINCIPAL)
    plan = _draft_plan()
    await hub.set_session_workflow("s1", mode="plan", active_plan=deepcopy(plan))
    return app, plan


def _binding(plan: dict[str, Any]) -> dict[str, Any]:
    return {key: plan[key] for key in ("plan_id", "plan_hash", "plan_revision")}


def test_plan_approve_refuses_identical_plan_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _plan_app()
            _install_after_workflow_snapshot(app, scenario, mode="plan", active_plan=deepcopy(plan))
            status, payload = await _request(app, "post", "/ui/api/plan/approve", _binding(plan))
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_successor_untouched(app, scenario, mode="plan", active_plan=plan)

    asyncio.run(run())


def test_plan_edit_refuses_identical_plan_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _plan_app()
            _install_after_workflow_snapshot(app, scenario, mode="plan", active_plan=deepcopy(plan))
            status, payload = await _request(
                app,
                "post",
                "/ui/api/plan/edit",
                {
                    **_binding(plan),
                    "operation": {
                        "op": "update_step",
                        "step_id": "step-1",
                        "changes": {"title": "Stale edit"},
                    },
                },
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_successor_untouched(app, scenario, mode="plan", active_plan=plan)

    asyncio.run(run())


def test_plan_approve_edit_current_incarnation_still_apply() -> None:
    async def run() -> None:
        app, plan = await _plan_app()
        status, payload = await _request(
            app,
            "post",
            "/ui/api/plan/edit",
            {
                **_binding(plan),
                "operation": {
                    "op": "update_step",
                    "step_id": "step-1",
                    "changes": {"title": "Two"},
                },
            },
        )
        assert status == 200, payload
        edited = payload["active_plan"]
        assert edited["steps"][0]["title"] == "Two"
        status, payload = await _request(app, "post", "/ui/api/plan/approve", _binding(edited))
        assert status == 200, payload
        assert payload["active_plan"]["status"] == "approved"

    asyncio.run(run())


def test_plan_draft_refuses_successor_at_commit() -> None:
    async def run() -> None:
        from tests.ui_api.fakes import DummyAgent, _create_client

        client = await _create_client(DummyAgent())
        try:
            status_payload = await (await client.get("/ui/api/status")).json()
            session_id = status_payload["session_id"]
            headers = {"X-Slavik-Session": session_id}
            mode = await client.post("/ui/api/mode", headers=headers, json={"mode": "plan"})
            assert mode.status == 200
            app = client.server.app
            hub = app["ui_hub"]
            principal_id = hub._sessions[session_id].principal_id
            original = hub.set_session_workflow_if_current
            done = [False]

            async def successor_then_commit(*args: Any, **kwargs: Any) -> Any:
                if not done[0]:
                    done[0] = True
                    await hub.import_sessions(
                        [
                            PersistedSession(
                                session_id=session_id,
                                created_at="2026-12-21T00:00:00+00:00",
                                updated_at="2026-12-21T00:00:00+00:00",
                                status="ok",
                                decision=None,
                                messages=[],
                                mode="plan",
                            )
                        ],
                        principal_id=principal_id,
                        mode="merge",
                    )
                return await original(*args, **kwargs)

            hub.set_session_workflow_if_current = successor_then_commit
            response = await client.post(
                "/ui/api/plan/draft", headers=headers, json={"goal": "Stale draft"}
            )
            payload = await response.json()
            assert response.status == 409, payload
            assert payload["error"]["code"] == "session_replaced"
            # The compiled draft did not land on the successor.
            assert hub._sessions[session_id].active_plan is None
        finally:
            await client.close()

    asyncio.run(run())
