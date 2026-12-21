"""Incarnation-bound project command admission.

The project command handler resolved the session by id and then
ran the whole command by id alone: model sync, workflow snapshot,
status, user-message append, the agent respond (find/index), the
github approval decision, and the clone/index itself, plus every
final write. The context checks compare model/workflow, which an
imported successor carrying an identical copy passes, so a
successor installed in any await window (import
replace/merge-overwrite takes no agent lock) was commanded by the
stale request -- including a foreign principal's successor, whose
session received the messages and lost its decision -- and an
absent id was recreated as a legacy session that received the
stale status/messages.

Admission now captures the owned incarnation right after resolve,
verifies principal+incarnation atomically under the hub lock at
every hub mutation/publication, sandwich-checks snapshot reads,
and rechecks it before external effects (agent respond, clone).
A same-principal successor refuses 409 session_replaced, a
foreign or absent one 404 session_not_found (no existence oracle,
no successor state in the answer), and a pre-commit refusal
starts, mutates and publishes nothing of the successor and
recreates no absent id. An effect already committed on the
captured incarnation (agent answer, clone/index, approval
decision) is reported to an own successor without successor
state and without inviting a duplicate command; a foreign/absent
successor at the final writes answers 404.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

from tests.test_incarnation_chat_send import (
    MODEL_COPY,
    _install_after,
    _install_before,
    _make_send_app,
)
from tests.test_incarnation_workflow import (
    HEADERS,
    PRINCIPAL,
    SCENARIOS,
    SUCCESSOR_DECISION,
    _absent,
)


async def _project(
    app: Any,
    command: str = "find",
    args: str = "README",
    arm: Callable[[], Awaitable[None] | None] | None = None,
) -> tuple[int, dict[str, Any]]:
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
        selected = await client.post(
            "/ui/api/session-model",
            headers=HEADERS,
            json={"provider": "local", "model": "local-default"},
        )
        assert selected.status == 200, await selected.text()
        if arm is not None:
            armed = arm()
            if armed is not None:
                await armed
        response = await client.post(
            "/ui/api/tools/project",
            json={"command": command, "args": args},
            headers=HEADERS,
        )
        return response.status, await response.json()
    finally:
        await client.close()


def _assert_successor_untouched(app: Any, scenario: Any) -> None:
    state = app["ui_hub"]._sessions.get("s1")
    if scenario is _absent:
        # The stale command does not recreate the absent id.
        assert state is None
        return
    assert state is not None
    assert state.status_state == "error"
    assert state.messages == []
    assert state.decision_packet == SUCCESSOR_DECISION


def test_project_after_model_snapshot_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            status, payload = await _project(
                app,
                arm=lambda app=app, scenario=scenario: _install_after(
                    app,
                    "get_session_model",
                    scenario,
                    decision=deepcopy(SUCCESSOR_DECISION),
                    **MODEL_COPY,
                ),
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_project_after_workflow_snapshot_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()

            async def arm(app: Any = app, scenario: Any = scenario) -> None:
                _install_after(
                    app,
                    "get_session_workflow",
                    scenario,
                    decision=deepcopy(SUCCESSOR_DECISION),
                    **MODEL_COPY,
                )

            status, payload = await _project(app, arm=arm)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_project_before_user_append_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _install_before(
                app,
                "append_message",
                scenario,
                decision=deepcopy(SUCCESSOR_DECISION),
                **MODEL_COPY,
            )
            status, payload = await _project(app)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_project_github_approval_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            # Successor lands at the approval decision publication:
            # no approval is created on (or for) the successor.
            _install_before(
                app,
                "set_session_decision",
                scenario,
                decision=deepcopy(SUCCESSOR_DECISION),
                **MODEL_COPY,
            )
            status, payload = await _project(
                app, command="github_import", args="https://github.com/example/repo"
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert "approval_request" not in payload
            assert agent.respond_calls == 0
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_project_final_write_successor_keeps_committed_result() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            # Successor lands at the assistant append (second
            # append_message), after the agent effect committed on
            # the captured incarnation.
            _install_before(
                app,
                "append_message",
                scenario,
                call=2,
                decision=deepcopy(SUCCESSOR_DECISION),
                **MODEL_COPY,
            )
            status, payload = await _project(app)
            assert agent.respond_calls == 1
            if expected_status == 404:
                assert status == 404, payload
                assert payload["error"]["code"] == expected_code
            else:
                # Own successor: committed result reported from
                # predecessor snapshots, no successor state, and
                # the answer does not invite a duplicate command.
                assert status == 200, payload
                assert [m["content"] for m in payload["workspace_messages"]] == [
                    "/project find README",
                    "ok",
                ]
                assert payload["decision"] is None
                assert payload["messages"] == []
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_project_github_clone_committed_result_and_refusal(monkeypatch: Any, tmp_path: Any) -> None:
    from server import http_api as api
    from server.agent_provider import AgentScope

    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            clone_calls = [0]

            async def fake_clone(
                _app: Any = app,
                _scenario: Any = scenario,
                _clone_calls: Any = clone_calls,
                **kwargs: Any,
            ) -> tuple[bool, str]:
                del kwargs
                _clone_calls[0] += 1
                # Successor lands while the clone (the committed
                # external effect) is running.
                await _scenario(_app, decision=deepcopy(SUCCESSOR_DECISION), **MODEL_COPY)
                return True, "ok"

            monkeypatch.setattr(api, "_clone_github_repository", fake_clone)
            monkeypatch.setattr(
                api,
                "_resolve_github_target",
                lambda repo_url, **kwargs: (tmp_path / "repo", "github/example/repo"),
            )
            monkeypatch.setattr(
                api,
                "_index_imported_project",
                lambda relative_path, **kwargs: (True, "Code=1", None),
            )

            async def arm(app: Any = app) -> None:
                await app["session_store"].approve(
                    AgentScope(PRINCIPAL, "s1"), {"NETWORK_RISK", "EXEC_ARBITRARY"}
                )

            status, payload = await _project(
                app,
                command="github_import",
                args="https://github.com/example/repo",
                arm=arm,
            )
            assert clone_calls[0] == 1
            assert agent.respond_calls == 0
            if expected_status == 404:
                assert status == 404, payload
                assert payload["error"]["code"] == expected_code
            else:
                assert status == 200, payload
                assert payload["github_import"] == {
                    "cloned": True,
                    "indexed": True,
                    "index_error_code": None,
                }
                contents = [m["content"] for m in payload["workspace_messages"]]
                assert contents[0].startswith("/project github_import")
                assert "GitHub import completed" in contents[1]
                assert payload["decision"] is None
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_project_current_incarnation_still_applies() -> None:
    async def run() -> None:
        app, agent = _make_send_app()
        status, payload = await _project(app)
        assert status == 200, payload
        assert agent.respond_calls == 1
        assert [m["content"] for m in payload["workspace_messages"]] == [
            "/project find README",
            "ok",
        ]
        assert payload["lane"] == "workspace"
        assert payload["mwv_report"] is None
        state = app["ui_hub"]._sessions["s1"]
        assert state.status_state == "ok"
        assert len(state.messages) == 2

        # Github approval on the current incarnation still
        # publishes its decision.
        app, agent = _make_send_app()
        status, payload = await _project(
            app, command="github_import", args="https://github.com/example/repo"
        )
        assert status == 200, payload
        assert isinstance(payload["approval_request"], dict)
        assert payload["decision"] is not None
        assert agent.respond_calls == 0

    asyncio.run(run())
