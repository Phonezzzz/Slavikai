"""Incarnation-bound workspace mutations (root/index/git/file/run).

The workspace mutation handlers resolved the session owner and
then worked by session id alone: root select wrote the new root
(or published its approval decision) onto whatever incarnation
held the id after the body/security awaits, index indexed the
successor's root into the caller's vectors, git stage/unstage/
commit ran in the successor's root (or published the approval
decision onto it), and the file/run tool lane applied the
successor's runtime state and root to the caller's agent and
executed the write/run there. A successor installed in any await
window (import replace/merge-overwrite takes no agent lock) --
including a foreign principal's -- therefore received the stale
mutation, and an absent id was recreated by the root/decision
writes.

Admission now captures the owned incarnation after resolve,
before snapshot reads, rechecks principal+incarnation around the
snapshot reads and before every external effect, and binds the
hub mutations (root write, approval decisions, plan-step
projection) atomically under the hub lock. A same-principal
successor refuses 409 session_replaced, a foreign or absent one
404 session_not_found (no existence oracle, no successor root or
decision in the answer), and a pre-effect refusal mutates and
executes nothing and recreates no absent id. An effect already
committed on the captured incarnation is reported to an own
successor from predecessor snapshots without inviting a
duplicate; a foreign/absent successor at the final write answers
404. Workspace reads (tree/file-get/git-diff/status/browse/
root-get) are a separate remainder.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from server.http.handlers import workspace as workspace_handlers
from shared.models import ToolResult
from tests.test_incarnation_chat_send import MODEL_COPY, _install_after, _make_send_app
from tests.test_incarnation_workflow import (
    HEADERS,
    PRINCIPAL,
    SCENARIOS,
    SUCCESSOR_DECISION,
    _absent,
)

SUCCESSOR_ROOT = "/tmp/successor-root-incarnation"
TARGET_ROOT = "/tmp/target-root-incarnation"


async def _request(
    app: Any,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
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
        response = await getattr(client, method)(path, json=body, headers=HEADERS)
        return response.status, await response.json()
    finally:
        await client.close()


def _assert_successor_untouched(app: Any, scenario: Any) -> None:
    state = app["ui_hub"]._sessions.get("s1")
    if scenario is _absent:
        assert state is None
        return
    assert state is not None
    assert state.status_state == "error"
    assert state.decision_packet == SUCCESSOR_DECISION
    assert state.workspace_root == SUCCESSOR_ROOT


def _successor_overrides() -> dict[str, Any]:
    return {
        "decision": deepcopy(SUCCESSOR_DECISION),
        "workspace_root": SUCCESSOR_ROOT,
        **MODEL_COPY,
    }


def test_root_select_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, _agent = _make_send_app()
            original = workspace_handlers._resolve_owned_root_candidate
            workspace_handlers._resolve_owned_root_candidate = (  # type: ignore[assignment]
                lambda *a, **k: Path(TARGET_ROOT)
            )
            try:
                status, payload = await _request(
                    app,
                    "post",
                    "/ui/api/workspace/root/select",
                    {"root_path": TARGET_ROOT},
                    arm=lambda app=app, scenario=scenario: _install_after(
                        app, "get_session_workflow", scenario, **_successor_overrides()
                    ),
                )
            finally:
                workspace_handlers._resolve_owned_root_candidate = original  # type: ignore[assignment]
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert SUCCESSOR_ROOT not in str(payload)
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_index_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, _agent = _make_send_app()
            indexed: list[str] = []
            original = workspace_handlers._index_workspace_root

            def record(root: Any, _indexed: Any = indexed, **kwargs: Any) -> dict[str, Any]:
                _indexed.append(str(root))
                return {"indexed": 1}

            workspace_handlers._index_workspace_root = record  # type: ignore[assignment]
            try:
                status, payload = await _request(
                    app,
                    "post",
                    "/ui/api/workspace/index",
                    None,
                    arm=lambda app=app, scenario=scenario: _install_after(
                        app, "get_session_workflow", scenario, **_successor_overrides()
                    ),
                )
            finally:
                workspace_handlers._index_workspace_root = original  # type: ignore[assignment]
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert indexed == []
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


async def _approve_exec(app: Any) -> None:
    from server.http.common.runtime_contract import AgentScope

    await app["session_store"].approve(
        AgentScope(principal_id=PRINCIPAL, session_id="s1"), {"EXEC_ARBITRARY"}
    )


def test_git_stage_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, _agent = _make_send_app()
            staged: list[str] = []
            original = workspace_handlers.git_stage

            def record(
                root: Any, paths: Any, *, all_files: bool, _staged: Any = staged
            ) -> tuple[bool, str]:
                _staged.append(str(root))
                return True, "staged"

            workspace_handlers.git_stage = record  # type: ignore[assignment]
            try:
                status, payload = await _request(
                    app,
                    "post",
                    "/ui/api/workspace/git/stage",
                    {"all": True},
                    arm=lambda app=app, scenario=scenario: _arm_git(app, scenario),
                )
            finally:
                workspace_handlers.git_stage = original  # type: ignore[assignment]
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert staged == []
            assert SUCCESSOR_ROOT not in str(payload)
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


async def _arm_git(app: Any, scenario: Any) -> None:
    await _approve_exec(app)
    _install_after(app, "get_workspace_root", scenario, **_successor_overrides())


def test_git_approval_decision_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, _agent = _make_send_app()
            # No EXEC_ARBITRARY approval: the handler publishes an
            # approval decision instead of running git. The
            # successor carries an identical model copy, so the
            # model-bound decision CAS alone passes it.
            status, payload = await _request(
                app,
                "post",
                "/ui/api/workspace/git/commit",
                {"message": "stale commit"},
                arm=lambda app=app, scenario=scenario: _install_after(
                    app, "capture_owned_session_incarnation", scenario, **_successor_overrides()
                ),
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def _record_tool(agent: Any) -> list[str]:
    calls: list[str] = []

    def call_tool(tool_name: str, args: Any = None, raw_input: str = "") -> ToolResult:
        calls.append(tool_name)
        return ToolResult.success({"output": "done", "exit_code": 0})

    agent.call_tool = call_tool
    return calls


def test_file_put_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            calls = _record_tool(agent)
            status, payload = await _request(
                app,
                "put",
                "/ui/api/workspace/file",
                {"path": "a.txt", "content": "stale"},
                arm=lambda app=app, scenario=scenario: _install_after(
                    app, "capture_owned_session_incarnation", scenario, **_successor_overrides()
                ),
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert calls == []
            assert SUCCESSOR_ROOT not in str(payload)
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_file_put_committed_effect_final_write() -> None:
    """Successor landing during the tool effect: own successor is
    told the committed write (predecessor root, no duplicate
    invitation), foreign/absent answers 404."""
    cases = (
        (PRINCIPAL, 200, None),
        ("other_principal", 404, "session_not_found"),
        (None, 404, "session_not_found"),
    )

    async def run() -> None:
        for successor_principal, expected_status, expected_code in cases:
            app, agent = _make_send_app()
            hub = app["ui_hub"]
            calls: list[str] = []

            def call_tool(
                tool_name: str,
                args: Any = None,
                raw_input: str = "",
                _principal: Any = successor_principal,
                _calls: Any = calls,
                _hub: Any = hub,
            ) -> ToolResult:
                _calls.append(tool_name)
                if _principal is None:
                    _hub._sessions.pop("s1", None)
                else:
                    state = deepcopy(_hub._sessions["s1"])
                    state.incarnation_id = "successor-incarnation"
                    state.principal_id = _principal
                    state.decision_packet = deepcopy(SUCCESSOR_DECISION)
                    state.workspace_root = SUCCESSOR_ROOT
                    _hub._sessions["s1"] = state
                return ToolResult.success({"output": "done"})

            agent.call_tool = call_tool
            status, payload = await _request(
                app,
                "put",
                "/ui/api/workspace/file",
                {"path": "a.txt", "content": "committed"},
            )
            assert status == expected_status, payload
            assert calls == ["workspace_write"]
            if expected_code is None:
                assert payload["saved"] is True
                assert payload["root_path"] != SUCCESSOR_ROOT
            else:
                assert payload["error"]["code"] == expected_code
                assert SUCCESSOR_ROOT not in str(payload)
            state = hub._sessions.get("s1")
            if successor_principal is None:
                assert state is None
            else:
                assert state is not None
                assert state.decision_packet == SUCCESSOR_DECISION
                assert state.workspace_root == SUCCESSOR_ROOT

    asyncio.run(run())


def test_workspace_mutations_current_incarnation_still_apply() -> None:
    async def run() -> None:
        app, agent = _make_send_app()
        calls = _record_tool(agent)
        original_candidate = workspace_handlers._resolve_owned_root_candidate
        original_index = workspace_handlers._index_workspace_root
        original_stage = workspace_handlers.git_stage
        workspace_handlers._resolve_owned_root_candidate = (  # type: ignore[assignment]
            lambda *a, **k: Path(TARGET_ROOT)
        )
        workspace_handlers._index_workspace_root = lambda root, **k: {"indexed": 2}  # type: ignore[assignment]
        workspace_handlers.git_stage = lambda root, paths, *, all_files: (True, "ok")  # type: ignore[assignment]
        try:
            status, payload = await _request(
                app,
                "put",
                "/ui/api/workspace/file",
                {"path": "a.txt", "content": "fresh"},
            )
            assert status == 200, payload
            assert payload["saved"] is True
            assert calls == ["workspace_write"]
            status, payload = await _request(
                app,
                "post",
                "/ui/api/workspace/root/select",
                {"root_path": TARGET_ROOT},
                arm=lambda: _approve_exec(app),
            )
            assert status == 200, payload
            assert payload["applied"] is True
            assert app["ui_hub"]._sessions["s1"].workspace_root == TARGET_ROOT

            status, payload = await _request(app, "post", "/ui/api/workspace/index", None)
            assert status == 200, payload
            assert payload["indexed"] == 2

            status, payload = await _request(
                app, "post", "/ui/api/workspace/git/stage", {"all": True}
            )
            assert status == 200, payload
            assert payload["ok"] is True

        finally:
            workspace_handlers._resolve_owned_root_candidate = original_candidate  # type: ignore[assignment]
            workspace_handlers._index_workspace_root = original_index  # type: ignore[assignment]
            workspace_handlers.git_stage = original_stage  # type: ignore[assignment]

    asyncio.run(run())


def test_workspace_reads_refuse_successors_during_root_resolution() -> None:
    async def run() -> None:
        for path in (
            "/ui/api/workspace/tree",
            "/ui/api/workspace/file?path=secret.txt",
            "/ui/api/workspace/git-diff",
            "/ui/api/workspace/git/status",
            "/ui/api/workspace/browse",
            "/ui/api/workspace/root",
        ):
            for scenario, expected_status, expected_code in SCENARIOS:
                app, _agent = _make_send_app()
                status, payload = await _request(
                    app,
                    "get",
                    path,
                    arm=lambda app=app, scenario=scenario: _install_after(
                        app, "get_workspace_root", scenario, **_successor_overrides()
                    ),
                )
                assert status == expected_status, (path, payload)
                assert payload["error"]["code"] == expected_code
                assert SUCCESSOR_ROOT not in str(payload)
                _assert_successor_untouched(app, scenario)

    asyncio.run(run())
