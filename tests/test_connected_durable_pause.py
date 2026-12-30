"""Restarted connected approval only on an exact, settled, pinned run.

The HTTP transport is inert; the actual Agent/Gateway/Recorder/SQLite resume
path and server-owned adapter are exercised, with query-only synthetic router.
"""

import asyncio
import json

import pytest
import requests

from core.agent import Agent
from core.agent_tools import ChatApprovalUnavailable
from core.approval_policy import ApprovalRequired
from core.task_run_storage import TaskRunStore
from llm.local_http_brain import LocalHttpBrain
from llm.types import ModelConfig
from server.connected_session_dispatch import ConnectedSessionDispatch
from shared.executor_protocol import ExecutorBinding
from shared.models import LLMMessage, ToolResult
from shared.project_pin import ProjectPin
from shared.task_context import ConnectedTaskAnchor
from shared.task_run import RunScope, RunState, TransitionAuthority
from shared.tool_capture import CaptureBinding
from tests.s1_native_fixture import native_reply

CRITERION = "c" * 64
CONFIG = ModelConfig(
    "local",
    "qwen3:8b",
    base_url="http://127.0.0.1:11439/api/chat",
    thinking_enabled=False,
    reasoning_effort="instant",
    max_tokens=128,
    context_limit_tokens=8192,
    context_limit_source="verified_capability",
    input_budget_chars=40000,
)
SCOPE = RunScope("owner", "session")
GOAL = "Inspect the project source without changing files."


class Router:
    def __init__(self, assignment):
        self.assignment = assignment
        self.online = True
        self.criterion = CRITERION
        self.dispatches = []
        self.queries = []
        self.receipts = {}

    def binding(self, principal_id, project_id):
        return self.assignment if (principal_id, project_id) == ("owner", "project") else None

    def criterion_sha256(self, binding):
        return self.criterion if binding == self.assignment else None

    def supports(self, binding, tool_name):
        return (
            self.online
            and binding == self.assignment
            and tool_name
            in {
                "workspace_list",
                "workspace_read",
                "executor_verify",
            }
        )

    async def dispatch(self, binding, run_id, operation_id, name, args, *, file_limit=None):
        self.dispatches.append((run_id, operation_id, name, args))
        if name == "executor_verify":
            result = ToolResult.success(
                {"exit_code": 0, "stdout": "ok", "stderr": "", "publication": "none"},
                meta={"execution_started": True},
            )
        else:
            result = ToolResult.success({"output": "synthetic source"})
        self.receipts[(run_id, operation_id)] = result
        return result

    async def lookup_receipt(self, binding, run_id, operation_id):
        self.queries.append((run_id, operation_id))
        return self.receipts[(run_id, operation_id)]


def _agent(tmp_path, adapter, store):
    agent = Agent(
        brain=LocalHttpBrain(CONFIG),
        user_id=SCOPE.principal_id,
        connected_dispatch=adapter,
        run_stop_store=store,
        enable_tools={"safe_mode": True},
        memory_db_path=str(tmp_path / "memory.db"),
        vectors_db_path=str(tmp_path / "vectors.db"),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )
    agent.main_config = CONFIG
    agent.set_session_context(SCOPE.session_id, set())
    agent.set_runtime_state(
        mode="auto", active_plan=None, active_task=None, enforce_plan_guard=False
    )

    # A qualified read requiring an exact owner approval is safe to preserve
    # as a bounded path-only subject. Local handler must never execute.
    def forbidden(_request):
        raise AssertionError("local connected handler entered")

    agent.tool_registry.register(
        "workspace_read",
        forbidden,
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Remote read with approval",
        parameters_schema={"type": "object", "properties": {"path": {"type": "string"}}},
    )
    return agent


def _response(tool=None, path=None):
    message = {"content": "Completed remote inspection" if tool is None else ""}
    if tool is not None:
        message["tool_calls"] = [
            {
                "id": tool,
                "type": "function",
                "function": {"name": tool, "arguments": json.dumps({"path": path})},
            }
        ]
    result = requests.Response()
    result.status_code = 200
    result._content = json.dumps(native_reply(message, 60, 40)).encode()
    result._content_consumed = True
    result.headers["Content-Type"] = "application/json"
    return result


@pytest.mark.parametrize(
    "fault", [None, "pin", "criterion", "receipt", "provider_pending", "dispatch_pending"]
)
def test_restart_connected_pause_is_exact_and_never_replays_previous_receipt(
    tmp_path, monkeypatch, fault
):
    async def scenario():
        assignment = ExecutorBinding("owner", "project", "machine", "gen", 1, "root")
        pin = ProjectPin("project", assignment.digest)
        current = {"pin": pin}
        router = Router(assignment)

        def adapter():
            return ConnectedSessionDispatch(
                principal_id="owner",
                session_id="session",
                pin=pin,
                router=router,
                loop=asyncio.get_running_loop(),
                current_pin=lambda: current["pin"],
            )

        store = TaskRunStore(tmp_path / "runs.db")
        row = store.admit(
            SCOPE,
            request_key="connected-restart",
            goal=GOAL,
            mode="auto",
            request_fingerprint="a" * 64,
            context_messages=[LLMMessage(role="user", content=GOAL)],
            connected_anchor=ConnectedTaskAnchor(pin, CRITERION),
        )
        row = store.transition(
            SCOPE,
            row.task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_claimed",
        )
        responses = iter(
            [_response("workspace_list", "."), _response("workspace_read", "src.py"), _response()]
        )
        monkeypatch.setattr("llm.local_http_brain.requests.post", lambda *a, **k: next(responses))
        first = _agent(tmp_path, adapter(), store)
        with pytest.raises(ApprovalRequired):
            await asyncio.to_thread(
                first.auto_preset.run, GOAL, capture_binding=CaptureBinding(store, row)
            )
        assert [x[2] for x in router.dispatches] == ["workspace_list"]
        pause = store.run_state(SCOPE, row.task_run_id)
        assert pause.continuation is not None and pause.continuation.paused_call is not None
        assert pause.continuation.paused_call.request_json is not None
        # All prior effects and model usage in durable stores; the next agent
        # has no in-process continuation or earlier raw model transcript.
        if fault == "provider_pending":
            # Connection dropped after another admitted model attempt began.
            # Use underlying authority route/cap from first real attempt.
            import sqlite3

            with sqlite3.connect(store.path) as conn:
                route, cap = conn.execute(
                    "SELECT route_digest, token_cap FROM run_provider_attempts LIMIT 1"
                ).fetchone()
            store.reserve_provider_attempt(
                SCOPE, row.task_run_id, route_digest=route, token_cap=cap, reserved_tokens=10
            )
        if fault == "dispatch_pending":
            store.admit_tool_dispatch(
                "owner", row.task_run_id, "workspace_read", "a" * 64, session_id="session"
            )
        store._mark_unfinished_for_recovery()
        reopened = TaskRunStore(store.path)
        if fault == "pin":
            current["pin"] = None
        elif fault == "criterion":
            router.criterion = "d" * 64
        elif fault == "receipt":
            router.receipts.pop(next(iter(router.receipts)))
        fresh = _agent(tmp_path, adapter(), reopened)
        assert fresh.auto_preset._paused_runs == {}
        before = reopened.get(SCOPE, row.task_run_id)
        assert before.state == RunState.RECOVERY_REQUIRED
        if fault is not None:
            with pytest.raises(ChatApprovalUnavailable):
                await asyncio.to_thread(
                    fresh.resume_restarted_auto_run, row.task_run_id, store=reopened
                )
            assert reopened.get(SCOPE, row.task_run_id) == before
            assert [x[2] for x in router.dispatches] == ["workspace_list"]
        else:
            result = await asyncio.to_thread(
                fresh.resume_restarted_auto_run, row.task_run_id, store=reopened
            )
            assert "Completed remote inspection" in result.text
            assert [x[2] for x in router.dispatches] == [
                "workspace_list",
                "workspace_read",
                "executor_verify",
            ]
            assert router.queries == [(row.task_run_id, router.dispatches[0][1])]
            assert reopened.get(SCOPE, row.task_run_id).state == RunState.RUNNING
            with pytest.raises(ChatApprovalUnavailable):
                await asyncio.to_thread(
                    fresh.resume_restarted_auto_run, row.task_run_id, store=reopened
                )
            assert len(router.dispatches) == 3

    asyncio.run(scenario())
