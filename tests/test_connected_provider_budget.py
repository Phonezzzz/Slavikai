"""S1 at-wire ModelBudget cases with inert HTTP transport; no paid calls."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
import requests

from core.approval_policy import ApprovalContext
from core.run_state_stop import UnifiedStop
from core.task_run_storage import TaskRunStore
from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop
from llm.local_http_brain import LocalHttpBrain
from llm.types import ModelConfig
from shared.models import LLMMessage
from shared.task_run import RunScope, RunState, TransitionAuthority
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry

SCOPE = RunScope("alice", "session")
CONFIG = ModelConfig(
    "local",
    "qwen3:8b",
    base_url="http://127.0.0.1:11439/api/chat",
    thinking_enabled=False,
    reasoning_effort="instant",
    max_tokens=128,
    context_limit_tokens=2048,
    context_limit_source="verified_capability",
    input_budget_chars=40000,
)


class _Connected:
    def supports(self, name: str) -> bool:
        return False

    def allows_local(self, name: str) -> bool:
        return False


def _setup(tmp_path: Path):
    store = TaskRunStore(tmp_path / "runs.db")
    run = store.admit(
        SCOPE, request_key="model-run", goal="budget", mode="auto", request_fingerprint="a" * 64
    )
    store.transition(
        SCOPE,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    return store, run.task_run_id


def _response(status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = (
        b'{"model":"qwen3:8b","done":true,"done_reason":"stop",'
        b'"message":{"role":"assistant","content":"ok"},"prompt_eval_count":60,"eval_count":40}'
    )
    response._content_consumed = True
    response.headers["Content-Type"] = "application/json"
    return response


def _run(tmp_path: Path, store: TaskRunStore, run_id: str, cap: int, config=CONFIG, token=None):
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "calls.jsonl"))
    gateway = ToolGateway(
        registry,
        approval_context=ApprovalContext(False, SCOPE.session_id, set()),
        stop_fence=UnifiedStop(store),
        stop_principal_id=SCOPE.principal_id,
        stop_run_id=run_id,
        connected_dispatch=_Connected(),
    )  # type: ignore[arg-type]
    return AgentToolLoop(max_model_tokens=cap).run(
        brain=LocalHttpBrain(config),
        gateway=gateway,
        messages=[LLMMessage(role="user", content="budget test")],
        tools=[],
        config=config,
        cancellation_token=token,
    )


def test_connected_refuses_before_first_http_when_reservation_exceeds_cap(tmp_path, monkeypatch):
    store, run_id = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(
        "llm.local_http_brain.requests.post", lambda *a, **k: calls.append(k) or _response()
    )
    result = _run(tmp_path, store, run_id, cap=1000)
    assert result.error == "model_token_budget_exhausted"
    assert calls == []


def test_connected_retry_cannot_bypass_durable_cap(tmp_path, monkeypatch):
    store, run_id = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(
        "llm.local_http_brain.requests.post", lambda *a, **k: calls.append(k) or _response(429)
    )
    from core.tool_loop import ToolLoopExecutionError

    with pytest.raises(ToolLoopExecutionError):
        _run(tmp_path, store, run_id, cap=2048)
    assert len(calls) == 1
    assert _run(tmp_path, store, run_id, cap=2048).error == "model_token_budget_exhausted"
    assert len(calls) == 1


def test_connected_budget_survives_restart_and_pins_cap_and_route(tmp_path, monkeypatch):
    store, run_id = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(
        "llm.local_http_brain.requests.post", lambda *a, **k: calls.append(k) or _response()
    )
    assert _run(tmp_path, store, run_id, cap=2150).error is None
    reopened = TaskRunStore(store.path)
    assert _run(tmp_path, reopened, run_id, cap=2150).error is None
    assert _run(tmp_path, reopened, run_id, cap=2200).error == "model_budget_route_changed"
    assert _run(tmp_path, reopened, run_id, cap=2150).error == "model_token_budget_exhausted"
    assert len(calls) == 2


def test_connected_stop_and_missing_qualification_refused_before_wire(tmp_path, monkeypatch):
    store, run_id = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(
        "llm.local_http_brain.requests.post", lambda *a, **k: calls.append(k) or _response()
    )
    result = _run(
        tmp_path,
        store,
        run_id,
        cap=4096,
        config=replace(CONFIG, context_limit_source="route_configuration"),
    )
    assert result.error == "model_budget_route_unqualified"
    store.request_run_stop(SCOPE.principal_id, run_id)
    result = _run(tmp_path, store, run_id, cap=4096)
    assert result.error == "run_stop_fence_active"
    assert calls == []


def test_connected_unknown_wire_attempt_retains_reservation_and_refuses_replay(
    tmp_path, monkeypatch
):
    from core.tool_loop import ToolLoopExecutionError
    from llm.retry import ProviderRequestError

    store, run_id = _setup(tmp_path)
    calls = []

    def lose_receipt(*args, **kwargs):
        calls.append(kwargs)
        raise requests.ReadTimeout("synthetic connection broke after dispatch")

    monkeypatch.setattr("llm.local_http_brain.requests.post", lose_receipt)
    with pytest.raises(ToolLoopExecutionError) as failed:
        _run(tmp_path, store, run_id, cap=4096)
    assert isinstance(failed.value.cause, ProviderRequestError)
    assert failed.value.cause.outcome_unknown
    reopened = TaskRunStore(store.path)
    snapshot = reopened.run_provider_budget_status(SCOPE, run_id)
    assert snapshot["status"] == "unconfirmed"
    assert snapshot["reserved_tokens"] == 2048
    assert snapshot["pending_attempts"] == 1
    assert snapshot["remaining_tokens"] == 2048
    assert _run(tmp_path, reopened, run_id, cap=4096).error == "model_usage_unknown"
    assert len(calls) == 1
    assert not reopened.run_targets_reconciled(SCOPE, run_id)
    with pytest.raises(LookupError):
        reopened.run_provider_budget_status(RunScope("bob", "session"), run_id)


def test_connected_usage_beyond_qualified_bound_is_not_released(tmp_path, monkeypatch):
    store, run_id = _setup(tmp_path)
    calls = []
    response = _response()
    response._content = (
        b'{"model":"qwen3:8b","done":true,"done_reason":"stop",'
        b'"message":{"role":"assistant","content":"ok"},"prompt_eval_count":60,"eval_count":129}'
    )
    monkeypatch.setattr(
        "llm.local_http_brain.requests.post", lambda *a, **k: calls.append(k) or response
    )
    result = _run(tmp_path, store, run_id, cap=4096)
    assert result.error == "model_usage_unknown"
    assert store.run_provider_budget_status(SCOPE, run_id)["reserved_tokens"] == 2048
    assert len(calls) == 1


def test_connected_tool_cannot_admit_while_provider_result_is_unknown(tmp_path):
    from shared.models import ToolRequest, ToolResult
    from shared.workspace_binding import WorkspaceBinding

    store, run_id = _setup(tmp_path)
    store.reserve_provider_attempt(
        SCOPE, run_id, route_digest="a" * 64, token_cap=4096, reserved_tokens=2048
    )
    effects = []

    class Adapter(_Connected):
        def supports(self, name):
            return name == "probe_read"

        def workspace_binding(self, session_id):
            return WorkspaceBinding("remote-id", SCOPE.principal_id, session_id, "rev")

        def dispatch(self, request, *, run_id, operation_id):
            effects.append(operation_id)
            return ToolResult.success()

    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "calls.jsonl"))
    registry.register(
        "probe_read", lambda request: pytest.fail("must never fallback locally"), capability="read"
    )
    gateway = ToolGateway(
        registry,
        approval_context=ApprovalContext(False, SCOPE.session_id, set()),
        stop_fence=UnifiedStop(store),
        stop_principal_id=SCOPE.principal_id,
        stop_run_id=run_id,
        connected_dispatch=Adapter(),
    )
    result = gateway.call(ToolRequest("probe_read"))
    assert not result.ok
    assert result.meta["reason_code"] == "run_dispatch_unresolved"
    assert effects == []


@pytest.mark.parametrize("unknown_receipt", [False, True])
def test_connected_isolated_test_then_write_only_with_known_no_publication(
    tmp_path, unknown_receipt
):
    from core.tool_gateway import AutoFileEffects
    from shared.models import ToolRequest, ToolResult
    from shared.workspace_binding import WorkspaceBinding

    store, run_id = _setup(tmp_path)
    observed = []

    class Adapter(_Connected):
        def supports(self, name):
            return name in {"workspace_terminal_run", "workspace_write"}

        def workspace_binding(self, session_id):
            return WorkspaceBinding("remote-id", SCOPE.principal_id, session_id, "rev")

        def dispatch(self, request, *, run_id, operation_id):
            observed.append(request.name)
            if request.name == "workspace_terminal_run":
                if unknown_receipt:
                    return ToolResult.failure(
                        "lost receipt",
                        meta={"execution_started": None, "execution_review_required": True},
                    )
                # A nonzero real test is still known to have discarded its stage.
                return ToolResult.failure(
                    "one test failed",
                    data={"publication": "none", "exit_code": 1},
                    meta={"execution_started": True, "workspace_changed_paths": []},
                )
            return ToolResult.success(meta={"workspace_changed_paths": ["test.py"]})

    effects = AutoFileEffects(2)
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "calls.jsonl"))
    registry.register(
        "workspace_terminal_run",
        lambda request: pytest.fail("must never fallback locally"),
        capability="exec",
    )
    registry.register(
        "workspace_write",
        lambda request: pytest.fail("must never fallback locally"),
        capability="write",
    )
    gateway = ToolGateway(
        registry,
        approval_context=ApprovalContext(False, SCOPE.session_id, set()),
        stop_fence=UnifiedStop(store),
        stop_principal_id=SCOPE.principal_id,
        stop_run_id=run_id,
        connected_dispatch=Adapter(),
        auto_file_effects=effects,
    )
    outcome = gateway.call(ToolRequest("workspace_terminal_run", {"command": "python3 -m pytest"}))
    assert not outcome.ok
    changed = gateway.call(ToolRequest("workspace_write", {"path": "test.py", "content": "fixed"}))
    if unknown_receipt:
        assert not changed.ok and effects.count is None
        assert observed == ["workspace_terminal_run"]
    else:
        assert changed.ok and effects.count == 1
        assert observed == ["workspace_terminal_run", "workspace_write"]
        assert not gateway.call(
            ToolRequest("workspace_terminal_run", {"command": "python3 -m pytest"})
        ).ok
        assert effects.count == 1


def test_legacy_terminal_cannot_assert_connected_no_publication(tmp_path):
    from core.tool_gateway import AutoFileEffects
    from shared.models import ToolRequest, ToolResult

    effects = AutoFileEffects(2)
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "calls.jsonl"))
    registry.register(
        "workspace_terminal_run",
        lambda request: ToolResult.success(
            {"publication": "none"}, meta={"execution_started": True, "workspace_changed_paths": []}
        ),
        capability="exec",
    )
    gateway = ToolGateway(registry, auto_file_effects=effects)
    assert gateway.call(ToolRequest("workspace_terminal_run", {"command": "python3 -m pytest"})).ok
    assert effects.count is None


@pytest.mark.parametrize(
    "cap,expected_wire,error", [(1000, 0, "model_token_budget_exhausted"), (2048, 1, None)]
)
def test_connected_cancellable_reservation_precedes_async_send(
    tmp_path, monkeypatch, cap, expected_wire, error
):
    store, run_id = _setup(tmp_path)
    calls = []

    async def wire(*args, **kwargs):
        calls.append(args)
        status = store.run_provider_budget_status(SCOPE, run_id)
        assert status["pending_attempts"] == 1
        assert status["reserved_tokens"] == 2048
        return _response()

    monkeypatch.setattr("llm.provider_http._post", wire)
    monkeypatch.setattr(
        "llm.local_http_brain.requests.post",
        lambda *a, **k: pytest.fail("cancellation token must reach transport"),
    )
    result = _run(tmp_path, store, run_id, cap=cap, token=asyncio.Event())
    assert result.error == error
    assert len(calls) == expected_wire
    assert store.run_provider_budget_status(SCOPE, run_id).get("pending_attempts", 0) == 0


def test_connected_cancellable_retry_eats_reservation(tmp_path, monkeypatch):
    store, run_id = _setup(tmp_path)
    calls = []

    async def wire(*args, **kwargs):
        calls.append(args)
        raise requests.HTTPError("refused", response=_response(429))

    monkeypatch.setattr("llm.provider_http._post", wire)
    from core.tool_loop import ToolLoopExecutionError

    with pytest.raises(ToolLoopExecutionError):
        _run(tmp_path, store, run_id, cap=2048, token=asyncio.Event())
    assert len(calls) == 1
    assert (
        _run(tmp_path, store, run_id, cap=2048, token=asyncio.Event()).error
        == "model_token_budget_exhausted"
    )
    assert len(calls) == 1
    assert store.run_provider_budget_status(SCOPE, run_id).get("pending_attempts", 0) == 0


def test_connected_cancellable_unknown_does_not_repeat(tmp_path, monkeypatch):
    from core.tool_loop import ToolLoopExecutionError
    from llm.retry import ProviderRequestError

    store, run_id = _setup(tmp_path)
    calls = []

    async def wire(*args, **kwargs):
        calls.append(args)
        raise requests.ReadTimeout("unknown")

    monkeypatch.setattr("llm.provider_http._post", wire)
    with pytest.raises(ToolLoopExecutionError) as failed:
        _run(tmp_path, store, run_id, cap=4096, token=asyncio.Event())
    assert isinstance(failed.value.cause, ProviderRequestError)
    assert failed.value.cause.outcome_unknown
    assert store.run_provider_budget_status(SCOPE, run_id)["pending_attempts"] == 1
    assert (
        _run(tmp_path, store, run_id, cap=4096, token=asyncio.Event()).error
        == "model_usage_unknown"
    )
    assert len(calls) == 1


def test_connected_cancellable_cancel_after_admission_keeps_unknown(tmp_path, monkeypatch):
    store, run_id = _setup(tmp_path)
    token = asyncio.Event()
    calls = []

    async def wire(*args, **kwargs):
        calls.append(args)
        token.set()
        raise asyncio.CancelledError()

    monkeypatch.setattr("llm.provider_http._post", wire)
    result = _run(tmp_path, store, run_id, cap=4096, token=token)
    assert result.cancelled
    assert store.run_provider_budget_status(SCOPE, run_id)["pending_attempts"] == 1
    assert not store.run_targets_reconciled(SCOPE, run_id)
    reopened = TaskRunStore(store.path)
    assert (
        _run(tmp_path, reopened, run_id, cap=4096, token=asyncio.Event()).error
        == "model_usage_unknown"
    )
    assert len(calls) == 1


def test_exact_ascii_wire_boundary_and_unknown_refuse_before_reservation(tmp_path, monkeypatch):
    from llm.prompt_budget import measure_provider_payload
    from llm.run_budget_guard import ModelBudgetRefused, RunProviderBudget
    from llm.types import ToolSpec

    store, run_id = _setup(tmp_path)
    config = replace(CONFIG, system_prompt="Ограничение: без сети")
    brain = LocalHttpBrain(config)
    payload = brain.prepare_provider_payload(
        [LLMMessage(role="user", content="Цель: не терять данные 🧪")],
        config,
        [ToolSpec(name="read", description="Прочитай текст")],
    )
    assert payload is not None
    limit = measure_provider_payload(payload).payload_chars
    import json

    assert limit == len(json.dumps(payload, ensure_ascii=True).encode("utf-8"))
    guard = RunProviderBudget(store, SCOPE, run_id, 4096)
    for cap, code in [
        (None, "model_input_budget_unknown"),
        (limit - 1, "model_input_budget_exhausted"),
    ]:
        with pytest.raises(ModelBudgetRefused, match=code):
            guard.reserve_local(replace(config, input_budget_chars=cap), brain.base_url, payload)
        assert guard.wire_attempts == 0
    accepted = guard.reserve_local(
        replace(config, input_budget_chars=limit), brain.base_url, payload
    )
    assert accepted
    assert guard.wire_attempts == 1
    assert store.run_provider_budget_status(SCOPE, run_id)["reserved_tokens"] == 2048
