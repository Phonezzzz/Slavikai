"""Connected execution never falls through to server-local command/verification lanes."""

import pytest

from core.auto_preset import AutoPresetRunner
from llm.stream_model import Done
from shared.models import LLMMessage
from tests.test_run_state_product_path import _agent
from tests.test_task_context_capsule import RecordingBrain


@pytest.mark.parametrize(
    "mode,goal",
    [("auto", "/project anything"), ("auto", "/end-session"), ("desktop", "inspect page")],
)
@pytest.mark.parametrize("stream", [False, True])
def test_connected_unsupported_route_refuses_before_local_dispatch(
    tmp_path, monkeypatch, mode, goal, stream
):
    from core.agent_response import ResponseProduced

    brain = RecordingBrain()
    agent = _agent(tmp_path, brain)
    agent._connected_dispatch = object()
    agent.set_runtime_state(mode=mode, active_plan=None, active_task=None, enforce_plan_guard=False)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("connected mode tried a server-local command")

    monkeypatch.setattr(agent, "handle_tool_command", forbidden)
    monkeypatch.setattr(agent, "_run_desktop_response", forbidden)
    input_messages = [LLMMessage(role="user", content=goal)]
    if stream:
        events = list(agent.respond_stream(input_messages))
        response = next(event.response for event in events if isinstance(event, ResponseProduced))
        assert isinstance(events[-1], Done) and events[-1].finish_reason == "error"
    else:
        response = agent.respond(input_messages)
    assert response.failure is not None
    assert response.failure.code == "connected_execution_route_unavailable"
    assert not calls and not brain.observed


def test_connected_auto_never_reads_or_verifies_local_workspace(tmp_path, monkeypatch):
    import core.auto_preset as auto

    brain = RecordingBrain()
    agent = _agent(tmp_path, brain)
    agent._connected_dispatch = object()
    local_calls = []

    def forbidden(*args, **kwargs):
        local_calls.append(True)
        raise AssertionError("connected mode tried local workspace inspection")

    for name in ("_read_criterion", "is_repo_workspace", "make_user_postcondition_reader"):
        monkeypatch.setattr(auto, name, forbidden)
    runner = AutoPresetRunner(agent, workspace_root=tmp_path)
    monkeypatch.setattr(runner, "_verifier_command_executor", forbidden)
    outcome = runner.run("inspect the connected project")
    assert not local_calls
    # The strict connected budget guard must also reject the unqualified fake model.
    assert not brain.observed
    from core.tool_loop import AgentToolLoopResult

    verification = runner._verify_after_loop(
        run_id="synthetic",
        goal="inspect",
        run_root=tmp_path,
        budgets=auto._resolve_auto_budgets(),
        loop_result=AgentToolLoopResult("done", []),
    )
    assert verification is not None and verification.error == "connected_verifier_unavailable"
    assert not outcome.canonical_outcome or not outcome.canonical_outcome.is_full_done
