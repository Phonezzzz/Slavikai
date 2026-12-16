"""E05-T05 review findings: the resume path is atomic, prove-first and durable.

Each test here pins one reviewed finding: a claim is a compare-and-swap, a
refusal writes nothing, a second pause keeps the facts the first restart proved,
a record stores only a trusted argument projection, a valid v1 record stays
readable history, an invalid boolean is corruption, and an unknown tool is never
treated as read-only.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from core.agent_tools import ChatApprovalUnavailable
from core.approval_policy import ApprovalRequest, ApprovalRequired
from core.auto_preset import (
    AutoContinuationUnavailable,
    AutoPresetRunner,
    _executed_state_changing,
)
from core.task_run_storage import TaskRunStore
from core.tool_loop import ExecutedToolCall
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import ToolResult
from shared.task_run import (
    APPROVAL_GRANT_TTL_SECONDS,
    CONTINUATION_SCHEMA_VERSION,
    ApprovalGrant,
    ApprovalGrantExpectation,
    RunContinuationState,
    RunState,
    RunStateCorruptError,
    canonical_json,
    sha256_hex,
)
from shared.tool_capture import CaptureBinding
from tests.test_run_state_product_path import PauseBrain, _agent, _durable_run
from tests.test_run_state_recovery import _pause, _register_counter
from tests.test_run_state_restart_process import _run_worker


def _continuation_version(store: TaskRunStore, scope: object, run_id: str) -> int:
    return store.run_state(scope, run_id).continuation_version


def _grant_expectation(state: object, attempt_id: str) -> ApprovalGrantExpectation:
    """The exact pause facts a production resume passes to the store."""
    continuation = state.continuation  # type: ignore[attr-defined]
    policy = state.policy  # type: ignore[attr-defined]
    paused_call = continuation.paused_call
    subject = continuation.pending_subject
    assert paused_call is not None and subject is not None and policy is not None
    return ApprovalGrantExpectation(
        continuation_version=state.continuation_version,  # type: ignore[attr-defined]
        attempt_id=attempt_id,
        call_id=paused_call.call_id,
        tool=paused_call.tool,
        subject_digest=subject.digest,
        request_sha256=paused_call.request_sha256,
        policy_sha256=policy.sha256,
        required_categories=paused_call.required_categories,
    )


def _record_grant_for_current_pause(store: TaskRunStore, scope: object, run_id: str) -> None:
    """Issue the grant a real pause writer would issue for the current revision."""
    state = store.run_state(scope, run_id)
    continuation = state.continuation
    policy = state.policy
    assert continuation is not None and policy is not None
    paused_call = continuation.paused_call
    subject = continuation.pending_subject
    assert paused_call is not None and subject is not None
    issued_at = datetime.now(UTC)
    store.record_approval_grant(
        scope,
        run_id,
        ApprovalGrant(
            grant_id=uuid4().hex,
            task_run_id=run_id,
            attempt_id=store.get(scope, run_id).attempt_id,
            call_id=paused_call.call_id,
            tool=paused_call.tool,
            subject_digest=subject.digest,
            request_sha256=paused_call.request_sha256,
            continuation_version=state.continuation_version,
            policy_sha256=policy.sha256,
            required_categories=paused_call.required_categories,
            issued_at=issued_at.isoformat(),
            expires_at=(issued_at + timedelta(seconds=APPROVAL_GRANT_TTL_SECONDS)).isoformat(),
        ),
    )


def _records(store: TaskRunStore) -> int:
    with sqlite3.connect(store.path) as conn:
        return conn.execute("SELECT COUNT(*) FROM run_state_records").fetchone()[0]


# Finding 1: a claim is one atomic transition on the revision that was read.


def test_only_one_claim_of_the_same_pause_wins(tmp_path: Path) -> None:
    agent_obj, store, binding, scope, _preset, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    claimed = replace(state.continuation, claimed=True, paused_call=None)

    first = store.claim_pause(
        scope,
        run_id,
        expected_version=state.continuation_version,
        continuation=claimed,
        approval=_grant_expectation(state, binding.run.attempt_id),
    )
    second = store.claim_pause(
        scope,
        run_id,
        expected_version=state.continuation_version,
        continuation=claimed,
        approval=_grant_expectation(state, binding.run.attempt_id),
    )

    assert (first, second) == (True, False)
    # Exactly one claim was appended: the loser wrote nothing.
    after = store.run_state(scope, run_id)
    assert after.continuation is not None and after.continuation.claimed is True
    assert after.continuation_version == state.continuation_version + 1


def test_a_claim_on_a_stale_revision_writes_nothing(tmp_path: Path) -> None:
    agent_obj, store, binding, scope, _preset, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    before = (_continuation_version(store, scope, run_id), _records(store))

    won = store.claim_pause(
        scope,
        run_id,
        expected_version=state.continuation_version - 1,
        continuation=replace(state.continuation, claimed=True),
        approval=_grant_expectation(state, binding.run.attempt_id),
    )

    assert won is False
    assert (_continuation_version(store, scope, run_id), _records(store)) == before


def test_a_concurrent_resume_dispatches_the_pending_call_once(tmp_path: Path) -> None:
    """Two processes that both read the pause must not both run it."""
    agent_obj, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    run = store.get(scope, run_id)
    # Both processes prove the same pause before either writes: proving is
    # read-only, so both hold the revision that was read.
    first = AutoPresetRunner(agent_obj, workspace_root=tmp_path)
    second = AutoPresetRunner(agent_obj, workspace_root=tmp_path)
    first.prove_durable_pause(store, run)
    second.prove_durable_pause(store, run)

    first.resume_durable(CaptureBinding(TaskRunStore(store.path), run))

    # The loser cannot claim the revision the winner consumed, so it never
    # dispatches the pending call a second time.
    with pytest.raises(AutoContinuationUnavailable, match="resume_already_claimed"):
        second.resume_durable(CaptureBinding(TaskRunStore(store.path), run))

    assert executed == ["pending_network"]
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.continuation.claimed is True


# Finding 2: a refused resume leaves state, version and history exactly as read.


def test_a_policy_mismatch_writes_no_transition_and_no_history(tmp_path: Path) -> None:
    agent_obj, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    # What the restarting server does on startup: the unfinished run waits for
    # recovery, and the refusal must leave it exactly there.
    store._mark_unfinished_for_recovery()
    assert store.get(scope, run_id).state is RunState.RECOVERY_REQUIRED
    before = (
        store.get(scope, run_id).state,
        _continuation_version(store, scope, run_id),
        _records(store),
    )
    assert executed == []

    # The restarted process sees a moved run: the recorded policy no longer matches.
    completed, marker = _run_worker(tmp_path, store.path, run_id, "policy")
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False and "policy_mismatch" in payload["error"]
    assert not marker.exists()

    after = (
        store.get(scope, run_id).state,
        _continuation_version(store, scope, run_id),
        _records(store),
    )
    assert after == before
    assert store.get(scope, run_id).state is RunState.RECOVERY_REQUIRED


# Finding 3: a second pause does not forget what the first restart proved.


def test_a_second_pause_keeps_the_first_failed_call(tmp_path: Path) -> None:
    class _FailThenAskAgain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):
            del config, tools
            tool_messages = [m for m in messages if m.role == "tool"]
            if not tool_messages:
                return LLMResult(
                    usage=LLMUsage(0, 0, 0),
                    text="read",
                    tool_calls=[ToolCall(id="bad-1", name="pending_failing", arguments={})],
                )
            if len(tool_messages) == 1:
                return LLMResult(
                    usage=LLMUsage(0, 0, 0),
                    text="ask",
                    tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
                )
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="ask again",
                tool_calls=[ToolCall(id="net-2", name="pending_network", arguments={})],
            )

    agent = _agent(tmp_path, _FailThenAskAgain())
    executed = _register_counter(agent)
    agent.tool_registry.register(
        "pending_failing",
        lambda request: ToolResult.failure("boom"),
        enabled=True,
        capability="read",
        risk_classes=[],
        description="Always fails",
        parameters_schema={"type": "object"},
    )
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)
    run_id = binding.run.task_run_id
    first = store.run_state(scope, run_id)
    assert first.continuation is not None
    assert first.continuation.prior_tool_failure is True

    fresh = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        fresh.resume_durable(type(binding)(store, store.get(scope, run_id)))

    second = store.run_state(scope, run_id)
    assert second.continuation is not None
    assert second.continuation.prior_tool_failure is True
    assert second.continuation.claimed is False
    assert executed == ["pending_network"]


# Finding 4: only a trusted projection of the call is stored, never the prompt.


def _pause_with_call(
    tmp_path: Path, *, arguments: dict[str, object], properties: dict[str, object] | None = None
):
    """A real pause whose pending call carries these arguments."""

    class _ArgBrain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):
            del config, tools
            if messages[-1].role == "tool":
                return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="batch",
                tool_calls=[ToolCall(id="net-1", name="pending_network", arguments=arguments)],
            )

    agent = _agent(tmp_path, _ArgBrain())
    executed: list[str] = []
    agent.tool_registry.register(
        "pending_network",
        lambda request: executed.append(request.name) or ToolResult.success({"output": "ok"}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={
            "type": "object",
            **({"properties": properties} if properties is not None else {}),
        },
    )
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)
    assert executed == []
    return agent, store, binding, scope, executed


def test_only_schema_declared_scalars_are_stored_and_replayed(tmp_path: Path) -> None:
    agent, store, binding, scope, executed = _pause_with_call(
        tmp_path,
        arguments={"path": "notes/today.txt"},
        properties={"path": {"type": "string"}},
    )
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.continuation.paused_call is not None
    call = state.continuation.paused_call
    assert call.request_json == json.dumps(
        {"name": "pending_network", "args": {"path": "notes/today.txt"}}, sort_keys=True
    )
    # The free-text prompt is rebuilt from typed facts, not stored.
    assert (call.prompt_what, call.prompt_why, call.prompt_risk) == ("", "", "")
    assert call.required_categories == ("NETWORK_RISK",)
    assert "notes/today.txt" not in call.prompt_what

    fresh = AutoPresetRunner(agent, workspace_root=tmp_path)
    fresh.resume_durable(CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id)))

    assert executed == ["pending_network"]


def test_an_undeclared_argument_withholds_the_subject(tmp_path: Path) -> None:
    agent, store, binding, scope, executed = _pause_with_call(
        tmp_path,
        arguments={"content": "secret file body"},
        properties={"path": {"type": "string"}},
    )
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.continuation.paused_call is not None
    assert state.continuation.paused_call.request_json is None
    assert "secret file body" not in canonical_json(state.continuation.to_payload())

    with pytest.raises(AutoContinuationUnavailable, match="resume_subject_unavailable"):
        AutoPresetRunner(agent, workspace_root=tmp_path).resume_durable(
            CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id))
        )
    assert executed == []


# Finding 5: a valid v1 record is history, readable but never replayed.


def test_a_valid_v1_record_is_read_as_history(tmp_path: Path) -> None:
    agent_obj, store, binding, scope, _preset, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    payload = canonical_json(
        {
            "schema_version": CONTINUATION_SCHEMA_VERSION - 1,
            "pending_subject": None,
            "operation_ids": [],
            "observation_ids": [],
            "next_step": 0,
        }
    )
    with sqlite3.connect(store.path) as conn, conn:
        from hashlib import sha256

        conn.execute(
            "INSERT INTO run_state_records"
            " (task_run_id, kind, version, schema_version, payload, payload_sha256, created_at)"
            " VALUES (?, 'continuation',"
            " (SELECT COALESCE(MAX(version), 0) + 1 FROM run_state_records"
            "  WHERE task_run_id = ? AND kind = 'continuation'), 1, ?, ?,"
            " '2026-12-08T00:00:00Z')",
            (run_id, run_id, payload, sha256(payload.encode("utf-8")).hexdigest()),
        )

    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    assert state.continuation.history_only is True
    assert state.policy is not None

    from core.run_state_recovery import restore_pause

    with pytest.raises(Exception, match="resume_version_unsupported"):
        restore_pause(state)


# Finding 6: an invalid boolean is corruption, never a substituted default.


@pytest.mark.parametrize(
    ("field", "value"),
    [("claimed", "false"), ("file_effects_complete", 1), ("prior_state_changing", "yes")],
)
def test_an_invalid_boolean_in_a_pause_is_corrupt(
    tmp_path: Path, field: str, value: object
) -> None:
    agent_obj, store, binding, scope, _preset, _executed = _pause(tmp_path)
    state = store.run_state(scope, binding.run.task_run_id)
    assert state.continuation is not None
    payload = state.continuation.to_payload()
    # A damaged record: the field says something that is not a boolean at all.
    payload[field] = value

    with pytest.raises(RunStateCorruptError):
        RunContinuationState.from_payload(payload)


# Finding 8: an unknown tool is never read-only; §9.2 facts come from a real run.


def test_an_unknown_tool_is_treated_as_state_changing(tmp_path: Path) -> None:
    agent = _agent(tmp_path, PauseBrain())
    executed = [
        ExecutedToolCall(
            call=ToolCall(id="x-1", name="not_registered_anywhere", arguments={}),
            result=ToolResult.success({"output": "ok"}),
        )
    ]

    assert _executed_state_changing(executed, agent.tool_registry) is True


# Follow-up P1: the live resume claims the pause too, so a crash cannot replay it.


def test_a_live_resume_claims_the_pause_before_it_dispatches(tmp_path: Path) -> None:
    class _AskOnce(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):
            del config, tools
            if messages[-1].role == "tool":
                return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="ask",
                tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
            )

    agent = _agent(tmp_path, _AskOnce())
    executed: list[str] = []

    def dies_after_the_effect(request):
        executed.append(request.name)
        # The process dies while the confirmed operation is in flight: its effect
        # exists, and no later process may run it again.
        raise SystemExit(1)

    agent.tool_registry.register(
        "pending_network",
        dies_after_the_effect,
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)
    run_id = binding.run.task_run_id

    with pytest.raises(SystemExit):
        preset.resume(agent.last_auto_state["run_id"])

    assert executed == ["pending_network"]
    claimed = store.run_state(scope, run_id)
    assert claimed.continuation is not None and claimed.continuation.claimed is True

    with pytest.raises(AutoContinuationUnavailable, match="resume_already_claimed"):
        AutoPresetRunner(agent, workspace_root=tmp_path).resume_durable(
            CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id))
        )
    assert executed == ["pending_network"]


# Follow-up P1: a command line is an argv, never a durable fact.


def test_a_command_line_is_never_stored(tmp_path: Path) -> None:
    agent, store, binding, scope, executed = _pause_with_call(
        tmp_path,
        arguments={"command": 'curl -H "X-Auth: private-value" https://example.org'},
        properties={"command": {"type": "string"}},
    )
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.continuation.paused_call is not None
    assert state.continuation.paused_call.request_json is None
    payload = canonical_json(state.continuation.to_payload())
    assert "X-Auth" not in payload and "example.org" not in payload

    with pytest.raises(AutoContinuationUnavailable, match="resume_subject_unavailable"):
        AutoPresetRunner(agent, workspace_root=tmp_path).resume_durable(
            CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id))
        )
    assert executed == []


def test_a_failed_claim_keeps_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    paused_run_id = agent.last_auto_state["run_id"]
    original = store.claim_pause

    def refuse(*args, **kwargs):
        raise OSError("database is locked")

    monkeypatch.setattr(store, "claim_pause", refuse)

    with pytest.raises(AutoContinuationUnavailable, match="resume_pause_not_claimed"):
        preset.resume(paused_run_id)
    # Nothing ran, so the checkpoint must still be there for the next attempt.
    assert paused_run_id in preset._paused_runs
    assert executed == []

    monkeypatch.setattr(store, "claim_pause", original)
    preset.resume(paused_run_id)

    assert executed == ["pending_network"]
    state = store.run_state(scope, binding.run.task_run_id)
    assert state.outcome is not None


# DOT P1: the stored subject is the verified projection, never the raw snapshot.


def test_a_snapshot_that_differs_from_the_checked_projection_is_withheld() -> None:
    from hashlib import sha256

    from core.approval_policy import ApprovalPrompt
    from core.run_state_recorder import _paused_call_facts

    call = ToolCall(id="net-1", name="pending_network", arguments={"path": "a.txt"})
    request = ApprovalRequest(
        session_id="auto-session",
        tool="pending_network",
        category="NETWORK_RISK",
        required_categories=["NETWORK_RISK"],
        prompt=ApprovalPrompt(what="", why="", risk="", changes=[]),
        details={"arguments": {"path": "a.txt"}},
        # What the user was shown names a different call than the one dispatched.
        request_json=json.dumps(
            {"name": "pending_network", "args": {"path": "b.txt"}}, sort_keys=True
        ),
    )

    facts = _paused_call_facts(
        request, call, schema={"type": "object", "properties": {"path": {"type": "string"}}}
    )

    assert facts is not None
    assert facts.request_json is None
    assert facts.request_sha256 == sha256(b"null").hexdigest()


# DOT P1: an unprovable start or limit refuses before the transition.


def test_a_pause_without_its_start_refuses_before_the_transition(tmp_path: Path) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    store.record_continuation(scope, run_id, replace(state.continuation, started_at=None))
    store._mark_unfinished_for_recovery()
    before = (
        store.get(scope, run_id).state,
        _continuation_version(store, scope, run_id),
        _records(store),
    )

    with pytest.raises(ChatApprovalUnavailable, match="resume_deadline_unprovable"):
        agent.resume_restarted_auto_run(run_id, store=store)

    assert store.get(scope, run_id).state is RunState.RECOVERY_REQUIRED
    assert (
        store.get(scope, run_id).state,
        _continuation_version(store, scope, run_id),
        _records(store),
    ) == before
    assert executed == []


# DOT: a bar this version cannot rebuild is refused before the claim.


def test_an_unknown_postcondition_kind_refuses_before_the_transition(tmp_path: Path) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    store._mark_unfinished_for_recovery()
    check = {"kind": "not_a_check", "params": {}}
    payload = canonical_json(
        {"refs": [{"check": check, "revision": sha256_hex(canonical_json(check))}]}
    )
    with sqlite3.connect(store.path) as conn, conn:
        conn.execute(
            "INSERT INTO run_state_records"
            " (task_run_id, kind, version, schema_version, payload, payload_sha256, created_at)"
            " VALUES (?, 'postconditions',"
            " (SELECT COALESCE(MAX(version), 0) + 1 FROM run_state_records"
            "  WHERE task_run_id = ? AND kind = 'postconditions'), 1, ?, ?,"
            " '2026-12-08T00:00:00Z')",
            (run_id, run_id, payload, sha256_hex(payload)),
        )
    before = (
        store.get(scope, run_id).state,
        _continuation_version(store, scope, run_id),
        _records(store),
    )

    with pytest.raises(ChatApprovalUnavailable, match="run_state_corrupt"):
        agent.resume_restarted_auto_run(run_id, store=store)

    # The refusal is a preflight one: no transition, no claim, no record.
    assert (
        store.get(scope, run_id).state,
        _continuation_version(store, scope, run_id),
        _records(store),
    ) == before
    assert store.get(scope, run_id).state is RunState.RECOVERY_REQUIRED
    assert executed == []


# DOT P1: an early stop reports what the executed prefix actually changed.


def test_an_expired_budget_stop_reports_a_read_only_prefix_as_clean(tmp_path: Path) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    # A page of read-only calls happened before the pause, and the run's own
    # runtime budget is already spent: the stop must not claim a state change.
    store.record_continuation(
        scope,
        run_id,
        replace(
            state.continuation,
            started_at="2020-01-01T00:00:00+00:00",
            deadline_seconds=1,
            prior_effects=True,
            prior_state_changing=False,
        ),
    )
    _record_grant_for_current_pause(store, scope, run_id)

    AutoPresetRunner(agent, workspace_root=tmp_path).resume_durable(
        CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id))
    )

    assert executed == []
    stopped = store.run_state(scope, run_id)
    assert stopped.outcome is not None
    assert stopped.outcome.state_changing is False


def test_an_expired_budget_stop_keeps_a_recorded_effect(tmp_path: Path) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    store.record_continuation(
        scope,
        run_id,
        replace(
            state.continuation,
            started_at="2020-01-01T00:00:00+00:00",
            deadline_seconds=1,
            prior_effects=True,
            prior_state_changing=True,
        ),
    )
    _record_grant_for_current_pause(store, scope, run_id)

    AutoPresetRunner(agent, workspace_root=tmp_path).resume_durable(
        CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id))
    )

    assert executed == []
    stopped = store.run_state(scope, run_id)
    assert stopped.outcome is not None
    assert stopped.outcome.state_changing is True


# DOT: leaving recovery and consuming the pause are one write on exact revisions.


def test_leaving_recovery_and_claiming_are_one_write(tmp_path: Path) -> None:
    _agent_obj, store, binding, scope, _preset, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    store._mark_unfinished_for_recovery()
    run = store.get(scope, run_id)
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    claimed = replace(state.continuation, claimed=True, paused_call=None)
    before = (_continuation_version(store, scope, run_id), _records(store), run.version)

    stale = store.resume_and_claim(
        scope,
        run_id,
        expected_version=run.version - 1,
        expected_continuation_version=state.continuation_version,
        continuation=claimed,
        approval=_grant_expectation(state, binding.run.attempt_id),
    )

    assert stale is None
    assert (_continuation_version(store, scope, run_id), _records(store)) == before[:2]
    assert store.get(scope, run_id).state is RunState.RECOVERY_REQUIRED

    won = store.resume_and_claim(
        scope,
        run_id,
        expected_version=run.version,
        expected_continuation_version=state.continuation_version,
        continuation=claimed,
        approval=_grant_expectation(state, binding.run.attempt_id),
    )

    # The claim returns the row it wrote, not just success: the caller submits
    # the result on this exact version instead of a pre-claim snapshot.
    assert won is not None
    assert won.version == run.version + 1 and won.state is RunState.RUNNING
    resumed = store.run_state(scope, run_id)
    assert store.get(scope, run_id).state is RunState.RUNNING
    assert resumed.continuation is not None and resumed.continuation.claimed is True
    # The same revisions cannot be consumed a second time.
    again = store.resume_and_claim(
        scope,
        run_id,
        expected_version=run.version,
        expected_continuation_version=state.continuation_version,
        continuation=claimed,
        approval=_grant_expectation(state, binding.run.attempt_id),
    )
    assert again is None


def test_a_live_resume_refuses_an_unreadable_durable_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store, _binding, _scope, preset, executed = _pause(tmp_path)
    paused_run_id = agent.last_auto_state["run_id"]

    def unreadable(*args, **kwargs):
        raise OSError("database is locked")

    # The binding may hold its own store object: fail the read for every store.
    monkeypatch.setattr(TaskRunStore, "run_state", unreadable)

    with pytest.raises(AutoContinuationUnavailable, match="resume_pause_not_claimed"):
        preset.resume(paused_run_id)
    assert executed == []
    assert paused_run_id in preset._paused_runs


def test_a_live_resume_refuses_an_already_claimed_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    paused_run_id = agent.last_auto_state["run_id"]
    state = store.run_state(scope, binding.run.task_run_id)
    assert state.continuation is not None
    store.claim_pause(
        scope,
        binding.run.task_run_id,
        expected_version=state.continuation_version,
        continuation=replace(state.continuation, claimed=True, paused_call=None),
        approval=_grant_expectation(state, binding.run.attempt_id),
    )

    with pytest.raises(AutoContinuationUnavailable, match="resume_already_claimed"):
        preset.resume(paused_run_id)
    assert executed == []


# DOT: storage is a policy, not a filter over whatever a tool schema declares.


def test_a_declared_string_outside_the_storage_policy_is_withheld(tmp_path: Path) -> None:
    _agent_obj, store, binding, scope, executed = _pause_with_call(
        tmp_path,
        arguments={"label": "release-notes"},
        properties={"label": {"type": "string"}},
    )
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.continuation.paused_call is not None
    assert state.continuation.paused_call.request_json is None

    with pytest.raises(AutoContinuationUnavailable, match="resume_subject_unavailable"):
        AutoPresetRunner(_agent_obj, workspace_root=tmp_path).resume_durable(
            CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id))
        )
    assert executed == []
