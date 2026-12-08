"""E05-T05: a paused run continues in a different process, from durable state.

Process A pauses a run on an approval. Process B is a fresh interpreter with no
in-memory pause at all: it opens the same store and calls the same agent entry
the HTTP handler calls. The pending operation must run exactly once there, the
run must reach a terminal state, and the outcome must be readable afterwards.
The same path refuses a record it cannot prove — corrupt, foreign, a policy that
changed, a withheld subject — without running anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from core.approval_policy import ApprovalRequired
from core.auto_preset import AutoPresetRunner
from core.run_outcome import run_outcome_from_state
from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import ToolResult
from shared.task_run import RunState, canonical_json
from tests.test_run_state_product_path import PauseBrain, _agent, _durable_run
from tests.test_run_state_recovery import _register_counter

_RESTART_SCRIPT = """
import json
import sys
from pathlib import Path

from core.agent import Agent
from core.agent_tools import ChatApprovalUnavailable
from core.desktop_policy import DesktopPolicyStore
from core.response_preferences import ResponsePreferences
from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import ToolResult

workspace = Path(sys.argv[1])
db_path = sys.argv[2]
run_id = sys.argv[3]
marker = Path(sys.argv[4])
mode = sys.argv[5] if len(sys.argv) > 5 else "ok"


class RestartBrain(Brain):
    supports_native_tools = True

    def __init__(self):
        super().__init__()
        self.second = mode == "twice"
        self.pauses = 0

    def generate(self, messages, config=None, tools=None):
        if messages[-1].role == "tool":
            if self.second:
                self.second = False
                return LLMResult(
                    usage=LLMUsage(0, 0, 0),
                    text="ask again",
                    tool_calls=[ToolCall(id="net-2", name="pending_network", arguments={})],
                )
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done after restart")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="batch",
            tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
        )


agent = Agent(
    brain=RestartBrain(),
    enable_tools={"safe_mode": True},
    user_id="mallory" if mode == "foreign" else "owner",
    memory_companion_db_path=str(workspace / "mc.db"),
    memory_inbox_db_path=str(workspace / "inbox.db"),
    canonical_atoms_db_path=str(workspace / "atoms.db"),
    memory_db_path=str(workspace / "memory.db"),
    vectors_db_path=str(workspace / "vectors.db"),
    desktop_policy_store=DesktopPolicyStore(workspace / "desktop.json"),
)
agent.set_session_context("auto-session", set())
agent.set_runtime_state(
    mode="auto",
    active_plan={"id": "plan-moved"} if mode == "policy" else None,
    active_task={"id": "task-moved"} if mode == "policy" else None,
    enforce_plan_guard=False,
)
agent.apply_runtime_workspace_root(str(workspace))
agent.response_preferences = ResponsePreferences("technical", "ORIGINAL_PRIVATE")


def pending_network(request):
    with marker.open("a", encoding="utf-8") as handle:
        handle.write("executed\\n")
    return ToolResult.success({"output": request.name})


agent.tool_registry.register(
    "pending_network",
    pending_network,
    enabled=True,
    capability="read",
    risk_classes=["network"],
    description="Diagnostic read",
    parameters_schema={"type": "object"},
)

store = TaskRunStore(Path(db_path))
try:
    response = agent.resume_restarted_auto_run(run_id, store=store)
except ChatApprovalUnavailable as exc:
    print(json.dumps({"ok": False, "error": str(exc)}))
else:
    if agent.last_approval_request is not None:
        # The resumed run asked for the next action: a new pause of the same run.
        print(json.dumps({"ok": False, "paused": True}))
    else:
        print(json.dumps({"ok": True, "output": response.text}))
"""


def _run_worker(
    tmp_path: Path, db_path: Path, run_id: str, mode: str = "ok"
) -> tuple[subprocess.CompletedProcess[str], Path]:
    marker = tmp_path / "executions.txt"
    script = tmp_path / "restart_worker.py"
    script.write_text(_RESTART_SCRIPT, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    completed = subprocess.run(  # noqa: S603 - fixed interpreter and our own script
        [sys.executable, str(script), str(tmp_path), str(db_path), run_id, str(marker), mode],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )
    return completed, marker


def _pause(
    tmp_path: Path, *, arguments: dict[str, object] | None = None
) -> tuple[object, TaskRunStore, object, object, list[str]]:
    class _ArgBrain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):
            if messages[-1].role == "tool":
                return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="batch",
                tool_calls=[
                    ToolCall(id="net-1", name="pending_network", arguments=arguments or {})
                ],
            )

    agent = _agent(tmp_path, _ArgBrain() if arguments is not None else PauseBrain())
    executed = _register_counter(agent)
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)
    assert executed == []
    return agent, store, binding, scope, executed


def test_a_paused_run_finishes_in_a_fresh_process(tmp_path: Path) -> None:
    agent, store, binding, scope, executed = _pause(tmp_path)
    run_id = agent.last_auto_state["run_id"]

    completed, marker = _run_worker(tmp_path, store.path, binding.run.task_run_id)

    assert completed.returncode == 0, completed.stderr[-4000:]
    assert json.loads(completed.stdout.strip().splitlines()[-1])["ok"] is True
    # The pending operation ran once — in the other process, not this one.
    assert marker.read_text(encoding="utf-8").splitlines() == ["executed"]
    assert executed == []
    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert state.outcome is not None
    label = run_outcome_from_state(state.outcome).ui_label
    assert label in {"DONE", "UNVERIFIED"}
    assert label != "BLOCKED"
    assert run_id


def _assert_refused(
    tmp_path: Path, store: TaskRunStore, binding: object, mode: str, code: str
) -> None:
    completed, marker = _run_worker(tmp_path, store.path, binding.run.task_run_id, mode)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert code in payload["error"], payload
    assert not marker.exists()
    state = TaskRunStore(store.path).run_state(binding.run.scope, binding.run.task_run_id)
    assert state.outcome is None


def test_a_foreign_run_is_refused_in_the_restarted_process(tmp_path: Path) -> None:
    _agent_obj, store, binding, _scope, _executed = _pause(tmp_path)
    _assert_refused(tmp_path, store, binding, "foreign", "approval_continuation_unavailable")


def test_a_changed_policy_is_refused_in_the_restarted_process(tmp_path: Path) -> None:
    _agent_obj, store, binding, _scope, _executed = _pause(tmp_path)
    _assert_refused(tmp_path, store, binding, "policy", "policy_mismatch")


def test_sensitive_arguments_are_not_replayed(tmp_path: Path) -> None:
    _agent_obj, store, binding, _scope, _executed = _pause(
        tmp_path, arguments={"api_key": "sk-live-secret"}
    )
    completed, marker = _run_worker(tmp_path, store.path, binding.run.task_run_id)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "resume_subject_unavailable" in payload["error"]
    assert not marker.exists()
    # The credential never entered the record: the stored subject is absent.
    state = TaskRunStore(store.path).run_state(binding.run.scope, binding.run.task_run_id)
    assert state.continuation is not None
    assert state.continuation.paused_call is not None
    assert state.continuation.paused_call.request_json is None


def test_a_corrupt_pause_is_refused_in_the_restarted_process(tmp_path: Path) -> None:
    _agent_obj, store, binding, _scope, _executed = _pause(tmp_path)
    # A record from the version that kept references only: it cannot be replayed,
    # and it must be refused rather than read as a continuation with no work.
    old_payload = canonical_json(
        {
            "schema_version": 1,
            "pending_subject": None,
            "operation_ids": [],
            "observation_ids": [],
            "next_step": 1,
        }
    )
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "INSERT INTO run_state_records"
            " (task_run_id, kind, version, schema_version, payload, payload_sha256, created_at)"
            " SELECT task_run_id, 'continuation', version + 1, 1, ?, ?,"
            " '2026-12-08T00:00:00Z' FROM run_state_records WHERE kind = 'continuation'"
            " ORDER BY version DESC LIMIT 1",
            (old_payload, hashlib.sha256(old_payload.encode("utf-8")).hexdigest()),
        )
    completed, marker = _run_worker(tmp_path, store.path, binding.run.task_run_id)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "resume_version_unsupported" in payload["error"]
    assert not marker.exists()


def test_a_run_paused_twice_is_resumed_across_two_restarts(tmp_path: Path) -> None:
    _agent_obj, store, binding, scope, _executed = _pause(tmp_path)

    first, marker = _run_worker(tmp_path, store.path, binding.run.task_run_id, "twice")
    assert first.returncode == 0, first.stderr[-4000:]
    assert json.loads(first.stdout.strip().splitlines()[-1]) == {"ok": False, "paused": True}
    assert marker.read_text(encoding="utf-8").splitlines() == ["executed"]
    # The second pause records the call the first resume spent: a restart never
    # refills the run's budget.
    paused_again = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert paused_again.continuation is not None
    assert paused_again.continuation.tool_calls_used == 1

    second, _marker = _run_worker(tmp_path, store.path, binding.run.task_run_id)
    assert second.returncode == 0, second.stderr[-4000:]
    assert json.loads(second.stdout.strip().splitlines()[-1])["ok"] is True
    # Each pause ran its own pending call once, in whichever process resumed it.
    assert marker.read_text(encoding="utf-8").splitlines() == ["executed", "executed"]
    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert state.outcome is not None


def test_a_pause_survives_the_server_startup_recovery_sweep(tmp_path: Path) -> None:
    """A real restart marks unfinished runs for recovery before anything runs."""
    _agent_obj, store, binding, scope, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    # What ``open_task_run_server`` does on startup, before any request arrives.
    TaskRunStore(store.path)._mark_unfinished_for_recovery()
    assert TaskRunStore(store.path).get(scope, run_id).state is RunState.RECOVERY_REQUIRED

    completed, marker = _run_worker(tmp_path, store.path, run_id)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True, payload
    assert marker.read_text(encoding="utf-8").splitlines() == ["executed"]
    state = TaskRunStore(store.path).run_state(scope, run_id)
    assert state.outcome is not None
    assert run_outcome_from_state(state.outcome).ui_label in {"DONE", "UNVERIFIED"}


def test_a_recovered_run_without_a_pausable_record_is_not_replayed(tmp_path: Path) -> None:
    """Recovery is left to reconciliation when the record proves no pause."""
    _agent_obj, store, binding, scope, _executed = _pause(
        tmp_path, arguments={"api_key": "sk-live-secret"}
    )
    run_id = binding.run.task_run_id
    TaskRunStore(store.path)._mark_unfinished_for_recovery()
    completed, marker = _run_worker(tmp_path, store.path, run_id)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "resume_subject_unavailable" in payload["error"]
    assert not marker.exists()
    restarted = TaskRunStore(store.path)
    assert restarted.get(scope, run_id).state is RunState.RECOVERY_REQUIRED
    assert restarted.run_state(scope, run_id).outcome is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"op": "write", "path": "config.env", "content": "SERVICE_PASSWORD=private-value"},
        {"op": "write", "path": "notes.md", "content": "ordinary text"},
    ],
)
def test_file_content_is_never_written_to_the_record(
    tmp_path: Path, arguments: dict[str, object]
) -> None:
    """A write's body is not a credential by name and may hold one anyway."""
    _agent_obj, store, binding, _scope, _executed = _pause(tmp_path, arguments=arguments)
    state = TaskRunStore(store.path).run_state(binding.run.scope, binding.run.task_run_id)
    assert state.continuation is not None
    assert state.continuation.paused_call is not None
    assert state.continuation.paused_call.request_json is None
    assert "private-value" not in json.dumps(state.continuation.to_payload())


def test_a_claimed_pause_is_not_dispatched_a_second_time(tmp_path: Path) -> None:
    """A resumed run that crashed afterwards must not replay its operation."""
    _agent_obj, store, binding, scope, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    first, marker = _run_worker(tmp_path, store.path, run_id)
    assert first.returncode == 0, first.stderr[-4000:]
    assert json.loads(first.stdout.strip().splitlines()[-1])["ok"] is True
    assert marker.read_text(encoding="utf-8").splitlines() == ["executed"]

    again, _marker = _run_worker(tmp_path, store.path, run_id)
    assert again.returncode == 0, again.stderr[-4000:]
    payload = json.loads(again.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "resume_already_claimed" in payload["error"]
    assert marker.read_text(encoding="utf-8").splitlines() == ["executed"]


def test_a_pause_that_dropped_part_of_its_batch_is_refused(tmp_path: Path) -> None:
    """Two calls in one answer: the second was not kept, so nothing is replayed."""

    class _BatchBrain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):
            if messages[-1].role == "tool":
                return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="batch",
                tool_calls=[
                    ToolCall(id="net-1", name="pending_network", arguments={}),
                    ToolCall(id="net-2", name="pending_network", arguments={}),
                ],
            )

    agent = _agent(tmp_path, _BatchBrain())
    executed = _register_counter(agent)
    store, binding, _scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)
    assert executed == []
    state = TaskRunStore(store.path).run_state(binding.run.scope, binding.run.task_run_id)
    assert state.continuation is not None
    assert state.continuation.pending_calls_remaining == 1

    _assert_refused(tmp_path, store, binding, "ok", "resume_batch_unavailable")


def test_a_tool_failure_before_the_pause_still_fails_the_resumed_run(tmp_path: Path) -> None:
    """Failures are not healed by a later success in another process."""

    class _FailThenAsk(Brain):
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
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done anyway")

    agent = _agent(tmp_path, _FailThenAsk())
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
    store, binding, _scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)
    assert executed == []
    state = TaskRunStore(store.path).run_state(binding.run.scope, binding.run.task_run_id)
    assert state.continuation is not None
    assert state.continuation.prior_tool_failure is True

    completed, marker = _run_worker(tmp_path, store.path, binding.run.task_run_id)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True, payload
    assert marker.read_text(encoding="utf-8").splitlines() == ["executed"]
    final = TaskRunStore(store.path).run_state(binding.run.scope, binding.run.task_run_id)
    assert final.outcome is not None
    assert run_outcome_from_state(final.outcome).ui_label != "DONE"
