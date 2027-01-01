from __future__ import annotations

import hashlib

import pytest

from core.task_run_storage import TaskRunStore
from shared.task_run import RunScope, RunState, TransitionAuthority


def test_raw_observation_reopens_with_original_intent_and_rejects_foreign_scope(tmp_path):
    from shared.tool_capture import ProcessObservation

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    admitted = store.admit(
        scope, request_key="key", goal="synthetic run", mode="auto", request_fingerprint="a" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    operation = store.begin_tool_operation(run, model_call_id="model-label", request_path="emit.py")
    observation = ProcessObservation(b" \xff\r\n", b"err\x00\n", 4, 5, True, True, 23, False)
    result_id = store.record_tool_observation(operation, observation)
    reopened = TaskRunStore(store.path)
    stored = reopened.get_tool_observation(
        scope, run.task_run_id, operation.operation_id, operation.tool_attempt_id
    )
    assert stored.result_id == result_id
    assert stored.operation == operation
    assert stored.operation.run_attempt_id == run.attempt_id
    assert stored.observation == observation
    assert stored.stdout_digest == hashlib.sha256(b" \xff\r\n").hexdigest()
    assert stored.stderr_digest == hashlib.sha256(b"err\x00\n").hexdigest()
    assert reopened.get(scope, run.task_run_id) == run
    with pytest.raises(LookupError):
        reopened.get_tool_observation(
            RunScope("synthetic-bob", "session"),
            run.task_run_id,
            operation.operation_id,
            operation.tool_attempt_id,
        )
    with pytest.raises(LookupError):
        reopened.get_tool_observation(
            scope, run.task_run_id, operation.operation_id, "foreign-attempt"
        )


def test_additive_v3_upgrade_preserves_original_history_and_has_no_fake_tool_capture(tmp_path):
    import sqlite3
    from pathlib import Path

    path = tmp_path / "v3.db"
    with sqlite3.connect(path) as conn:
        conn.executescript((Path(__file__).parent / "fixtures/task_run_v3.sql").read_text())
        originals = {
            table: conn.execute(f"SELECT * FROM {table}").fetchall()
            for table in ("task_revisions", "task_runs", "run_transitions", "run_submissions")
        }
    store = TaskRunStore(path)
    scope = RunScope("alice", "session")
    run_id = "a17b0a38-0af1-475e-a0a1-83f225cbcec0"
    assert store.get_submission(scope, run_id).report.text == "producer-v3"
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 16
        for table, rows in originals.items():
            assert conn.execute(f"SELECT * FROM {table}").fetchall() == rows
        assert conn.execute("SELECT count(*) FROM tool_operations").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM tool_observations").fetchone()[0] == 0


def test_duplicate_model_label_does_not_reuse_intent_and_stale_run_cannot_admit(tmp_path):
    from core.task_run_storage import RunConflictError

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    admitted = store.admit(
        scope, request_key="key", goal="synthetic", mode="auto", request_fingerprint="b" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    first = store.begin_tool_operation(run, model_call_id="same-label", request_path="emit.py")
    second = store.begin_tool_operation(run, model_call_id="same-label", request_path="emit.py")
    assert first.operation_id != second.operation_id
    assert first.tool_attempt_id != second.tool_attempt_id
    with pytest.raises(RunConflictError):
        store.begin_tool_operation(admitted, model_call_id="same-label", request_path="emit.py")


@pytest.mark.parametrize("table", ["tool_operations", "tool_observations"])
def test_stored_intent_and_raw_observation_are_immutable(tmp_path, table):
    import sqlite3

    from shared.tool_capture import ProcessObservation

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    admitted = store.admit(
        scope, request_key="key", goal="synthetic", mode="auto", request_fingerprint="c" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    operation = store.begin_tool_operation(run, model_call_id="label", request_path="emit.py")
    store.record_tool_observation(
        operation, ProcessObservation(b"out", b"err", 3, 3, True, True, 0, False)
    )
    for query in (f"DELETE FROM {table}", f"UPDATE {table} SET operation_id='changed'"):
        with sqlite3.connect(store.path) as conn, pytest.raises(sqlite3.IntegrityError):
            conn.execute(query)
    assert (
        store.get_tool_observation(
            scope, run.task_run_id, operation.operation_id, operation.tool_attempt_id
        ).observation.stdout
        == b"out"
    )


def test_late_observation_cannot_resurrect_aborted_run_or_authorize_next_intent(tmp_path):
    from shared.tool_capture import ProcessObservation

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    admitted = store.admit(
        scope, request_key="key", goal="synthetic", mode="auto", request_fingerprint="d" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    operation = store.begin_tool_operation(run, model_call_id="label", request_path="emit.py")
    aborted = store.transition(
        scope,
        run.task_run_id,
        expected_version=1,
        state=RunState.ABORTED,
        authority=TransitionAuthority.USER,
        reason_code="abort",
    )
    observation = ProcessObservation(b"late", b"", 4, 0, True, True, 0, False)
    store.record_tool_observation(operation, observation)
    assert (
        store.get_tool_observation(
            scope, run.task_run_id, operation.operation_id, operation.tool_attempt_id
        ).observation
        == observation
    )
    assert store.get(scope, run.task_run_id) == aborted
    with pytest.raises(ValueError):
        store.begin_tool_operation(run, model_call_id="new-label", request_path="emit.py")


def test_capture_upgrade_failure_preserves_v3_schema_and_original_report(tmp_path, monkeypatch):
    import sqlite3
    from pathlib import Path

    path = tmp_path / "v3.db"
    with sqlite3.connect(path) as conn:
        conn.executescript((Path(__file__).parent / "fixtures/task_run_v3.sql").read_text())
        report = conn.execute("SELECT * FROM run_submissions").fetchall()
    upgrade = TaskRunStore._upgrade_capture

    def fail(conn):
        upgrade(conn)
        raise OSError("synthetic upgrade fault")

    monkeypatch.setattr(TaskRunStore, "_upgrade_capture", staticmethod(fail))
    with pytest.raises(OSError, match="synthetic upgrade fault"):
        TaskRunStore(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert conn.execute("SELECT * FROM run_submissions").fetchall() == report
        assert (
            conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE name IN ('tool_operations','tool_observations')"
            ).fetchall()
            == []
        )


def test_raw_payload_digest_is_verified_when_reading_committed_evidence(tmp_path):
    import sqlite3

    from shared.tool_capture import ProcessObservation

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    admitted = store.admit(
        scope, request_key="key", goal="synthetic", mode="auto", request_fingerprint="e" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    operation = store.begin_tool_operation(run, model_call_id="label", request_path="emit.py")
    store.record_tool_observation(
        operation, ProcessObservation(b"original", b"", 8, 0, True, True, 0, False)
    )
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TRIGGER immutable_observation_update")
        conn.execute("UPDATE tool_observations SET stdout=?", (sqlite3.Binary(b"tampered"),))
    with pytest.raises(RuntimeError, match="digest"):
        store.get_tool_observation(
            scope, run.task_run_id, operation.operation_id, operation.tool_attempt_id
        )


def test_publication_migration_preserves_legacy_observation_and_rolls_back(tmp_path, monkeypatch):
    import sqlite3

    from shared.tool_capture import ProcessObservation

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "chat")
    run = store.admit(
        scope, request_key="legacy", goal="run", mode="auto", request_fingerprint="a" * 64
    )
    run = store.transition(
        scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    operation = store.begin_tool_operation(run, model_call_id="call", request_path="script.py")
    observation = ProcessObservation(b"old", b"", 3, 0, True, True, 0, False)
    result_id = store.record_tool_observation(operation, observation)
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TABLE run_desktop_local_settlements")
        conn.execute("DROP TABLE run_provider_attempts")
        conn.execute("DROP TABLE run_provider_budgets")
        conn.execute("ALTER TABLE tool_observations DROP COLUMN published_snapshot_sha256")
        conn.execute("ALTER TABLE tool_observations DROP COLUMN published_cleanup_warning")
        # A real v4 store had no operating-state table (added in schema v7).
        conn.execute("DROP TRIGGER immutable_run_state_update")
        conn.execute("DROP TRIGGER immutable_run_state_delete")
        conn.execute("DROP TABLE run_state_records")
        conn.execute("DROP TRIGGER immutable_run_stop_request_delete")
        conn.execute("DROP TRIGGER immutable_run_stop_record_delete")
        conn.execute("DROP TABLE run_stop_records")
        conn.execute("DROP TABLE run_stop_requests")
        conn.execute("DROP TRIGGER immutable_approval_grant_delete")
        conn.execute("DROP TABLE run_approval_grants")
        conn.execute("DROP TRIGGER immutable_run_target_settlement_delete")
        conn.execute("DROP TRIGGER immutable_run_target_settlement_final")
        conn.execute("DROP TABLE run_target_settlements")
        conn.execute("DROP TRIGGER immutable_run_target_reconciliation_update")
        conn.execute("DROP TRIGGER immutable_run_target_reconciliation_delete")
        conn.execute("DROP TABLE run_target_reconciliations")
        conn.execute("DROP TABLE run_dispatch_evidence")
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'dormant_ui_%'"
        ).fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("DROP TABLE run_ui_goal_origins")
        conn.execute("DROP TABLE run_dialogue_references")
        conn.execute("PRAGMA user_version = 4")
        legacy = conn.execute("SELECT * FROM tool_observations").fetchone()

    upgrade = TaskRunStore._upgrade_publication

    def interrupted(conn):
        upgrade(conn)
        raise OSError("synthetic publication upgrade failure")

    with monkeypatch.context() as patch:
        patch.setattr(TaskRunStore, "_upgrade_publication", staticmethod(interrupted))
        with pytest.raises(OSError, match="synthetic publication upgrade failure"):
            TaskRunStore(store.path)
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
        assert conn.execute("SELECT * FROM tool_observations").fetchone() == legacy

    reopened = TaskRunStore(store.path)
    stored = reopened.get_tool_observation(
        scope, run.task_run_id, operation.operation_id, operation.tool_attempt_id
    )
    assert stored.result_id == result_id
    assert stored.observation == observation
    assert stored.publication is None
    assert reopened.get(scope, run.task_run_id) == run


def _running_run(store, scope, key="frag"):
    admitted = store.admit(
        scope, request_key=key, goal="synthetic", mode="auto", request_fingerprint="d" * 64
    )
    return store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )


def test_readback_fragment_bounded_and_scoped_to_run(tmp_path):
    from shared.tool_capture import ProcessObservation

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    run = _running_run(store, scope)
    operation = store.begin_tool_operation(run, model_call_id="m", request_path="emit.py")
    payload = b"0123456789" * 100
    result_id = store.record_tool_observation(
        operation, ProcessObservation(payload, b"err", len(payload), 3, True, True, 0, False)
    )
    fragment = store.read_tool_observation_fragment(
        run, result_id, stream="stdout", offset=990, max_bytes=2048
    )
    assert fragment.data == payload[990:]
    assert fragment.next_offset == len(payload)
    assert fragment.retained_bytes == len(payload)
    assert fragment.complete
    head = store.read_tool_observation_fragment(
        run, result_id, stream="stdout", offset=0, max_bytes=10
    )
    assert head.data == payload[:10]
    # Foreign principal and another run of same principal: same miss.
    other_run = _running_run(store, scope, key="frag2")
    with pytest.raises(LookupError):
        store.read_tool_observation_fragment(
            other_run, result_id, stream="stdout", offset=0, max_bytes=10
        )
    with pytest.raises(ValueError):
        store.read_tool_observation_fragment(
            run, result_id, stream="stdout", offset=len(payload) + 1, max_bytes=10
        )


def test_workspace_log_result_id_readback(tmp_path):
    from shared.models import ToolRequest
    from shared.tool_capture import CaptureBinding, ProcessObservation, ToolCaptureContext
    from tools.workspace_process_tools import WorkspaceProcessLogTool

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    run = _running_run(store, scope, key="tool")
    operation = store.begin_tool_operation(run, model_call_id="m", request_path="emit.py")
    payload = ("line\n" * 20000).encode()
    result_id = store.record_tool_observation(
        operation, ProcessObservation(payload, b"", len(payload), 0, True, True, 0, False)
    )
    request = ToolRequest(
        "workspace_log",
        {"result_id": result_id, "stream": "stdout", "offset": 99990, "max_bytes": 2048},
        capture=ToolCaptureContext(CaptureBinding(store, run), "call-1"),
    )
    result = WorkspaceProcessLogTool(None).handle(request)
    assert result.ok
    assert result.data["data"] == payload[99990:].decode()
    assert result.data["next_offset"] == len(payload)
    assert result.data["truncated"] is False
    # No trusted capture context: no readback by guessing result_id.
    bare = ToolRequest("workspace_log", {"result_id": result_id, "stream": "stdout", "offset": 0})
    assert not WorkspaceProcessLogTool(None).handle(bare).ok


def test_readback_scope_mismatch_and_offset_bound_before_sqlite(tmp_path):
    from dataclasses import replace

    from shared.task_run import RunScope as _Scope
    from shared.tool_capture import MAX_CAPTURE_BYTES, ProcessObservation

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    run = _running_run(store, scope, key="scope")
    operation = store.begin_tool_operation(run, model_call_id="m", request_path="emit.py")
    payload = b"x" * 100
    result_id = store.record_tool_observation(
        operation, ProcessObservation(payload, b"", len(payload), 0, True, True, 0, False)
    )
    fragment = store.read_tool_observation_fragment(
        run, result_id, stream="stdout", offset=0, max_bytes=10
    )
    assert fragment.operation_id == operation.operation_id
    for forged in (
        replace(run, scope=_Scope("synthetic-bob", "session")),
        replace(run, scope=_Scope("synthetic-alice", "other-session")),
        replace(run, task_id="other-task"),
        replace(run, task_revision=run.task_revision + 1),
        replace(run, attempt_id="other-attempt"),
        replace(run, task_run_id="other-run"),
    ):
        with pytest.raises(LookupError):
            store.read_tool_observation_fragment(
                forged, result_id, stream="stdout", offset=0, max_bytes=10
            )
    # Offset beyond the retained capture limit is refused before SQLite.
    with pytest.raises(ValueError):
        store.read_tool_observation_fragment(
            run, result_id, stream="stdout", offset=MAX_CAPTURE_BYTES + 1, max_bytes=10
        )
    with pytest.raises(ValueError):
        store.read_tool_observation_fragment(
            run, result_id, stream="stdout", offset=2**63, max_bytes=10
        )


def test_readback_retained_prefix_and_ambiguous_selector(tmp_path):
    from shared.models import ToolRequest
    from shared.tool_capture import (
        MAX_CAPTURE_BYTES,
        CaptureBinding,
        ProcessObservation,
        ToolCaptureContext,
    )
    from tools.workspace_process_tools import WorkspaceProcessLogTool

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-alice", "session")
    run = _running_run(store, scope, key="prefix")
    operation = store.begin_tool_operation(run, model_call_id="m", request_path="emit.py")
    retained = b"y" * MAX_CAPTURE_BYTES
    seen = MAX_CAPTURE_BYTES + 5000
    result_id = store.record_tool_observation(
        operation, ProcessObservation(retained, b"", seen, 0, False, True, 0, False)
    )
    capture = ToolCaptureContext(CaptureBinding(store, run), "call-1")
    tail = WorkspaceProcessLogTool(None).handle(
        ToolRequest(
            "workspace_log",
            {"result_id": result_id, "stream": "stdout", "offset": MAX_CAPTURE_BYTES - 4},
            capture=capture,
        )
    )
    assert tail.ok
    assert tail.data["data"] == "yyyy"
    assert tail.data["retained_from"] == 0
    assert tail.data["retained_bytes"] == MAX_CAPTURE_BYTES
    assert tail.data["seen_bytes"] == seen
    assert tail.data["eof"] is False
    assert tail.data["complete"] is False
    assert tail.data["truncated"] is True
    assert tail.data["view"] == "bounded_text_fragment"
    assert tail.data["digest_verified"] is False
    assert tail.data["operation_id"] == operation.operation_id
    end = WorkspaceProcessLogTool(None).handle(
        ToolRequest(
            "workspace_log",
            {"result_id": result_id, "stream": "stdout", "offset": MAX_CAPTURE_BYTES},
            capture=capture,
        )
    )
    assert end.ok and end.data["data"] == "" and end.data["truncated"] is True
    ambiguous = WorkspaceProcessLogTool(None).handle(
        ToolRequest(
            "workspace_log",
            {"result_id": result_id, "process_id": "p", "stream": "stdout", "offset": 0},
            capture=capture,
        )
    )
    assert not ambiguous.ok
    assert ambiguous.meta["reason_code"] == "ambiguous_result_selector"
    huge = WorkspaceProcessLogTool(None).handle(
        ToolRequest(
            "workspace_log",
            {"result_id": result_id, "stream": "stdout", "offset": 2**63},
            capture=capture,
        )
    )
    assert not huge.ok and huge.meta["reason_code"] == "invalid_offset"
    # Detached route keeps its own refusal without a registry.
    detached = WorkspaceProcessLogTool(None).handle(
        ToolRequest(
            "workspace_log",
            {"process_id": "p", "stream": "stdout", "offset": 0},
            capture=capture,
        )
    )
    assert not detached.ok
    assert detached.meta["reason_code"] == "workspace_process_registry_unavailable"


def test_next_call_readback_through_agent_without_detached_registry(tmp_path):
    """Actual Agent registry/Gateway/tool-loop next call, no process backend."""
    import json as _json

    from core.agent import Agent
    from core.tool_loop import AgentToolLoop
    from llm.brain_base import Brain
    from llm.types import LLMResult, ToolCall
    from shared.models import LLMMessage
    from shared.tool_capture import CaptureBinding, ProcessObservation

    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("local", "session")
    run = _running_run(store, scope, key="next-call")
    operation = store.begin_tool_operation(run, model_call_id="m", request_path="emit.py")
    payload = ("z" * 40000 + "TAIL-MARKER").encode()
    result_id = store.record_tool_observation(
        operation, ProcessObservation(payload, b"", len(payload), 0, True, True, 0, False)
    )

    class NextCallBrain(Brain):
        def __init__(self) -> None:
            self.calls = 0
            self.spec_names: list[str] = []

        def generate(self, messages, config=None, tools=None):  # type: ignore[override]
            del config
            self.calls += 1
            self.spec_names = [spec.name for spec in tools or []]
            if self.calls == 1:
                # The brief view carried capture.result_id; next call reads
                # the fragment beyond the 32 KiB view.
                return LLMResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="call-2",
                            name="workspace_log",
                            arguments={
                                "result_id": result_id,
                                "stream": "stdout",
                                "offset": 40000,
                                "max_bytes": 2048,
                            },
                        )
                    ],
                )
            assert messages[-1].role == "tool"
            data = _json.loads(messages[-1].content)["data"]
            assert data["data"] == "TAIL-MARKER"
            assert data["digest_verified"] is False
            return LLMResult(text="done")

    brain = NextCallBrain()
    agent = Agent(
        brain=brain,
        enable_tools={"safe_mode": False},
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        memory_db_path=str(tmp_path / "memory.db"),
        vectors_db_path=str(tmp_path / "vectors.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )
    assert agent._workspace_process_service is None  # noqa: SLF001
    gateway = agent._build_tool_gateway(run_mode="auto", safe_mode_override=False)  # noqa: SLF001
    specs = agent.tool_registry.list_tool_specs(policy=gateway.run_policy)
    assert "workspace_log" in {spec.name for spec in specs}
    assert "workspace_poll" not in {spec.name for spec in specs}
    result = AgentToolLoop(max_iterations=3).run(
        brain=brain,
        gateway=gateway,
        messages=[LLMMessage(role="user", content="read the tail")],
        tools=specs,
        config=None,
        capture_binding=CaptureBinding(store, run),
    )
    assert result.error is None, result.error
    assert result.text == "done"
    assert [executed.call.name for executed in result.tool_calls] == ["workspace_log"]
    assert result.tool_calls[0].result.ok
