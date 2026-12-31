from __future__ import annotations

import multiprocessing
import sqlite3
from concurrent.futures import ProcessPoolExecutor

import pytest

from core.task_run_storage import RunConflictError, TaskRunStore
from shared.task_run import ProducerKind, ProducerReport, RunScope, RunState, TransitionAuthority


def test_admission_is_durable_scoped_and_idempotent(tmp_path) -> None:
    path = tmp_path / "runs.db"
    scope = RunScope(principal_id="alice", session_id="session-a")
    store = TaskRunStore(path)
    run = store.admit(
        scope,
        request_fingerprint="a" * 64,
        request_key="request-1",
        goal="inspect project",
        mode="ask",
    )

    assert run.state == RunState.ADMITTED
    assert run.version == 0
    assert run.task_revision == 1
    assert len({run.task_id, run.task_run_id, run.attempt_id}) == 3
    reopened = TaskRunStore(path)
    assert reopened.get(scope, run.task_run_id) == run
    assert (
        reopened.admit(
            scope,
            request_fingerprint="a" * 64,
            request_key="request-1",
            goal="inspect project",
            mode="ask",
        )
        == run
    )
    events = reopened.events(scope, run.task_run_id)
    assert len(events) == 1
    assert events[0].version == 0
    assert events[0].state == RunState.ADMITTED


def test_transition_is_versioned_and_durable_without_inferred_completion(tmp_path) -> None:
    path = tmp_path / "runs.db"
    store = TaskRunStore(path)
    scope = RunScope("alice", "session-a")
    run = store.admit(
        scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="auto"
    )
    running = store.transition(
        scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="execution_started",
    )
    submitted = store.submit_result(
        scope,
        run.task_run_id,
        expected_version=running.version,
        report=ProducerReport(ProducerKind.AUTO, "report"),
        reason_code="result_submitted",
    )
    assert submitted.terminal_at is None
    reopened = TaskRunStore(path)
    assert reopened.get(scope, run.task_run_id) == submitted
    assert [event.version for event in reopened.events(scope, run.task_run_id)] == [0, 1, 2]
    assert reopened.events(scope, run.task_run_id)[-1].prior_state == RunState.RUNNING


def test_materialized_state_without_matching_history_is_rejected(tmp_path) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session-a")
    run = store.admit(
        scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="ask"
    )
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "UPDATE task_runs SET state = 'running' WHERE task_run_id = ?", (run.task_run_id,)
        )
    with pytest.raises(RuntimeError, match="history"):
        store.get(scope, run.task_run_id)
    with pytest.raises(RuntimeError, match="history"):
        store.admit(
            scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="ask"
        )


@pytest.mark.parametrize("scope", [RunScope("bob", "session-a"), RunScope("alice", "session-b")])
def test_foreign_scope_cannot_read_history_or_transition(tmp_path, scope) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    owner = RunScope("alice", "session-a")
    run = store.admit(
        owner, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="ask"
    )
    with pytest.raises(LookupError):
        store.get(scope, run.task_run_id)
    with pytest.raises(LookupError):
        store.events(scope, run.task_run_id)
    with pytest.raises(LookupError):
        store.transition(
            scope,
            run.task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_started",
        )
    assert store.get(owner, run.task_run_id) == run
    with pytest.raises(LookupError, match="Run unavailable in this scope"):
        store.get(scope, "unknown-run")


@pytest.mark.parametrize(
    "field,value", [("goal", "changed"), ("mode", "auto"), ("session", "other")]
)
def test_admission_key_cannot_be_reused_for_another_request(tmp_path, field, value) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session-a")
    run = store.admit(
        scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="ask"
    )
    args = {"goal": "inspect", "mode": "ask", "session": "session-a"}
    args[field] = value
    with pytest.raises(RunConflictError):
        store.admit(
            RunScope("alice", args["session"]),
            request_fingerprint="a" * 64,
            request_key="1",
            goal=args["goal"],
            mode=args["mode"],
        )
    assert store.get(scope, run.task_run_id) == run
    other = store.admit(
        RunScope("bob", "session-a"),
        request_fingerprint="a" * 64,
        request_key="1",
        goal="inspect",
        mode="ask",
    )
    assert other.task_id != run.task_id


def _concurrent_admit(args):
    path, scope, barrier = args
    store = TaskRunStore(path)
    barrier.wait()
    return store.admit(
        scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="ask"
    )


def _concurrent_start(args):
    path, scope, run_id, barrier = args
    store = TaskRunStore(path)
    barrier.wait()
    try:
        return store.transition(
            scope,
            run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_started",
        )
    except RunConflictError:
        return None


def test_concurrent_admission_creates_exactly_one_identity(tmp_path) -> None:
    path = tmp_path / "runs.db"
    store = TaskRunStore(path)
    scope = RunScope("alice", "session-a")
    with multiprocessing.Manager() as manager:
        barrier = manager.Barrier(4)
        with ProcessPoolExecutor(max_workers=4) as pool:
            runs = list(pool.map(_concurrent_admit, [(path, scope, barrier)] * 4))
    assert len({run.task_run_id for run in runs}) == 1
    assert len(store.events(scope, runs[0].task_run_id)) == 1


def test_concurrent_transition_fences_stale_writer(tmp_path) -> None:
    path = tmp_path / "runs.db"
    store = TaskRunStore(path)
    scope = RunScope("alice", "session-a")
    run = store.admit(
        scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="auto"
    )
    with multiprocessing.Manager() as manager:
        barrier = manager.Barrier(2)
        with ProcessPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(_concurrent_start, [(path, scope, run.task_run_id, barrier)] * 2)
            )
    assert sum(result is not None for result in results) == 1
    assert store.get(scope, run.task_run_id).version == 1
    assert len(store.events(scope, run.task_run_id)) == 2


def test_terminal_abort_cannot_be_resurrected(tmp_path) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session-a")
    run = store.admit(
        scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="auto"
    )
    aborted = store.transition(
        scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.ABORTED,
        authority=TransitionAuthority.USER,
        reason_code="user_abort",
    )
    assert aborted.terminal_at is not None
    for version in (0, aborted.version):
        with pytest.raises(RunConflictError):
            store.transition(
                scope,
                run.task_run_id,
                expected_version=version,
                state=RunState.RUNNING,
                authority=TransitionAuthority.RUNTIME,
                reason_code="execution_started",
            )
    assert store.get(scope, run.task_run_id) == aborted
    assert (
        store.admit(
            scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="auto"
        )
        == aborted
    )


def test_recovery_requires_explicit_authority_and_does_not_resume(tmp_path) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session-a")
    run = store.admit(
        scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="auto"
    )
    run = store.transition(
        scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="execution_started",
    )
    with pytest.raises(RunConflictError):
        store.transition(
            scope,
            run.task_run_id,
            expected_version=1,
            state=RunState.RECOVERY_REQUIRED,
            authority=TransitionAuthority.RUNTIME,
            reason_code="worker_lost",
        )
    recovered = store.transition(
        scope,
        run.task_run_id,
        expected_version=1,
        state=RunState.RECOVERY_REQUIRED,
        authority=TransitionAuthority.RECOVERY,
        reason_code="worker_lost",
    )
    assert recovered.terminal_at is None
    assert TaskRunStore(store.path).get(scope, run.task_run_id) == recovered
    with pytest.raises(RunConflictError):
        store.transition(
            scope,
            run.task_run_id,
            expected_version=2,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_started",
        )


@pytest.mark.parametrize("during_admission", [True, False])
def test_history_write_failure_rolls_back_materialized_state(tmp_path, during_admission) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session-a")
    run = (
        None
        if during_admission
        else store.admit(
            scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="ask"
        )
    )
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "CREATE TRIGGER fail_history BEFORE INSERT ON run_transitions "
            "BEGIN SELECT RAISE(ABORT, 'disk failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="disk failure"):
        if run is None:
            store.admit(
                scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="ask"
            )
        else:
            store.transition(
                scope,
                run.task_run_id,
                expected_version=0,
                state=RunState.RUNNING,
                authority=TransitionAuthority.RUNTIME,
                reason_code="execution_started",
            )
    if run is not None:
        assert store.get(scope, run.task_run_id) == run
        assert len(store.events(scope, run.task_run_id)) == 1
    else:
        with sqlite3.connect(store.path) as conn:
            for table in ("task_revisions", "task_runs", "run_transitions"):
                assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


@pytest.mark.parametrize("table", ["task_revisions", "run_transitions"])
@pytest.mark.parametrize("operation", ["UPDATE", "DELETE"])
def test_revision_and_history_are_immutable(tmp_path, table, operation) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session-a")
    run = store.admit(
        scope, request_fingerprint="a" * 64, request_key="1", goal="inspect", mode="ask"
    )
    statement = (
        f"DELETE FROM {table}"
        if operation == "DELETE"
        else f"UPDATE {table} SET task_run_id=task_run_id"
        if table == "run_transitions"
        else f"UPDATE {table} SET goal=goal"
    )
    with (
        sqlite3.connect(store.path) as conn,
        pytest.raises(sqlite3.IntegrityError, match="immutable"),
    ):
        conn.execute(statement)
    assert store.get(scope, run.task_run_id) == run


def test_store_permissions_and_symlink_rejection(tmp_path) -> None:
    path = tmp_path / "private" / "runs.db"
    TaskRunStore(path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    link = tmp_path / "link.db"
    link.symlink_to(path)
    with pytest.raises(OSError):
        TaskRunStore(link)


def test_unrelated_or_unknown_database_is_not_adopted(tmp_path) -> None:
    path = tmp_path / "other.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE user_data(value TEXT)")
        conn.execute("INSERT INTO user_data VALUES ('keep')")
    with pytest.raises(RuntimeError, match="schema"):
        TaskRunStore(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT value FROM user_data").fetchone()[0] == "keep"
        conn.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="schema"):
        TaskRunStore(path)


def test_request_fingerprint_is_bound_to_admission(tmp_path) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session")
    original = store.admit(
        scope, request_key="request", goal="same text", mode="ask", request_fingerprint="a" * 64
    )
    with pytest.raises(RunConflictError):
        store.admit(
            scope, request_key="request", goal="same text", mode="ask", request_fingerprint="b" * 64
        )
    assert store.get(scope, original.task_run_id) == original


def test_request_lookup_is_scoped_and_checks_history(tmp_path) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session")
    run = store.admit(
        scope, request_key="request", goal="inspect", mode="ask", request_fingerprint="a" * 64
    )
    assert store.find_by_request(scope, "request") == run
    assert store.find_by_request(RunScope("bob", "session"), "request") is None
    assert store.find_by_request(RunScope("alice", "other"), "request") is None
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "UPDATE task_runs SET state = 'running' WHERE task_run_id = ?", (run.task_run_id,)
        )
    with pytest.raises(RuntimeError, match="history"):
        store.find_by_request(scope, "request")


def _require_new_admission(args):  # noqa: ANN001, ANN202
    from core.task_run_storage import RunAlreadyAdmittedError

    path, scope, barrier = args
    barrier.wait(timeout=10)
    try:
        return (
            TaskRunStore(path)
            .admit(
                scope,
                request_key="same",
                goal="inspect",
                mode="ask",
                request_fingerprint="a" * 64,
                require_new=True,
            )
            .task_run_id
        )
    except RunAlreadyAdmittedError:
        return "already_admitted"


def test_require_new_admission_has_only_one_owner(tmp_path) -> None:
    path = tmp_path / "runs.db"
    TaskRunStore(path)
    scope = RunScope("alice", "session")
    with multiprocessing.Manager() as manager:
        barrier = manager.Barrier(4)
        with ProcessPoolExecutor(max_workers=4) as workers:
            outcomes = list(workers.map(_require_new_admission, [(path, scope, barrier)] * 4))
    assert outcomes.count("already_admitted") == 3
    run_id = next(result for result in outcomes if result != "already_admitted")
    assert TaskRunStore(path).get(scope, run_id).state == RunState.ADMITTED
    assert len(TaskRunStore(path).events(scope, run_id)) == 1


def test_ordinary_ask_acceptance_is_scoped_idempotent_and_atomic(tmp_path) -> None:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "session-a")
    run = store.admit(
        scope, request_fingerprint="a" * 64, request_key="ask", goal="explain", mode="ask"
    )
    run = store.transition(
        scope,
        run.task_run_id,
        expected_version=run.version,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="execution_started",
    )
    report = ProducerReport(ProducerKind.MODEL, "answer")
    run = store.submit_result(
        scope,
        run.task_run_id,
        expected_version=run.version,
        report=report,
        reason_code="result_submitted",
    )
    with pytest.raises(LookupError):
        store.accept_ordinary_ask(
            RunScope("alice", "session-b"),
            run.task_run_id,
            expected_version=run.version,
            report=report,
        )
    with pytest.raises(RunConflictError):
        store.accept_ordinary_ask(
            scope,
            run.task_run_id,
            expected_version=run.version,
            report=ProducerReport(ProducerKind.MODEL, "different answer"),
        )
    with pytest.raises(RunConflictError):
        store.transition(
            scope,
            run.task_run_id,
            expected_version=run.version,
            state=RunState.ACCEPTED,
            authority=TransitionAuthority.ACCEPTANCE,
            reason_code="bypass",
        )
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "CREATE TRIGGER fault BEFORE INSERT ON run_transitions WHEN NEW.state='completed' "
            "BEGIN SELECT RAISE(ABORT, 'completion fault'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="completion fault"):
        store.accept_ordinary_ask(
            scope,
            run.task_run_id,
            expected_version=run.version,
            report=report,
        )
    assert store.get(scope, run.task_run_id) == run
    assert store.events(scope, run.task_run_id)[-1].state == RunState.RESULT_SUBMITTED
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TRIGGER fault")
    completed = store.accept_ordinary_ask(
        scope,
        run.task_run_id,
        expected_version=run.version,
        report=report,
    )
    assert completed.terminal_at is not None
    assert TaskRunStore(store.path).get(scope, run.task_run_id) == completed
    assert (
        store.accept_ordinary_ask(
            scope,
            run.task_run_id,
            expected_version=run.version,
            report=report,
        )
        == completed
    )
    history = store.events(scope, run.task_run_id)
    assert [event.state for event in history][-2:] == [RunState.ACCEPTED, RunState.COMPLETED]
    assert history[-2].authority == TransitionAuthority.ACCEPTANCE
    with pytest.raises(RunConflictError):
        store.transition(
            scope,
            run.task_run_id,
            expected_version=completed.version,
            state=RunState.ABORTED,
            authority=TransitionAuthority.USER,
            reason_code="abort",
        )


def test_server_restart_fences_unfinished_runs_without_replay(tmp_path) -> None:
    from core.task_run_storage import open_task_run_server

    path = tmp_path / "runs.db"
    scope = RunScope("alice", "session-a")
    with open_task_run_server(path) as first:

        def admit(key):
            return first.admit(
                scope, request_fingerprint="a" * 64, request_key=key, goal="inspect", mode="auto"
            )

        pending = admit("pending")
        running = first.transition(
            scope,
            admit("running").task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_started",
        )
        intent = first.begin_tool_operation(running, model_call_id="x", request_path="a.py")
        submitted = first.transition(
            scope,
            admit("submitted").task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_started",
        )
        submitted = first.submit_result(
            scope,
            submitted.task_run_id,
            expected_version=submitted.version,
            report=ProducerReport(ProducerKind.AUTO, "candidate"),
            reason_code="result_submitted",
        )
        aborted = first.transition(
            scope,
            admit("aborted").task_run_id,
            expected_version=0,
            state=RunState.ABORTED,
            authority=TransitionAuthority.USER,
            reason_code="user_aborted",
        )
        answer = first.admit(
            scope, request_fingerprint="b" * 64, request_key="ask", goal="explain", mode="ask"
        )
        answer = first.transition(
            scope,
            answer.task_run_id,
            expected_version=answer.version,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_started",
        )
        report = ProducerReport(ProducerKind.MODEL, "answer")
        answer = first.submit_result(
            scope,
            answer.task_run_id,
            expected_version=answer.version,
            report=report,
            reason_code="result_submitted",
        )
        completed = first.accept_ordinary_ask(
            scope,
            answer.task_run_id,
            expected_version=answer.version,
            report=report,
        )
        with pytest.raises(RuntimeError, match="already owned"):
            with open_task_run_server(path):
                pytest.fail("another live server acquired the same store")
        assert first.get(scope, running.task_run_id) == running
        assert first.get(scope, pending.task_run_id) == pending
        assert first.get(scope, submitted.task_run_id) == submitted

    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TRIGGER fault BEFORE INSERT ON run_transitions "
            "WHEN NEW.state='recovery_required' AND NEW.prior_state='result_submitted' "
            "BEGIN SELECT RAISE(ABORT, 'recovery fault'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="recovery fault"):
        with open_task_run_server(path):
            pytest.fail("partial recovery must not start serving")
    for old in (pending, running, submitted):
        assert first.get(scope, old.task_run_id) == old
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TRIGGER fault")

    with open_task_run_server(path) as restarted:
        for old in (pending, running, submitted):
            current = restarted.get(scope, old.task_run_id)
            assert current.state == RunState.RECOVERY_REQUIRED
            assert current.version == old.version + 1
            event = restarted.events(scope, old.task_run_id)[-1]
            assert event.authority == TransitionAuthority.RECOVERY
            assert event.reason_code == "server_restart_requires_reconciliation"
        assert restarted.get(scope, aborted.task_run_id) == aborted
        assert restarted.get(scope, completed.task_run_id) == completed
        assert restarted.get_submission(scope, submitted.task_run_id).report.text == "candidate"
        assert (
            restarted.get_tool_operation(scope, running.task_run_id, intent.operation_id) == intent
        )
        with pytest.raises(RunConflictError):
            restarted.begin_tool_operation(running, model_call_id="y", request_path="a.py")

    with open_task_run_server(path) as restarted:
        assert restarted.get(scope, running.task_run_id).version == running.version + 1


def test_task_run_server_lease_excludes_a_separate_process(tmp_path) -> None:
    import subprocess
    import sys

    from core.task_run_storage import open_task_run_server

    path = tmp_path / "runs.db"
    probe = [
        sys.executable,
        "-c",
        "import sys\n"
        "from pathlib import Path\n"
        "from core.task_run_storage import open_task_run_server\n"
        "with open_task_run_server(Path(sys.argv[1])):\n"
        "    print('acquired')\n",
        str(path),
    ]
    with open_task_run_server(path):
        competing = subprocess.run(probe, capture_output=True, text=True, timeout=10)
        assert competing.returncode != 0
        assert "already owned" in competing.stderr
    restarted = subprocess.run(probe, capture_output=True, text=True, timeout=10)
    assert restarted.returncode == 0, restarted.stderr
    assert restarted.stdout.strip() == "acquired"


def test_v14_revision_constraint_migration_preserves_existing_run(tmp_path):
    from core.task_run_storage import _ADMISSION_SCHEMA
    from shared.models import LLMMessage

    path = tmp_path / "runs.db"
    scope = RunScope("owner", "session")
    store = TaskRunStore(path)
    original = store.admit(
        scope,
        request_key="original",
        goal="inspect",
        mode="auto",
        request_fingerprint="a" * 64,
        context_messages=[LLMMessage(role="user", content="inspect")],
    )
    capsule = store.task_context(scope, original.task_run_id)
    # Reconstruct the actual v14 immutable revision CHECK, not merely its pragma.
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(_ADMISSION_SCHEMA[0].replace("task_revisions (", "legacy_revisions ("))
        conn.execute("INSERT INTO legacy_revisions SELECT * FROM task_revisions")
        conn.execute("DROP TABLE task_revisions")
        conn.execute("ALTER TABLE legacy_revisions RENAME TO task_revisions")
        for statement in _ADMISSION_SCHEMA[-2:]:
            conn.execute(statement)
        conn.execute("PRAGMA user_version=14")
    reopened = TaskRunStore(path)
    assert reopened.get(scope, original.task_run_id) == original
    assert reopened.task_context(scope, original.task_run_id) == capsule
    assert len(reopened.events(scope, original.task_run_id)) == 1
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 16
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            "CHECK (revision >= 1)"
            in conn.execute("SELECT sql FROM sqlite_master WHERE name='task_revisions'").fetchone()[
                0
            ]
        )
        with pytest.raises(sqlite3.IntegrityError, match="immutable revision"):
            conn.execute("UPDATE task_revisions SET goal='changed'")
    assert TaskRunStore(path).get(scope, original.task_run_id) == original
