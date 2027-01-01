"""Storage-only synthetic tests; the typed UI path must remain dormant."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from uuid import uuid4

import pytest

from core.task_run_storage import (
    RunAlreadyAdmittedError,
    RunConflictError,
    TaskRunStore,
    UIReferenceAdmission,
)
from shared.dialogue_references import InputReference, UIGoalReference
from shared.task_run import (
    CONTINUATION_SCHEMA_VERSION,
    ProducerKind,
    ProducerReport,
    RunContinuationState,
    RunScope,
    RunState,
    RunStateCorruptError,
    TransitionAuthority,
    sha256_hex,
)

SECRET = "synthetic original text and attachment data"


def _proof(scope=None):
    if scope is None:
        scope = RunScope("owner", "session")
    original = InputReference(uuid4().hex, "chat", "user", None, 1, sha256_hex(SECRET))
    return UIReferenceAdmission(
        scope,
        f"lineage:{uuid4().hex}",
        f"rev:{uuid4().hex}",
        (original,),
        UIGoalReference(original.message_id, original.digest),
    )


def _admit(store, proof, *, key="a" * 64, **overrides):
    params = dict(
        request_key=key,
        mode="auto",
        request_fingerprint="b" * 64,
        proof=proof,
        expected_transcript_revision=proof.admission_transcript_cas,
        expected_session_lineage_id=proof.session_lineage_id,
        expected_ui_goal=proof.ui_goal,
    )
    params.update(overrides)
    return store.admit_ui_reference(proof.scope, **params)


def _counts(path):
    with sqlite3.connect(path) as conn:
        return tuple(
            conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in (
                "task_revisions",
                "task_runs",
                "run_transitions",
                "run_dialogue_references",
                "run_ui_goal_origins",
            )
        )


def test_atomic_ui_admission_metadata_no_raw_and_exact_replay(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    proof = _proof()
    run = _admit(store, proof)
    assert _counts(store.path) == (1, 1, 1, 1, 1)
    assert run.state == RunState.ADMITTED and run.version == 0
    reopened = TaskRunStore(store.path)
    assert reopened.ui_reference_origin(run.scope, run.task_run_id) is True
    refs = reopened.get_dialogue_references(run.scope, run.task_run_id)
    assert refs == proof.for_run(run, "b" * 64)
    assert _admit(reopened, proof, require_new=False) == run
    with pytest.raises(RunAlreadyAdmittedError):
        _admit(reopened, proof)
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT goal FROM task_revisions").fetchone() == ("",)
        assert conn.execute("SELECT kind FROM run_ui_goal_origins").fetchone() == ("ui_reference",)
        payload = conn.execute("SELECT payload FROM run_dialogue_references").fetchone()[0]
        assert json.loads(payload)["inputs"][0]["digest"] == sha256_hex(SECRET)
        assert SECRET not in "\n".join(conn.iterdump())
    with pytest.raises(RunConflictError, match="at admission"):
        reopened.bind_dialogue_references(
            run.scope,
            run.task_run_id,
            expected_version=0,
            expected_transcript_revision=proof.admission_transcript_cas,
            expected_session_lineage_id=proof.session_lineage_id,
            expected_ui_goal=proof.ui_goal,
            references=refs,
        )
    with pytest.raises(RunConflictError):
        store.admit(
            run.scope, request_key="a" * 64, mode="auto", goal=SECRET, request_fingerprint="b" * 64
        )
    assert _counts(store.path) == (1, 1, 1, 1, 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("expected_transcript_revision", "rev:" + "a" * 32),
        ("expected_session_lineage_id", f"lineage:{uuid4().hex}"),
        ("expected_ui_goal", UIGoalReference(uuid4().hex, "c" * 64)),
        ("request_key", SECRET),
        ("request_fingerprint", SECRET),
    ],
)
def test_invalid_or_stale_admission_rolls_back(tmp_path, field, value):
    store = TaskRunStore(tmp_path / "runs.db")
    with pytest.raises(ValueError):
        _admit(store, _proof(), **{field: value})
    assert _counts(store.path) == (0, 0, 0, 0, 0)


def test_existing_key_rejects_changed_exact_binding_and_foreign_scope(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    proof = _proof()
    run = _admit(store, proof)
    for changed in (
        replace(proof, admission_transcript_cas=f"rev:{uuid4().hex}"),
        replace(proof, session_lineage_id=f"lineage:{uuid4().hex}"),
        replace(proof, scope=RunScope("owner", "foreign")),
        _proof(),
    ):
        with pytest.raises(RunConflictError):
            _admit(store, changed, require_new=False)
    with pytest.raises(LookupError):
        store.ui_reference_origin(RunScope("foreign", "session"), run.task_run_id)
    with pytest.raises(RunConflictError):
        _admit(store, proof, require_new=False, request_fingerprint="c" * 64)
    assert _counts(store.path) == (1, 1, 1, 1, 1)


def test_orphan_run_row_cannot_survive_interrupted_origin_insert(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "CREATE TRIGGER fail_origin BEFORE INSERT ON run_ui_goal_origins "
            "BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="synthetic write failure"):
        _admit(store, _proof())
    assert _counts(store.path) == (0, 0, 0, 0, 0)


def test_dormant_typed_ui_fences_run_claim_raw_pause_dispatch_and_result(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    run = _admit(store, _proof())
    with pytest.raises(sqlite3.IntegrityError, match="not enabled"):
        store.transition(
            run.scope,
            run.task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_claimed",
        )
    with pytest.raises(RunStateCorruptError):
        store.intelligence_projection(run.scope, run.task_run_id)
    with pytest.raises(sqlite3.IntegrityError, match="not enabled"):
        store.record_continuation(
            run.scope,
            run.task_run_id,
            RunContinuationState(
                schema_version=CONTINUATION_SCHEMA_VERSION,
                pending_subject=None,
                operation_ids=(),
                observation_ids=(),
                next_step=1,
                goal=SECRET,
            ),
        )
    with pytest.raises(sqlite3.IntegrityError, match="not enabled"):
        store.admit_tool_dispatch(run.scope.principal_id, run.task_run_id, "read", "c" * 64)
    with pytest.raises(RunConflictError):
        store.submit_result(
            run.scope,
            run.task_run_id,
            expected_version=0,
            report=ProducerReport(ProducerKind.MODEL, SECRET),
            reason_code="done",
        )
    with sqlite3.connect(store.path) as conn:
        for table in (
            "run_state_records",
            "run_dispatch_evidence",
            "run_submissions",
            "run_approval_grants",
        ):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)
        assert SECRET not in "\n".join(conn.iterdump())
    assert store.request_run_stop(run.scope.principal_id, run.task_run_id)
    assert store.get(run.scope, run.task_run_id).state == RunState.ADMITTED
    store._mark_unfinished_for_recovery()
    recovered = store.get(run.scope, run.task_run_id)
    assert recovered.state == RunState.RECOVERY_REQUIRED
    with pytest.raises(sqlite3.IntegrityError, match="not enabled"):
        store.transition(
            run.scope,
            run.task_run_id,
            expected_version=recovered.version,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RECOVERY,
            reason_code="resume",
        )
    assert (
        store.transition(
            run.scope,
            run.task_run_id,
            expected_version=recovered.version,
            state=RunState.ABORTED,
            authority=TransitionAuthority.USER,
            reason_code="cancelled",
        ).state
        == RunState.ABORTED
    )


def test_concurrent_same_key_creates_one_identity(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    proof = _proof()

    def attempt(_):
        try:
            return _admit(store, proof)
        except RunAlreadyAdmittedError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    assert sum(x is not None for x in results) == 1
    assert _counts(store.path) == (1, 1, 1, 1, 1)


def test_v13_migration_preserves_existing_reference_unknown_origin_and_legacy_behavior(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    proof = _proof()
    legacy = store.admit(
        proof.scope, request_key="a" * 64, goal=SECRET, mode="auto", request_fingerprint="b" * 64
    )
    store.bind_dialogue_references(
        legacy.scope,
        legacy.task_run_id,
        expected_version=0,
        expected_transcript_revision=proof.admission_transcript_cas,
        expected_session_lineage_id=proof.session_lineage_id,
        expected_ui_goal=proof.ui_goal,
        references=proof.for_run(legacy, "b" * 64),
    )
    with sqlite3.connect(store.path) as conn:
        from tests.ordinary_ask_schema_fixture import empty_v16_to_v15_fixture

        empty_v16_to_v15_fixture(conn)
        conn.execute("DROP TABLE run_provider_attempts")
        conn.execute("DROP TABLE run_provider_budgets")
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'dormant_ui_%'"
        ).fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("DROP TABLE run_ui_goal_origins")
        conn.execute("PRAGMA user_version=13")
        data = {
            n: conn.execute(f"SELECT * FROM {n}").fetchall()
            for (n,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    store = TaskRunStore(store.path)
    assert store.ui_reference_origin(legacy.scope, legacy.task_run_id) is False
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (17,)
        assert data == {n: conn.execute(f"SELECT * FROM {n}").fetchall() for n in data}
    with pytest.raises(RunConflictError):
        _admit(store, proof, require_new=False)
    assert (
        store.transition(
            legacy.scope,
            legacy.task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="legacy",
        ).state
        == RunState.RUNNING
    )


def test_incompatible_v14_refused_and_no_downgrade(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TRIGGER dormant_ui_run_transition")
    previous = store.path.read_bytes()
    with pytest.raises(RuntimeError, match="v14"):
        TaskRunStore(store.path)
    assert store.path.read_bytes() == previous


def test_v14_upgrade_interruption_leaves_v13_unchanged(tmp_path, monkeypatch):
    store = TaskRunStore(tmp_path / "runs.db")
    legacy = store.admit(
        RunScope("owner", "s"),
        request_key="legacy",
        mode="ask",
        goal=SECRET,
        request_fingerprint="a" * 64,
    )
    with sqlite3.connect(store.path) as conn:
        from tests.ordinary_ask_schema_fixture import empty_v16_to_v15_fixture

        empty_v16_to_v15_fixture(conn)
        conn.execute("DROP TABLE run_provider_attempts")
        conn.execute("DROP TABLE run_provider_budgets")
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'dormant_ui_%'"
        ).fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("DROP TABLE run_ui_goal_origins")
        conn.execute("PRAGMA user_version=13")
    prior = store.path.read_bytes()
    upgrade = TaskRunStore._upgrade_ui_reference_origins

    def interrupted(conn):
        upgrade(conn)
        raise OSError("synthetic migration interruption")

    with monkeypatch.context() as patch:
        patch.setattr(TaskRunStore, "_upgrade_ui_reference_origins", staticmethod(interrupted))
        with pytest.raises(OSError, match="synthetic migration interruption"):
            TaskRunStore(store.path)
    assert prior == store.path.read_bytes()
    assert TaskRunStore(store.path).get(legacy.scope, legacy.task_run_id) == legacy


def test_downgrade_stamp_with_v14_artifacts_refused(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    run = _admit(store, _proof())
    with sqlite3.connect(store.path) as conn:
        conn.execute("PRAGMA user_version=13")
    previous = store.path.read_bytes()
    with pytest.raises(RuntimeError, match="schema"):
        TaskRunStore(store.path)
    assert store.path.read_bytes() == previous
    # No metadata, marker, or original history can be inferred or silently discarded.
    assert run.state == RunState.ADMITTED
