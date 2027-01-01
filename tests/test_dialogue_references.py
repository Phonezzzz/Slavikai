import json
import sqlite3
from dataclasses import replace
from uuid import UUID, uuid4

import pytest

from core.task_run_storage import RunConflictError, TaskRunStore
from server.ui_session_storage import PersistedSession, SQLiteUISessionStorage
from shared.dialogue_references import DialogueReferences, InputReference, UIGoalReference
from shared.task_run import (
    ProducerKind,
    ProducerReport,
    RunScope,
    RunState,
    RunStateCorruptError,
    TransitionAuthority,
)


def _reference(store: TaskRunStore):
    scope = RunScope("owner", "session")
    run = store.admit(
        scope,
        request_key=uuid4().hex,
        goal="private raw legacy goal",
        mode="ask",
        request_fingerprint="a" * 64,
    )
    user = InputReference(uuid4().hex, "chat", "user", None, 2, "b" * 64)
    assistant = InputReference(uuid4().hex, "chat", "assistant", user.message_id, 4, "c" * 64)
    ref = DialogueReferences(
        scope,
        run.task_run_id,
        run.task_id,
        run.task_revision,
        run.attempt_id,
        f"lineage:{uuid4().hex}",
        f"rev:{uuid4().hex}",
        "a" * 64,
        (user, assistant),
        UIGoalReference(user.message_id, user.digest),
    )
    return run, ref


def _bind(store, run, ref, **kwargs):
    return store.bind_dialogue_references(
        run.scope,
        run.task_run_id,
        expected_version=0,
        expected_transcript_revision=ref.admission_transcript_cas,
        expected_session_lineage_id=ref.session_lineage_id,
        expected_ui_goal=ref.ui_goal,
        references=ref,
        **kwargs,
    )


def test_metadata_roundtrip_and_storage(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    run, ref = _reference(store)
    assert DialogueReferences.from_json(ref.to_json()) == ref
    assert store.get_dialogue_references(run.scope, run.task_run_id) is None
    _bind(store, run, ref)
    _bind(store, run, ref)
    assert TaskRunStore(store.path).get_dialogue_references(run.scope, run.task_run_id) == ref
    assert store.get(run.scope, run.task_run_id) == run
    with sqlite3.connect(store.path) as conn:
        payload = conn.execute("SELECT payload FROM run_dialogue_references").fetchone()[0]
        assert payload == ref.to_json()
        assert "private raw legacy goal" not in payload and '"content"' not in payload
        for command in (
            "UPDATE run_dialogue_references SET payload='x'",
            "DELETE FROM run_dialogue_references",
        ):
            with pytest.raises(sqlite3.IntegrityError, match="immutable dialogue reference"):
                conn.execute(command)
    with pytest.raises(RunConflictError):
        _bind(store, run, replace(ref, session_lineage_id=f"lineage:{uuid4().hex}"))
    with pytest.raises(LookupError):
        store.get_dialogue_references(RunScope("foreign", "session"), run.task_run_id)


@pytest.mark.parametrize(
    "field,value",
    [
        ("task_run_id", uuid4().hex),
        ("task_id", uuid4().hex),
        ("task_revision", 2),
        ("attempt_id", uuid4().hex),
        ("admission_request_fingerprint", "d" * 64),
        ("scope", RunScope("foreign", "session")),
        ("scope", RunScope("owner", "foreign")),
    ],
)
def test_reject_foreign_binding(tmp_path, field, value):
    store = TaskRunStore(tmp_path / "runs.db")
    run, ref = _reference(store)
    with pytest.raises(RunConflictError):
        _bind(store, run, replace(ref, **{field: value}))
    assert store.get_dialogue_references(run.scope, run.task_run_id) is None


@pytest.mark.parametrize(
    "modify",
    [
        lambda p: p.update(content="raw"),
        lambda p: p.update(schema_version=True),
        lambda p: p.update(task_revision=True),
        lambda p: p.update(session_id="x" * 257),
        lambda p: p.update(session_lineage_id=" raw text "),
        lambda p: p["inputs"][0].update(digest="x" * 64),
        lambda p: p["inputs"][0].update(content="raw"),
        lambda p: p["inputs"][0].update(sequence=True),
        lambda p: p["inputs"][0].update(sequence=2**63),
        lambda p: p["inputs"][1].update(lane="workspace"),
        lambda p: p["inputs"][1].update(parent_user_message_id=uuid4().hex),
        lambda p: p["inputs"][1].update(sequence=1),
        lambda p: p["inputs"].append(p["inputs"][0]),
        lambda p: p.update(inputs=p["inputs"] * 49),
        lambda p: p.update(inputs=[]),
        lambda p: p["ui_goal"].update(digest="d" * 64),
        lambda p: p["ui_goal"].update(message_id=uuid4().hex),
        lambda p: p.update(
            ui_goal={"message_id": p["inputs"][1]["message_id"], "digest": "c" * 64}
        ),
    ],
)
def test_invalid_metadata(tmp_path, modify):
    _, ref = _reference(TaskRunStore(tmp_path / "runs.db"))
    payload = json.loads(ref.to_json())
    modify(payload)
    with pytest.raises(ValueError):
        DialogueReferences.from_json(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def test_cas_and_stop_and_run_version(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    run, ref = _reference(store)
    with pytest.raises(RunConflictError, match="snapshot"):
        store.bind_dialogue_references(
            run.scope,
            run.task_run_id,
            expected_version=0,
            expected_transcript_revision=f"rev:{uuid4().hex}",
            expected_session_lineage_id=ref.session_lineage_id,
            expected_ui_goal=ref.ui_goal,
            references=ref,
        )
    store.request_run_stop(run.scope.principal_id, run.task_run_id)
    with pytest.raises(RunConflictError, match="Stopped"):
        _bind(store, run, ref)
    run, ref = _reference(store)
    store.transition(
        run.scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="execution_started",
    )
    with pytest.raises(RunConflictError, match="Fresh"):
        _bind(store, run, ref)


def test_migration_preserves_receipt_stop_and_no_backfill(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    run, _ = _reference(store)
    running = store.transition(
        run.scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="execution_started",
    )
    key = store.admit_tool_dispatch(
        run.scope.principal_id, run.task_run_id, "read", "a" * 64, session_id=run.scope.session_id
    )
    assert key
    store.finish_tool_dispatch(run.scope.principal_id, run.task_run_id, key, "b" * 64)
    store.submit_result(
        run.scope,
        run.task_run_id,
        expected_version=running.version,
        report=ProducerReport(ProducerKind.MODEL, "receipt"),
        reason_code="done",
    )
    store.request_run_stop(run.scope.principal_id, run.task_run_id)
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
        conn.execute("DROP TABLE run_dialogue_references")
        conn.execute("PRAGMA user_version=12")
        table_names = [
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        before = {name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in table_names}
    store = TaskRunStore(store.path)
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 17
        assert before == {
            name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in table_names
        }
    assert store.get_dialogue_references(run.scope, run.task_run_id) is None
    assert store.get_submission(run.scope, run.task_run_id).report.text == "receipt"
    assert (
        store.admit_tool_dispatch(run.scope.principal_id, run.task_run_id, "read", "a" * 64) is None
    )


def test_incompatible_v13_refused(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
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
        conn.execute("DROP TABLE run_dialogue_references")
        conn.execute(
            "CREATE TABLE run_dialogue_references "
            "(task_run_id TEXT, payload TEXT, payload_sha256 TEXT)"
        )
        conn.execute("PRAGMA user_version=13")
    before = store.path.read_bytes()
    with pytest.raises(RuntimeError, match="v13"):
        TaskRunStore(store.path)
    assert store.path.read_bytes() == before


def test_corruption_and_duplicate_json_key_refused(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    run, ref = _reference(store)
    with pytest.raises(ValueError):
        DialogueReferences.from_json('{"schema_version":1,' + ref.to_json()[1:])
    _bind(store, run, ref)
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TRIGGER immutable_dialogue_reference_update")
        conn.execute("UPDATE run_dialogue_references SET payload_sha256=?", ("f" * 64,))
    with pytest.raises(RunStateCorruptError):
        store.get_dialogue_references(run.scope, run.task_run_id)


def test_explicit_goal_and_lineage_are_independent_expected_values(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    run, ref = _reference(store)
    for lineage, goal in ((f"lineage:{uuid4().hex}", ref.ui_goal), (ref.session_lineage_id, None)):
        with pytest.raises(RunConflictError):
            store.bind_dialogue_references(
                run.scope,
                run.task_run_id,
                expected_version=0,
                expected_transcript_revision=ref.admission_transcript_cas,
                expected_session_lineage_id=lineage,
                expected_ui_goal=goal,
                references=ref,
            )
    assert store.get_dialogue_references(run.scope, run.task_run_id) is None
    no_ui_goal = replace(ref, ui_goal=None)
    _bind(store, run, no_ui_goal)
    assert store.get_dialogue_references(run.scope, run.task_run_id) == no_ui_goal


def test_maximum_reference_count_and_size(tmp_path):
    _, ref = _reference(TaskRunStore(tmp_path / "runs.db"))
    refs = tuple(
        InputReference(uuid4().hex, "chat", "user", None, i, "a" * 64) for i in range(1, 97)
    )
    bounded = replace(ref, inputs=refs, ui_goal=None)
    assert DialogueReferences.from_json(bounded.to_json()) == bounded
    with pytest.raises(ValueError):
        replace(bounded, inputs=refs + (replace(refs[-1], sequence=97),))
    with pytest.raises(ValueError):
        DialogueReferences.from_json(" " * (48 * 1024 + 1))


def test_additive_migration_rolls_back_if_interrupted(tmp_path, monkeypatch):
    store = TaskRunStore(tmp_path / "runs.db")
    run, _ = _reference(store)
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
        conn.execute("DROP TABLE run_dialogue_references")
        conn.execute("PRAGMA user_version=12")
    upgrade = TaskRunStore._upgrade_dialogue_references

    def interrupted(conn):
        upgrade(conn)
        raise OSError("synthetic interruption")

    with monkeypatch.context() as patch:
        patch.setattr(TaskRunStore, "_upgrade_dialogue_references", staticmethod(interrupted))
        with pytest.raises(OSError, match="synthetic interruption"):
            TaskRunStore(store.path)
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 12
        assert (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='run_dialogue_references'"
            ).fetchone()
            is None
        )
    assert TaskRunStore(store.path).get(run.scope, run.task_run_id) == run


def test_actual_durable_transcript_cas_is_preserved_exactly(tmp_path, monkeypatch):
    store = TaskRunStore(tmp_path / "runs.db")
    run, ref = _reference(store)
    ui = SQLiteUISessionStorage(tmp_path / "ui.db")
    state = PersistedSession(
        session_id=run.scope.session_id,
        principal_id=run.scope.principal_id,
        created_at="2027-01-01T00:00:00+00:00",
        updated_at="2027-01-01T00:00:00+00:00",
        status="idle",
        decision=None,
        messages=[],
    )
    # The durable storage implementation must preserve numeric UUIDs as TEXT.
    forced = UUID("00000000000040008000000000000000")
    with monkeypatch.context() as patch:
        patch.setattr("server.ui_session_storage.uuid.uuid4", lambda: forced)
        revision = ui.save_session_snapshot_with_revision(state)
    reopened = SQLiteUISessionStorage(tmp_path / "ui.db")
    actual = reopened.get_transcript_revision(run.scope.session_id, run.scope.principal_id)
    assert revision == actual == f"rev:{forced.hex}"
    bound = replace(ref, admission_transcript_cas=actual)
    _bind(store, run, bound)
    assert TaskRunStore(store.path).get_dialogue_references(run.scope, run.task_run_id) == bound
    with sqlite3.connect(store.path) as conn:
        payload = conn.execute("SELECT payload FROM run_dialogue_references").fetchone()[0]
    assert json.loads(payload)["admission_transcript_cas"] == actual
    # Do not accept prefix removal or alias equivalence as CAS equality.
    with pytest.raises(RunConflictError, match="snapshot"):
        store.bind_dialogue_references(
            run.scope,
            run.task_run_id,
            expected_version=0,
            expected_transcript_revision=forced.hex,
            expected_session_lineage_id=bound.session_lineage_id,
            expected_ui_goal=bound.ui_goal,
            references=bound,
        )


@pytest.mark.parametrize(
    "invalid",
    [
        "0" * 32,
        "deadbeefdead4eef8eadbeefdeadbeef",
        "1.234e+32",
        "rev:" + "A" * 32,
        "REV:" + "a" * 32,
        " rev:" + "a" * 32,
        "rev:" + "a" * 32 + " ",
        "rev:" + "a" * 31,
        "rev:" + "a" * 33,
        "rev:" + "g" * 32,
        None,
        123,
        True,
    ],
)
def test_new_references_reject_noncanonical_transcript_tokens(tmp_path, invalid):
    _, ref = _reference(TaskRunStore(tmp_path / "runs.db"))
    with pytest.raises(ValueError):
        replace(ref, admission_transcript_cas=invalid)
    value = json.loads(ref.to_json())
    value["admission_transcript_cas"] = invalid
    with pytest.raises(ValueError):
        DialogueReferences.from_json(json.dumps(value, sort_keys=True, separators=(",", ":")))


@pytest.mark.parametrize(
    "invalid",
    [
        uuid4().hex,
        "lineage:" + "a" * 32,
        "lineage:00000000000040007000000000000000",
        "LINEAGE:00000000000040008000000000000000",
        "lineage:00000000000040008000000000000000 ",
        None,
    ],
)
def test_new_references_require_exact_prefixed_v4_lineage(tmp_path, invalid):
    _, ref = _reference(TaskRunStore(tmp_path / "runs.db"))
    with pytest.raises(ValueError):
        replace(ref, session_lineage_id=invalid)
    payload = json.loads(ref.to_json())
    payload["session_lineage_id"] = invalid
    with pytest.raises(ValueError):
        DialogueReferences.from_json(json.dumps(payload, sort_keys=True, separators=(",", ":")))
