"""Synthetic exact ordinary Ask lifecycle. No wire or actual UI data."""

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from uuid import uuid4

import pytest

from core.run_state_stop import RunStopError
from core.task_run_storage import RunAlreadyAdmittedError, RunConflictError, TaskRunStore
from llm.dormant_deepseek_text import (
    DeepSeekSyntheticRoute,
    DormantDeepSeekTextAdapter,
    prepare_synthetic_deepseek_text,
)
from shared.ordinary_ask import OrdinaryAskPublicationReceipt, OrdinaryAskQualification
from shared.task_run import (
    ProducerKind,
    ProducerReport,
    RunScope,
    RunState,
    TransitionAuthority,
    sha256_hex,
)
from tests.test_dormant_deepseek_text import MESSAGES, success
from tests.test_ui_reference_admission import _admit, _proof


def admit(store, proof, key="a" * 64):
    route = DeepSeekSyntheticRoute(32, 512)
    request = prepare_synthetic_deepseek_text(route, MESSAGES)
    qualification = OrdinaryAskQualification(
        32,
        512,
        request.request_digest,
        request.reserved_tokens,
        (datetime.now(UTC) + timedelta(seconds=30)).isoformat(),
        uuid4().hex,
    )
    run, env = store.admit_qualified_ordinary_ask(
        proof.scope,
        request_key=key,
        request_fingerprint="b" * 64,
        proof=proof,
        expected_transcript_revision=proof.admission_transcript_cas,
        expected_session_lineage_id=proof.session_lineage_id,
        expected_ui_goal=proof.ui_goal,
        qualification=qualification,
    )
    adapter = DormantDeepSeekTextAdapter(
        store, route, env, request.request_digest, monotonic() + 30, lambda _: success()
    )
    return run, qualification, adapter


def claim(store, run, qualification, result):
    return store.claim_ordinary_ask_publication(
        run.scope,
        run.task_run_id,
        expected_version=1,
        provider_attempt_id=result.provider_attempt_id,
        request_digest=result.request_digest,
        receipt_digest=result.receipt_digest,
        output_digest=result.output_digest,
        assistant_message_id=qualification.assistant_message_id,
    )


def receipt(c):
    return OrdinaryAskPublicationReceipt(
        c.scope,
        c.session_lineage_id,
        c.assistant_message_id,
        c.parent_user_message_id,
        c.source_transcript_cas,
        "rev:" + uuid4().hex,
        c.output_digest,
        "f" * 64,
    )


def test_exact_qualified_ask_claim_acceptance_projection_and_no_raw(tmp_path: Path):
    store = TaskRunStore(tmp_path / "run.db")
    proof = _proof()
    run, q, adapter = admit(store, proof)
    assert run.state is RunState.RUNNING and run.version == 1
    assert store.ordinary_ask_qualification(run.scope, run.task_run_id) == q
    result = adapter.generate_text(MESSAGES)
    assert result.output_digest == sha256_hex(result.text)
    with pytest.raises(RunConflictError):
        claim(store, run, q, replace(result, output_digest="c" * 64))
    c = claim(store, run, q, result)
    assert store.get(run.scope, run.task_run_id).state is RunState.RESULT_SUBMITTED
    snapshot = store.interaction_projection(run.scope, run.task_run_id).run
    assert (
        snapshot.goal == ""
        and snapshot.goal_source == "ui_reference"
        and snapshot.ordinary_publication == "claimed"
    )
    with pytest.raises(LookupError):
        store.get_submission(run.scope, run.task_run_id)
    with pytest.raises(RunConflictError):
        claim(store, run, q, result)
    with pytest.raises(RunConflictError):
        store.accept_ordinary_ask_publication(
            run.scope, run.task_run_id, claim=c, receipt=replace(receipt(c), output_digest="c" * 64)
        )
    store.check_ordinary_ask_publication_pending(run.scope, run.task_run_id, claim=c)
    completed = store.accept_ordinary_ask_publication(
        run.scope, run.task_run_id, claim=c, receipt=receipt(c)
    )
    assert completed.state is RunState.COMPLETED and completed.version == 4
    reopened = TaskRunStore(store.path)
    snap = reopened.interaction_projection(run.scope, run.task_run_id).run
    assert snap.ordinary_publication == "accepted" and snap.submission_id == c.submission_id
    with pytest.raises(RunConflictError):
        store.accept_ordinary_ask_publication(
            run.scope, run.task_run_id, claim=c, receipt=receipt(c)
        )
    with sqlite3.connect(store.path) as conn:
        dump = "\n".join(conn.iterdump())
        assert result.text not in dump and MESSAGES[0].content not in dump
    with pytest.raises(LookupError):
        reopened.interaction_projection(RunScope("foreign", "session"), run.task_run_id)


def test_reference_origin_dormant_and_generic_paths_remain_refused(tmp_path):
    store = TaskRunStore(tmp_path / "run.db")
    proof = _proof()
    dormant = _admit(store, proof, key="a" * 64, mode="ask")
    with pytest.raises(RunAlreadyAdmittedError):
        admit(store, proof)
    assert store.ordinary_ask_qualification(dormant.scope, dormant.task_run_id) is None
    run, q, adapter = admit(store, _proof(), key="c" * 64)
    with pytest.raises(sqlite3.IntegrityError):
        store.submit_result(
            run.scope,
            run.task_run_id,
            expected_version=1,
            report=ProducerReport(ProducerKind.MODEL, "raw"),
            reason_code="synthetic",
        )
    with pytest.raises(RunConflictError):
        store.transition(
            run.scope,
            run.task_run_id,
            expected_version=1,
            state=RunState.RESULT_SUBMITTED,
            authority=TransitionAuthority.RUNTIME,
            reason_code="synthetic",
        )
    store._mark_unfinished_for_recovery()
    recovered = store.get(run.scope, run.task_run_id)
    assert recovered.state == RunState.RECOVERY_REQUIRED
    with pytest.raises(RunConflictError):
        store.transition(
            run.scope,
            run.task_run_id,
            expected_version=recovered.version,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RECOVERY,
            reason_code="synthetic",
        )
    from llm.dormant_deepseek_text import DormantTextError

    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)


def test_qualified_marker_and_no_generic_effect_or_old_dormant_activation(tmp_path):
    store = TaskRunStore(tmp_path / "run.db")
    dormant = _admit(store, _proof(), mode="ask")
    run, q, _ = admit(store, _proof(), key="c" * 64)
    with sqlite3.connect(store.path) as conn:
        data = conn.execute(
            "SELECT * FROM run_ordinary_ask_qualifications WHERE task_run_id=?", (run.task_run_id,)
        ).fetchone()
        assert data
        digest = conn.execute(
            "SELECT payload_sha256 FROM run_dialogue_references WHERE task_run_id=?",
            (dormant.task_run_id,),
        ).fetchone()[0]
        with pytest.raises(sqlite3.IntegrityError, match="fresh exact origin"):
            conn.execute(
                "INSERT INTO run_ordinary_ask_qualifications VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (dormant.task_run_id, *data[1:8], digest, *data[9:]),
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable UI goal origin"):
            conn.execute(
                "UPDATE run_ui_goal_origins SET kind='ordinary_ask' WHERE task_run_id=?",
                (dormant.task_run_id,),
            )
    with pytest.raises(sqlite3.IntegrityError, match="not enabled"):
        store.admit_tool_dispatch(
            run.scope.principal_id,
            run.task_run_id,
            "read",
            "a" * 64,
            session_id=run.scope.session_id,
        )
    with pytest.raises(RunConflictError, match="admitted Auto"):
        store.begin_tool_operation(run, model_call_id="synthetic", request_path="file")


def test_stop_and_restart_never_replay_claim_or_accept(tmp_path):
    store = TaskRunStore(tmp_path / "run.db")
    run, q, adapter = admit(store, _proof())
    result = adapter.generate_text(MESSAGES)
    c = claim(store, run, q, result)
    store.request_run_stop(run.scope.principal_id, run.task_run_id)
    with pytest.raises(RunStopError, match="publication_closed"):
        store.check_ordinary_ask_publication_pending(run.scope, run.task_run_id, claim=c)
    with pytest.raises(RunStopError, match="publication_closed"):
        store.accept_ordinary_ask_publication(
            run.scope, run.task_run_id, claim=c, receipt=receipt(c)
        )
    store._mark_unfinished_for_recovery()
    snapshot = store.interaction_projection(run.scope, run.task_run_id).run
    assert (
        snapshot.state == RunState.RECOVERY_REQUIRED and snapshot.ordinary_publication == "claimed"
    )
    evidence = store.recovery_evidence(run.scope, run.task_run_id)
    assert evidence["submission"]["kind"] == "synthetic_ordinary_ask_digest"
    with pytest.raises(RunConflictError):
        store.accept_ordinary_ask_publication(
            run.scope, run.task_run_id, claim=c, receipt=receipt(c)
        )
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT count(*) FROM run_ordinary_ask_publications").fetchone() == (0,)


def test_wrong_request_and_missing_output_never_claim(tmp_path):
    from llm.dormant_deepseek_text import DormantTextError
    from shared.provider_budget import ProviderBudgetUnit

    store = TaskRunStore(tmp_path / "run.db")
    run, q, adapter = admit(store, _proof())
    with pytest.raises(RunStopError, match="attempt_mismatch"):
        store.reserve_provider_attempt(
            run.scope,
            run.task_run_id,
            run_attempt_id=run.attempt_id,
            route_digest=q.route_digest,
            unit=ProviderBudgetUnit.TOKENS,
            request_nonce=str(uuid4()),
            request_digest="c" * 64,
            reserved_amount=q.reserved_tokens,
        )
    malformed = replace(adapter, transport=lambda _: success(choices=[]))
    with pytest.raises(DormantTextError, match="unqualified"):
        malformed.generate_text(MESSAGES)
    with pytest.raises(RunConflictError, match="No exact producing observation"):
        store.claim_ordinary_ask_publication(
            run.scope,
            run.task_run_id,
            expected_version=1,
            provider_attempt_id=str(uuid4()),
            request_digest=q.request_digest,
            receipt_digest="a" * 64,
            output_digest="b" * 64,
            assistant_message_id=q.assistant_message_id,
        )
    assert store.run_provider_budget_status(run.scope, run.task_run_id)["observed_amount"] == 15
    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)


def test_v15_migration_atomic_rollback_and_old_dormant_preservation(tmp_path, monkeypatch):
    from tests.ordinary_ask_schema_fixture import empty_v16_to_v15_fixture

    store = TaskRunStore(tmp_path / "run.db")
    dormant = _admit(store, _proof(), mode="ask")
    with sqlite3.connect(store.path) as conn:
        empty_v16_to_v15_fixture(conn)
        before_rows = {
            name: conn.execute(f"SELECT * FROM {name}").fetchall()
            for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    previous = store.path.read_bytes()
    upgrade = TaskRunStore._upgrade_ordinary_ask

    def interrupted(conn):
        upgrade(conn)
        raise OSError("synthetic migration interruption")

    with monkeypatch.context() as patch:
        patch.setattr(TaskRunStore, "_upgrade_ordinary_ask", staticmethod(interrupted))
        with pytest.raises(OSError):
            TaskRunStore(store.path)
    assert store.path.read_bytes() == previous
    upgraded = TaskRunStore(store.path)
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (17,)
        assert before_rows == {
            name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in before_rows
        }
    assert upgraded.ordinary_ask_qualification(dormant.scope, dormant.task_run_id) is None
    assert upgraded.ui_reference_origin(dormant.scope, dormant.task_run_id)
    with pytest.raises(sqlite3.IntegrityError):
        upgraded.transition(
            dormant.scope,
            dormant.task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="started",
        )


def test_claim_sql_rejects_noncanonical_raw_payload_and_late_deadline(tmp_path, monkeypatch):
    import core.task_run_storage as storage_module

    store = TaskRunStore(tmp_path / "run.db")
    run, q, adapter = admit(store, _proof())
    result = adapter.generate_text(MESSAGES)
    with sqlite3.connect(store.path) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="claim not current"):
            conn.execute(
                "INSERT INTO run_ordinary_ask_claims VALUES (?,?,?,?,?,?)",
                (
                    run.task_run_id,
                    str(uuid4()),
                    2,
                    datetime.now(UTC).isoformat(),
                    '{"text":"synthetic raw"}',
                    "a" * 64,
                ),
            )
    c = claim(store, run, q, result)
    real_datetime = datetime

    class Later(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime.now(tz) + timedelta(days=1)

    monkeypatch.setattr(storage_module, "datetime", Later)
    with pytest.raises(RunStopError, match="publication_closed"):
        store.accept_ordinary_ask_publication(
            run.scope, run.task_run_id, claim=c, receipt=receipt(c)
        )
    assert store.get(run.scope, run.task_run_id).state is RunState.RESULT_SUBMITTED
