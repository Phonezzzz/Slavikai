"""Local official receipt qualification; no transport or actual funding."""

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from core.run_state_stop import RunStopError
from core.task_run_storage import RunAlreadyAdmittedError, RunConflictError, TaskRunStore
from shared.ordinary_ask import (
    OFFICIAL_ASK,
    OfficialAskGrant,
    OrdinaryAskQualification,
    official_route_digest,
)
from shared.provider_budget import ProviderAttemptOutcome, ProviderBudgetUnit
from shared.task_run import RunState, canonical_json, sha256_hex
from tests.test_ordinary_ask_v16 import receipt
from tests.test_ui_reference_admission import _proof


def setup(proof, *, key="a" * 64, grant=None):
    expires = (datetime.now(UTC) + timedelta(seconds=30)).isoformat()
    route = official_route_digest(32, 512)
    grant = grant or OfficialAskGrant(
        str(uuid4()), proof.scope, key, "b" * 64, route, expires, "f" * 64
    )
    q = OrdinaryAskQualification(
        32,
        512,
        grant.request_digest,
        None,
        expires,
        uuid4().hex,
        OFFICIAL_ASK,
        grant.grant_digest,
        grant.binding_digest,
    )
    return q, grant


def admit(store, proof, q, grant, key=None):
    return store.admit_official_ordinary_ask(
        proof.scope,
        request_key=key or grant.request_key,
        request_fingerprint="e" * 64,
        proof=proof,
        expected_transcript_revision=proof.admission_transcript_cas,
        expected_session_lineage_id=proof.session_lineage_id,
        expected_ui_goal=proof.ui_goal,
        qualification=q,
        grant=grant,
    )


def reserve(store, run, q):
    nonce = str(uuid4())
    attempt = store.reserve_provider_attempt(
        run.scope,
        run.task_run_id,
        run_attempt_id=run.attempt_id,
        route_digest=q.route_digest,
        unit=ProviderBudgetUnit.REQUESTS,
        request_nonce=nonce,
        request_digest=q.request_digest,
        reserved_amount=1,
    )
    return nonce, attempt


def finish(
    store, run, q, nonce, attempt, *, usage=(2000, 3, 2003), output="c" * 64, receipt_usage=None
):
    digest = sha256_hex(
        canonical_json(
            {
                "protocol": "official_text_receipt_v1",
                "route_digest": q.route_digest,
                "request_digest": q.request_digest,
                "request_nonce": nonce,
                "provider_attempt_id": attempt,
                "receipt_kind": "response",
                "status_code": 200,
                "response_digest": "d" * 64,
                "outcome": "observed",
                "reported_amount": 1,
                "output_digest": output,
                "reported_tokens": list(receipt_usage or usage),
            }
        )
    )
    store.finish_provider_attempt(
        run.scope,
        run.task_run_id,
        attempt,
        run_attempt_id=run.attempt_id,
        route_digest=q.route_digest,
        unit=ProviderBudgetUnit.REQUESTS,
        request_nonce=nonce,
        request_digest=q.request_digest,
        receipt_digest=digest,
        outcome=ProviderAttemptOutcome.OBSERVED,
        reported_amount=1,
        ordinary_receipt=("response", 200, "d" * 64, output),
        official_usage=usage,
    )
    return digest


def test_exact_official_request_count_and_observed_usage_distinct_from_synthetic(tmp_path):
    store = TaskRunStore(tmp_path / "run.db")
    proof = _proof()
    q, grant = setup(proof)
    run, env = admit(store, proof, q, grant)
    assert env.unit is ProviderBudgetUnit.REQUESTS and env.amount_cap == 1
    assert store.ordinary_ask_qualification(run.scope, run.task_run_id) == q
    nonce, attempt = reserve(store, run, q)
    with pytest.raises(RunStopError):
        reserve(store, run, q)
    # Official prompt usage may exceed byte budget. It is not a billed-token cap.
    digest = finish(store, run, q, nonce, attempt)
    assert finish(store, run, q, nonce, attempt) == digest
    with pytest.raises(RunStopError):
        finish(store, run, q, nonce, attempt, usage=(30, 2, 32))
    with pytest.raises(RunStopError):
        reserve(store, run, q)
    status = store.run_provider_budget_status(run.scope, run.task_run_id)
    assert status["unit"] == "requests" and status["observed_amount"] == 1
    c = store.claim_ordinary_ask_publication(
        run.scope,
        run.task_run_id,
        expected_version=1,
        provider_attempt_id=attempt,
        request_digest=q.request_digest,
        receipt_digest=digest,
        output_digest="c" * 64,
        assistant_message_id=q.assistant_message_id,
    )
    assert c.qualification_kind == OFFICIAL_ASK
    assert c.payload()["kind"] == "official_ordinary_ask_digest"
    store.accept_ordinary_ask_publication(run.scope, run.task_run_id, claim=c, receipt=receipt(c))
    reopened = TaskRunStore(store.path)
    assert reopened.get(run.scope, run.task_run_id).state is RunState.COMPLETED
    with sqlite3.connect(store.path) as conn:
        assert conn.execute(
            "SELECT prompt_tokens,completion_tokens,total_tokens FROM run_ordinary_ask_usage"
        ).fetchone() == (2000, 3, 2003)
        assert conn.execute(
            "SELECT reserved_tokens,qualification_kind FROM run_ordinary_ask_qualifications"
        ).fetchone() == (None, OFFICIAL_ASK)


def test_one_use_grant_scoped_and_consumed_across_restart(tmp_path):
    store = TaskRunStore(tmp_path / "run.db")
    proof = _proof()
    q, grant = setup(proof)
    with pytest.raises(RunConflictError):
        admit(store, proof, q, grant, key="1" * 64)
    with pytest.raises(RunConflictError):
        store.admit_qualified_ordinary_ask(
            proof.scope,
            request_key=grant.request_key,
            request_fingerprint="e" * 64,
            proof=proof,
            expected_transcript_revision=proof.admission_transcript_cas,
            expected_session_lineage_id=proof.session_lineage_id,
            expected_ui_goal=proof.ui_goal,
            qualification=q,
        )
    admit(store, proof, q, grant)
    store = TaskRunStore(store.path)
    altered = replace(grant, request_key="1" * 64)
    adjusted = replace(q, grant_binding_digest=altered.binding_digest)
    with pytest.raises(RunAlreadyAdmittedError):
        admit(store, proof, adjusted, altered)
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT count(*) FROM run_ordinary_ask_qualifications").fetchone() == (
            1,
        )


def test_invalid_official_usage_or_mismatched_receipt_leaves_pending(tmp_path):
    store = TaskRunStore(tmp_path / "run.db")
    proof = _proof()
    q, grant = setup(proof)
    run, _ = admit(store, proof, q, grant)
    nonce, attempt = reserve(store, run, q)
    for usage, receipt_usage in [
        ((5, 33, 38), None),
        ((5, 1, 7), None),
        ((5, 0, 5), None),
        ((5, 1, 6), (6, 1, 7)),
    ]:
        with pytest.raises(RunStopError):
            finish(store, run, q, nonce, attempt, usage=usage, receipt_usage=receipt_usage)
    status = store.run_provider_budget_status(run.scope, run.task_run_id)
    assert status["pending_attempts"] == 1
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT count(*) FROM run_ordinary_ask_usage").fetchone() == (0,)
    finish(store, run, q, nonce, attempt, output=None)
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT count(*) FROM run_ordinary_ask_usage").fetchone() == (1,)
        assert conn.execute("SELECT count(*) FROM run_ordinary_ask_observations").fetchone() == (0,)


def _fixture_v16(conn):
    """Test-only historical fixture: all rows must be original synthetic facts."""
    from core.task_run_storage import (
        _ORDINARY_ASK_GUARDS,
        _ORDINARY_ASK_NAMES,
        _ORDINARY_ASK_ORIGIN_REPLACEMENTS,
        _ORDINARY_ASK_PROVIDER_REPLACEMENTS,
        _ORDINARY_ASK_TABLES,
        _ORDINARY_ASK_V17_GUARDS,
        _ORDINARY_ASK_V17_ORIGIN_REPLACEMENTS,
        _ORDINARY_ASK_V17_PROVIDER_REPLACEMENTS,
    )

    assert conn.execute("SELECT COUNT(*) FROM run_ordinary_ask_usage").fetchone() == (0,)
    tables = {n: conn.execute(f"SELECT * FROM {n}").fetchall() for n in _ORDINARY_ASK_NAMES}
    assert all(r[-2:] == (None, None) for r in tables[_ORDINARY_ASK_NAMES[0]])
    tables[_ORDINARY_ASK_NAMES[0]] = [r[:-2] for r in tables[_ORDINARY_ASK_NAMES[0]]]
    for sql in (
        _ORDINARY_ASK_V17_GUARDS
        + _ORDINARY_ASK_V17_ORIGIN_REPLACEMENTS
        + _ORDINARY_ASK_V17_PROVIDER_REPLACEMENTS
    ):
        conn.execute(f"DROP TRIGGER {sql.split()[2]}")
    conn.execute("DROP TABLE run_ordinary_ask_usage")
    for n in reversed(_ORDINARY_ASK_NAMES):
        conn.execute(f"DROP TABLE {n}")
    for sql in _ORDINARY_ASK_TABLES:
        conn.execute(sql)
    for n, rows in tables.items():
        for row in rows:
            conn.execute(f"INSERT INTO {n} VALUES ({','.join('?' for _ in row)})", row)
    for sql in (
        _ORDINARY_ASK_GUARDS
        + _ORDINARY_ASK_ORIGIN_REPLACEMENTS
        + _ORDINARY_ASK_PROVIDER_REPLACEMENTS
    ):
        conn.execute(sql)
    conn.execute("PRAGMA user_version=16")


def test_v16_completed_pending_stop_migration_and_rollback(tmp_path, monkeypatch):
    from tests.test_dormant_deepseek_text import MESSAGES
    from tests.test_ordinary_ask_v16 import admit as old_admit
    from tests.test_ordinary_ask_v16 import claim as old_claim

    s = TaskRunStore(tmp_path / "run.db")
    r, q, adapter = old_admit(s, _proof())
    c = old_claim(s, r, q, adapter.generate_text(MESSAGES))
    s.accept_ordinary_ask_publication(r.scope, r.task_run_id, claim=c, receipt=receipt(c))
    r2, q2, _ = old_admit(s, _proof(), key="b" * 64)
    s.reserve_provider_attempt(
        r2.scope,
        r2.task_run_id,
        run_attempt_id=r2.attempt_id,
        route_digest=q2.route_digest,
        unit=ProviderBudgetUnit.TOKENS,
        request_nonce=str(uuid4()),
        request_digest=q2.request_digest,
        reserved_amount=q2.reserved_amount,
    )
    s.request_run_stop(r2.scope.principal_id, r2.task_run_id)
    with sqlite3.connect(s.path) as conn:
        _fixture_v16(conn)
        rows = {
            n: conn.execute(f"SELECT * FROM {n}").fetchall()
            for (n,) in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
    original = s.path.read_bytes()
    upgrade = TaskRunStore._upgrade_official_ask

    def interrupted(conn):
        upgrade(conn)
        raise OSError("synthetic interrupt")

    with monkeypatch.context() as patch:
        patch.setattr(TaskRunStore, "_upgrade_official_ask", staticmethod(interrupted))
        with pytest.raises(OSError):
            TaskRunStore(s.path)
    assert s.path.read_bytes() == original
    reopened = TaskRunStore(s.path)
    with sqlite3.connect(s.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (17,)
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
        after = {n: conn.execute(f"SELECT * FROM {n}").fetchall() for n in rows}
        quals = after["run_ordinary_ask_qualifications"]
        assert all(row[-2:] == (None, None) for row in quals)
        after["run_ordinary_ask_qualifications"] = [row[:-2] for row in quals]
        assert rows == after
    assert (
        reopened.interaction_projection(r.scope, r.task_run_id).run.ordinary_publication
        == "accepted"
    )
    assert reopened.ordinary_ask_qualification(r.scope, r.task_run_id) == q
    assert reopened.run_provider_budget_status(r2.scope, r2.task_run_id)["pending_attempts"] == 1
    assert reopened.run_stop_requested(r2.scope.principal_id, r2.task_run_id)


def test_corrupt_v16_qualification_rolls_back_without_reset(tmp_path):
    from tests.test_ordinary_ask_v16 import admit as old_admit

    store = TaskRunStore(tmp_path / "run.db")
    old_admit(store, _proof())
    with sqlite3.connect(store.path) as conn:
        _fixture_v16(conn)
        name = "immutable_run_ordinary_ask_qualifications_update"
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name=?", (name,)).fetchone()[0]
        conn.execute(f"DROP TRIGGER {name}")
        # SQL shape stays valid, but the verified route binding is corrupt.
        conn.execute("UPDATE run_ordinary_ask_qualifications SET route_digest=?", ("e" * 64,))
        conn.execute(sql)
    before = store.path.read_bytes()
    with pytest.raises(RunStopError):
        TaskRunStore(store.path)
    assert store.path.read_bytes() == before
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (16,)


def test_official_stop_after_reservation_records_truth_but_cannot_claim(tmp_path):
    store = TaskRunStore(tmp_path / "run.db")
    proof = _proof()
    q, grant = setup(proof)
    run, _ = admit(store, proof, q, grant)
    for unit, amount in ((ProviderBudgetUnit.TOKENS, 1), (ProviderBudgetUnit.REQUESTS, 2)):
        with pytest.raises(RunStopError):
            store.reserve_provider_attempt(
                run.scope,
                run.task_run_id,
                run_attempt_id=run.attempt_id,
                route_digest=q.route_digest,
                unit=unit,
                request_nonce=str(uuid4()),
                request_digest=q.request_digest,
                reserved_amount=amount,
            )
    nonce, attempt = reserve(store, run, q)
    store.request_run_stop(run.scope.principal_id, run.task_run_id)
    digest = finish(store, run, q, nonce, attempt)
    with pytest.raises(RunStopError):
        store.claim_ordinary_ask_publication(
            run.scope,
            run.task_run_id,
            expected_version=1,
            provider_attempt_id=attempt,
            request_digest=q.request_digest,
            receipt_digest=digest,
            output_digest="c" * 64,
            assistant_message_id=q.assistant_message_id,
        )
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM run_ordinary_ask_usage").fetchone() == (1,)
        assert conn.execute("SELECT COUNT(*) FROM run_ordinary_ask_claims").fetchone() == (0,)


def test_exact_official_pending_permit_refuses_forgery_and_stop(tmp_path):
    store = TaskRunStore(tmp_path / "run.db")
    proof = _proof()
    q, grant = setup(proof)
    run, _ = admit(store, proof, q, grant)
    nonce, attempt = reserve(store, run, q)
    args = dict(
        run_attempt_id=run.attempt_id,
        provider_attempt_id=attempt,
        request_nonce=nonce,
        qualification=q,
    )
    store.check_official_ask_pending_attempt(run.scope, run.task_run_id, **args)
    for altered in (
        {"request_nonce": str(uuid4())},
        {"provider_attempt_id": str(uuid4())},
        {"qualification": replace(q, request_digest="d" * 64)},
        {"run_attempt_id": str(uuid4())},
    ):
        with pytest.raises(RunStopError):
            store.check_official_ask_pending_attempt(run.scope, run.task_run_id, **(args | altered))
    store.request_run_stop(run.scope.principal_id, run.task_run_id)
    with pytest.raises(RunStopError):
        store.check_official_ask_pending_attempt(run.scope, run.task_run_id, **args)
