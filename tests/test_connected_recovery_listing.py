"""Connected recovery discovery includes unresolved effects outside recovery_required."""

from core.task_run_storage import TaskRunStore
from shared.task_run import RunScope, RunState, TransitionAuthority


def _running(store, scope, key):
    row = store.admit(scope, request_key=key, goal=key, mode="auto", request_fingerprint="a" * 64)
    return store.transition(
        scope,
        row.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="execution_claimed",
    )


def test_pending_effect_and_provider_are_listed_even_after_abort(tmp_path):
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("owner", "session")
    dispatch = _running(store, scope, "dispatch")
    assert store.admit_tool_dispatch(
        scope.principal_id,
        dispatch.task_run_id,
        "workspace_write",
        "a" * 64,
        session_id=scope.session_id,
    )
    store.transition(
        scope,
        dispatch.task_run_id,
        expected_version=dispatch.version,
        state=RunState.ABORTED,
        authority=TransitionAuthority.USER,
        reason_code="cancelled",
    )
    provider = _running(store, scope, "provider")
    store.reserve_provider_attempt(
        scope,
        provider.task_run_id,
        route_digest="b" * 64,
        token_cap=100,
        reserved_tokens=10,
    )
    store.transition(
        scope,
        provider.task_run_id,
        expected_version=provider.version,
        state=RunState.ABORTED,
        authority=TransitionAuthority.USER,
        reason_code="cancelled",
    )
    assert store.recovery_runs(scope)["runs"] == []
    found = {
        row["task_run_id"]: row for row in store.recovery_runs(scope, include_pending=True)["runs"]
    }
    assert set(found) == {dispatch.task_run_id, provider.task_run_id}
    assert found[dispatch.task_run_id]["pending_dispatch"] is True
    assert found[dispatch.task_run_id]["run_state"] == "aborted"
    assert found[dispatch.task_run_id]["recovery_prior_state"] is None
    assert found[provider.task_run_id]["pending_dispatch"] is False
    assert found[provider.task_run_id]["pending_provider_attempts"] == 1
    assert store.recovery_runs(RunScope("owner", "foreign"), include_pending=True)["runs"] == []
    assert store.recovery_runs(RunScope("foreign", "session"), include_pending=True)["runs"] == []
