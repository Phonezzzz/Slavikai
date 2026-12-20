"""First Interaction consumer of the K-7 RunState projection.

GET /ui/api/sessions/{session_id}/runs/{run_id}/projection serves the
Execution-owned InteractionProjection to the session owner only:
scope from the trusted principal + owned session, one typed 404 for
foreign/missing session and run (no oracle), canonical after/limit,
corrupt stored state as a typed refusal without echo, and the read
works in effects-disabled boot. UI rendering and delivery-ID replay
from RunState stay open (the projection carries no delivery ID).
"""

from __future__ import annotations

import asyncio
import sqlite3
import uuid

from core.run_state_projection import MAX_TRANSITIONS
from core.task_run_storage import TaskRunStore
from shared.task_run import (
    PendingSubject,
    RunApprovalState,
    RunContinuationState,
    RunOutcomeState,
    RunProcessRef,
    RunScope,
    RunState,
    TransitionAuthority,
)

from .fakes import DummyAgent, _create_client

NOW = "2026-12-20T05:00:00+00:00"
SECRET = "secret-subject-and-process-id"


def _seed_running(store: TaskRunStore, scope: RunScope, goal: str = "проверить файл"):
    admitted = store.admit(
        scope,
        request_key=f"projection-{uuid.uuid4()}",
        goal=goal,
        mode="auto",
        request_fingerprint="a" * 64,
    )
    return store.transition(
        scope,
        admitted.task_run_id,
        expected_version=admitted.version,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )


async def _client_with_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = await _create_client(DummyAgent())
    store = TaskRunStore(tmp_path / "runs.db")
    client.app["task_run_store"] = store
    session = (await (await client.get("/ui/api/status")).json())["session_id"]
    principal = await client.app["ui_hub"].get_session_principal_id(session)
    scope = RunScope(principal, session)
    run = _seed_running(store, scope)
    url = f"/ui/api/sessions/{session}/runs/{run.task_run_id}/projection"
    return client, store, session, principal, scope, run, url


def test_projection_full_payload_waiting_outcome_and_pagination(tmp_path, monkeypatch):
    async def run() -> None:
        client, store, session, principal, scope, seeded, url = await _client_with_run(
            tmp_path, monkeypatch
        )
        try:
            subject = PendingSubject("approval", SECRET, "b" * 64)
            store.record_continuation(
                scope,
                seeded.task_run_id,
                RunContinuationState(2, subject, (), (), 2, goal="цель паузы"),
            )
            store.record_approvals(
                scope, seeded.task_run_id, (RunApprovalState(subject, "pending", NOW),)
            )
            store.record_processes(
                scope, seeded.task_run_id, (RunProcessRef(SECRET, "bridge", NOW),)
            )
            store.record_outcome(
                scope,
                seeded.task_run_id,
                RunOutcomeState("waiting_approval", None, "none", "unknown", "test", True, None),
            )
            operation = store.begin_tool_operation(
                seeded, model_call_id="call-1", request_path="run.py"
            )
            before = store.get(scope, seeded.task_run_id)

            response = await client.get(url)
            assert response.status == 200, await response.text()
            assert response.headers["Cache-Control"] == "no-store"
            text = await response.text()
            body = await response.json()
            assert body["run"]["task_run_id"] == seeded.task_run_id
            assert body["run"]["attempt_id"] == seeded.attempt_id
            assert body["run"]["state"] == "running"
            assert body["run"]["version"] == seeded.version
            assert body["run"]["goal"] == "цель паузы"
            assert body["run"]["submission_id"] is None
            assert body["run"]["evidence"] == [
                {
                    "operation_id": operation.operation_id,
                    "tool_attempt_id": operation.tool_attempt_id,
                    "result_id": None,
                }
            ]
            assert body["run"]["evidence_truncated"] is False
            assert body["run"]["revision"]
            assert body["waiting_for"] == "approval"
            assert body["last_approval"]["decision"] == "pending"
            assert body["last_approval"]["recorded_at"] == NOW
            assert body["last_approval"]["subject_ref"] != SECRET
            assert body["outcome"] == {
                "phase": "waiting_approval",
                "terminal_reason": None,
                "disposition": "none",
                "verification": "unknown",
                "state_changing": True,
            }
            assert len(body["processes"]) == 1
            assert body["processes"][0]["status"] == "unknown"
            assert body["processes"][0]["ref"] != SECRET
            assert [event["version"] for event in body["transitions"]] == [0, 1]
            assert body["transitions"][0]["prior_state"] is None
            assert body["transitions"][0]["state"] == "admitted"
            assert body["transitions"][1]["state"] == "running"
            assert body["transitions"][1]["authority"] == "runtime"
            assert body["next_cursor"] is None
            # Scope and stored secrets are never echoed to the caller.
            assert SECRET not in text
            assert principal not in text
            assert session not in text

            first = await (await client.get(url, params={"limit": "1"})).json()
            assert [event["version"] for event in first["transitions"]] == [0]
            assert first["next_cursor"] == 0
            rest = await (
                await client.get(url, params={"after": str(first["next_cursor"]), "limit": "1"})
            ).json()
            assert [event["version"] for event in rest["transitions"]] == [1]
            assert rest["next_cursor"] is None
            assert first["run"]["revision"] == rest["run"]["revision"] == body["run"]["revision"]
            beyond = await (await client.get(url, params={"after": "99"})).json()
            assert beyond["transitions"] == [] and beyond["next_cursor"] is None

            # Read-only: the run is untouched and no session was created.
            assert store.get(scope, seeded.task_run_id) == before
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert len(sessions["sessions"]) == 1

            # Sweep: the neighbouring recovery surfaces still serve.
            recovery = await client.get(f"/ui/api/sessions/{session}/runs/recovery")
            assert recovery.status == 200, await recovery.text()
            evidence = await client.get(
                f"/ui/api/sessions/{session}/runs/{seeded.task_run_id}/recovery-evidence"
            )
            assert evidence.status == 404
            assert (await evidence.json())["error"]["code"] == "recovery_evidence_unavailable"
        finally:
            await client.close()

    asyncio.run(run())


def test_projection_foreign_and_missing_are_one_404(tmp_path, monkeypatch):
    async def run() -> None:
        client, store, session, principal, scope, seeded, url = await _client_with_run(
            tmp_path, monkeypatch
        )
        try:
            hub = client.app["ui_hub"]
            other_session = await hub.create_session(principal_id=principal)
            foreign_session = await hub.create_session(principal_id="principal_someone_else")
            foreign_scope = RunScope("principal_someone_else", foreign_session)
            foreign_run = _seed_running(store, foreign_scope, goal="чужая цель")
            urls = [
                # Own session, missing run.
                f"/ui/api/sessions/{session}/runs/{uuid.uuid4()}/projection",
                # Own other session, run belongs to the first session.
                f"/ui/api/sessions/{other_session}/runs/{seeded.task_run_id}/projection",
                # Another principal's session and run.
                f"/ui/api/sessions/{foreign_session}/runs/{foreign_run.task_run_id}/projection",
                # Session that does not exist at all.
                f"/ui/api/sessions/{uuid.uuid4()}/runs/{seeded.task_run_id}/projection",
            ]
            bodies = []
            for candidate in urls:
                response = await client.get(candidate)
                assert response.status == 404, candidate
                bodies.append(await response.json())
            assert all(body == bodies[0] for body in bodies)
            assert bodies[0]["error"]["code"] == "session_not_found"
            # The owner's own read still works after the refusals.
            assert (await client.get(url)).status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_projection_canonical_query_and_body_refusals(tmp_path, monkeypatch):
    async def run() -> None:
        client, store, session, principal, scope, seeded, url = await _client_with_run(
            tmp_path, monkeypatch
        )
        try:
            for query in (
                "after=-2",
                "after=01",
                "after=%2B1",
                "after=1_0",
                "after=",
                "limit=0",
                f"limit={MAX_TRANSITIONS + 1}",
                "limit=-1",
                "limit=1&limit=1",
                "after=0&after=0",
            ):
                response = await client.get(f"{url}?{query}")
                assert response.status == 400, query
                assert (await response.json())["error"]["code"] == (
                    "invalid_run_projection_request"
                ), query
            unknown = await client.get(f"{url}?bogus=1")
            assert unknown.status == 400
            assert (await unknown.json())["error"]["code"] == "unknown_query_parameter"
            bad_id = await client.get(f"/ui/api/sessions/{session}/runs/not-a-uuid/projection")
            assert bad_id.status == 400
            assert (await bad_id.json())["error"]["code"] == "invalid_run_projection_request"
            upper = await client.get(
                f"/ui/api/sessions/{session}/runs/{seeded.task_run_id.upper()}/projection"
            )
            assert upper.status == 400
            with_body = await client.get(url, data=b"{}")
            assert with_body.status == 400
            assert (await with_body.json())["error"]["code"] == "unexpected_body"
            # Boundary values are honoured, not clamped.
            edge = await client.get(url, params={"after": "-1", "limit": str(MAX_TRANSITIONS)})
            assert edge.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_projection_corrupt_is_typed_without_echo(tmp_path, monkeypatch):
    async def run() -> None:
        client, store, session, principal, scope, seeded, url = await _client_with_run(
            tmp_path, monkeypatch
        )
        try:
            store.record_continuation(
                scope,
                seeded.task_run_id,
                RunContinuationState(2, None, (), (), 2, goal="цель"),
            )
            assert (await client.get(url)).status == 200
            with sqlite3.connect(store.path) as conn:
                conn.executescript(
                    "DROP TRIGGER immutable_run_state_update;"
                    "UPDATE run_state_records SET payload_sha256='broken-secret-detail';"
                )
            response = await client.get(url)
            assert response.status == 409, await response.text()
            body = await response.json()
            assert body["error"]["code"] == "run_projection_corrupt"
            assert "broken-secret-detail" not in await response.text()
            assert SECRET not in await response.text()
        finally:
            await client.close()

    asyncio.run(run())


def test_projection_read_serves_in_effects_disabled_boot(tmp_path, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    from config.http_server_config import HttpAuthConfig
    from core.bridge_effect_store import BridgeEffectStore
    from core.desktop_policy import DesktopPolicyStore
    from server.http import app as http_app
    from server.http.common.auth import (
        UI_AUTH_COOKIE,
        _principal_id_from_token,
        _ui_auth_cookie_value,
    )
    from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

    from .fakes import TEST_API_TOKEN

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    monkeypatch.delenv("SLAVIK_EFFECTS_DISABLED", raising=False)
    principal = _principal_id_from_token(TEST_API_TOKEN)
    session = "restored-session-projection"
    storage = InMemoryUISessionStorage()
    storage.save_session(
        PersistedSession(
            session_id=session,
            created_at="2026-12-20T05:00:00+00:00",
            updated_at="2026-12-20T05:00:00+00:00",
            status="idle",
            decision=None,
            messages=[],
            principal_id=principal,
        )
    )
    store = TaskRunStore(tmp_path / "runs.db")
    seeded = _seed_running(store, RunScope(principal, session))
    app = http_app.create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=storage,
        task_run_store=store,
        bridge_effect_store=BridgeEffectStore(tmp_path / "bridge_effects.db"),
        desktop_policy_store=DesktopPolicyStore(
            tmp_path / "desktop_approvals.json",
            legacy_subject_principal_id=principal,
        ),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=True,
    )

    async def run() -> None:
        client = TestClient(
            TestServer(app),
            headers={"Cookie": f"{UI_AUTH_COOKIE}={_ui_auth_cookie_value(TEST_API_TOKEN)}"},
        )
        await client.start_server()
        try:
            response = await client.get(
                f"/ui/api/sessions/{session}/runs/{seeded.task_run_id}/projection"
            )
            assert response.status == 200, await response.text()
            body = await response.json()
            assert body["run"]["task_run_id"] == seeded.task_run_id
            assert body["run"]["state"] == "running"
            # The mode is really effects-disabled: a mutation is refused.
            mutation = await client.post("/ui/api/sessions")
            assert mutation.status == 503
            assert (await mutation.json())["error"]["code"] == "effects_disabled"
        finally:
            await client.close()

    asyncio.run(run())


def test_projection_goal_is_private_owner_content_not_log_safe(tmp_path, monkeypatch, caplog):
    """DOT P3 on the first consumer: ``run.goal`` is free-form private
    user content, not a log-safe label. It is returned verbatim only
    to the verified session owner in a ``no-store`` response; it is
    never echoed in a refusal and never written to the log by the
    read path. The field stays (no removal, no extra gate)."""

    async def run() -> None:
        client, store, session, principal, scope, seeded, url = await _client_with_run(
            tmp_path, monkeypatch
        )
        marker = "private-goal-marker-7f3a"
        try:
            store.record_continuation(
                scope,
                seeded.task_run_id,
                RunContinuationState(2, None, (), (), 2, goal=marker),
            )
            with caplog.at_level("DEBUG"):
                response = await client.get(url)
                assert response.status == 200, await response.text()
                assert response.headers["Cache-Control"] == "no-store"
                body = await response.json()
                # The owner sees their own goal verbatim.
                assert body["run"]["goal"] == marker
                # Refusals never echo it: foreign session and bad query.
                foreign = await client.get(
                    f"/ui/api/sessions/{uuid.uuid4()}/runs/{seeded.task_run_id}/projection"
                )
                assert foreign.status == 404
                assert marker not in await foreign.text()
                bad = await client.get(f"{url}?limit=0")
                assert bad.status == 400
                assert marker not in await bad.text()
            # The read path does not log the private goal.
            assert marker not in caplog.text
        finally:
            await client.close()

    asyncio.run(run())
