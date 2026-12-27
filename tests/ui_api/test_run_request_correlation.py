"""Read-only, exact request identity -> canonical TaskRun discovery (K-7)."""

from __future__ import annotations

# ruff: noqa: F811
import asyncio
import hashlib
import json
import sqlite3
import threading
import uuid

import pytest

from core.task_run_storage import open_task_run_server
from llm.stream_model import Done, TextDelta
from llm.types import ModelConfig
from server.http.common.idempotency import IdempotencyStore
from shared.task_run import RunScope

from .fakes import DummyAgent, _create_client, _select_local_model
from .test_durable_submission import isolated_agent  # noqa: F401

_UNKNOWN = {"correlation": "unknown", "task_run_id": None, "state": None, "version": None}


def _lookup_url(session: str) -> str:
    return f"/ui/api/sessions/{session}/runs/by-request"


def _request_key(session: str, key: str) -> str:
    # Freeze the existing durable identity independently of implementation.
    return hashlib.sha256(json.dumps(["ui.chat.send", session, key]).encode()).hexdigest()


@pytest.mark.parametrize("mode", ["ask", "auto"])
def test_exact_foreground_admission_is_discoverable_during_and_after_restart(
    monkeypatch, isolated_agent, mode
):
    agent, brain = isolated_agent
    entered, release = threading.Event(), threading.Event()
    generate = brain.generate

    def blocked_generate(*args, **kwargs):
        entered.set()
        if not release.wait(10):
            raise AssertionError("Synthetic generation not released")
        return generate(*args, **kwargs)

    monkeypatch.setattr(brain, "generate", blocked_generate)

    def explicit_stop_stream(*args, **kwargs):
        kwargs.pop("cancellation_token", None)
        produced = blocked_generate(*args, **kwargs)
        yield TextDelta(text=produced.text)
        yield Done(finish_reason="stop")

    monkeypatch.setattr(brain, "generate_stream_events", explicit_stop_stream)

    async def run():
        client = await _create_client(agent)
        send = None
        try:
            await client.app["runtime_model_state"].set_global_main(
                ModelConfig(provider="ollama", model="test")
            )
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            principal = await client.app["ui_hub"].get_session_principal_id(session)
            scope = RunScope(principal, session)
            await _select_local_model(client, session)
            await client.app["ui_hub"].set_session_workflow(session, mode=mode)
            store = client.app["task_run_store"]
            key = str(uuid.uuid4())
            headers = {"X-Slavik-Session": session, "Idempotency-Key": key}
            url = _lookup_url(session)

            missing = await client.get(url, headers=headers)
            assert missing.status == 200, await missing.text()
            assert await missing.json() == _UNKNOWN

            send = asyncio.create_task(
                client.post(
                    "/ui/api/chat/send", headers=headers, json={"content": "synthetic goal"}
                )
            )
            assert await asyncio.to_thread(entered.wait, 10), "provider never started"
            live = await client.get(url, headers=headers)
            assert live.status == 200, await live.text()
            assert live.headers["Cache-Control"] == "no-store"
            body = await live.json()
            admitted = store.find_by_request(scope, _request_key(session, key))
            assert admitted is not None
            assert body == {
                "correlation": "correlated",
                "task_run_id": admitted.task_run_id,
                "state": "running",
                "version": admitted.version,
            }
            # The live generation and canonical ID are distinct authorities.
            snapshot = await (await client.get("/ui/api/status", headers=headers)).json()
            stream_id = snapshot["active_generation"]["stream_id"]
            assert stream_id != admitted.task_run_id
            other = await client.get(url, headers={"Idempotency-Key": stream_id})
            assert await other.json() == _UNKNOWN
            assert store.get(scope, admitted.task_run_id) == admitted
            assert key not in await live.text()

            release.set()
            sent = await send
            assert sent.status == 200, await sent.text()
            calls = brain.calls
            assert calls > 0
            before = store.get(scope, admitted.task_run_id)
            # Replace in-memory idempotency and reload persisted Run storage,
            # including genuine startup recovery transition for unfinished Auto.
            with open_task_run_server(store.path) as reopened:
                client.app["task_run_store"] = reopened
                client.app["idempotency_store"] = IdempotencyStore()
                again = await client.get(url, headers=headers)
                assert again.status == 200, await again.text()
                current = reopened.get(scope, admitted.task_run_id)
                assert await again.json() == {
                    "correlation": "correlated",
                    "task_run_id": admitted.task_run_id,
                    "state": current.state.value,
                    "version": current.version,
                }
                assert current.state.value == (
                    "completed" if mode == "ask" else "recovery_required"
                )
                projection = await client.get(
                    f"/ui/api/sessions/{session}/runs/{admitted.task_run_id}/projection"
                )
                assert projection.status == 200, await projection.text()
                assert (await projection.json())["run"]["state"] == current.state.value
                # A lookup is not retry authority, and duplicate POST after
                # in-memory state loss stays fenced by the original admission.
                duplicate = await client.post(
                    "/ui/api/chat/send", headers=headers, json={"content": "synthetic goal"}
                )
                assert duplicate.status == 409
                assert brain.calls == calls
                assert reopened.get(scope, admitted.task_run_id) == current
                with sqlite3.connect(store.path) as conn:
                    assert conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0] == 1
                assert current.version >= before.version
        finally:
            release.set()
            if send is not None:
                await send
            await client.close()

    asyncio.run(run())


def test_lookup_requires_owned_session_and_exact_short_attempt_identity(tmp_path, monkeypatch):
    async def run():
        monkeypatch.chdir(tmp_path)
        client = await _create_client(DummyAgent())
        try:
            store = client.app["task_run_store"]
            hub = client.app["ui_hub"]
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            principal = await hub.get_session_principal_id(session)
            other = await hub.create_session(principal_id=principal)
            foreign = await hub.create_session(principal_id="principal_foreign")
            key = str(uuid.uuid4())
            seeded = store.admit(
                RunScope(principal, session),
                request_key=_request_key(session, key),
                goal="private owner goal",
                mode="auto",
                request_fingerprint="a" * 64,
            )
            foreign_run = store.admit(
                RunScope("principal_foreign", foreign),
                request_key=_request_key(foreign, key),
                goal="private foreign goal",
                mode="auto",
                request_fingerprint="b" * 64,
            )
            url, headers = _lookup_url(session), {"Idempotency-Key": key}

            success = await client.get(url, headers=headers)
            assert success.status == 200, await success.text()
            assert await success.json() == {
                "correlation": "correlated",
                "task_run_id": seeded.task_run_id,
                "state": "admitted",
                "version": 0,
            }
            assert "private" not in await success.text()
            assert foreign_run.task_run_id not in await success.text()
            foreign_resp = await client.get(_lookup_url(foreign), headers=headers)
            absent_resp = await client.get(_lookup_url(str(uuid.uuid4())), headers=headers)
            assert foreign_resp.status == absent_resp.status == 404
            assert await foreign_resp.json() == await absent_resp.json()
            assert (
                await (await client.get(_lookup_url(other), headers=headers)).json()
            ) == _UNKNOWN
            for unknown in (seeded.task_run_id, foreign_run.task_run_id, "legacy-auto-run"):
                response = await client.get(url, headers={"Idempotency-Key": unknown})
                assert response.status == 200
                assert await response.json() == _UNKNOWN
            for malformed in (
                [],
                [("Idempotency-Key", " ")],
                [("Idempotency-Key", key), ("Idempotency-Key", key)],
                [("Idempotency-Key", "a" * 128)],
                [("Idempotency-Key", "a" * 129)],
                [("Idempotency-Key", "sha256:" + "a" * 64)],
            ):
                refused = await client.get(url, headers=malformed)
                assert refused.status == 400
            query = await client.get(url + "?run_id=" + seeded.task_run_id, headers=headers)
            assert query.status == 400
            raw_body = await client.get(url, headers=headers, data=b"{}")
            assert raw_body.status == 400
            assert store.get(RunScope(principal, session), seeded.task_run_id) == seeded
            assert (
                store.get(RunScope("principal_foreign", foreign), foreign_run.task_run_id)
                == foreign_run
            )
            with sqlite3.connect(store.path) as conn:
                assert conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0] == 2
        finally:
            await client.close()

    asyncio.run(run())


def test_lookup_does_not_oracle_another_verified_browser_principal(tmp_path, monkeypatch):
    from shared.identity import principal_id_for_email
    from tests.test_principal_isolation_gates import MEMBER, OWNER, _start

    async def run():
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            store = client.app["task_run_store"]
            owner_id = principal_id_for_email("owner@example.com")
            member_id = principal_id_for_email("member@example.com")
            owner_session = await hub.create_session(owner_id)
            member_session = await hub.create_session(member_id)
            owner_key = str(uuid.uuid4())
            owner_run = store.admit(
                RunScope(owner_id, owner_session),
                request_key=_request_key(owner_session, owner_key),
                goal="owner",
                mode="auto",
                request_fingerprint="a" * 64,
            )
            member_run = store.admit(
                RunScope(member_id, member_session),
                request_key=_request_key(member_session, owner_key),
                goal="member",
                mode="auto",
                request_fingerprint="b" * 64,
            )
            for auth, own_session, own_run, foreign_session in (
                (OWNER, owner_session, owner_run, member_session),
                (MEMBER, member_session, member_run, owner_session),
            ):
                credentials = {**auth, "Idempotency-Key": owner_key}
                own = await client.get(_lookup_url(own_session), headers=credentials)
                assert own.status == 200
                assert (await own.json())["task_run_id"] == own_run.task_run_id
                foreign = await client.get(_lookup_url(foreign_session), headers=credentials)
                absent = await client.get(_lookup_url("not-a-session"), headers=credentials)
                assert foreign.status == absent.status == 404
                assert await foreign.json() == await absent.json()
            unauthenticated = await client.get(
                _lookup_url(owner_session), headers={"Idempotency-Key": owner_key}
            )
            assert unauthenticated.status == 401
        finally:
            await client.close()

    asyncio.run(run())


def test_lookup_corrupt_or_unavailable_store_is_not_unknown(tmp_path, monkeypatch):
    async def run():
        monkeypatch.chdir(tmp_path)
        client = await _create_client(DummyAgent())
        try:
            store = client.app["task_run_store"]
            hub = client.app["ui_hub"]
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            principal = await hub.get_session_principal_id(session)
            scope = RunScope(principal, session)
            key = str(uuid.uuid4())
            seeded = store.admit(
                scope,
                request_key=_request_key(session, key),
                goal="synthetic",
                mode="auto",
                request_fingerprint="a" * 64,
            )
            url, headers = _lookup_url(session), {"Idempotency-Key": key}
            with sqlite3.connect(store.path) as conn:
                # A version without history is not a newer run or an absent record.
                conn.execute(
                    "UPDATE task_runs SET version=1 WHERE task_run_id=?", (seeded.task_run_id,)
                )
            corrupted = await client.get(url, headers=headers)
            assert corrupted.status == 409
            assert (await corrupted.json())["error"]["code"] == "run_projection_corrupt"
            with sqlite3.connect(store.path) as conn:
                conn.execute(
                    "UPDATE task_runs SET version=0 WHERE task_run_id=?", (seeded.task_run_id,)
                )

            def unavailable(*args):
                raise sqlite3.OperationalError("private-storage-path")

            with monkeypatch.context() as patch:
                patch.setattr(store, "find_by_request", unavailable)
                failed = await client.get(url, headers=headers)
                assert failed.status == 503
                assert (await failed.json())["error"]["code"] == "run_correlation_unavailable"
                assert "private-storage-path" not in await failed.text()
            healthy = await client.get(url, headers=headers)
            assert healthy.status == 200
            assert (await healthy.json())["task_run_id"] == seeded.task_run_id
        finally:
            await client.close()

    asyncio.run(run())
