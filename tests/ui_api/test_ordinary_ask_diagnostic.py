"""Actual HTTP send/cancel handler, private synthetic fixture only."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from threading import Event, Timer
from time import monotonic

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.task_run_storage import TaskRunStore
from llm.dormant_deepseek_text import SyntheticDeepSeekReply
from server.http.app import create_app
from server.http.common.request_identity import VerifiedAccessClaims
from server.http.handlers.ordinary_ask_diagnostic import (
    SYNTHETIC_ORDINARY_ASK_FIXTURE,
    SyntheticOrdinaryAskFixture,
)
from server.ui_session_storage import SQLiteUISessionStorage
from shared.identity import principal_id_for_email
from shared.task_run import RunScope, RunState, sha256_hex
from tests.test_cloudflare_access import StubAccessVerifier
from tests.test_dormant_deepseek_text import success
from tests.ui_api.test_memory_management import _isolate

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")
HEADERS = {"Cf-Access-Jwt-Assertion": "owner"}
SEND = "/ui/api/chat/send"
CANCEL = "/ui/api/chat/cancel"


async def start(tmp_path, response=None, release=None):
    storage = SQLiteUISessionStorage(tmp_path / "ui.db")
    runs = TaskRunStore(tmp_path / "runs.db")
    app = create_app(
        ui_storage=storage,
        task_run_store=runs,
        effects_disabled=False,
        auth_config=HttpAuthConfig(
            api_token="automation-fixture",
            browser_auth_mode="cloudflare",
            cloudflare_access_issuer="https://example.cloudflareaccess.com",
            cloudflare_access_aud="test",
            owner_email="owner@example.com",
        ),
        cloudflare_access_verifier=StubAccessVerifier(
            {
                "owner": VerifiedAccessClaims(email="owner@example.com"),
                "member": VerifiedAccessClaims(email="member@example.com"),
            }
        ),
    )
    hub = app["ui_hub"]
    sid = await hub.create_session(OWNER)
    fixture = SyntheticOrdinaryAskFixture(
        OWNER, sid, response or success(), wait_until_released=release
    )
    app[SYNTHETIC_ORDINARY_ASK_FIXTURE] = fixture

    class NoHostStop:
        async def stop(self, **kwargs):
            raise AssertionError("Synthetic ordinary Ask cannot call host STOP")

    app["run_stop_caller"] = NoHostStop()
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, fixture, storage, runs, sid


def headers(sid, key="synthetic-attempt"):
    return {**HEADERS, "X-Slavik-Session": sid, "Idempotency-Key": key}


def only_run(runs, sid):
    with sqlite3.connect(runs.path) as conn:
        (run_id,) = conn.execute("SELECT task_run_id FROM task_runs").fetchone()
    return runs.get(RunScope(OWNER, sid), run_id)


def test_actual_http_ordinary_ask_persists_exact_accepted_result_and_refuses_replay(
    monkeypatch, tmp_path: Path
):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, fixture, storage, runs, sid = await start(tmp_path)
        try:
            request = await client.post(
                SEND,
                headers=headers(sid),
                json={"content": "synthetic private input", "force_canvas": False},
            )
            body = await request.json()
            assert request.status == 200, body
            assert body["synthetic_diagnostic"] is True
            assert body["selected_model"] is None
            assert [m["content"] for m in body["messages"]] == [
                "synthetic private input",
                "synthetic result",
            ]
            state = only_run(runs, sid)
            assert state.state is RunState.COMPLETED and state.version == 4
            assert body["canonical_run_id"] == state.task_run_id
            assert fixture.call_count == 1
            ui = storage.load_sessions()[0]
            assert len(ui.messages) == 2
            assert ui.messages[1]["parent_user_message_id"] == ui.messages[0]["message_id"]
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute(
                    "SELECT output_digest FROM run_ordinary_ask_observations"
                ).fetchone() == (sha256_hex("synthetic result"),)
                assert conn.execute(
                    "SELECT count(*) FROM run_ordinary_ask_publications"
                ).fetchone() == (1,)
                dump = "\n".join(conn.iterdump())
                assert "synthetic private input" not in dump and "synthetic result" not in dump
            retry = await client.post(
                SEND, headers=headers(sid), json={"content": "synthetic private input"}
            )
            assert (
                retry.status == 409
                and fixture.call_count == 1
                and len(storage.load_sessions()[0].messages) == 2
            )
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["append", "unknown", "orphan"])
def test_actual_http_ordinary_ask_failures_leave_no_success_or_replay(
    monkeypatch, tmp_path, failure
):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, fixture, storage, runs, sid = await start(
            tmp_path, SyntheticDeepSeekReply(500, b"") if failure == "unknown" else None
        )
        try:
            if failure == "append":
                with sqlite3.connect(tmp_path / "ui.db") as conn:
                    conn.execute(
                        "CREATE TRIGGER fail_synthetic_answer BEFORE INSERT ON chat_messages "
                        "WHEN NEW.role='assistant' "
                        "BEGIN SELECT RAISE(ABORT,'synthetic write failure'); END"
                    )
            if failure == "orphan":
                with sqlite3.connect(runs.path) as conn:
                    conn.execute(
                        "CREATE TRIGGER fail_synthetic_admission BEFORE INSERT "
                        "ON run_ordinary_ask_qualifications "
                        "BEGIN SELECT RAISE(ABORT,'synthetic write failure'); END"
                    )
            response = await client.post(
                SEND, headers=headers(sid), json={"content": "synthetic input"}
            )
            assert response.status >= 400, await response.json()
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user"]
            if failure == "orphan":
                assert fixture.call_count == 0
                with sqlite3.connect(runs.path) as conn:
                    assert conn.execute("SELECT count(*) FROM task_runs").fetchone() == (0,)
                    conn.execute("DROP TRIGGER fail_synthetic_admission")
            else:
                state = only_run(runs, sid)
                assert state.state is RunState.RECOVERY_REQUIRED
                with sqlite3.connect(runs.path) as conn:
                    assert conn.execute(
                        "SELECT count(*) FROM run_ordinary_ask_publications"
                    ).fetchone() == (0,)
                if failure == "unknown":
                    assert (
                        runs.run_provider_budget_status(state.scope, state.task_run_id)["status"]
                        == "unconfirmed"
                    )
                assert fixture.call_count == 1
            retry = await client.post(
                SEND, headers=headers(sid), json={"content": "synthetic input"}
            )
            assert retry.status >= 400 and fixture.call_count == (0 if failure == "orphan" else 1)
            assert len(storage.load_sessions()[0].messages) == 1
        finally:
            await client.close()

    asyncio.run(run())


def test_actual_http_stop_owns_generation_and_no_host_stop_or_assistant(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    async def run():
        release = Event()
        client, fixture, storage, runs, sid = await start(tmp_path, release=release)
        try:
            send = asyncio.create_task(
                client.post(SEND, headers=headers(sid), json={"content": "synthetic input"})
            )
            assert await asyncio.to_thread(fixture.entered.wait, 3)
            registry = client.app["chat_cancellation_registry"]
            generation = registry.snapshot_now(sid)
            assert generation and generation["cancelling"] is False
            cancellation = asyncio.create_task(
                client.post(
                    CANCEL,
                    headers=headers(sid),
                    json={"expected_stream_id": generation["stream_id"]},
                )
            )
            for _ in range(100):
                active = registry.snapshot_now(sid)
                if active and active["cancelling"]:
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("STOP token not committed")
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute("SELECT count(*) FROM run_stop_requests").fetchone() == (1,)
            release.set()
            result = await send
            assert result.status >= 400, await result.json()
            cancelled = await cancellation
            assert cancelled.status == 200, await cancelled.json()
            assert (await cancelled.json())["run_stop"]["attempted"] is False
            state = only_run(runs, sid)
            assert state.state is RunState.RECOVERY_REQUIRED
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user"]
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute("SELECT count(*) FROM run_stop_requests").fetchone() == (1,)
                assert conn.execute(
                    "SELECT count(*) FROM run_ordinary_ask_publications"
                ).fetchone() == (0,)
        finally:
            release.set()
            await client.close()

    asyncio.run(run())


def test_actual_http_refuses_foreign_commands_attachments_nonask_and_no_fake_selector(
    monkeypatch, tmp_path
):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, fixture, storage, runs, sid = await start(tmp_path)
        try:
            for payload in (
                {"content": "/command"},
                {"content": "text", "attachments": [{}]},
                {"content": "text", "force_canvas": True},
                {"content": "text", "web_search": True},
                {"content": "text", "model": "fake"},
            ):
                assert (await client.post(SEND, headers=headers(sid), json=payload)).status >= 400
            foreign = await client.post(
                SEND,
                headers={**headers(sid), "Cf-Access-Jwt-Assertion": "member"},
                json={"content": "foreign"},
            )
            assert foreign.status == 404
            hub = client.app["ui_hub"]
            await hub.set_session_workflow(sid, mode="auto")
            assert (
                await client.post(SEND, headers=headers(sid), json={"content": "auto"})
            ).status >= 400
            assert fixture.call_count == 0 and storage.load_sessions()[0].messages == []
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute("SELECT count(*) FROM task_runs").fetchone() == (0,)
        finally:
            await client.close()

    asyncio.run(run())


def test_direct_durable_stop_serializes_after_ui_cas_and_before_acceptance(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, fixture, storage, runs, sid = await start(tmp_path)
        append_entered, append_release, stop_entered, stop_done = Event(), Event(), Event(), Event()
        original_save = storage.save_session_hot_delta
        original_capture = storage.capture_ordinary_original

        def gated_save(session, delta, *args, **kwargs):
            if any(m.get("role") == "assistant" for m in delta.accepted_messages):
                append_entered.set()
                if not append_release.wait(3):
                    raise RuntimeError("synthetic append wait")
            return original_save(session, delta, *args, **kwargs)

        def gated_capture(session_id, principal, message_id, **kwargs):
            result = original_capture(session_id, principal, message_id, **kwargs)
            if result[0].role == "assistant" and not stop_done.wait(3):
                raise RuntimeError("synthetic STOP wait")
            return result

        monkeypatch.setattr(storage, "save_session_hot_delta", gated_save)
        monkeypatch.setattr(storage, "capture_ordinary_original", gated_capture)
        try:
            send = asyncio.create_task(
                client.post(SEND, headers=headers(sid), json={"content": "synthetic input"})
            )
            assert await asyncio.to_thread(append_entered.wait, 3)
            current = only_run(runs, sid)
            assert current.state is RunState.RESULT_SUBMITTED

            def direct_stop():
                stop_entered.set()
                runs.request_run_stop(OWNER, current.task_run_id)
                stop_done.set()

            stop_task = asyncio.create_task(asyncio.to_thread(direct_stop))
            assert await asyncio.to_thread(stop_entered.wait, 3)
            await asyncio.sleep(0.05)
            assert not stop_done.is_set()  # Run write fence spans exact UI append.
            append_release.set()
            await stop_task
            response = await send
            assert response.status >= 400, await response.json()
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user", "assistant"]
            assert only_run(runs, sid).state is RunState.RECOVERY_REQUIRED
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute(
                    "SELECT count(*) FROM run_ordinary_ask_publications"
                ).fetchone() == (0,)
            retry = await client.post(
                SEND, headers=headers(sid), json={"content": "synthetic input"}
            )
            assert retry.status >= 400 and fixture.call_count == 1
        finally:
            append_release.set()
            stop_done.set()
            await client.close()

    asyncio.run(run())


def test_direct_durable_stop_before_claim_never_publishes_answer(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    async def run():
        release = Event()
        client, fixture, storage, runs, sid = await start(tmp_path, release=release)
        try:
            send = asyncio.create_task(
                client.post(SEND, headers=headers(sid), json={"content": "synthetic input"})
            )
            assert await asyncio.to_thread(fixture.entered.wait, 3)
            state = only_run(runs, sid)
            await asyncio.to_thread(runs.request_run_stop, OWNER, state.task_run_id)
            release.set()
            response = await send
            assert response.status >= 400, await response.json()
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user"]
            assert only_run(runs, sid).state is RunState.RECOVERY_REQUIRED
        finally:
            release.set()
            await client.close()

    asyncio.run(run())


def test_actual_http_split_acceptance_failure_keeps_historical_original_without_success(
    monkeypatch, tmp_path
):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, fixture, storage, runs, sid = await start(tmp_path)
        try:
            with sqlite3.connect(runs.path) as conn:
                conn.execute(
                    "CREATE TRIGGER fail_synthetic_acceptance BEFORE INSERT "
                    "ON run_ordinary_ask_publications "
                    "BEGIN SELECT RAISE(ABORT,'synthetic split'); END"
                )
            response = await client.post(
                SEND, headers=headers(sid), json={"content": "synthetic input"}
            )
            assert response.status >= 400, await response.json()
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user", "assistant"]
            assert only_run(runs, sid).state is RunState.RECOVERY_REQUIRED
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute(
                    "SELECT count(*) FROM run_ordinary_ask_publications"
                ).fetchone() == (0,)
                conn.execute("DROP TRIGGER fail_synthetic_acceptance")
            retry = await client.post(
                SEND, headers=headers(sid), json={"content": "synthetic input"}
            )
            assert (
                retry.status >= 400
                and fixture.call_count == 1
                and len(storage.load_sessions()[0].messages) == 2
            )
        finally:
            await client.close()

    asyncio.run(run())


def test_mixed_legacy_writer_does_not_need_event_loop_to_release_publication_fence(
    monkeypatch, tmp_path
):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, fixture, storage, runs, sid = await start(tmp_path)
        append_entered, append_release, write_finished = Event(), Event(), Event()
        original_save = storage.save_session_hot_delta

        def gated_save(session, delta, *args, **kwargs):
            if any(m.get("role") == "assistant" for m in delta.accepted_messages):
                append_entered.set()
                if not append_release.wait(3):
                    raise RuntimeError("synthetic append wait")
                result = original_save(session, delta, *args, **kwargs)
                write_finished.set()
                return result
            return original_save(session, delta, *args, **kwargs)

        monkeypatch.setattr(storage, "save_session_hot_delta", gated_save)
        try:
            send = asyncio.create_task(
                client.post(SEND, headers=headers(sid), json={"content": "synthetic input"})
            )
            assert await asyncio.to_thread(append_entered.wait, 3)
            # A different ordinary legacy writer executes synchronously on
            # this event loop while the publication fence is active. Only
            # a thread (not an event-loop task) allows the UI CAS to finish.
            timer = Timer(0.1, append_release.set)
            timer.start()
            try:
                started = monotonic()
                legacy = runs.admit(
                    RunScope(OWNER, "other-ordinary-session"),
                    request_key="other-legacy-attempt",
                    goal="independent synthetic input",
                    mode="ask",
                    request_fingerprint="e" * 64,
                    require_new=True,
                )
                assert monotonic() - started < 3.0
                assert write_finished.is_set()
                assert legacy.state is RunState.ADMITTED
            finally:
                timer.join()
            response = await send
            assert response.status == 200, await response.json()
            assert fixture.call_count == 1
        finally:
            append_release.set()
            await client.close()

    asyncio.run(run())


def test_publication_ui_sqlite_contention_refuses_without_long_run_fence(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, fixture, storage, runs, sid = await start(tmp_path)
        append_entered, append_release = Event(), Event()
        original_save = storage.save_session_hot_delta

        def gated_save(session, delta, *args, **kwargs):
            if any(m.get("role") == "assistant" for m in delta.accepted_messages):
                append_entered.set()
                if not append_release.wait(3):
                    raise RuntimeError("synthetic append wait")
            return original_save(session, delta, *args, **kwargs)

        monkeypatch.setattr(storage, "save_session_hot_delta", gated_save)
        try:
            send = asyncio.create_task(
                client.post(SEND, headers=headers(sid), json={"content": "synthetic input"})
            )
            assert await asyncio.to_thread(append_entered.wait, 3)
            # A truly independent UI SQLite writer holds the database lock,
            # while the assistant worker already owns the Run write fence.
            with sqlite3.connect(tmp_path / "ui.db") as conn:
                conn.execute("BEGIN IMMEDIATE")
                append_release.set()
                response = await asyncio.wait_for(send, timeout=3.0)
                assert response.status >= 400, await response.json()
                # Run fence must be independently released despite the
                # persistent UI lock; a new legacy Run can be admitted.
                legacy = runs.admit(
                    RunScope(OWNER, "other-ordinary-session"),
                    request_key="other-legacy-attempt",
                    goal="independent synthetic input",
                    mode="ask",
                    request_fingerprint="e" * 64,
                    require_new=True,
                )
                assert legacy.state is RunState.ADMITTED
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user"]
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute(
                    "SELECT count(*) FROM run_ordinary_ask_publications"
                ).fetchone() == (0,)
            assert fixture.call_count == 1
        finally:
            append_release.set()
            await client.close()

    asyncio.run(run())
