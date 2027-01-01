"""Actual chat/send and STOP with a private official one-use mocked wire."""

import asyncio
import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Event
from uuid import uuid4

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.task_run_storage import TaskRunStore
from llm.official_deepseek_text import (
    OfficialDeepSeekRoute,
    RawOfficialReply,
    prepare_official_deepseek_text,
)
from server.http.app import create_app
from server.http.common.idempotency import durable_ui_request_key
from server.http.common.request_identity import VerifiedAccessClaims
from server.http.handlers.ordinary_ask_diagnostic import (
    OFFICIAL_ORDINARY_ASK_GATE,
    OfficialOrdinaryAskGate,
    VerifiedOfficialFunding,
)
from server.ui_session_storage import SQLiteUISessionStorage
from shared.models import LLMMessage
from shared.ordinary_ask import OFFICIAL_ASK, OfficialAskGrant
from shared.task_run import RunScope, RunState, sha256_hex
from tests.test_cloudflare_access import StubAccessVerifier
from tests.test_official_deepseek_text import _response
from tests.ui_api.test_memory_management import _isolate
from tests.ui_api.test_ordinary_ask_diagnostic import (
    CANCEL,
    OWNER,
    SEND,
    headers,
    only_run,
)

CONTENT = "synthetic private official input"
KEY = "mock-credential-for-isolated-test-only"
ATTEMPT = "official-test-attempt"


async def start(
    tmp_path,
    *,
    sid=None,
    grant=None,
    key=ATTEMPT,
    funding=None,
    account_key=KEY,
    response=None,
    entered=None,
    release=None,
    wire_error=False,
    credential_entered=None,
    credential_release=None,
):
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
            {"owner": VerifiedAccessClaims(email="owner@example.com")}
        ),
    )
    hub = app["ui_hub"]
    if sid is None:
        sid = await hub.create_session(OWNER)
    route = OfficialDeepSeekRoute(64, 4096)
    prepared = prepare_official_deepseek_text(route, (LLMMessage(role="user", content=CONTENT),))
    grant = grant or OfficialAskGrant(
        str(uuid4()),
        RunScope(OWNER, sid),
        durable_ui_request_key("ui.chat.send", sid, key),
        prepared.request_digest,
        route.route_digest,
        (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        "f" * 64,
    )
    facts = VerifiedOfficialFunding(
        grant.binding_digest,
        grant.funding_evidence_digest,
        sha256_hex(KEY),
        grant.expires_at,
        True,
        True,
        True,
        True,
    )
    calls = {"funding": [], "credentials": [], "wire": []}

    def verify(g):
        calls["funding"].append(g.binding_digest)
        return funding(facts, len(calls["funding"])) if funding else facts

    def credential():
        # No credential access until exactly one durable REQUESTS reservation.
        with sqlite3.connect(runs.path) as conn:
            assert conn.execute(
                "SELECT b.unit,b.amount_cap,a.state,a.reserved_amount FROM run_provider_budgets b "
                "JOIN run_provider_attempts a USING(task_run_id) WHERE a.state='pending'"
            ).fetchall() == [("requests", 1, "pending", 1)]
        calls["credentials"].append(True)
        if credential_entered is not None:
            credential_entered.set()
        if credential_release is not None and not credential_release.wait(3):
            raise TimeoutError("synthetic credential wait")
        return account_key

    async def transport(body, *, api_key, deadline_monotonic, deadline_at, cancelled):
        assert api_key == KEY
        assert body == prepared.body
        assert not cancelled()
        calls["wire"].append(body)
        if entered is not None:
            entered.set()
        if release is not None:
            await release.wait()
        if wire_error:
            raise TimeoutError("synthetic transport uncertainty")
        return RawOfficialReply(200, response if response is not None else _response())

    app[OFFICIAL_ORDINARY_ASK_GATE] = OfficialOrdinaryAskGate(
        grant, route, verify, credential, transport
    )

    class NoHostStop:
        async def stop(self, **kwargs):
            raise AssertionError("Official ordinary Ask is not a host execution")

    app["run_stop_caller"] = NoHostStop()
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, grant, storage, runs, sid, calls


def send(client, sid, key=ATTEMPT):
    return client.post(SEND, headers=headers(sid, key), json={"content": CONTENT})


def test_actual_official_handler_accepts_only_one_wire_and_persists_exact_usage(
    monkeypatch, tmp_path
):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, grant, storage, runs, sid, calls = await start(tmp_path)
        try:
            response = await send(client, sid)
            body = await response.json()
            assert response.status == 200, body
            assert body["official_diagnostic"] is True
            assert "synthetic_diagnostic" not in body
            assert body["selected_model"] is None
            assert len(calls["credentials"]) == len(calls["wire"]) == 1
            assert len(calls["funding"]) >= 3
            messages = storage.load_sessions()[0].messages
            assert [(m["role"], m["content"]) for m in messages] == [
                ("user", CONTENT),
                ("assistant", "answer"),
            ]
            row = only_run(runs, sid)
            assert row.state is RunState.COMPLETED
            assert (
                runs.ordinary_ask_qualification(row.scope, row.task_run_id).qualification_kind
                == OFFICIAL_ASK
            )
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute(
                    "SELECT prompt_tokens,completion_tokens,total_tokens "
                    "FROM run_ordinary_ask_usage"
                ).fetchone() == (2000, 2, 2002)
                assert conn.execute(
                    "SELECT unit,amount_cap,max_attempts FROM run_provider_budgets"
                ).fetchone() == ("requests", 1, 1)
                assert conn.execute(
                    "SELECT reserved_amount,charged_amount,state FROM run_provider_attempts"
                ).fetchone() == (1, 1, "observed")
                claim = json.loads(
                    conn.execute("SELECT payload FROM run_ordinary_ask_claims").fetchone()[0]
                )
                assert claim["kind"] == "official_ordinary_ask_digest"
                assert claim["output_digest"] == sha256_hex("answer")
                assert CONTENT not in "\n".join(conn.iterdump())
                assert KEY not in "\n".join(conn.iterdump())
            again = await send(client, sid)
            assert again.status >= 400 and len(calls["wire"]) == 1
        finally:
            await client.close()
        # Real app restart with the same stable grant cannot send anew.
        client, _, _, _, _, calls = await start(tmp_path, sid=sid, grant=grant)
        try:
            assert (await send(client, sid)).status >= 400
            assert (await send(client, sid, "other-attempt")).status >= 400
            assert not calls["wire"] and not calls["credentials"]
        finally:
            await client.close()
        altered = replace(
            grant, request_key=durable_ui_request_key("ui.chat.send", sid, "altered-attempt")
        )
        client, _, _, _, _, calls = await start(tmp_path, sid=sid, grant=altered)
        try:
            assert (await send(client, sid, "altered-attempt")).status >= 400
            assert not calls["wire"] and not calls["credentials"]
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "kind",
    [
        "absent",
        "topup",
        "spillover",
        "unapproved",
        "wrong_evidence",
        "revoked",
        "revoked_after_key",
    ],
)
def test_official_funding_refusal_is_no_wire_and_no_credential(monkeypatch, tmp_path, kind):
    _isolate(monkeypatch, tmp_path)

    def verify(facts, count):
        match kind:
            case "absent":
                return None
            case "topup":
                return replace(facts, no_auto_topup=False)
            case "spillover":
                return replace(facts, no_credit_spillover=False)
            case "unapproved":
                return replace(facts, owner_approved_one_request=False)
            case "wrong_evidence":
                return replace(facts, funding_evidence_digest="e" * 64)
            case "revoked":
                return facts if count == 1 else None
            case "revoked_after_key":
                return facts if count <= 2 else None
        raise AssertionError(kind)

    async def run():
        client, _, storage, runs, sid, calls = await start(tmp_path, funding=verify)
        try:
            response = await send(client, sid)
            assert response.status >= 400, await response.json()
            assert not calls["wire"]
            assert len(calls["credentials"]) == (1 if kind == "revoked_after_key" else 0)
            messages = storage.load_sessions()[0].messages
            if kind in {"revoked", "revoked_after_key"}:
                assert [m["role"] for m in messages] == ["user"]
                assert only_run(runs, sid).state is RunState.RECOVERY_REQUIRED
                with sqlite3.connect(runs.path) as conn:
                    assert conn.execute("SELECT state FROM run_provider_attempts").fetchone() == (
                        "refused",
                    )
            else:
                assert not messages
                with sqlite3.connect(runs.path) as conn:
                    assert conn.execute("SELECT COUNT(*) FROM task_runs").fetchone() == (0,)
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["wrong_credential", "unknown", "unqualified"])
def test_official_failed_wire_keeps_no_accepted_text_or_replay(monkeypatch, tmp_path, kind):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, _, storage, runs, sid, calls = await start(
            tmp_path,
            account_key="mock-wrong-account" if kind == "wrong_credential" else KEY,
            wire_error=kind == "unknown",
            response=_response(choices=[]) if kind == "unqualified" else None,
        )
        try:
            response = await send(client, sid)
            assert response.status >= 400, await response.json()
            assert len(calls["credentials"]) == 1
            assert len(calls["wire"]) == (0 if kind == "wrong_credential" else 1)
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user"]
            assert only_run(runs, sid).state is RunState.RECOVERY_REQUIRED
            with sqlite3.connect(runs.path) as conn:
                expected_state = {
                    "wrong_credential": "refused",
                    "unknown": "pending",
                    "unqualified": "observed",
                }[kind]
                assert conn.execute("SELECT state FROM run_provider_attempts").fetchone() == (
                    expected_state,
                )
                assert conn.execute(
                    "SELECT COUNT(*) FROM run_ordinary_ask_publications"
                ).fetchone() == (0,)
                assert conn.execute("SELECT COUNT(*) FROM run_ordinary_ask_usage").fetchone() == (
                    1 if kind == "unqualified" else 0,
                )
            assert (await send(client, sid)).status >= 400
            assert len(calls["wire"]) == (0 if kind == "wrong_credential" else 1)
        finally:
            await client.close()

    asyncio.run(run())


def test_official_stop_during_mock_wire_settles_usage_without_answer(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        client, _, storage, runs, sid, calls = await start(
            tmp_path, entered=entered, release=release
        )
        try:
            task = asyncio.create_task(send(client, sid))
            await asyncio.wait_for(entered.wait(), timeout=3)
            registry = client.app["chat_cancellation_registry"]
            generation = registry.snapshot_now(sid)
            assert generation is not None
            stopping = asyncio.create_task(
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
            assert runs.run_stop_requested(OWNER, only_run(runs, sid).task_run_id)
            release.set()
            result = await task
            stop = await stopping
            assert stop.status == 200, await stop.json()
            assert (await stop.json())["run_stop"]["attempted"] is False
            assert result.status >= 400, await result.json()
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user"]
            assert only_run(runs, sid).state is RunState.RECOVERY_REQUIRED
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute(
                    "SELECT state,charged_amount FROM run_provider_attempts"
                ).fetchone() == ("observed", 1)
                assert conn.execute("SELECT COUNT(*) FROM run_ordinary_ask_usage").fetchone() == (
                    1,
                )
                assert conn.execute("SELECT COUNT(*) FROM run_ordinary_ask_claims").fetchone() == (
                    0,
                )
            assert len(calls["wire"]) == 1
        finally:
            release.set()
            await client.close()

    asyncio.run(run())


def test_official_source_change_while_credential_waits_never_dispatches(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    async def run():
        entered, release = Event(), Event()
        client, _, storage, runs, sid, calls = await start(
            tmp_path, credential_entered=entered, credential_release=release
        )
        try:
            task = asyncio.create_task(send(client, sid))
            assert await asyncio.to_thread(entered.wait, 3)
            # If credential retrieval were on the event loop or under the
            # Hub lock, this cannot complete before the credential release.
            await asyncio.wait_for(client.app["ui_hub"].set_session_workflow(sid, mode="auto"), 2)
            release.set()
            result = await task
            assert result.status >= 400, await result.json()
            assert len(calls["credentials"]) == 1 and not calls["wire"]
            assert [m["role"] for m in storage.load_sessions()[0].messages] == ["user"]
            assert only_run(runs, sid).state is RunState.RECOVERY_REQUIRED
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute("SELECT state FROM run_provider_attempts").fetchone() == (
                    "refused",
                )
        finally:
            release.set()
            await client.close()

    asyncio.run(run())


def test_official_scoped_request_rejects_unsupported_or_altered_body_before_reservation(
    monkeypatch, tmp_path
):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, _, storage, runs, sid, calls = await start(tmp_path)
        try:
            for payload in (
                {"content": "/not-an-ordinary-message"},
                {"content": CONTENT, "attachments": [{}]},
                {"content": CONTENT, "force_canvas": True},
                {"content": CONTENT, "web_search": True},
                {"content": CONTENT, "model": "unqualified"},
                {"content": "not the approved text"},
            ):
                assert (
                    await client.post(SEND, headers=headers(sid, ATTEMPT), json=payload)
                ).status >= 400
            await client.app["ui_hub"].set_session_model(sid, "deepseek", "deepseek-v4-flash")
            assert (await send(client, sid)).status >= 400
            assert not calls["credentials"] and not calls["wire"]
            assert not storage.load_sessions()[0].messages
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute("SELECT COUNT(*) FROM task_runs").fetchone() == (0,)
        finally:
            await client.close()

    asyncio.run(run())


def test_official_model_change_before_locked_capture_refuses_without_original(
    monkeypatch, tmp_path
):
    _isolate(monkeypatch, tmp_path)

    async def run():
        client, _, storage, runs, sid, calls = await start(tmp_path)
        hub = client.app["ui_hub"]
        original = hub.capture_ordinary_text_turn

        async def change_model(**kwargs):
            await hub.set_session_model(sid, "other", "other-model")
            return await original(**kwargs)

        monkeypatch.setattr(hub, "capture_ordinary_text_turn", change_model)
        try:
            assert (await send(client, sid)).status >= 400
            assert not calls["wire"] and not calls["credentials"]
            assert not storage.load_sessions()[0].messages
            with sqlite3.connect(runs.path) as conn:
                assert conn.execute("SELECT COUNT(*) FROM task_runs").fetchone() == (0,)
        finally:
            await client.close()

    asyncio.run(run())
