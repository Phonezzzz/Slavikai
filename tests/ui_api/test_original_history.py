"""Authenticated bounded read of durable originals, independent of hot history."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.app import create_app
from server.http.common.request_identity import VerifiedAccessClaims
from server.ui_hub import UIHub
from server.ui_session_storage import SQLiteUISessionStorage
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent

OWNER = {"Cf-Access-Jwt-Assertion": "owner"}
MEMBER = {"Cf-Access-Jwt-Assertion": "member"}


async def start(store: SQLiteUISessionStorage, *, effects_disabled: bool = False) -> TestClient:
    app = create_app(
        agent=DummyAgent(),
        ui_storage=store,
        effects_disabled=effects_disabled,
        auth_config=HttpAuthConfig(
            api_token="synthetic-key",
            browser_auth_mode="cloudflare",
            cloudflare_access_issuer="https://example.cloudflareaccess.com",
            cloudflare_access_aud="test",
            owner_email="owner@example.com",
        ),
        cloudflare_access_verifier=StubAccessVerifier(
            {who: VerifiedAccessClaims(email=who + "@example.com") for who in ("owner", "member")}
        ),
    )
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def test_original_pages_survive_500_hot_limit_restart_and_are_scoped(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "source.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store)
        owner = principal_id_for_email("owner@example.com")
        sid = await hub.create_session(owner)
        sibling = await hub.create_session(owner)
        member_sid = await hub.create_session(principal_id_for_email("member@example.com"))
        for i in range(505):
            await hub.append_message(
                sid, hub.create_message(role="user", content=str(i), message_id=f"m{i}")
            )
        await hub.append_message(
            sid, hub.create_message(role="user", content="work", message_id="w"), lane="workspace"
        )
        reopened_store = SQLiteUISessionStorage(path)
        client = await start(reopened_store)
        try:
            url = f"/ui/api/sessions/{sid}/history/originals"
            before = reopened_store.load_sessions()
            revision = reopened_store.get_transcript_revision(sid, owner)
            hot = await client.get(f"/ui/api/sessions/{sid}/history", headers=OWNER)
            assert hot.status == 200
            assert len((await hot.json())["messages"]) == 499
            first = await client.get(url, headers=OWNER)
            assert first.status == 200
            page = await first.json()
            assert len(page["messages"]) == 50
            cursor = first_cursor = page["next_cursor"]
            collected = [m["message_id"] for m in page["messages"]]
            while cursor is not None:
                response = await client.get(url, headers=OWNER, params={"cursor": cursor})
                assert response.status == 200
                page = await response.json()
                collected.extend(m["message_id"] for m in page["messages"])
                cursor = page["next_cursor"]
            assert collected == [f"m{i}" for i in range(505)]
            workspace = await client.get(url, headers=OWNER, params={"lane": "workspace"})
            assert workspace.status == 200
            assert [m["message_id"] for m in (await workspace.json())["messages"]] == ["w"]
            assert not (await workspace.json())["next_cursor"]
            assert reopened_store.load_sessions() == before
            assert reopened_store.get_transcript_revision(sid, owner) == revision

            no_auth = await client.get(url)
            assert no_auth.status == 401
            foreign = await client.get(url, headers=MEMBER, params={"cursor": first_cursor})
            missing = await client.get(
                "/ui/api/sessions/missing/history/originals",
                headers=MEMBER,
                params={"cursor": first_cursor},
            )
            assert foreign.status == missing.status == 404
            assert await foreign.json() == await missing.json()
            foreign_owner = await client.get(
                f"/ui/api/sessions/{member_sid}/history/originals", headers=OWNER
            )
            assert foreign_owner.status == 404
            wrong_scope = await client.get(
                f"/ui/api/sessions/{sibling}/history/originals",
                headers=OWNER,
                params={"cursor": first_cursor},
            )
            assert wrong_scope.status == 400
            wrong_lane = await client.get(
                url, headers=OWNER, params={"cursor": first_cursor, "lane": "workspace"}
            )
            assert wrong_lane.status == 400
            token_parts = first_cursor.split(".")
            tampered = ".".join([*token_parts[:-2], "999", token_parts[-1]])
            overflow = ".".join([*token_parts[:-2], "9223372036854775808", token_parts[-1]])
            for params in [
                {"limit": "101"},
                {"limit": "01"},
                {"cursor": "x" * 241},
                {"cursor": tampered},
                {"cursor": overflow},
                [("cursor", first_cursor), ("cursor", first_cursor)],
            ]:
                bad = await client.get(url, headers=OWNER, params=params)
                assert bad.status == 400
            live = client.app["ui_hub"]
            await live.append_message(
                sid, live.create_message(role="user", content="next", message_id="new")
            )
            stale = await client.get(url, headers=OWNER, params={"cursor": first_cursor})
            assert stale.status == 409
            assert (await stale.json())["error"]["code"] == "history_cursor_stale"
            assert "messages" not in await stale.json()
            # Same ID, same owner, explicitly replaced incarnation.
            own = next(item for item in reopened_store.load_sessions() if item.session_id == sid)
            await live.import_sessions([own], principal_id=owner, mode="merge")
            replaced = await client.get(url, headers=OWNER, params={"cursor": first_cursor})
            assert replaced.status == 409
            assert (await replaced.json())["error"]["code"] == "session_replaced"
        finally:
            await client.close()

    asyncio.run(run())


def test_page_raw_byte_budget_oversize_refusal_and_restart(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace

    from server.ui_session_storage import MAX_ORIGINAL_HISTORY_PAGE_BYTES

    async def run() -> None:
        path = tmp_path / "bytes.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store)
        owner = principal_id_for_email("owner@example.com")
        sid = await hub.create_session(owner)
        giant_sid = await hub.create_session(owner)
        sessions = {item.session_id: item for item in store.load_sessions()}
        for i in range(10):
            # Real production cap, not a lowered test constant.
            message = hub.create_message(role="user", content="x" * 1_000_000, message_id=f"b{i}")
            sessions[sid].messages.append(message)
        store.save_session(sessions[sid])
        giant = hub.create_message(role="user", content="x", message_id="giant")
        giant["content"] = "x" * (MAX_ORIGINAL_HISTORY_PAGE_BYTES + 1)
        store.save_session(replace(sessions[giant_sid], messages=[giant]))
        client = await start(store)
        try:
            url = f"/ui/api/sessions/{sid}/history/originals"
            first = await client.get(url, headers=OWNER, params={"limit": "100"})
            assert first.status == 200
            assert first.headers.get("Cache-Control") == "no-store"
            payload = await first.json()
            assert len(payload["messages"]) == 8
            token = payload["next_cursor"]
            assert token
            assert all("seq" not in message for message in payload["messages"])
            tail = await client.get(url, headers=OWNER, params={"cursor": token, "limit": "100"})
            assert tail.status == 200
            tail_payload = await tail.json()
            assert [m["message_id"] for m in tail_payload["messages"]] == ["b8", "b9"]
            assert tail_payload["next_cursor"] is None
            before = store.get_transcript_revision(giant_sid, owner)

            def unexpected_decode(*args):
                raise AssertionError("Oversized original must not be decoded")

            with monkeypatch.context() as patch:
                patch.setattr(store, "_decode_message_row", unexpected_decode)
                refused = await client.get(
                    f"/ui/api/sessions/{giant_sid}/history/originals", headers=OWNER
                )
                assert refused.status == 413
                assert (await refused.json())["error"]["code"] == "history_original_too_large"
            assert store.get_transcript_revision(giant_sid, owner) == before
            assert (
                len(
                    next(
                        item for item in store.load_sessions() if item.session_id == giant_sid
                    ).messages[0]["content"]
                )
                == MAX_ORIGINAL_HISTORY_PAGE_BYTES + 1
            )
        finally:
            await client.close()
        from server.http.common import history_cursor

        monkeypatch.setattr(history_cursor, "_SIGNING_KEY", b"new-synthetic-process-key")
        restarted = await start(SQLiteUISessionStorage(path))
        try:
            stale = await restarted.get(url, headers=OWNER, params={"cursor": token})
            assert stale.status == 409
            assert (await stale.json())["error"]["code"] == "session_replaced"
        finally:
            await restarted.close()

    asyncio.run(run())


def test_original_history_read_in_effects_disabled_boot(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "readonly.db")
        hub = UIHub(storage=store, max_messages_per_session=1)
        owner = principal_id_for_email("owner@example.com")
        sid = await hub.create_session(owner)
        for i in range(2):
            await hub.append_message(
                sid, hub.create_message(role="user", content=str(i), message_id=f"r{i}")
            )
        before = store.load_sessions()
        revision = store.get_transcript_revision(sid, owner)
        client = await start(store, effects_disabled=True)
        try:
            url = f"/ui/api/sessions/{sid}/history/originals"
            response = await client.get(url, headers=OWNER)
            assert response.status == 200
            assert [m["message_id"] for m in (await response.json())["messages"]] == ["r0", "r1"]
            assert (await client.get(url)).status == 401
            assert (await client.get(url, headers=MEMBER)).status == 404
        finally:
            await client.close()
        assert store.load_sessions() == before
        assert store.get_transcript_revision(sid, owner) == revision

    asyncio.run(run())


@pytest.mark.parametrize(
    ("legacy_value", "readback"),
    [
        ("00000000000040008000000000000000", "4.0008e+19"),
        ("deadbeefdead4eef8eadbeefdeadbeef", "deadbeefdead4eef8eadbeefdeadbeef"),
    ],
)
def test_legacy_affinity_revision_cursor_round_trip_and_erase(
    tmp_path: Path, legacy_value: str, readback: str
) -> None:
    import sqlite3

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "legacy-revisions.db")
        hub = UIHub(storage=store)
        owner = principal_id_for_email("owner@example.com")
        sid = await hub.create_session(owner)
        for mid, role in (("old", "user"), ("question", "user"), ("answer", "assistant")):
            await hub.append_message(
                sid, hub.create_message(role=role, content=mid, message_id=mid)
            )
        # Simulate actual legacy TEXT/REAL readback through SQLite's affinity.
        with sqlite3.connect(store._db_path) as conn:
            conn.execute(
                "UPDATE ui_storage_meta SET value=? WHERE key LIKE 'transcript_revision:%'",
                (legacy_value,),
            )
        assert store.get_transcript_revision(sid, owner) == readback
        client = await start(store)
        try:
            url = f"/ui/api/sessions/{sid}/history/originals"
            first = await client.get(url, headers=OWNER, params={"limit": "1"})
            assert first.status == 200
            token = (await first.json())["next_cursor"]
            assert token is not None
            page = await client.get(url, headers=OWNER, params={"cursor": token, "limit": "1"})
            assert page.status == 200
            assert [m["message_id"] for m in (await page.json())["messages"]] == ["question"]
            live = client.app["ui_hub"]
            await live.delete_last_message_pair(
                sid, principal_id=owner, expected_assistant_message_id="answer"
            )
            stale = await client.get(url, headers=OWNER, params={"cursor": token})
            assert stale.status == 409
            assert (await stale.json())["error"]["code"] == "history_cursor_stale"
            first = await client.get(url, headers=OWNER)
            assert first.status == 200
            assert [m["message_id"] for m in (await first.json())["messages"]] == ["old"]
        finally:
            await client.close()

    asyncio.run(run())


def test_cursor_codec_round_trips_exact_prefixed_storage_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uuid

    from server.http.common.history_cursor import (
        HistoryCursor,
        decode_history_cursor,
        encode_history_cursor,
    )

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "exact-prefixed.db")
        hub = UIHub(storage=store)
        owner = principal_id_for_email("owner@example.com")
        sid = await hub.create_session(owner)
        saved = store.load_sessions()[0]
        with monkeypatch.context() as patch:
            patch.setattr(
                "server.ui_session_storage.uuid.uuid4",
                lambda: uuid.UUID("00000000000040008000000000000000"),
            )
            store.save_session(saved)
        revision = store.get_transcript_revision(sid, owner)
        assert revision == "rev:00000000000040008000000000000000"
        incarnation = await hub.capture_owned_session_incarnation(sid, owner)
        assert incarnation is not None
        original = HistoryCursor(incarnation, revision, 2**63 - 1)
        token = encode_history_cursor(
            principal_id=owner, session_id=sid, lane="workspace", cursor=original
        )
        assert len(token) <= 240
        assert (
            decode_history_cursor(
                token,
                principal_id=owner,
                session_id=sid,
                lane="workspace",
                expected_incarnation=incarnation,
            )
            == original
        )
        # The encoded revision has one canonical lowercase representation, and
        # integrity checks cover it just as they cover scope/lane/sequence.
        segments = token.split(".")
        assert segments[3] == revision.encode("ascii").hex()
        segments[3] = segments[3].upper()
        for bad in (".".join(segments), token[:-1] + ("0" if token[-1] != "0" else "1")):
            with pytest.raises(ValueError):
                decode_history_cursor(
                    bad,
                    principal_id=owner,
                    session_id=sid,
                    lane="workspace",
                    expected_incarnation=incarnation,
                )
        with pytest.raises(ValueError):
            decode_history_cursor(
                token,
                principal_id=principal_id_for_email("member@example.com"),
                session_id=sid,
                lane="workspace",
                expected_incarnation=incarnation,
            )

    asyncio.run(run())
