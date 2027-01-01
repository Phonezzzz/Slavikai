"""Erased message identities cannot be re-admitted by a delayed append."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from server.http.common.auth import _principal_id_from_token
from server.ui_hub import UIHub
from server.ui_session_storage import SQLiteUISessionStorage
from tests.ui_api.fakes import (
    TEST_API_TOKEN,
    TEST_AUTH_HEADERS,
    DummyAgent,
    HttpAuthConfig,
    _select_local_model,
    create_app,
)


def test_same_identity_and_parent_after_erase_restart_and_merge(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "source.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        question = hub.create_message(role="user", content="synthetic", message_id="q")
        answer = hub.create_message(
            role="assistant", content="synthetic", message_id="a", parent_user_message_id="q"
        )
        await hub.append_message(sid, question)
        await hub.append_message(sid, answer)
        await hub.delete_last_message_pair(sid, principal_id="owner")
        assert store.load_sessions()[0].messages == []
        with sqlite3.connect(path) as conn:
            markers = conn.execute(
                "SELECT key,value FROM ui_storage_meta WHERE key LIKE 'transcript_erased:%'"
            ).fetchall()
            assert len(markers) == 2
            assert all(
                len(key.split(":")[-1]) == 64 and str(value) == "1" for key, value in markers
            )
        with pytest.raises(RuntimeError, match="erased"):
            await hub.append_message(sid, question)
        with pytest.raises(RuntimeError, match="erased"):
            await hub.append_message(sid, answer)
        late_child = hub.create_message(
            role="assistant", content="synthetic", message_id="late", parent_user_message_id="q"
        )
        with pytest.raises(RuntimeError, match="erased"):
            await hub.append_message(sid, late_child)
        reopened = UIHub(storage=SQLiteUISessionStorage(path), max_messages_per_session=2)
        with pytest.raises(RuntimeError, match="erased"):
            await reopened.append_message(sid, question)
        other = await reopened.create_session("foreign")
        await reopened.append_message(other, question)
        assert not await reopened.get_messages(sid)
        await reopened.delete_session(other)
        fresh = reopened.create_message(role="user", content="synthetic", message_id="fresh")
        await reopened.append_message(sid, fresh)
        old_incarnation = await reopened.capture_owned_session_incarnation(sid, "owner")
        assert old_incarnation
        await reopened.import_sessions(
            [replace(store.load_sessions()[0], messages=[question])],
            principal_id="owner",
            mode="merge",
        )
        assert (await reopened.get_messages(sid))[0]["message_id"] == "q"
        with pytest.raises(RuntimeError, match="incarnation"):
            await reopened.append_message(
                sid, fresh, principal_id="owner", expected_incarnation=old_incarnation
            )
        await reopened.delete_session(sid)
        assert not store.load_sessions()
        with sqlite3.connect(path) as conn:
            assert not conn.execute(
                "SELECT key FROM ui_storage_meta WHERE key LIKE 'transcript_erased:%'"
            ).fetchall()

    asyncio.run(run())


def test_http_cached_send_receipt_refuses_erased_identity(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "http.db")
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=store,
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
            ),
        )
        hub = app["ui_hub"]
        owner = _principal_id_from_token(TEST_API_TOKEN)
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            sid = await hub.create_session(owner)
            await _select_local_model(client, sid)
            headers = {"X-Slavik-Session": sid, "Idempotency-Key": "old-attempt"}
            payload = {"content": "synthetic"}
            first = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert first.status == 200
            assert len((await first.json())["messages"]) == 2
            erased = await client.delete(f"/ui/api/sessions/{sid}/messages/last")
            assert erased.status == 200
            assert store.load_sessions()[0].messages == []
            stale = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert stale.status == 409
            data = await stale.json()
            assert data["error"]["code"] == "transcript_message_erased"
            assert "messages" not in data
            assert store.load_sessions()[0].messages == []
            new = await client.post(
                "/ui/api/chat/send",
                headers={**headers, "Idempotency-Key": "new-attempt"},
                json=payload,
            )
            assert new.status == 200
            assert len(store.load_sessions()[0].messages) == 2
            # A deliberately replaced session must not replay an old
            # incarnation's receipt even if the same IDs were imported.
            await hub.import_sessions(store.load_sessions(), principal_id=owner, mode="merge")
            successor_replay = await client.post(
                "/ui/api/chat/send",
                headers={**headers, "Idempotency-Key": "new-attempt"},
                json=payload,
            )
            assert successor_replay.status == 409
            assert "messages" not in await successor_replay.json()
        finally:
            await client.close()

    asyncio.run(run())


def test_authorized_principal_migration_preserves_erasure_scope(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "migration.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, legacy_principal_id="old-owner")
        sid = await hub.create_session("old-owner")
        question = hub.create_message(role="user", content="synthetic", message_id="q")
        answer = hub.create_message(
            role="assistant", content="synthetic", message_id="a", parent_user_message_id="q"
        )
        await hub.append_message(sid, question)
        await hub.append_message(sid, answer)
        await hub.delete_last_message_pair(sid, principal_id="old-owner")
        with sqlite3.connect(path) as conn:
            old_keys = {
                row[0]
                for row in conn.execute(
                    "SELECT key FROM ui_storage_meta WHERE key LIKE 'transcript_erased:%'"
                )
            }
        assert len(old_keys) == 2
        restored = UIHub(
            storage=SQLiteUISessionStorage(path),
            legacy_principal_id="new-owner",
            legacy_principal_aliases=["old-owner"],
        )
        assert store.load_sessions()[0].principal_id == "new-owner"
        assert not await restored.get_messages(sid)
        with sqlite3.connect(path) as conn:
            new_keys = {
                row[0]
                for row in conn.execute(
                    "SELECT key FROM ui_storage_meta WHERE key LIKE 'transcript_erased:%'"
                )
            }
        assert len(new_keys) == 2
        assert old_keys.isdisjoint(new_keys)
        assert {k.rsplit(":", 1)[-1] for k in old_keys} == {k.rsplit(":", 1)[-1] for k in new_keys}
        with pytest.raises(RuntimeError, match="erased"):
            await restored.append_message(sid, question)
        with pytest.raises(RuntimeError, match="erased"):
            await restored.append_message(sid, answer)
        # Re-authorizing the same scope does not delete markers.
        store.migrate_principals_once(
            migration_id="same-scope",
            source_principal_ids=["new-owner"],
            target_principal_id="new-owner",
        )
        reopened = UIHub(storage=SQLiteUISessionStorage(path), legacy_principal_id="new-owner")
        with pytest.raises(RuntimeError, match="erased"):
            await reopened.append_message(sid, question)
        await reopened.delete_session(sid)
        with sqlite3.connect(path) as conn:
            assert not conn.execute(
                "SELECT key FROM ui_storage_meta WHERE key LIKE 'transcript_erased:%'"
            ).fetchall()

    asyncio.run(run())


def test_restore_principal_normalization_preserves_erased_id_and_parent(tmp_path: Path) -> None:
    from server.ui_session_storage import PersistedSession, TranscriptDelta

    path = tmp_path / "normalization.db"
    store = SQLiteUISessionStorage(path)
    creator = UIHub()
    question = creator.create_message(role="user", content="synthetic", message_id="q")
    answer = creator.create_message(
        role="assistant", content="synthetic", message_id="a", parent_user_message_id="q"
    )
    sid = "legacy-whitespace"
    state = PersistedSession(
        session_id=sid,
        principal_id=" owner ",
        created_at="2026-12-31T00:00:00+00:00",
        updated_at="2026-12-31T00:00:00+00:00",
        status="idle",
        decision=None,
        messages=[question, answer],
    )
    store.save_session(state)
    store.save_session_hot_delta(
        state,
        TranscriptDelta(erased_message_ids=("q", "a")),
        expected_security_revision=state.security_revision,
        expected_transcript_revision=store.get_transcript_revision(sid, " owner "),
    )
    prior_token = store.get_transcript_revision(sid, " owner ")
    # A refused restore delta must roll the scope transfer back too.
    with pytest.raises(RuntimeError, match="erased"):
        store.restore_session_hot_delta(
            replace(state, principal_id="owner", messages=[]),
            TranscriptDelta(accepted_messages=(question,)),
            restore_owner_principal_id="owner",
            expected_transcript_revision=prior_token,
        )
    assert store.load_sessions()[0].principal_id == " owner "
    assert store.get_transcript_revision(sid, " owner ") == prior_token
    assert store.load_sessions()[0].messages == []

    async def run() -> None:
        # Spaces in a persisted principal are normalized at restore, not in
        # the configured alias migration, exercising restore_session_hot_delta.
        hub = UIHub(storage=SQLiteUISessionStorage(path), legacy_principal_id="owner")
        assert store.load_sessions()[0].principal_id == "owner"
        assert not await hub.get_messages(sid)
        for delayed in (
            question,
            answer,
            creator.create_message(
                role="assistant", content="late", message_id="late", parent_user_message_id="q"
            ),
        ):
            with pytest.raises(RuntimeError, match="erased"):
                await hub.append_message(sid, delayed)
        with sqlite3.connect(path) as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM ui_storage_meta WHERE key LIKE 'transcript_erased:%'"
            ).fetchone() == (2,)

    asyncio.run(run())
