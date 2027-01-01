"""Durable original transcript through the real SQLite-backed UIHub."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from server.ui_hub import MessageHistoryConflictError, UIHub
from server.ui_session_storage import SQLiteUISessionStorage


def stored_ids(store: SQLiteUISessionStorage, session_id: str) -> list[str]:
    with sqlite3.connect(store._db_path) as conn:
        return [
            row[0]
            for row in conn.execute(
                "SELECT message_id, seq FROM chat_messages WHERE session_id=? "
                "UNION ALL SELECT message_id, seq FROM workspace_messages WHERE session_id=? "
                "ORDER BY seq",
                (session_id, session_id),
            )
        ]


def test_originals_survive_hot_trim_metadata_and_restart(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"

    async def run() -> None:
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        originals = [
            hub.create_message(role="user", content=f"m-{i}", message_id=f"m-{i}") for i in range(3)
        ]
        for original in originals:
            await hub.append_message(sid, original)
        assert [m["message_id"] for m in await hub.get_messages(sid)] == ["m-1", "m-2"]
        assert stored_ids(store, sid) == ["m-0", "m-1", "m-2"]
        await hub.set_session_title(sid, "metadata")
        reopened_store = SQLiteUISessionStorage(path)
        reopened = UIHub(storage=reopened_store, max_messages_per_session=2)
        assert [m["message_id"] for m in await reopened.get_messages(sid)] == ["m-1", "m-2"]
        assert stored_ids(reopened_store, sid) == ["m-0", "m-1", "m-2"]
        assert (await reopened.append_message(sid, originals[0]))["message_id"] == "m-0"
        assert [m["message_id"] for m in await reopened.get_messages(sid)] == ["m-1", "m-2"]
        assert stored_ids(reopened_store, sid) == ["m-0", "m-1", "m-2"]

    asyncio.run(run())


def test_explicit_delete_pair_and_import_replace_are_destructive_only_as_requested(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sessions.db"

    async def run() -> None:
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        for mid, role in [("cold", "user"), ("question", "user"), ("answer", "assistant")]:
            await hub.append_message(
                sid, hub.create_message(role=role, content=mid, message_id=mid)
            )
        removed, _ = await hub.delete_last_message_pair(
            sid, principal_id="owner", expected_assistant_message_id="answer"
        )
        assert [m["message_id"] for m in removed or []] == ["question", "answer"]
        assert stored_ids(store, sid) == ["cold"]
        old = store.load_sessions()[0]
        imported = [
            hub.create_message(role="user", content=f"n{i}", message_id=f"n{i}") for i in range(3)
        ]
        assert (
            await hub.import_sessions(
                [replace(old, messages=imported)], principal_id="owner", mode="merge"
            )
            == 1
        )
        assert stored_ids(store, sid) == ["n0", "n1", "n2"]
        assert [m["message_id"] for m in await hub.get_messages(sid)] == ["n1", "n2"]
        assert await hub.delete_session(sid)
        assert stored_ids(store, sid) == []

    asyncio.run(run())


def test_original_page_is_bounded_owner_bound_and_revision_bound(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "sessions.db"

    async def run() -> None:
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=3)
        sid = await hub.create_session("owner")
        for i in range(8):
            await hub.append_message(
                sid, hub.create_message(role="user", content=f"m-{i}", message_id=f"m-{i}")
            )
        token = await hub.capture_owned_session_incarnation(sid, "owner")
        assert token is not None
        # No model/context path gets the cold messages.
        assert len(await hub.get_messages(sid)) == 3
        assert (
            await hub.get_original_history_page(
                sid, principal_id="foreign", expected_incarnation=token
            )
            is None
        )
        assert (
            await hub.get_original_history_page(
                sid,
                principal_id="foreign",
                expected_incarnation=None,  # type: ignore[arg-type]
            )
            is None
        )
        first = await hub.get_original_history_page(
            sid, principal_id="owner", expected_incarnation=token, limit=2
        )
        assert first is not None and first.next_after_seq is not None
        assert [m["message_id"] for m in first.messages] == ["m-0", "m-1"]
        second = await hub.get_original_history_page(
            sid,
            principal_id="owner",
            expected_incarnation=token,
            limit=2,
            after_seq=first.next_after_seq,
            continuation_revision=first.revision,
        )
        assert second is not None
        assert [m["message_id"] for m in second.messages] == ["m-2", "m-3"]
        with pytest.raises(ValueError, match="Invalid history page limit"):
            await hub.get_original_history_page(
                sid, principal_id="owner", expected_incarnation=token, limit=101
            )
        with pytest.raises(ValueError, match="Invalid history cursor"):
            await store_page_with_cursor(store, sid, first.revision, 2**64)
        # Cap actual bytes, not just row count. The first legacy oversize
        # row is a typed failure rather than a silent history omission.
        from server import ui_session_storage as storage_module

        # A page returns fewer items when the byte cap is reached.
        with sqlite3.connect(path) as conn:
            single_size = conn.execute(
                f"SELECT {storage_module._TRANSCRIPT_ROW_BYTES} FROM chat_messages "
                "WHERE message_id = 'm-0'"
            ).fetchone()[0]
        monkeypatch.setattr(storage_module, "MAX_ORIGINAL_HISTORY_PAGE_BYTES", single_size)
        byte_limited = await hub.get_original_history_page(
            sid, principal_id="owner", expected_incarnation=token, limit=8
        )
        assert byte_limited is not None and byte_limited.next_after_seq is not None
        assert [m["message_id"] for m in byte_limited.messages] == ["m-0"]
        monkeypatch.setattr(storage_module, "MAX_ORIGINAL_HISTORY_PAGE_BYTES", 2)
        with pytest.raises(ValueError, match="Original history row exceeds"):
            await hub.get_original_history_page(
                sid, principal_id="owner", expected_incarnation=token, limit=2
            )
        await hub.set_session_title(sid, "changed")
        with pytest.raises(MessageHistoryConflictError, match="Transcript history changed"):
            await hub.get_original_history_page(
                sid,
                principal_id="owner",
                expected_incarnation=token,
                after_seq=first.next_after_seq,
                continuation_revision=first.revision,
            )

    asyncio.run(run())


async def store_page_with_cursor(store, sid, revision, cursor):
    return await asyncio.to_thread(
        store.get_original_history_page,
        sid,
        "owner",
        lane="chat",
        expected_transcript_revision=revision,
        after_seq=cursor,
    )


def test_bounded_restore_decodes_only_hot_tail_and_stale_hub_cannot_replay(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "sessions.db"

    async def run() -> None:
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        for i in range(6):
            await hub.append_message(
                sid, hub.create_message(role="user", content=str(i), message_id=f"m{i}")
            )
        question = hub.create_message(role="user", content="q", message_id="q")
        answer = hub.create_message(role="assistant", content="a", message_id="a")
        await hub.append_message(sid, question)
        await hub.append_message(sid, answer)
        restored_store = SQLiteUISessionStorage(path)
        decoded = []
        original_decode = restored_store._decode_message_row

        def count_decode(row):
            decoded.append(row["message_id"])
            return original_decode(row)

        monkeypatch.setattr(restored_store, "_decode_message_row", count_decode)
        stale_hub = UIHub(storage=restored_store, max_messages_per_session=2)
        assert decoded == ["q", "a"]  # actual SQL result, not a Python-only trim
        await hub.delete_last_message_pair(
            sid, principal_id="owner", expected_assistant_message_id="a"
        )
        with pytest.raises(ValueError, match="transcript revision conflict"):
            await stale_hub.append_message(sid, question)
        assert stored_ids(store, sid) == [f"m{i}" for i in range(6)]

    asyncio.run(run())


def test_legacy_restore_recovery_and_folder_metadata_keep_cold_originals(tmp_path: Path) -> None:
    from server.ui_session_storage import PersistedSession

    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    originals = [
        UIHub().create_message(role="user", content=str(i), message_id=f"m{i}") for i in range(5)
    ]
    store.save_session(
        PersistedSession(
            session_id="legacy",
            principal_id=None,
            created_at="2026-12-31T00:00:00+00:00",
            updated_at="2026-12-31T00:00:00+00:00",
            status="ok",
            folder_id="missing-folder",
            decision={
                "id": "recover",
                "decision_type": "end_session",
                "status": "executing",
                "context": {"session_end_choice": "reject"},
            },
            messages=originals,
        )
    )
    restored = UIHub(storage=store, legacy_principal_id="owner", max_messages_per_session=2)
    state = store.load_sessions()[0]
    assert state.principal_id == "owner" and state.folder_id is None
    assert [m["message_id"] for m in state.messages[:5]] == [f"m{i}" for i in range(5)]
    assert len(state.messages) == 6 and state.messages[-1]["role"] == "assistant"
    assert len(asyncio.run(restored.get_messages("legacy"))) == 2
    reopened = UIHub(
        storage=SQLiteUISessionStorage(path),
        legacy_principal_id="owner",
        max_messages_per_session=2,
    )
    assert len(asyncio.run(reopened.get_messages("legacy"))) == 2
    assert len(store.load_sessions()[0].messages) == 6  # recovery does not repeat


def test_regeneration_preserves_interleaved_slot_and_cold_history(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"

    async def run() -> None:
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=3)
        sid = await hub.create_session("owner")
        cold = hub.create_message(role="user", content="cold", message_id="cold")
        q = hub.create_message(role="user", content="q", message_id="q")
        a = hub.create_message(
            role="assistant", content="a", message_id="a", parent_user_message_id="q"
        )
        w = hub.create_message(role="user", content="workspace", message_id="w", lane="workspace")
        for item, lane in ((cold, "chat"), (q, "chat"), (a, "chat"), (w, "workspace")):
            await hub.append_message(sid, item, lane=lane)
        incarnation = await hub.capture_owned_session_incarnation(sid, "owner")
        history = await hub.get_session_history(sid)
        assert incarnation is not None and history is not None
        regen = hub.create_message(
            role="assistant", content="new", message_id="new", parent_user_message_id="q"
        )
        result = await hub.replace_regenerated_response(
            sid,
            regen,
            principal_id="owner",
            expected_incarnation=incarnation,
            expected_revision=history.revision,
            assistant_message_id="a",
            parent_user_message_id="q",
            cancellation_token=asyncio.Event(),
        )
        assert result is not None and [m["message_id"] for m in result] == ["q", "new"]
        assert stored_ids(store, sid) == ["cold", "q", "new", "w"]
        reopened = UIHub(storage=SQLiteUISessionStorage(path), max_messages_per_session=3)
        assert [m["message_id"] for m in await reopened.get_messages(sid)] == ["q", "new"]
        assert [m["message_id"] for m in await reopened.get_messages(sid, lane="workspace")] == [
            "w"
        ]

    asyncio.run(run())


def test_ambiguous_legacy_id_does_not_erase_two_different_lanes(tmp_path: Path) -> None:
    from server.ui_session_storage import PersistedSession, TranscriptDelta

    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    builder = UIHub()
    same_chat = builder.create_message(role="user", content="chat", message_id="same")
    same_workspace = builder.create_message(
        role="user", content="workspace", message_id="same", lane="workspace"
    )
    state = PersistedSession(
        session_id="legacy",
        principal_id="owner",
        created_at="2026-12-31T00:00:00+00:00",
        updated_at="2026-12-31T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[same_chat, same_workspace],
    )
    store.save_session(state)
    with pytest.raises(ValueError, match="message conflict"):
        store.save_session_hot_delta(
            state,
            TranscriptDelta(erased_message_ids=("same",)),
            expected_security_revision=state.security_revision,
            expected_transcript_revision=store.get_transcript_revision("legacy", "owner"),
        )
    assert stored_ids(store, "legacy") == ["same", "same"]


def test_failed_durable_recovery_does_not_expose_hot_only_notice(
    tmp_path: Path, monkeypatch
) -> None:
    from server.ui_session_storage import PersistedSession

    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    builder = UIHub()
    originals = [
        builder.create_message(role="user", content=str(i), message_id=f"m{i}") for i in range(3)
    ]
    store.save_session(
        PersistedSession(
            session_id="recover",
            principal_id="owner",
            created_at="2026-12-31T00:00:00+00:00",
            updated_at="2026-12-31T00:00:00+00:00",
            status="ok",
            decision={
                "id": "recover",
                "decision_type": "end_session",
                "status": "executing",
                "context": {"session_end_choice": "reject"},
            },
            messages=originals,
        )
    )
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise RuntimeError("recovery write failed")

        patch.setattr(store, "save_session_hot_delta", fail)
        with pytest.raises(RuntimeError, match="recovery write failed"):
            UIHub(storage=store, legacy_principal_id="owner", max_messages_per_session=2)
    assert stored_ids(store, "recover") == ["m0", "m1", "m2"]
    restored = UIHub(storage=store, legacy_principal_id="owner", max_messages_per_session=2)
    assert len(store.load_sessions()[0].messages) == 4
    assert len(asyncio.run(restored.get_messages("recover"))) == 2


def test_stale_merge_snapshot_cannot_replace_newer_durable_history(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"

    async def run() -> None:
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        await hub.append_message(
            sid, hub.create_message(role="user", content="old", message_id="old")
        )
        stale_hub = UIHub(storage=SQLiteUISessionStorage(path), max_messages_per_session=2)
        stale_snapshot = store.load_sessions()[0]
        for mid in ("newer-one", "newer-two"):
            await hub.append_message(
                sid, hub.create_message(role="user", content=mid, message_id=mid)
            )
        replacement = replace(
            stale_snapshot,
            messages=[hub.create_message(role="user", content="import", message_id="import")],
        )
        with pytest.raises(ValueError, match="transcript revision conflict"):
            await stale_hub.import_sessions([replacement], principal_id="owner", mode="merge")
        assert stored_ids(store, sid) == ["old", "newer-one", "newer-two"]
        assert [m["message_id"] for m in await hub.get_messages(sid)] == ["newer-one", "newer-two"]
        # The current, synchronized hub still supports the explicit import contract.
        assert await hub.import_sessions([replacement], principal_id="owner", mode="merge") == 1
        assert stored_ids(store, sid) == ["import"]

    asyncio.run(run())


def test_regeneration_invalidates_old_buffered_original_for_reconnecting_tabs(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "regeneration-replay.db")
        hub = UIHub(storage=store)
        owner = "owner"
        sid = await hub.create_session(owner)
        question = hub.create_message(role="user", content="question", message_id="question")
        erased = hub.create_message(
            role="assistant",
            content="erased original",
            message_id="erased",
            parent_user_message_id="question",
        )
        await hub.append_message(sid, question)
        await hub.append_message(sid, erased)
        before, stale = await hub.get_events_since(sid, last_event_id=None, from_start=True)
        assert not stale
        assert [event["payload"]["message"]["message_id"] for event in before] == [
            "question",
            "erased",
        ]
        old_cursor = str(before[0]["id"])
        live_queue = await hub.subscribe(sid)
        incarnation = await hub.capture_owned_session_incarnation(sid, owner)
        history = await hub.get_session_history(sid)
        assert incarnation is not None and history is not None
        replacement = hub.create_message(
            role="assistant",
            content="replacement",
            message_id="replacement",
            parent_user_message_id="question",
        )
        result = await hub.replace_regenerated_response(
            sid,
            replacement,
            principal_id=owner,
            expected_incarnation=incarnation,
            expected_revision=history.revision,
            assistant_message_id="erased",
            parent_user_message_id="question",
            cancellation_token=asyncio.Event(),
        )
        assert result == [question, replacement]
        assert stored_ids(store, sid) == ["question", "replacement"]
        # Existing subscribers retain the two established, ordered effects.
        live_events = [live_queue.get_nowait(), live_queue.get_nowait()]
        assert [event["type"] for event in live_events] == ["message.append", "messages.removed"]
        assert live_events[0]["payload"]["message"] == replacement
        assert live_events[1]["payload"]["message_ids"] == ["erased"]
        # Both replay interfaces are used by reconnect paths. A missing
        # prefix is explicit, never presented as a complete stream.
        _, fresh, needs_resync, _, _ = await hub.subscribe_with_initial_snapshot(
            sid,
            last_event_id=None,
            from_start=True,
            principal_id=owner,
            expected_incarnation=incarnation,
        )
        assert needs_resync
        assert "erased original" not in str(fresh)
        assert [event["type"] for event in fresh] == ["message.append", "messages.removed"]
        _, replay, needs_resync, _, _ = await hub.subscribe_with_initial_snapshot(
            sid,
            last_event_id=old_cursor,
            principal_id=owner,
            expected_incarnation=incarnation,
        )
        assert needs_resync and replay == []
        since, stale = await hub.get_events_since(sid, last_event_id=old_cursor)
        assert stale and since == []
        since, stale = await hub.get_events_since(sid, last_event_id=None, from_start=True)
        assert stale and since == fresh

    asyncio.run(run())
