"""Explicit tail erasure must immediately refill the bounded projection."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from server.ui_hub import UIHub
from server.ui_session_storage import SQLiteUISessionStorage


def ids(messages):
    return [message["message_id"] for message in messages]


async def fill_pairs(hub: UIHub, sid: str, count: int) -> None:
    for i in range(count):
        await hub.append_message(
            sid, hub.create_message(role="user", content=str(i), message_id=f"q{i}")
        )
        await hub.append_message(
            sid,
            hub.create_message(
                role="assistant",
                content=str(i),
                message_id=f"a{i}",
                parent_user_message_id=f"q{i}",
            ),
        )


def test_repeated_delete_refills_and_resyncs_current_and_reconnecting_tabs(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "source.db")
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        await fill_pairs(hub, sid, 3)
        queue = await hub.subscribe(sid)
        for expected in [2, 1, 0]:
            removed, remaining = await hub.delete_last_message_pair(
                sid, principal_id="owner", expected_assistant_message_id=f"a{expected}"
            )
            assert ids(removed) == [f"q{expected}", f"a{expected}"]
            tail = [f"q{expected - 1}", f"a{expected - 1}"] if expected else []
            assert ids(remaining) == tail
            assert ids(await hub.get_messages(sid)) == tail
            assert ids(store.load_sessions()[0].messages) == [
                message for i in range(expected) for message in (f"q{i}", f"a{i}")
            ]
            removal = queue.get_nowait()
            assert removal["type"] == "messages.removed"
            if expected:
                resync = queue.get_nowait()
                assert resync["type"] == "session.resync_required"
                assert "id" not in resync
                _, _, stale, _, _ = await hub.subscribe_with_initial_snapshot(
                    sid, last_event_id=removal["id"]
                )
                assert stale
        assert not store.load_sessions()[0].messages

    asyncio.run(run())


def test_refill_read_failure_rolls_back_erase_and_stale_writer_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        path = tmp_path / "failure.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        await fill_pairs(hub, sid, 2)
        stale = UIHub(storage=SQLiteUISessionStorage(path), max_messages_per_session=2)
        queue = await hub.subscribe(sid)
        before = store.load_sessions()

        def fail(*args, **kwargs):
            raise RuntimeError("cold read failed")

        with monkeypatch.context() as patch:
            patch.setattr(store, "_decode_message_row", fail)
            with pytest.raises(RuntimeError, match="cold read failed"):
                await hub.delete_last_message_pair(sid, principal_id="owner")
        assert store.load_sessions() == before
        assert ids(await hub.get_messages(sid)) == ["q1", "a1"]
        assert queue.empty()
        await hub.delete_last_message_pair(sid, principal_id="owner")
        assert ids(await hub.get_messages(sid)) == ["q0", "a0"]
        with pytest.raises(ValueError, match="transcript revision conflict"):
            await stale.delete_last_message_pair(sid, principal_id="owner")
        assert ids(await stale.get_messages(sid)) == ["q1", "a1"]
        reopened = UIHub(storage=store, max_messages_per_session=2)
        assert ids(await reopened.get_messages(sid)) == ["q0", "a0"]

    asyncio.run(run())


def test_cancel_after_refill_commit_installs_tail_and_notifies(tmp_path: Path, monkeypatch) -> None:
    import threading

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "cancel.db")
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        await fill_pairs(hub, sid, 2)
        queue = await hub.subscribe(sid)
        entered = threading.Event()
        release = threading.Event()
        original = store._save_session

        def gated(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            assert release.wait(5)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(store, "_save_session", gated)
            task = asyncio.create_task(hub.delete_last_message_pair(sid, principal_id="owner"))
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert ids(await hub.get_messages(sid)) == ["q0", "a0"]
        assert ids(store.load_sessions()[0].messages) == ["q0", "a0"]
        assert queue.get_nowait()["type"] == "messages.removed"
        assert queue.get_nowait()["type"] == "session.resync_required"

    asyncio.run(run())


def test_refill_preserves_cross_lane_order_and_never_loads_foreign_or_giant_row(
    tmp_path: Path, monkeypatch
) -> None:
    import sqlite3

    from server.ui_session_storage import MAX_ORIGINAL_HISTORY_PAGE_BYTES

    async def run() -> None:
        path = tmp_path / "lanes.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_messages_per_session=4)
        sid = await hub.create_session("owner")
        other = await hub.create_session("foreign")
        for mid, role, lane in (
            ("old-q", "user", "chat"),
            ("giant", "user", "workspace"),
            ("keep", "user", "workspace"),
            ("q", "user", "chat"),
            ("w", "user", "workspace"),
            ("a", "assistant", "chat"),
        ):
            await hub.append_message(
                sid, hub.create_message(role=role, content=mid, message_id=mid), lane=lane
            )
        await hub.append_message(
            other, hub.create_message(role="user", content="foreign", message_id="foreign")
        )
        with sqlite3.connect(path) as conn:
            conn.execute(
                "UPDATE workspace_messages SET content=? WHERE message_id='giant'",
                ("x" * (MAX_ORIGINAL_HISTORY_PAGE_BYTES + 1),),
            )
        seen = []
        original = store._decode_message_row

        def decode(row):
            seen.append(row["message_id"])
            return original(row)

        with monkeypatch.context() as patch:
            patch.setattr(store, "_decode_message_row", decode)
            removed, remaining = await hub.delete_last_message_pair(sid, principal_id="owner")
        assert ids(removed) == ["q", "a"]
        assert ids(remaining) == ["old-q"]
        assert ids(await hub.get_messages(sid, lane="workspace")) == ["keep", "w"]
        assert seen == ["old-q", "keep", "w"]
        with sqlite3.connect(path) as conn:
            assert (
                conn.execute(
                    "SELECT length(content) FROM workspace_messages WHERE message_id='giant'"
                ).fetchone()[0]
                == MAX_ORIGINAL_HISTORY_PAGE_BYTES + 1
            )
        assert ids(await hub.get_messages(other)) == ["foreign"]

    asyncio.run(run())
