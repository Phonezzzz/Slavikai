"""Delta saves and off-loop persistence for UI session storage (MEM-01).

Acceptance tests from section 3 of the storage-group schema proposal:
delta writes keep rowids and seqs, the event loop stays responsive during
a slow save (to_thread), seq survives the lane split/rejoin, and seq never
leaks into the wire format.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from server.ui_hub import UIHub
from server.ui_session_storage import (
    PersistedSession,
    SQLiteUISessionStorage,
    legacy_session_from_domain_records,
    split_persisted_session_domains,
)


def _message(
    message_id: str,
    lane: str,
    content: str,
    created_at: str = "2026-11-25T00:00:01",
) -> dict:
    return {
        "message_id": message_id,
        "lane": lane,
        "role": "user",
        "content": content,
        "created_at": created_at,
        "trace_id": None,
        "parent_user_message_id": None,
        "attachments": [],
    }


def _session(
    session_id: str,
    messages: list[dict],
    *,
    principal_id: str | None = None,
) -> PersistedSession:
    return PersistedSession(
        session_id=session_id,
        principal_id=principal_id,
        created_at="2026-11-25T00:00:00",
        updated_at="2026-11-25T00:00:00",
        status="idle",
        decision=None,
        messages=messages,
        # One fixed revision: every _session() rebuild is the same logical
        # writer; a fresh uuid4 per call would trip the CAS check.
        security_revision="c" * 32,
    )


def _rowids_and_seqs(path: Path, session_id: str) -> dict[str, tuple[int, int]]:
    """message_id -> (rowid, seq) across both message tables."""
    found: dict[str, tuple[int, int]] = {}
    with sqlite3.connect(path) as conn:
        for table_name in ("chat_messages", "workspace_messages"):
            for rowid, message_id, seq in conn.execute(
                f"SELECT rowid, message_id, seq FROM {table_name} WHERE session_id = ?",
                (session_id,),
            ).fetchall():
                found[str(message_id)] = (int(rowid), int(seq))
    return found


# --- Test 7: delta saves (MEM-01) ------------------------------------------
# Cancellation/failure hooks below instrument the shared SQLite transaction
# entry (_save_session) now that normal UIHub writes use typed hot deltas.
# The gates and assertions intentionally remain unchanged.


def test_delta_save_keeps_rowids_and_seqs(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    store.save_session(
        _session(
            "s1",
            [
                _message("c1", "chat", "chat 1"),
                _message("w1", "workspace", "ws 1"),
                _message("c2", "chat", "chat 2"),
            ],
        )
    )
    before = _rowids_and_seqs(path, "s1")
    assert {message_id: seq for message_id, (_, seq) in before.items()} == {
        "c1": 1,
        "w1": 2,
        "c2": 3,
    }

    # Append one message: existing rows keep rowid and seq, the new one
    # takes the next seq.
    store.save_session(
        _session(
            "s1",
            [
                _message("c1", "chat", "chat 1"),
                _message("w1", "workspace", "ws 1"),
                _message("c2", "chat", "chat 2"),
                _message("w2", "workspace", "ws 2"),
            ],
        )
    )
    after_append = _rowids_and_seqs(path, "s1")
    for message_id in ("c1", "w1", "c2"):
        assert after_append[message_id] == before[message_id]
    assert after_append["w2"][1] == 4

    # Delete the middle message: the survivors keep rowid and seq.
    store.save_session(
        _session(
            "s1",
            [
                _message("c1", "chat", "chat 1"),
                _message("c2", "chat", "chat 2"),
                _message("w2", "workspace", "ws 2"),
            ],
        )
    )
    after_delete = _rowids_and_seqs(path, "s1")
    assert "w1" not in after_delete
    assert after_delete["c1"] == before["c1"]
    assert after_delete["c2"] == before["c2"]
    assert after_delete["w2"] == after_append["w2"]

    # Edit content in place: same rowid, same seq, new content.
    store.save_session(
        _session(
            "s1",
            [
                _message("c1", "chat", "chat 1 EDITED"),
                _message("c2", "chat", "chat 2"),
                _message("w2", "workspace", "ws 2"),
            ],
        )
    )
    after_edit = _rowids_and_seqs(path, "s1")
    assert after_edit["c1"] == before["c1"]
    assert after_edit["c1"][1] == 1
    loaded = store.load_sessions()[0]
    edited = next(item for item in loaded.messages if item["message_id"] == "c1")
    assert edited["content"] == "chat 1 EDITED"


def test_delta_save_lane_change_moves_message(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    store.save_session(_session("s1", [_message("m1", "chat", "hello")]))
    before = _rowids_and_seqs(path, "s1")
    assert before["m1"][1] == 1
    # The same message_id moves to the other lane: the old row is deleted,
    # a new row takes a fresh seq.
    store.save_session(_session("s1", [_message("m1", "workspace", "hello")]))
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 0
        row = conn.execute("SELECT message_id, seq FROM workspace_messages").fetchone()
    assert row is not None and row[0] == "m1" and int(row[1]) == 2
    loaded = store.load_sessions()[0]
    assert loaded.messages[0]["lane"] == "workspace"


def test_save_assigns_seq_in_input_order_not_lane_major(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    store.save_session(
        _session(
            "s1",
            [
                _message("w1", "workspace", "ws 1"),
                _message("c1", "chat", "chat 1"),
                _message("w2", "workspace", "ws 2"),
            ],
        )
    )
    loaded = store.load_sessions()[0]
    assert [item["message_id"] for item in loaded.messages] == ["w1", "c1", "w2"]
    assert [item["seq"] for item in loaded.messages] == [1, 2, 3]


# --- Rework round 1: merge-import must keep the incoming order -----------


def test_delta_save_reorders_messages_on_merge_import(tmp_path: Path) -> None:
    """A merge-import of a fuller history places new messages before
    already-stored ones ([m1, m2] over stored [m2]). The delta save must
    reassign seq to the incoming order instead of keeping m2's old
    position, or the DB order contradicts the in-memory history after a
    restart."""
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    store.save_session(_session("s1", [_message("m2", "chat", "m2")]))
    assert [item["message_id"] for item in store.load_sessions()[0].messages] == ["m2"]
    store.save_session(_session("s1", [_message("m1", "chat", "m1"), _message("m2", "chat", "m2")]))
    loaded = store.load_sessions()[0]
    assert [item["message_id"] for item in loaded.messages] == ["m1", "m2"]
    # Both messages take fresh seq values in incoming order.
    assert [item["seq"] for item in loaded.messages] == [2, 3]


def test_merge_import_reorders_messages_on_reload(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    store.save_session(_session("s1", [_message("m2", "chat", "m2")], principal_id="owner"))
    hub = UIHub(storage=store)

    async def run() -> None:
        imported = await hub.import_sessions(
            [
                _session(
                    "s1",
                    [_message("m1", "chat", "m1"), _message("m2", "chat", "m2")],
                    principal_id="owner",
                )
            ],
            principal_id="owner",
            mode="merge",
        )
        assert imported == 1
        session = await hub.get_session("s1")
        assert session is not None
        assert [item["message_id"] for item in session["messages"]] == ["m1", "m2"]
        reloaded = SQLiteUISessionStorage(path).load_sessions()[0]
        assert [item["message_id"] for item in reloaded.messages] == ["m1", "m2"]

    asyncio.run(run())


def test_delta_save_reorders_messages_on_lane_change_import(tmp_path: Path) -> None:
    """A merge-import can also move a stored message to the other lane
    ([m2 workspace, m3 chat] over stored [m2 chat, m3 chat]). The moved
    message is a fresh insert in its new lane, so the reorder probe must
    not credit it with its old seq: without that, the probe sees a
    monotonic assignment while the real one inverts, and the reload
    returns [m3, m2] instead of the imported [m2, m3]."""
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    store.save_session(_session("s1", [_message("m2", "chat", "m2"), _message("m3", "chat", "m3")]))
    store.save_session(
        _session("s1", [_message("m2", "workspace", "m2"), _message("m3", "chat", "m3")])
    )
    loaded = store.load_sessions()[0]
    assert [item["message_id"] for item in loaded.messages] == ["m2", "m3"]
    assert [item["seq"] for item in loaded.messages] == [3, 4]


def test_cancelled_policy_commit_keeps_memory_and_db_in_sync(tmp_path: Path) -> None:
    """Cancelling set_session_policy mid-write must not leave the new
    policy/revision in SQLite and the old one in memory: the write runs to
    completion, the in-memory state is installed, and only then the
    cancellation propagates."""
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    hub = UIHub(storage=store)

    async def run() -> None:
        sid = await hub.create_session("owner")
        original_save = store._save_session

        def slow_save(*args, **kwargs):  # type: ignore[no-untyped-def]
            time.sleep(0.5)
            return original_save(*args, **kwargs)

        store._save_session = slow_save  # type: ignore[method-assign]
        task = asyncio.create_task(hub.set_session_policy(sid, profile="index"))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The off-loop write ran to completion despite the cancellation.
        await asyncio.sleep(0.6)
        assert (await hub.get_session_policy(sid))["profile"] == "index"
        snapshot = await hub.get_session_security_snapshot(sid, principal_id="owner")
        assert snapshot is not None
        loaded = store.load_sessions()[0]
        assert loaded.security_revision == snapshot.revision
        # A follow-up write no longer trips the revision CAS.
        await hub.set_session_title(sid, "after cancel")

    asyncio.run(run())


def test_cancelled_import_commit_keeps_session_in_memory(tmp_path: Path) -> None:
    """Same hazard as the policy commit, on the import path: a cancelled
    import must still install the committed session in memory."""
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    hub = UIHub(storage=store)

    async def run() -> None:
        original_save = store._save_session

        def slow_save(*args, **kwargs):  # type: ignore[no-untyped-def]
            time.sleep(0.5)
            return original_save(*args, **kwargs)

        store._save_session = slow_save  # type: ignore[method-assign]
        task = asyncio.create_task(
            hub.import_sessions(
                [
                    _session(
                        "s1",
                        [_message("m1", "chat", "m1")],
                        principal_id="owner",
                    )
                ],
                principal_id="owner",
                mode="replace",
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.6)
        session = await hub.get_session("s1")
        assert session is not None
        assert [item["message_id"] for item in session["messages"]] == ["m1"]

    asyncio.run(run())


def test_cancelled_append_waits_for_write_before_releasing_lock(tmp_path: Path) -> None:
    """Cancelling append_message mid-write must not let a stale delta save
    delete a message appended afterwards: the funnel waits for the gated
    write to finish before the lock is released and the cancellation
    propagates, so the second append can only persist after the first."""
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    hub = UIHub(storage=store)

    async def run() -> None:
        sid = await hub.create_session("owner")
        original_save = store._save_session
        calls = 0
        started = threading.Event()
        release = threading.Event()

        def gated_save(*args, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                release.wait(timeout=10)
            return original_save(*args, **kwargs)

        store._save_session = gated_save  # type: ignore[method-assign]
        task = asyncio.create_task(
            hub.append_message(sid, hub.create_message(role="user", content="first"))
        )
        # The gated write runs on an executor thread: a fixed sleep is a
        # load-dependent guess (CI run 47346497198 on 654e099 failed here -
        # the event had not fired within 200 ms on the loaded runner,
        # before any cancellation semantics were checked). Wait on the
        # event itself, bounded so a write that never starts still fails.
        assert await asyncio.to_thread(started.wait, timeout=10)
        task.cancel()
        # The cancellation may only propagate after the gated write lands:
        # while the write is gated, the task must stay pending.
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(task), timeout=0.3)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await hub.append_message(sid, hub.create_message(role="user", content="second"))
        reloaded = SQLiteUISessionStorage(path).load_sessions()[0]
        assert [item["content"] for item in reloaded.messages] == ["first", "second"]

    asyncio.run(run())


def test_cancelled_policy_commit_with_failed_write_propagates_error(tmp_path: Path) -> None:
    """If the write fails AND the caller is cancelled exactly as the
    write finishes, the write error must surface — not a
    cancellation-after-success: shield raises CancelledError while the
    write task is already done, so the helper must check the finished
    task's outcome before reporting the cancellation. Otherwise the
    candidate is installed in memory while SQLite keeps the old
    revision, and the next write trips the revision CAS."""
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    hub = UIHub(storage=store)

    async def run() -> None:
        sid = await hub.create_session("owner")
        before = await hub.get_session_security_snapshot(sid, principal_id="owner")
        assert before is not None
        task_ref: dict[str, asyncio.Task] = {}
        original_persist = hub._persist_session_state_locked
        calls = 0

        async def failing_persist(*args, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal calls
            calls += 1
            if calls == 1:
                try:
                    raise RuntimeError("storage boom")
                finally:
                    # Cancel the policy task at the exact moment the
                    # write finishes with an error: shield then raises
                    # CancelledError while the write task is already done.
                    outer = task_ref.get("task")
                    if outer is not None:
                        outer.cancel()
            return await original_persist(*args, **kwargs)

        task = asyncio.create_task(hub.set_session_policy(sid, profile="index"))
        task_ref["task"] = task
        hub._persist_session_state_locked = failing_persist  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="storage boom"):
            await task
        # The failed commit must not publish the candidate in memory.
        assert (await hub.get_session_policy(sid))["profile"] == "sandbox"
        snapshot = await hub.get_session_security_snapshot(sid, principal_id="owner")
        assert snapshot is not None
        assert snapshot.revision == before.revision
        loaded = store.load_sessions()[0]
        assert loaded.security_revision == before.revision
        # A follow-up write no longer trips the revision CAS.
        await hub.set_session_title(sid, "after failed cancel")

    asyncio.run(run())


# --- Test 8: to_thread (MEM-01) ---------------------------------------------


def test_persist_runs_off_event_loop(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    hub = UIHub(storage=store)

    async def run() -> None:
        sid = await hub.create_session("owner")
        original_save = store._save_session

        def slow_save(*args, **kwargs):  # type: ignore[no-untyped-def]
            time.sleep(0.5)
            return original_save(*args, **kwargs)

        store._save_session = slow_save  # type: ignore[method-assign]
        done = asyncio.Event()
        ticks: list[float] = []

        async def ticker() -> None:
            while not done.is_set():
                ticks.append(time.monotonic())
                await asyncio.sleep(0.05)

        ticker_task = asyncio.create_task(ticker())
        try:
            await hub.set_session_title(sid, "slow persist")
        finally:
            done.set()
            await ticker_task
        # A sync 0.5 s save would block the loop: ~0 ticks. Off-loop, the
        # ticker fires about every 50 ms: at least 5 ticks.
        assert len(ticks) >= 5

    asyncio.run(run())


# --- seq through split/rejoin and the wire format ---------------------------


def test_split_rejoin_merges_by_seq_when_present() -> None:
    session = _session(
        "s1",
        [
            {**_message("c1", "chat", "chat 1"), "seq": 1},
            {**_message("w1", "workspace", "ws 1"), "seq": 2},
            {**_message("c2", "chat", "chat 2"), "seq": 3},
            {**_message("w2", "workspace", "ws 2"), "seq": 4},
        ],
    )
    restored = legacy_session_from_domain_records(split_persisted_session_domains(session))
    assert [item["message_id"] for item in restored.messages] == ["c1", "w1", "c2", "w2"]


def test_split_rejoin_without_seq_stays_lane_major() -> None:
    session = _session(
        "s1",
        [
            _message("c1", "chat", "chat 1"),
            _message("w1", "workspace", "ws 1"),
            _message("c2", "chat", "chat 2"),
        ],
    )
    restored = legacy_session_from_domain_records(split_persisted_session_domains(session))
    assert [item["message_id"] for item in restored.messages] == ["c1", "c2", "w1"]


def test_seq_never_leaks_into_wire_format_and_history_check_works(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    store.save_session(
        _session(
            "s1",
            [
                _message("c1", "chat", "chat 1"),
                _message("w1", "workspace", "ws 1"),
            ],
        )
    )
    hub = UIHub(storage=store)

    async def run() -> None:
        history = await hub.get_messages("s1", lane="chat")
        assert history, "expected the chat lane to be restored"
        assert all("seq" not in item for item in history)
        session = await hub.get_session("s1")
        assert session is not None
        assert all("seq" not in item for item in session["messages"])
        # The expected-history comparison in _append_message uses the same
        # stripped view: appending with the wire history must not raise a
        # history conflict just because stored messages carry seq.
        await hub.append_message_with_history(
            "s1",
            hub.create_message(role="user", content="chat 2", lane="chat"),
            lane="chat",
            expected_history=history,
        )

    asyncio.run(run())


# --- Cancelled-after-write publication (E06 fix-pass 6) --------------------
# A write that lands while the caller is being cancelled is committed:
# the regular event must be recorded and delivered to subscribers
# before the cancellation propagates, or an open tab keeps the old
# state until a resync while GET already serves the new one. A refused
# write is the opposite: roll back, publish nothing.


def _gate_landed_save(store: SQLiteUISessionStorage):  # noqa: ANN202
    entered = threading.Event()
    release = threading.Event()
    original_save = store._save_session

    def slow_save(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = original_save(*args, **kwargs)  # the write lands first
        entered.set()
        release.wait(timeout=10)
        return result

    store._save_session = slow_save  # type: ignore[method-assign]
    return entered, release, original_save


async def _cancel_after_landed_write(coro, entered, release) -> None:  # noqa: ANN001
    task = asyncio.create_task(coro)
    assert await asyncio.to_thread(entered.wait, timeout=10)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task


def _draft_plan() -> dict:
    return {
        "plan_id": "p1",
        "plan_hash": "h1",
        "plan_revision": 1,
        "status": "draft",
        "title": "plan",
    }


def test_cancelled_plan_approval_delivers_workflow_event(tmp_path: Path) -> None:
    store = SQLiteUISessionStorage(tmp_path / "sessions.db")
    hub = UIHub(storage=store)

    async def run() -> None:
        draft = _draft_plan()
        await hub.set_session_workflow("S", mode="plan", active_plan=draft)
        queue = await hub.subscribe("S")
        entered, release, _ = _gate_landed_save(store)
        await _cancel_after_landed_write(
            hub.approve_plan_if_current(
                "S",
                expected_plan=draft,
                approved_plan={**draft, "status": "approved"},
            ),
            entered,
            release,
        )
        event = queue.get_nowait()
        assert event["type"] == "session.workflow"
        assert event["payload"]["active_plan"]["status"] == "approved"
        assert queue.empty()
        workflow = await hub.get_session_workflow("S")
        assert workflow["active_plan"]["status"] == "approved"
        loaded = [item for item in store.load_sessions() if item.session_id == "S"]
        assert loaded and loaded[0].active_plan["status"] == "approved"

    asyncio.run(run())


def test_cancelled_plan_edit_delivers_workflow_event(tmp_path: Path) -> None:
    store = SQLiteUISessionStorage(tmp_path / "sessions.db")
    hub = UIHub(storage=store)

    async def run() -> None:
        draft = _draft_plan()
        await hub.set_session_workflow("S", mode="plan", active_plan=draft)
        queue = await hub.subscribe("S")
        entered, release, _ = _gate_landed_save(store)
        await _cancel_after_landed_write(
            hub.edit_plan_if_current(
                "S",
                expected_plan=draft,
                updated_plan={**draft, "title": "edited"},
            ),
            entered,
            release,
        )
        event = queue.get_nowait()
        assert event["type"] == "session.workflow"
        assert event["payload"]["active_plan"]["title"] == "edited"
        assert queue.empty()
        workflow = await hub.get_session_workflow("S")
        assert workflow["active_plan"]["title"] == "edited"

    asyncio.run(run())


def test_cancelled_plan_start_delivers_workflow_event(tmp_path: Path) -> None:
    store = SQLiteUISessionStorage(tmp_path / "sessions.db")
    hub = UIHub(storage=store)

    async def run() -> None:
        approved = {**_draft_plan(), "status": "approved"}
        await hub.set_session_workflow("S", mode="plan", active_plan=approved)
        queue = await hub.subscribe("S")
        entered, release, _ = _gate_landed_save(store)
        await _cancel_after_landed_write(
            hub.start_plan_task_if_possible(
                "S",
                expected_mode="plan",
                expected_plan_id="p1",
                expected_plan_hash="h1",
                expected_plan_revision=1,
                running_plan={**approved, "status": "running"},
                task_payload={"task_id": "t1", "status": "running"},
            ),
            entered,
            release,
        )
        event = queue.get_nowait()
        assert event["type"] == "session.workflow"
        assert event["payload"]["mode"] == "act"
        assert event["payload"]["active_task"]["task_id"] == "t1"
        assert queue.empty()
        workflow = await hub.get_session_workflow("S")
        assert workflow["mode"] == "act"
        assert workflow["active_task"]["task_id"] == "t1"

    asyncio.run(run())


def test_cancelled_auto_progress_delivers_progress_and_workflow(
    tmp_path: Path,
) -> None:
    store = SQLiteUISessionStorage(tmp_path / "sessions.db")
    hub = UIHub(storage=store)

    async def run() -> None:
        await hub.set_session_workflow("S", mode="auto")
        queue = await hub.subscribe("S")
        entered, release, _ = _gate_landed_save(store)
        await _cancel_after_landed_write(
            hub.publish(
                "S",
                {
                    "type": "auto.progress",
                    "payload": {
                        "session_id": "S",
                        "auto_state": {
                            "run_id": "run-1",
                            "status": "running",
                            "goal": "goal",
                            "started_at": "2026-12-13T00:00:00+00:00",
                            "updated_at": "2026-12-13T00:01:00+00:00",
                        },
                    },
                },
            ),
            entered,
            release,
        )
        events = [queue.get_nowait() for _ in range(queue.qsize())]
        assert [event["type"] for event in events] == [
            "auto.progress",
            "session.workflow",
        ]
        assert events[1]["payload"]["auto_state"]["status"] == "running"
        workflow = await hub.get_session_workflow("S")
        assert workflow["auto_state"]["status"] == "running"
        assert workflow["auto_state_revision"] == 1

    asyncio.run(run())


def test_cancelled_model_and_status_deliver_events(tmp_path: Path) -> None:
    store = SQLiteUISessionStorage(tmp_path / "sessions.db")
    hub = UIHub(storage=store)

    async def run() -> None:
        await hub.set_session_workflow("S", mode="ask")
        queue = await hub.subscribe("S")

        entered, release, original_save = _gate_landed_save(store)
        await _cancel_after_landed_write(
            hub.set_session_model("S", "local", "model-1"), entered, release
        )
        store._save_session = original_save  # type: ignore[method-assign]
        event = queue.get_nowait()
        assert event["type"] == "session.model"
        assert event["payload"]["selected_model"] == {
            "provider": "local",
            "model": "model-1",
        }
        assert await hub.get_session_model("S") == {
            "provider": "local",
            "model": "model-1",
        }

        entered, release, original_save = _gate_landed_save(store)
        await _cancel_after_landed_write(hub.set_session_status("S", "busy"), entered, release)
        store._save_session = original_save  # type: ignore[method-assign]
        event = queue.get_nowait()
        assert event["type"] == "status"
        assert event["payload"]["state"] == "busy"
        assert queue.empty()

    asyncio.run(run())


def test_refused_workflow_writes_publish_nothing_and_roll_back(
    tmp_path: Path,
) -> None:
    store = SQLiteUISessionStorage(tmp_path / "sessions.db")
    hub = UIHub(storage=store)

    async def run() -> None:
        draft = _draft_plan()
        approved = {**draft, "status": "approved"}
        await hub.set_session_workflow("S-approve", mode="plan", active_plan=draft)
        await hub.set_session_workflow("S-start", mode="plan", active_plan=approved)
        await hub.set_session_workflow("S-auto", mode="auto")
        queues = {
            session_id: await hub.subscribe(session_id)
            for session_id in ("S-approve", "S-start", "S-auto")
        }

        original_save = store._save_session

        def failing_save(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("sqlite write failed")

        store._save_session = failing_save  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="sqlite write failed"):
                await hub.approve_plan_if_current(
                    "S-approve", expected_plan=draft, approved_plan=approved
                )
            with pytest.raises(RuntimeError, match="sqlite write failed"):
                await hub.start_plan_task_if_possible(
                    "S-start",
                    expected_mode="plan",
                    expected_plan_id="p1",
                    expected_plan_hash="h1",
                    expected_plan_revision=1,
                    running_plan={**approved, "status": "running"},
                    task_payload={"task_id": "t1", "status": "running"},
                )
            with pytest.raises(RuntimeError, match="sqlite write failed"):
                await hub.publish(
                    "S-auto",
                    {
                        "type": "auto.progress",
                        "payload": {
                            "session_id": "S-auto",
                            "auto_state": {
                                "run_id": "run-1",
                                "status": "running",
                                "goal": "goal",
                                "started_at": "2026-12-13T00:00:00+00:00",
                                "updated_at": "2026-12-13T00:01:00+00:00",
                            },
                        },
                    },
                )
        finally:
            store._save_session = original_save  # type: ignore[method-assign]

        assert all(queue.empty() for queue in queues.values())
        workflow = await hub.get_session_workflow("S-approve")
        assert workflow["active_plan"]["status"] == "draft"
        workflow = await hub.get_session_workflow("S-start")
        assert workflow["mode"] == "plan"
        assert workflow["active_task"] is None
        workflow = await hub.get_session_workflow("S-auto")
        assert workflow["auto_state"] is None
        assert workflow["auto_state_revision"] == 0

    asyncio.run(run())
