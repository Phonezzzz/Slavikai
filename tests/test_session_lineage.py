"""Restart-safe internal lineage without exporting recovery identity."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from server.http_api import _parse_imported_session, _serialize_persisted_session
from server.ui_hub import UIHub
from server.ui_session_storage import SQLiteUISessionStorage, TranscriptDelta
from shared.project_pin import ProjectPin


def assert_lineage(value: str | None) -> str:
    assert value is not None and re.fullmatch(r"lineage:[0-9a-f]{32}", value)
    return value


def test_lineage_append_restart_scope_and_nonexport(tmp_path: Path) -> None:
    path = tmp_path / "lineage.db"

    async def run() -> None:
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, legacy_principal_id="owner")
        sid = await hub.create_session("owner")
        lineage = assert_lineage(await hub.capture_owned_session_lineage(sid, "owner"))
        incarnation = await hub.capture_owned_session_incarnation(sid, "owner")
        assert lineage != incarnation
        assert await hub.capture_owned_session_lineage(sid, "foreign") is None
        assert await hub.capture_owned_session_lineage(sid, "") is None
        assert await hub.capture_owned_session_lineage("missing", "owner") is None
        await hub.append_message(sid, hub.create_message(role="user", content="synthetic"))
        await hub.set_session_title(sid, "synthetic")
        assert await hub.capture_owned_session_lineage(sid, "owner") == lineage
        record = store.load_sessions()[0]
        assert record.lineage_id == lineage
        assert lineage not in json.dumps(await hub.get_session(sid))
        payload = _serialize_persisted_session(record)
        assert lineage not in json.dumps(payload)
        parsed = _parse_imported_session({**payload, "lineage_id": lineage}, principal_id="owner")
        assert parsed is not None and parsed.lineage_id is None
        assert (await hub.export_sessions("owner"))[0].lineage_id is None
        reopened = UIHub(storage=SQLiteUISessionStorage(path), legacy_principal_id="owner")
        assert await reopened.capture_owned_session_lineage(sid, "owner") == lineage
        assert await reopened.capture_owned_session_incarnation(sid, "owner") != incarnation
        memory = UIHub()
        memory_sid = await memory.create_session("owner")
        assert await memory.capture_owned_session_lineage(memory_sid, "owner") is None

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["merge", "replace"])
def test_import_and_delete_recreate_rotate_even_same_id_text(tmp_path: Path, mode: str) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "lineage.db")
        hub = UIHub(storage=store, legacy_principal_id="owner")
        sid = await hub.create_session("owner")
        await hub.append_message(sid, hub.create_message(role="user", content="same"))
        original = store.load_sessions()[0]
        prior = assert_lineage(original.lineage_id)
        # Import takes an ordinary snapshot, not an authority to inherit lineage.
        assert await hub.import_sessions([original], principal_id="owner", mode=mode) == 1
        successor = assert_lineage(await hub.capture_owned_session_lineage(sid, "owner"))
        assert successor != prior
        assert store.load_sessions()[0].lineage_id == successor
        assert await hub.delete_session(sid)
        assert await hub.capture_owned_session_lineage(sid, "owner") is None
        assert await hub.get_or_create_session(sid, "owner") == sid
        newest = assert_lineage(await hub.capture_owned_session_lineage(sid, "owner"))
        assert newest not in {prior, successor}

    asyncio.run(run())


def test_v5_migration_preserves_pin_originals_and_transcript_revision(tmp_path: Path) -> None:
    path = tmp_path / "v5.db"
    store = SQLiteUISessionStorage(path)

    async def create() -> str:
        hub = UIHub(storage=store, legacy_principal_id="owner")
        sid = await hub.create_session("owner", connected_pin=ProjectPin("project", "a" * 64))
        await hub.append_message(sid, hub.create_message(role="user", content="synthetic"))
        return sid

    sid = asyncio.run(create())
    prior = store.load_sessions()[0]
    revision = store.get_transcript_revision(sid, "owner")
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN lineage_id")
        conn.execute("PRAGMA user_version=5")
    upgraded = SQLiteUISessionStorage(path)
    restored = upgraded.load_sessions()[0]
    assert restored.connected_pin == prior.connected_pin
    assert restored.messages == prior.messages
    assert upgraded.get_transcript_revision(sid, "owner") == revision
    lineage = assert_lineage(restored.lineage_id)
    assert SQLiteUISessionStorage(path).load_sessions()[0].lineage_id == lineage
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (6,)


def test_owner_normalization_retains_lineage_but_old_principal_cannot_capture(
    tmp_path: Path,
) -> None:
    path = tmp_path / "owner.db"
    store = SQLiteUISessionStorage(path)

    async def run() -> None:
        hub = UIHub(storage=store, legacy_principal_id="old-owner")
        sid = await hub.create_session("old-owner")
        prior = assert_lineage(await hub.capture_owned_session_lineage(sid, "old-owner"))
        store.migrate_principals_once(
            migration_id="owner",
            source_principal_ids=["old-owner"],
            target_principal_id="new-owner",
        )
        assert await hub.capture_owned_session_lineage(sid, "old-owner") is None
        restored = UIHub(storage=SQLiteUISessionStorage(path), legacy_principal_id="new-owner")
        assert await restored.capture_owned_session_lineage(sid, "new-owner") == prior
        assert await restored.capture_owned_session_lineage(sid, "old-owner") is None
        with sqlite3.connect(path) as conn:
            conn.execute(
                "UPDATE ui_sessions SET principal_id=' new-owner ' WHERE session_id=?", (sid,)
            )
        normalized = UIHub(storage=SQLiteUISessionStorage(path), legacy_principal_id="new-owner")
        assert await normalized.capture_owned_session_lineage(sid, "new-owner") == prior
        assert await normalized.capture_owned_session_lineage(sid, " new-owner ") is None

    asyncio.run(run())


@pytest.mark.parametrize("bad", ["", "not-a-lineage", "lineage:" + "G" * 32, "lineage:" + "0" * 32])
def test_malformed_persisted_lineage_fails_closed(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "bad.db"
    store = SQLiteUISessionStorage(path)
    asyncio.run(UIHub(storage=store).create_session("owner"))
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE ui_sessions SET lineage_id=?", (bad,))
    with pytest.raises(ValueError, match="lineage"):
        UIHub(storage=SQLiteUISessionStorage(path))
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT lineage_id FROM ui_sessions").fetchone() == (bad,)


def test_stale_lineage_cannot_write_even_with_current_other_revisions(tmp_path: Path) -> None:
    store = SQLiteUISessionStorage(tmp_path / "lineage.db")
    sid = asyncio.run(UIHub(storage=store).create_session("owner"))
    before = store.load_sessions()[0]
    # The legacy full snapshot is intentionally authoritative replacement.
    store.save_session(before)
    after = store.load_sessions()[0]
    assert assert_lineage(after.lineage_id) != assert_lineage(before.lineage_id)
    with pytest.raises(ValueError, match="lineage"):
        store.save_session_hot_delta(
            replace(after, lineage_id=before.lineage_id),
            TranscriptDelta(),
            expected_security_revision=after.security_revision,
            expected_transcript_revision=store.get_transcript_revision(sid, "owner"),
        )
    assert store.load_sessions()[0].lineage_id == after.lineage_id


def test_v5_upgrade_is_atomic_on_backfill_failure(tmp_path: Path, monkeypatch) -> None:
    from server import ui_session_storage

    path = tmp_path / "rollback.db"
    store = SQLiteUISessionStorage(path)
    sid = asyncio.run(UIHub(storage=store).create_session("owner"))
    revision = store.get_transcript_revision(sid, "owner")
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN lineage_id")
        conn.execute("PRAGMA user_version=5")

    def refused() -> str:
        raise RuntimeError("synthetic backfill failure")

    with monkeypatch.context() as patch:
        patch.setattr(ui_session_storage, "_new_lineage_id", refused)
        with pytest.raises(RuntimeError, match="synthetic backfill"):
            SQLiteUISessionStorage(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (5,)
        assert "lineage_id" not in {
            row[1] for row in conn.execute("PRAGMA table_info(ui_sessions)")
        }
    upgraded = SQLiteUISessionStorage(path)
    assert_lineage(upgraded.load_sessions()[0].lineage_id)
    assert upgraded.get_transcript_revision(sid, "owner") == revision


def test_v6_cannot_silently_adopt_a_missing_lineage_column(tmp_path: Path) -> None:
    path = tmp_path / "missing.db"
    store = SQLiteUISessionStorage(path)
    asyncio.run(UIHub(storage=store).create_session("owner"))
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN lineage_id")
    with pytest.raises(RuntimeError, match="schema"):
        SQLiteUISessionStorage(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (6,)
        assert "lineage_id" not in {
            row[1] for row in conn.execute("PRAGMA table_info(ui_sessions)")
        }


def test_auto_approval_source_digest_rebind_and_refusal(tmp_path: Path) -> None:
    from server.ui_hub import MessageHistoryConflictError

    async def run() -> None:
        path = tmp_path / "auto-source.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, legacy_principal_id="owner")
        sid = await hub.create_session("owner")
        incarnation = await hub.capture_owned_session_incarnation(sid, "owner")
        assert incarnation
        goal = hub.create_message(role="user", content="synthetic exact original")
        await hub.append_message(sid, goal)
        run_identity = ("test-run", "test-attempt")
        digest = await hub.capture_auto_approval_source(
            sid, "owner", incarnation, goal, run_identity
        )
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        identity = goal["message_id"]
        assert isinstance(identity, str)
        calls = []

        def claim(proof) -> None:
            assert proof is not None and proof.text == goal["content"]
            calls.append("claim")

        await hub.claim_auto_approval_source(
            sid, "owner", incarnation, identity, digest, run_identity, claim
        )
        assert calls == ["claim"]
        restarted = UIHub(storage=SQLiteUISessionStorage(path), legacy_principal_id="owner")
        current = await restarted.capture_owned_session_incarnation(sid, "owner")
        assert current and current != incarnation
        await restarted.append_message(
            sid,
            restarted.create_message(role="assistant", content="other lane", lane="workspace"),
            lane="workspace",
        )
        await restarted.claim_auto_approval_source(
            sid, "owner", current, identity, digest, run_identity, claim
        )
        assert calls == ["claim", "claim"]
        with pytest.raises(MessageHistoryConflictError):
            await hub.claim_auto_approval_source(
                sid, "owner", incarnation, identity, digest, run_identity, claim
            )
        with pytest.raises(KeyError):
            await restarted.claim_auto_approval_source(
                sid, "foreign", current, identity, digest, run_identity, claim
            )
        with pytest.raises(MessageHistoryConflictError):
            await restarted.claim_auto_approval_source(
                sid, "owner", current, identity, digest, ("other-run", "test-attempt"), claim
            )
        with pytest.raises(MessageHistoryConflictError):
            await restarted.capture_auto_approval_source(
                sid, "owner", current, {**goal, "content": "changed"}, run_identity
            )
        assert calls == ["claim", "claim"]
        original = store.load_sessions()[0]
        assert await restarted.import_sessions([original], principal_id="owner", mode="merge") == 1
        replacement = await restarted.capture_owned_session_incarnation(sid, "owner")
        assert replacement and replacement != current
        with pytest.raises(MessageHistoryConflictError):
            await restarted.claim_auto_approval_source(
                sid, "owner", replacement, identity, digest, run_identity, claim
            )
        assert calls == ["claim", "claim"]

    asyncio.run(run())


def test_reference_auto_goal_cold_source_is_not_silently_substituted(tmp_path: Path) -> None:
    from server.ui_hub import MessageHistoryConflictError

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "cold-source.db")
        hub = UIHub(storage=store, legacy_principal_id="owner", max_messages_per_session=2)
        sid = await hub.create_session("owner")
        incarnation = await hub.capture_owned_session_incarnation(sid, "owner")
        assert incarnation
        goal = hub.create_message(role="user", content="synthetic original")
        await hub.append_message(sid, goal)
        run_identity = ("test-run", "test-attempt")
        reference = await hub.capture_auto_goal_reference(
            sid, "owner", incarnation, goal, run_identity
        )
        assert reference is not None
        original_id = goal["message_id"]
        assert isinstance(original_id, str)
        for number in range(3):
            await hub.append_message(
                sid,
                hub.create_message(role="assistant", content=str(number), lane="workspace"),
                lane="workspace",
            )
        assert not await hub.get_messages(sid, lane="chat")
        assert (
            store.find_original_message(
                sid,
                "owner",
                original_id,
                expected_transcript_revision=store.get_transcript_revision(sid, "owner"),
            )
            is not None
        )
        called = False

        def claim(_proof) -> None:
            nonlocal called
            called = True

        with pytest.raises(MessageHistoryConflictError):
            await hub.claim_auto_approval_source(
                sid, "owner", incarnation, original_id, reference.source_digest, run_identity, claim
            )
        assert called is False

    asyncio.run(run())


def test_auto_current_pointer_exact_cas_and_scope_replacement(tmp_path: Path) -> None:
    import uuid
    from dataclasses import replace

    from server.ui_session_storage import AutoCurrentRunPointer, TranscriptRevisionConflictError

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "auto-current.db")
        hub = UIHub(storage=store, legacy_principal_id="owner")
        sid = await hub.create_session("owner")
        goal = hub.create_message(role="user", content="synthetic source")
        await hub.append_message(sid, goal)
        mid = goal["message_id"]
        assert isinstance(mid, str)
        lineage = assert_lineage(await hub.capture_owned_session_lineage(sid, "owner"))
        revision = store.get_transcript_revision(sid, "owner")
        one = AutoCurrentRunPointer(
            uuid.uuid4().hex,
            lineage,
            str(uuid.uuid4()),
            str(uuid.uuid4()),
            mid,
            "a" * 64,
            uuid.uuid4().hex,
        )
        store.write_auto_current_pointer(
            sid, "owner", one, expected_revision=None, expected_transcript_revision=revision
        )
        assert (
            store.read_auto_current_pointer(
                sid, "owner", expected_lineage=lineage, expected_transcript_revision=revision
            )
            == one
        )
        two = replace(
            one,
            revision=uuid.uuid4().hex,
            run_id=str(uuid.uuid4()),
            attempt_id=str(uuid.uuid4()),
            stream_id=uuid.uuid4().hex,
        )
        store.write_auto_current_pointer(
            sid, "owner", two, expected_revision=one.revision, expected_transcript_revision=revision
        )
        with pytest.raises(TranscriptRevisionConflictError):
            store.write_auto_current_pointer(
                sid,
                "owner",
                one,
                expected_revision=one.revision,
                expected_transcript_revision=revision,
            )
        assert not store.clear_auto_current_pointer(
            sid,
            "owner",
            expected_lineage=lineage,
            run_id=one.run_id,
            attempt_id=one.attempt_id,
            stream_id=one.stream_id,
        )
        assert (
            store.read_auto_current_pointer(
                sid, "owner", expected_lineage=lineage, expected_transcript_revision=revision
            )
            == two
        )
        with pytest.raises((PermissionError, TranscriptRevisionConflictError)):
            store.read_auto_current_pointer(
                sid, "foreign", expected_lineage=lineage, expected_transcript_revision=revision
            )
        snapshot = store.load_sessions()[0]
        exported = await hub.export_sessions("owner")
        assert "auto_current" not in json.dumps(_serialize_persisted_session(exported[0]))
        assert await hub.import_sessions([snapshot], principal_id="owner", mode="merge") == 1
        replacement = assert_lineage(await hub.capture_owned_session_lineage(sid, "owner"))
        assert replacement != lineage
        assert (
            store.read_auto_current_pointer(
                sid,
                "owner",
                expected_lineage=replacement,
                expected_transcript_revision=store.get_transcript_revision(sid, "owner"),
            )
            is None
        )
        with pytest.raises(TranscriptRevisionConflictError):
            store.clear_auto_current_pointer(
                sid,
                "owner",
                expected_lineage=lineage,
                run_id=two.run_id,
                attempt_id=two.attempt_id,
                stream_id=two.stream_id,
            )

    asyncio.run(run())
