from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, SQLiteUISessionStorage
from shared.project_pin import ProjectPin


@pytest.mark.parametrize("storage_kind", ["sqlite", "memory"])
def test_pin_created_with_session_and_restored(tmp_path, storage_kind):
    storage = (
        SQLiteUISessionStorage(tmp_path / "sessions.db")
        if storage_kind == "sqlite"
        else InMemoryUISessionStorage()
    )
    pin = ProjectPin("project-a", "a" * 64)

    async def run():
        hub = UIHub(storage=storage, legacy_principal_id="owner")
        session = await hub.create_session("owner", connected_pin=pin)
        assert hub.connected_project_pin_now("owner", session) == pin
        assert hub.connected_project_pin_now("foreign", session) is None
        assert (await hub.get_session(session))["connected_project"] == {
            "project_id": "project-a",
            "binding_id": "a" * 64,
        }
        ordinary = await hub.create_session("owner")
        assert hub.connected_project_pin_now("owner", ordinary) is None
        restored = UIHub(storage=storage, legacy_principal_id="owner")
        assert restored.connected_project_pin_now("owner", session) == pin
        assert await restored.delete_session(session)
        assert restored.connected_project_pin_now("owner", session) is None
        # A caller-supplied ID can create a legacy session, never inherit the pin.
        assert await restored.get_or_create_session(session, "owner") == session
        assert restored.connected_project_pin_now("owner", session) is None

    asyncio.run(run())


@pytest.mark.parametrize("storage_kind", ["sqlite", "memory"])
def test_persisted_pin_cannot_be_replaced_or_cleared(tmp_path, storage_kind):
    storage = (
        SQLiteUISessionStorage(tmp_path / "sessions.db")
        if storage_kind == "sqlite"
        else InMemoryUISessionStorage()
    )
    pin = ProjectPin("project-a", "a" * 64)
    asyncio.run(
        UIHub(storage=storage, legacy_principal_id="owner").create_session(
            "owner", connected_pin=pin
        )
    )
    record = storage.load_sessions()[0]
    for changed in (None, ProjectPin("project-b", "b" * 64)):
        with pytest.raises(ValueError, match="binding"):
            storage.save_session(replace(record, connected_pin=changed))
    assert storage.load_sessions()[0].connected_pin == pin


def test_malformed_pins_rejected():
    for project, binding in (("", "a" * 64), ("\nfoo", "a" * 64), ("project", "bad")):
        with pytest.raises(ValueError):
            ProjectPin(project, binding)


def test_v4_upgrade_and_v5_missing_binding_column_refused(tmp_path):
    import sqlite3

    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    asyncio.run(UIHub(storage=store, legacy_principal_id="owner").create_session("owner"))
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN lineage_id")
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN connected_pin_json")
        conn.execute("PRAGMA user_version = 4")
    upgraded = SQLiteUISessionStorage(path)
    assert upgraded.load_sessions()[0].connected_pin is None
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 6
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN connected_pin_json")
    with pytest.raises(RuntimeError, match="schema"):
        SQLiteUISessionStorage(path)


def test_import_never_replaces_connected_session():
    storage = InMemoryUISessionStorage()
    pin = ProjectPin("project-a", "a" * 64)

    async def run():
        hub = UIHub(storage=storage, legacy_principal_id="owner")
        sid = await hub.create_session("owner", connected_pin=pin)
        record = storage.load_sessions()[0]
        for mode in ("merge", "replace"):
            with pytest.raises(ValueError, match="connected project"):
                await hub.import_sessions(
                    [replace(record, connected_pin=None)], principal_id="owner", mode=mode
                )
            assert hub.connected_project_pin_now("owner", sid) == pin

    asyncio.run(run())


def test_pin_immutable_through_durable_delta_and_explicit_existing_snapshot(tmp_path):
    from server.ui_session_storage import TranscriptDelta

    path = tmp_path / "pinned-delta.db"
    store = SQLiteUISessionStorage(path)
    pin = ProjectPin("project-a", "a" * 64)

    async def run():
        hub = UIHub(storage=store, legacy_principal_id="owner")
        sid = await hub.create_session("owner", connected_pin=pin)
        assert hub.connected_project_pin_now("", sid) is None
        assert hub.connected_project_pin_now("   ", sid) is None
        with pytest.raises(ValueError, match="newly minted"):
            await hub.get_or_create_session(sid, "owner", connected_pin=pin)
        original = store.load_sessions()[0]
        revision = store.get_transcript_revision(sid, "owner")
        assert revision is not None
        message = hub.create_message(role="user", content="synthetic", message_id="m")
        for changed in (None, ProjectPin("other", "b" * 64)):
            attempted = replace(original, connected_pin=changed)
            with pytest.raises(ValueError, match="binding"):
                store.save_session_hot_delta(
                    attempted,
                    TranscriptDelta(accepted_messages=(message,)),
                    expected_security_revision=original.security_revision,
                    expected_transcript_revision=revision,
                )
            with pytest.raises(ValueError, match="binding"):
                store.save_session_snapshot_with_revision(
                    attempted,
                    expected_security_revision=original.security_revision,
                    expected_transcript_revision=revision,
                )
        assert store.load_sessions()[0] == original
        assert store.get_transcript_revision(sid, "owner") == revision
        await hub.append_message(sid, message)
        reopened = UIHub(storage=SQLiteUISessionStorage(path), legacy_principal_id="owner")
        assert reopened.connected_project_pin_now("owner", sid) == pin
        assert await reopened.get_messages(sid) == [message]

    asyncio.run(run())


def test_v4_upgrade_keeps_cold_history_revision_and_erasure(tmp_path):
    import sqlite3

    path = tmp_path / "history-v4.db"
    store = SQLiteUISessionStorage(path)

    async def run():
        hub = UIHub(storage=store, max_messages_per_session=2, legacy_principal_id="owner")
        sid = await hub.create_session("owner")
        old = hub.create_message(role="user", content="synthetic", message_id="old")
        question = hub.create_message(role="user", content="synthetic", message_id="q")
        answer = hub.create_message(
            role="assistant", content="synthetic", message_id="a", parent_user_message_id="q"
        )
        for message in (old, question, answer):
            await hub.append_message(sid, message)
        await hub.delete_last_message_pair(sid, principal_id="owner")
        revision = store.get_transcript_revision(sid, "owner")
        durable_messages = store.load_sessions()[0].messages
        with sqlite3.connect(path) as conn:
            conn.execute("ALTER TABLE ui_sessions DROP COLUMN lineage_id")
            conn.execute("ALTER TABLE ui_sessions DROP COLUMN connected_pin_json")
            conn.execute("PRAGMA user_version=4")
        upgraded_store = SQLiteUISessionStorage(path)
        assert upgraded_store.get_transcript_revision(sid, "owner") == revision
        assert upgraded_store.load_sessions()[0].messages == durable_messages
        restored = UIHub(
            storage=upgraded_store, max_messages_per_session=2, legacy_principal_id="owner"
        )
        assert restored.connected_project_pin_now("owner", sid) is None
        with pytest.raises(RuntimeError, match="erased"):
            await restored.append_message(sid, question)
        assert await restored.get_messages(sid) == [old]

    asyncio.run(run())


def test_corrupt_persisted_pin_never_loads_as_ordinary(tmp_path):
    import sqlite3

    path = tmp_path / "corrupt-pin.db"
    store = SQLiteUISessionStorage(path)
    pin = ProjectPin("project-a", "a" * 64)
    asyncio.run(
        UIHub(storage=store, legacy_principal_id="owner").create_session("owner", connected_pin=pin)
    )
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE ui_sessions SET connected_pin_json='{}'")
    reopened = SQLiteUISessionStorage(path)
    with pytest.raises(ValueError, match="binding"):
        reopened.load_sessions()
    # Loading a corrupt pin did not silently erase the bad record or unbind it.
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT connected_pin_json FROM ui_sessions").fetchone() == ("{}",)
