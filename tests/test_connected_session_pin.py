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
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN connected_pin_json")
        conn.execute("PRAGMA user_version = 4")
    upgraded = SQLiteUISessionStorage(path)
    assert upgraded.load_sessions()[0].connected_pin is None
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 5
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


def test_connected_pin_survives_automatic_prune():
    from server.ui_hub import SessionCapacityError

    async def run():
        hub = UIHub(
            storage=InMemoryUISessionStorage(),
            legacy_principal_id="owner",
            max_sessions=1,
            session_ttl_seconds=1,
        )
        pin = ProjectPin("project-a", "a" * 64)
        session = await hub.create_session("owner", connected_pin=pin)
        with pytest.raises(SessionCapacityError):
            await hub.create_session("owner")
        assert hub.connected_project_pin_now("owner", session) == pin
        assert hub.connected_project_pin_now("", session) is None

    asyncio.run(run())
