"""Owner-scoped identity of a persistent main chat; designation is not execution."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from server.ui_hub import SessionCapacityError, UIHub
from server.ui_session_storage import SQLiteUISessionStorage
from shared.identity import principal_id_for_email
from shared.project_pin import ProjectPin
from tests.ui_api.test_original_history import MEMBER, OWNER, start


def test_primary_http_scope_concurrent_designation_and_explicit_delete(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "source.db")
        client = await start(store)
        try:
            url = "/ui/api/primary-session"
            first = await client.get(url, headers=OWNER)
            assert first.status == 200
            empty = await first.json()
            assert empty == {"session_id": None, "revision": None}
            hub = client.app["ui_hub"]
            owner = principal_id_for_email("owner@example.com")
            member = principal_id_for_email("member@example.com")
            x, y = await hub.create_session(owner), await hub.create_session(owner)
            foreign = await hub.create_session(member)
            pin = ProjectPin("test-project", "b" * 64)
            pinned = await hub.create_session(owner, connected_pin=pin)
            pinned_revision = (await hub.get_session(pinned))["history_revision"]
            denied = await client.put(
                url,
                headers=OWNER,
                json={
                    "session_id": pinned,
                    "expected_revision": None,
                    "expected_target_history_revision": pinned_revision,
                },
            )
            assert denied.status == 404
            assert (await denied.json())["error"]["code"] == "session_not_found"
            assert hub.connected_project_pin_now(owner, pinned) == pin
            assert (await (await client.get(url, headers=OWNER)).json()) == empty
            target_revisions = {
                sid: (await (await client.get(f"/ui/api/sessions/{sid}", headers=OWNER)).json())[
                    "session"
                ]["history_revision"]
                for sid in (x, y)
            }
            for key in ("missing", foreign):
                refused = await client.put(
                    url,
                    headers=OWNER,
                    json={
                        "session_id": key,
                        "expected_revision": None,
                        "expected_target_history_revision": "a" * 32,
                    },
                )
                assert refused.status == 404
                assert (await refused.json())["error"]["code"] == "session_not_found"
            assert (await client.get(url)).status == 401
            responses = await asyncio.gather(
                *[
                    client.put(
                        url,
                        headers=OWNER,
                        json={
                            "session_id": sid,
                            "expected_revision": None,
                            "expected_target_history_revision": target_revisions[sid],
                        },
                    )
                    for sid in (x, y)
                ]
            )
            assert sorted(response.status for response in responses) == [200, 409]
            winning = next(response for response in responses if response.status == 200)
            selected = await winning.json()
            assert selected["session_id"] in (x, y)
            assert selected["revision"]
            assert (await (await client.get(url, headers=OWNER)).json()) == selected
            from aiohttp import ClientSession

            async with ClientSession() as second_device:
                async with second_device.get(client.make_url(url), headers=OWNER) as response:
                    assert response.status == 200 and await response.json() == selected
            assert (await (await client.get(url, headers=MEMBER)).json()) == empty
            deletion = await client.delete(
                f"/ui/api/sessions/{selected['session_id']}", headers=OWNER
            )
            assert deletion.status == 200
            cleared = await (await client.get(url, headers=OWNER)).json()
            assert cleared["session_id"] is None
            assert cleared["revision"] != selected["revision"]
            await hub.get_or_create_session(selected["session_id"], owner)
            assert (await (await client.get(url, headers=OWNER)).json()) == cleared
            stale = await client.put(
                url,
                headers=OWNER,
                json={
                    "session_id": selected["session_id"],
                    "expected_revision": None,
                    "expected_target_history_revision": target_revisions[selected["session_id"]],
                },
            )
            assert stale.status == 409
        finally:
            await client.close()

    asyncio.run(run())


def test_primary_survives_ttl_quota_restart_and_does_not_change_pin(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "ttl.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_sessions=2)
        sid = await hub.create_session("owner")
        expendable = await hub.create_session("owner")
        pointer = await hub.set_primary_session(
            "owner",
            sid,
            expected_revision=None,
            expected_target_history_revision=(await hub.get_session(sid))["history_revision"],
        )
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE ui_sessions SET updated_at='2024-01-01T00:00:00+00:00'")
        reopened = UIHub(storage=SQLiteUISessionStorage(path), max_sessions=2)
        assert await reopened.get_primary_session("owner") == pointer
        assert [x["session_id"] for x in await reopened.list_sessions("owner")] == [sid]
        assert expendable not in {x.session_id for x in store.load_sessions()}
        x = await reopened.create_session("owner")
        y = await reopened.create_session("owner")
        assert {x["session_id"] for x in await reopened.list_sessions("owner")} == {sid, y}
        assert x not in {x.session_id for x in store.load_sessions()}
        one = UIHub(storage=store, max_sessions=1)
        with pytest.raises(SessionCapacityError):
            await one.create_session("owner")
        pin = ProjectPin("project", "a" * 64)
        pinned = await reopened.create_session("member", connected_pin=pin)
        with pytest.raises(PermissionError):
            await reopened.set_primary_session(
                "member",
                pinned,
                expected_revision=None,
                expected_target_history_revision=(await reopened.get_session(pinned))[
                    "history_revision"
                ],
            )
        with pytest.raises(PermissionError):
            store.set_primary_session(
                "member",
                pinned,
                expected_revision=None,
                expected_transcript_revision=store.get_transcript_revision(pinned, "member"),
            )
        assert (await reopened.get_primary_session("member")).session_id is None
        assert reopened.connected_project_pin_now("member", pinned) == pin

    asyncio.run(run())


def test_stale_selection_import_clear_and_storage_prune_fence(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "import.db"
        store = SQLiteUISessionStorage(path)
        client = await start(store)
        try:
            url = "/ui/api/primary-session"
            owner = principal_id_for_email("owner@example.com")
            hub = client.app["ui_hub"]
            target = await hub.create_session(owner)
            old_history = (await hub.get_session(target))["history_revision"]
            exported = await hub.export_sessions(owner)
            await hub.import_sessions(exported, principal_id=owner, mode="merge")
            old = await client.put(
                url,
                headers=OWNER,
                json={
                    "session_id": target,
                    "expected_revision": None,
                    "expected_target_history_revision": old_history,
                },
            )
            assert old.status == 409
            assert (await old.json())["error"]["code"] == "primary_session_conflict"
            assert (await hub.get_primary_session(owner)).session_id is None
            current_history = (await hub.get_session(target))["history_revision"]
            observed_transcript = store.get_transcript_revision(target, owner)
            selected = await client.put(
                url,
                headers=OWNER,
                json={
                    "session_id": target,
                    "expected_revision": None,
                    "expected_target_history_revision": current_history,
                },
            )
            assert selected.status == 200
            pointer = await selected.json()
            # Simulate a retention decision computed before designation:
            # even its still-current transcript token cannot bypass the
            # authoritative pointer check in the deletion transaction.
            assert store.prune_sessions({target: (owner, observed_transcript)}) == []
            assert store.get_primary_session(owner).session_id == target
            await hub.import_sessions(
                await hub.export_sessions(owner), principal_id=owner, mode="merge"
            )
            cleared = await (await client.get(url, headers=OWNER)).json()
            assert cleared["session_id"] is None
            assert cleared["revision"] != pointer["revision"]
            assert target in {x.session_id for x in store.load_sessions()}
            restored_history = (await hub.get_session(target))["history_revision"]
            chosen = await client.put(
                url,
                headers=OWNER,
                json={
                    "session_id": target,
                    "expected_revision": cleared["revision"],
                    "expected_target_history_revision": restored_history,
                },
            )
            assert chosen.status == 200
            unset = await client.put(
                url,
                headers=OWNER,
                json={
                    "session_id": None,
                    "expected_revision": (await chosen.json())["revision"],
                    "expected_target_history_revision": None,
                },
            )
            assert unset.status == 200 and (await unset.json())["session_id"] is None
            assert target in {x.session_id for x in store.load_sessions()}
            # A stale prune cannot delete a changed session even when unprotected.
            assert store.prune_sessions({target: (owner, observed_transcript)}) == []
        finally:
            await client.close()

    asyncio.run(run())


def test_principal_migration_clears_pointer_without_rebinding(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "migration.db")
        hub = UIHub(storage=store)
        target = await hub.create_session("old")
        pointer = await hub.set_primary_session(
            "old",
            target,
            expected_revision=None,
            expected_target_history_revision=(await hub.get_session(target))["history_revision"],
        )
        store.migrate_principals_once(
            migration_id="synthetic-owner-change",
            source_principal_ids=["old"],
            target_principal_id="new",
        )
        old = store.get_primary_session("old")
        new = store.get_primary_session("new")
        assert old.session_id is None and old.revision != pointer.revision
        assert new.session_id is None
        assert store.load_sessions()[0].principal_id == "new"

    asyncio.run(run())


def test_cancelled_designation_serializes_commit_before_quota_creation(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "cancel.db")
        hub = UIHub(storage=store, max_sessions=1)
        sid = await hub.create_session("owner")
        history = (await hub.get_session(sid))["history_revision"]
        entered, release = threading.Event(), threading.Event()
        original = store.set_primary_session

        def gated(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            assert release.wait(5)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(store, "set_primary_session", gated)
            task = asyncio.create_task(
                hub.set_primary_session(
                    "owner", sid, expected_revision=None, expected_target_history_revision=history
                )
            )
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            creation = asyncio.create_task(hub.create_session("owner"))
            await asyncio.sleep(0)
            assert not creation.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(SessionCapacityError):
                await creation
        assert (await hub.get_primary_session("owner")).session_id == sid
        assert [x.session_id for x in store.load_sessions()] == [sid]

    asyncio.run(run())


def test_effects_disabled_primary_read_never_designates(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "readonly.db")
        hub = UIHub(storage=store)
        owner = principal_id_for_email("owner@example.com")
        sid = await hub.create_session(owner)
        pointer = await hub.set_primary_session(
            owner,
            sid,
            expected_revision=None,
            expected_target_history_revision=(await hub.get_session(sid))["history_revision"],
        )
        client = await start(store, effects_disabled=True)
        try:
            url = "/ui/api/primary-session"
            response = await client.get(url, headers=OWNER)
            assert response.status == 200
            assert (await response.json())["session_id"] == sid
            denied = await client.put(
                url,
                headers=OWNER,
                json={
                    "session_id": None,
                    "expected_revision": pointer.revision,
                    "expected_target_history_revision": None,
                },
            )
            assert denied.status == 503
            assert (await denied.json())["error"]["code"] == "effects_disabled"
        finally:
            await client.close()
        assert store.get_primary_session(owner) == pointer

    asyncio.run(run())


@pytest.mark.parametrize("corruption", ["malformed", "dangling", "duplicate", "invalid_unicode"])
def test_corrupt_primary_retention_isolated_from_healthy_principal(
    tmp_path: Path, corruption: str
) -> None:
    import hashlib
    import json

    async def run() -> None:
        path = tmp_path / "corruption.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store)
        owner = principal_id_for_email("owner@example.com")
        member = principal_id_for_email("member@example.com")
        bad_a, bad_b = await hub.create_session(owner), await hub.create_session(owner)
        healthy, expired = await hub.create_session(member), await hub.create_session(member)
        await hub.append_message(bad_a, hub.create_message(role="user", content="preserve A"))
        await hub.append_message(bad_b, hub.create_message(role="user", content="preserve B"))
        key = "primary_session:" + hashlib.sha256(owner.encode()).hexdigest()
        if corruption == "malformed":
            raw = "not-json"
        elif corruption == "dangling":
            raw = json.dumps({"session_id": "missing", "revision": "a" * 32})
        elif corruption == "invalid_unicode":
            raw = json.dumps({"session_id": "\ud800", "revision": "a" * 32})
        else:
            raw = (
                '{"session_id":"'
                + bad_a
                + '","session_id":"'
                + bad_b
                + '","revision":"'
                + "a" * 32
                + '"}'
            )
        with sqlite3.connect(path) as conn:
            conn.execute("INSERT INTO ui_storage_meta (key,value) VALUES (?,?)", (key, raw))
            conn.execute(
                "UPDATE ui_sessions SET updated_at='2024-01-01T00:00:00+00:00' "
                "WHERE session_id IN (?,?,?)",
                (bad_a, bad_b, expired),
            )
        client = await start(store)
        try:
            refused = await client.get("/ui/api/primary-session", headers=OWNER)
            assert refused.status == 503
            assert (await refused.json())["error"]["code"] == "primary_session_unavailable"
            listed = await client.get("/ui/api/sessions", headers=MEMBER)
            assert listed.status == 200
            assert [item["session_id"] for item in (await listed.json())["sessions"]] == [healthy]
            changed = await client.patch(
                f"/ui/api/sessions/{healthy}/title",
                headers=MEMBER,
                json={"title": "Healthy mutation"},
            )
            assert changed.status == 200
            assert {item.session_id for item in store.load_sessions()} == {healthy, bad_a, bad_b}
            assert (
                next(
                    item for item in store.load_sessions() if item.session_id == healthy
                ).title_override
                == "Healthy mutation"
            )
            remaining = await client.get("/ui/api/sessions", headers=OWNER)
            assert remaining.status == 200
            assert {item["session_id"] for item in (await remaining.json())["sessions"]} == {
                bad_a,
                bad_b,
            }
            # Independently computed retention batch cannot delete uncertain-owner originals.
            candidates = {
                sid: (owner, store.get_transcript_revision(sid, owner)) for sid in (bad_a, bad_b)
            }
            assert store.prune_sessions(candidates) == []
            retained = {item.session_id: item for item in store.load_sessions()}
            assert set(retained) == {healthy, bad_a, bad_b}
            assert [message["content"] for message in retained[bad_a].messages] == ["preserve A"]
            assert [message["content"] for message in retained[bad_b].messages] == ["preserve B"]
            with sqlite3.connect(path) as conn:
                assert (
                    conn.execute(
                        "SELECT value FROM ui_storage_meta WHERE key=?", (key,)
                    ).fetchone()[0]
                    == raw
                )
        finally:
            await client.close()

    asyncio.run(run())


def test_retention_read_or_transaction_error_never_erases_sessions(
    tmp_path: Path, monkeypatch
) -> None:
    async def run() -> None:
        path = tmp_path / "failure.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store)
        first = await hub.create_session("owner")
        second = await hub.create_session("owner")
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE ui_sessions SET updated_at='2024-01-01T00:00:00+00:00'")
        reopened = UIHub(storage=store)

        def storage_error(*args, **kwargs):
            raise sqlite3.OperationalError("synthetic storage unavailable")

        # First protect against a failure reading the entire pointer set.
        with monkeypatch.context() as patch:
            patch.setattr(store, "get_retention_primary_sessions", storage_error, raising=False)
            assert {item["session_id"] for item in await reopened.list_sessions("owner")} == {
                first,
                second,
            }
        # Then protect against a failure during the transactional prune.
        with monkeypatch.context() as patch:
            patch.setattr(store, "prune_sessions", storage_error)
            assert {item["session_id"] for item in await reopened.list_sessions("owner")} == {
                first,
                second,
            }
        assert {item.session_id for item in store.load_sessions()} == {first, second}

    asyncio.run(run())


def test_pinned_primary_metadata_fails_closed_and_never_grants_host(tmp_path: Path) -> None:
    import hashlib
    import json

    async def run() -> None:
        path = tmp_path / "pinned-corrupt.db"
        store = SQLiteUISessionStorage(path)
        client = await start(store)
        try:
            hub = client.app["ui_hub"]
            owner = principal_id_for_email("owner@example.com")
            pin = ProjectPin("test-project", "c" * 64)
            pinned = await hub.create_session(owner, connected_pin=pin)
            ordinary = await hub.create_session(owner)
            key = "primary_session:" + hashlib.sha256(owner.encode()).hexdigest()
            raw = json.dumps({"session_id": pinned, "revision": "d" * 32})
            with sqlite3.connect(path) as conn:
                conn.execute("INSERT INTO ui_storage_meta (key,value) VALUES (?,?)", (key, raw))
            url = "/ui/api/primary-session"
            assert (await client.get(url, headers=OWNER)).status == 503
            assert (
                await client.put(
                    url,
                    headers=OWNER,
                    json={
                        "session_id": ordinary,
                        "expected_revision": "d" * 32,
                        "expected_target_history_revision": (await hub.get_session(ordinary))[
                            "history_revision"
                        ],
                    },
                )
            ).status == 503
            assert (
                store.prune_sessions(
                    {
                        sid: (owner, store.get_transcript_revision(sid, owner))
                        for sid in (pinned, ordinary)
                    }
                )
                == []
            )
            assert hub.connected_project_pin_now(owner, pinned) == pin
            assert hub.connected_project_pin_now(owner, ordinary) is None
            assert {s.session_id for s in store.load_sessions()} == {pinned, ordinary}
            assert (await client.get(url, headers=MEMBER)).status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_ordinary_primary_and_pinned_project_remain_distinct_across_prune_restart(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        path = tmp_path / "distinct.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store, max_sessions=3)
        pin = ProjectPin("test-project", "e" * 64)
        ordinary = await hub.create_session("owner")
        pinned = await hub.create_session("owner", connected_pin=pin)
        disposable = await hub.create_session("owner")
        initial = await hub.set_primary_session(
            "owner",
            ordinary,
            expected_revision=None,
            expected_target_history_revision=(await hub.get_session(ordinary))["history_revision"],
        )
        await hub.append_message(ordinary, hub.create_message(role="user", content="synthetic"))
        assert await hub.get_primary_session("owner") == initial
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE ui_sessions SET updated_at='2024-01-01T00:00:00+00:00'")
        reopened = UIHub(storage=SQLiteUISessionStorage(path), max_sessions=2)
        assert {item["session_id"] for item in await reopened.list_sessions("owner")} == {
            ordinary,
            pinned,
        }
        assert disposable not in {s.session_id for s in store.load_sessions()}
        assert await reopened.get_primary_session("owner") == initial
        assert reopened.connected_project_pin_now("owner", ordinary) is None
        assert reopened.connected_project_pin_now("owner", pinned) == pin
        with pytest.raises(SessionCapacityError):
            await reopened.create_session("owner")
        assert (
            store.prune_sessions(
                {pinned: ("owner", store.get_transcript_revision(pinned, "owner"))}
            )
            == []
        )

    asyncio.run(run())


def test_dangling_pointer_never_rebinds_on_new_session_import_or_owner_move(tmp_path: Path) -> None:
    import hashlib
    import json

    from server.ui_session_storage import PrimarySessionUnavailableError

    async def run() -> None:
        path = tmp_path / "dangling-rebind.db"
        store = SQLiteUISessionStorage(path)
        hub = UIHub(storage=store)
        sid = await hub.create_session("owner")
        exported = await hub.export_sessions("owner")
        assert await hub.delete_session(sid)
        key = "primary_session:" + hashlib.sha256(b"owner").hexdigest()
        raw = json.dumps({"session_id": sid, "revision": "f" * 32})
        with sqlite3.connect(path) as conn:
            conn.execute("INSERT INTO ui_storage_meta (key,value) VALUES (?,?)", (key, raw))
        with pytest.raises(PrimarySessionUnavailableError):
            store.get_primary_session("owner")
        await hub.import_sessions(exported, principal_id="owner", mode="merge")
        restored = store.get_primary_session("owner")
        assert restored.session_id is None and restored.revision != "f" * 32
        new_key = "primary_session:" + hashlib.sha256(b"new").hexdigest()
        with sqlite3.connect(path) as conn:
            conn.execute("INSERT INTO ui_storage_meta (key,value) VALUES (?,?)", (new_key, raw))
        with pytest.raises(PrimarySessionUnavailableError):
            store.get_primary_session("new")
        store.migrate_principals_once(
            migration_id="synthetic", source_principal_ids=["owner"], target_principal_id="new"
        )
        moved = store.get_primary_session("new")
        assert moved.session_id is None and moved.revision != "f" * 32

    asyncio.run(run())
