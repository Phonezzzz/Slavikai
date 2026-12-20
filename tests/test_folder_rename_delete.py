"""Folder rename/delete endpoints: principal-scoped, no oracle.

Rename keeps the create invariant (one folder per case-insensitive
name per principal): a collision with a different own folder is a
typed 409, a case-only change of the folder's own name is allowed,
and renaming to the exact current name is a no-op. Delete never
deletes sessions: their folder_id resets to null atomically with
the folder removal, in memory and in storage, so a restart sees
the same state and the freed budget admits a new folder. Foreign,
missing and already-deleted folders answer the identical typed
404 ``folder_not_found``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.desktop_policy import DesktopPolicyStore
from server.http.app import create_app
from server.http.common.request_identity import VerifiedAccessClaims
from server.ui_hub import (
    MAX_FOLDER_NAME_LENGTH,
    FolderCapacityError,
    FolderNameConflictError,
    FolderNameTooLongError,
    UIHub,
)
from server.ui_session_storage import (
    InMemoryUISessionStorage,
    PersistedFolder,
    SQLiteUISessionStorage,
)
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import TEST_API_TOKEN, DummyAgent

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")


def test_rename_own_folder_persists_and_bumps_updated_at() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        hub = UIHub(storage=storage)
        created = await hub.create_folder("Work", OWNER)
        renamed = await hub.rename_folder(str(created["folder_id"]), "  Personal  ", OWNER)
        assert renamed["folder_id"] == created["folder_id"]
        assert renamed["name"] == "Personal"
        assert renamed["created_at"] == created["created_at"]
        assert str(renamed["updated_at"]) >= str(created["updated_at"])
        assert [item["name"] for item in await hub.list_folders(OWNER)] == ["Personal"]
        # Persisted, not only in memory: a fresh hub sees the rename.
        restarted = UIHub(storage=storage)
        assert [item["name"] for item in await restarted.list_folders(OWNER)] == ["Personal"]

    asyncio.run(run())


def test_rename_exact_same_name_is_noop_even_over_long_legacy() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        long_name = "z" * (MAX_FOLDER_NAME_LENGTH + 50)
        storage.save_folder(
            PersistedFolder(
                folder_id="legacy-long",
                name=long_name,
                created_at="2026-01-01T00:00:00+00:00",
                updated_at="2026-01-01T00:00:00+00:00",
                principal_id=OWNER,
            )
        )
        hub = UIHub(storage=storage)
        renamed = await hub.rename_folder("legacy-long", long_name, OWNER)
        assert renamed["name"] == long_name
        assert renamed["updated_at"] == "2026-01-01T00:00:00+00:00"

    asyncio.run(run())


def test_rename_case_only_change_of_own_name_allowed() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        created = await hub.create_folder("Work", OWNER)
        renamed = await hub.rename_folder(str(created["folder_id"]), "WORK", OWNER)
        assert renamed["name"] == "WORK"
        assert len(await hub.list_folders(OWNER)) == 1

    asyncio.run(run())


def test_rename_to_other_own_folder_name_conflicts() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        first = await hub.create_folder("Work", OWNER)
        await hub.create_folder("Personal", OWNER)
        # Case-insensitive collision with a different own folder:
        # refused, and neither folder changes. Returning the other
        # folder (the create duplicate rule) would silently not
        # rename this one.
        with pytest.raises(FolderNameConflictError):
            await hub.rename_folder(str(first["folder_id"]), "personal", OWNER)
        assert {item["name"] for item in await hub.list_folders(OWNER)} == {
            "Work",
            "Personal",
        }
        # The same name under another principal is not a collision.
        member_folder = await hub.create_folder("Member", MEMBER)
        renamed = await hub.rename_folder(str(member_folder["folder_id"]), "Work", MEMBER)
        assert renamed["name"] == "Work"

    asyncio.run(run())


def test_rename_validation_empty_and_too_long() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        created = await hub.create_folder("Work", OWNER)
        folder_id = str(created["folder_id"])
        with pytest.raises(ValueError, match="folder name required"):
            await hub.rename_folder(folder_id, "   ", OWNER)
        with pytest.raises(FolderNameTooLongError):
            await hub.rename_folder(folder_id, "x" * (MAX_FOLDER_NAME_LENGTH + 1), OWNER)
        # At the limit is accepted; the refusals changed nothing.
        at_limit = "x" * MAX_FOLDER_NAME_LENGTH
        renamed = await hub.rename_folder(folder_id, at_limit, OWNER)
        assert renamed["name"] == at_limit

    asyncio.run(run())


def test_rename_foreign_and_missing_indistinguishable() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        created = await hub.create_folder("Work", OWNER)
        with pytest.raises(KeyError, match="folder not found"):
            await hub.rename_folder(str(created["folder_id"]), "Hacked", MEMBER)
        with pytest.raises(KeyError, match="folder not found"):
            await hub.rename_folder("no-such-folder", "Hacked", MEMBER)
        assert [item["name"] for item in await hub.list_folders(OWNER)] == ["Work"]

    asyncio.run(run())


def test_delete_unassigns_sessions_and_keeps_them_alive() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        hub = UIHub(storage=storage)
        folder = await hub.create_folder("Work", OWNER)
        other = await hub.create_folder("Personal", OWNER)
        in_folder = await hub.create_session(OWNER)
        elsewhere = await hub.create_session(OWNER)
        await hub.assign_session_folder(in_folder, str(folder["folder_id"]))
        await hub.assign_session_folder(elsewhere, str(other["folder_id"]))

        result = await hub.delete_folder(str(folder["folder_id"]), OWNER)
        assert result == {"folder_id": folder["folder_id"], "deleted": True}
        assert [item["name"] for item in await hub.list_folders(OWNER)] == ["Personal"]

        sessions = {item["session_id"]: item for item in await hub.list_sessions(OWNER)}
        assert sessions[in_folder]["folder_id"] is None
        assert sessions[elsewhere]["folder_id"] == other["folder_id"]

        # Restart: the folder stays deleted, the session stays
        # alive and unassigned, the other assignment survives.
        restarted = UIHub(storage=storage)
        assert [item["name"] for item in await restarted.list_folders(OWNER)] == ["Personal"]
        restored = {item["session_id"]: item for item in await restarted.list_sessions(OWNER)}
        assert restored[in_folder]["folder_id"] is None
        assert restored[elsewhere]["folder_id"] == other["folder_id"]
        persisted = {item.session_id: item for item in storage.load_sessions()}
        assert persisted[in_folder].folder_id is None

    asyncio.run(run())


def test_delete_foreign_missing_and_repeat_indistinguishable() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        created = await hub.create_folder("Work", OWNER)
        folder_id = str(created["folder_id"])
        with pytest.raises(KeyError, match="folder not found"):
            await hub.delete_folder(folder_id, MEMBER)
        with pytest.raises(KeyError, match="folder not found"):
            await hub.delete_folder("no-such-folder", OWNER)
        # The foreign attempt deleted nothing.
        assert len(await hub.list_folders(OWNER)) == 1
        await hub.delete_folder(folder_id, OWNER)
        # A repeated delete is the same refusal, not a success and
        # not a distinct already-deleted signal.
        with pytest.raises(KeyError, match="folder not found"):
            await hub.delete_folder(folder_id, OWNER)

    asyncio.run(run())


def test_delete_frees_capacity() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage(), max_folders=1)
        created = await hub.create_folder("Work", OWNER)
        with pytest.raises(FolderCapacityError):
            await hub.create_folder("Second", OWNER)
        await hub.delete_folder(str(created["folder_id"]), OWNER)
        replacement = await hub.create_folder("Second", OWNER)
        assert replacement["name"] == "Second"

    asyncio.run(run())


def test_delete_sqlite_restart_consistency(tmp_path: Path) -> None:
    async def run() -> None:
        db_path = tmp_path / "ui.db"
        hub = UIHub(storage=SQLiteUISessionStorage(db_path))
        folder = await hub.create_folder("Work", OWNER)
        session_id = await hub.create_session(OWNER)
        await hub.assign_session_folder(session_id, str(folder["folder_id"]))
        await hub.delete_folder(str(folder["folder_id"]), OWNER)

        restarted = UIHub(storage=SQLiteUISessionStorage(db_path))
        assert await restarted.list_folders(OWNER) == []
        sessions = {item["session_id"]: item for item in await restarted.list_sessions(OWNER)}
        assert sessions[session_id]["folder_id"] is None

    asyncio.run(run())


def test_folder_mutations_refuse_read_only_hub() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        hub = UIHub(storage=storage)
        created = await hub.create_folder("Work", OWNER)
        read_only = UIHub(storage=storage, read_only=True)
        with pytest.raises(RuntimeError, match="read-only"):
            await read_only.create_folder("Second", OWNER)
        with pytest.raises(RuntimeError, match="read-only"):
            await read_only.rename_folder(str(created["folder_id"]), "Renamed", OWNER)
        with pytest.raises(RuntimeError, match="read-only"):
            await read_only.delete_folder(str(created["folder_id"]), OWNER)
        # Nothing was written behind the refusal.
        assert [item["name"] for item in await hub.list_folders(OWNER)] == ["Work"]
        assert len(storage.load_folders()) == 1

    asyncio.run(run())


class _FailingFolderStorage(InMemoryUISessionStorage):
    """Storage whose folder writes fail on demand (negative control)."""

    fail_save = False
    fail_delete = False

    def save_folder(self, folder: PersistedFolder) -> None:
        if self.fail_save:
            raise OSError("disk full")
        super().save_folder(folder)

    def delete_folders(self, folder_ids: object) -> None:
        if self.fail_delete:
            raise OSError("disk full")
        super().delete_folders(folder_ids)  # type: ignore[arg-type]


def test_rename_and_delete_storage_failure_publish_nothing() -> None:
    async def run() -> None:
        storage = _FailingFolderStorage()
        hub = UIHub(storage=storage)
        folder = await hub.create_folder("Work", OWNER)
        folder_id = str(folder["folder_id"])
        session_id = await hub.create_session(OWNER)
        await hub.assign_session_folder(session_id, folder_id)

        storage.fail_save = True
        with pytest.raises(OSError, match="disk full"):
            await hub.rename_folder(folder_id, "Renamed", OWNER)
        storage.fail_save = False
        assert [item["name"] for item in await hub.list_folders(OWNER)] == ["Work"]
        assert storage.load_folders()[0].name == "Work"

        storage.fail_delete = True
        with pytest.raises(OSError, match="disk full"):
            await hub.delete_folder(folder_id, OWNER)
        storage.fail_delete = False
        assert len(await hub.list_folders(OWNER)) == 1
        sessions = {item["session_id"]: item for item in await hub.list_sessions(OWNER)}
        assert sessions[session_id]["folder_id"] == folder_id

        # Retries after the failure are genuine operations.
        renamed = await hub.rename_folder(folder_id, "Renamed", OWNER)
        assert renamed["name"] == "Renamed"
        await hub.delete_folder(folder_id, OWNER)
        assert await hub.list_folders(OWNER) == []

    asyncio.run(run())


def _make_client(tmp_path: Path, storage: InMemoryUISessionStorage) -> TestClient:
    app = create_app(
        agent=DummyAgent(),
        ui_storage=storage,
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            browser_auth_mode="cloudflare",
            cloudflare_access_issuer="https://example.cloudflareaccess.com",
            cloudflare_access_aud="application-aud",
            owner_email="owner@example.com",
        ),
        cloudflare_access_verifier=StubAccessVerifier(
            {
                "owner-token": VerifiedAccessClaims(email="owner@example.com"),
                "member-token": VerifiedAccessClaims(email="member@example.com"),
            }
        ),
        desktop_policy_store=DesktopPolicyStore(tmp_path / "desktop-approvals.json"),
    )
    return TestClient(TestServer(app))


def test_folder_rename_delete_handlers(tmp_path: Path) -> None:
    async def run() -> None:
        client = _make_client(tmp_path, InMemoryUISessionStorage())
        await client.start_server()
        try:
            owner = {"Cf-Access-Jwt-Assertion": "owner-token"}
            member = {"Cf-Access-Jwt-Assertion": "member-token"}

            created = await client.post("/ui/api/folders", headers=owner, json={"name": "Work"})
            assert created.status == 200
            folder_id = (await created.json())["folder"]["folder_id"]
            await client.post("/ui/api/folders", headers=owner, json={"name": "Personal"})

            renamed = await client.patch(
                f"/ui/api/folders/{folder_id}", headers=owner, json={"name": "Archive"}
            )
            assert renamed.status == 200
            assert (await renamed.json())["folder"]["name"] == "Archive"

            # Duplicate of another own folder: typed 409.
            conflict = await client.patch(
                f"/ui/api/folders/{folder_id}", headers=owner, json={"name": "personal"}
            )
            assert conflict.status == 409
            assert (await conflict.json())["error"]["code"] == "folder_name_conflict"

            # Empty / non-string / too-long names: typed 400s, the
            # same class as create.
            for payload, code in [
                ({"name": "   "}, "invalid_request_error"),
                ({"name": 42}, "invalid_request_error"),
                ({}, "invalid_request_error"),
                ({"name": "x" * (MAX_FOLDER_NAME_LENGTH + 1)}, "folder_name_too_long"),
            ]:
                refused = await client.patch(
                    f"/ui/api/folders/{folder_id}", headers=owner, json=payload
                )
                assert refused.status == 400, payload
                assert (await refused.json())["error"]["code"] == code

            # Foreign and missing folders: identical 404 body.
            foreign = await client.patch(
                f"/ui/api/folders/{folder_id}", headers=member, json={"name": "Hacked"}
            )
            missing = await client.patch(
                "/ui/api/folders/no-such-folder", headers=member, json={"name": "Hacked"}
            )
            assert foreign.status == missing.status == 404
            assert await foreign.json() == await missing.json()
            assert (await foreign.json())["error"]["code"] == "folder_not_found"

            # Delete: foreign and missing indistinguishable, own
            # delete succeeds once, the repeat is the same 404.
            foreign_delete = await client.delete(f"/ui/api/folders/{folder_id}", headers=member)
            assert foreign_delete.status == 404
            assert (await foreign_delete.json())["error"]["code"] == "folder_not_found"
            deleted = await client.delete(f"/ui/api/folders/{folder_id}", headers=owner)
            assert deleted.status == 200
            assert await deleted.json() == {"folder_id": folder_id, "deleted": True}
            repeat = await client.delete(f"/ui/api/folders/{folder_id}", headers=owner)
            assert repeat.status == 404
            assert await repeat.json() == await foreign_delete.json()

            listed = await client.get("/ui/api/folders", headers=owner)
            assert [item["name"] for item in (await listed.json())["folders"]] == ["Personal"]
        finally:
            await client.close()

    asyncio.run(run())


def test_folder_rename_delete_gate_contracts(tmp_path: Path) -> None:
    """The new routes sit inside every closed gate class."""

    async def run() -> None:
        client = _make_client(tmp_path, InMemoryUISessionStorage())
        await client.start_server()
        try:
            owner = {"Cf-Access-Jwt-Assertion": "owner-token"}
            created = await client.post("/ui/api/folders", headers=owner, json={"name": "Work"})
            folder_id = (await created.json())["folder"]["folder_id"]

            # Unknown query parameters refuse before the handler:
            # no rename and no delete happen behind them.
            bad_query = await client.patch(
                f"/ui/api/folders/{folder_id}?bogus=1",
                headers=owner,
                json={"name": "Renamed"},
            )
            assert bad_query.status == 400
            assert (await bad_query.json())["error"]["code"] == "unknown_query_parameter"
            bad_query_delete = await client.delete(
                f"/ui/api/folders/{folder_id}?force=true", headers=owner
            )
            assert bad_query_delete.status == 400
            assert (await bad_query_delete.json())["error"]["code"] == "unknown_query_parameter"

            # DELETE is bodyless: a declared body refuses typed and
            # the folder survives.
            with_body = await client.delete(
                f"/ui/api/folders/{folder_id}", headers=owner, json={"force": True}
            )
            assert with_body.status == 400
            assert (await with_body.json())["error"]["code"] == "unexpected_body"

            # PATCH reads a strict JSON object body: malformed JSON
            # and a non-object body refuse before any rename.
            malformed = await client.patch(
                f"/ui/api/folders/{folder_id}",
                headers={**owner, "Content-Type": "application/json"},
                data=b"{not json",
            )
            assert malformed.status == 400
            non_object = await client.patch(
                f"/ui/api/folders/{folder_id}", headers=owner, json=["name"]
            )
            assert non_object.status == 400

            listed = await client.get("/ui/api/folders", headers=owner)
            assert [item["name"] for item in (await listed.json())["folders"]] == ["Work"]
        finally:
            await client.close()

    asyncio.run(run())
