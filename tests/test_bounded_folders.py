"""Bounded UI folders: per-principal and instance-wide folder budgets
plus a folder-name length bound, mirroring the session caps.

Refusals are typed and never evict: a duplicate name at the cap still
returns the existing folder, a foreign principal's folders count only
toward the total, and folders restored over budget keep listing and
accepting session assignment while new creations refuse.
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
    DEFAULT_MAX_FOLDERS,
    DEFAULT_MAX_TOTAL_FOLDERS,
    MAX_FOLDER_NAME_LENGTH,
    FolderCapacityError,
    FolderNameTooLongError,
    UIHub,
)
from server.ui_session_storage import InMemoryUISessionStorage, PersistedFolder
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")


def test_folder_budget_defaults_mirror_session_caps() -> None:
    assert DEFAULT_MAX_FOLDERS == 200
    assert DEFAULT_MAX_TOTAL_FOLDERS == 1000
    assert MAX_FOLDER_NAME_LENGTH == 200


def test_per_principal_folder_cap_refuses_new_without_evicting() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage(), max_folders=2)
        first = await hub.create_folder("one", OWNER)
        await hub.create_folder("two", OWNER)
        with pytest.raises(FolderCapacityError):
            await hub.create_folder("three", OWNER)
        names = {item["name"] for item in await hub.list_folders(OWNER)}
        assert names == {"one", "two"}
        assert first["folder_id"] in {item["folder_id"] for item in await hub.list_folders(OWNER)}

    asyncio.run(run())


def test_duplicate_name_at_cap_returns_existing_folder() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage(), max_folders=1)
        created = await hub.create_folder("Work", OWNER)
        # Case-insensitive duplicate at the cap is idempotent, not a
        # capacity refusal.
        again = await hub.create_folder("work", OWNER)
        assert again["folder_id"] == created["folder_id"]
        assert len(await hub.list_folders(OWNER)) == 1

    asyncio.run(run())


def test_foreign_principal_not_blocked_by_others_per_principal_cap() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage(), max_folders=1)
        await hub.create_folder("owner folder", OWNER)
        with pytest.raises(FolderCapacityError):
            await hub.create_folder("owner second", OWNER)
        # The owner's full per-principal budget does not block the
        # member, and the same name is a distinct folder per principal.
        member_folder = await hub.create_folder("owner folder", MEMBER)
        assert member_folder["name"] == "owner folder"
        assert len(await hub.list_folders(MEMBER)) == 1

    asyncio.run(run())


def test_total_folder_cap_counts_all_principals() -> None:
    async def run() -> None:
        hub = UIHub(
            storage=InMemoryUISessionStorage(),
            max_folders=10,
            max_total_folders=2,
        )
        await hub.create_folder("owner one", OWNER)
        await hub.create_folder("owner two", OWNER)
        # Member is under the per-principal cap but the instance-wide
        # budget is full: refused, and nobody is evicted.
        with pytest.raises(FolderCapacityError):
            await hub.create_folder("member one", MEMBER)
        assert len(await hub.list_folders(OWNER)) == 2
        assert await hub.list_folders(MEMBER) == []
        # A duplicate at the total cap still returns the existing folder.
        duplicate = await hub.create_folder("OWNER ONE", OWNER)
        assert duplicate["name"] == "owner one"

    asyncio.run(run())


def test_folder_name_length_boundary() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        at_limit = "x" * MAX_FOLDER_NAME_LENGTH
        created = await hub.create_folder(f"  {at_limit}  ", OWNER)
        assert created["name"] == at_limit
        with pytest.raises(FolderNameTooLongError):
            await hub.create_folder("y" * (MAX_FOLDER_NAME_LENGTH + 1), OWNER)
        # The refusal created nothing.
        assert len(await hub.list_folders(OWNER)) == 1

    asyncio.run(run())


def test_restore_over_cap_keeps_folders_and_refuses_new() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        long_name = "z" * (MAX_FOLDER_NAME_LENGTH + 50)
        for index, name in enumerate(["legacy one", "legacy two", long_name]):
            storage.save_folder(
                PersistedFolder(
                    folder_id=f"legacy-{index}",
                    name=name,
                    created_at="2026-01-01T00:00:00+00:00",
                    updated_at="2026-01-01T00:00:00+00:00",
                    principal_id=OWNER,
                )
            )
        hub = UIHub(storage=storage, max_folders=2, max_total_folders=2)
        # Restore deletes/evicts nothing, even over both budgets and
        # with a legacy over-long name.
        listed = await hub.list_folders(OWNER)
        assert {item["folder_id"] for item in listed} == {
            "legacy-0",
            "legacy-1",
            "legacy-2",
        }
        assert len(storage.load_folders()) == 3
        # New creation over budget refuses; duplicates (including the
        # legacy over-long name) stay idempotent.
        with pytest.raises(FolderCapacityError):
            await hub.create_folder("brand new", OWNER)
        duplicate = await hub.create_folder("LEGACY ONE", OWNER)
        assert duplicate["folder_id"] == "legacy-0"
        long_duplicate = await hub.create_folder(long_name, OWNER)
        assert long_duplicate["folder_id"] == "legacy-2"
        # Assigning a session to an over-cap folder still works.
        session_id = await hub.create_session(OWNER)
        assigned = await hub.assign_session_folder(session_id, "legacy-1")
        assert assigned["folder_id"] == "legacy-1"

    asyncio.run(run())


def test_folder_create_handler_typed_refusals(tmp_path: Path) -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="api-test-token",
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
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            hub = client.app["ui_hub"]
            hub._max_folders = 1
            owner_headers = {"Cf-Access-Jwt-Assertion": "owner-token"}
            member_headers = {"Cf-Access-Jwt-Assertion": "member-token"}

            created = await client.post(
                "/ui/api/folders", headers=owner_headers, json={"name": "Work"}
            )
            assert created.status == 200

            over_cap = await client.post(
                "/ui/api/folders", headers=owner_headers, json={"name": "Second"}
            )
            assert over_cap.status == 503
            assert (await over_cap.json())["error"]["code"] == "folder_capacity_exceeded"

            # Duplicate at the cap over HTTP returns the existing folder.
            duplicate = await client.post(
                "/ui/api/folders", headers=owner_headers, json={"name": "work"}
            )
            assert duplicate.status == 200
            assert (await duplicate.json())["folder"]["folder_id"] == (await created.json())[
                "folder"
            ]["folder_id"]

            # The member is not blocked by the owner's per-principal cap.
            member_created = await client.post(
                "/ui/api/folders", headers=member_headers, json={"name": "Second"}
            )
            assert member_created.status == 200

            too_long = await client.post(
                "/ui/api/folders",
                headers=member_headers,
                json={"name": "x" * (MAX_FOLDER_NAME_LENGTH + 1)},
            )
            assert too_long.status == 400
            too_long_payload = await too_long.json()
            assert too_long_payload["error"]["code"] == "folder_name_too_long"
            assert str(MAX_FOLDER_NAME_LENGTH) in too_long_payload["error"]["message"]
        finally:
            await client.close()

    asyncio.run(run())
