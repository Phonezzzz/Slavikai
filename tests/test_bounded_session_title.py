"""Bounded session title: title_override is persisted and returned
whole in every session list, so a rename is capped like a folder
name. Refusal is typed, never truncation; foreign/absent sessions
stay indistinguishable (404/KeyError) even for an oversize title,
and a legacy oversize title stays readable with a no-op rename.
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
from server.ui_hub import MAX_SESSION_TITLE_LENGTH, SessionTitleTooLongError, UIHub
from server.ui_session_storage import InMemoryUISessionStorage
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")


def test_title_cap_mirrors_folder_name() -> None:
    assert MAX_SESSION_TITLE_LENGTH == 200


def test_own_title_at_cap_ok_over_cap_refused_without_mutation() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        at_cap = "x" * MAX_SESSION_TITLE_LENGTH
        result = await hub.set_session_title(sid, f"  {at_cap}  ", principal_id=OWNER)
        assert result["title"] == at_cap
        with pytest.raises(SessionTitleTooLongError):
            await hub.set_session_title(
                sid, "y" * (MAX_SESSION_TITLE_LENGTH + 1), principal_id=OWNER
            )
        listed = await hub.list_sessions(OWNER)
        assert listed[0]["title"] == at_cap

    asyncio.run(run())


def test_foreign_and_absent_oversize_title_stay_missing() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        oversize = "x" * (MAX_SESSION_TITLE_LENGTH + 1)
        incarnation = hub._sessions[sid].incarnation_id
        with pytest.raises(KeyError):
            await hub.set_session_title(
                sid, oversize, principal_id=MEMBER, expected_incarnation=incarnation
            )
        with pytest.raises(KeyError):
            await hub.set_session_title("absent", oversize, principal_id=OWNER)

    asyncio.run(run())


def test_legacy_oversize_title_readable_and_noop_rename_ok() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        legacy = "z" * (MAX_SESSION_TITLE_LENGTH + 50)
        hub._sessions[sid].title_override = legacy
        result = await hub.set_session_title(sid, legacy, principal_id=OWNER)
        assert result["title"] == legacy
        assert (await hub.list_sessions(OWNER))[0]["title"] == legacy
        renamed = await hub.set_session_title(sid, "short", principal_id=OWNER)
        assert renamed["title"] == "short"

    asyncio.run(run())


def test_title_handler_typed_refusal_and_foreign_404(tmp_path: Path) -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="test-token",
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
            sid = await hub.create_session(OWNER)
            owner_headers = {"Cf-Access-Jwt-Assertion": "owner-token"}
            member_headers = {"Cf-Access-Jwt-Assertion": "member-token"}
            oversize = "x" * (MAX_SESSION_TITLE_LENGTH + 1)

            too_long = await client.patch(
                f"/ui/api/sessions/{sid}/title",
                headers=owner_headers,
                json={"title": oversize},
            )
            assert too_long.status == 400
            payload = await too_long.json()
            assert payload["error"]["code"] == "session_title_too_long"
            assert str(MAX_SESSION_TITLE_LENGTH) in payload["error"]["message"]

            foreign = await client.patch(
                f"/ui/api/sessions/{sid}/title",
                headers=member_headers,
                json={"title": oversize},
            )
            assert foreign.status == 404
            assert (await foreign.json())["error"]["code"] == "session_not_found"

            absent = await client.patch(
                "/ui/api/sessions/absent/title",
                headers=owner_headers,
                json={"title": oversize},
            )
            assert absent.status == 404
            assert (await absent.json())["error"]["code"] == "session_not_found"

            ok = await client.patch(
                f"/ui/api/sessions/{sid}/title",
                headers=owner_headers,
                json={"title": "x" * MAX_SESSION_TITLE_LENGTH},
            )
            assert ok.status == 200
        finally:
            await client.close()

    asyncio.run(run())
