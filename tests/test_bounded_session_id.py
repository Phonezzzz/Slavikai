"""Bounded session id: a client-supplied id is persisted as the
storage key and echoed whole in every session payload, list, export
and response header, so a new id is capped like a message id (256;
the server-generated id is a 32-char uuid hex). Refusal is typed,
never truncation -- a truncated id would name a different session.
An existing own legacy oversize session stays readable, a foreign
one stays missing, and import/transfer refuse oversize whole
without touching existing sessions.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.desktop_policy import DesktopPolicyStore
from server.http.app import create_app
from server.http.common.request_identity import VerifiedAccessClaims
from server.http.common.session_transfer import _parse_imported_session
from server.ui_hub import MAX_SESSION_ID_LENGTH, SessionIdTooLongError, UIHub
from server.ui_session_storage import InMemoryUISessionStorage
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")
OVERSIZE = "s" * (MAX_SESSION_ID_LENGTH + 1)


def test_at_cap_ok_over_cap_refused_without_creation() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        at_cap = "s" * MAX_SESSION_ID_LENGTH
        assert await hub.get_or_create_session(at_cap, principal_id=OWNER) == at_cap
        with pytest.raises(SessionIdTooLongError):
            await hub.get_or_create_session(OVERSIZE, principal_id=OWNER)
        assert OVERSIZE not in hub._sessions

    asyncio.run(run())


def test_foreign_oversize_stays_missing_own_legacy_readable() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        legacy = "z" * (MAX_SESSION_ID_LENGTH + 50)
        assert await hub.get_or_create_session("seed", principal_id=OWNER) == "seed"
        hub._sessions[legacy] = hub._sessions.pop("seed")
        # Own legacy oversize: readable, returned as-is.
        assert await hub.get_or_create_session(legacy, principal_id=OWNER) == legacy
        # Foreign: indistinguishable missing, no length oracle.
        with pytest.raises(PermissionError):
            await hub.get_or_create_session(legacy, principal_id=MEMBER)
        # Absent oversize for the member: typed refusal, no creation.
        with pytest.raises(SessionIdTooLongError):
            await hub.get_or_create_session(OVERSIZE, principal_id=MEMBER)
        assert OVERSIZE not in hub._sessions
        # Legacy stays deletable.
        assert await hub.delete_session(legacy)

    asyncio.run(run())


def test_legacy_ghost_write_oversize_creates_no_session() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        with pytest.raises(SessionIdTooLongError):
            await hub.set_session_model(OVERSIZE, "local", "model-1")
        assert OVERSIZE not in hub._sessions
        with pytest.raises(SessionIdTooLongError):
            await hub.set_session_tools_state(OVERSIZE, tools_state={"shell": True})
        assert OVERSIZE not in hub._sessions

    asyncio.run(run())


def test_import_oversize_refused_whole_existing_untouched() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        exported = (await hub.export_sessions(OWNER))[0]
        with pytest.raises(SessionIdTooLongError):
            await hub.import_sessions(
                [replace(exported, session_id=OVERSIZE)],
                principal_id=OWNER,
                mode="replace",
            )
        assert sid in hub._sessions
        assert OVERSIZE not in hub._sessions
        # At-cap import still works.
        at_cap = "i" * MAX_SESSION_ID_LENGTH
        imported = await hub.import_sessions(
            [replace(exported, session_id=at_cap)], principal_id=OWNER, mode="merge"
        )
        assert imported == 1
        assert at_cap in hub._sessions

    asyncio.run(run())


def test_transfer_parse_oversize_is_invalid_record() -> None:
    def parse(session_id: str) -> object:
        return _parse_imported_session(
            {"session_id": session_id, "messages": []},
            principal_id=OWNER,
            normalize_policy_profile_fn=lambda _v: "sandbox",
            normalize_tools_state_payload_fn=lambda _v: {},
            normalize_mode_value_fn=lambda _v: "ask",
            normalize_plan_payload_fn=lambda _v: None,
            normalize_task_payload_fn=lambda _v: None,
            normalize_auto_state_fn=lambda _v: None,
        )

    assert parse(OVERSIZE) is None
    assert parse("s" * MAX_SESSION_ID_LENGTH) is not None


def test_http_import_oversize_session_id_400_without_echo(tmp_path: Path) -> None:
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
                {"owner-token": VerifiedAccessClaims(email="owner@example.com")}
            ),
            desktop_policy_store=DesktopPolicyStore(tmp_path / "desktop-approvals.json"),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            headers = {"Cf-Access-Jwt-Assertion": "owner-token"}
            response = await client.post(
                "/ui/api/settings/chats/import",
                headers=headers,
                json={"sessions": [{"session_id": OVERSIZE, "messages": []}], "mode": "merge"},
            )
            assert response.status == 400
            payload = await response.json()
            assert payload["error"]["code"] == "invalid_request_error"
            assert OVERSIZE not in str(payload)
            assert OVERSIZE not in client.app["ui_hub"]._sessions
        finally:
            await client.close()

    asyncio.run(run())
