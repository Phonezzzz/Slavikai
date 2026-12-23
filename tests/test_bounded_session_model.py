"""Bounded session model id: the id is persisted, returned whole in
session payloads and broadcast in session.model events, so a new id
is capped like a catalog model id (512). Manual entry for a custom
provider whose catalog is unavailable bypasses the catalog check, so
the bound lives at the hub write and at both HTTP ingresses. Refusal
is typed, never truncation; foreign/absent sessions stay
indistinguishable even for an oversize id, and a legacy oversize id
stays readable with a no-op re-set (runtime override sync).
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
from server.http.common.ui_settings import MODEL_ID_MAX_CHARS
from server.ui_hub import (
    MAX_SESSION_MODEL_ID_LENGTH,
    SessionModelIdTooLongError,
    UIHub,
)
from server.ui_session_storage import InMemoryUISessionStorage
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")
OVERSIZE = "m" * (MAX_SESSION_MODEL_ID_LENGTH + 1)


def test_model_id_cap_mirrors_catalog() -> None:
    assert MAX_SESSION_MODEL_ID_LENGTH == MODEL_ID_MAX_CHARS == 512


def test_own_model_at_cap_ok_over_cap_refused_without_mutation() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        incarnation = hub._sessions[sid].incarnation_id
        at_cap = "m" * MAX_SESSION_MODEL_ID_LENGTH
        assert await hub.set_session_model(
            sid, "local", at_cap, principal_id=OWNER, expected_incarnation=incarnation
        )
        with pytest.raises(SessionModelIdTooLongError):
            await hub.set_session_model(
                sid, "local", OVERSIZE, principal_id=OWNER, expected_incarnation=incarnation
            )
        assert (await hub.get_session_model(sid)) == {"provider": "local", "model": at_cap}
        exported = await hub.export_sessions(OWNER)
        assert exported[0].model_id == at_cap

    asyncio.run(run())


def test_foreign_and_absent_oversize_model_stay_missing() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        incarnation = hub._sessions[sid].incarnation_id
        assert not await hub.set_session_model(
            sid, "local", OVERSIZE, principal_id=MEMBER, expected_incarnation=incarnation
        )
        assert not await hub.set_session_model(
            "absent", "local", OVERSIZE, principal_id=OWNER, expected_incarnation=incarnation
        )
        assert await hub.get_session_model(sid) is None
        assert "absent" not in hub._sessions

    asyncio.run(run())


def test_legacy_oversize_model_readable_noop_ok_new_refused() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        legacy = "z" * (MAX_SESSION_MODEL_ID_LENGTH + 50)
        hub._sessions[sid].model_provider = "local"
        hub._sessions[sid].model_id = legacy
        incarnation = hub._sessions[sid].incarnation_id
        # No-op re-set: the runtime override sync relies on it.
        assert await hub.set_session_model(
            sid, "local", legacy, principal_id=OWNER, expected_incarnation=incarnation
        )
        assert (await hub.get_session_model(sid)) == {"provider": "local", "model": legacy}
        with pytest.raises(SessionModelIdTooLongError):
            await hub.set_session_model(
                sid, "local", OVERSIZE, principal_id=OWNER, expected_incarnation=incarnation
            )
        assert await hub.set_session_model(
            sid, "local", "short", principal_id=OWNER, expected_incarnation=incarnation
        )

    asyncio.run(run())


def test_legacy_path_oversize_creates_no_session() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        with pytest.raises(SessionModelIdTooLongError):
            await hub.set_session_model("ghost", "local", OVERSIZE)
        assert "ghost" not in hub._sessions

    asyncio.run(run())


def test_model_handler_typed_refusal_before_catalog(tmp_path: Path) -> None:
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
            hub = client.app["ui_hub"]
            sid = await hub.create_session(OWNER)
            headers = {"Cf-Access-Jwt-Assertion": "owner-token"}
            too_long = await client.post(
                "/ui/api/session-model",
                headers={**headers, "X-Session-Id": sid},
                json={"provider": "local", "model": OVERSIZE},
            )
            assert too_long.status == 400
            payload = await too_long.json()
            assert payload["error"]["code"] == "model_id_too_long"
            assert OVERSIZE not in str(payload)
            assert await hub.get_session_model(sid) is None
        finally:
            await client.close()

    asyncio.run(run())
