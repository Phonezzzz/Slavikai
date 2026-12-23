"""Bounded session workspace root: the root is persisted and
returned whole in every session snapshot and export, so a new root
is capped like a session file path (4096, PATH_MAX). Transfer
import already cleared the root, but the hub write, direct import
and restore stored any string whole. Refusal is typed, never
truncation (a truncated path would select a different directory);
foreign/absent sessions stay indistinguishable even for an
oversize root, a legacy oversize root stays readable with a no-op
re-set, and import/restore drop an oversize root whole, failing
closed to the principal fallback.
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
    MAX_SESSION_FILE_PATH_CHARS,
    MAX_WORKSPACE_ROOT_CHARS,
    UIHub,
    WorkspaceRootTooLongError,
)
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")
STAMP = "2026-01-01T00:00:00+00:00"
OVERSIZE = "/" + "a" * MAX_WORKSPACE_ROOT_CHARS


def _persisted(workspace_root: str | None) -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        principal_id=OWNER,
        created_at=STAMP,
        updated_at=STAMP,
        status="ok",
        decision=None,
        messages=[],
        output_text=None,
        output_updated_at=None,
        files=[],
        artifacts=[],
        artifact_tombstones=[],
        workspace_root=workspace_root,
        policy_profile="index",
        yolo_armed=False,
        yolo_armed_at=None,
        tools_state={},
        mode="ask",
        active_plan=None,
        active_task=None,
        auto_state=None,
        run_stop=None,
        plan_cancel=None,
    )


def test_workspace_root_cap_mirrors_session_file_path() -> None:
    assert MAX_WORKSPACE_ROOT_CHARS == MAX_SESSION_FILE_PATH_CHARS == 4096
    assert len(OVERSIZE) == MAX_WORKSPACE_ROOT_CHARS + 1


def test_own_root_at_cap_ok_over_cap_refused_without_mutation() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        incarnation = hub._sessions[sid].incarnation_id
        at_cap = "/" + "a" * (MAX_WORKSPACE_ROOT_CHARS - 1)
        await hub.set_workspace_root(
            sid, at_cap, principal_id=OWNER, expected_incarnation=incarnation
        )
        assert await hub.get_workspace_root(sid) == at_cap
        with pytest.raises(WorkspaceRootTooLongError):
            await hub.set_workspace_root(
                sid, OVERSIZE, principal_id=OWNER, expected_incarnation=incarnation
            )
        assert await hub.get_workspace_root(sid) == at_cap
        exported = await hub.export_sessions(OWNER)
        assert exported[0].workspace_root == at_cap
        # Clearing always succeeds, even from an at-cap root.
        await hub.set_workspace_root(
            sid, None, principal_id=OWNER, expected_incarnation=incarnation
        )
        assert await hub.get_workspace_root(sid) is None

    asyncio.run(run())


def test_foreign_and_absent_oversize_root_stay_missing() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        incarnation = hub._sessions[sid].incarnation_id
        with pytest.raises(KeyError):
            await hub.set_workspace_root(
                sid, OVERSIZE, principal_id=MEMBER, expected_incarnation=incarnation
            )
        with pytest.raises(KeyError):
            await hub.set_workspace_root(
                "absent", OVERSIZE, principal_id=OWNER, expected_incarnation=incarnation
            )
        assert await hub.get_workspace_root(sid) is None
        assert "absent" not in hub._sessions

    asyncio.run(run())


def test_legacy_oversize_root_readable_noop_ok_new_refused() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        legacy = "/" + "z" * (MAX_WORKSPACE_ROOT_CHARS + 50)
        hub._sessions[sid].workspace_root = legacy
        incarnation = hub._sessions[sid].incarnation_id
        await hub.set_workspace_root(
            sid, legacy, principal_id=OWNER, expected_incarnation=incarnation
        )
        assert await hub.get_workspace_root(sid) == legacy
        with pytest.raises(WorkspaceRootTooLongError):
            await hub.set_workspace_root(
                sid, OVERSIZE, principal_id=OWNER, expected_incarnation=incarnation
            )
        assert await hub.get_workspace_root(sid) == legacy
        await hub.set_workspace_root(
            sid, "/tmp/project", principal_id=OWNER, expected_incarnation=incarnation
        )
        assert await hub.get_workspace_root(sid) == "/tmp/project"

    asyncio.run(run())


def test_legacy_path_oversize_creates_no_session() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        with pytest.raises(WorkspaceRootTooLongError):
            await hub.set_workspace_root("ghost", OVERSIZE)
        assert "ghost" not in hub._sessions
        await hub.set_workspace_root("ghost", "/tmp/project")
        assert await hub.get_workspace_root("ghost") == "/tmp/project"
        # An in-bound clearing write still materializes the legacy
        # absent session (boot relies on it); only a refused
        # oversize write creates nothing.
        await hub.set_workspace_root("ghost-clear", None)
        assert "ghost-clear" in hub._sessions

    asyncio.run(run())


def test_policy_result_is_bounded_too() -> None:
    async def run() -> None:
        hub = UIHub(
            storage=InMemoryUISessionStorage(),
            workspace_root_policy=lambda _principal, _selected: OVERSIZE,
        )
        sid = await hub.create_session(OWNER)
        with pytest.raises(WorkspaceRootTooLongError):
            await hub.set_workspace_root(sid, "/tmp/project", principal_id=OWNER)
        assert hub._sessions[sid].workspace_root is None

    asyncio.run(run())


def test_import_oversize_root_not_carried() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.import_sessions([_persisted(OVERSIZE)], principal_id=OWNER, mode="merge")
        assert hub._sessions["s1"].workspace_root is None
        at_cap = "/" + "a" * (MAX_WORKSPACE_ROOT_CHARS - 1)
        await hub.import_sessions([_persisted(at_cap)], principal_id=OWNER, mode="merge")
        assert hub._sessions["s1"].workspace_root == at_cap

    asyncio.run(run())


def test_restore_oversize_root_not_resurrected() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        storage.save_session(_persisted(OVERSIZE))
        hub = UIHub(storage=storage)
        assert hub._sessions["s1"].workspace_root is None
        at_cap = "/" + "a" * (MAX_WORKSPACE_ROOT_CHARS - 1)
        storage2 = InMemoryUISessionStorage()
        storage2.save_session(_persisted(at_cap))
        hub2 = UIHub(storage=storage2)
        assert hub2._sessions["s1"].workspace_root == at_cap

    asyncio.run(run())


def test_workspace_root_select_oversize_refused_without_echo(tmp_path: Path) -> None:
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
                "/ui/api/workspace/root/select",
                headers={**headers, "X-Session-Id": sid},
                json={"root_path": OVERSIZE},
            )
            assert too_long.status == 400
            payload = await too_long.json()
            assert OVERSIZE not in str(payload)
            assert hub._sessions[sid].workspace_root is None
            # Gemini finding on PR #662: a policy returning no
            # candidate refuses typed 400, not an unhandled 500.
            hub._workspace_root_policy = lambda owner, root: None
            refused = await client.post(
                "/ui/api/workspace/root/select",
                headers={**headers, "X-Session-Id": sid},
                json={"root_path": str(tmp_path)},
            )
            assert refused.status == 400
            assert hub._sessions[sid].workspace_root is None
        finally:
            await client.close()

    asyncio.run(run())


def test_resolve_and_browse_oversize_refused_typed(tmp_path: Path) -> None:
    from server.http.common.workspace_paths import (
        browse_directories,
        resolve_workspace_root_candidate,
    )

    with pytest.raises(ValueError, match="слишком длинный"):
        resolve_workspace_root_candidate(OVERSIZE, policy_profile="yolo", workspace_root=tmp_path)
    with pytest.raises(ValueError, match="слишком длинный"):
        browse_directories(OVERSIZE, policy_profile="yolo", workspace_root=tmp_path)


def test_legacy_absent_root_write_uses_hub_legacy_principal() -> None:
    """Gemini finding on PR #662: with a custom legacy_principal_id
    the workspace-root policy and the materialized legacy session
    must name that principal, not the DEFAULT_LEGACY_PRINCIPAL_ID
    literal restored sessions are normalized away from."""

    async def run() -> None:
        seen: list[str] = []

        def policy(owner: str, root: str) -> str:
            seen.append(owner)
            return root

        hub = UIHub(
            storage=InMemoryUISessionStorage(),
            legacy_principal_id="owner-1",
            workspace_root_policy=policy,
        )
        await hub.set_workspace_root("legacy-sid", "/tmp/work")
        assert seen == ["owner-1"]
        assert hub._sessions["legacy-sid"].principal_id == "owner-1"
        assert hub._sessions["legacy-sid"].workspace_root == "/tmp/work"

    asyncio.run(run())


def test_resolve_candidate_uses_stripped_path_and_refuses_non_string(tmp_path: Path) -> None:
    """Gemini finding on PR #662: the length check judged the
    stripped path while Path() used the raw one, so a padded
    valid root was refused as missing; a non-string must refuse
    typed instead of raising AttributeError on strip."""
    from server.http.common.workspace_paths import resolve_workspace_root_candidate

    resolved = resolve_workspace_root_candidate(
        f"  {tmp_path}  ", policy_profile="yolo", workspace_root=tmp_path
    )
    assert resolved == tmp_path.resolve()
    with pytest.raises(ValueError):
        resolve_workspace_root_candidate(
            None,  # type: ignore[arg-type]
            policy_profile="yolo",
            workspace_root=tmp_path,
        )
    for blank in ("", "   "):
        with pytest.raises(ValueError):
            resolve_workspace_root_candidate(blank, policy_profile="yolo", workspace_root=tmp_path)


def test_absent_root_write_with_principal_creates_owned_session() -> None:
    """Gemini finding on PR #662: an absent-session root write with
    an explicit principal_id must materialize the session under
    that principal (and judge policy for it), not silently under
    the legacy principal."""

    async def run() -> None:
        seen: list[str] = []

        def policy(owner: str, root: str) -> str:
            seen.append(owner)
            return root

        hub = UIHub(
            storage=InMemoryUISessionStorage(),
            legacy_principal_id="owner-1",
            workspace_root_policy=policy,
        )
        await hub.set_workspace_root("member-sid", "/tmp/work", principal_id=MEMBER)
        assert seen == [MEMBER]
        assert hub._sessions["member-sid"].principal_id == MEMBER

    asyncio.run(run())


def test_browse_directories_refuses_non_string_typed(tmp_path: Path) -> None:
    """Gemini finding on PR #662, sibling of the candidate check:
    browse_directories must refuse a non-string typed instead of
    raising AttributeError on strip."""
    from server.http.common.workspace_paths import browse_directories

    with pytest.raises(ValueError):
        browse_directories(
            None,  # type: ignore[arg-type]
            policy_profile="yolo",
            workspace_root=tmp_path,
        )


def test_legacy_absent_clear_persists_created_session() -> None:
    """Gemini finding on PR #662: a legacy absent-session write
    with root None materializes the session in memory; the no-op
    early return must not skip persistence, or the session is
    lost on restart."""

    async def run() -> None:
        storage = InMemoryUISessionStorage()
        hub = UIHub(storage=storage, legacy_principal_id="owner-1")
        await hub.set_workspace_root("ghost-clear", None)
        assert "ghost-clear" in hub._sessions
        persisted = storage.load_sessions()
        assert any(s.session_id == "ghost-clear" for s in persisted)

    asyncio.run(run())
