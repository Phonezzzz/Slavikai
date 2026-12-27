"""E08 effects-disabled boot: restored-state verification mode.

The mode is a strict env opt-in. Read surfaces serve the restored
state; every mutation/effect route class is refused with a typed
503 before its handler runs; startup recovery (UI session-end
rewrite, principal migration, task-run recovery marking, workspace
qualification, bridge clients) does not run; auth boundaries are
exactly the normal boot's.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig, resolve_effects_disabled
from core.bridge_effect_store import BridgeEffectStore
from core.desktop_policy import DesktopPolicyStore
from core.task_run_storage import RunScope, RunState, TaskRunStore, open_task_run_server
from server.http import app as http_app
from server.http.common.auth import (
    UI_AUTH_COOKIE,
    _principal_id_from_token,
    _ui_auth_cookie_value,
)
from server.http.effects_gate import EFFECT_ROUTES, READ_ROUTES
from server.ui_hub import DEFAULT_SESSION_TTL_SECONDS, UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

TEST_API_TOKEN = "effects-disabled-test-token"
SEEDED_SESSION_ID = "restored-session-1"


class _StubAgent:
    pass


def _seed_timestamps() -> tuple[str, str]:
    """Fresh (created_at, updated_at) for a restored-session seed.

    A fixed calendar date is a time bomb: the normal boot prunes
    sessions older than DEFAULT_SESSION_TTL_SECONDS on create/list,
    so a hard-coded seed silently expires a week after it is written
    and the effects-enabled boot test starts failing on a date, not
    on a code change. The seed must stay fresh relative to now; the
    TTL cleanup itself is production behaviour and stays tested
    explicitly below.
    """
    now = datetime.now(timezone.utc)  # noqa: UP017
    return (
        (now - timedelta(hours=1)).isoformat(),
        (now - timedelta(minutes=55)).isoformat(),
    )


def _seeded_storage(principal_id: str) -> InMemoryUISessionStorage:
    storage = InMemoryUISessionStorage()
    created_at, updated_at = _seed_timestamps()
    storage.save_session(
        PersistedSession(
            session_id=SEEDED_SESSION_ID,
            created_at=created_at,
            updated_at=updated_at,
            status="idle",
            decision=None,
            messages=[
                {
                    "id": "m1",
                    "role": "user",
                    "content": "restored hello",
                    "lane": "chat",
                }
            ],
            principal_id=principal_id,
        )
    )
    return storage


def _make_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    effects_disabled: bool,
    auth_config: HttpAuthConfig | None = None,
    storage: InMemoryUISessionStorage | None = None,
) -> web.Application:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    monkeypatch.delenv("SLAVIK_EFFECTS_DISABLED", raising=False)
    owner_principal = _principal_id_from_token(TEST_API_TOKEN)
    return http_app.create_app(
        agent=cast(http_app.AgentProtocol, _StubAgent()),
        max_request_bytes=1_000_000,
        ui_storage=storage if storage is not None else _seeded_storage(owner_principal),
        task_run_store=TaskRunStore(tmp_path / "task_runs.db"),
        bridge_effect_store=BridgeEffectStore(tmp_path / "bridge_effects.db"),
        desktop_policy_store=DesktopPolicyStore(
            tmp_path / "desktop_approvals.json",
            legacy_subject_principal_id=owner_principal,
        ),
        auth_config=auth_config
        or HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=effects_disabled,
    )


def _cookie_headers() -> dict[str, str]:
    return {"Cookie": f"{UI_AUTH_COOKIE}={_ui_auth_cookie_value(TEST_API_TOKEN)}"}


def _bearer_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TEST_API_TOKEN}"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, False),
        ("", False),
        ("false", False),
        (" FALSE ", False),
        ("true", True),
        ("True", True),
    ],
)
def test_effects_disabled_env_strict_values(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: bool
) -> None:
    if raw is None:
        monkeypatch.delenv("SLAVIK_EFFECTS_DISABLED", raising=False)
    else:
        monkeypatch.setenv("SLAVIK_EFFECTS_DISABLED", raw)
    assert resolve_effects_disabled() is expected


@pytest.mark.parametrize("raw", ["yes", "1", "on", "disabled", "tru"])
def test_effects_disabled_env_invalid_refuses_boot(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("SLAVIK_EFFECTS_DISABLED", raw)
    with pytest.raises(ValueError, match="SLAVIK_EFFECTS_DISABLED"):
        resolve_effects_disabled()


def test_create_app_invalid_effects_env_refuses_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setenv("SLAVIK_EFFECTS_DISABLED", "yes")
    with pytest.raises(ValueError, match="SLAVIK_EFFECTS_DISABLED"):
        http_app.create_app(
            agent=cast(http_app.AgentProtocol, _StubAgent()),
            ui_storage=InMemoryUISessionStorage(),
            task_run_store=TaskRunStore(tmp_path / "task_runs.db"),
            bridge_effect_store=BridgeEffectStore(tmp_path / "bridge_effects.db"),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )


def test_route_inventory_is_fully_classified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard: a new route without classification breaks this test.

    Every registered route must be classified read or effect, the
    two classes must not overlap, every non-GET/HEAD route must be
    an effect, and the registry must not carry stale entries (the
    static-assets pair exists only when ui/dist is built).
    """
    app = _make_app(tmp_path, monkeypatch, effects_disabled=False)
    routes = {(route.method, route.resource.canonical) for route in app.router.routes()}
    assert READ_ROUTES & EFFECT_ROUTES == frozenset()
    unclassified = routes - READ_ROUTES - EFFECT_ROUTES
    assert unclassified == set(), f"unclassified routes: {sorted(unclassified)}"
    stale = (READ_ROUTES | EFFECT_ROUTES) - routes
    assert stale <= {("GET", "/ui/assets"), ("HEAD", "/ui/assets")}, (
        f"stale classification entries: {sorted(stale)}"
    )
    for method, path in routes:
        if method not in {"GET", "HEAD"}:
            assert (method, path) in EFFECT_ROUTES, (method, path)


# One representative per mutation/effect class group, plus the
# effectful GET routes. All must be refused before the handler.
_MUTATION_CASES: list[tuple[str, str, dict[str, str]]] = [
    ("POST", "/ui/api/chat/send", _cookie_headers()),
    ("POST", "/ui/api/chat/cancel", _cookie_headers()),
    ("POST", "/ui/api/decision/respond", _cookie_headers()),
    ("POST", "/ui/api/plan/draft", _cookie_headers()),
    ("POST", "/ui/api/plan/approve", _cookie_headers()),
    ("POST", "/ui/api/plan/edit", _cookie_headers()),
    ("POST", "/ui/api/plan/execute", _cookie_headers()),
    ("POST", "/ui/api/plan/cancel", _cookie_headers()),
    ("POST", "/ui/api/mode", _cookie_headers()),
    ("POST", "/ui/api/runtime/init", _cookie_headers()),
    ("POST", "/ui/api/settings", _cookie_headers()),
    ("POST", "/ui/api/provider-instances/probe", _cookie_headers()),
    ("POST", "/ui/api/provider-instances", _cookie_headers()),
    ("POST", "/ui/api/embeddings/download", _cookie_headers()),
    ("POST", "/ui/api/memory/pin", _cookie_headers()),
    ("POST", "/ui/api/memory/delete/confirm", _cookie_headers()),
    ("POST", "/ui/api/memory/edit/confirm", _cookie_headers()),
    ("POST", "/ui/api/memory/triage/apply", _cookie_headers()),
    ("POST", "/ui/api/tts/speak", _cookie_headers()),
    ("POST", "/ui/api/stt/transcribe", _cookie_headers()),
    ("POST", "/ui/api/settings/chats/import", _cookie_headers()),
    ("POST", "/ui/api/local/ollama/start", _cookie_headers()),
    ("POST", "/ui/api/sessions", _cookie_headers()),
    ("POST", "/ui/api/folders", _cookie_headers()),
    ("PATCH", "/ui/api/folders/seeded-folder", _cookie_headers()),
    ("DELETE", "/ui/api/folders/seeded-folder", _cookie_headers()),
    ("DELETE", f"/ui/api/sessions/{SEEDED_SESSION_ID}", _cookie_headers()),
    ("PATCH", f"/ui/api/sessions/{SEEDED_SESSION_ID}/title", _cookie_headers()),
    ("DELETE", f"/ui/api/sessions/{SEEDED_SESSION_ID}/messages/last", _cookie_headers()),
    ("POST", "/ui/api/session-model", _cookie_headers()),
    ("POST", "/ui/api/session/security", _cookie_headers()),
    ("POST", "/ui/api/desktop/approvals", _cookie_headers()),
    ("POST", "/ui/api/workspace/root/select", _cookie_headers()),
    ("POST", "/ui/api/workspace/index", _cookie_headers()),
    ("POST", "/ui/api/workspace/git/stage", _cookie_headers()),
    ("POST", "/ui/api/workspace/git/commit", _cookie_headers()),
    ("PUT", "/ui/api/workspace/file", _cookie_headers()),
    ("POST", "/ui/api/workspace/file/create", _cookie_headers()),
    ("DELETE", "/ui/api/workspace/file", _cookie_headers()),
    ("POST", "/ui/api/workspace/patch", _cookie_headers()),
    ("POST", "/ui/api/workspace/run", _cookie_headers()),
    ("POST", "/ui/api/workspace/terminal/run", _cookie_headers()),
    ("POST", "/ui/api/terminal", _cookie_headers()),
    ("POST", "/ui/api/terminal/input", _cookie_headers()),
    ("POST", "/ui/api/terminal/close", _cookie_headers()),
    ("POST", "/ui/api/tools/project", _cookie_headers()),
    ("POST", "/ui/api/auth/login", {}),
    ("POST", "/ui/api/auth/logout", {}),
    ("POST", "/v1/chat/completions", _bearer_headers()),
    ("POST", "/slavik/feedback", _bearer_headers()),
    ("POST", "/slavik/approve-session", _bearer_headers()),
    ("POST", "/slavik/admin/settings/security", _bearer_headers()),
    ("GET", "/ui/api/models", _cookie_headers()),
    ("GET", "/ui/api/memory/items", _cookie_headers()),
    ("GET", "/ui/api/memory/conflicts", _cookie_headers()),
    ("GET", "/ui/api/memory/pinned", _cookie_headers()),
    ("GET", "/ui/api/chatgpt-plan", _cookie_headers()),
]


def test_effects_disabled_refuses_every_mutation_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        owner_principal = _principal_id_from_token(TEST_API_TOKEN)
        storage = _seeded_storage(owner_principal)
        app = _make_app(tmp_path, monkeypatch, effects_disabled=True, storage=storage)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for method, path, headers in _MUTATION_CASES:
                response = await client.request(method, path, headers=headers, json={})
                payload = await response.json()
                assert response.status == 503, (method, path, response.status)
                assert payload["error"]["code"] == "effects_disabled", (method, path)
            # Nothing mutated: the restored session set is untouched.
            sessions = storage.load_sessions()
            assert [s.session_id for s in sessions] == [SEEDED_SESSION_ID]
            assert sessions[0].messages[0]["content"] == "restored hello"
            response = await client.get("/ui/api/sessions", headers=_cookie_headers())
            assert response.status == 200
            listed = await response.json()
            assert [s["session_id"] for s in listed["sessions"]] == [SEEDED_SESSION_ID]
        finally:
            await client.close()

    asyncio.run(run())


def test_effects_disabled_read_surfaces_serve_restored_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        app = _make_app(tmp_path, monkeypatch, effects_disabled=True)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            health = await client.get("/healthz")
            assert health.status == 200
            health_payload = await health.json()
            assert health_payload["effects"] == {"state": "disabled"}
            assert health_payload["checks"]["effects"] == "disabled"
            assert health_payload["status"] == "degraded"
            assert "version" not in health_payload
            assert "build_sha" not in health_payload

            session = await client.get(
                f"/ui/api/sessions/{SEEDED_SESSION_ID}", headers=_cookie_headers()
            )
            assert session.status == 200

            state = await client.get(
                "/ui/api/state",
                headers={**_cookie_headers(), "X-Slavik-Session": SEEDED_SESSION_ID},
            )
            assert state.status == 200
            assert (await state.json())["session_id"] == SEEDED_SESSION_ID

            export = await client.get("/ui/api/settings/chats/export", headers=_cookie_headers())
            assert export.status == 200

            settings = await client.get("/ui/api/settings", headers=_cookie_headers())
            assert settings.status == 200

            models = await client.get("/v1/models", headers=_bearer_headers())
            assert models.status == 200

            diagnostics = await client.get("/ui/api/diagnostics", headers=_cookie_headers())
            assert diagnostics.status == 200
            diag_payload = await diagnostics.json()
            assert diag_payload["effects"] == {"state": "disabled"}
            assert diag_payload["checks"]["effects"] == "disabled"
            assert diag_payload["workspace_execution"]["current"] == {
                "state": "unknown",
                "scope": "current",
                "step": "effects_disabled",
                "reason_code": "effects_disabled",
            }
            assert diag_payload["host_bridge"]["desktop"] == {
                "state": "unknown",
                "unconfirmed_stop_count": None,
                "reason": "effects_disabled",
                "error": None,
            }

            metrics = await client.get("/ui/api/metrics", headers=_cookie_headers())
            assert metrics.status == 200
            assert "effects_disabled_denials_total" in (await metrics.text())
        finally:
            await client.close()

    asyncio.run(run())


def test_effects_disabled_state_without_session_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        owner_principal = _principal_id_from_token(TEST_API_TOKEN)
        storage = _seeded_storage(owner_principal)
        app = _make_app(tmp_path, monkeypatch, effects_disabled=True, storage=storage)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            # Normal mode auto-creates a session here; the verification
            # boot must not write a fresh session into restored state.
            state = await client.get("/ui/api/state", headers=_cookie_headers())
            assert state.status == 404
            assert (await state.json())["error"]["code"] == "session_not_found"
            assert [s.session_id for s in storage.load_sessions()] == [SEEDED_SESSION_ID]
        finally:
            await client.close()

    asyncio.run(run())


def test_effects_disabled_does_not_widen_auth_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        app = _make_app(tmp_path, monkeypatch, effects_disabled=True)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            # Unauthenticated mutation: auth refusal first, not the
            # effects refusal -- the mode is not an auth oracle change.
            response = await client.post("/ui/api/chat/send", json={})
            assert response.status == 401
            assert (await response.json())["error"]["code"] == "unauthorized"
            # Diagnostics/metrics keep the verified-owner boundary.
            response = await client.get("/ui/api/diagnostics")
            assert response.status == 401
            response = await client.get("/ui/api/diagnostics", headers=_bearer_headers())
            assert response.status == 401
            response = await client.get("/ui/api/metrics", headers=_bearer_headers())
            assert response.status == 401
        finally:
            await client.close()

        bypass_app = _make_app(
            tmp_path,
            monkeypatch,
            effects_disabled=True,
            auth_config=HttpAuthConfig(
                api_token="",
                allow_unauth_local=True,
                browser_auth_mode="token",
            ),
        )
        bypass_client = TestClient(TestServer(bypass_app))
        await bypass_client.start_server()
        try:
            # Local bypass is still not a verified identity.
            response = await bypass_client.get("/ui/api/diagnostics")
            assert response.status == 403
            assert (await response.json())["error"]["code"] == ("verified_identity_required")
            # And the bypass does not unlock mutations either.
            response = await bypass_client.post("/ui/api/sessions", json={})
            assert response.status == 503
            assert (await response.json())["error"]["code"] == "effects_disabled"
        finally:
            await bypass_client.close()

    asyncio.run(run())


def test_effects_enabled_boot_behaves_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        app = _make_app(tmp_path, monkeypatch, effects_disabled=False)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            health = await client.get("/healthz")
            assert (await health.json())["effects"] == {"state": "enabled"}
            created = await client.post("/ui/api/sessions", headers=_cookie_headers())
            assert created.status == 200
            listed = await client.get("/ui/api/sessions", headers=_cookie_headers())
            assert len((await listed.json())["sessions"]) == 2
        finally:
            await client.close()

    asyncio.run(run())


def test_read_only_hub_skips_startup_recovery_and_migration() -> None:
    storage = InMemoryUISessionStorage()
    created_at, updated_at = _seed_timestamps()
    storage.save_session(
        PersistedSession(
            session_id="legacy-executing",
            created_at=created_at,
            updated_at=updated_at,
            status="idle",
            decision={
                "id": "decision-1",
                "decision_type": "end_session",
                "status": "executing",
                "blocking": True,
                "context": {"session_end_choice": "reject"},
            },
            messages=[],
            principal_id="legacy",
        )
    )
    hub = UIHub(storage=storage, legacy_principal_id="owner-1", read_only=True)
    # Persisted state is exactly as restored: no recovery rewrite, no
    # principal migration, no appended notice message.
    persisted = storage.load_sessions()[0]
    assert persisted.principal_id == "legacy"
    assert persisted.decision is not None
    assert persisted.decision["status"] == "executing"
    assert persisted.messages == []
    # The owner still sees the restored session (in-memory
    # normalization), but creation is refused.
    listed = asyncio.run(hub.list_sessions("owner-1"))
    assert [item["session_id"] for item in listed] == ["legacy-executing"]
    with pytest.raises(PermissionError):
        asyncio.run(hub.get_or_create_session(None, "owner-1"))
    with pytest.raises(PermissionError):
        asyncio.run(hub.get_or_create_session("missing", "owner-1"))
    assert (
        asyncio.run(hub.get_or_create_session("legacy-executing", "owner-1")) == "legacy-executing"
    )


def test_normal_hub_still_recovers_executing_decision() -> None:
    storage = InMemoryUISessionStorage()
    created_at, updated_at = _seed_timestamps()
    storage.save_session(
        PersistedSession(
            session_id="legacy-executing",
            created_at=created_at,
            updated_at=updated_at,
            status="idle",
            decision={
                "id": "decision-1",
                "decision_type": "end_session",
                "status": "executing",
                "blocking": True,
                "context": {"session_end_choice": "reject"},
            },
            messages=[],
            principal_id="legacy",
        )
    )
    UIHub(storage=storage, legacy_principal_id="owner-1")
    persisted = storage.load_sessions()[0]
    assert persisted.principal_id == "owner-1"
    assert persisted.decision is not None
    assert persisted.decision["status"] == "resolved"


def test_normal_hub_prunes_session_past_ttl_but_read_only_keeps_it() -> None:
    """The fresh-seed fix does not weaken ordinary TTL cleanup.

    A restored session older than the session TTL is still pruned by
    the normal hub on list; the read-only verification hub still
    shows the restored set as-is.
    """
    stale = (
        datetime.now(timezone.utc)  # noqa: UP017
        - timedelta(seconds=DEFAULT_SESSION_TTL_SECONDS + 86_400)
    ).isoformat()

    def storage_with_stale_session() -> InMemoryUISessionStorage:
        storage = InMemoryUISessionStorage()
        storage.save_session(
            PersistedSession(
                session_id="stale-session",
                created_at=stale,
                updated_at=stale,
                status="idle",
                decision=None,
                messages=[],
                principal_id="owner-1",
            )
        )
        return storage

    normal = UIHub(storage=storage_with_stale_session())
    assert asyncio.run(normal.list_sessions("owner-1")) == []
    read_only = UIHub(storage=storage_with_stale_session(), read_only=True)
    listed = asyncio.run(read_only.list_sessions("owner-1"))
    assert [item["session_id"] for item in listed] == ["stale-session"]


def test_task_run_server_can_skip_recovery_marking(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    scope = RunScope("alice", "session-a")
    with open_task_run_server(path) as first:
        pending = first.admit(
            scope,
            request_fingerprint="a" * 64,
            request_key="pending",
            goal="inspect",
            mode="auto",
        )
    # Effects-disabled verification boot: unfinished run untouched.
    with open_task_run_server(path, mark_unfinished_for_recovery=False) as verify:
        current = verify.get(scope, pending.task_run_id)
        assert current.state == RunState.ADMITTED
        assert current.version == pending.version
    # The next normal boot applies recovery marking as before.
    with open_task_run_server(path) as restarted:
        current = restarted.get(scope, pending.task_run_id)
        assert current.state == RunState.RECOVERY_REQUIRED
        assert current.version == pending.version + 1


def test_desktop_approvals_read_does_not_migrate_restored_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex P2: list_rules persisted the legacy-subject mapping.

    The allowed GET must map in memory only in the verification
    boot; the restored approvals file stays byte-identical. Normal
    mode keeps the migrating behaviour.
    """
    import json

    from core.desktop_policy import DesktopApprovalRule, DesktopApprovalScope

    legacy_rule = DesktopApprovalRule.create(
        effect="deny",
        scope=DesktopApprovalScope(tool="desktop_shell", action="run"),
        source="persistent",
    ).to_dict()
    assert legacy_rule["subject_principal_id"] == "legacy"

    async def run(effects_disabled: bool, directory: Path) -> bytes:
        directory.mkdir(parents=True)
        approvals_path = directory / "desktop_approvals.json"
        approvals_path.write_text(json.dumps([legacy_rule]), encoding="utf-8")
        before = approvals_path.read_bytes()
        app = _make_app(directory, monkeypatch, effects_disabled=effects_disabled)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get("/ui/api/desktop/approvals", headers=_cookie_headers())
            assert response.status == 200
            payload = await response.json()
            assert len(payload["rules"]) == 1
        finally:
            await client.close()
        after = approvals_path.read_bytes()
        if effects_disabled:
            assert after == before
        return after

    asyncio.run(run(True, tmp_path / "disabled"))
    migrated = asyncio.run(run(False, tmp_path / "enabled"))
    assert b'"legacy"' not in migrated


def test_session_get_does_not_expire_restored_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex P2: session GET transitioned a pending decision whose
    deadline passed -- 500 from the read-only persist guard plus an
    in-memory rewrite. The restored decision is served as persisted.
    """
    owner_principal = _principal_id_from_token(TEST_API_TOKEN)
    storage = InMemoryUISessionStorage()
    created_at, updated_at = _seed_timestamps()
    storage.save_session(
        PersistedSession(
            session_id=SEEDED_SESSION_ID,
            created_at=created_at,
            updated_at=updated_at,
            status="idle",
            decision={
                "id": "decision-pending-1",
                "decision_type": "tool_approval",
                "status": "pending",
                "blocking": True,
                "expires_at": "2026-12-16T10:06:00+00:00",
            },
            messages=[],
            principal_id=owner_principal,
        )
    )

    async def run() -> None:
        app = _make_app(tmp_path, monkeypatch, effects_disabled=True, storage=storage)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for _ in range(2):
                response = await client.get(
                    f"/ui/api/sessions/{SEEDED_SESSION_ID}",
                    headers=_cookie_headers(),
                )
                assert response.status == 200
                session = (await response.json())["session"]
                assert session["decision"]["status"] == "pending"
        finally:
            await client.close()

    asyncio.run(run())
    persisted = storage.load_sessions()[0]
    assert persisted.decision is not None
    assert persisted.decision["status"] == "pending"


def test_workspace_root_resolution_does_not_create_member_root(
    tmp_path: Path,
) -> None:
    """Codex P2: read paths created the member fallback workspace.

    The shared resolver must not mkdir in the read-only hub mode;
    normal mode keeps creating the principal root.
    """
    from server.http.common.workspace_paths import workspace_root_for_session

    fallback = tmp_path / "sandbox" / "project"
    fallback.mkdir(parents=True)

    def hub_with_member_session(*, read_only: bool) -> UIHub:
        storage = InMemoryUISessionStorage()
        created_at, updated_at = _seed_timestamps()
        storage.save_session(
            PersistedSession(
                session_id="member-session",
                created_at=created_at,
                updated_at=updated_at,
                status="idle",
                decision=None,
                messages=[],
                principal_id="member-1",
            )
        )
        return UIHub(storage=storage, legacy_principal_id="owner-1", read_only=read_only)

    root = asyncio.run(
        workspace_root_for_session(
            hub=hub_with_member_session(read_only=True),
            session_id="member-session",
            fallback_root=fallback,
        )
    )
    assert root != fallback
    assert not root.exists()

    created = asyncio.run(
        workspace_root_for_session(
            hub=hub_with_member_session(read_only=False),
            session_id="member-session",
            fallback_root=fallback,
        )
    )
    assert created == root
    assert created.is_dir()
