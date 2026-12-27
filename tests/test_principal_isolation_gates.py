"""Principal isolation gates: import sanitization, per-principal prune,
automation trace ownership, owner-only host privileges, anti-oracle
session refusals, and installation-config redaction for members.

Two browser principals (owner/member via stubbed Cloudflare Access) plus
the automation Bearer lane. Every gate asserts an explicit refusal for
the member/automation caller and that the owner's own access still works.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.tracer import Tracer
from llm.types import ModelConfig
from server.http.app import create_app
from server.http.common.auth import _principal_id_from_token
from server.http.common.request_identity import VerifiedAccessClaims
from server.principal_storage import (
    is_foreign_principal_workspace,
    principal_storage_paths,
    principal_workspace_root,
)
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage
from shared.identity import principal_id_for_email
from shared.models import ToolRequest
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent
from tools.workspace_tools import WriteFileTool
from tools.workspace_tools import get_workspace_root as get_runtime_workspace_root

OWNER = {"Cf-Access-Jwt-Assertion": "owner"}
MEMBER = {"Cf-Access-Jwt-Assertion": "member"}
API_BEARER = {"Authorization": "Bearer api-test-token"}
ADMIN_BEARER = {"Authorization": "Bearer admin-test-token"}


class _FeedbackAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.feedback_events: list[dict[str, object]] = []

    def record_feedback_event(self, *, interaction_id, rating, labels=None, free_text=None):
        self.feedback_events.append(
            {
                "interaction_id": interaction_id,
                "rating": rating,
                "labels": labels or [],
                "free_text": free_text,
            }
        )


async def _start(monkeypatch, tmp_path: Path, agent=None) -> TestClient:
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-test-token")
    app = create_app(
        agent=agent if agent is not None else DummyAgent(),
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token="api-test-token",
            browser_auth_mode="cloudflare",
            cloudflare_access_issuer="https://example.cloudflareaccess.com",
            cloudflare_access_aud="test",
            owner_email="owner@example.com",
        ),
        cloudflare_access_verifier=StubAccessVerifier(
            {who: VerifiedAccessClaims(email=who + "@example.com") for who in ["owner", "member"]}
        ),
    )
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


async def _use_scoped_provider(client: TestClient, agent) -> None:
    """Serve every principal through the scoped factory (production
    path): static mode is bound to the owner principal and refuses
    member/automation borrows, so multi-principal agent execution in
    these gates goes through a scoped provider wrapping the fake. A
    global main model is set because the scoped factory, unlike static
    mode, requires a selected model to build an agent."""
    from server.agent_provider import ScopedAgentProvider

    client.app["agent_provider"] = ScopedAgentProvider(factory=lambda _scope, _config: agent)
    await client.app["runtime_model_state"].set_global_main(
        ModelConfig(provider="ollama", model="test")
    )


def _hostile_import_payload(session_id: str) -> dict[str, object]:
    return {
        "mode": "merge",
        "sessions": [
            {
                "session_id": session_id,
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "status": "ok",
                "messages": [
                    {
                        "message_id": "msg-user",
                        "role": "user",
                        "content": "hello",
                        "created_at": "2026-01-01T00:00:00+00:00",
                        "trace_id": None,
                        "parent_user_message_id": None,
                    },
                    {
                        "message_id": "msg-assistant",
                        "role": "assistant",
                        "content": "hi",
                        "created_at": "2026-01-01T00:00:01+00:00",
                        "trace_id": "owner-trace-id",
                        "parent_user_message_id": "msg-user",
                    },
                ],
                "workspace_root": "/home/owner/private-project",
                "policy": {
                    "profile": "yolo",
                    "yolo_armed": True,
                    "yolo_armed_at": "2026-01-01T00:00:00+00:00",
                },
                "tools_state": {"fs": False},
                "mode": "desktop",
                "active_plan": {
                    "plan_id": "plan-1",
                    "status": "approved",
                    "goal": "do things",
                    "steps": [],
                    "approved_at": "2026-01-01T00:00:00+00:00",
                    "approved_by": "owner@example.com",
                    "approvals": {"approved_categories": ["EXEC_ARBITRARY"]},
                },
                "active_task": {
                    "task_id": "task-1",
                    "plan_id": "plan-1",
                    "plan_hash": "abc",
                    "status": "running",
                },
                "auto_state": {
                    "run_id": "run-1",
                    "status": "running",
                    "goal": "auto goal",
                    "root_path": "/home/owner/private-project",
                    "pool_size": 1,
                    "started_at": "2026-01-01T00:00:00+00:00",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                },
            }
        ],
    }


def test_import_sanitizes_host_privileges_for_member_and_owner(monkeypatch, tmp_path) -> None:
    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            for headers, session_id in ((MEMBER, "member-import"), (OWNER, "owner-import")):
                response = await client.post(
                    "/ui/api/settings/chats/import",
                    headers=headers,
                    json=_hostile_import_payload(session_id),
                )
                assert response.status == 200
                payload = await response.json()
                assert payload["imported"] == 1
                sanitized = payload["sanitized"]
                assert sanitized["yolo_profiles_downgraded"] == 1
                assert sanitized["workspace_roots_cleared"] == 1
                assert sanitized["trace_ids_stripped"] == 1
                assert sanitized["desktop_modes_downgraded"] == 1
                assert sanitized["plan_approvals_cleared"] == 1
                assert sanitized["active_tasks_cleared"] == 1
                assert sanitized["auto_states_cleared"] == 1

                policy = await hub.get_session_policy(session_id)
                assert policy == {"profile": "index"}
                # Cleared root resolves to the importer's own fallback
                # root (owner: legacy; member: sandbox-principals
                # root), never the imported /home/owner/private-project.
                effective_root = await hub.get_workspace_root(session_id)
                assert effective_root is not None
                assert "private-project" not in effective_root
                if headers is MEMBER:
                    assert "sandbox-principals" in effective_root
                workflow = await hub.get_session_workflow(session_id)
                assert workflow["mode"] == "ask"
                assert workflow["active_task"] is None
                assert workflow["auto_state"] is None
                plan = workflow["active_plan"]
                assert plan["status"] == "draft"
                assert plan["approved_by"] is None
                assert plan["approvals"] == {"approved_categories": []}
                messages = await hub.get_messages(session_id, lane="chat")
                assert all(message.get("trace_id") is None for message in messages)
                # The importer's own session settings survive.
                assert await hub.get_session_tools_state(session_id) == {"fs": False}
        finally:
            await client.close()

    asyncio.run(run())


def test_prune_cap_applies_per_principal() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage(), max_sessions=2)
        owner_sessions = [
            await hub.create_session(principal_id_for_email("owner@example.com")) for _ in range(2)
        ]
        member_sessions = [
            await hub.create_session(principal_id_for_email("member@example.com")) for _ in range(4)
        ]
        for session_id in owner_sessions:
            access = await hub.get_session_access(
                session_id, principal_id_for_email("owner@example.com")
            )
            assert access == "owned"
        remaining_member = [
            session_id
            for session_id in member_sessions
            if await hub.get_session_access(
                session_id, principal_id_for_email("member@example.com")
            )
            == "owned"
        ]
        assert remaining_member == member_sessions[-2:]

    asyncio.run(run())


def _seed_trace(trace_log: Path, trace_id: str, principal_id: str) -> None:
    tracer = Tracer(path=trace_log, principal_id=principal_id)
    tracer.log("user_input", "secret owner input")
    tracer.log("interaction_logged", "done", {"interaction_id": trace_id})


def test_automation_trace_requires_ownership_or_admin(monkeypatch, tmp_path) -> None:
    trace_log = tmp_path / "trace.log"
    _seed_trace(trace_log, "owner-trace-id", principal_id_for_email("owner@example.com"))
    _seed_trace(
        trace_log,
        "automation-trace-id",
        _principal_id_from_token("api-test-token"),
    )
    monkeypatch.setattr("server.http_api.TRACE_LOG", trace_log)
    monkeypatch.setattr("server.http_api.TOOL_CALLS_LOG", tmp_path / "tool_calls.log")
    agent = _FeedbackAgent()

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path, agent=agent)
        try:
            await _use_scoped_provider(client, agent)
            hub = client.app["ui_hub"]
            # Owner session owns owner-trace-id through its message.
            owner_session = await hub.create_session(principal_id_for_email("owner@example.com"))
            await hub.append_message(
                owner_session,
                hub.create_message(role="assistant", content="hi", trace_id="owner-trace-id"),
            )
            # Automation session owns automation-trace-id the same way.
            automation_principal = _principal_id_from_token("api-test-token")
            automation_session = await hub.create_session(automation_principal)
            await hub.append_message(
                automation_session,
                hub.create_message(role="assistant", content="hi", trace_id="automation-trace-id"),
            )

            for path in ("/slavik/trace/owner-trace-id", "/slavik/tool-calls/owner-trace-id"):
                response = await client.get(path, headers=API_BEARER)
                assert response.status == 404
                assert (await response.json())["error"]["code"] == "trace_not_found"

            own = await client.get("/slavik/trace/automation-trace-id", headers=API_BEARER)
            assert own.status == 200
            own_payload = await own.json()
            assert own_payload["trace_id"] == "automation-trace-id"
            assert [event["message"] for event in own_payload["events"]] == [
                "secret owner input",
                "done",
            ]
            assert "principal_id" not in json.dumps(own_payload)

            admin = await client.get("/slavik/trace/owner-trace-id", headers=ADMIN_BEARER)
            assert admin.status == 200

            feedback_body = {"interaction_id": "owner-trace-id", "rating": "good"}
            forbidden = await client.post(
                "/slavik/feedback", headers=API_BEARER, json=feedback_body
            )
            assert forbidden.status == 404
            assert agent.feedback_events == []

            allowed = await client.post(
                "/slavik/feedback", headers=ADMIN_BEARER, json=feedback_body
            )
            assert allowed.status == 200
            assert len(agent.feedback_events) == 1

            # UI lane keeps working for the owning principal only.
            ui_own = await client.get("/ui/api/trace/owner-trace-id", headers=OWNER)
            assert ui_own.status == 200
            ui_other = await client.get("/ui/api/trace/owner-trace-id", headers=MEMBER)
            assert ui_other.status == 404
        finally:
            await client.close()

    asyncio.run(run())


def test_ollama_start_and_stt_are_owner_only(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "server.http.handlers.sessions._start_local_ollama_runtime",
        lambda access: {"status": "started", "models": ["llama3.1:8b"]},
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ui_settings_path = tmp_path / "ui_settings.json"
    ui_settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            member_ollama = await client.post("/ui/api/local/ollama/start", headers=MEMBER)
            assert member_ollama.status == 403
            assert (await member_ollama.json())["error"]["code"] == "owner_required"
            owner_ollama = await client.post("/ui/api/local/ollama/start", headers=OWNER)
            assert owner_ollama.status == 200

            def audio_form() -> FormData:
                data = FormData()
                data.add_field(
                    "audio",
                    b"fake-audio",
                    filename="recording.webm",
                    content_type="audio/webm",
                )
                return data

            member_stt = await client.post(
                "/ui/api/stt/transcribe", headers=MEMBER, data=audio_form()
            )
            assert member_stt.status == 403
            assert (await member_stt.json())["error"]["code"] == "owner_required"
            # Owner passes the gate and reaches the provider-key check.
            owner_stt = await client.post(
                "/ui/api/stt/transcribe", headers=OWNER, data=audio_form()
            )
            assert owner_stt.status == 409
            assert (await owner_stt.json())["error"]["code"] == "stt_api_key_missing"
        finally:
            await client.close()

    asyncio.run(run())


async def _security_post(client, headers, session_id, profile):
    get_response = await client.get(
        "/ui/api/session/security",
        headers={**headers, "X-Slavik-Session": session_id},
    )
    assert get_response.status == 200
    policy: dict[str, object] = {"profile": profile}
    if profile == "yolo":
        policy["yolo_confirm"] = True
        policy["yolo_confirm_text"] = "YOLO"
    return await client.post(
        "/ui/api/session/security",
        headers={
            **headers,
            "X-Slavik-Session": session_id,
            "If-Match": get_response.headers["ETag"],
        },
        json={"policy": policy},
    )


def test_member_cannot_raise_session_to_yolo(monkeypatch, tmp_path) -> None:
    legacy_root = tmp_path / "sandbox" / "project"
    legacy_root.mkdir(parents=True)
    monkeypatch.setattr("server.http_api.WORKSPACE_ROOT", legacy_root)

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            member_session = await hub.create_session(principal_id_for_email("member@example.com"))
            member_root = principal_workspace_root(
                principal_id=principal_id_for_email("member@example.com"),
                owner_principal_id=principal_id_for_email("owner@example.com"),
                legacy_workspace_root=legacy_root,
            )
            member_root.mkdir(parents=True, exist_ok=True)
            await hub.set_workspace_root(member_session, str(member_root))
            forbidden = await _security_post(client, MEMBER, member_session, "yolo")
            assert forbidden.status == 403
            assert (await forbidden.json())["error"]["code"] == "owner_required"
            assert await hub.get_session_policy(member_session) == {"profile": "sandbox"}

            allowed = await _security_post(client, MEMBER, member_session, "index")
            assert allowed.status == 200
            assert await hub.get_session_policy(member_session) == {"profile": "index"}
            # Sandbox requires a root inside the member's own sandbox
            # workspace (not the owner's legacy root).
            member_root = principal_workspace_root(
                principal_id=principal_id_for_email("member@example.com"),
                owner_principal_id=principal_id_for_email("owner@example.com"),
                legacy_workspace_root=legacy_root,
            )
            member_root.mkdir(parents=True, exist_ok=True)
            await hub.set_workspace_root(member_session, str(member_root))
            allowed = await _security_post(client, MEMBER, member_session, "sandbox")
            assert allowed.status == 200
            assert await hub.get_session_policy(member_session) == {"profile": "sandbox"}

            owner_session = await hub.create_session(principal_id_for_email("owner@example.com"))
            owner_external_root = tmp_path / "owner-external"
            owner_external_root.mkdir()
            await hub.set_workspace_root(owner_session, str(owner_external_root))
            owner_yolo = await _security_post(client, OWNER, owner_session, "yolo")
            assert owner_yolo.status == 200
            assert await hub.get_session_policy(owner_session) == {"profile": "yolo"}
        finally:
            await client.close()

    asyncio.run(run())


def test_member_cannot_switch_to_desktop_mode(monkeypatch, tmp_path) -> None:
    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            member_session = await hub.create_session(principal_id_for_email("member@example.com"))
            member_headers = {**MEMBER, "X-Slavik-Session": member_session}
            forbidden = await client.post(
                "/ui/api/mode", headers=member_headers, json={"mode": "desktop"}
            )
            assert forbidden.status == 403
            assert (await forbidden.json())["error"]["code"] == "owner_required"
            assert (await hub.get_session_workflow(member_session))["mode"] == "ask"

            for mode in ("plan", "ask", "auto", "ask"):
                allowed = await client.post(
                    "/ui/api/mode", headers=member_headers, json={"mode": mode}
                )
                assert allowed.status == 200, mode
                assert (await hub.get_session_workflow(member_session))["mode"] == mode
            # Act is reachable for a member through plan + approved plan.
            await hub.set_session_workflow(
                member_session,
                mode="plan",
                active_plan={"plan_id": "p1", "status": "approved"},
            )
            act = await client.post(
                "/ui/api/mode",
                headers=member_headers,
                json={"mode": "act", "confirm": True},
            )
            assert act.status == 200
            assert (await hub.get_session_workflow(member_session))["mode"] == "act"

            owner_session = await hub.create_session(principal_id_for_email("owner@example.com"))
            owner_desktop = await client.post(
                "/ui/api/mode",
                headers={**OWNER, "X-Slavik-Session": owner_session},
                json={"mode": "desktop"},
            )
            assert owner_desktop.status == 200
            assert (await hub.get_session_workflow(owner_session))["mode"] == "desktop"
        finally:
            await client.close()

    asyncio.run(run())


def test_import_payload_is_plain_json() -> None:
    # Guard the fixture itself: the hostile payload must stay serializable.
    assert json.loads(json.dumps(_hostile_import_payload("s")))["mode"] == "merge"


def test_global_session_budget_refuses_new_without_evicting_others() -> None:
    from server.ui_hub import SessionCapacityError

    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage(), max_sessions=2, max_total_sessions=3)
        owner = principal_id_for_email("owner@example.com")
        member = principal_id_for_email("member@example.com")
        owner_sessions = [await hub.create_session(owner) for _ in range(2)]
        await hub.create_session(member)
        # Global budget full: a new member session is refused, and the
        # owner's sessions are not evicted to make room.
        try:
            await hub.create_session(member)
        except SessionCapacityError:
            pass
        else:
            raise AssertionError("expected SessionCapacityError")
        for session_id in owner_sessions:
            assert await hub.get_session_access(session_id, owner) == "owned"
        # Rotating within the owner's own quota keeps the total flat.
        rotated = await hub.create_session(owner)
        assert await hub.get_session_access(rotated, owner) == "owned"
        assert await hub.get_session_access(owner_sessions[0], owner) == "missing"
        # The explicit-id path rotates the same way instead of growing
        # past the global budget.
        explicit = await hub.get_or_create_session("explicit-new", principal_id=owner)
        assert explicit == "explicit-new"
        assert await hub.get_session_access(explicit, owner) == "owned"
        assert await hub.get_session_access(owner_sessions[1], owner) == "missing"
        assert len(hub._sessions) == 3

    asyncio.run(run())


def test_import_over_capacity_refused_before_replace(monkeypatch, tmp_path) -> None:
    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            hub._max_sessions = 2
            member = principal_id_for_email("member@example.com")
            existing = await hub.create_session(member)
            payload = _hostile_import_payload("imported-1")
            sessions = payload["sessions"]
            assert isinstance(sessions, list)
            sessions.append({**sessions[0], "session_id": "imported-2"})
            sessions.append({**sessions[0], "session_id": "imported-3"})
            payload["mode"] = "replace"
            response = await client.post(
                "/ui/api/settings/chats/import", headers=MEMBER, json=payload
            )
            assert response.status == 409
            assert (await response.json())["error"]["code"] == "session_capacity_exceeded"
            # Replace was refused before dropping: existing session intact,
            # nothing partially imported.
            assert await hub.get_session_access(existing, member) == "owned"
            assert await hub.get_session_access("imported-1", member) == "missing"
        finally:
            await client.close()

    asyncio.run(run())


def test_read_paths_do_not_materialize_missing_session() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        workflow = await hub.get_session_workflow("missing")
        assert workflow["mode"] == "ask"
        await hub.get_session_status_event("missing")
        await hub.get_session_workflow_event("missing")
        events, stale = await hub.get_events_since("missing", last_event_id="evt-1")
        assert events == [] and stale is True
        with pytest.raises(KeyError):
            await hub.subscribe("missing")
        assert hub._sessions == {}

    asyncio.run(run())


def test_foreign_session_is_indistinguishable_from_missing(monkeypatch, tmp_path) -> None:
    """Anti-oracle: probing another principal's session id must give
    byte-identical refusals to probing a missing id, on the explicit
    resource paths, the resolve lane, and the automation lane."""

    async def run() -> None:
        agent = DummyAgent()
        client = await _start(monkeypatch, tmp_path, agent=agent)
        try:
            # Automation lane anti-oracle is the scoped-factory path;
            # static mode refuses the automation principal outright.
            await _use_scoped_provider(client, agent)
            hub = client.app["ui_hub"]
            owner_session = await hub.create_session(principal_id_for_email("owner@example.com"))
            missing_session = "missing-session-id"

            async def probe(session_id: str) -> list[tuple[int, dict]]:
                results: list[tuple[int, dict]] = []
                calls = [
                    client.get(f"/ui/api/sessions/{session_id}", headers=MEMBER),
                    client.get(f"/ui/api/sessions/{session_id}/history", headers=MEMBER),
                    client.get(f"/ui/api/sessions/{session_id}/files", headers=MEMBER),
                    client.get(f"/ui/api/sessions/{session_id}/runs/recovery", headers=MEMBER),
                    client.patch(
                        f"/ui/api/sessions/{session_id}/title",
                        headers=MEMBER,
                        json={"title": "hijacked"},
                    ),
                    client.delete(f"/ui/api/sessions/{session_id}", headers=MEMBER),
                ]
                for call in calls:
                    response = await call
                    results.append((response.status, await response.json()))
                return results

            foreign = await probe(owner_session)
            missing = await probe(missing_session)
            assert foreign == missing
            for status, payload in foreign:
                assert status == 404
                assert payload["error"]["code"] == "session_not_found"

            # Resolve lane (session id in the header): a foreign id is
            # refused with the same shape, not 403.
            resolve_foreign = await client.get(
                "/ui/api/status",
                headers={**MEMBER, "X-Slavik-Session": owner_session},
            )
            assert resolve_foreign.status == 404
            assert (await resolve_foreign.json())["error"]["code"] == "session_not_found"

            # Automation lane: the owner's session id in runtime meta
            # is refused like a missing session.
            automation = await client.post(
                "/v1/chat/completions",
                headers=API_BEARER,
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "read owner state"}],
                    "slavik_meta": {
                        "runtime_mode": "auto",
                        "runtime_session_id": owner_session,
                    },
                },
            )
            assert automation.status == 404
            assert (await automation.json())["error"]["code"] == "session_not_found"

            # The owner's own access still works.
            owner_status = await client.get(
                "/ui/api/status",
                headers={**OWNER, "X-Slavik-Session": owner_session},
            )
            assert owner_status.status == 200
            owner_get = await client.get(f"/ui/api/sessions/{owner_session}", headers=OWNER)
            assert owner_get.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_member_settings_payload_has_no_installation_config(monkeypatch, tmp_path) -> None:
    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            member = await client.get("/ui/api/settings", headers=MEMBER)
            assert member.status == 200
            member_settings = (await member.json())["settings"]
            for key in (
                "model",
                "model_config_snapshot",
                "context_budget_snapshot",
                "memory",
                "tools",
                "policy",
                "audio",
                "providers",
                "chatgpt_plan_available",
            ):
                assert key not in member_settings, key
            assert member_settings["can_manage_installation"] is False
            # Personal preferences stay available to the member.
            assert "preferences_etag" in member_settings
            assert "preferences_subject" in member_settings

            owner = await client.get("/ui/api/settings", headers=OWNER)
            assert owner.status == 200
            owner_settings = (await owner.json())["settings"]
            for key in ("model", "memory", "tools", "policy", "audio", "providers"):
                assert key in owner_settings, key
            assert owner_settings["can_manage_installation"] is True
        finally:
            await client.close()

    asyncio.run(run())


def test_member_embeddings_status_redacts_error(monkeypatch, tmp_path) -> None:
    from server.embedding_download import EmbeddingDownloadSnapshot

    class _StubManager:
        async def shutdown(self) -> None:
            return None

        async def status(self, model: str) -> EmbeddingDownloadSnapshot:
            return EmbeddingDownloadSnapshot(
                model=model,
                state="error",
                error="load failed: /home/owner/.cache/huggingface/hub/model",
            )

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            client.app["embedding_download_manager"] = _StubManager()
            member = await client.get("/ui/api/embeddings/status", headers=MEMBER)
            assert member.status == 200
            member_payload = await member.json()
            assert member_payload["state"] == "error"
            assert member_payload["error"] is None
            assert "install_command" not in member_payload
            assert member_payload["can_download"] is False
            assert member_payload["can_activate"] is False

            owner = await client.get("/ui/api/embeddings/status", headers=OWNER)
            assert owner.status == 200
            owner_payload = await owner.json()
            assert owner_payload["error"] == (
                "load failed: /home/owner/.cache/huggingface/hub/model"
            )
            assert "install_command" not in owner_payload
        finally:
            await client.close()

    asyncio.run(run())


def test_member_models_catalog_error_is_sanitized(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (
            [],
            "GET https://internal.example/v1/models failed: /home/owner/key",
        ),
    )

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            member = await client.get("/ui/api/models?provider=deepseek&strict=1", headers=MEMBER)
            assert member.status == 200
            member_rows = (await member.json())["providers"]
            assert len(member_rows) == 1
            assert member_rows[0]["error"] == "Каталог провайдера недоступен."
            assert "internal.example" not in json.dumps(member_rows)

            owner = await client.get("/ui/api/models?provider=deepseek&strict=1", headers=OWNER)
            assert owner.status == 200
            owner_rows = (await owner.json())["providers"]
            assert "internal.example" in owner_rows[0]["error"]
        finally:
            await client.close()

    asyncio.run(run())


class _RecordingWorkspaceAgent(DummyAgent):
    """Writes through the real workspace tool under the handler-set root."""

    def __init__(self) -> None:
        super().__init__()
        self.applied_root: str | None = None
        self.respond_root: str | None = None
        self.last_chat_interaction_id: str | None = None
        self.last_decision_packet = None
        self.last_approval_request = None

    def apply_runtime_workspace_root(self, workspace_root: str | None) -> None:
        self.applied_root = workspace_root
        self.runtime_workspace_root = workspace_root

    def call_tool(self, name, args=None, raw_input=None, **kwargs):
        if name == "workspace_write":
            return WriteFileTool().handle(ToolRequest(name=name, args=args or {}))
        return super().call_tool(name, args=args, raw_input=raw_input, **kwargs)

    def respond(self, messages, *, auto_capture=None):
        self.respond_root = str(get_runtime_workspace_root())
        self.last_chat_interaction_id = "recording-trace-id"
        return super().respond(messages, auto_capture=auto_capture)


def _legacy_sandbox(monkeypatch, tmp_path: Path) -> Path:
    legacy_root = tmp_path / "sandbox" / "project"
    legacy_root.mkdir(parents=True)
    (legacy_root / "owner-secret.txt").write_text("owner secret", encoding="utf-8")
    (legacy_root / "owner-only.txt").write_text("owner only", encoding="utf-8")
    (legacy_root / "owner-dir").mkdir()
    monkeypatch.setattr("server.http_api.WORKSPACE_ROOT", legacy_root)
    return legacy_root


def _member_root(legacy_root: Path) -> Path:
    return principal_workspace_root(
        principal_id=principal_id_for_email("member@example.com"),
        owner_principal_id=principal_id_for_email("owner@example.com"),
        legacy_workspace_root=legacy_root,
    )


def test_member_sandbox_workspace_is_isolated_from_owner(monkeypatch, tmp_path) -> None:
    legacy_root = _legacy_sandbox(monkeypatch, tmp_path)
    member_root = _member_root(legacy_root)
    agent = _RecordingWorkspaceAgent()

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path, agent=agent)
        try:
            await _use_scoped_provider(client, agent)
            hub = client.app["ui_hub"]
            owner_session = await hub.create_session(principal_id_for_email("owner@example.com"))
            member_session = await hub.create_session(principal_id_for_email("member@example.com"))
            owner_headers = {**OWNER, "X-Slavik-Session": owner_session}
            member_headers = {**MEMBER, "X-Slavik-Session": member_session}

            # Owner keeps the legacy root; member falls back to its own.
            owner_root = await client.get("/ui/api/workspace/root", headers=owner_headers)
            assert (await owner_root.json())["root_path"] == str(legacy_root)
            member_root_response = await client.get(
                "/ui/api/workspace/root", headers=member_headers
            )
            assert (await member_root_response.json())["root_path"] == str(member_root)

            # Tree/browse/file never expose owner files to the member.
            tree = await client.get("/ui/api/workspace/tree", headers=member_headers)
            assert tree.status == 200
            tree_payload = await tree.json()
            assert tree_payload["root_path"] == str(member_root)
            assert "owner-secret" not in json.dumps(tree_payload)
            browse = await client.get("/ui/api/workspace/browse", headers=member_headers)
            assert browse.status == 200
            browse_payload = await browse.json()
            assert browse_payload["path"] == str(member_root)
            assert "owner-dir" not in json.dumps(browse_payload["entries"])
            member_read = await client.get(
                "/ui/api/workspace/file?path=owner-secret.txt", headers=member_headers
            )
            assert member_read.status == 400
            assert "owner secret" not in await member_read.text()
            owner_read = await client.get(
                "/ui/api/workspace/file?path=owner-secret.txt", headers=owner_headers
            )
            assert owner_read.status == 200
            assert (await owner_read.json())["content"] == "owner secret"

            # Member cannot select the owner root; its own root works.
            select_owner = await client.post(
                "/ui/api/workspace/root/select",
                headers=member_headers,
                json={"root_path": str(legacy_root)},
            )
            assert select_owner.status == 409
            select_own = await client.post(
                "/ui/api/workspace/root/select",
                headers=member_headers,
                json={"root_path": str(member_root)},
            )
            assert select_own.status == 200

            # Member write of the same relative path lands in its own
            # root and leaves the owner file untouched.
            write = await client.put(
                "/ui/api/workspace/file",
                headers=member_headers,
                json={"path": "owner-secret.txt", "content": "member file"},
            )
            assert write.status == 200
            assert (legacy_root / "owner-secret.txt").read_text(encoding="utf-8") == (
                "owner secret"
            )
            assert (member_root / "owner-secret.txt").read_text(encoding="utf-8") == ("member file")

            # A persisted member root pointing at the owner tree (from
            # before the separation) is replaced by the member root.
            await hub.set_workspace_root(member_session, str(legacy_root))
            assert await hub.get_workspace_root(member_session) == str(member_root)
            member_read = await client.get(
                "/ui/api/workspace/file?path=owner-only.txt", headers=member_headers
            )
            assert member_read.status == 400
            assert "owner only" not in await member_read.text()
            git_diff = await client.get("/ui/api/workspace/git-diff", headers=member_headers)
            assert (await git_diff.json())["root_path"] == str(member_root)

            # Reverse direction: the owner cannot select a member
            # root, and a persisted owner root pointing at a member
            # tree is replaced by the legacy root. Admin role is not
            # a delegation grant over member files.
            select_member = await client.post(
                "/ui/api/workspace/root/select",
                headers=owner_headers,
                json={"root_path": str(member_root)},
            )
            assert select_member.status == 409
            await hub.set_workspace_root(owner_session, str(member_root))
            assert await hub.get_workspace_root(owner_session) == str(legacy_root)
            owner_root_response = await client.get("/ui/api/workspace/root", headers=owner_headers)
            assert (await owner_root_response.json())["root_path"] == str(legacy_root)

            # A member cannot select or persist another member's root.
            other_root = principal_workspace_root(
                principal_id=principal_id_for_email("other@example.com"),
                owner_principal_id=principal_id_for_email("owner@example.com"),
                legacy_workspace_root=legacy_root,
            )
            other_root.mkdir(parents=True, exist_ok=True)
            select_other = await client.post(
                "/ui/api/workspace/root/select",
                headers=member_headers,
                json={"root_path": str(other_root)},
            )
            assert select_other.status == 409
            await hub.set_workspace_root(member_session, str(other_root))
            assert await hub.get_workspace_root(member_session) == str(member_root)
        finally:
            await client.close()

    asyncio.run(run())


def test_member_workspace_outside_owner_tool_area(tmp_path) -> None:
    """Member fallback root lives outside the owner's sandbox/ area,
    and the member's own fs area contains no sibling member."""
    legacy_root = tmp_path / "sandbox" / "project"
    owner_id = principal_id_for_email("owner@example.com")
    member_root = _member_root(legacy_root)
    other_root = principal_workspace_root(
        principal_id=principal_id_for_email("other@example.com"),
        owner_principal_id=owner_id,
        legacy_workspace_root=legacy_root,
    )

    assert (
        principal_workspace_root(
            principal_id=owner_id,
            owner_principal_id=owner_id,
            legacy_workspace_root=legacy_root,
        )
        == legacy_root
    )
    assert member_root.parent.parent == tmp_path / "sandbox-principals"
    assert not member_root.is_relative_to(legacy_root.parent)
    # fallback_sandbox_root is fallback_root.parent for both: owner
    # sandbox/, member sandbox-principals/<hash>/ with no neighbours.
    assert not other_root.is_relative_to(member_root.parent)
    assert not member_root.is_relative_to(other_root.parent)
    assert not legacy_root.is_relative_to(member_root.parent)


def test_foreign_principal_workspace_both_directions(tmp_path) -> None:
    legacy_root = tmp_path / "sandbox" / "project"
    owner_id = principal_id_for_email("owner@example.com")
    member_id = principal_id_for_email("member@example.com")
    member_root = _member_root(legacy_root)
    other_root = principal_workspace_root(
        principal_id=principal_id_for_email("other@example.com"),
        owner_principal_id=owner_id,
        legacy_workspace_root=legacy_root,
    )

    def foreign(candidate: Path, principal: str) -> bool:
        return is_foreign_principal_workspace(
            candidate,
            principal_id=principal,
            owner_principal_id=owner_id,
            legacy_workspace_root=legacy_root,
        )

    # Owner: own legacy tree fine, any member tree foreign.
    assert not foreign(legacy_root, owner_id)
    assert not foreign(legacy_root / "sub", owner_id)
    assert not foreign(legacy_root.parent / "other", owner_id)
    assert foreign(member_root, owner_id)
    assert foreign(member_root.parent, owner_id)
    assert foreign(tmp_path / "sandbox-principals", owner_id)
    # Member: own tree fine, owner tree and sibling member foreign.
    assert not foreign(member_root, member_id)
    assert not foreign(member_root / "sub", member_id)
    assert foreign(legacy_root, member_id)
    assert foreign(legacy_root.parent, member_id)
    assert foreign(other_root, member_id)
    assert foreign(member_root.parent, member_id)
    # Pre-separation location is foreign for everyone.
    old_root = tmp_path / "sandbox" / "principals" / "abc" / "project"
    assert foreign(old_root, owner_id)
    assert foreign(old_root, member_id)
    # Outside both sandbox trees: index/yolo semantics unchanged.
    assert not foreign(tmp_path / "elsewhere", owner_id)
    assert not foreign(tmp_path / "elsewhere", member_id)


def test_filesystem_tool_cannot_cross_principal_trees(tmp_path) -> None:
    """Owner fs cannot read/write member files (relative or absolute
    path); member fs cannot reach owner or sibling-member files; own
    trees keep working."""
    from tools.filesystem_tool import FilesystemTool

    legacy_root = tmp_path / "sandbox" / "project"
    legacy_root.mkdir(parents=True)
    (legacy_root / "owner-secret.txt").write_text("owner secret", encoding="utf-8")
    member_root = _member_root(legacy_root)
    member_root.mkdir(parents=True)
    (member_root / "member-secret.txt").write_text("member secret", encoding="utf-8")
    other_root = principal_workspace_root(
        principal_id=principal_id_for_email("other@example.com"),
        owner_principal_id=principal_id_for_email("owner@example.com"),
        legacy_workspace_root=legacy_root,
    )
    other_root.mkdir(parents=True)
    (other_root / "other-secret.txt").write_text("other secret", encoding="utf-8")

    # Same binding as the app factory: fallback_sandbox_root is
    # fallback_root.parent (owner sandbox/, member its hash dir).
    owner_fs = FilesystemTool(sandbox_root_getter=lambda: legacy_root.parent)
    member_fs = FilesystemTool(sandbox_root_getter=lambda: member_root.parent)

    def call(tool: FilesystemTool, op: str, path: str, content: str = ""):
        return tool.handle(
            ToolRequest(name="fs", args={"op": op, "path": path, "content": content})
        )

    member_rel = f"../sandbox-principals/{member_root.parent.name}/project/member-secret.txt"
    for path in (member_rel, str(member_root / "member-secret.txt")):
        result = call(owner_fs, "read", path)
        assert not result.ok
        assert "member secret" not in json.dumps(result.data or {})
        assert not call(owner_fs, "write", path, "owner overwrite").ok
    assert (member_root / "member-secret.txt").read_text(encoding="utf-8") == "member secret"
    assert not call(owner_fs, "list", "../sandbox-principals").ok

    owner_rel = "../../../sandbox/project/owner-secret.txt"
    other_rel = f"../../{other_root.parent.name}/project/other-secret.txt"
    for path in (
        owner_rel,
        str(legacy_root / "owner-secret.txt"),
        other_rel,
        str(other_root / "other-secret.txt"),
    ):
        result = call(member_fs, "read", path)
        assert not result.ok
        assert "secret" not in json.dumps(result.data or {})
        assert not call(member_fs, "write", path, "member overwrite").ok
    assert (legacy_root / "owner-secret.txt").read_text(encoding="utf-8") == "owner secret"
    assert (other_root / "other-secret.txt").read_text(encoding="utf-8") == "other secret"

    # Own trees still work both ways.
    assert call(owner_fs, "read", "project/owner-secret.txt").data["output"] == "owner secret"
    assert call(owner_fs, "write", "project/owner-note.txt", "owner note").ok
    assert (legacy_root / "owner-note.txt").read_text(encoding="utf-8") == "owner note"
    assert call(member_fs, "read", "project/member-secret.txt").data["output"] == "member secret"
    assert call(member_fs, "write", "project/member-note.txt", "member note").ok
    assert (member_root / "member-note.txt").read_text(encoding="utf-8") == "member note"


def test_automation_without_session_uses_own_workspace_root(monkeypatch, tmp_path) -> None:
    legacy_root = _legacy_sandbox(monkeypatch, tmp_path)
    automation_root = principal_workspace_root(
        principal_id=_principal_id_from_token("api-test-token"),
        owner_principal_id=principal_id_for_email("owner@example.com"),
        legacy_workspace_root=legacy_root,
    )
    agent = _RecordingWorkspaceAgent()

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path, agent=agent)
        try:
            await _use_scoped_provider(client, agent)
            await client.app["runtime_model_state"].set_global_main(
                ModelConfig(provider="ollama", model="test")
            )
            response = await client.post(
                "/v1/chat/completions",
                headers=API_BEARER,
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert response.status == 200
            assert agent.applied_root == str(automation_root)
            assert agent.respond_root == str(automation_root)
            assert automation_root != legacy_root
        finally:
            await client.close()

    asyncio.run(run())


def test_project_tool_uses_caller_root_and_vectors(monkeypatch, tmp_path) -> None:
    from shared.models import VectorSearchResult
    from tools.project_tool import ProjectTool, handle_project_request

    legacy_root = _legacy_sandbox(monkeypatch, tmp_path)
    member_root = _member_root(legacy_root)
    member_root.mkdir(parents=True, exist_ok=True)
    (member_root / "member.py").write_text("member code", encoding="utf-8")
    owner_storage = principal_storage_paths(
        principal_id=principal_id_for_email("owner@example.com"),
        owner_principal_id=principal_id_for_email("owner@example.com"),
        memory_root=tmp_path / "memory",
    )
    member_storage = principal_storage_paths(
        principal_id=principal_id_for_email("member@example.com"),
        owner_principal_id=principal_id_for_email("owner@example.com"),
        memory_root=tmp_path / "memory",
    )
    indexed_paths: list[str] = []

    class _FakeVectorIndex:
        def __init__(self, db_path, **_kwargs) -> None:
            self.db_path = str(db_path)

        def ensure_runtime_ready(self) -> None:
            return

        def index_text(self, path, content, namespace="default", meta=None) -> None:
            indexed_paths.append(path)

        def search(self, query, namespace="default", top_k=5):
            if self.db_path == str(owner_storage.vectors_db):
                return [
                    VectorSearchResult(
                        path=str(legacy_root / "owner-secret.txt"),
                        snippet="owner secret",
                        score=0.9,
                    )
                ]
            return []

        def close(self) -> None:
            return

    monkeypatch.setattr("tools.project_tool.VectorIndex", _FakeVectorIndex)
    find_request = ToolRequest(name="project", args={"cmd": "find", "args": ["secret"]})

    member_find = handle_project_request(
        find_request,
        workspace_root=member_root,
        vectors_db_path=member_storage.vectors_db,
    )
    assert member_find.ok
    assert member_find.data["matches"] == []
    assert "owner secret" not in json.dumps(member_find.data)

    owner_find = handle_project_request(
        find_request,
        workspace_root=legacy_root,
        vectors_db_path=owner_storage.vectors_db,
    )
    assert owner_find.ok
    assert len(owner_find.data["matches"]) == 2

    # Index walks only the caller's root.
    member_index = handle_project_request(
        ToolRequest(name="project", args={"cmd": "index", "args": ["."]}),
        workspace_root=member_root,
        vectors_db_path=member_storage.vectors_db,
    )
    assert member_index.ok
    assert indexed_paths == [str(member_root / "member.py")]

    # The Agent-bound tool resolves root/vectors through its getters.
    tool = ProjectTool(
        workspace_root_getter=lambda: member_root,
        vectors_db_path_getter=lambda: member_storage.vectors_db,
    )
    assert tool.handle(find_request).data["matches"] == []


def test_member_session_model_error_is_sanitized(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (
            [],
            "GET https://internal.example/v1/models failed: /home/owner/key",
        ),
    )

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            member_session = await hub.create_session(principal_id_for_email("member@example.com"))
            member = await client.post(
                "/ui/api/session-model",
                headers={**MEMBER, "X-Slavik-Session": member_session},
                json={"provider": "deepseek", "model": "deepseek-chat"},
            )
            assert member.status == 502
            member_payload = await member.json()
            assert member_payload["error"]["message"] == "Каталог провайдера недоступен."
            assert "internal.example" not in json.dumps(member_payload)

            owner_session = await hub.create_session(principal_id_for_email("owner@example.com"))
            owner = await client.post(
                "/ui/api/session-model",
                headers={**OWNER, "X-Slavik-Session": owner_session},
                json={"provider": "deepseek", "model": "deepseek-chat"},
            )
            assert owner.status == 502
            assert "internal.example" in (await owner.json())["error"]["message"]
        finally:
            await client.close()

    asyncio.run(run())


def test_workspace_owned_root_candidate_uses_owner_principal(monkeypatch, tmp_path) -> None:
    """Regression: _resolve_owned_root_candidate resolves
    _owner_principal_id from server.http.common.auth (no NameError)
    and binds a member candidate to the member root, not legacy."""
    from types import SimpleNamespace

    from server.http.handlers import workspace as workspace_handlers

    legacy_root = _legacy_sandbox(monkeypatch, tmp_path)
    member_root = _member_root(legacy_root)
    member_root.mkdir(parents=True)
    monkeypatch.setattr(
        workspace_handlers,
        "_agent_scope",
        lambda request, session_id: SimpleNamespace(
            principal_id=principal_id_for_email("member@example.com")
        ),
    )
    request = SimpleNamespace(
        app={
            "auth_config": HttpAuthConfig(
                api_token="",
                allow_unauth_local=False,
                browser_auth_mode="cloudflare",
                owner_email="owner@example.com",
            )
        }
    )

    candidate = workspace_handlers._resolve_owned_root_candidate(
        request, "session-1", str(member_root), policy_profile="sandbox"
    )
    assert candidate == member_root.resolve()
    with pytest.raises(ValueError):
        workspace_handlers._resolve_owned_root_candidate(
            request, "session-1", str(legacy_root), policy_profile="sandbox"
        )


def test_diff_workspace_root_accepts_path_and_str(tmp_path) -> None:
    """Regression: runtime/fallback roots accept Path or str shapes."""
    from core.agent_tools import AgentToolsMixin

    agent = AgentToolsMixin.__new__(AgentToolsMixin)
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    fallback_root = tmp_path / "fallback"
    fallback_root.mkdir()

    agent.runtime_workspace_root = runtime_root  # Path, not str
    agent.fallback_workspace_root = str(fallback_root)
    assert agent._diff_workspace_root() == runtime_root
    assert agent._normalize_workspace_path("a.txt") == runtime_root / "a.txt"

    agent.runtime_workspace_root = None
    assert agent._diff_workspace_root() == Path(str(fallback_root))

    agent.fallback_workspace_root = fallback_root
    assert agent._diff_workspace_root() == fallback_root

    agent.apply_runtime_workspace_root(runtime_root)  # Path accepted
    assert agent.runtime_workspace_root == str(runtime_root.resolve())


def test_project_index_new_principal_without_dirs(monkeypatch, tmp_path) -> None:
    """Regression: project index for a brand-new principal creates the
    workspace root and vectors DB parent instead of failing to open."""
    import sqlite3

    from tools.project_tool import handle_project_request

    member_root = tmp_path / "sandbox-principals" / "abc" / "project"
    vectors_db = tmp_path / "memory" / "principals" / "abc" / "vectors.db"
    assert not member_root.exists()
    assert not vectors_db.parent.exists()

    class _SqliteVectorIndex:
        def __init__(self, db_path, **_kwargs) -> None:
            # Real sqlite open: raises if the parent dir is missing.
            self.conn = sqlite3.connect(str(db_path))

        def ensure_runtime_ready(self) -> None:
            return

        def index_text(self, path, content, namespace="default", meta=None) -> None:
            return

        def close(self) -> None:
            self.conn.close()

    monkeypatch.setattr("tools.project_tool.VectorIndex", _SqliteVectorIndex)
    result = handle_project_request(
        ToolRequest(name="project", args={"cmd": "index", "args": ["."]}),
        workspace_root=member_root,
        vectors_db_path=vectors_db,
    )
    assert result.ok, result
    assert member_root.is_dir()
    assert vectors_db.is_file()


class _PinnedMemoryAgent(DummyAgent):
    """Static agent whose pinned memory is the owner's legacy store."""

    def list_pinned_memory_atoms(self, limit):
        return [{"stable_key": "owner-pinned-secret", "text": "owner only"}]


def test_static_agent_refuses_member_and_automation(monkeypatch, tmp_path) -> None:
    """Static mode carries the owner's legacy roots/state: member and
    automation principals are refused explicitly, never served from the
    owner's memory; the owner keeps working."""

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path, agent=_PinnedMemoryAgent())
        try:
            owner = await client.get("/ui/api/memory/pinned", headers=OWNER)
            assert owner.status == 200
            assert "owner-pinned-secret" in json.dumps(await owner.json())

            member = await client.get("/ui/api/memory/pinned", headers=MEMBER)
            assert member.status == 403
            member_payload = await member.json()
            assert member_payload["error"]["code"] == "owner_required"
            assert "owner-pinned-secret" not in json.dumps(member_payload)

            await client.app["runtime_model_state"].set_global_main(
                ModelConfig(provider="ollama", model="test")
            )
            for headers in (API_BEARER, ADMIN_BEARER):
                automation = await client.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "slavik",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert automation.status == 403
                assert (await automation.json())["error"]["code"] == "owner_required"
            # The refusal happens before Run admission: no task run was
            # recorded for the refused automation calls (DOT P2 #385).
            import sqlite3

            run_db = client.app["task_run_store"].path
            with sqlite3.connect(run_db) as conn:
                (run_count,) = conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()
            assert run_count == 0
        finally:
            await client.close()

    asyncio.run(run())


def test_session_download_and_export_bind_to_principal_root(monkeypatch, tmp_path) -> None:
    """Session download resolves relative to the session principal's root.

    File-list authorization (the path is in the session's file list)
    must not widen that root: a same-named file in another principal's
    tree, a persisted foreign root, and a foreign session id all fail
    to reach the other principal's content. Export carries only the
    caller's own sessions.
    """
    legacy_root = _legacy_sandbox(monkeypatch, tmp_path)
    member_root = _member_root(legacy_root)
    member_root.mkdir(parents=True)
    (legacy_root / "report.txt").write_text("owner report", encoding="utf-8")
    (member_root / "report.txt").write_text("member report", encoding="utf-8")

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            owner_session = await hub.create_session(principal_id_for_email("owner@example.com"))
            member_session = await hub.create_session(principal_id_for_email("member@example.com"))
            await hub.merge_session_files(owner_session, ["report.txt", "owner-only.txt"])
            await hub.merge_session_files(member_session, ["report.txt", "owner-only.txt"])
            await hub.append_session_artifact(
                owner_session,
                {
                    "id": "owner-artifact",
                    "kind": "output",
                    "artifact_kind": "file",
                    "title": "owner artifact",
                    "content": "owner artifact content",
                    "file_name": "owner-artifact.txt",
                    "file_ext": "txt",
                    "file_content": "owner artifact content",
                    "display_target": "canvas",
                },
            )

            # Same relative name in both trees: each principal downloads
            # its own root's file.
            owner_download = await client.get(
                f"/ui/api/sessions/{owner_session}/files/download?path=report.txt",
                headers=OWNER,
            )
            assert owner_download.status == 200
            assert await owner_download.text() == "owner report"
            member_download = await client.get(
                f"/ui/api/sessions/{member_session}/files/download?path=report.txt",
                headers=MEMBER,
            )
            assert member_download.status == 200
            assert await member_download.text() == "member report"

            # owner-only.txt (created by _legacy_sandbox) exists only
            # in the owner root, not in the member root: the owner
            # downloads it, while the member file list authorizing the
            # same name does not widen the member root to reach it.
            assert (legacy_root / "owner-only.txt").is_file()
            assert not (member_root / "owner-only.txt").exists()
            owner_only_download = await client.get(
                f"/ui/api/sessions/{owner_session}/files/download?path=owner-only.txt",
                headers=OWNER,
            )
            assert owner_only_download.status == 200
            assert await owner_only_download.text() == "owner only"
            member_owner_only = await client.get(
                f"/ui/api/sessions/{member_session}/files/download?path=owner-only.txt",
                headers=MEMBER,
            )
            assert member_owner_only.status == 404
            assert (await member_owner_only.json())["error"]["code"] == ("session_file_not_found")

            # A persisted foreign root (pre-separation state, poked past
            # the set-time policy) is replaced by the caller's own root
            # at download time, in both directions.
            hub._sessions[member_session].workspace_root = str(legacy_root)
            member_download = await client.get(
                f"/ui/api/sessions/{member_session}/files/download?path=report.txt",
                headers=MEMBER,
            )
            assert member_download.status == 200
            assert await member_download.text() == "member report"
            hub._sessions[owner_session].workspace_root = str(member_root)
            owner_download = await client.get(
                f"/ui/api/sessions/{owner_session}/files/download?path=report.txt",
                headers=OWNER,
            )
            assert owner_download.status == 200
            assert await owner_download.text() == "owner report"
            hub._sessions[member_session].workspace_root = None
            hub._sessions[owner_session].workspace_root = None

            # Foreign download paths are indistinguishable from missing.
            for suffix in (
                "files/download?path=report.txt",
                "artifacts/owner-artifact/download",
                "artifacts/download-all",
            ):
                foreign = await client.get(
                    f"/ui/api/sessions/{owner_session}/{suffix}", headers=MEMBER
                )
                missing = await client.get(
                    f"/ui/api/sessions/missing-session-id/{suffix}", headers=MEMBER
                )
                foreign_payload = await foreign.json()
                assert (foreign.status, foreign_payload) == (
                    missing.status,
                    await missing.json(),
                )
                assert foreign.status == 404
                assert foreign_payload["error"]["code"] == "session_not_found"
                assert "owner" not in json.dumps(foreign_payload)

            # The owner's own artifact downloads still work.
            artifact_download = await client.get(
                f"/ui/api/sessions/{owner_session}/artifacts/owner-artifact/download",
                headers=OWNER,
            )
            assert artifact_download.status == 200
            assert await artifact_download.text() == "owner artifact content"
            download_all = await client.get(
                f"/ui/api/sessions/{owner_session}/artifacts/download-all",
                headers=OWNER,
            )
            assert download_all.status == 200
            assert await download_all.text() == "owner artifact content"

            # Export carries only the caller's own sessions.
            member_export = await client.get("/ui/api/settings/chats/export", headers=MEMBER)
            assert member_export.status == 200
            member_payload = await member_export.json()
            assert [item["session_id"] for item in member_payload["sessions"]] == [member_session]
            assert "owner artifact content" not in json.dumps(member_payload)
            owner_export = await client.get("/ui/api/settings/chats/export", headers=OWNER)
            assert owner_export.status == 200
            owner_payload = await owner_export.json()
            assert [item["session_id"] for item in owner_payload["sessions"]] == [owner_session]
        finally:
            await client.close()

    asyncio.run(run())


def test_remaining_metadata_reads_are_principal_scoped(monkeypatch, tmp_path) -> None:
    """Metadata reads not covered by the anti-oracle gate stay scoped.

    Explicit-resource reads refuse a foreign session exactly like a
    missing one; resolve-lane reads (session id in the header) refuse
    a foreign id instead of serving the other principal's state;
    installation metadata (desktop approvals, ChatGPT plan, model
    capabilities) is owner-only; list reads carry only the caller's
    own sessions/folders; bridge effects reject a foreign principal
    filter; memory items are bound to the caller's subject.
    """
    legacy_root = _legacy_sandbox(monkeypatch, tmp_path)
    member_root = _member_root(legacy_root)
    member_root.mkdir(parents=True)
    (member_root / "report.txt").write_text("member report", encoding="utf-8")
    owner_id = principal_id_for_email("owner@example.com")
    member_id = principal_id_for_email("member@example.com")

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            owner_session = await hub.create_session(owner_id)
            member_session = await hub.create_session(member_id)
            await hub.set_session_output(owner_session, "owner output")
            await hub.create_folder("owner folder", owner_id)
            await hub.create_folder("member folder", member_id)

            # List reads carry only the caller's own records.
            member_sessions = await client.get("/ui/api/sessions", headers=MEMBER)
            assert member_sessions.status == 200
            assert [item["session_id"] for item in (await member_sessions.json())["sessions"]] == [
                member_session
            ]
            member_folders = await client.get("/ui/api/folders", headers=MEMBER)
            assert member_folders.status == 200
            assert [item["name"] for item in (await member_folders.json())["folders"]] == [
                "member folder"
            ]

            # Explicit-resource metadata: foreign == missing.
            for suffix in (
                "output",
                "runs/recovery",
                "runs/00000000-0000-4000-8000-000000000001/recovery-evidence",
            ):
                foreign = await client.get(
                    f"/ui/api/sessions/{owner_session}/{suffix}", headers=MEMBER
                )
                missing = await client.get(
                    f"/ui/api/sessions/missing-session-id/{suffix}", headers=MEMBER
                )
                foreign_payload = await foreign.json()
                assert (foreign.status, foreign_payload) == (
                    missing.status,
                    await missing.json(),
                )
                assert foreign.status == 404
                assert foreign_payload["error"]["code"] == "session_not_found"
                assert "owner output" not in json.dumps(foreign_payload)

            # Paused-model metadata is bound to the header session owner.
            foreign_paused = await client.get(
                "/ui/api/session/paused-model-request",
                headers={**MEMBER, "X-Slavik-Session": owner_session},
            )
            missing_paused = await client.get(
                "/ui/api/session/paused-model-request",
                headers={**MEMBER, "X-Slavik-Session": "missing-session-id"},
            )
            assert foreign_paused.status == missing_paused.status == 404
            assert await foreign_paused.json() == await missing_paused.json()

            # Resolve-lane reads refuse a foreign session id outright
            # (a missing id would create the caller's own session, so
            # only the foreign refusal is asserted here).
            for path in (
                "/ui/api/status",
                "/ui/api/state",
                "/ui/api/workspace/root",
                "/ui/api/workspace/browse",
                "/ui/api/workspace/tree",
                "/ui/api/workspace/file?path=report.txt",
                "/ui/api/workspace/git/status",
                "/ui/api/workspace/git-diff",
                "/ui/api/session/security",
                "/ui/api/terminal",
                "/ui/api/terminal/stream",
            ):
                foreign = await client.get(
                    path, headers={**MEMBER, "X-Slavik-Session": owner_session}
                )
                assert foreign.status == 404, path
                payload = await foreign.json()
                assert payload["error"]["code"] == "session_not_found", path
                assert str(legacy_root) not in json.dumps(payload), path
            foreign_events = await client.get(
                f"/ui/api/chat/events/{owner_session}", headers=MEMBER
            )
            assert foreign_events.status == 404
            assert (await foreign_events.json())["error"]["code"] == "session_not_found"

            # Installation metadata is owner-only.
            for path in (
                "/ui/api/desktop/approvals",
                "/ui/api/chatgpt-plan",
                f"/ui/api/sessions/{member_session}/model/capabilities",
            ):
                member_response = await client.get(path, headers=MEMBER)
                assert member_response.status == 403, path
                assert (await member_response.json())["error"]["code"] == ("owner_required"), path

            # Bridge effects reject a foreign principal filter; the
            # caller's own (empty) page still reads.
            foreign_effects = await client.get(
                f"/ui/api/bridge/effects?principal_id={owner_id}", headers=MEMBER
            )
            assert foreign_effects.status == 403
            assert (await foreign_effects.json())["error"]["code"] == "forbidden"
            own_effects = await client.get("/ui/api/bridge/effects", headers=MEMBER)
            assert own_effects.status == 200

            # Memory items are bound to the caller's own subject.
            member_memory = await client.get("/ui/api/memory/items", headers=MEMBER)
            owner_memory = await client.get("/ui/api/memory/items", headers=OWNER)
            assert member_memory.status == owner_memory.status == 200
            assert (await member_memory.json())["preferences_subject"] != (
                await owner_memory.json()
            )["preferences_subject"]

            # The member's own metadata reads still work.
            member_headers = {**MEMBER, "X-Slavik-Session": member_session}
            member_status = await client.get("/ui/api/status", headers=member_headers)
            assert member_status.status == 200
            member_root_response = await client.get(
                "/ui/api/workspace/root", headers=member_headers
            )
            assert member_root_response.status == 200
            assert (await member_root_response.json())["root_path"] == str(member_root)
            member_terminal = await client.get("/ui/api/terminal", headers=member_headers)
            assert member_terminal.status == 200
            assert str(legacy_root) not in json.dumps(await member_terminal.json())
        finally:
            await client.close()

    asyncio.run(run())
