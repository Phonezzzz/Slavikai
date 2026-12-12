"""Principal isolation gates: import sanitization, per-principal prune,
automation trace ownership, and owner-only host privileges.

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
from server.http.app import create_app
from server.http.common.auth import _principal_id_from_token
from server.http.common.request_identity import VerifiedAccessClaims
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent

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
                assert await hub.get_workspace_root(session_id) is None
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


def _seed_trace(trace_log: Path, trace_id: str) -> None:
    tracer = Tracer(path=trace_log)
    tracer.log("user_input", "secret owner input")
    tracer.log("interaction_logged", "done", {"interaction_id": trace_id})


def test_automation_trace_requires_ownership_or_admin(monkeypatch, tmp_path) -> None:
    trace_log = tmp_path / "trace.log"
    _seed_trace(trace_log, "owner-trace-id")
    _seed_trace(trace_log, "automation-trace-id")
    monkeypatch.setattr("server.http_api.TRACE_LOG", trace_log)
    monkeypatch.setattr("server.http_api.TOOL_CALLS_LOG", tmp_path / "tool_calls.log")
    agent = _FeedbackAgent()

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path, agent=agent)
        try:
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
            assert (await own.json())["trace_id"] == "automation-trace-id"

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
        lambda: {"status": "started", "models": ["llama3.1:8b"]},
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
    async def run() -> None:
        client = await _start(monkeypatch, tmp_path)
        try:
            hub = client.app["ui_hub"]
            member_session = await hub.create_session(principal_id_for_email("member@example.com"))
            await hub.set_workspace_root(member_session, str(tmp_path))
            forbidden = await _security_post(client, MEMBER, member_session, "yolo")
            assert forbidden.status == 403
            assert (await forbidden.json())["error"]["code"] == "owner_required"
            assert await hub.get_session_policy(member_session) == {"profile": "sandbox"}

            allowed = await _security_post(client, MEMBER, member_session, "index")
            assert allowed.status == 200
            assert await hub.get_session_policy(member_session) == {"profile": "index"}
            # Sandbox requires a root inside the sandbox workspace.
            from server.http_api import WORKSPACE_ROOT

            await hub.set_workspace_root(member_session, str(WORKSPACE_ROOT))
            allowed = await _security_post(client, MEMBER, member_session, "sandbox")
            assert allowed.status == 200
            assert await hub.get_session_policy(member_session) == {"profile": "sandbox"}

            owner_session = await hub.create_session(principal_id_for_email("owner@example.com"))
            await hub.set_workspace_root(owner_session, str(tmp_path))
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
