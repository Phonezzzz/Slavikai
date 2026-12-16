from __future__ import annotations

import sqlite3

import pytest

from core.agent_response import AgentResponse
from core.approval_policy import ApprovalPrompt, ApprovalRequest
from core.plan_execute import PlanLoopCheckpoint, PlanLoopCheckpoints
from core.tool_loop import ToolLoopContinuation
from llm.types import ModelConfig
from server.http.common.auth import UI_AUTH_COOKIE, _ui_auth_cookie_value
from tests.ui_api.fakes import _session_security_headers

# ruff: noqa: F403,F405
from .fakes import *


def test_ui_api_requires_browser_identity_by_default() -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="ui-auth-required",
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        server = TestServer(app)
        client = TestClient(server)
        await client.start_server()
        try:
            response = await client.get("/ui/api/status")
            assert response.status == 401
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "unauthorized"
        finally:
            await client.close()

    asyncio.run(run())


def test_explicit_local_bypass_reports_local_identity() -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get("/ui/api/auth/status")
            payload = await response.json()
            assert response.status == 200
            assert payload["authenticated"] is True
            assert payload["auth_required"] is False
            assert payload["auth_method"] == "local"
            assert payload["principal_id"] == "local_unauth"
            assert payload["role"] == "owner"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_trace_diagnostics_and_feedback_stay_in_browser_principal_lane(
    monkeypatch,
) -> None:
    class FeedbackAgent(DummyAgent):
        def __init__(self) -> None:
            super().__init__()
            self.feedback_ids: list[str] = []

        def record_feedback_event(
            self,
            *,
            interaction_id: str,
            rating,
            labels=None,
            free_text=None,
        ) -> None:
            del rating, labels, free_text
            self.feedback_ids.append(interaction_id)

    monkeypatch.setattr(
        "server.http.handlers.slavik._parse_trace_log",
        lambda _path: [
            {
                "timestamp": "2026-01-01 00:00:00",
                "event": "user_input",
                "message": "hello",
                "meta": {},
            },
            {
                "timestamp": "2026-01-01 00:00:01",
                "event": "interaction_logged",
                "message": "done",
                "meta": {"interaction_id": "owned-trace"},
            },
        ],
    )
    monkeypatch.setattr(
        "server.http.handlers.slavik._tool_calls_for_trace_id",
        lambda trace_id, principal_id=None: [{"tool": "workspace_read", "ok": True}]
        if trace_id == "owned-trace"
        else None,
    )

    async def run() -> None:
        agent = FeedbackAgent()
        app = create_app(
            agent=agent,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
        )
        hub = app["ui_hub"]
        owned_session = await hub.create_session("local_unauth")
        await hub.append_message(
            owned_session,
            hub.create_message(role="assistant", content="ok", trace_id="owned-trace"),
            lane="chat",
        )
        foreign_session = await hub.create_session("foreign-principal")
        await hub.append_message(
            foreign_session,
            hub.create_message(role="assistant", content="no", trace_id="foreign-trace"),
            lane="chat",
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            trace = await client.get("/ui/api/trace/owned-trace")
            assert trace.status == 200
            assert (await trace.json())["trace_id"] == "owned-trace"

            tool_calls = await client.get("/ui/api/tool-calls/owned-trace")
            assert tool_calls.status == 200
            assert (await tool_calls.json())["tool_calls"][0]["tool"] == "workspace_read"

            feedback = await client.post(
                "/ui/api/feedback",
                json={
                    "interaction_id": "owned-trace",
                    "rating": "good",
                    "labels": [],
                    "free_text": None,
                },
            )
            assert feedback.status == 200
            assert agent.feedback_ids == ["owned-trace"]

            foreign = await client.get("/ui/api/trace/foreign-trace")
            assert foreign.status == 404
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_login_cookie_authenticates_browser_without_exposing_token() -> None:
    async def run() -> None:
        token = "ui-browser-token"
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token=token,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            status_response = await client.get("/ui/api/auth/status")
            assert status_response.status == 200
            assert (await status_response.json())["authenticated"] is False

            rejected = await client.post("/ui/api/auth/login", json={"token": "wrong"})
            assert rejected.status == 401

            login = await client.post("/ui/api/auth/login", json={"token": token})
            assert login.status == 200
            cookie = login.cookies[UI_AUTH_COOKIE]
            assert cookie.value != token
            assert cookie["httponly"] is True
            assert cookie["samesite"] == "Strict"

            protected = await client.get(
                "/ui/api/status",
                headers={"Cookie": f"{UI_AUTH_COOKIE}={cookie.value}"},
            )
            assert protected.status == 200

            client.session.cookie_jar.clear()
            bearer = await client.get(
                "/ui/api/status",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert bearer.status == 401

            logout = await client.post("/ui/api/auth/logout")
            assert logout.status == 200
            assert logout.cookies[UI_AUTH_COOKIE]["max-age"] == "0"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_models_inception_docs_fallback_returns_mercury_2(monkeypatch) -> None:
    monkeypatch.setenv("INCEPTION_API_KEY", "inc-test-key")

    def _fail_get(*args, **kwargs):  # noqa: ANN001
        del args, kwargs
        raise RuntimeError("api down")

    monkeypatch.setattr("server.http.common.ui_settings.requests.get", _fail_get)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.get("/ui/api/models?provider=inception")
            assert response.status == 200
            payload = await response.json()
            providers = payload.get("providers")
            assert isinstance(providers, list)
            assert len(providers) == 1
            item = providers[0]
            assert isinstance(item, dict)
            assert item.get("provider") == "inception"
            assert item.get("models") == ["mercury-2"]
            assert item.get("catalog_source") == "documented"
            assert item.get("error") is None
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_models_summary_returns_provider_shell_without_fetch(monkeypatch) -> None:
    def _unexpected_fetch(provider: str) -> tuple[list[str], str | None]:
        raise AssertionError(f"unexpected model fetch for {provider}")

    monkeypatch.setattr("server.http_api._fetch_provider_models", _unexpected_fetch)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.get("/ui/api/models?summary=1")
            assert response.status == 200
            payload = await response.json()
            providers = payload.get("providers")
            assert isinstance(providers, list)
            names = {item.get("provider") for item in providers if isinstance(item, dict)}
            assert names == {"local", "openrouter", "xai", "inception", "deepseek"}
            for item in providers:
                assert isinstance(item, dict)
                assert item.get("models") == []
                assert item.get("catalog_source") == "not_checked"
                assert item.get("error") is None
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_models_strict_local_does_not_return_fallback(monkeypatch) -> None:
    def _fail_get(*args, **kwargs):  # noqa: ANN001
        del args, kwargs
        raise RuntimeError("ollama down")

    monkeypatch.setattr("server.http.common.ui_settings.requests.get", _fail_get)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.get("/ui/api/models?provider=local&strict=1")
            assert response.status == 200
            payload = await response.json()
            providers = payload.get("providers")
            assert isinstance(providers, list)
            assert len(providers) == 1
            item = providers[0]
            assert isinstance(item, dict)
            assert item.get("provider") == "local"
            assert item.get("models") == []
            error = item.get("error")
            assert isinstance(error, str)
            assert "Не удалось получить список моделей провайдера local" in error
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_local_ollama_start_returns_models(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http.handlers.sessions._start_local_ollama_runtime",
        lambda access: {"status": "started", "models": ["llama3.1:8b"]},
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.post("/ui/api/local/ollama/start")
            assert response.status == 200
            payload = await response.json()
            assert payload.get("provider") == "local"
            assert payload.get("status") == "started"
            assert payload.get("models") == ["llama3.1:8b"]
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_model_accepts_inception_mercury_2(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["mercury-2"], None)
        if provider == "inception"
        else (["local-default"], None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            response = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "inception", "model": "mercury-2"},
            )
            assert response.status == 200
            payload = await response.json()
            selected = payload.get("selected_model")
            assert isinstance(selected, dict)
            assert selected.get("provider") == "inception"
            assert selected.get("model") == "mercury-2"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_model_updates_runtime_override_and_delete_clears_it(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["local-default"], None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            response = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "local", "model": "local-default"},
            )
            assert response.status == 200

            runtime_model_state = client.server.app["runtime_model_state"]
            selected = await runtime_model_state.get_session_override(session_id)
            assert isinstance(selected, ModelConfig)
            assert selected.provider == "local"
            assert selected.model == "local-default"

            delete_resp = await client.delete(f"/ui/api/sessions/{session_id}")
            assert delete_resp.status == 200
            assert await runtime_model_state.get_session_override(session_id) is None
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_policy_rejects_unknown_profile() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)
            status, payload = await _set_session_policy_via_api(
                client,
                session_id=session_id,
                policy_profile="invalid",
            )
            assert status == 400
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_request_error"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_policy_set_updates_session_state() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            status, payload = await _set_session_policy_via_api(
                client,
                session_id=session_id,
                policy_profile="yolo",
                confirm_yolo=True,
            )
            assert status == 200
            policy = payload.get("policy")
            assert isinstance(policy, dict)
            assert policy.get("profile") == "yolo"
            assert "yolo_armed" not in policy
            assert "safe_mode_effective" not in policy
            tools_state = payload.get("tools_state")
            assert isinstance(tools_state, dict)
            assert tools_state.get("safe_mode") is False

            hub: UIHub = client.server.app["ui_hub"]
            stored_policy = await hub.get_session_policy(session_id)
            assert stored_policy == {"profile": "yolo"}
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_security_get_and_post_updates_state() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            update_resp = await client.post(
                "/ui/api/session/security",
                headers=await _session_security_headers(client, {"X-Slavik-Session": session_id}),
                json={
                    "tools": {"state": {"shell": True, "web": True}},
                    "policy": {"profile": "sandbox"},
                },
            )
            assert update_resp.status == 200
            update_payload = await update_resp.json()
            tools_state = update_payload.get("tools_state")
            assert isinstance(tools_state, dict)
            assert tools_state.get("shell") is True
            assert tools_state.get("web") is True
            assert tools_state.get("safe_mode") is True
            policy = update_payload.get("policy")
            assert isinstance(policy, dict)
            assert policy.get("profile") == "sandbox"
            assert "yolo_armed" not in policy
            assert "safe_mode_effective" not in policy

            get_resp = await client.get(
                "/ui/api/session/security",
                headers={"X-Slavik-Session": session_id},
            )
            assert get_resp.status == 200
            get_payload = await get_resp.json()
            get_tools = get_payload.get("tools_state")
            assert isinstance(get_tools, dict)
            assert get_tools.get("shell") is True
            assert get_tools.get("web") is True
            assert get_tools.get("safe_mode") is True
            assert get_payload.get("session_id") == session_id
            for key in ("fs", "shell", "web", "project", "img", "tts", "stt", "safe_mode"):
                assert isinstance(get_tools.get(key), bool)
            get_policy = get_payload.get("policy")
            assert isinstance(get_policy, dict)
            assert get_policy.get("profile") == "sandbox"
            assert "yolo_armed" not in get_policy
            assert "safe_mode_effective" not in get_policy
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_policy_requires_confirm_for_yolo() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)
            status, payload = await _set_session_policy_via_api(
                client,
                session_id=session_id,
                policy_profile="yolo",
            )
            assert status == 400
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "yolo_confirmation_required"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_security_rejects_policy_yolo_armed_field() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            response = await client.post(
                "/ui/api/session/security",
                headers=await _session_security_headers(client, {"X-Slavik-Session": session_id}),
                json={"policy": {"profile": "sandbox", "yolo_armed": True}},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_request_error"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_security_rejects_tools_safe_mode_field() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            response = await client.post(
                "/ui/api/session/security",
                headers=await _session_security_headers(client, {"X-Slavik-Session": session_id}),
                json={"tools": {"state": {"safe_mode": False, "web": True}}},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_request_error"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_policy_conflict_when_root_incompatible(tmp_path, monkeypatch) -> None:
    async def run() -> None:
        fake_home = tmp_path / "fake-home"
        fake_home.mkdir(parents=True, exist_ok=True)
        inside_home = fake_home / "project"
        inside_home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("server.http_api.Path.home", lambda: fake_home)

        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(inside_home))

            status, payload = await _set_session_policy_via_api(
                client,
                session_id=session_id,
                policy_profile="index",
            )
            assert status == 409
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "policy_root_incompatible"

            policy = await hub.get_session_policy(session_id)
            assert policy.get("profile") == "sandbox"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_status_endpoint() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            resp = await client.get("/ui/api/status")
            assert resp.status == 200
            payload = await resp.json()
            assert payload.get("ok") is True
            session_id = payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            assert resp.headers.get("X-Slavik-Session") == session_id
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_endpoint() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            selected_model = await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Ping"},
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            response_session_id = payload.get("session_id")
            assert payload.get("lane") == "chat"
            messages = payload.get("messages", [])
            workspace_messages = payload.get("workspace_messages")
            assert isinstance(response_session_id, str)
            assert response_session_id
            assert isinstance(messages, list)
            assert messages
            assert isinstance(workspace_messages, list)
            assert workspace_messages == []
            assert resp.headers.get("X-Slavik-Session") == response_session_id
            selected = payload.get("selected_model")
            assert isinstance(selected, dict)
            assert selected.get("provider") == "local"
            assert selected.get("model") == selected_model
            display = payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "chat"
            assert display.get("forced") is False
            artifacts = payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert artifacts == []
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_canvas_topic_stays_in_chat_without_artifact() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/chat/send",
                json={
                    "content": (
                        "Explain why canvas/storage/API flow should not duplicate "
                        "ordinary assistant answers."
                    )
                },
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            display = payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "chat"
            artifacts = payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert artifacts == []
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_uses_global_runtime_model_when_session_override_missing() -> None:
    async def run() -> None:
        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            runtime_model_state = client.server.app["runtime_model_state"]
            await runtime_model_state.set_global_main(
                ModelConfig(provider="local", model="local-default")
            )

            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "Ping"},
            )
            assert response.status == 200
            assert agent.last_provider == "local"
            assert agent.last_model == "local-default"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_prefers_session_runtime_override_over_global_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["local-default"], None),
    )

    async def run() -> None:
        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            runtime_model_state = client.server.app["runtime_model_state"]
            await runtime_model_state.set_global_main(
                ModelConfig(provider="xai", model="global-default")
            )

            select_resp = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "local", "model": "local-default"},
            )
            assert select_resp.status == 200

            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "Ping"},
            )
            assert response.status == 200
            assert agent.last_provider == "local"
            assert agent.last_model == "local-default"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_web_search_sets_transient_xai_model_flag(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["grok-test"], None) if provider == "xai" else ([], None),
    )

    async def run() -> None:
        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            select_resp = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "xai", "model": "grok-test"},
            )
            assert select_resp.status == 200

            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "latest news", "web_search": True},
            )
            assert response.status == 200
            assert agent.last_provider == "xai"
            assert agent.last_model == "grok-test"
            assert agent.last_web_search_enabled is True
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_web_search_sets_transient_non_xai_model_flag(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["local-default"], None) if provider == "local" else ([], None),
    )

    async def run() -> None:
        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            runtime_model_state = client.server.app["runtime_model_state"]
            await runtime_model_state.set_global_main(
                ModelConfig(provider="local", model="local-default")
            )

            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "latest news", "web_search": True},
            )
            assert response.status == 200
            assert agent.last_provider == "local"
            assert agent.last_model == "local-default"
            assert agent.last_web_search_enabled is True
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_project_command_uses_session_runtime_override_over_global_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["local-default"], None),
    )

    async def run() -> None:
        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            runtime_model_state = client.server.app["runtime_model_state"]
            await runtime_model_state.set_global_main(
                ModelConfig(provider="xai", model="global-default")
            )

            select_resp = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "local", "model": "local-default"},
            )
            assert select_resp.status == 200

            response = await client.post(
                "/ui/api/tools/project",
                headers={"X-Slavik-Session": session_id},
                json={"command": "find", "args": "README.md"},
            )
            assert response.status == 200
            assert agent.last_provider == "local"
            assert agent.last_model == "local-default"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_web_intent_uses_agent_response() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "проверь в интернете курс биткоина"},
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages
            last = messages[-1]
            assert isinstance(last, dict)
            content = last.get("content")
            assert isinstance(content, str)
            assert content == "ok"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_strips_mwv_report_block() -> None:
    async def run() -> None:
        client = await _create_client(UIReportAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Ping"},
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            report = payload.get("mwv_report")
            assert isinstance(report, dict)
            assert report.get("route") == "chat"
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages
            last = messages[-1]
            assert isinstance(last, dict)
            content = last.get("content")
            assert isinstance(content, str)
            assert content == "ok"
            output_payload = payload.get("output")
            assert isinstance(output_payload, dict)
            output_content = output_payload.get("content")
            assert isinstance(output_content, str)
            assert output_content == "ok"
            assert "MWV_REPORT_JSON=" not in output_content
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_strips_report_only_mwv_body() -> None:
    async def run() -> None:
        client = await _create_client(UIReportOnlyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Ping"},
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            report = payload.get("mwv_report")
            assert isinstance(report, dict)
            assert report.get("route") == "chat"
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages
            last = messages[-1]
            assert isinstance(last, dict)
            content = last.get("content")
            assert content == ""
            output_payload = payload.get("output")
            assert isinstance(output_payload, dict)
            output_content = output_payload.get("content")
            assert output_content in (None, "")
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_long_code_stays_in_chat_without_artifact() -> None:
    async def run() -> None:
        client = await _create_client(LongCodeAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Generate long module"},
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages
            last = messages[-1]
            assert isinstance(last, dict)
            last_content = last.get("content")
            assert isinstance(last_content, str)
            assert last_content.startswith("```python")
            display = payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "chat"
            assert display.get("forced") is False
            output_payload = payload.get("output")
            assert isinstance(output_payload, dict)
            output_content = output_payload.get("content")
            assert isinstance(output_content, str)
            assert output_content.startswith("```python")
            artifacts = payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert artifacts == []
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_short_code_stays_in_chat_without_artifact() -> None:
    async def run() -> None:
        client = await _create_client(ShortCodeAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "React button sample"},
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            display = payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "chat"
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages
            last = messages[-1]
            assert isinstance(last, dict)
            last_content = last.get("content")
            assert isinstance(last_content, str)
            assert last_content.startswith("```ts")
            artifacts = payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert artifacts == []
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_named_files_create_file_artifacts_and_canvas() -> None:
    async def run() -> None:
        client = await _create_client(NamedFileArtifactsAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Напиши clock.py и clock.sh"},
                headers={"X-Slavik-Session": session_id},
            )
            assert send_resp.status == 200
            send_payload = await send_resp.json()
            display = send_payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "canvas"
            artifacts = send_payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert len(artifacts) == 2
            names: set[str] = set()
            artifact_ids: list[str] = []
            for item in artifacts:
                assert isinstance(item, dict)
                assert item.get("artifact_kind") == "file"
                artifact_id = item.get("id")
                file_name = item.get("file_name")
                file_content = item.get("file_content")
                assert isinstance(artifact_id, str)
                assert isinstance(file_name, str)
                assert isinstance(file_content, str)
                artifact_ids.append(artifact_id)
                names.add(file_name)
            assert names == {"clock.py", "clock.sh"}

            messages = send_payload.get("messages")
            assert isinstance(messages, list)
            assert messages
            last_message = messages[-1]
            assert isinstance(last_message, dict)
            assistant_text = last_message.get("content")
            assert isinstance(assistant_text, str)
            assert assistant_text.startswith("Код (`clock.py`):")
            assert "import time" in assistant_text
            assert "Скрипт (`clock.sh`):" in assistant_text

            download_resp = await client.get(
                f"/ui/api/sessions/{session_id}/artifacts/{artifact_ids[0]}/download",
                headers={"X-Slavik-Session": session_id},
            )
            assert download_resp.status == 200
            first_download_text = await download_resp.text()
            assert "Код (`clock.py`)" not in first_download_text
            assert "```" not in first_download_text
            assert "import time" in first_download_text or "#!/bin/bash" in first_download_text
            content_disposition = download_resp.headers.get("Content-Disposition")
            assert isinstance(content_disposition, str)
            assert "attachment" in content_disposition

            download_all_resp = await client.get(
                f"/ui/api/sessions/{session_id}/artifacts/download-all",
                headers={"X-Slavik-Session": session_id},
            )
            assert download_all_resp.status == 200
            assert "application/zip" in download_all_resp.headers.get("Content-Type", "")
            archive_bytes = await download_all_resp.read()
            with zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r") as archive:
                archive_names = set(archive.namelist())
                assert archive_names == {"clock.py", "clock.sh"}
                clock_py = archive.read("clock.py").decode("utf-8")
                clock_sh = archive.read("clock.sh").decode("utf-8")
                assert "import time" in clock_py
                assert "#!/bin/bash" in clock_sh
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_escaped_fence_named_file_artifact() -> None:
    async def run() -> None:
        client = await _create_client(EscapedFenceNamedFileAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Напиши файл clock.py целиком"},
                headers={"X-Slavik-Session": session_id},
            )
            assert send_resp.status == 200
            send_payload = await send_resp.json()
            display = send_payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "canvas"
            artifacts = send_payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert len(artifacts) == 1
            artifact = artifacts[0]
            assert isinstance(artifact, dict)
            assert artifact.get("artifact_kind") == "file"
            assert artifact.get("file_name") == "clock.py"
            file_content = artifact.get("file_content")
            assert isinstance(file_content, str)
            assert "import time" in file_content
            assert "\\n" not in file_content

            artifact_id = artifact.get("id")
            assert isinstance(artifact_id, str)
            download_resp = await client.get(
                f"/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download",
                headers={"X-Slavik-Session": session_id},
            )
            assert download_resp.status == 200
            downloaded = await download_resp.text()
            assert "import time" in downloaded
            assert "```" not in downloaded
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_force_canvas_override() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Short response", "force_canvas": True},
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages
            last = messages[-1]
            assert isinstance(last, dict)
            last_content = last.get("content")
            assert isinstance(last_content, str)
            assert last_content == "ok"
            display = payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "canvas"
            assert display.get("forced") is True
            output_payload = payload.get("output")
            assert isinstance(output_payload, dict)
            assert output_payload.get("content") == "ok"
            artifacts = payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert artifacts
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_send_route_is_absent() -> None:
    async def run() -> None:
        client = await _create_client(LongCodeAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            resp = await client.post(
                "/ui/api/workspace/send",
                json={"content": "Generate long module", "force_canvas": True},
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 404

            chat_history_resp = await client.get(f"/ui/api/sessions/{session_id}/history")
            assert chat_history_resp.status == 200
            chat_history_payload = await chat_history_resp.json()
            chat_history = chat_history_payload.get("messages")
            assert isinstance(chat_history, list)
            assert chat_history == []

        finally:
            await client.close()

    asyncio.run(run())


def test_ui_sessions_api_create_send_get_history() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            expected_workspace_root = str((Path.cwd() / "sandbox" / "project").resolve())
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            created = create_payload.get("session")
            assert isinstance(created, dict)
            session_id = created.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            assert created.get("workspace_root") == expected_workspace_root
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Ping"},
                headers={"X-Slavik-Session": session_id},
            )
            assert send_resp.status == 200

            get_resp = await client.get(f"/ui/api/sessions/{session_id}")
            assert get_resp.status == 200
            get_payload = await get_resp.json()
            session = get_payload.get("session")
            assert isinstance(session, dict)
            assert session.get("workspace_root") == expected_workspace_root
            messages = session.get("messages")
            workspace_messages = session.get("workspace_messages")
            lane_stats = session.get("lane_stats")
            assert isinstance(messages, list)
            assert len(messages) >= 2
            assert isinstance(workspace_messages, list)
            assert workspace_messages == []
            assert isinstance(lane_stats, dict)
            assert lane_stats.get("chat_message_count") == len(messages)
            assert lane_stats.get("workspace_message_count") == 0
            assert lane_stats.get("last_message_lane") == "chat"
            first = messages[0]
            second = messages[1]
            assert isinstance(first, dict)
            assert isinstance(second, dict)
            assert first.get("role") == "user"
            assert second.get("role") == "assistant"
            assert second.get("content") == "ok"

            history_resp = await client.get(f"/ui/api/sessions/{session_id}/history")
            assert history_resp.status == 200
            history_payload = await history_resp.json()
            assert history_payload.get("lane") == "chat"
            history_messages = history_payload.get("messages")
            assert isinstance(history_messages, list)
            assert len(history_messages) == len(messages)
            workspace_history_resp = await client.get(
                f"/ui/api/sessions/{session_id}/history?lane=workspace"
            )
            assert workspace_history_resp.status == 200
            workspace_history_payload = await workspace_history_resp.json()
            assert workspace_history_payload.get("lane") == "workspace"
            workspace_history_messages = workspace_history_payload.get("messages")
            assert isinstance(workspace_history_messages, list)
            assert workspace_history_messages == []

            output_resp = await client.get(f"/ui/api/sessions/{session_id}/output")
            assert output_resp.status == 200
            output_payload = await output_resp.json()
            output = output_payload.get("output")
            assert isinstance(output, dict)
            assert output.get("content") == "ok"
            session_artifacts = session.get("artifacts")
            assert isinstance(session_artifacts, list)
            assert session_artifacts == []

            files_resp = await client.get(f"/ui/api/sessions/{session_id}/files")
            assert files_resp.status == 200
            files_payload = await files_resp.json()
            files = files_payload.get("files")
            assert isinstance(files, list)
            assert files == []

            list_resp = await client.get("/ui/api/sessions")
            assert list_resp.status == 200
            list_payload = await list_resp.json()
            sessions = list_payload.get("sessions")
            assert isinstance(sessions, list)
            selected = next(
                (item for item in sessions if item.get("session_id") == session_id),
                None,
            )
            assert isinstance(selected, dict)
            assert selected.get("message_count") == len(messages)
            assert selected.get("chat_message_count") == len(messages)
            assert selected.get("workspace_message_count") == 0
            assert selected.get("last_message_lane") == "chat"
            assert selected.get("title") == "Ping"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_history_rejects_invalid_lane_query() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            created = create_payload.get("session")
            assert isinstance(created, dict)
            session_id = created.get("session_id")
            assert isinstance(session_id, str)
            response = await client.get(
                f"/ui/api/sessions/{session_id}/history?lane=bad_lane",
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_request_error"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_stores_files_from_tool_calls(monkeypatch, tmp_path) -> None:
    trace_log = tmp_path / "trace.log"
    tool_log = tmp_path / "tool_calls.log"
    monkeypatch.setattr("server.http_api.TRACE_LOG", trace_log)
    monkeypatch.setattr("server.http_api.TOOL_CALLS_LOG", tool_log)

    async def run() -> None:
        client = await _create_client(ToolCallCaptureAgent(trace_log, tool_log))
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session = create_payload.get("session")
            assert isinstance(session, dict)
            session_id = session.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Generate file"},
                headers={"X-Slavik-Session": session_id},
            )
            assert send_resp.status == 200
            send_payload = await send_resp.json()
            output = send_payload.get("output")
            assert isinstance(output, dict)
            assert output.get("content") == "print('ok')"
            display = send_payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "chat"
            files = send_payload.get("files")
            assert isinstance(files, list)
            assert "src/generated/demo.py" in files
            artifacts = send_payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert artifacts == []

            files_resp = await client.get(f"/ui/api/sessions/{session_id}/files")
            assert files_resp.status == 200
            files_payload = await files_resp.json()
            files_from_endpoint = files_payload.get("files")
            assert isinstance(files_from_endpoint, list)
            assert "src/generated/demo.py" in files_from_endpoint
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_ignores_stale_trace_id(monkeypatch, tmp_path) -> None:
    trace_log = tmp_path / "trace.log"
    tool_log = tmp_path / "tool_calls.log"
    stale_trace_id = "stale-interaction"
    tracer = Tracer(path=trace_log)
    tool_logger = ToolCallLogger(path=tool_log)
    tracer.log("user_input", "old input")
    tool_logger.log(
        "workspace_write",
        ok=True,
        args={"path": "src/generated/old.py", "content": "print('old')"},
    )
    tracer.log(
        "interaction_logged",
        "old interaction done",
        {"interaction_id": stale_trace_id},
    )
    monkeypatch.setattr("server.http_api.TRACE_LOG", trace_log)
    monkeypatch.setattr("server.http_api.TOOL_CALLS_LOG", tool_log)

    async def run() -> None:
        client = await _create_client(StaleTraceIdAgent(stale_trace_id))
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session = create_payload.get("session")
            assert isinstance(session, dict)
            session_id = session.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Simple reply please"},
                headers={"X-Slavik-Session": session_id},
            )
            assert send_resp.status == 200
            send_payload = await send_resp.json()
            display = send_payload.get("display")
            assert isinstance(display, dict)
            assert display.get("target") == "chat"
            files = send_payload.get("files")
            assert isinstance(files, list)
            assert files == []
            artifacts = send_payload.get("artifacts")
            assert isinstance(artifacts, list)
            assert artifacts == []
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_internal_error_is_sanitized() -> None:
    class ExplodingAgent(DummyAgent):
        def __init__(self) -> None:
            super().__init__()
            self.last_chat_interaction_id = "trace-internal-err"

        def respond(self, messages) -> AgentResponse:  # noqa: ANN001
            del messages
            raise RuntimeError("internal secret: db://user:pass@host")

    async def run() -> None:
        client = await _create_client(ExplodingAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "trigger fail"},
                headers={"X-Slavik-Session": session_id},
            )
            assert send_resp.status == 500
            payload = await send_resp.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "agent_error"
            message = error.get("message")
            assert isinstance(message, str)
            assert message == "Внутренняя ошибка агента. См. trace_id."
            assert "internal secret" not in message
            trace_id = error.get("trace_id")
            assert isinstance(trace_id, str)
            assert trace_id == "trace-internal-err"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_sessions_api_delete_chat() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            created = create_payload.get("session")
            assert isinstance(created, dict)
            session_id = created.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                json={"content": "Delete me"},
                headers={"X-Slavik-Session": session_id},
            )
            assert send_resp.status == 200

            delete_resp = await client.delete(f"/ui/api/sessions/{session_id}")
            assert delete_resp.status == 200
            delete_payload = await delete_resp.json()
            assert delete_payload.get("session_id") == session_id
            assert delete_payload.get("deleted") is True

            get_resp = await client.get(f"/ui/api/sessions/{session_id}")
            assert get_resp.status == 404
            get_payload = await get_resp.json()
            error = get_payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "session_not_found"

            list_resp = await client.get("/ui/api/sessions")
            assert list_resp.status == 200
            list_payload = await list_resp.json()
            sessions = list_payload.get("sessions")
            assert isinstance(sessions, list)
            assert all(
                item.get("session_id") != session_id for item in sessions if isinstance(item, dict)
            )

            delete_missing_resp = await client.delete(f"/ui/api/sessions/{session_id}")
            assert delete_missing_resp.status == 404
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_sessions_persist_after_restart(tmp_path) -> None:
    async def run() -> None:
        db_path = tmp_path / "ui_sessions.db"

        storage_before = SQLiteUISessionStorage(db_path)
        app_before = create_app(
            agent=DecisionEchoAgent(),
            max_request_bytes=1_000_000,
            ui_storage=storage_before,
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server_before = TestServer(app_before)
        client_before = TestClient(server_before, headers=TEST_AUTH_HEADERS)
        await client_before.start_server()

        session_id: str | None = None
        try:
            create_resp = await client_before.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            created = create_payload.get("session")
            assert isinstance(created, dict)
            raw_session_id = created.get("session_id")
            assert isinstance(raw_session_id, str)
            assert raw_session_id
            session_id = raw_session_id
            selected_model = await _select_local_model(client_before, session_id)

            send_resp = await client_before.post(
                "/ui/api/chat/send",
                json={"content": "Persist me"},
                headers={"X-Slavik-Session": session_id},
            )
            assert send_resp.status == 200
            send_payload = await send_resp.json()
            decision = send_payload.get("decision")
            assert isinstance(decision, dict)
            assert decision.get("id") == f"decision-{session_id}"
        finally:
            await client_before.close()

        assert isinstance(session_id, str)
        storage_after = SQLiteUISessionStorage(db_path)
        app_after = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=storage_after,
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server_after = TestServer(app_after)
        client_after = TestClient(server_after, headers=TEST_AUTH_HEADERS)
        await client_after.start_server()
        try:
            get_resp = await client_after.get(f"/ui/api/sessions/{session_id}")
            assert get_resp.status == 200
            get_payload = await get_resp.json()
            session = get_payload.get("session")
            assert isinstance(session, dict)
            assert session.get("session_id") == session_id
            messages = session.get("messages")
            assert isinstance(messages, list)
            assert len(messages) == 1
            first = messages[0]
            assert isinstance(first, dict)
            assert first.get("role") == "user"
            assert first.get("content") == "Persist me"
            restored_decision = session.get("decision")
            assert isinstance(restored_decision, dict)
            assert restored_decision.get("id") == f"decision-{session_id}"
            restored_output = session.get("output")
            assert isinstance(restored_output, dict)
            assert restored_output.get("content") is None
            restored_files = session.get("files")
            assert isinstance(restored_files, list)
            assert restored_files == []
            restored_artifacts = session.get("artifacts")
            assert isinstance(restored_artifacts, list)
            assert restored_artifacts == []
            restored_model = session.get("selected_model")
            assert isinstance(restored_model, dict)
            assert restored_model.get("provider") == "local"
            assert restored_model.get("model") == selected_model

            status_resp = await client_after.get(
                "/ui/api/status",
                headers={"X-Slavik-Session": session_id},
            )
            assert status_resp.status == 200
            status_payload = await status_resp.json()
            decision_from_status = status_payload.get("decision")
            assert isinstance(decision_from_status, dict)
            assert decision_from_status.get("id") == f"decision-{session_id}"
            selected_from_status = status_payload.get("selected_model")
            assert isinstance(selected_from_status, dict)
            assert selected_from_status.get("provider") == "local"
            assert selected_from_status.get("model") == selected_model
        finally:
            await client_after.close()

    asyncio.run(run())


def test_ui_chat_send_uses_restored_session_model_as_runtime_override(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["local-default"], None),
    )

    async def run() -> None:
        db_path = tmp_path / "ui_sessions.db"

        storage_before = SQLiteUISessionStorage(db_path)
        app_before = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=storage_before,
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server_before = TestServer(app_before)
        client_before = TestClient(server_before, headers=TEST_AUTH_HEADERS)
        await client_before.start_server()

        session_id: str | None = None
        try:
            status_resp = await client_before.get("/ui/api/status")
            status_payload = await status_resp.json()
            raw_session_id = status_payload.get("session_id")
            assert isinstance(raw_session_id, str)
            session_id = raw_session_id

            select_resp = await client_before.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "local", "model": "local-default"},
            )
            assert select_resp.status == 200
        finally:
            await client_before.close()

        assert isinstance(session_id, str)
        storage_after = SQLiteUISessionStorage(db_path)
        agent_after = CaptureConfigAgent()
        app_after = create_app(
            agent=agent_after,
            max_request_bytes=1_000_000,
            ui_storage=storage_after,
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        runtime_model_state = app_after["runtime_model_state"]
        await runtime_model_state.set_global_main(None)
        server_after = TestServer(app_after)
        client_after = TestClient(server_after, headers=TEST_AUTH_HEADERS)
        await client_after.start_server()
        try:
            send_resp = await client_after.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "Persist me again"},
            )
            assert send_resp.status == 200
            assert agent_after.last_provider == "local"
            assert agent_after.last_model == "local-default"
        finally:
            await client_after.close()

    asyncio.run(run())


def test_ui_storage_legacy_ui_messages_fails_closed_without_flag(tmp_path) -> None:
    db_path = tmp_path / "ui_sessions.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE ui_sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                decision_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE ui_messages (
                message_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                trace_id TEXT,
                parent_user_message_id TEXT,
                attachments_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO ui_sessions (session_id, created_at, updated_at, status, decision_json)
            VALUES (
                'legacy-session',
                '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:00+00:00',
                'ok',
                NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO ui_messages (
                message_id,
                session_id,
                role,
                content,
                created_at,
                trace_id,
                parent_user_message_id,
                attachments_json
            )
            VALUES (
                'legacy-msg',
                'legacy-session',
                'user',
                'legacy',
                '2026-01-01T00:00:00+00:00',
                NULL,
                NULL,
                '[]'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    # Default: the legacy layout fails closed (DB-01) instead of silently
    # discarding stored sessions. The failed open mutates nothing.
    with pytest.raises(RuntimeError, match="Legacy ui_messages"):
        SQLiteUISessionStorage(db_path)

    verify_conn = sqlite3.connect(db_path)
    try:
        verify_conn.row_factory = sqlite3.Row
        tables = {
            str(row["name"])
            for row in verify_conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            if isinstance(row, sqlite3.Row)
        }
        legacy_rows = verify_conn.execute("SELECT COUNT(*) FROM ui_messages").fetchone()
        legacy_sessions = verify_conn.execute("SELECT COUNT(*) FROM ui_sessions").fetchone()
    finally:
        verify_conn.close()
    assert "ui_messages" in tables
    assert legacy_rows is not None and int(legacy_rows[0]) == 1
    assert legacy_sessions is not None and int(legacy_sessions[0]) == 1

    # With the explicit opt-in the storage resets to the current schema.
    storage = SQLiteUISessionStorage(db_path, allow_destructive_reset=True)
    assert storage.load_sessions() == []

    verify_conn = sqlite3.connect(db_path)
    try:
        verify_conn.row_factory = sqlite3.Row
        tables = {
            str(row["name"])
            for row in verify_conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            if isinstance(row, sqlite3.Row)
        }
        chat_columns = {
            str(row["name"])
            for row in verify_conn.execute("PRAGMA table_info(chat_messages)").fetchall()
            if isinstance(row, sqlite3.Row)
        }
        workspace_columns = {
            str(row["name"])
            for row in verify_conn.execute("PRAGMA table_info(workspace_messages)").fetchall()
            if isinstance(row, sqlite3.Row)
        }
    finally:
        verify_conn.close()
    assert "ui_messages" not in tables
    assert "chat_messages" in tables
    assert "workspace_messages" in tables
    assert "lane" not in chat_columns
    assert "lane" not in workspace_columns
    assert "seq" in chat_columns
    assert "seq" in workspace_columns


def test_ui_storage_adds_folder_principal_column_without_data_loss(tmp_path) -> None:
    db_path = tmp_path / "ui_sessions.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE ui_folders (
                folder_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO ui_folders (folder_id, name, created_at, updated_at)
            VALUES ('legacy-folder', 'Legacy', 'created', 'updated')
            """
        )
        conn.commit()
    finally:
        conn.close()

    storage = SQLiteUISessionStorage(db_path)
    folders = storage.load_folders()

    assert len(folders) == 1
    assert folders[0].folder_id == "legacy-folder"
    assert folders[0].principal_id is None

    verify_conn = sqlite3.connect(db_path)
    try:
        verify_conn.row_factory = sqlite3.Row
        columns = {
            str(row["name"])
            for row in verify_conn.execute("PRAGMA table_info(ui_folders)").fetchall()
            if isinstance(row, sqlite3.Row)
        }
    finally:
        verify_conn.close()
    assert "principal_id" in columns


def test_ui_storage_principal_migration_marker_survives_restart(tmp_path) -> None:
    db_path = tmp_path / "ui_sessions.db"
    storage = SQLiteUISessionStorage(db_path)
    storage.save_session(
        PersistedSession(
            session_id="legacy-token-session",
            principal_id="principal_token",
            created_at="created",
            updated_at="updated",
            status="ok",
            decision=None,
            messages=[],
        )
    )
    storage.migrate_principals_once(
        migration_id="owner-principal-v1:test",
        source_principal_ids={"principal_token"},
        target_principal_id="email:owner@example.com",
    )
    storage.save_session(
        PersistedSession(
            session_id="new-automation-session",
            principal_id="principal_token",
            created_at="created",
            updated_at="updated",
            status="ok",
            decision=None,
            messages=[],
        )
    )

    restarted = SQLiteUISessionStorage(db_path)
    restarted.migrate_principals_once(
        migration_id="owner-principal-v1:test",
        source_principal_ids={"principal_token"},
        target_principal_id="email:owner@example.com",
    )
    sessions = {item.session_id: item for item in restarted.load_sessions()}

    assert sessions["legacy-token-session"].principal_id == "email:owner@example.com"
    assert sessions["new-automation-session"].principal_id == "principal_token"


def test_ui_storage_uses_physical_chat_and_workspace_message_tables(tmp_path) -> None:
    db_path = tmp_path / "ui_sessions.db"
    storage = SQLiteUISessionStorage(db_path)
    storage.save_session(
        PersistedSession(
            session_id="split-session",
            principal_id="principal",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:01+00:00",
            status="ok",
            decision=None,
            messages=[
                {
                    "message_id": "chat-msg",
                    "role": "user",
                    "lane": "chat",
                    "content": "chat",
                    "created_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "message_id": "workspace-msg",
                    "role": "assistant",
                    "lane": "workspace",
                    "content": "workspace",
                    "created_at": "2026-01-01T00:00:01+00:00",
                },
            ],
        )
    )

    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        chat_rows = conn.execute("SELECT message_id FROM chat_messages").fetchall()
        workspace_rows = conn.execute("SELECT message_id FROM workspace_messages").fetchall()
        legacy_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'ui_messages'"
        ).fetchall()
    finally:
        conn.close()

    assert [str(row["message_id"]) for row in chat_rows] == ["chat-msg"]
    assert [str(row["message_id"]) for row in workspace_rows] == ["workspace-msg"]
    assert legacy_rows == []

    restored = storage.load_sessions()
    assert len(restored) == 1
    assert [message["lane"] for message in restored[0].messages] == ["chat", "workspace"]


def test_ui_session_policy_persist_after_restart(tmp_path) -> None:
    async def run() -> None:
        db_path = tmp_path / "ui_sessions.db"

        storage_before = SQLiteUISessionStorage(db_path)
        app_before = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=storage_before,
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server_before = TestServer(app_before)
        client_before = TestClient(server_before, headers=TEST_AUTH_HEADERS)
        await client_before.start_server()
        session_id: str | None = None
        try:
            create_resp = await client_before.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id_raw = session_raw.get("session_id")
            assert isinstance(session_id_raw, str)
            session_id = session_id_raw
            status, payload = await _set_session_policy_via_api(
                client_before,
                session_id=session_id,
                policy_profile="yolo",
                confirm_yolo=True,
            )
            assert status == 200
            policy = payload.get("policy")
            assert isinstance(policy, dict)
            assert policy.get("profile") == "yolo"
        finally:
            await client_before.close()

        assert isinstance(session_id, str)
        storage_after = SQLiteUISessionStorage(db_path)
        app_after = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=storage_after,
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server_after = TestServer(app_after)
        client_after = TestClient(server_after, headers=TEST_AUTH_HEADERS)
        await client_after.start_server()
        try:
            hub: UIHub = client_after.server.app["ui_hub"]
            restored_policy = await hub.get_session_policy(session_id)
            assert restored_policy == {"profile": "yolo"}
        finally:
            await client_after.close()

    asyncio.run(run())


def test_user_plane_security_mutators_always_forbidden(monkeypatch, tmp_path) -> None:
    tools_path = tmp_path / "tools.json"
    monkeypatch.setattr(
        "server.http_api.load_tools_config",
        lambda: load_tools_config_from_path(path=tools_path),
    )
    monkeypatch.setattr(
        "server.http_api.save_tools_config",
        lambda config: save_tools_config_to_path(config, path=tools_path),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            payloads = [
                {"tools": {"state": {"shell": True}}},
                {"tools": {"state": {"safe_mode": False, "web": True}}},
                {"tools": {"state": {"web": True}}},
                {"policy": {"profile": "index"}},
                {"safe_mode": False},
                {"risk": {"categories": ["EXEC_ARBITRARY"]}},
                {"security": {"categories": ["EXEC_ARBITRARY"]}},
            ]
            for body in payloads:
                response = await client.post("/ui/api/settings", json=body)
                assert response.status == 403
                response_payload = await response.json()
                error = response_payload.get("error")
                assert isinstance(error, dict)
                assert error.get("code") == "security_fields_forbidden"

            settings_resp = await client.get("/ui/api/settings")
            assert settings_resp.status == 200
            settings_payload = await settings_resp.json()
            settings_raw = settings_payload.get("settings")
            assert isinstance(settings_raw, dict)
            tools_raw = settings_raw.get("tools")
            assert isinstance(tools_raw, dict)
            state_raw = tools_raw.get("state")
            assert isinstance(state_raw, dict)
            assert state_raw.get("safe_mode") is True
            assert state_raw.get("shell") is False
            assert state_raw.get("web") is False
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_accepts_optional_attachments() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={
                    "content": "",
                    "attachments": [
                        {
                            "name": "clock.py",
                            "mime": "text/x-python",
                            "content": "print('ok')",
                        }
                    ],
                },
            )
            assert send_resp.status == 200
            payload = await send_resp.json()
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert len(messages) == 2
            user_message = messages[0]
            assert isinstance(user_message, dict)
            attachments = user_message.get("attachments")
            assert isinstance(attachments, list)
            assert len(attachments) == 1
            attachment = attachments[0]
            assert isinstance(attachment, dict)
            assert attachment.get("name") == "clock.py"

            history_resp = await client.get(f"/ui/api/sessions/{session_id}/history")
            assert history_resp.status == 200
            history_payload = await history_resp.json()
            history_messages = history_payload.get("messages")
            assert isinstance(history_messages, list)
            first = history_messages[0]
            assert isinstance(first, dict)
            history_attachments = first.get("attachments")
            assert isinstance(history_attachments, list)
            assert len(history_attachments) == 1
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_rejects_oversized_attachment() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)

            send_resp = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={
                    "content": "small",
                    "attachments": [
                        {
                            "name": "large.txt",
                            "mime": "text/plain",
                            "content": "x" * 80001,
                        }
                    ],
                },
            )
            assert send_resp.status == 413
            payload = await send_resp.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "payload_too_large"
        finally:
            await client.close()

    asyncio.run(run())


def test_foreign_session_returns_404_consistently(monkeypatch) -> None:
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "secondary-principal-token")

    async def assert_not_found(response) -> None:
        # Anti-oracle: another principal's session is refused exactly
        # like a missing one (404 session_not_found), never 403.
        assert response.status == 404
        payload = await response.json()
        error = payload.get("error")
        assert isinstance(error, dict)
        assert error.get("code") == "session_not_found"

    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            session_id = "owner-session-pr3-consistency"
            status_resp = await client.get(
                "/ui/api/status",
                headers={"X-Slavik-Session": session_id},
            )
            assert status_resp.status == 200
            model_id = await _select_local_model(client, session_id)

            foreign_headers = {
                "Cookie": (
                    f"{UI_AUTH_COOKIE}={_ui_auth_cookie_value('secondary-principal-token')}"
                ),
                "X-Slavik-Session": session_id,
            }
            foreign_payload = {
                "Cookie": (
                    f"{UI_AUTH_COOKIE}={_ui_auth_cookie_value('secondary-principal-token')}"
                ),
            }

            session_get_resp = await client.get(
                f"/ui/api/sessions/{session_id}",
                headers=foreign_payload,
            )
            await assert_not_found(session_get_resp)

            title_resp = await client.patch(
                f"/ui/api/sessions/{session_id}/title",
                headers=foreign_payload,
                json={"title": "hijacked"},
            )
            await assert_not_found(title_resp)

            folder_resp = await client.put(
                f"/ui/api/sessions/{session_id}/folder",
                headers=foreign_payload,
                json={"folder_id": None},
            )
            await assert_not_found(folder_resp)

            session_model_resp = await client.post(
                "/ui/api/session-model",
                headers=foreign_headers,
                json={"provider": "local", "model": model_id},
            )
            await assert_not_found(session_model_resp)

            chat_resp = await client.post(
                "/ui/api/chat/send",
                headers=foreign_headers,
                json={"content": "foreign request"},
            )
            await assert_not_found(chat_resp)

            project_resp = await client.post(
                "/ui/api/tools/project",
                headers=foreign_headers,
                json={"command": "find", "args": "README.md"},
            )
            await assert_not_found(project_resp)
        finally:
            await client.close()

    asyncio.run(run())


def _plan_loop_checkpoint(session_id: str) -> PlanLoopCheckpoint:
    """Минимальный реальный чекпоинт паузы canonical loop для сессии."""
    approval = ApprovalRequest(
        category="NETWORK_RISK",
        required_categories=["NETWORK_RISK"],
        prompt=ApprovalPrompt(what="Сетевой вызов", why="Шаг плана", risk="Сеть", changes=[]),
        tool="net_read",
        details={},
        session_id=session_id,
    )
    continuation = ToolLoopContinuation(
        history=[],
        executed=[],
        pending_calls=[],
        approval=approval,
        text="",
        iteration=1,
        max_iterations=10,
        tools=[],
        config=None,
    )
    return PlanLoopCheckpoint(
        checkpoint_id="plan-loop-test",
        plan_id="plan-1",
        plan_hash="0" * 64,
        task_id="task-1",
        session_id=session_id,
        step_id="step-1",
        step_index=0,
        completed_steps=(),
        continuation=continuation,
        main_config=None,
        plan_revision=1,
        workspace_root=None,
        brain=object(),
    )


def test_ui_session_delete_clears_plan_loop_checkpoints() -> None:
    # Finding 5 (P2): DELETE /ui/api/sessions/{id} обязан сбрасывать
    # паузы canonical loop сессии, а не только approvals и Agent.
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            session_id = (await status_resp.json()).get("session_id")
            assert isinstance(session_id, str)
            checkpoints = client.server.app["plan_loop_checkpoints"]
            assert isinstance(checkpoints, PlanLoopCheckpoints)
            checkpoints.create(_plan_loop_checkpoint(session_id))
            assert len(checkpoints) == 1

            delete_resp = await client.delete(f"/ui/api/sessions/{session_id}")
            assert delete_resp.status == 200
            assert (await delete_resp.json()).get("deleted") is True
            assert len(checkpoints) == 0
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_prune_clears_plan_loop_checkpoints() -> None:
    # Finding 5 (P2): автоматическое вытеснение сессии (тот же
    # on_session_pruned callback, что и удаление) тоже чистит store.
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            session_id = (await status_resp.json()).get("session_id")
            assert isinstance(session_id, str)
            checkpoints = client.server.app["plan_loop_checkpoints"]
            checkpoints.create(_plan_loop_checkpoint(session_id))
            assert len(checkpoints) == 1

            hub = client.server.app["ui_hub"]
            hub._drop_sessions_locked([session_id])
            assert len(checkpoints) == 0
        finally:
            await client.close()

    asyncio.run(run())
