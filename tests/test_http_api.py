from __future__ import annotations

import asyncio
import importlib
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.agent_response import AgentResponse
from core.approval_policy import ApprovalPrompt, ApprovalRequest
from core.tracer import Tracer
from llm.brain_base import Brain
from llm.types import LLMResult, ModelConfig
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from shared.models import LLMMessage

TEST_API_TOKEN = "test-api-token"
TEST_AUTH_HEADERS = {"Authorization": f"Bearer {TEST_API_TOKEN}"}


class DummyBrain(Brain):
    def __init__(self, text: str) -> None:
        self._text = text

    def generate(self, messages: list[LLMMessage], config: ModelConfig | None = None) -> LLMResult:
        return LLMResult(text=self._text)


class DummyAgent:
    def __init__(self, trace_path: Path) -> None:
        self.tracer = Tracer(path=trace_path)
        self.tools_enabled = {"safe_mode": True}
        self.brain = DummyBrain("ok")
        self.last_approval_request: ApprovalRequest | None = None
        self.last_chat_interaction_id: str | None = None
        self._feedback_events: list[dict[str, object]] = []
        self.session_id: str | None = None
        self.approved_categories: set[str] = set()
        self.runtime_mode = "act"
        self.runtime_active_plan: dict[str, object] | None = None
        self.runtime_active_task: dict[str, object] | None = None
        self.runtime_auto_state: dict[str, object] | None = None
        self.runtime_plan_guard_enabled = False
        self.runtime_workspace_root: str | None = None
        self.runtime_state_calls: list[dict[str, object]] = []
        self.runtime_tools_calls: list[dict[str, bool]] = []

    def set_session_context(self, session_id: str | None, approved_categories: set[str]) -> None:
        self.session_id = session_id
        self.approved_categories = set(approved_categories)

    def apply_runtime_tools_enabled(self, state: dict[str, bool]) -> None:
        self.runtime_tools_calls.append(dict(state))
        self.tools_enabled.update(state)

    def apply_runtime_workspace_root(self, workspace_root: str | None) -> None:
        self.runtime_workspace_root = workspace_root

    def reconfigure_models(
        self,
        main_config,
        main_api_key=None,
        *,
        persist: bool = True,
        main_api_key_provider=None,
    ) -> None:
        del main_config, main_api_key, persist

    def set_runtime_state(
        self,
        *,
        mode: str,
        active_plan: dict[str, object] | None,
        active_task: dict[str, object] | None,
        auto_state: dict[str, object] | None = None,
        enforce_plan_guard: bool,
    ) -> None:
        self.runtime_mode = mode
        self.runtime_active_plan = dict(active_plan) if isinstance(active_plan, dict) else None
        self.runtime_active_task = dict(active_task) if isinstance(active_task, dict) else None
        self.runtime_auto_state = dict(auto_state) if isinstance(auto_state, dict) else None
        self.runtime_plan_guard_enabled = bool(enforce_plan_guard)
        self.runtime_state_calls.append(
            {
                "mode": mode,
                "active_plan": self.runtime_active_plan,
                "active_task": self.runtime_active_task,
                "auto_state": self.runtime_auto_state,
                "enforce_plan_guard": self.runtime_plan_guard_enabled,
            }
        )

    def respond(self, messages, *, auto_capture=None) -> AgentResponse:
        content = messages[-1].content if messages else ""
        self.tracer.log("user_input", content)
        self.last_approval_request = None
        response_text = "ok"

        required = {"SUDO", "EXEC_ARBITRARY"}
        if "danger" in content.lower() and not required.issubset(self.approved_categories):
            prompt = ApprovalPrompt(
                what="Выполнить команду: rm -rf /",
                why="Для выполнения запроса пользователя.",
                risk="Повышенные права, риск для системы.",
                changes=["Команда: rm -rf /"],
            )
            self.last_approval_request = ApprovalRequest(
                category="SUDO",
                required_categories=["SUDO", "EXEC_ARBITRARY"],
                prompt=prompt,
                tool="shell",
                details={"command": "rm -rf /"},
                session_id=self.session_id,
            )
            response_text = "[Требуется подтверждение действия]"
        interaction_id = str(uuid.uuid4())
        self.last_chat_interaction_id = interaction_id
        self.tracer.log(
            "interaction_logged",
            "Chat interaction stored",
            {"interaction_id": interaction_id},
        )
        return AgentResponse(response_text)

    def record_feedback_event(
        self,
        *,
        interaction_id: str,
        rating,
        labels=None,
        free_text=None,
    ) -> None:
        self._feedback_events.append(
            {
                "interaction_id": interaction_id,
                "rating": rating,
                "labels": labels or [],
                "free_text": free_text,
            }
        )


class ReportAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        base = super().respond(messages).text
        return AgentResponse(
            f"{base}\n"
            'MWV_REPORT_JSON={"route":"chat","trace_id":null,"attempts":{"current":1,"max":1}}'
        )


class ReportOnlyAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        super().respond(messages)
        return AgentResponse(
            'MWV_REPORT_JSON={"route":"chat","trace_id":null,"attempts":{"current":1,"max":1}}'
        )


async def _create_client(agent: DummyAgent, trace_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr("server.http_api.TRACE_LOG", trace_path)
    app = create_app(
        agent=agent,
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
    )
    server = TestServer(app)
    client = TestClient(server, headers=TEST_AUTH_HEADERS)
    await client.start_server()
    await _set_runtime_global_main(client, ModelConfig(provider="ollama", model="test"))
    return client


async def _create_client_without_agent(trace_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr("server.http_api.TRACE_LOG", trace_path)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    app = create_app(
        agent=None,
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
    )
    server = TestServer(app)
    client = TestClient(server, headers=TEST_AUTH_HEADERS)
    await client.start_server()
    return client


async def _set_runtime_global_main(client: TestClient, main_config: ModelConfig | None) -> None:
    runtime_state = client.server.app["runtime_model_state"]
    await runtime_state.set_global_main(main_config)


def test_auth_gate_rejects_missing_bearer(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        monkeypatch.setattr("server.http_api.TRACE_LOG", trace_path)
        app = create_app(
            agent=agent,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        server = TestServer(app)
        client = TestClient(server)
        await client.start_server()
        try:
            resp = await client.get("/v1/models")
            assert resp.status == 401
            payload = await resp.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "unauthorized"
        finally:
            await client.close()

    asyncio.run(run())


def test_auth_gate_accepts_valid_bearer(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        monkeypatch.setattr("server.http_api.TRACE_LOG", trace_path)
        app = create_app(
            agent=agent,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            resp = await client.get("/v1/models")
            assert resp.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_models_endpoint(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.get("/v1/models")
            assert resp.status == 200
            payload = await resp.json()
            ids = [item.get("id") for item in payload.get("data", [])]
            assert ids == ["slavik"]
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_returns_meta(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            meta = payload.get("slavik_meta", {})
            assert isinstance(meta.get("trace_id"), str)
            assert isinstance(meta.get("session_id"), str)
            assert meta.get("safe_mode") is True
            assert meta.get("runtime_mode") == "ask"
            assert meta.get("runtime_session_id") == "__principal__"
            assert agent.runtime_state_calls
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("requested_model", ["gpt-4o", " slavik ", "slavik\n"])
def test_chat_completions_rejects_non_proxy_model_before_agent_resolution(
    monkeypatch,
    tmp_path,
    requested_model: str,
) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": requested_model,
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                },
            )
            assert resp.status == 404
            payload = await resp.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("type") == "invalid_request_error"
            assert error.get("code") == "model_not_found"
            details = error.get("details")
            assert isinstance(details, dict)
            assert details.get("requested_model") == requested_model
            assert details.get("available_models") == ["slavik"]
            assert agent.session_id is None
            assert agent.last_chat_interaction_id is None
            assert agent.runtime_state_calls == []
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_explicit_ask(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            runtime_session_id = "runtime-session-ask"
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                    "slavik_meta": {
                        "runtime_mode": "ask",
                        "runtime_session_id": runtime_session_id,
                    },
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            meta = payload.get("slavik_meta")
            assert isinstance(meta, dict)
            assert meta.get("runtime_mode") == "ask"
            assert meta.get("runtime_session_id") == runtime_session_id
            assert agent.runtime_mode == "ask"
            assert agent.runtime_state_calls
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_returns_memory_preview_without_stale_trace(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"

    class MemoryPreviewAgent(DummyAgent):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.last_chat_interaction_id = "stale-trace"
            self.last_decision_packet = None

        def respond(self, messages) -> AgentResponse:
            del messages
            self.last_approval_request = None
            self.last_decision_packet = SimpleNamespace(decision_type="memory_save")
            return AgentResponse('{"decision_type":"memory_save","summary":"Confirm memory"}')

    agent = MemoryPreviewAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "remember this"}],
                    "stream": False,
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            assert payload["slavik_meta"]["trace_id"] is None
            assert payload["choices"][0]["message"]["content"].startswith(
                '{"decision_type":"memory_save"'
            )
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_explicit_auto(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            runtime_session_id = "runtime-session-auto"
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "исправь тесты"}],
                    "stream": False,
                    "slavik_meta": {
                        "runtime_mode": "auto",
                        "runtime_session_id": runtime_session_id,
                    },
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            meta = payload.get("slavik_meta")
            assert isinstance(meta, dict)
            assert meta.get("runtime_mode") == "auto"
            assert meta.get("runtime_session_id") == runtime_session_id
            assert agent.runtime_mode == "auto"
            assert agent.runtime_state_calls
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("runtime_mode", ["plan", "act"])
def test_chat_completions_runtime_mode_plan_act_rejected(
    monkeypatch,
    tmp_path,
    runtime_mode: str,
) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                    "slavik_meta": {
                        "runtime_mode": runtime_mode,
                        "runtime_session_id": "runtime-session",
                    },
                },
            )
            assert resp.status == 400
            payload = await resp.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("type") == "invalid_request_error"
            details = error.get("details")
            assert isinstance(details, dict)
            next_steps = details.get("next_steps")
            assert isinstance(next_steps, list)
            assert next_steps
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_strips_mwv_report_from_content(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = ReportAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            choices = payload.get("choices")
            assert isinstance(choices, list)
            assert choices
            first = choices[0]
            assert isinstance(first, dict)
            message = first.get("message")
            assert isinstance(message, dict)
            assert message.get("content") == "ok"
            meta = payload.get("slavik_meta")
            assert isinstance(meta, dict)
            report = meta.get("mwv_report")
            assert isinstance(report, dict)
            assert report.get("route") == "chat"
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_strips_report_only_response_from_content(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = ReportOnlyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            choices = payload.get("choices")
            assert isinstance(choices, list)
            assert choices
            first = choices[0]
            assert isinstance(first, dict)
            message = first.get("message")
            assert isinstance(message, dict)
            assert message.get("content") == ""
            meta = payload.get("slavik_meta")
            assert isinstance(meta, dict)
            report = meta.get("mwv_report")
            assert isinstance(report, dict)
            assert report.get("route") == "chat"
        finally:
            await client.close()

    asyncio.run(run())


def test_stream_not_supported(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": True,
                },
            )
            assert resp.status == 400
            payload = await resp.json()
            error = payload.get("error", {})
            assert error.get("type") == "not_supported"
            assert error.get("code") == "streaming_not_supported"
        finally:
            await client.close()

    asyncio.run(run())


def test_unknown_sampling_param_logged(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Объясни VectorIndex"}],
                    "top_k": 50,
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            trace_id = payload.get("slavik_meta", {}).get("trace_id")
            assert isinstance(trace_id, str)

            # Automation trace diagnostics require ownership or the admin
            # Bearer; the plain api token no longer reads the global log.
            trace_resp = await client.get(
                f"/slavik/trace/{trace_id}",
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert trace_resp.status == 200
            trace_payload = await trace_resp.json()
            events = trace_payload.get("events", [])
            assert any(event.get("event") == "request_warning" for event in events)
        finally:
            await client.close()

    asyncio.run(run())


def test_unknown_structural_field_rejected(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "unknown_field": 123,
                },
            )
            assert resp.status == 400
            payload = await resp.json()
            error = payload.get("error", {})
            assert error.get("type") == "invalid_request_error"
        finally:
            await client.close()

    asyncio.run(run())


def test_create_app_without_agent_does_not_raise(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"

    async def run() -> None:
        client = await _create_client_without_agent(trace_path, monkeypatch)
        try:
            resp = await client.get("/v1/models")
            assert resp.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_returns_409_when_model_not_selected(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"

    async def run() -> None:
        client = await _create_client_without_agent(trace_path, monkeypatch)
        try:
            await _set_runtime_global_main(client, None)
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                },
            )
            assert resp.status == 409
            payload = await resp.json()
            error = payload.get("error", {})
            assert error.get("code") == "model_not_selected"
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_uses_runtime_global_main_config_for_scoped_default_agent(
    monkeypatch, tmp_path
) -> None:
    trace_path = tmp_path / "trace.log"
    captured_main_configs: list[ModelConfig | None] = []
    original_import_module = importlib.import_module

    class RuntimeTracer:
        def log(self, event_type: str, message: str, meta=None) -> None:
            del event_type, message, meta

    class RuntimeAgent(DummyAgent):
        def __init__(
            self,
            main_config: ModelConfig | None = None,
            **_kwargs: object,
        ) -> None:
            super().__init__(trace_path)
            self.main_config = main_config
            captured_main_configs.append(main_config)
            self.brain = object()
            self.tools_enabled = {"safe_mode": True}
            self.last_approval_request = None
            self.last_chat_interaction_id: str | None = None
            self._response_count = 0
            self.tracer = RuntimeTracer()

        def set_session_context(
            self,
            session_id: str | None,
            approved_categories: set[str],
        ) -> None:
            del session_id, approved_categories

        def reconfigure_models(
            self,
            main_config: ModelConfig,
            main_api_key: str | None = None,
            *,
            persist: bool = True,
            main_api_key_provider=None,
        ) -> None:
            del main_api_key, persist
            self.main_config = main_config

        def respond(self, messages) -> AgentResponse:
            del messages
            self._response_count += 1
            self.last_chat_interaction_id = f"trace-from-runtime-state-{self._response_count}"
            return AgentResponse("ok")

        def record_feedback_event(
            self,
            *,
            interaction_id: str,
            rating,
            labels=None,
            free_text=None,
        ) -> None:
            del interaction_id, rating, labels, free_text

    monkeypatch.setattr(
        "server.http.app.importlib.import_module",
        lambda module_name: (
            SimpleNamespace(Agent=RuntimeAgent)
            if module_name == "core.agent"
            else original_import_module(module_name)
        ),
    )

    async def run() -> None:
        client = await _create_client_without_agent(trace_path, monkeypatch)
        try:
            await _set_runtime_global_main(
                client,
                ModelConfig(
                    provider="openrouter",
                    model="gryphe/mythomax-l2-13b",
                ),
            )
            first = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                },
            )
            assert first.status == 200
            second = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Ещё раз"}],
                    "stream": False,
                },
            )
            assert second.status == 200
            first_meta = (await first.json()).get("slavik_meta")
            second_meta = (await second.json()).get("slavik_meta")
            assert isinstance(first_meta, dict)
            assert isinstance(second_meta, dict)
            assert first_meta.get("session_id") == "__principal__"
            assert second_meta.get("session_id") == "__principal__"
            assert len(captured_main_configs) == 1
            captured = captured_main_configs[0]
            assert captured is not None
            assert captured.provider == "openrouter"
            assert captured.model == "gryphe/mythomax-l2-13b"
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_completions_rejects_mismatched_runtime_session_scope(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            response = await client.post(
                "/v1/chat/completions",
                headers={"X-Slavik-Session": "session-a"},
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                    "slavik_meta": {
                        "runtime_mode": "auto",
                        "runtime_session_id": "session-b",
                    },
                },
            )

            assert response.status == 400
            payload = await response.json()
            assert payload["error"]["code"] == "session_scope_mismatch"
            assert agent.runtime_state_calls == []
        finally:
            await client.close()

    asyncio.run(run())


def test_agent_init_accepts_runtime_provider_model() -> None:
    from core.agent import Agent

    agent = Agent(
        brain=DummyBrain("ok"),
        main_config=ModelConfig(provider="openrouter", model="gryphe/mythomax-l2-13b"),
    )

    assert agent.main_config is not None
    assert agent.main_config.provider == "openrouter"
    assert agent.main_config.model == "gryphe/mythomax-l2-13b"


def test_agent_init_accepts_embeddings_provider_config() -> None:
    from core.agent import Agent

    agent = Agent(
        brain=DummyBrain("ok"),
        embeddings_provider="openai",
        embeddings_local_model="all-MiniLM-L6-v2",
        embeddings_openai_model="text-embedding-3-small",
        embeddings_openai_api_key="openai-test-key",
    )

    assert agent.vectors.provider == "openai"
    assert agent.vectors.model_name == "text-embedding-3-small"
    assert agent.vectors.openai_api_key == "openai-test-key"


def test_agent_init_with_external_brain_does_not_resolve_file_main() -> None:
    from core.agent import Agent

    agent = Agent(brain=DummyBrain("ok"))

    assert agent.main_config is None


def test_trace_endpoint_returns_events(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Тест"}],
                },
            )
            assert resp.status == 200
            payload = await resp.json()
            trace_id = payload.get("slavik_meta", {}).get("trace_id")
            assert isinstance(trace_id, str)

            # Automation trace diagnostics require ownership or the admin
            # Bearer; the plain api token no longer reads the global log.
            trace_resp = await client.get(
                f"/slavik/trace/{trace_id}",
                headers={"Authorization": "Bearer admin-secret"},
            )
            assert trace_resp.status == 200
            trace_payload = await trace_resp.json()
            events = trace_payload.get("events", [])
            assert isinstance(events, list)
            assert events
        finally:
            await client.close()

    asyncio.run(run())


def test_injected_agent_chat_completions_still_work_when_runtime_global_empty(
    monkeypatch, tmp_path
) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "stream": False,
                },
            )
            assert resp.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_approve_session_reflected(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            session_id = "session-123"
            approve_resp = await client.post(
                "/slavik/approve-session",
                headers={"Authorization": "Bearer admin-secret"},
                json={"session_id": session_id, "categories": ["EXEC_ARBITRARY"]},
            )
            assert approve_resp.status == 200
            approve_payload = await approve_resp.json()
            assert approve_payload.get("session_approved") is True
            assert approve_payload.get("approved_categories") == ["EXEC_ARBITRARY"]

            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "Привет"}],
                },
                headers={"X-Slavik-Session": session_id},
            )
            assert resp.status == 200
            payload = await resp.json()
            meta = payload.get("slavik_meta", {})
            assert meta.get("session_approved") is True
        finally:
            await client.close()

    asyncio.run(run())


def test_approval_required_response(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "danger action"}],
                },
            )
            assert resp.status == 400
            payload = await resp.json()
            error = payload.get("error", {})
            assert error.get("code") == "approval_required"
            details = error.get("details", {})
            assert details.get("category") == "SUDO"
            assert "prompt" in details
        finally:
            await client.close()

    asyncio.run(run())


def test_approval_flow_and_session_reset(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            session_id = "session-approve"
            first = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "danger action"}],
                },
                headers={"X-Slavik-Session": session_id},
            )
            assert first.status == 400

            approve = await client.post(
                "/slavik/approve-session",
                headers={"Authorization": "Bearer admin-secret"},
                json={
                    "session_id": session_id,
                    "categories": ["SUDO", "EXEC_ARBITRARY"],
                },
            )
            assert approve.status == 200

            second = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "danger action"}],
                },
                headers={"X-Slavik-Session": session_id},
            )
            assert second.status == 200

            new_session = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "danger action"}],
                },
                headers={"X-Slavik-Session": "session-new"},
            )
            assert new_session.status == 400
        finally:
            await client.close()

    asyncio.run(run())


def test_approve_session_requires_admin_bearer_token(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "")
    monkeypatch.setenv("SLAVIK_API_TOKEN", "")
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            missing_admin_resp = await client.post(
                "/slavik/approve-session",
                json={"session_id": "s1", "categories": ["EXEC_ARBITRARY"]},
            )
            assert missing_admin_resp.status == 503
            missing_admin_payload = await missing_admin_resp.json()
            missing_error = missing_admin_payload.get("error")
            assert isinstance(missing_error, dict)
            assert missing_error.get("code") == "admin_token_not_configured"

            monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")
            monkeypatch.setenv("SLAVIK_API_TOKEN", "api-secret")

            no_auth_resp = await client.post(
                "/slavik/approve-session",
                json={"session_id": "s1", "categories": ["EXEC_ARBITRARY"]},
            )
            assert no_auth_resp.status == 401

            invalid_auth_resp = await client.post(
                "/slavik/approve-session",
                headers={"Authorization": "Bearer wrong-secret"},
                json={"session_id": "s1", "categories": ["EXEC_ARBITRARY"]},
            )
            assert invalid_auth_resp.status == 401

            api_token_resp = await client.post(
                "/slavik/approve-session",
                headers={"Authorization": "Bearer api-secret"},
                json={"session_id": "s1", "categories": ["EXEC_ARBITRARY"]},
            )
            assert api_token_resp.status == 401

            valid_admin_resp = await client.post(
                "/slavik/approve-session",
                headers={"Authorization": "Bearer admin-secret"},
                json={"session_id": "s1", "categories": ["EXEC_ARBITRARY"]},
            )
            assert valid_admin_resp.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_control_plane_requires_admin_token(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "")
    monkeypatch.setenv("SLAVIK_API_TOKEN", "")
    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)

    async def run() -> None:
        client = await _create_client(agent, trace_path, monkeypatch)
        try:
            missing_admin_resp = await client.post(
                "/slavik/admin/settings/security",
                json={"tools": {"state": {"web": True}}},
            )
            assert missing_admin_resp.status == 503
            missing_admin_payload = await missing_admin_resp.json()
            missing_error = missing_admin_payload.get("error")
            assert isinstance(missing_error, dict)
            assert missing_error.get("code") == "admin_token_not_configured"

            monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")
            monkeypatch.setenv("SLAVIK_API_TOKEN", "api-secret")

            invalid_auth_resp = await client.post(
                "/slavik/admin/settings/security",
                headers={"Authorization": "Bearer wrong-secret"},
                json={"tools": {"state": {"web": True}}},
            )
            assert invalid_auth_resp.status == 401

            api_token_resp = await client.post(
                "/slavik/admin/settings/security",
                headers={"Authorization": "Bearer api-secret"},
                json={"tools": {"state": {"web": True}}},
            )
            assert api_token_resp.status == 401

            valid_admin_resp = await client.post(
                "/slavik/admin/settings/security",
                headers={"Authorization": "Bearer admin-secret"},
                json={"tools": {"state": {"web": True}}},
            )
            assert valid_admin_resp.status == 200
            payload = await valid_admin_resp.json()
            settings = payload.get("settings")
            assert isinstance(settings, dict)
            tools = settings.get("tools")
            assert isinstance(tools, dict)
            state = tools.get("state")
            assert isinstance(state, dict)
            assert state.get("web") is True
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("hold", [False, True])
def test_api_session_context_is_owned_and_fail_closed(monkeypatch, tmp_path, fault, hold):  # noqa: ANN001, ANN201
    from server.http.handlers import chat

    trace_path = tmp_path / "trace.log"
    agent = DummyAgent(trace_path)
    context_calls = []
    dispatch_calls = []
    set_context = agent.set_session_context
    respond = agent.respond

    def install_context(session_id, categories):
        context_calls.append((session_id, categories))
        if fault:
            raise RuntimeError("context installation failed")
        set_context(session_id, categories)

    def dispatch(messages):
        dispatch_calls.append(messages)
        return respond(messages)

    monkeypatch.setattr(agent, "set_session_context", install_context)
    monkeypatch.setattr(agent, "respond", dispatch)

    async def run():
        client = await _create_client(agent, trace_path, monkeypatch)
        lock = asyncio.Lock()
        entered = asyncio.Event()
        scopes = []

        def owned_lock(request, session_id):
            scopes.append(chat._agent_scope(request, session_id))
            entered.set()
            return lock

        monkeypatch.setattr(chat, "_agent_lock_for_request", owned_lock)
        if hold:
            await lock.acquire()
        pending = asyncio.create_task(
            client.post(
                "/v1/chat/completions",
                json={"model": "slavik", "messages": [{"role": "user", "content": "hi"}]},
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            if hold:
                assert context_calls == []
                assert dispatch_calls == []
                await client.app["session_store"].approve(scopes[0], {"NETWORK_RISK"})
                lock.release()
            response = await pending
            assert response.status == (500 if fault else 200)
            assert len(context_calls) == 1
            assert context_calls[0][1] == ({"NETWORK_RISK"} if hold else set())
            assert len(dispatch_calls) == (0 if fault else 1)
        finally:
            if lock.locked():
                lock.release()
            await pending
            await client.close()

    asyncio.run(run())


def test_api_explicit_session_keeps_initial_default_model(monkeypatch, tmp_path) -> None:
    class CapturingAgent(DummyAgent):
        def reconfigure_models(
            self, main_config, main_api_key=None, *, persist=True, main_api_key_provider=None
        ):
            self.main_config = main_config

    async def run() -> None:
        agent = CapturingAgent(tmp_path / "trace.log")
        client = await _create_client(agent, tmp_path / "trace.log", monkeypatch)
        try:
            await _set_runtime_global_main(client, ModelConfig(provider="local", model="model-a"))
            payload = {
                "model": "slavik",
                "messages": [{"role": "user", "content": "hi"}],
            }
            first = await client.post(
                "/v1/chat/completions",
                headers={"X-Slavik-Session": "stable-api-session"},
                json=payload,
            )
            assert first.status == 200
            await first.read()
            await _set_runtime_global_main(client, ModelConfig(provider="local", model="model-b"))
            second = await client.post(
                "/v1/chat/completions",
                headers={"X-Slavik-Session": "stable-api-session"},
                json=payload,
            )
            assert second.status == 200
            await second.read()
            assert agent.main_config.model == "model-a"
            assert await client.app["ui_hub"].get_session_model("stable-api-session") == {
                "provider": "local",
                "model": "model-a",
            }
        finally:
            await client.close()

    asyncio.run(run())
