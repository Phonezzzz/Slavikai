from __future__ import annotations

# ruff: noqa: F403,F405
import asyncio
import json
import stat
from pathlib import Path

import pytest
import requests

from config.api_keys import load_api_keys, save_api_keys

from .fakes import *


def _isolate_settings_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    api_keys_path = tmp_path / "config" / "api_keys.json"
    monkeypatch.setattr("server.http_api.API_KEYS_PATH", api_keys_path)
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", tmp_path / "ui_settings.json")
    monkeypatch.setattr("server.http_api.MODEL_CONFIG_PATH", tmp_path / "model_config.json")
    for env_name in (
        "XAI_API_KEY",
        "OPENROUTER_API_KEY",
        "LOCAL_LLM_API_KEY",
        "INCEPTION_API_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
    ):
        monkeypatch.delenv(env_name, raising=False)
    return api_keys_path


def _provider_settings(payload: object, provider_name: str) -> dict[str, object]:
    assert isinstance(payload, dict)
    settings = payload.get("settings")
    assert isinstance(settings, dict)
    providers = settings.get("providers")
    assert isinstance(providers, list)
    for provider in providers:
        if isinstance(provider, dict) and provider.get("provider") == provider_name:
            return provider
    raise AssertionError(f"Provider settings not found: {provider_name}")


def test_api_key_save_and_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    api_keys_path = _isolate_settings_paths(monkeypatch, tmp_path)
    checked: list[tuple[str, str]] = []

    def validate(provider: str, api_key: str) -> str | None:
        checked.append((provider, api_key))
        return None

    monkeypatch.setattr("server.http_api._validate_provider_api_key", validate)

    async def run() -> None:
        first_client = await _create_client(DummyAgent())
        try:
            response = await first_client.post(
                "/ui/api/settings",
                json={"providers": {"openrouter": {"api_key": "test-openrouter-key"}}},
            )
            assert response.status == 200
            payload = await response.json()
            provider = _provider_settings(payload, "openrouter")
            assert provider.get("api_key_set") is True
            assert provider.get("api_key_stored") is True
            assert provider.get("api_key_source") == "file"
            assert "test-openrouter-key" not in json.dumps(payload)
        finally:
            await first_client.close()

        reloaded_client = await _create_client(DummyAgent())
        try:
            response = await reloaded_client.get("/ui/api/settings")
            assert response.status == 200
            provider = _provider_settings(await response.json(), "openrouter")
            assert provider.get("api_key_set") is True
            assert provider.get("api_key_stored") is True
            assert provider.get("api_key_source") == "file"
        finally:
            await reloaded_client.close()

    asyncio.run(run())

    assert checked == [("openrouter", "test-openrouter-key")]
    assert load_api_keys(path=api_keys_path) == {"openrouter": "test-openrouter-key"}
    assert stat.S_IMODE(api_keys_path.stat().st_mode) == 0o600


def test_api_key_used_in_next_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_settings_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "server.http_api._validate_provider_api_key",
        lambda provider, api_key: None,
    )
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["review-model"], None),
    )

    async def run() -> None:
        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            save_response = await client.post(
                "/ui/api/settings",
                json={"providers": {"openrouter": {"api_key": "next-request-key"}}},
            )
            assert save_response.status == 200

            create_response = await client.post("/ui/api/sessions")
            session = (await create_response.json()).get("session")
            assert isinstance(session, dict)
            session_id = session.get("session_id")
            assert isinstance(session_id, str)

            select_response = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "openrouter", "model": "review-model"},
            )
            assert select_response.status == 200

            send_response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "use saved credentials"},
            )
            assert send_response.status == 200
            assert agent.last_api_key == "next-request-key"
        finally:
            await client.close()

    asyncio.run(run())


def test_invalid_api_key_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api_keys_path = _isolate_settings_paths(monkeypatch, tmp_path)
    save_api_keys({"openrouter": "previous-valid-key"}, path=api_keys_path)
    monkeypatch.setattr(
        "server.http_api._validate_provider_api_key",
        lambda provider, api_key: "API-ключ для openrouter отклонён провайдером (HTTP 401).",
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.post(
                "/ui/api/settings",
                json={"providers": {"openrouter": {"api_key": "rejected-key"}}},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_api_key"
            assert "отклонён" in str(error.get("message"))
            assert "rejected-key" not in json.dumps(payload)
        finally:
            await client.close()

    asyncio.run(run())

    assert load_api_keys(path=api_keys_path) == {"openrouter": "previous-valid-key"}


def test_provider_api_key_validation_uses_authenticated_models_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, object] = {}

    class ValidResponse:
        def raise_for_status(self) -> None:
            return None

    def get_valid(
        url: str,
        *,
        headers: dict[str, str],
        timeout: int,
        stream: bool = False,
    ) -> ValidResponse:
        observed.update(url=url, headers=headers, timeout=timeout, stream=stream)
        return ValidResponse()

    monkeypatch.setattr("server.http.common.ui_settings.requests.get", get_valid)

    from server.http.common import ui_settings

    assert ui_settings._validate_provider_api_key("openai", "  valid-key  ") is None
    assert observed == {
        "url": ui_settings.OPENAI_MODELS_ENDPOINT,
        "headers": {"Authorization": "Bearer valid-key"},
        "timeout": ui_settings.MODEL_FETCH_TIMEOUT,
        "stream": True,
    }

    class RejectedResponse:
        def raise_for_status(self) -> None:
            response = requests.Response()
            response.status_code = 401
            raise requests.HTTPError(response=response)

    monkeypatch.setattr(
        "server.http.common.ui_settings.requests.get",
        lambda *args, **kwargs: RejectedResponse(),
    )

    error = ui_settings._validate_provider_api_key("openrouter", "rejected-key")
    assert error == "API-ключ для openrouter отклонён провайдером (HTTP 401)."
    assert "rejected-key" not in error


def test_model_selection_applied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_settings_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["model-a", "model-b"], None),
    )

    async def run() -> None:
        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            create_response = await client.post("/ui/api/sessions")
            session = (await create_response.json()).get("session")
            assert isinstance(session, dict)
            session_id = session.get("session_id")
            assert isinstance(session_id, str)

            select_response = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "local", "model": "model-b"},
            )
            assert select_response.status == 200

            send_response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "use the selected model"},
            )
            assert send_response.status == 200
            assert agent.last_provider == "local"
            assert agent.last_model == "model-b"
        finally:
            await client.close()

    asyncio.run(run())


def test_default_model_is_persisted_and_inherited_by_new_sessions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_settings_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["deepseek-chat", "deepseek-reasoner"], None),
    )

    async def run() -> None:
        client = await _create_client(CaptureConfigAgent())
        try:
            save_response = await client.post(
                "/ui/api/settings",
                json={"model": {"provider": "deepseek", "model": "deepseek-chat"}},
            )
            assert save_response.status == 200
            settings = (await save_response.json()).get("settings")
            assert isinstance(settings, dict)
            assert settings.get("model") == {
                "provider": "deepseek",
                "model": "deepseek-chat",
            }

            monkeypatch.setattr(
                "server.http_api._fetch_provider_models",
                lambda *args, **kwargs: (_ for _ in ()).throw(
                    AssertionError("unchanged default model must not be fetched again")
                ),
            )
            repeat_response = await client.post(
                "/ui/api/settings",
                json={
                    "model": {"provider": "deepseek", "model": "deepseek-chat"},
                },
            )
            assert repeat_response.status == 200

            create_response = await client.post("/ui/api/sessions")
            assert create_response.status == 200
            session = (await create_response.json()).get("session")
            assert isinstance(session, dict)
            assert session.get("selected_model") == {
                "provider": "deepseek",
                "model": "deepseek-chat",
            }
        finally:
            await client.close()

    asyncio.run(run())

    persisted = json.loads((tmp_path / "model_config.json").read_text(encoding="utf-8"))
    assert persisted["main"]["provider"] == "deepseek"
    assert persisted["main"]["model"] == "deepseek-chat"


def test_environment_api_key_takes_priority_over_saved_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api_keys_path = _isolate_settings_paths(monkeypatch, tmp_path)
    save_api_keys({"openrouter": "saved-file-key"}, path=api_keys_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-key")

    from server import http_api
    from server.http.common.key_delegation import KeyAccessContext

    owner = KeyAccessContext(principal_id="owner", owner_principal_id="owner")
    assert http_api._resolve_provider_api_key("openrouter", access=owner) == "environment-key"
    assert http_api._provider_api_key_source("openrouter") == "env"


def test_default_model_update_does_not_reconfigure_existing_scoped_agents(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from server.agent_provider import AgentScope, ScopedAgentProvider

    _isolate_settings_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["model-a", "model-b"], None),
    )

    async def run() -> None:
        agents: list[CaptureConfigAgent] = []

        def factory(scope, config):
            agent = CaptureConfigAgent()
            agent.reconfigure_models(config, persist=False)
            agents.append(agent)
            return agent

        provider = ScopedAgentProvider(factory=factory)
        app = create_app(
            agent=DummyAgent(),
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        app["agent_provider"] = provider
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            first = await client.post(
                "/ui/api/settings",
                json={"model": {"provider": "local", "model": "model-a"}},
            )
            assert first.status == 200
            await first.read()
            sessions = []
            for _ in range(2):
                response = await client.post("/ui/api/sessions")
                assert response.status == 200
                sessions.append((await response.json())["session"]["session_id"])
            state = app["runtime_model_state"]
            original = await state.get_global_main()
            for principal in ("owner", "member"):
                for session in sessions:
                    await provider.get_for_current_task(AgentScope(principal, session), original)
            assert len(agents) == 4
            assert all(agent.last_model == "model-a" for agent in agents)

            updated = await client.post(
                "/ui/api/settings",
                json={"model": {"provider": "local", "model": "model-b"}},
            )
            assert updated.status == 200
            await updated.read()
            # Проверяем до следующего request: resolver мог бы скрыть ошибочный broadcast.
            assert all(agent.last_model == "model-a" for agent in agents)
            for session in sessions:
                assert (
                    await app["runtime_model_resolver"].resolve_main(session)
                ).model == "model-a"
                assert (await app["ui_hub"].get_session_model(session))["model"] == "model-a"
            created = await client.post("/ui/api/sessions")
            assert created.status == 200
            new_session = (await created.json())["session"]
            assert new_session["selected_model"] == {"provider": "local", "model": "model-b"}
            assert (await state.get_global_main()).model == "model-b"
        finally:
            await client.close()

    asyncio.run(run())


def test_plan_model_is_restored_from_persisted_session_after_default_change(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_settings_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["model-a", "model-b"], None),
    )

    from config.model_store import load_model_configs

    monkeypatch.setattr(
        "server.http.app.load_model_configs",
        lambda: load_model_configs(tmp_path / "model_config.json"),
    )

    async def start(agent):
        app = create_app(
            agent=agent,
            ui_storage=SQLiteUISessionStorage(tmp_path / "sessions.db"),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        return client

    async def run() -> None:
        client = await start(CaptureConfigAgent())
        try:
            saved = await client.post(
                "/ui/api/settings",
                json={"model": {"provider": "local", "model": "model-a"}},
            )
            assert saved.status == 200
            await saved.read()
            created = await client.post("/ui/api/sessions")
            session_id = (await created.json())["session"]["session_id"]
            changed = await client.post(
                "/ui/api/settings",
                json={"model": {"provider": "local", "model": "model-b"}},
            )
            assert changed.status == 200
            await changed.read()
        finally:
            await client.close()
        agent = CaptureConfigAgent()
        restarted = await start(agent)
        try:
            state = restarted.app["runtime_model_state"]
            assert await state.get_session_override(session_id) is None
            assert (await state.get_global_main()).model == "model-b"
            headers = {"X-Slavik-Session": session_id}
            mode = await restarted.post("/ui/api/mode", headers=headers, json={"mode": "plan"})
            assert mode.status == 200
            await mode.read()
            drafted = await restarted.post(
                "/ui/api/plan/draft",
                headers=headers,
                json={"goal": "inspect workspace"},
            )
            assert drafted.status == 200, await drafted.text()
            await drafted.read()
            assert agent.last_model == "model-a"
        finally:
            await restarted.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "endpoint,payload",
    [
        ("/ui/api/chat/send", {"content": "first answer"}),
        ("/ui/api/mode", {"mode": "plan"}),
    ],
)
def test_auto_created_ui_session_keeps_creation_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    endpoint,
    payload,
) -> None:
    _isolate_settings_paths(monkeypatch, tmp_path)

    async def run() -> None:
        from llm.types import ModelConfig

        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            state = client.app["runtime_model_state"]
            await state.set_global_main(ModelConfig(provider="local", model="model-a"))
            created = await client.post(endpoint, json=payload)
            assert created.status == 200, await created.text()
            body = await created.json()
            session_id = body["session_id"]
            await state.set_global_main(ModelConfig(provider="local", model="model-b"))
            assert await client.app["ui_hub"].get_session_model(session_id) == {
                "provider": "local",
                "model": "model-a",
            }
            assert (
                await client.app["runtime_model_resolver"].resolve_main(session_id)
            ).model == "model-a"
            if endpoint == "/ui/api/chat/send":
                repeated = await client.post(
                    endpoint, headers={"X-Slavik-Session": session_id}, json=payload
                )
                assert repeated.status == 200, await repeated.text()
                await repeated.read()
                assert agent.last_model == "model-a"
        finally:
            await client.close()

    asyncio.run(run())
