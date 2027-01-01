from __future__ import annotations

from core.agent import Agent
from llm.brain_base import Brain
from llm.types import LLMResult, ModelConfig
from shared.models import LLMMessage

# ruff: noqa: F403,F405
from .fakes import *
from .fakes import enable_manual_speech, fake_manual_speech_service


async def _save_preferences(client, payload):
    response = await client.get("/ui/api/settings")
    snapshot = (await response.json())["settings"]
    return await client.post(
        "/ui/api/settings", headers={"If-Match": snapshot["preferences_etag"]}, json=payload
    )


def test_ui_settings_unauthorized_logs_structured_denial(monkeypatch) -> None:
    records: list[dict[str, object]] = []

    def _capture_log(level: int, message: str, *args, **kwargs) -> None:
        del level, args
        extra = kwargs.get("extra")
        if isinstance(extra, dict):
            records.append(dict(extra))
        else:
            records.append({"message": message})

    monkeypatch.setattr("server.http_api.logger.log", _capture_log)

    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="ui-auth-required",
                browser_auth_mode="token",
            ),
        )
        server = TestServer(app)
        client = TestClient(server)
        await client.start_server()
        try:
            response = await client.get("/ui/api/settings")
            assert response.status == 401
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "unauthorized"
        finally:
            await client.close()

    asyncio.run(run())
    # E08 log contract: stable codes only, no settings snapshot,
    # path or remote address in the log record.
    assert records
    assert any(
        item.get("event") == "auth.access_denied" and item.get("reason_code") == "unauthorized"
        for item in records
    )
    assert not any(
        "settings_snapshot" in item or "path" in item or "remote" in item for item in records
    )


def test_ui_settings_endpoint() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.get("/ui/api/settings")
            assert response.status == 200
            payload = await response.json()
            settings = payload.get("settings")
            assert isinstance(settings, dict)
            personalization = settings.get("personalization")
            assert isinstance(personalization, dict)
            assert isinstance(personalization.get("tone"), str)
            assert isinstance(personalization.get("system_prompt"), str)
            appearance = settings.get("appearance")
            assert isinstance(appearance, dict)
            assert appearance.get("theme") in {"default", "oled"}
            composer = settings.get("composer")
            assert isinstance(composer, dict)
            assert isinstance(composer.get("long_paste_to_file_enabled"), bool)
            assert isinstance(composer.get("long_paste_threshold_chars"), int)
            memory = settings.get("memory")
            assert isinstance(memory, dict)
            assert "auto_save_dialogue" not in memory
            assert isinstance(memory.get("inbox_max_items"), int)
            embeddings = memory.get("embeddings")
            assert isinstance(embeddings, dict)
            assert embeddings.get("provider") in {"local", "openai"}
            assert isinstance(embeddings.get("local_model"), str)
            assert isinstance(embeddings.get("openai_model"), str)
            tools = settings.get("tools")
            assert isinstance(tools, dict)
            state = tools.get("state")
            assert isinstance(state, dict)
            assert "safe_mode" in state
            providers = settings.get("providers")
            assert isinstance(providers, list)
            provider_names = {item.get("provider") for item in providers if isinstance(item, dict)}
            expected = {"local", "openrouter", "xai", "inception", "openai", "deepseek"}
            assert provider_names == expected
            for provider in providers:
                assert isinstance(provider, dict)
                assert "api_key_value" not in provider
            audio = settings.get("audio")
            assert isinstance(audio, dict)
            tts = audio.get("tts")
            assert isinstance(tts, dict)
            assert tts.get("provider") == "openai"
            assert tts.get("api_key_env") == "OPENAI_API_KEY"
            assert isinstance(tts.get("api_key_set"), bool)
            assert tts.get("api_key_source") in {"env", "file", "missing"}
            assert "backend_ready" not in tts
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_settings_update_endpoint(monkeypatch, tmp_path) -> None:
    memory_path = tmp_path / "memory.json"
    tools_path = tmp_path / "tools.json"
    ui_settings_path = tmp_path / "ui_settings.json"

    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)
    monkeypatch.setattr(
        "server.http_api.load_memory_config",
        lambda: load_memory_config_from_path(path=memory_path),
    )
    monkeypatch.setattr(
        "server.http_api.save_memory_config",
        lambda config: save_memory_config_to_path(config, path=memory_path),
    )
    monkeypatch.setattr(
        "server.http_api.load_tools_config",
        lambda: load_tools_config_from_path(path=tools_path),
    )
    monkeypatch.setattr(
        "server.http_api.save_tools_config",
        lambda config: save_tools_config_to_path(config, path=tools_path),
    )
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
    monkeypatch.delenv("INCEPTION_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            personal = await _save_preferences(
                client,
                {
                    "personalization": {
                        "tone": "direct",
                        "system_prompt": "Focus on concise implementation details.",
                    },
                    "composer": {
                        "long_paste_to_file_enabled": False,
                        "long_paste_threshold_chars": 20000,
                    },
                    "appearance": {"theme": "oled", "user_message_color": "#FfA012"},
                },
            )
            assert personal.status == 200
            await personal.read()
            response = await client.post(
                "/ui/api/settings",
                json={
                    "memory": {
                        "inbox_max_items": 77,
                        "inbox_ttl_days": 14,
                        "inbox_writes_per_minute": 9,
                        "embeddings": {
                            "provider": "local",
                            "local_model": "test-embeddings-v1",
                            "openai_model": "text-embedding-3-small",
                        },
                    },
                },
            )
            assert response.status == 200
            payload = await response.json()
            settings = payload.get("settings")
            assert isinstance(settings, dict)
            personalization = settings.get("personalization")
            assert isinstance(personalization, dict)
            assert personalization.get("tone") == "direct"
            assert (
                personalization.get("system_prompt") == "Focus on concise implementation details."
            )
            composer = settings.get("composer")
            assert isinstance(composer, dict)
            assert composer.get("long_paste_to_file_enabled") is False
            assert composer.get("long_paste_threshold_chars") == 20000
            appearance = settings.get("appearance")
            assert isinstance(appearance, dict)
            assert appearance.get("theme") == "oled"
            assert appearance.get("user_message_color") == "#FfA012"
            memory = settings.get("memory")
            assert isinstance(memory, dict)
            assert "auto_save_dialogue" not in memory
            assert memory.get("inbox_max_items") == 77
            assert memory.get("inbox_ttl_days") == 14
            assert memory.get("inbox_writes_per_minute") == 9
            embeddings = memory.get("embeddings")
            assert isinstance(embeddings, dict)
            assert embeddings.get("provider") == "local"
            assert embeddings.get("local_model") == "test-embeddings-v1"
            assert embeddings.get("openai_model") == "text-embedding-3-small"
            tools = settings.get("tools")
            assert isinstance(tools, dict)
            state = tools.get("state")
            assert isinstance(state, dict)
            assert state.get("safe_mode") is True
            assert state.get("web") is False
            providers = settings.get("providers")
            assert isinstance(providers, list)
            provider_by_name = {
                item.get("provider"): item for item in providers if isinstance(item, dict)
            }
            xai_provider = provider_by_name.get("xai")
            assert isinstance(xai_provider, dict)
            assert xai_provider.get("api_key_set") is False
            assert xai_provider.get("api_key_source") == "missing"
            assert "api_key_value" not in xai_provider
            openrouter_provider = provider_by_name.get("openrouter")
            assert isinstance(openrouter_provider, dict)
            assert openrouter_provider.get("api_key_set") is False
            assert openrouter_provider.get("api_key_source") == "missing"
            assert "api_key_value" not in openrouter_provider
            inception_provider = provider_by_name.get("inception")
            assert isinstance(inception_provider, dict)
            assert inception_provider.get("api_key_set") is False
            assert inception_provider.get("api_key_source") == "missing"
            assert "api_key_value" not in inception_provider

            saved_payload = json.loads(ui_settings_path.read_text(encoding="utf-8"))
            assert isinstance(saved_payload, dict)
            assert "providers" not in saved_payload
            assert "appearance" not in saved_payload
            assert "personalization" not in saved_payload
            assert "composer" not in saved_payload
            openai_provider = provider_by_name.get("openai")
            assert isinstance(openai_provider, dict)
            assert openai_provider.get("api_key_set") is False
            assert openai_provider.get("api_key_source") == "missing"
            assert "api_key_value" not in openai_provider
            audio = settings.get("audio")
            assert isinstance(audio, dict)
            tts = audio.get("tts")
            assert isinstance(tts, dict)
            assert tts.get("provider") == "openai"
            assert tts.get("api_key_env") == "OPENAI_API_KEY"
            assert tts.get("api_key_set") is False
            assert tts.get("api_key_source") == "missing"
            assert "backend_ready" not in tts
        finally:
            await client.close()

    asyncio.run(run())


def test_user_plane_settings_allows_only_supported_fields(monkeypatch) -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            personal = await _save_preferences(
                client,
                {
                    "personalization": {"tone": "strict"},
                    "composer": {"long_paste_threshold_chars": 25000},
                    "appearance": {"theme": "oled"},
                },
            )
            assert personal.status == 200
            allowed_resp = await client.post(
                "/ui/api/settings", json={"memory": {"inbox_max_items": 101}}
            )
            assert allowed_resp.status == 200

            forbidden_resp = await client.post(
                "/ui/api/settings",
                json={"non_security_unknown_field": {"value": True}},
            )
            assert forbidden_resp.status == 403
            forbidden_payload = await forbidden_resp.json()
            error = forbidden_payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "security_fields_forbidden"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_settings_update_rejects_unknown_provider() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.post(
                "/ui/api/settings",
                json={"providers": {"unknown": {"api_key": "not-used"}}},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_request_error"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_settings_update_drops_legacy_provider_api_keys(tmp_path, monkeypatch) -> None:
    ui_settings_path = tmp_path / "ui_settings.json"
    ui_settings_path.write_text(
        json.dumps(
            {
                "providers": {
                    "xai": {"api_key": "legacy-xai"},
                    "openrouter": {"api_key": "legacy-openrouter"},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.post(
                "/ui/api/settings",
                json={"providers": {}},
            )
            assert response.status == 200
            persisted = json.loads(ui_settings_path.read_text(encoding="utf-8"))
            assert isinstance(persisted, dict)
            assert "providers" not in persisted
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_settings_no_api_key_leak(monkeypatch, tmp_path) -> None:
    ui_settings_path = tmp_path / "ui_settings.json"
    ui_settings_path.write_text(
        json.dumps(
            {
                "providers": {
                    "xai": {"api_key": "xai-secret-key"},
                    "openrouter": {"api_key": "or-secret-key"},
                    "openai": {"api_key": "openai-secret-key"},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.get("/ui/api/settings")
            assert response.status == 200
            payload = await response.json()
            settings = payload.get("settings")
            assert isinstance(settings, dict)
            providers = settings.get("providers")
            assert isinstance(providers, list)
            for provider in providers:
                assert isinstance(provider, dict)
                assert "api_key_value" not in provider
                source = provider.get("api_key_source")
                assert source in {"env", "file", "missing"}
        finally:
            await client.close()

    asyncio.run(run())


def test_control_plane_security_settings_applies_tools_live(monkeypatch, tmp_path) -> None:
    tools_path = tmp_path / "tools.json"
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")
    monkeypatch.setattr(
        "server.http_api.load_tools_config",
        lambda: load_tools_config_from_path(path=tools_path),
    )
    monkeypatch.setattr(
        "server.http_api.save_tools_config",
        lambda config: save_tools_config_to_path(config, path=tools_path),
    )

    async def run() -> None:
        agent = LiveToolsAgent()
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            assert status_resp.status == 200
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)
            await _enter_act_mode(client, session_id, goal="live web tool settings")

            disabled_resp = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "/web btc price"},
            )
            assert disabled_resp.status == 200
            disabled_payload = await disabled_resp.json()
            disabled_messages = disabled_payload.get("messages")
            assert isinstance(disabled_messages, list)
            assert disabled_messages
            disabled_last = disabled_messages[-1]
            assert isinstance(disabled_last, dict)
            disabled_text = disabled_last.get("content")
            assert isinstance(disabled_text, str)
            assert "Инструмент web отключён" in disabled_text

            settings_resp = await client.post(
                "/slavik/admin/settings/security",
                headers={"Authorization": "Bearer admin-secret"},
                json={"tools": {"state": {"web": True}}},
            )
            assert settings_resp.status == 200
            settings_payload = await settings_resp.json()
            settings = settings_payload.get("settings")
            assert isinstance(settings, dict)
            tools = settings.get("tools")
            assert isinstance(tools, dict)
            state = tools.get("state")
            assert isinstance(state, dict)
            assert state.get("web") is True
            assert agent.tools_enabled.get("web") is True
            assert agent.update_calls
            assert agent.update_calls[-1].get("web") is True

            enabled_resp = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "/web btc price"},
            )
            assert enabled_resp.status == 200
            enabled_payload = await enabled_resp.json()
            enabled_messages = enabled_payload.get("messages")
            assert isinstance(enabled_messages, list)
            assert enabled_messages
            enabled_last = enabled_messages[-1]
            assert isinstance(enabled_last, dict)
            enabled_text = enabled_last.get("content")
            assert isinstance(enabled_text, str)
            assert enabled_text == "WEB_OK"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_settings_update_rejects_invalid_composer_threshold() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await _save_preferences(
                client,
                {"composer": {"long_paste_threshold_chars": 10}},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_preferences"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_settings_rejects_retired_memory_auto_save() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.post(
                "/ui/api/settings",
                json={"memory": {"auto_save_dialogue": True}},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "memory_confirmation_required"
        finally:
            await client.close()

    asyncio.run(run())


def test_settings_update_applies_embeddings_config_live(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-test-key")

    async def run() -> None:
        agent = LiveEmbeddingsAgent()
        client = await _create_client(agent)
        try:
            response = await client.post(
                "/ui/api/settings",
                json={
                    "memory": {
                        "embeddings": {
                            "provider": "openai",
                            "local_model": "all-MiniLM-L6-v2",
                            "openai_model": "text-embedding-3-small",
                        }
                    },
                },
            )
            assert response.status == 200
            payload = await response.json()
            settings = payload.get("settings")
            assert isinstance(settings, dict)
            memory = settings.get("memory")
            assert isinstance(memory, dict)
            embeddings = memory.get("embeddings")
            assert isinstance(embeddings, dict)
            assert embeddings.get("provider") == "openai"
            assert embeddings.get("local_model") == "all-MiniLM-L6-v2"
            assert embeddings.get("openai_model") == "text-embedding-3-small"
            assert agent.embeddings_provider == "openai"
            assert agent.embeddings_openai_model == "text-embedding-3-small"
            assert agent.set_calls
            last_call = dict(agent.set_calls[-1])
            # Bounded handle instead of the raw key; resolving it
            # proves the owner grant for this agent's principal.
            handle = last_call.pop("openai_api_key")
            assert callable(handle)
            assert handle() == "openai-env-test-key"
            assert last_call == {
                "provider": "openai",
                "local_model": "all-MiniLM-L6-v2",
                "openai_model": "text-embedding-3-small",
            }
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_memory_conflicts_endpoints() -> None:
    async def run() -> None:
        client = await _create_client(MemoryConflictAgent())
        try:
            list_resp = await client.get("/ui/api/memory/conflicts")
            assert list_resp.status == 200
            list_payload = await list_resp.json()
            conflicts = list_payload.get("conflicts")
            assert isinstance(conflicts, list)
            assert len(conflicts) == 1
            first = conflicts[0]
            assert isinstance(first, dict)
            assert first.get("stable_key") == "policy:avoid_emoji"

            resolve_resp = await client.post(
                "/ui/api/memory/conflicts/resolve",
                json={"stable_key": "policy:avoid_emoji", "action": "activate"},
            )
            assert resolve_resp.status == 200
            resolve_payload = await resolve_resp.json()
            resolved = resolve_payload.get("resolved")
            assert isinstance(resolved, dict)
            assert resolved.get("status") == "active"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_memory_pinned_endpoints() -> None:
    async def run() -> None:
        client = await _create_client(MemoryPinnedAgent())
        try:
            empty_resp = await client.get("/ui/api/memory/pinned")
            assert empty_resp.status == 200
            empty_payload = await empty_resp.json()
            assert empty_payload.get("pinned") == []

            pin_resp = await client.post(
                "/ui/api/memory/pin",
                json={"stable_key": "preference:response_format"},
            )
            assert pin_resp.status == 200
            pin_payload = await pin_resp.json()
            atom = pin_payload.get("atom")
            assert isinstance(atom, dict)
            assert atom.get("pinned") is True

            pinned_resp = await client.get("/ui/api/memory/pinned")
            assert pinned_resp.status == 200
            pinned_payload = await pinned_resp.json()
            pinned = pinned_payload.get("pinned")
            assert isinstance(pinned, list)
            assert len(pinned) == 1
            assert pinned[0].get("stable_key") == "preference:response_format"

            unpin_resp = await client.post(
                "/ui/api/memory/unpin",
                json={"stable_key": "preference:response_format"},
            )
            assert unpin_resp.status == 200
            unpin_payload = await unpin_resp.json()
            unpinned_atom = unpin_payload.get("atom")
            assert isinstance(unpinned_atom, dict)
            assert unpinned_atom.get("pinned") is False
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_stt_transcribe_success(monkeypatch, tmp_path) -> None:
    ui_settings_path = tmp_path / "ui_settings.json"
    ui_settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-test-key")
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)
    monkeypatch.setattr(
        "server.http_api.requests.post",
        lambda *args, **kwargs: FakeSttResponse(200, {"text": "привет мир"}),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            data = FormData()
            data.add_field(
                "audio",
                b"fake-audio",
                filename="recording.webm",
                content_type="audio/webm",
            )
            data.add_field("language", "ru")
            response = await client.post("/ui/api/stt/transcribe", data=data)
            assert response.status == 200
            payload = await response.json()
            assert payload.get("text") == "привет мир"
            assert payload.get("model") == "whisper-1"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_stt_transcribe_requires_openai_key(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ui_settings_path = tmp_path / "ui_settings.json"
    ui_settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            data = FormData()
            data.add_field(
                "audio",
                b"fake-audio",
                filename="recording.webm",
                content_type="audio/webm",
            )
            response = await client.post("/ui/api/stt/transcribe", data=data)
            assert response.status == 409
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "stt_api_key_missing"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_stt_transcribe_handles_unsupported_format(monkeypatch, tmp_path) -> None:
    ui_settings_path = tmp_path / "ui_settings.json"
    ui_settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-test-key")
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)
    monkeypatch.setattr(
        "server.http_api.requests.post",
        lambda *args, **kwargs: FakeSttResponse(
            400,
            {"error": {"message": "Unsupported file format"}},
        ),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            data = FormData()
            data.add_field(
                "audio",
                b"fake-audio",
                filename="recording.bin",
                content_type="application/octet-stream",
            )
            response = await client.post("/ui/api/stt/transcribe", data=data)
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "unsupported_audio_format"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_stt_transcribe_html_upstream_is_typed_speech_error(monkeypatch, tmp_path) -> None:
    ui_settings_path = tmp_path / "ui_settings.json"
    ui_settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-test-key")
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)
    monkeypatch.setattr(
        "server.http_api.requests.post",
        lambda *args, **kwargs: FakeSttResponse(
            200,
            body=b"<!DOCTYPE html><html><body>Sign in</body></html>",
            headers={"Content-Type": "text/html; charset=utf-8"},
        ),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            data = FormData()
            data.add_field(
                "audio",
                b"fake-audio",
                filename="recording.webm",
                content_type="audio/webm",
            )
            response = await client.post("/ui/api/stt/transcribe", data=data)
            assert response.status == 502
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "speech_upstream_html_response"
            assert "status=200" in str(error.get("message"))
            assert "content-type=text/html" in str(error.get("message"))
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_success(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )
    audio_dir = tmp_path / "sandbox" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "tts_test.mp3"
    audio_path.write_bytes(b"fake-mp3")
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", audio_dir.resolve())

    async def run() -> None:
        client = await _create_client(TtsAgent(audio_path=audio_path))
        try:
            await enable_manual_speech(client)
            response = await client.post(
                "/ui/api/tts/speak",
                json={"text": "Привет, мир", "voice_id": "nova"},
            )
            assert response.status == 200
            assert response.headers.get("Content-Type") == "audio/mp3"
            assert await response.read() == b"fake-mp3"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_returns_controlled_error_on_tool_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )

    async def run() -> None:
        client = await _create_client(
            TtsAgent(fail_message="OpenAI API key не задан для TTS (env OPENAI_API_KEY).")
        )
        try:
            await enable_manual_speech(client)
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет, мир"})
            assert response.status == 409
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "tts_unavailable"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_returns_409_when_service_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )

    async def run() -> None:
        client = await _create_client(TtsAgent(fail_message="OpenAI API key не задан"))
        try:
            await enable_manual_speech(client)
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет, мир"})
            assert response.status == 409
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "tts_unavailable"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_returns_502_on_upstream_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )

    async def run() -> None:
        client = await _create_client(TtsAgent(fail_message="Ошибка OpenAI TTS сервиса."))
        try:
            await enable_manual_speech(client)
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет, мир"})
            assert response.status == 502
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "tts_failed"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_works_without_approval_in_safe_mode(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )
    audio_dir = tmp_path / "sandbox" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "tts_test.mp3"
    audio_path.write_bytes(b"fake-mp3")
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", audio_dir.resolve())

    async def run() -> None:
        client = await _create_client(TtsAgent(audio_path=audio_path))
        try:
            await enable_manual_speech(client)
            # Пользовательский Listen не должен требовать approval даже в safe mode.
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет, мир"})
            assert response.status == 200
            assert await response.read() == b"fake-mp3"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_rejects_invalid_voice_type() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.post(
                "/ui/api/tts/speak",
                json={"text": "Привет, мир", "voice": 7},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_request_error"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_uses_api_key_from_env(monkeypatch, tmp_path) -> None:
    ui_settings_path = tmp_path / "ui_settings.json"
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-env-test-key")
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["grok-4x"], None)
        if provider == "openrouter"
        else (["local-default"], None),
    )

    async def run() -> None:
        agent = CaptureConfigAgent()
        client = await _create_client(agent)
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_payload = create_payload.get("session")
            assert isinstance(session_payload, dict)
            session_id = session_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id

            select_resp = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "openrouter", "model": "grok-4x"},
            )
            assert select_resp.status == 200

            send_resp = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "ping"},
            )
            assert send_resp.status == 200
            assert agent.last_provider == "openrouter"
            assert agent.last_model == "grok-4x"
            assert agent.last_api_key == "or-env-test-key"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chats_export_import_endpoints() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_payload = create_payload.get("session")
            assert isinstance(session_payload, dict)
            session_id = session_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)
            send_resp = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "export me"},
            )
            assert send_resp.status == 200

            export_resp = await client.get("/ui/api/settings/chats/export")
            assert export_resp.status == 200
            export_payload = await export_resp.json()
            exported_sessions = export_payload.get("sessions")
            assert isinstance(exported_sessions, list)
            assert len(exported_sessions) >= 1

            import_resp = await client.post(
                "/ui/api/settings/chats/import",
                json={
                    "mode": "replace",
                    "sessions": [
                        {
                            "session_id": "imported-session",
                            "created_at": "2026-01-01T00:00:00+00:00",
                            "updated_at": "2026-01-01T00:00:00+00:00",
                            "status": "ok",
                            "messages": [
                                {
                                    "message_id": "msg-user-import",
                                    "role": "user",
                                    "content": "hello import",
                                    "created_at": "2026-01-01T00:00:00+00:00",
                                    "trace_id": None,
                                    "parent_user_message_id": None,
                                },
                                {
                                    "message_id": "msg-assistant-import",
                                    "role": "assistant",
                                    "content": "import ok",
                                    "created_at": "2026-01-01T00:00:01+00:00",
                                    "trace_id": "trace-import",
                                    "parent_user_message_id": "msg-user-import",
                                },
                            ],
                            "decision": None,
                            "selected_model": {"provider": "local", "model": "local-default"},
                        },
                    ],
                },
            )
            assert import_resp.status == 200
            import_payload = await import_resp.json()
            assert import_payload.get("imported") == 1
            assert import_payload.get("mode") == "replace"

            imported_resp = await client.get("/ui/api/sessions/imported-session")
            assert imported_resp.status == 200
            imported_payload = await imported_resp.json()
            imported_session = imported_payload.get("session")
            assert isinstance(imported_session, dict)
            messages = imported_session.get("messages")
            assert isinstance(messages, list)
            assert len(messages) == 2
            first = messages[0]
            second = messages[1]
            assert isinstance(first, dict)
            assert isinstance(second, dict)
            assert first.get("content") == "hello import"
            assert second.get("content") == "import ok"
        finally:
            await client.close()

    asyncio.run(run())


class _TtsSpeakDummyBrain(Brain):
    def generate(self, messages: list[LLMMessage], config: ModelConfig | None = None) -> LLMResult:
        del messages, config
        return LLMResult(text="ok")


def test_ui_tts_speak_works_in_default_ask_mode(monkeypatch, tmp_path) -> None:
    """Codex P2, PR #162: /ui/api/tts/speak must work in a fresh session.

    The default runtime mode is ask and TTS is capability="exec", so the
    endpoint has to run the user-initiated speak action under an explicit
    act execution context instead of relying on the chat mode.
    """
    audio_dir = tmp_path / "sandbox" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "tts_test.mp3"
    audio_path.write_bytes(b"fake-mp3")
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", audio_dir.resolve())

    agent = Agent(
        brain=_TtsSpeakDummyBrain(),
        enable_tools={"tts": False, "safe_mode": True},
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )
    assert agent.runtime_mode == "ask"

    def _stub_tts(request: ToolRequest) -> ToolResult:
        del request
        return ToolResult.success(
            {
                "file_path": str(audio_path),
                "format": "mp3",
                "voice": "test-voice",
                "voice_id": "test-voice",
            }
        )

    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize",
        lambda request, agent, args: _stub_tts(ToolRequest(name="tts", args=args)),
    )

    async def run() -> None:
        client = await _create_client(agent)
        try:
            await enable_manual_speech(client)
            response = await client.post(
                "/ui/api/tts/speak",
                json={"text": "Привет, мир", "voice_id": "nova"},
            )
            assert response.status == 200
            assert response.headers.get("Content-Type") == "audio/mp3"
            assert await response.read() == b"fake-mp3"
        finally:
            await client.close()

    asyncio.run(run())
    # The speak action must not flip the chat default.
    assert agent.runtime_mode == "ask"


def test_ui_tts_speak_success_with_relative_tool_path(monkeypatch, tmp_path) -> None:
    """The stock TtsTool returns a relative file_path (SEC-04 rework 1).

    TtsTool writes to SANDBOX_AUDIO = Path("sandbox/audio") and returns
    ``sandbox/audio/tts_….mp3`` relative to the server working directory;
    mapping it against the absolute audio root without resolving first
    answered 502 after a successful generation. Red on pre-fix code:
    response.status == 502 instead of 200 with the audio bytes.
    """
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )
    audio_dir = tmp_path / "sandbox" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "tts_test.mp3"
    audio_path.write_bytes(b"fake-mp3")
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", audio_dir.resolve())
    monkeypatch.chdir(tmp_path)

    async def run() -> None:
        client = await _create_client(TtsAgent(audio_path=Path("sandbox/audio/tts_test.mp3")))
        try:
            await enable_manual_speech(client)
            response = await client.post(
                "/ui/api/tts/speak",
                json={"text": "Привет, мир", "voice_id": "nova"},
            )
            assert response.status == 200
            assert response.headers.get("Content-Type") == "audio/mp3"
            assert await response.read() == b"fake-mp3"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_readback_refuses_symlinked_audio_root(monkeypatch, tmp_path) -> None:
    """DOT P2 (#390): HTTP readback itself, not only path derivation.

    The audio root is a symlink into a foreign tree holding the named
    file. The fd-based opener must refuse it like a missing file
    instead of following the root into the foreign tree; there is no
    separate is_symlink() pathname check to race against the open.
    """
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )
    foreign_dir = tmp_path / "foreign" / "audio"
    foreign_dir.mkdir(parents=True)
    (foreign_dir / "tts_test.mp3").write_bytes(b"foreign-mp3")
    linked_root = tmp_path / "sandbox" / "audio"
    linked_root.parent.mkdir(parents=True)
    linked_root.symlink_to(foreign_dir, target_is_directory=True)
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", linked_root)

    async def run() -> None:
        client = await _create_client(TtsAgent(audio_path=linked_root / "tts_test.mp3"))
        try:
            await enable_manual_speech(client)
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет"})
            assert response.status == 502
            payload = await response.json()
            assert payload["error"]["code"] == "tts_failed"
            assert b"foreign-mp3" not in str(payload).encode()
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_readback_refuses_symlinked_file_and_oversize(monkeypatch, tmp_path) -> None:
    """Planted symlink name and over-cap bytes fail on the HTTP branch,
    preserving the previous 502/tts_failed error contract."""
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )
    audio_dir = tmp_path / "sandbox" / "audio"
    audio_dir.mkdir(parents=True)
    foreign = tmp_path / "foreign.mp3"
    foreign.write_bytes(b"foreign-mp3")
    (audio_dir / "tts_link.mp3").symlink_to(foreign)
    (audio_dir / "tts_big.mp3").write_bytes(b"12345678")
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", audio_dir.resolve())
    monkeypatch.setattr("server.http_api.MAX_TTS_AUDIO_BYTES", 4)

    async def run() -> None:
        for name in ("tts_link.mp3", "tts_big.mp3"):
            client = await _create_client(TtsAgent(audio_path=audio_dir / name))
            try:
                await enable_manual_speech(client)
                response = await client.post("/ui/api/tts/speak", json={"text": "Привет"})
                assert response.status == 502, name
                payload = await response.json()
                assert payload["error"]["code"] == "tts_failed", name
            finally:
                await client.close()

    asyncio.run(run())


def test_ui_tts_speak_readback_uses_agent_principal_root(monkeypatch, tmp_path) -> None:
    """A scoped Agent's file reads from its own audio root; a foreign
    principal's path with the same basename is not served."""
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )
    member_sandbox = tmp_path / "sandbox-principals" / "member-hash"
    member_audio = member_sandbox / "audio"
    member_audio.mkdir(parents=True)
    (member_audio / "tts_test.mp3").write_bytes(b"member-mp3")
    owner_audio = tmp_path / "sandbox" / "audio"
    owner_audio.mkdir(parents=True)
    (owner_audio / "tts_test.mp3").write_bytes(b"owner-mp3")
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", owner_audio.resolve())

    async def run() -> None:
        agent = TtsAgent(audio_path=member_audio / "tts_test.mp3")
        agent.fallback_sandbox_root = member_sandbox  # type: ignore[attr-defined]
        client = await _create_client(agent)
        try:
            await enable_manual_speech(client)
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет"})
            assert response.status == 200
            assert await response.read() == b"member-mp3"
        finally:
            await client.close()

        foreign_agent = TtsAgent(audio_path=owner_audio / "tts_test.mp3")
        foreign_agent.fallback_sandbox_root = member_sandbox  # type: ignore[attr-defined]
        client = await _create_client(foreign_agent)
        try:
            await enable_manual_speech(client)
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет"})
            assert response.status == 502
            payload = await response.json()
            assert payload["error"]["code"] == "tts_failed"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_readback_symlink_loop_is_502_not_500(monkeypatch, tmp_path) -> None:
    """Gemini finding (#390): Path.resolve() on a symlink loop raises
    RuntimeError/OSError; the readback must answer its controlled
    502 tts_failed, not an unhandled 500."""
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )
    audio_dir = tmp_path / "sandbox" / "audio"
    audio_dir.mkdir(parents=True)
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", audio_dir.resolve())

    async def run() -> None:
        client = await _create_client(TtsAgent(audio_path=loop / "tts_test.mp3"))
        try:
            await enable_manual_speech(client)
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет"})
            assert response.status == 502
            payload = await response.json()
            assert payload["error"]["code"] == "tts_failed"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_tts_speak_readback_system_error_is_502(monkeypatch, tmp_path) -> None:
    """EMFILE/EIO propagated by the fd opener is a controlled 502
    tts_failed on the HTTP branch, not a 500 and not "not found"."""
    monkeypatch.setattr(
        "server.http.handlers.settings._manual_tts_synthesize", fake_manual_speech_service
    )
    import errno

    audio_dir = tmp_path / "sandbox" / "audio"
    audio_dir.mkdir(parents=True)
    (audio_dir / "tts_test.mp3").write_bytes(b"fake-mp3")
    monkeypatch.setattr("server.http.handlers.settings._SANDBOX_AUDIO_ROOT", audio_dir.resolve())

    def emfile(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        del args, kwargs
        raise OSError(errno.EMFILE, "too many open files")

    monkeypatch.setattr("server.http.handlers.settings.read_audio_bytes", emfile)

    async def run() -> None:
        client = await _create_client(TtsAgent(audio_path=audio_dir / "tts_test.mp3"))
        try:
            await enable_manual_speech(client)
            response = await client.post("/ui/api/tts/speak", json={"text": "Привет"})
            assert response.status == 502
            payload = await response.json()
            assert payload["error"]["code"] == "tts_failed"
        finally:
            await client.close()

    asyncio.run(run())
