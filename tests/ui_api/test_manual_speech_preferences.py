"""Manual speech is an explicit owner preference, not a model permission."""

from __future__ import annotations

import asyncio

from shared.models import ToolResult

from .fakes import DummyAgent, _create_client


def test_manual_tts_requires_saved_preference_and_never_calls_agent(monkeypatch, tmp_path):
    from server.http.handlers import settings

    audio = tmp_path / "audio"
    audio.mkdir()
    path = audio / "speech.mp3"
    path.write_bytes(b"synthetic fixture")
    monkeypatch.setattr(settings, "_SANDBOX_AUDIO_ROOT", audio)
    calls = []

    def stub(request, agent, args):
        calls.append(args)
        return ToolResult.success({"file_path": str(path), "format": "mp3"})

    monkeypatch.setattr(settings, "_manual_tts_synthesize", stub, raising=False)
    agent = DummyAgent()

    def no_agent(*args, **kwargs):
        raise AssertionError("manual speech must not call model tool")

    monkeypatch.setattr(agent, "call_tool", no_agent)

    async def run():
        client = await _create_client(agent)
        try:

            async def speak(session_id=None):
                headers = {"X-Slavik-Session": session_id} if session_id else None
                return await client.post(
                    "/ui/api/tts/speak", headers=headers, json={"text": "fixture"}
                )

            async def preference(enabled):
                snapshot = (await (await client.get("/ui/api/settings")).json())["settings"]
                return await client.post(
                    "/ui/api/settings",
                    headers={"If-Match": snapshot["preferences_etag"]},
                    json={"manual_speech": {"listen_enabled": enabled}},
                )

            response = await speak()
            assert response.status == 409
            assert (await response.json())["error"]["code"] == "speech_disabled"
            assert not calls
            assert (await preference(True)).status == 200
            response = await speak()
            assert response.status == 200
            assert await response.read() == b"synthetic fixture"
            assert calls == [{"text": "fixture"}]
            created = await client.post("/ui/api/sessions")
            second = (await created.json())["session"]["session_id"]
            assert (await speak(second)).status == 200
            assert calls == [{"text": "fixture"}, {"text": "fixture"}]
            assert (await preference(False)).status == 200
            assert (await speak()).status == 409
            assert (await speak(second)).status == 409
            assert len(calls) == 2
        finally:
            await client.close()

    asyncio.run(run())


def test_manual_tts_uses_configured_provider_through_bounded_key_resolver(monkeypatch, tmp_path):
    from server.http.handlers import settings
    from tools.http_client import HttpClient, HttpResult

    root = tmp_path / "audio"
    root.mkdir()
    monkeypatch.setattr(settings, "_SANDBOX_AUDIO_ROOT", root)
    keys = []
    sends = []

    def fake_key(provider, *, access, purpose):
        access.require(provider, purpose)
        keys.append((provider, purpose))
        return "fixture-key"

    def fake_post(self, endpoint, **kwargs):
        sends.append((endpoint, kwargs))
        return HttpResult(
            ok=True,
            data=b"synthetic audio",
            status_code=200,
            headers={"Content-Type": "audio/mpeg"},
        )

    monkeypatch.setattr(settings.api, "_resolve_provider_api_key", fake_key)
    monkeypatch.setattr(HttpClient, "post_bytes", fake_post)

    async def run():
        from .fakes import enable_manual_speech

        client = await _create_client(DummyAgent())
        try:
            await enable_manual_speech(client)
            result = await client.post("/ui/api/tts/speak", json={"text": "fixture"})
            assert result.status == 200, await result.text()
            assert keys == [("openai", "tts")]
            assert len(sends) == 1
            endpoint, kwargs = sends[0]
            assert endpoint == "https://api.openai.com/v1/audio/speech"
            assert kwargs["headers"]["Authorization"] == "Bearer fixture-key"
            assert kwargs["json"]["input"] == "fixture"
        finally:
            await client.close()

    asyncio.run(run())
