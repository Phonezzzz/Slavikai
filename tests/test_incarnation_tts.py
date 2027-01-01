"""Incarnation-bound UI TTS speak (Interaction identity).

The TTS handler resolved the session for the caller principal,
then resolved the scope agent, read the session's approved
categories, installed them as the agent session context and ran
the ``tts`` tool -- all by session id alone. A successor
incarnation installed between resolve and the tool call received
the stale operation: an own successor's approvals/model answered
the stale request and the tool executed for the replaced
session, a foreign principal's successor (or a deleted session)
still got the provider spend and the session-context mutation
for a session id the caller no longer owns. Bound to the
incarnation resolve verified now: own successor 409
session_replaced, foreign/absent 404 session_not_found, refusal
runs no tool, installs no session context and does not recreate
an absent session. The tool call itself is synchronous, so the
recheck immediately before it shares the event-loop section with
the context install and the effect; a successor after the
committed effect is reported as the committed audio (the
caller's own text, no successor data) instead of inviting a
duplicate provider spend.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.app import create_app
from server.http.handlers import settings as settings_handlers
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from tests.ui_api.fakes import (
    TEST_API_TOKEN,
    TEST_AUTH_HEADERS,
    TtsAgent,
    enable_manual_speech,
    fake_manual_speech_service,
)


async def _client_and_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TestClient, Any, UIHub, TtsAgent, str, str]:
    audio_dir = tmp_path / "sandbox" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "tts_test.mp3"
    audio_path.write_bytes(b"fake-mp3")
    monkeypatch.setattr(settings_handlers, "_SANDBOX_AUDIO_ROOT", audio_dir.resolve())
    monkeypatch.setattr(settings_handlers, "_manual_tts_synthesize", fake_manual_speech_service)
    agent = TtsAgent(audio_path=audio_path)
    app = create_app(
        agent=agent,
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=False,
    )
    hub = UIHub()
    app["ui_hub"] = hub
    client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
    await client.start_server()
    await enable_manual_speech(client)
    status = await client.get("/ui/api/status")
    session_id = (await status.json())["session_id"]
    principal = await hub.get_session_principal_id(session_id)
    assert principal is not None
    return client, app, hub, agent, session_id, principal


async def _install_successor(hub: UIHub, session_id: str, principal: str, kind: str) -> None:
    if kind == "own":
        await hub.import_sessions(
            [
                PersistedSession(
                    session_id=session_id,
                    created_at="2026-12-22T00:00:00+00:00",
                    updated_at="2026-12-22T00:00:00+00:00",
                    status="ok",
                    decision=None,
                    messages=[],
                )
            ],
            principal_id=principal,
            mode="merge",
        )
    elif kind == "foreign":
        assert await hub.delete_session(session_id) is True
        await hub.get_or_create_session(session_id, "email:member@test.invalid")
    else:
        assert kind == "absent"
        assert await hub.delete_session(session_id) is True


def _assert_refusal(kind: str, status: int, text: str) -> None:
    if kind == "own":
        assert status == 409, text
        assert "session_replaced" in text
    else:
        assert status == 404, text
        assert "session_not_found" in text


@pytest.mark.parametrize("window", ["agent", "final_check"])
@pytest.mark.parametrize("kind", ["own", "foreign", "absent"])
def test_tts_speak_refuses_successors_before_tool(
    window: str,
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        client, app, hub, agent, session_id, principal = await _client_and_session(
            tmp_path, monkeypatch
        )
        context_before = (agent._session_id, set(agent._approved_categories))
        if window == "agent":
            original_resolve = settings_handlers._resolve_agent

            async def resolve_then_successor(request: Any, sid: str) -> Any:
                await _install_successor(hub, session_id, principal, kind)
                return await original_resolve(request, sid)

            monkeypatch.setattr(settings_handlers, "_resolve_agent", resolve_then_successor)
        else:
            original_refusal = settings_handlers._tts_incarnation_refusal
            checks = 0

            async def refusal_with_successor(*args: Any) -> Any:
                nonlocal checks
                checks += 1
                if checks == 2:
                    await _install_successor(hub, session_id, principal, kind)
                return await original_refusal(*args)

            monkeypatch.setattr(
                settings_handlers, "_tts_incarnation_refusal", refusal_with_successor
            )
        try:
            resp = await client.post(
                "/ui/api/tts/speak",
                headers={"X-Slavik-Session": session_id},
                json={"text": "hello successor"},
            )
            text = await resp.text()
            _assert_refusal(kind, resp.status, text)
            # Refusal precedes the effect: no provider spend, no
            # session-context install on the scope agent.
            assert agent.last_tts_args is None
            assert (agent._session_id, set(agent._approved_categories)) == context_before
            state = hub._sessions.get(session_id)
            if kind == "absent":
                assert state is None
            else:
                assert state is not None
                if kind == "foreign":
                    assert state.principal_id == "email:member@test.invalid"
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["foreign", "absent"])
def test_tts_speak_refuses_successor_in_capture_window(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        client, _app, hub, agent, session_id, principal = await _client_and_session(
            tmp_path, monkeypatch
        )
        original_capture = hub.capture_owned_session_incarnation

        async def capture_then_successor(sid: str, principal_id: str) -> Any:
            await _install_successor(hub, session_id, principal, kind)
            return await original_capture(sid, principal_id)

        hub.capture_owned_session_incarnation = capture_then_successor  # type: ignore[method-assign]
        try:
            resp = await client.post(
                "/ui/api/tts/speak",
                headers={"X-Slavik-Session": session_id},
                json={"text": "hello successor"},
            )
            text = await resp.text()
            _assert_refusal(kind, resp.status, text)
            assert agent.last_tts_args is None
            if kind == "absent":
                assert session_id not in hub._sessions
        finally:
            await client.close()

    asyncio.run(run())


def test_tts_speak_current_incarnation_still_speaks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        client, _app, _hub, agent, session_id, _principal = await _client_and_session(
            tmp_path, monkeypatch
        )
        try:
            resp = await client.post(
                "/ui/api/tts/speak",
                headers={"X-Slavik-Session": session_id},
                json={"text": "hello current"},
            )
            assert resp.status == 200
            assert await resp.read() == b"fake-mp3"
            assert agent.last_tts_args is not None
            assert agent.last_tts_args["text"] == "hello current"
            assert agent._session_id is None
        finally:
            await client.close()

    asyncio.run(run())
