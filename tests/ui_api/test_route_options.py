from __future__ import annotations

import asyncio
import sqlite3

from llm.types import ModelConfig
from server.http.handlers.project import _workspace_inception_runtime_config
from server.http.handlers.ui_chat import _inception_runtime_config_for_lane
from server.ui_session_storage import PersistedSession, SQLiteUISessionStorage

# ruff: noqa: F403,F405
from .fakes import *

OPTIONS = {"reasoning_effort": "high", "thinking_enabled": True, "reasoning_summary": False}


def _catalog(monkeypatch):
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (
            ["mercury-2"] if provider == "inception" else ["deepseek-chat"],
            None,
        ),
    )


async def _session_id(client) -> str:
    response = await client.post("/ui/api/sessions")
    assert response.status == 200
    payload = await response.json()
    return payload["session"]["session_id"]


def test_deepseek_flash_options_persist_and_apply_to_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["deepseek-flash"], None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id = await _session_id(client)
            headers = {"X-Slavik-Session": session_id}
            options = {
                "reasoning_effort": "max",
                "thinking_enabled": True,
                "reasoning_summary": None,
            }
            response = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "deepseek", "model": "deepseek-flash", "options": options},
            )
            assert response.status == 200, await response.text()
            payload = await response.json()
            assert payload["route_options"] == options
            assert payload["route"]["effective"]["reasoning_effort"] == "max"
            assert payload["route"]["effective"]["thinking_enabled"] is True
            assert payload["route"]["capabilities"]["effort_levels"] == [
                "low",
                "medium",
                "high",
                "max",
            ]
            resolved = await client.server.app["runtime_model_resolver"].resolve_main(session_id)
            assert resolved.reasoning_effort == "max"
            assert resolved.thinking_enabled is True
            got = await client.get(f"/ui/api/sessions/{session_id}/route-options")
            assert (await got.json())["requested"] == options
        finally:
            await client.close()

    asyncio.run(run())


def test_matching_route_preserves_configured_budget_on_selection_and_send(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["same", "other"], None),
    )
    configured = ModelConfig(
        provider="local",
        model="same",
        base_url="http://127.0.0.1:8080/v1/chat/completions",
        api_key="fixture-only-key",
        system_prompt="fixture system",
        input_budget_chars=16000,
        context_limit_tokens=32000,
        context_limit_source="route_configuration",
        max_tokens=1000,
        temperature=0.2,
    )

    class RecordingAgent(DummyAgent):
        def reconfigure_models(self, main_config, *args, **kwargs):
            self.main_config = main_config

    async def run() -> None:
        agent = RecordingAgent()
        client = await _create_client(agent)
        try:
            app = client.server.app
            await app["runtime_model_state"].set_global_main(configured)
            session_id = await _session_id(client)
            headers = {"X-Slavik-Session": session_id}
            # Explicit same identity select must change only session options.
            selected = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "local", "model": "same", "options": {"thinking_enabled": True}},
            )
            assert selected.status == 200
            assert "fixture-only-key" not in await selected.text()
            effective = await app["runtime_model_resolver"].resolve_main(session_id)
            assert effective.input_budget_chars == 16000
            assert effective.max_tokens == 1000
            assert effective.thinking_enabled is True
            response = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": "fixture"}
            )
            assert response.status == 200, await response.text()
            assert agent.main_config == effective
            # Reconstructed route after override dropped retains exact configured identity.
            await app["runtime_model_state"].clear_session_override(session_id)
            assert await app["runtime_model_resolver"].resolve_main(session_id) == effective
            # A different model on the same provider must not inherit config/key/budget.
            changed = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "local", "model": "other", "options": None},
            )
            assert changed.status == 200
            actual = await app["runtime_model_resolver"].resolve_main(session_id)
            assert actual.model == "other"
            assert actual.api_key is None and actual.base_url is None
            assert actual.input_budget_chars is None and actual.max_tokens is None
            assert actual.system_prompt is None
            # Next send must not rehydrate any of the default's fields.
            response = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": "fixture other"}
            )
            assert response.status == 200, await response.text()
            assert agent.main_config == actual
        finally:
            await client.close()

    asyncio.run(run())


def test_route_options_persist_and_apply_to_runtime(monkeypatch) -> None:
    _catalog(monkeypatch)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id = await _session_id(client)
            headers = {"X-Slavik-Session": session_id}
            response = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "inception", "model": "mercury-2", "options": OPTIONS},
            )
            assert response.status == 200, await response.text()
            payload = await response.json()
            assert payload["route_options"] == OPTIONS
            assert payload["route"]["matches_request"] is True
            assert payload["route"]["effective"]["reasoning_effort"] == "high"
            assert payload["route"]["capabilities"]["thinking"] == "prompt_injected"
            assert payload["route"]["usage"]["quota"] == "unknown"
            assert payload["route"]["usage"]["usage"] is None

            app = client.server.app
            resolved = await app["runtime_model_resolver"].resolve_main(session_id)
            assert resolved.reasoning_effort == "high"
            assert resolved.thinking_enabled is True
            assert resolved.reasoning_summary is False

            got = await client.get(f"/ui/api/sessions/{session_id}/route-options")
            assert got.status == 200
            body = await got.json()
            assert body["requested"] == OPTIONS
            assert body["discrepancies"] == []

            session = await client.get(f"/ui/api/sessions/{session_id}", headers=headers)
            assert (await session.json())["session"]["route_options"] == OPTIONS
        finally:
            await client.close()

    asyncio.run(run())


def test_model_switch_without_options_preserves_and_recalculates(monkeypatch) -> None:
    _catalog(monkeypatch)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id = await _session_id(client)
            headers = {"X-Slavik-Session": session_id}
            await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "inception", "model": "mercury-2", "options": OPTIONS},
            )
            # Switch model without options: preserved, discrepancies
            # recalculated for deepseek (effort/summary not sent).
            response = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "deepseek", "model": "deepseek-chat"},
            )
            assert response.status == 200
            payload = await response.json()
            assert payload["route_options"] == OPTIONS
            assert payload["route"]["matches_request"] is False
            assert set(payload["route"]["discrepancies"]) == {
                "effort_requested_but_not_sent",
                "summary_requested_but_not_sent",
            }
            assert payload["route"]["capabilities"]["thinking"] == "sent"
            # Explicit null resets to inherit.
            response = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "deepseek", "model": "deepseek-chat", "options": None},
            )
            assert response.status == 200
            assert (await response.json())["route_options"] is None
            got = await client.get(f"/ui/api/sessions/{session_id}/route-options")
            assert (await got.json())["requested"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_invalid_route_options_typed_400(monkeypatch) -> None:
    _catalog(monkeypatch)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id = await _session_id(client)
            headers = {"X-Slavik-Session": session_id}
            for options in (
                {"reasoning_effort": "turbo"},
                {"thinking_enabled": "yes"},
                {"reasoning_summary": 1},
                {"unknown_field": True},
                "high",
                42,
            ):
                response = await client.post(
                    "/ui/api/session-model",
                    headers=headers,
                    json={"provider": "inception", "model": "mercury-2", "options": options},
                )
                assert response.status == 400, options
                error = (await response.json())["error"]
                assert error["code"] == "invalid_route_options"
            # Nothing was stored by the refused writes.
            got = await client.get(f"/ui/api/sessions/{session_id}/route-options")
            assert (await got.json())["requested"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_route_options_foreign_session_is_404(monkeypatch) -> None:
    _catalog(monkeypatch)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            app = client.server.app
            foreign = await app["ui_hub"].create_session("email:someone-else@test.invalid")
            response = await client.get(f"/ui/api/sessions/{foreign}/route-options")
            assert response.status == 404
            missing = await client.get("/ui/api/sessions/nope-missing/route-options")
            assert missing.status == 404
        finally:
            await client.close()

    asyncio.run(run())


def test_inception_lane_explicit_options_win_over_hardcode() -> None:
    explicit = ModelConfig(
        provider="inception",
        model="mercury-2",
        reasoning_effort="high",
        reasoning_summary=False,
    )
    lane = _inception_runtime_config_for_lane(explicit, "chat")
    assert lane.reasoning_effort == "high"
    assert lane.reasoning_summary is False
    workspace = _workspace_inception_runtime_config(explicit)
    assert workspace.reasoning_effort == "high"
    assert workspace.reasoning_summary is False
    # Without explicit options the previous hardcode stands.
    plain = ModelConfig(provider="inception", model="mercury-2")
    lane = _inception_runtime_config_for_lane(plain, "chat")
    assert lane.reasoning_effort == "instant"
    assert lane.reasoning_summary is True


def test_route_options_sqlite_round_trip_and_v3_migration(tmp_path) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)
    store.save_session(
        PersistedSession(
            session_id="s1",
            created_at="2026-12-25T00:00:00",
            updated_at="2026-12-25T00:00:00",
            status="ok",
            decision=None,
            messages=[],
            model_provider="inception",
            model_id="mercury-2",
            route_options=dict(OPTIONS),
            security_revision="a" * 32,
        )
    )
    loaded = SQLiteUISessionStorage(path).load_sessions()
    assert loaded[0].route_options == OPTIONS
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 6
        # Rewind to a v3-shaped database: no options column, stamp 3.
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN route_options_json")
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN lineage_id")
        conn.execute("ALTER TABLE ui_sessions DROP COLUMN connected_pin_json")
        conn.execute("PRAGMA user_version = 3")
        conn.commit()
    upgraded = SQLiteUISessionStorage(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 6
    # Pre-v4 rows load with no options invented.
    assert upgraded.load_sessions()[0].route_options is None


def test_route_options_export_import_round_trip(monkeypatch) -> None:
    _catalog(monkeypatch)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id = await _session_id(client)
            headers = {"X-Slavik-Session": session_id}
            await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "inception", "model": "mercury-2", "options": OPTIONS},
            )
            exported = await client.get("/ui/api/settings/chats/export")
            assert exported.status == 200
            payload = await exported.json()
            sessions = payload["sessions"]
            assert sessions[0]["route_options"] == OPTIONS
            imported = await client.post(
                "/ui/api/settings/chats/import",
                json={"sessions": sessions, "mode": "replace"},
            )
            assert imported.status == 200, await imported.text()
            got = await client.get(f"/ui/api/sessions/{session_id}/route-options")
            assert got.status == 200
            assert (await got.json())["requested"] == OPTIONS
            # Malformed imported options are dropped and reported.
            sessions[0]["route_options"] = {"reasoning_effort": "turbo"}
            imported = await client.post(
                "/ui/api/settings/chats/import",
                json={"sessions": sessions, "mode": "replace"},
            )
            assert imported.status == 200
            assert (await imported.json())["sanitized"].get("route_options_dropped") == 1
            got = await client.get(f"/ui/api/sessions/{session_id}/route-options")
            assert (await got.json())["requested"] is None
        finally:
            await client.close()

    asyncio.run(run())
