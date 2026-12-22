"""Incarnation-bound model qualification handlers (Interaction identity).

Capabilities/qualify verified session ownership, then awaited
(config resolve, request body, agent creation, the inert protocol
probe) before acting by session id. A successor incarnation
installed in that window received the stale operation: its model
config answered capabilities, and a stale qualify ran the provider
probe for the successor config and installed the qualification on
the shared scope agent. Bound to the verified incarnation now:
own successor 409 session_replaced, foreign/absent 404
session_not_found, refusal runs no probe and sets no qualification.
"""

from __future__ import annotations

import asyncio
from typing import Any

from server.agent_provider import AgentScope
from server.http.handlers import qualification as qual
from server.ui_session_storage import PersistedSession
from tests.ui_api.test_model_qualification import client_and_session, setup

OWNER = {"Cf-Access-Jwt-Assertion": "owner"}


async def _install_successor(app: Any, session: str, principal: str, kind: str) -> None:
    hub = app["ui_hub"]
    if kind == "own":
        await hub.import_sessions(
            [
                PersistedSession(
                    session_id=session,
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
        assert await hub.delete_session(session) is True
        await hub.get_or_create_session(session, "email:member@test.invalid")
    else:
        assert kind == "absent"
        assert await hub.delete_session(session) is True


def _assert_refusal(status: int, text: str, kind: str) -> None:
    if kind == "own":
        assert status == 409, text
        assert "session_replaced" in text
    else:
        assert status == 404, text
        assert "session_not_found" in text
    assert "supported" not in text


def test_capabilities_refuses_successors_in_config_window(monkeypatch, tmp_path):
    config, calls = setup(monkeypatch, tmp_path)

    async def run():
        for kind in ("own", "foreign", "absent"):
            client, app, session, principal = await client_and_session(config)
            original = qual._resolve_runtime_main_for_session

            async def resolve_then_successor(
                request, session_id, _k=kind, _a=app, _s=session, _p=principal
            ):
                await _install_successor(_a, _s, _p, _k)
                return config

            monkeypatch.setattr(qual, "_resolve_runtime_main_for_session", resolve_then_successor)
            try:
                resp = await client.get(
                    f"/ui/api/sessions/{session}/model/capabilities", headers=OWNER
                )
                _assert_refusal(resp.status, await resp.text(), kind)
            finally:
                monkeypatch.setattr(qual, "_resolve_runtime_main_for_session", original)
                await client.close()
        assert not calls

    asyncio.run(run())


def test_qualify_refuses_successors_in_body_window(monkeypatch, tmp_path):
    config, calls = setup(monkeypatch, tmp_path)

    async def run():
        for kind in ("own", "foreign", "absent"):
            client, app, session, principal = await client_and_session(config)
            original = qual.read_json_object

            async def body_then_successor(request, _k=kind, _a=app, _s=session, _p=principal):
                await _install_successor(_a, _s, _p, _k)
                return {"confirm": True}

            monkeypatch.setattr(qual, "read_json_object", body_then_successor)
            try:
                resp = await client.post(
                    f"/ui/api/sessions/{session}/model/qualify",
                    json={"confirm": True},
                    headers=OWNER,
                )
                _assert_refusal(resp.status, await resp.text(), kind)
                agent = await app["agent_provider"].get_existing_for_current_task(
                    AgentScope(principal, session)
                )
                assert agent is None or not agent.brain.native_tool_capability().allowed
            finally:
                monkeypatch.setattr(qual, "read_json_object", original)
                await client.close()
        assert not calls

    asyncio.run(run())


def test_qualify_refuses_successor_in_final_window(monkeypatch, tmp_path):
    """Successor after the probe, before qualification is installed:
    identical model copy must not let the stale result land."""
    config, calls = setup(monkeypatch, tmp_path)

    async def run():
        for kind in ("own", "foreign", "absent"):
            client, app, session, principal = await client_and_session(config)
            original = qual._resolve_runtime_main_for_session
            seen = {"n": 0}

            async def resolve_counting(
                request,
                session_id,
                _k=kind,
                _a=app,
                _s=session,
                _p=principal,
                _seen=seen,
                _orig=original,
            ):
                _seen["n"] += 1
                result = await _orig(request, session_id)
                if _seen["n"] == 3:
                    await _install_successor(_a, _s, _p, _k)
                return result

            monkeypatch.setattr(qual, "_resolve_runtime_main_for_session", resolve_counting)
            try:
                resp = await client.post(
                    f"/ui/api/sessions/{session}/model/qualify",
                    json={"confirm": True},
                    headers=OWNER,
                )
                _assert_refusal(resp.status, await resp.text(), kind)
                agent = await app["agent_provider"].get_existing_for_current_task(
                    AgentScope(principal, session)
                )
                assert agent is None or not agent.brain.native_tool_capability().allowed
            finally:
                monkeypatch.setattr(qual, "_resolve_runtime_main_for_session", original)
                await client.close()

    asyncio.run(run())


def test_qualify_current_incarnation_still_works(monkeypatch, tmp_path):
    config, calls = setup(monkeypatch, tmp_path)

    async def run():
        client, app, session, principal = await client_and_session(config)
        try:
            resp = await client.post(
                f"/ui/api/sessions/{session}/model/qualify",
                json={"confirm": True},
                headers=OWNER,
            )
            assert resp.status == 200, await resp.text()
            assert (await resp.json())["state"] == "supported"
            assert len(calls) == 4
        finally:
            await client.close()

    asyncio.run(run())
