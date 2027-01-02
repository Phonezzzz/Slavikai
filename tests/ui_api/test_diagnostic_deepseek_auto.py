from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.agent import Agent
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess
from llm.deepseek_brain import DeepSeekBrain
from llm.diagnostic_deepseek_auto import SyntheticDeepSeekAutoGate, SyntheticReply
from llm.official_deepseek_auto_http import (
    BoundDiagnosticCredential,
    OfficialDeepSeekAutoGate,
    VerifiedDiagnosticAuthorization,
)
from llm.types import LLMResult, LLMUsage
from server.agent_provider import ScopedAgentProvider
from server.http.common.auth import _principal_id_from_token
from server.http.common.idempotency import durable_ui_request_key
from server.http_api import create_app
from server.ui_session_storage import SQLiteUISessionStorage
from shared.task_run import RunScope, RunState
from tests.test_diagnostic_deepseek_auto import CONFIG, reply

from .fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS


@pytest.mark.parametrize(
    "scenario",
    [
        "success",
        "unknown",
        "legacy",
        "official",
        "no_agent",
        "explicit_unavailable",
        "explicit_malformed",
    ],
)
def test_http_auto_diagnostic_uses_actual_loop_and_durable_requests(
    tmp_path, monkeypatch, scenario
):
    unknown = scenario == "unknown"
    legacy = scenario == "legacy"
    monkeypatch.chdir(tmp_path)
    ambient_reads = []

    def ambient(*args, **kwargs):
        ambient_reads.append(True)
        if not legacy:
            raise AssertionError("diagnostic resolved an ambient credential")
        return None

    for location in (
        "server.http.common.runtime_contract._resolve_provider_api_key",
        "server.http.handlers.ui_chat._resolve_provider_api_key",
        "server.http.common.ui_settings._resolve_provider_api_key",
        "server.http_api._resolve_provider_api_key",
    ):
        monkeypatch.setattr(location, ambient)

    # Construction is itself forbidden for the diagnostic, independently
    # of whether the resulting ordinary handle would later be invoked.
    from server.http.common import runtime_contract
    from server.http.handlers import ui_chat

    handle_calls = []
    for owner in (runtime_contract, ui_chat):
        original_handle = owner._provider_key_handle

        def guarded_handle(*args, original=original_handle, **kwargs):
            handle_calls.append(True)
            if not legacy:
                raise AssertionError("diagnostic constructed an ambient credential handle")
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, "_provider_key_handle", guarded_handle)

    legacy_calls = []

    def no_legacy(*a, **k):
        if legacy:
            legacy_calls.append(True)
            return LLMResult(text="LEGACY_FIXTURE", usage=LLMUsage(10, 2, 12))
        raise AssertionError("legacy transport unavailable in synthetic diagnostic")

    monkeypatch.setattr(DeepSeekBrain, "generate", no_legacy)
    monkeypatch.setattr(DeepSeekBrain, "generate_stream_events", no_legacy)
    principal = _principal_id_from_token(TEST_API_TOKEN)
    managed = ManagedWorkspace.create(tmp_path, principal_id=principal)
    root = managed.root
    (root / "note.txt").write_text("synthetic-content", encoding="utf-8")
    agent = Agent(
        brain=DeepSeekBrain(api_key_provider=lambda: None),
        main_config=CONFIG,
        user_id=principal,
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
        enable_tools={"safe_mode": True},
    )

    async def run():
        app = create_app(
            agent=agent,
            max_request_bytes=1_000_000,
            ui_storage=SQLiteUISessionStorage(tmp_path / "ui.db"),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
            ),
        )
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session, "Idempotency-Key": "diag-one"}
            agent._workspace_access = WorkspaceAccess(managed, principal, session)
            await app["runtime_model_state"].set_global_main(CONFIG)
            await app["ui_hub"].set_session_model(session, "deepseek", "deepseek-flash")
            await app["ui_hub"].set_workspace_root(session, str(root))
            response = await client.post("/ui/api/mode", headers=headers, json={"mode": "auto"})
            assert response.status == 200
            scope = RunScope(principal, session)
            bodies = []

            def transport(body, **kwargs):
                data = json.loads(body)
                bodies.append(data)
                assert {item["function"]["name"] for item in data.get("tools", [])} <= {
                    "workspace_list",
                    "workspace_read",
                    "workspace_search",
                }
                if len(bodies) == 1:
                    if unknown:
                        return SyntheticReply(503, b"{}")
                    return reply(
                        text=None,
                        call={
                            "id": "read-1",
                            "type": "function",
                            "function": {
                                "name": "workspace_read",
                                "arguments": '{"path":"note.txt"}',
                            },
                        },
                    )
                assert data["messages"][-1]["role"] == "tool"
                assert "synthetic-content" in data["messages"][-1]["content"]
                return reply(text="DIAGNOSTIC_FINISHED", identity="synthetic-2")

            incarnation = await app["ui_hub"].capture_owned_session_incarnation(session, principal)
            gate = SyntheticDeepSeekAutoGate(
                scope=scope,
                session_incarnation=incarnation,
                config=CONFIG,
                workspace_root=root,
                transport=transport,
            )
            if scenario == "official":

                async def official_sender(body, **kwargs):
                    assert kwargs["api_key"] == "fixture-only-bearer"
                    return transport(body, **kwargs)

                def credential():
                    current = app["task_run_store"].find_by_request(
                        scope, durable_ui_request_key("ui.chat.send", session, "diag-one")
                    )
                    assert current is not None
                    assert (
                        app["task_run_store"].run_provider_budget_status(
                            scope, current.task_run_id
                        )["pending_attempts"]
                        == 1
                    )
                    return BoundDiagnosticCredential(
                        scope, "deepseek", "c" * 64, "fixture-only-bearer"
                    )

                grant = VerifiedDiagnosticAuthorization(
                    grant_id=str(uuid4()),
                    scope=scope,
                    session_incarnation=incarnation,
                    workspace_root=root,
                    config=CONFIG,
                    capability_evidence_digest="a" * 64,
                    funding_evidence_digest="b" * 64,
                    credential_binding_digest="c" * 64,
                    catalog_max_output=393216,
                    expires_at=datetime.now(UTC) + timedelta(seconds=60),
                    current=lambda: True,
                    credential=credential,
                )
                gate = OfficialDeepSeekAutoGate(grant, sender=official_sender)
            if not legacy:
                app["diagnostic_deepseek_auto_gate"] = gate
            if scenario in {"explicit_unavailable", "explicit_malformed"}:
                # Explicit user intent must not silently activate the old
                # injected gate or the ordinary, unbounded paid route.
                response = await client.post(
                    "/ui/api/chat/send",
                    headers=headers,
                    json={
                        "content": "Read note.txt and report its content.",
                        "bounded_deepseek_read": (
                            True if scenario == "explicit_unavailable" else "true"
                        ),
                    },
                )
                payload = await response.json()
                assert response.status == (409 if scenario == "explicit_unavailable" else 400), (
                    payload
                )
                assert payload["error"]["code"] == (
                    "diagnostic_route_unavailable"
                    if scenario == "explicit_unavailable"
                    else "invalid_request_error"
                )
                assert not bodies and not ambient_reads and not handle_calls
                assert (
                    app["task_run_store"].find_by_request(
                        scope, durable_ui_request_key("ui.chat.send", session, "diag-one")
                    )
                    is None
                )
                return
            if scenario == "no_agent":

                def forbidden_factory(*args, **kwargs):
                    pytest.fail("diagnostic reached generic Agent creation")

                original_provider = app["agent_provider"]
                app["agent_provider"] = ScopedAgentProvider(factory=forbidden_factory)
                try:
                    refused = await client.post(
                        "/ui/api/chat/send",
                        headers=headers,
                        json={"content": "Read note.txt and report its content."},
                    )
                    assert refused.status == 409
                    assert (await refused.json())["error"]["code"] == "diagnostic_route_unavailable"
                    assert not ambient_reads and not handle_calls and not bodies
                    assert (
                        app["task_run_store"].find_by_request(
                            scope, durable_ui_request_key("ui.chat.send", session, "diag-one")
                        )
                        is None
                    )
                finally:
                    app["agent_provider"] = original_provider
                return
            response = await client.post(
                "/ui/api/chat/send",
                headers=headers,
                json={"content": "Read note.txt and report its content."},
            )
            payload = await response.json()
            if legacy:
                assert ambient_reads and handle_calls
                assert response.status == 200, payload
                assert legacy_calls == [True] and not bodies
                assert "LEGACY_FIXTURE" in str(payload)
            elif unknown:
                assert not ambient_reads and not handle_calls
                assert response.status == 409, payload
                assert payload["error"]["code"] == "diagnostic_outcome_unknown"
                assert len(bodies) == 1
            else:
                assert not ambient_reads and not handle_calls
                assert response.status == 200, payload
                assert len(bodies) == 2, payload
                assert "DIAGNOSTIC_FINISHED" in str(payload)
            # Find exact accepted run via the durable source/readback pointer.
            store = app["task_run_store"]
            run = store.find_by_request(
                scope, durable_ui_request_key("ui.chat.send", session, "diag-one")
            )
            assert run is not None
            status = store.run_provider_budget_status(scope, run.task_run_id)
            if legacy:
                assert status["status"] == "not_enrolled"
                return
            if unknown:
                assert run.state is RunState.RECOVERY_REQUIRED
                assert status["observed_amount"] == 0 and status["pending_attempts"] == 1
            else:
                assert status["observed_amount"] == 2 and status["pending_attempts"] == 0
            assert (root / "note.txt").read_text(encoding="utf-8") == "synthetic-content"
            again = await client.post(
                "/ui/api/chat/send",
                headers={**headers, "Idempotency-Key": "diag-two"},
                json={"content": "Read note.txt again."},
            )
            assert again.status == 409
            assert len(bodies) == (1 if unknown else 2)
        finally:
            await client.close()

    asyncio.run(run())
