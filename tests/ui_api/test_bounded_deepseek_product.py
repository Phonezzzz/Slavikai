"""Actual Web product composition; metadata and official POST mocked, owned disposable data only."""

import asyncio
import importlib
import json
import threading

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.api_keys import capture_saved_deepseek_key, save_api_keys
from config.http_server_config import HttpAuthConfig
from llm.bounded_deepseek_enrollment import MetadataReply
from llm.diagnostic_deepseek_auto import SyntheticReply
from llm.types import ModelConfig
from server.agent_provider import AgentScope
from server.http.common import bounded_deepseek_product as product
from server.http.common import ui_settings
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
        "insufficient",
        "no_catalog",
        "stop_metadata",
        "stop_post",
        "scope_changed",
        "invalid_tool",
        "unrestricted",
        "no_idempotency",
        "final_stop",
        "final_scope",
        "final_history",
        "final_submit_failure",
        "final_commit_wins",
        "catalog_wrong_model",
        "catalog_missing",
        "catalog_conflict",
    ],
)
def test_explicit_owned_bounded_product_route(tmp_path, monkeypatch, scenario):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http.app._load_project_dotenv", lambda: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    key_path = tmp_path / "keys.json"
    legacy = tmp_path / "never-created.json"
    save_api_keys({"deepseek": "synthetic-product-key"}, path=key_path)
    key_reads = []
    metadata_calls = []
    posts = []
    entered = threading.Event()
    context = {}

    def saved_key():
        key_reads.append(True)
        return capture_saved_deepseek_key(path=key_path, legacy_path=legacy)

    def forbidden(*args, **kwargs):
        pytest.fail("ordinary credential resolution on bounded product route")

    importlib.import_module("server.http.handlers.ui_chat")
    monkeypatch.setattr(product, "capture_saved_deepseek_key", saved_key)
    monkeypatch.setattr("server.http_api._resolve_provider_api_key", forbidden)
    monkeypatch.setattr("server.http_api._provider_key_handle", forbidden)
    monkeypatch.setattr("server.http.handlers.ui_chat._resolve_provider_api_key", forbidden)
    monkeypatch.setattr("server.http.handlers.ui_chat._provider_key_handle", forbidden)
    monkeypatch.setattr("server.http.common.runtime_contract._resolve_provider_api_key", forbidden)
    # No parser stub: the actual #748 ui_settings parser consumes the exact
    # synthetic catalog payload returned by the mocked metadata transport.
    # Only no_catalog simulates the parser being absent on an older tree.
    if scenario == "no_catalog":
        monkeypatch.delattr(product.ui_settings, "_parse_model_capabilities", raising=False)

    async def metadata(endpoint, *, api_key, current):
        assert api_key == "synthetic-product-key" and await current()
        metadata_calls.append(endpoint)
        if endpoint == "models":
            if scenario == "scope_changed":
                await context["hub"].set_session_workflow(context["session"], mode="ask")
            if scenario == "stop_metadata":
                entered.set()
                for _ in range(100):
                    if not await current():
                        break
                    await asyncio.sleep(0.01)
                assert not await current()
            exact = {
                "id": "deepseek-flash",
                "context_limit_tokens": 1048576,
                "output_limit_tokens": 393216,
            }
            if scenario == "catalog_wrong_model":
                rows = [{**exact, "id": "deepseek-other"}]
            elif scenario == "catalog_missing":
                rows = [{"id": "deepseek-flash"}]
            elif scenario == "catalog_conflict":
                rows = [exact, {**exact, "context_limit_tokens": 524288}]
            else:
                rows = [exact]
            return MetadataReply(200, json.dumps({"data": rows}).encode())
        total = "0.01" if scenario == "insufficient" else "2.48"
        return MetadataReply(
            200,
            json.dumps(
                {
                    "is_available": True,
                    "balance_infos": [
                        {
                            "currency": "USD",
                            "total_balance": total,
                            "granted_balance": "0",
                            "topped_up_balance": total,
                        }
                    ],
                }
            ).encode(),
        )

    async def sender(body, *, api_key, cancelled, **kwargs):
        assert api_key == "synthetic-product-key" and not cancelled()
        data = json.loads(body)
        posts.append(data)
        assert {x["function"]["name"] for x in data.get("tools", [])} <= {
            "workspace_list",
            "workspace_read",
            "workspace_search",
        }
        if scenario == "stop_post":
            entered.set()
            for _ in range(100):
                if cancelled():
                    break
                await asyncio.sleep(0.01)
            assert cancelled()
            return SyntheticReply(503, b"{}")
        if scenario == "unknown":
            return SyntheticReply(503, b"{}")
        if scenario == "invalid_tool":
            return reply(
                text=None,
                call={
                    "id": "one",
                    "type": "function",
                    "function": {"name": "workspace_write", "arguments": "{}"},
                },
            )
        if scenario == "success":
            # Cross the normal Auto progress polling interval, so proof must
            # not be invalidated by its own deferred state publication.
            await asyncio.sleep(0.25)

        if len(posts) == 1:
            return reply(
                text=None,
                call={
                    "id": "one",
                    "type": "function",
                    "function": {"name": "workspace_read", "arguments": '{"path":"note.txt"}'},
                },
            )
        assert data["messages"][-1]["role"] == "tool"
        assert "BOUNDED-FIXTURE" in data["messages"][-1]["content"]
        return reply(text="BOUNDED-FIXTURE", identity="two")

    monkeypatch.setattr(product, "fetch_official_deepseek_metadata", metadata)
    monkeypatch.setattr(product, "send_official_deepseek_auto_http_once", sender)

    async def run():
        app = create_app(
            max_request_bytes=1_000_000,
            ui_storage=SQLiteUISessionStorage(tmp_path / "ui.db"),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
            ),
        )
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            principal = _principal_id_from_token(TEST_API_TOKEN)
            hub = app["ui_hub"]
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            context.update(hub=hub, session=session)
            scope = RunScope(principal, session)
            root = app["managed_workspace_pool"].for_principal(principal).root
            (root / "note.txt").write_text("BOUNDED-FIXTURE")
            await app["runtime_model_state"].set_global_main(CONFIG)
            await hub.set_session_model(session, "deepseek", "deepseek-flash")
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="auto")
            security = await hub.get_session_security_snapshot(session, principal_id=principal)
            await hub.compare_and_set_session_security(
                session,
                principal_id=principal,
                expected_revision=security.revision,
                profile="yolo" if scenario == "unrestricted" else "sandbox",
            )
            headers = {"X-Slavik-Session": session, "Idempotency-Key": "product-one"}
            early_stream = []
            if scenario in {"final_stop", "final_scope", "final_history"}:
                original_append = hub._append_message

                async def final_boundary(session_id, message, **kwargs):
                    if message.get("role") == "assistant":
                        events, _ = await hub.get_events_since(
                            session, last_event_id=None, from_start=True
                        )
                        early_stream.extend(
                            e
                            for e in events
                            if e.get("type") in {"chat.stream.delta", "chat.stream.done"}
                        )
                        if scenario == "final_stop":
                            entered.set()
                            for _ in range(100):
                                workflow = await hub.get_session_workflow(session)
                                if workflow["active_generation"]["cancelling"]:
                                    break
                                await asyncio.sleep(0.01)
                            assert (await hub.get_session_workflow(session))["active_generation"][
                                "cancelling"
                            ]
                        elif scenario == "final_history":
                            await original_append(
                                session,
                                hub.create_message(
                                    role="user", content="New synthetic message", lane="chat"
                                ),
                                lane="chat",
                                principal_id=principal,
                                expected_incarnation=await hub.capture_owned_session_incarnation(
                                    session, principal
                                ),
                            )
                        else:
                            security = await hub.get_session_security_snapshot(
                                session, principal_id=principal
                            )
                            await hub.compare_and_set_session_security(
                                session,
                                principal_id=principal,
                                expected_revision=security.revision,
                                profile="index",
                            )
                    return await original_append(session_id, message, **kwargs)

                monkeypatch.setattr(hub, "_append_message", final_boundary)
            if scenario == "final_commit_wins":
                original_persist = hub._persist_session_state_locked_uninterruptible
                commit_release = asyncio.Event()

                async def final_persist(session_id, state, **kwargs):
                    delta = kwargs.get("transcript_delta")
                    if delta is not None and any(
                        m.get("role") == "assistant" for m in delta.accepted_messages
                    ):
                        generation = app["chat_cancellation_registry"].snapshot_now(session)
                        context["committing_stream"] = generation["stream_id"]
                        entered.set()
                        await asyncio.wait_for(commit_release.wait(), timeout=2)
                    return await original_persist(session_id, state, **kwargs)

                monkeypatch.setattr(
                    hub, "_persist_session_state_locked_uninterruptible", final_persist
                )
            if scenario == "final_submit_failure":
                from core.task_run_storage import RunConflictError

                def no_submission(*args, **kwargs):
                    raise RunConflictError("synthetic separate result store failure")

                monkeypatch.setattr(app["task_run_store"], "submit_result", no_submission)
            body = {
                "content": "Read note.txt and report exact contents.",
                "bounded_deepseek_read": True,
            }
            if scenario == "no_idempotency":
                del headers["Idempotency-Key"]
            if scenario == "final_commit_wins":
                sending = asyncio.create_task(
                    client.post("/ui/api/chat/send", headers=headers, json=body)
                )
                assert await asyncio.to_thread(entered.wait, 2)
                stopping = asyncio.create_task(
                    client.post(
                        "/ui/api/chat/cancel",
                        headers={"X-Slavik-Session": session},
                        json={"expected_stream_id": context["committing_stream"]},
                    )
                )
                await asyncio.sleep(0.03)
                assert not stopping.done()  # STOP waits on the exact publication lock.
                commit_release.set()
                res = await sending
                cancelled = await stopping
                assert cancelled.status in {200, 409}
            elif scenario in {"stop_post", "stop_metadata", "final_stop"}:
                sending = asyncio.create_task(
                    client.post("/ui/api/chat/send", headers=headers, json=body)
                )
                if not await asyncio.to_thread(entered.wait, 2):
                    early = await sending
                    pytest.fail(f"No permitted test fixture dispatch: {await early.json()}")
                workflow = await hub.get_session_workflow(session)
                generation = workflow["active_generation"]
                cancelled = await client.post(
                    "/ui/api/chat/cancel",
                    headers={"X-Slavik-Session": session},
                    json={"expected_stream_id": generation["stream_id"]},
                )
                assert cancelled.status == 200, await cancelled.json()
                cancel_payload = await cancelled.json()
                assert cancel_payload["cancelled"] is True
                assert cancel_payload["run_stop"]["attempted"] is False
                res = await sending
            else:
                res = await client.post("/ui/api/chat/send", headers=headers, json=body)
            payload = await res.json()
            store = app["task_run_store"]
            run = store.find_by_request(
                scope, durable_ui_request_key("ui.chat.send", session, "product-one")
            )
            if scenario in {"unrestricted", "no_idempotency"}:
                assert res.status == 409, payload
                assert run is None and not key_reads and not metadata_calls and not posts
                return
            assert run is not None, payload
            assert (
                await app["agent_provider"].get_existing_for_current_task(
                    AgentScope(principal, session)
                )
                is None
            )
            if scenario in {"success", "final_commit_wins"}:
                assert res.status == 200, payload
                assert "BOUNDED-FIXTURE" in str(payload)
                assert len(posts) == 2
                assert run.state is RunState.RESULT_SUBMITTED
                assert (
                    store.run_provider_budget_status(scope, run.task_run_id)["observed_amount"] == 2
                )
                messages = await hub.get_messages(session, lane="chat")
                assert len([m for m in messages if m.get("role") == "assistant"]) == 1
                events, _ = await hub.get_events_since(session, last_event_id=None, from_start=True)
                assert not any(
                    e.get("type") in {"chat.stream.delta", "chat.stream.done"} for e in events
                )
            elif scenario in {"final_stop", "final_scope", "final_history"}:
                assert run.state is RunState.ABORTED, payload
                assert len(posts) == 2
                assert (
                    store.run_provider_budget_status(scope, run.task_run_id)["observed_amount"] == 2
                )
                messages = await hub.get_messages(session, lane="chat")
                assert not any(m.get("role") == "assistant" for m in messages)
                events, _ = await hub.get_events_since(session, last_event_id=None, from_start=True)
                assert not early_stream
                assert not any(
                    e.get("type") in {"chat.stream.delta", "chat.stream.done"} for e in events
                )
                if scenario == "final_stop":
                    assert res.status == 200 and payload["cancelled"] is True
                else:
                    assert (
                        res.status == 409 and payload["error"]["code"] == "task_run_context_changed"
                    )
            elif scenario == "final_submit_failure":
                assert res.status == 409, payload
                assert payload["error"]["code"] == "diagnostic_result_commit_unconfirmed"
                assert run.state is RunState.RECOVERY_REQUIRED
                assert len(posts) == 2
                messages = await hub.get_messages(session, lane="chat")
                assert len([m for m in messages if m.get("role") == "assistant"]) == 1
                events, _ = await hub.get_events_since(session, last_event_id=None, from_start=True)
                assert not any(
                    e.get("type") in {"chat.stream.delta", "chat.stream.done"} for e in events
                )
            elif scenario in {"unknown", "stop_post", "invalid_tool"}:
                assert res.status == 409, payload
                assert payload["error"]["code"] == "diagnostic_outcome_unknown"
                assert run.state is RunState.RECOVERY_REQUIRED
                assert (
                    store.run_provider_budget_status(scope, run.task_run_id)["pending_attempts"]
                    == 1
                )
                assert len(posts) == 1
            else:
                assert res.status == 409, payload
                assert not posts
                assert run.state is RunState.ABORTED
            if scenario == "no_catalog":
                assert not key_reads and not metadata_calls
            elif scenario in {
                "stop_metadata",
                "scope_changed",
                "catalog_wrong_model",
                "catalog_missing",
                "catalog_conflict",
            }:
                assert metadata_calls == ["models"]
            else:
                assert metadata_calls == ["models", "balance"]
            assert (root / "note.txt").read_text() == "BOUNDED-FIXTURE"
            before = (len(posts), len(metadata_calls))
            await client.post("/ui/api/chat/send", headers=headers, json=body)
            assert (len(posts), len(metadata_calls)) == before
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "scenario",
    [
        "global_other",
        "global_absent",
        "global_exact_unknown",
        "stale_endpoint",
        "manual_global",
        "mismatch_override",
        "unknown_selection",
        "stale_override_endpoint_global_other",
        "stale_override_headers_global_absent",
        "stale_override_key_global_other",
    ],
)
def test_ordinary_selector_proof_survives_send_sync(tmp_path, monkeypatch, scenario):
    """Ordinary session selector proof must not be dropped by send-time sync.

    The catalog answer goes through the actual #748 parser; only the
    network transports (catalog GET, bounded metadata, bounded POST)
    are mocked. The global default is never the workaround: it is a
    different route, absent, or exact-but-unproven.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http.app._load_project_dotenv", lambda: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    key_path = tmp_path / "keys.json"
    monkeypatch.setattr("server.http_api.API_KEYS_PATH", key_path)
    legacy = tmp_path / "never-created.json"
    save_api_keys({"deepseek": "synthetic-product-key"}, path=key_path)
    metadata_calls = []
    posts = []

    def saved_key():
        return capture_saved_deepseek_key(path=key_path, legacy_path=legacy)

    def forbidden(*args, **kwargs):
        pytest.fail("ordinary credential resolution on bounded product route")

    importlib.import_module("server.http.handlers.ui_chat")
    monkeypatch.setattr(product, "capture_saved_deepseek_key", saved_key)
    monkeypatch.setattr("server.http_api._resolve_provider_api_key", forbidden)
    monkeypatch.setattr("server.http_api._provider_key_handle", forbidden)
    monkeypatch.setattr("server.http.handlers.ui_chat._resolve_provider_api_key", forbidden)
    monkeypatch.setattr("server.http.handlers.ui_chat._provider_key_handle", forbidden)
    monkeypatch.setattr("server.http.common.runtime_contract._resolve_provider_api_key", forbidden)

    class CatalogResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=8192):
            row = {"id": "deepseek-flash"}
            if scenario != "unknown_selection":
                row.update({"context_limit_tokens": 1048576, "output_limit_tokens": 393216})
            yield json.dumps({"data": [row]}).encode()

        def close(self):
            return None

    def catalog_get(url, headers=None, timeout=None, stream=None):
        assert url.startswith("https://api.deepseek.com/")
        return CatalogResponse()

    monkeypatch.setattr(ui_settings.requests, "get", catalog_get)

    async def metadata(endpoint, *, api_key, current):
        assert api_key == "synthetic-product-key" and await current()
        metadata_calls.append(endpoint)
        if endpoint == "models":
            return MetadataReply(
                200,
                json.dumps(
                    {
                        "data": [
                            {
                                "id": "deepseek-flash",
                                "context_limit_tokens": 1048576,
                                "output_limit_tokens": 393216,
                            }
                        ]
                    }
                ).encode(),
            )
        return MetadataReply(
            200,
            json.dumps(
                {
                    "is_available": True,
                    "balance_infos": [
                        {
                            "currency": "USD",
                            "total_balance": "2.48",
                            "granted_balance": "0",
                            "topped_up_balance": "2.48",
                        }
                    ],
                }
            ).encode(),
        )

    async def sender(body, *, api_key, cancelled, **kwargs):
        assert api_key == "synthetic-product-key" and not cancelled()
        posts.append(json.loads(body))
        if len(posts) == 1:
            return reply(
                text=None,
                call={
                    "id": "one",
                    "type": "function",
                    "function": {"name": "workspace_read", "arguments": '{"path":"note.txt"}'},
                },
            )
        return reply(text="BOUNDED-FIXTURE", identity="two")

    monkeypatch.setattr(product, "fetch_official_deepseek_metadata", metadata)
    monkeypatch.setattr(product, "send_official_deepseek_auto_http_once", sender)

    async def run():
        app = create_app(
            max_request_bytes=1_000_000,
            ui_storage=SQLiteUISessionStorage(tmp_path / "ui.db"),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
            ),
        )
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            principal = _principal_id_from_token(TEST_API_TOKEN)
            hub = app["ui_hub"]
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            root = app["managed_workspace_pool"].for_principal(principal).root
            (root / "note.txt").write_text("BOUNDED-FIXTURE")
            state = app["runtime_model_state"]
            if scenario in {
                "global_other",
                "stale_override_endpoint_global_other",
                "stale_override_key_global_other",
            }:
                await state.set_global_main(
                    ModelConfig(provider="openrouter", model="some-other-model")
                )
            elif scenario == "global_exact_unknown":
                await state.set_global_main(
                    ModelConfig(provider="deepseek", model="deepseek-flash", max_tokens=2048)
                )
            # Ordinary selector: the actual session-model endpoint.
            selected = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session},
                json={"provider": "deepseek", "model": "deepseek-flash"},
            )
            assert selected.status == 200, await selected.text()
            effective = await app["runtime_model_resolver"].resolve_main(session)
            if scenario == "unknown_selection":
                assert effective.context_limit_tokens is None
                assert effective.context_limit_source is None
            else:
                assert effective.context_limit_tokens == 1048576
                assert effective.context_limit_source == "verified_capability"
            if scenario == "stale_endpoint":
                await state.set_global_main(
                    ModelConfig(
                        provider="deepseek",
                        model="deepseek-flash",
                        base_url="https://example.invalid/chat/completions",
                    )
                )
            elif scenario == "manual_global":
                await state.set_global_main(
                    ModelConfig(
                        provider="deepseek",
                        model="deepseek-flash",
                        context_limit_tokens=32768,
                        context_limit_source="route_configuration",
                    )
                )
            elif scenario.startswith("stale_override_"):
                # Stale nondefault binding in the saved override must
                # not lend its proof when the global default is other
                # or absent: current base is rebuilt, proof not carried.
                stale = {
                    "provider": "deepseek",
                    "model": "deepseek-flash",
                    "context_limit_tokens": 1048576,
                    "context_limit_source": "verified_capability",
                }
                if "endpoint" in scenario:
                    stale["base_url"] = "https://example.invalid/chat/completions"
                elif "headers" in scenario:
                    stale["extra_headers"] = {"X-Stale": "1"}
                else:
                    stale["api_key"] = "stale-embedded-key"
                await state.set_session_override(session, ModelConfig(**stale))
            elif scenario == "mismatch_override":
                # A stale override for another model must not lend its
                # proof to the selected route.
                await state.set_session_override(
                    session,
                    ModelConfig(
                        provider="deepseek",
                        model="deepseek-chat",
                        context_limit_tokens=1048576,
                        context_limit_source="verified_capability",
                    ),
                )
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="auto")
            security = await hub.get_session_security_snapshot(session, principal_id=principal)
            await hub.compare_and_set_session_security(
                session,
                principal_id=principal,
                expected_revision=security.revision,
                profile="sandbox",
            )
            res = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session, "Idempotency-Key": "selector-one"},
                json={
                    "content": "Read note.txt and report exact contents.",
                    "bounded_deepseek_read": True,
                },
            )
            payload = await res.json()
            if scenario in {"global_other", "global_absent", "global_exact_unknown"}:
                assert res.status == 200, payload
                assert "BOUNDED-FIXTURE" in str(payload)
                assert len(posts) == 2
                assert metadata_calls == ["models", "balance"]
                after = await app["runtime_model_resolver"].resolve_main(session)
                assert after.context_limit_tokens == 1048576
                assert after.context_limit_source == "verified_capability"
                if scenario == "global_exact_unknown":
                    # Operator reserve from the exact global config survives.
                    assert after.max_tokens == 2048
            else:
                assert res.status == 409, payload
                assert payload["error"]["code"] == "diagnostic_route_unavailable"
                assert not posts and not metadata_calls
                if scenario == "manual_global":
                    after = await app["runtime_model_resolver"].resolve_main(session)
                    assert after.context_limit_tokens == 32768
                    assert after.context_limit_source == "route_configuration"
                if scenario.startswith("stale_override_"):
                    after = await app["runtime_model_resolver"].resolve_main(session)
                    assert after.context_limit_tokens is None
                    assert after.context_limit_source is None
                    assert after.base_url is None
                    assert not after.extra_headers
                    assert after.api_key is None
        finally:
            await client.close()

    asyncio.run(run())
