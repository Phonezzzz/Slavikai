"""Connected catalog uses only the qualified native endpoint, without generation."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from config.http_server_config import HttpAuthConfig
from llm.types import ModelConfig
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from server.http.app import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from shared.executor_protocol import ExecutorBinding


def test_connected_model_catalog_and_selection_use_only_qualified_read_only_route(
    tmp_path, monkeypatch
):
    async def run():
        wire = []
        mode = "valid"

        async def tags(request):
            wire.append((request.method, request.path, request.headers.get("Authorization")))
            if mode == "missing":
                return web.json_response({"models": [{"name": "unqualified:latest"}]})
            if mode == "redirect":
                raise web.HTTPFound("/api/chat")
            if mode in {"coded", "duplicate-coding", "duplicate-identity"}:
                values = {
                    "coded": ["gzip"],
                    "duplicate-coding": ["identity", "gzip"],
                    "duplicate-identity": ["identity", "identity"],
                }[mode]
                result = web.json_response({"models": [{"name": "qwen3:8b"}]})
                for value in values:
                    result.headers.add("Content-Encoding", value)
                return result
            if mode == "bad":
                return web.Response(
                    text='{"models":[],"models":[{"name":"qwen3:8b"}]}',
                    content_type="application/json",
                )
            return web.json_response(
                {
                    "models": [
                        {"name": "qwen3:8b", "model": "qwen3:8b", "digest": "synthetic"},
                        {"name": "unqualified:latest", "model": "unqualified:latest"},
                    ]
                }
            )

        async def forbidden(request):
            wire.append((request.method, request.path, request.headers.get("Authorization")))
            raise AssertionError("generation or generic model endpoint used by connected catalog")

        provider = web.Application()
        provider.router.add_get("/api/tags", tags)
        provider.router.add_route("*", "/api/chat", forbidden)
        provider.router.add_route("*", "/models", forbidden)
        provider.router.add_route("*", "/v1/models", forbidden)
        async with TestServer(provider) as endpoint:
            config = ModelConfig(
                "local",
                "qwen3:8b",
                base_url=str(endpoint.make_url("/api/chat")),
                context_limit_tokens=8192,
                max_tokens=1024,
                input_budget_chars=16000,
                context_limit_source="verified_capability",
                reasoning_effort="instant",
            )
            monkeypatch.setattr("server.http.app.load_model_configs", lambda: config)
            # Neither the environment/default route nor generic legacy fetcher may be used.
            monkeypatch.setenv("LOCAL_LLM_URL", str(endpoint.make_url("/v1/models")))
            monkeypatch.setattr(
                "server.http_api._fetch_provider_models",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("legacy catalog called")),
            )
            key = Ed25519PrivateKey.generate()
            binding = ExecutorBinding("local_unauth", "work", "home", "gen", 1, "root")
            router = ConnectedExecutorRouter(
                (binding,),
                (
                    DeviceRegistration(
                        "home",
                        "gen",
                        "ledger",
                        key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                    ),
                ),
                tmp_path / "ledger.db",
                initialize=True,
            )
            app = create_app(
                connected_executor=router,
                ui_storage=InMemoryUISessionStorage(),
                auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
            )
            async with TestClient(TestServer(app)) as client:
                for path in ("/ui/api/models?summary=1", "/ui/api/models?provider=local&strict=1"):
                    response = await client.get(path)
                    assert response.status == 200
                    assert response.headers["Cache-Control"] == "no-store"
                    row = (await response.json())["providers"]
                    assert row == [
                        {
                            "provider": "local",
                            "display_name": "local",
                            "models": ["qwen3:8b"],
                            "error": None,
                            "status": "ready",
                            "catalog_source": "endpoint",
                            "qualified_route": True,
                            "capabilities": [],
                        }
                    ]
                assert wire == [("GET", "/api/tags", None)] * 2
                response = await client.get("/ui/api/models?provider=xai&strict=1")
                assert response.status == 409
                assert len(wire) == 2
                # Missing or foreign session IDs cannot mint an unpinned session.
                selected = {"provider": "local", "model": "qwen3:8b"}
                assert (await client.post("/ui/api/session-model", json=selected)).status == 404
                assert (
                    await client.post(
                        "/ui/api/session-model",
                        headers={"X-Slavik-Session": "unknown"},
                        json=selected,
                    )
                ).status == 404
                assert (await (await client.get("/ui/api/sessions")).json())["sessions"] == []
                created = (
                    await (await client.post("/ui/api/connected/projects/work/sessions")).json()
                )["session"]
                sid = created["session_id"]
                headers = {"X-Slavik-Session": sid}
                for payload in (
                    {"provider": "xai", "model": "paid"},
                    {"provider": "local", "model": "unqualified:latest"},
                    {**selected, "options": {"thinking_enabled": True}},
                ):
                    response = await client.post(
                        "/ui/api/session-model", headers=headers, json=payload
                    )
                    assert response.status == 409
                assert len(wire) == 2
                response = await client.post(
                    "/ui/api/session-model", headers=headers, json=selected
                )
                assert response.status == 200, await response.text()
                assert (await response.json())["selected_model"] == selected
                assert await app["runtime_model_state"].get_session_override(sid) == config
                assert wire == [("GET", "/api/tags", None)] * 3
                for unavailable in (
                    "missing",
                    "redirect",
                    "bad",
                    "coded",
                    "duplicate-coding",
                    "duplicate-identity",
                ):
                    mode = unavailable
                    response = await client.get("/ui/api/models?summary=1")
                    row = (await response.json())["providers"]
                    assert row[0]["models"] == [] and row[0]["error"]
                assert wire == [("GET", "/api/tags", None)] * 9
                await app["runtime_model_state"].set_global_main(
                    replace(config, model="unqualified:latest")
                )
                row = (await (await client.get("/ui/api/models?summary=1")).json())["providers"]
                assert row[0]["models"] == [] and row[0]["catalog_source"] == "not_checked"
                assert len(wire) == 9

    asyncio.run(run())


def test_connected_deepseek_route_declared_from_exact_config_without_wire_probe(
    tmp_path, monkeypatch
):
    """Mock exact Muse 2 gate interface until DOT integration."""

    async def run():
        config = ModelConfig(
            "deepseek",
            "deepseek-flash",
            context_limit_tokens=1_048_576,
            max_tokens=4096,
            input_budget_chars=65_536,
            context_limit_source="verified_capability",
            thinking_enabled=False,
            web_search_enabled=False,
        )
        gate = lambda c: c == config  # noqa: E731 - exact mock interface
        monkeypatch.setattr(
            "server.http.common.connected_model_catalog.qualified_deepseek_route", gate
        )
        monkeypatch.setattr("server.http.app.load_model_configs", lambda: config)
        monkeypatch.setattr(
            "server.http_api._fetch_provider_models",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("wire probe used")),
        )
        key = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("local_unauth", "work", "home", "gen", 1, "root")
        router = ConnectedExecutorRouter(
            (binding,),
            (
                DeviceRegistration(
                    "home",
                    "gen",
                    "ledger",
                    key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                ),
            ),
            tmp_path / "ledger.db",
            initialize=True,
        )
        app = create_app(
            connected_executor=router,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
        )
        async with TestClient(TestServer(app)) as client:
            for path in ("/ui/api/models?summary=1", "/ui/api/models?provider=deepseek&strict=1"):
                response = await client.get(path)
                assert response.status == 200
                row = (await response.json())["providers"][0]
                assert row["provider"] == "deepseek"
                assert row["models"] == ["deepseek-flash"]
                assert row["qualified_route"] is True
                assert row["catalog_source"] == "qualified_config"
                assert "non_thinking" in row["capabilities"]
                assert "api_key" not in str(row).lower()
            assert (await client.get("/ui/api/models?provider=local&strict=1")).status == 409
            assert (await client.get("/ui/api/models?provider=xai&strict=1")).status == 409
            created = (
                await (await client.post("/ui/api/connected/projects/work/sessions")).json()
            )["session"]
            headers = {"X-Slavik-Session": created["session_id"]}
            for payload in (
                {"provider": "local", "model": "deepseek-flash"},
                {"provider": "deepseek", "model": "other"},
                {
                    "provider": "deepseek",
                    "model": "deepseek-flash",
                    "options": {"thinking_enabled": True},
                },
            ):
                assert (
                    await client.post("/ui/api/session-model", headers=headers, json=payload)
                ).status == 409
            response = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "deepseek", "model": "deepseek-flash"},
            )
            assert response.status == 200, await response.text()
            assert (
                await app["runtime_model_state"].get_session_override(created["session_id"])
                == config
            )

    asyncio.run(run())
