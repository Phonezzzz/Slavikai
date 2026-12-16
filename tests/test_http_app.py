from __future__ import annotations

import asyncio

import pytest

from config.http_server_config import HttpAuthConfig, HttpServerConfig
from config.ui_embeddings_settings import UIEmbeddingsSettings
from llm.types import ModelConfig
from server.agent_provider import AgentScope
from server.http import app as http_app
from server.http.common.key_delegation import ProviderKeyDelegationRequired
from server.ui_session_storage import InMemoryUISessionStorage

TEST_API_TOKEN = "test-http-app-token"


class StubAgent:
    pass


class CaptureAgentFactory:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] | None = None

    def __call__(self, **kwargs: object) -> StubAgent:
        self.kwargs = dict(kwargs)
        return StubAgent()


def test_create_app_invokes_dotenv_loader(monkeypatch) -> None:
    calls: list[str] = []

    def _mark_dotenv_load() -> None:
        calls.append("loaded")

    monkeypatch.setattr(http_app, "_load_project_dotenv", _mark_dotenv_load)
    _ = http_app.create_app(
        agent=StubAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
    )
    assert calls == ["loaded"]


def test_run_server_loads_dotenv_before_auth_validation(monkeypatch, tmp_path) -> None:
    from threading import Event

    from core.task_run_storage import open_task_run_server

    calls: list[str] = []
    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    auth_config = HttpAuthConfig(
        api_token="from-dotenv",
        allow_unauth_local=False,
        browser_auth_mode="token",
    )

    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: calls.append("dotenv"))

    def _ensure_auth(*, host: str | None = None) -> HttpAuthConfig:
        calls.append("auth")
        # run_server must prove the bind host to boot validation so a
        # local bypass on an external interface refuses before bind.
        assert host == HttpServerConfig().host
        return auth_config

    def _create_app(**kwargs):  # noqa: ANN003, ANN202
        calls.append("app")
        assert kwargs["auth_config"] == auth_config
        with pytest.raises(RuntimeError, match="already owned"):
            with open_task_run_server(kwargs["task_run_store"].path):
                pytest.fail("server construction must run under the lease")
        return object()

    monkeypatch.setattr(http_app, "ensure_http_auth_boot_config", _ensure_auth)
    monkeypatch.setattr(http_app, "create_app", _create_app)
    loop_closed = Event()
    worker_settled = Event()

    def run_app(app, *, loop, **kwargs):
        def worker():
            assert loop_closed.wait(timeout=5)
            with pytest.raises(RuntimeError, match="already owned"):
                with open_task_run_server(tmp_path / ".run" / "task_runs.db"):
                    pytest.fail("the lease must remain held during worker settlement")
            worker_settled.set()

        loop.run_in_executor(None, worker)
        loop.close()
        loop_closed.set()

    monkeypatch.setattr(http_app.web, "run_app", run_app)

    http_app.run_server(HttpServerConfig())

    assert calls == ["dotenv", "auth", "app"]
    assert worker_settled.is_set()
    with open_task_run_server(tmp_path / ".run" / "task_runs.db"):
        pass


def test_load_project_dotenv_skips_when_dependency_missing(monkeypatch) -> None:
    monkeypatch.setattr(http_app, "_load_dotenv", None)
    http_app._load_project_dotenv()


def test_create_app_attaches_runtime_model_state_and_resolver(monkeypatch) -> None:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)

    app = http_app.create_app(
        agent=StubAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
    )

    assert "runtime_model_state" in app
    assert "runtime_model_resolver" in app


def test_create_app_hydrates_runtime_model_state_from_persisted_config(monkeypatch) -> None:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    expected = ModelConfig(provider="xai", model="grok-test")
    monkeypatch.setattr(http_app, "load_model_configs", lambda: expected)

    app = http_app.create_app(
        agent=StubAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
    )

    runtime_state = app["runtime_model_state"]
    resolver = app["runtime_model_resolver"]

    assert asyncio.run(runtime_state.get_global_main()) == expected
    assert asyncio.run(resolver.resolve_main(None)) == expected


def test_create_app_leaves_runtime_model_state_empty_when_persisted_missing(monkeypatch) -> None:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)

    app = http_app.create_app(
        agent=StubAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
    )

    runtime_state = app["runtime_model_state"]
    resolver = app["runtime_model_resolver"]

    assert asyncio.run(runtime_state.get_global_main()) is None
    assert asyncio.run(resolver.resolve_main(None)) is None


def test_create_app_passes_ui_embeddings_settings_to_scoped_agent(monkeypatch) -> None:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    factory = CaptureAgentFactory()

    class ModuleStub:
        Agent = factory

    monkeypatch.setattr(http_app.importlib, "import_module", lambda _name: ModuleStub)
    monkeypatch.setattr(
        http_app.api,
        "_load_embeddings_settings",
        lambda: UIEmbeddingsSettings(
            provider="openai",
            local_model="all-MiniLM-L6-v2",
            openai_model="text-embedding-3-small",
        ),
    )
    monkeypatch.setattr(
        http_app.api,
        "_resolve_provider_api_key",
        lambda provider, **kwargs: "openai-test-key" if provider == "openai" else None,
    )

    app = http_app.create_app(
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
    )
    main_config = ModelConfig(provider="local", model="test-model")
    _ = asyncio.run(
        app["agent_provider"].get_for_current_task(
            AgentScope(principal_id="principal-a", session_id="session-a"),
            main_config,
        )
    )

    assert factory.kwargs is not None
    assert factory.kwargs["embeddings_provider"] == "openai"
    assert factory.kwargs["embeddings_openai_model"] == "text-embedding-3-small"
    # Bounded handle instead of the raw key in the long-lived Agent;
    # principal-a has no embeddings delegation, so using it refuses.
    assert factory.kwargs["embeddings_openai_api_key"] is None
    with pytest.raises(ProviderKeyDelegationRequired):
        factory.kwargs["embeddings_openai_api_key_provider"]()
    assert factory.kwargs["user_id"] == "principal-a"
    assert str(factory.kwargs["memory_db_path"]).endswith("/memory.db")
    assert str(factory.kwargs["vectors_db_path"]).endswith("/vectors.db")


def test_run_server_refuses_incomplete_restore(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    marker = tmp_path / ".run" / ".restore-in-progress"
    marker.parent.mkdir(parents=True)
    marker.write_text('{"entries": []}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete state restore"):
        http_app.run_server(HttpServerConfig())
    assert not (tmp_path / ".run" / "task_runs.db").exists()


def test_run_server_refuses_restore_staging_leftover(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".restore-staging-crash").mkdir()
    with pytest.raises(RuntimeError, match="incomplete state restore"):
        http_app.run_server(HttpServerConfig())
    assert not (tmp_path / ".run" / "task_runs.db").exists()


def test_run_server_refuses_while_state_operation_lock_held(monkeypatch, tmp_path) -> None:
    import fcntl
    import os

    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    fd = os.open(tmp_path / ".state-operation.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="state operation"):
            http_app.run_server(HttpServerConfig())
    finally:
        os.close(fd)
    assert not (tmp_path / ".run" / "task_runs.db").exists()


def test_server_shared_lock_blocks_exclusive_state_operation(monkeypatch, tmp_path) -> None:
    import fcntl
    import os

    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    with http_app._state_operation_shared_lock():
        fd = os.open(tmp_path / ".state-operation.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
