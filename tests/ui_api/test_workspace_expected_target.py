"""Owner manual operations bind to an observed workspace target."""

import asyncio
from pathlib import Path

import pytest

from server.http.handlers import workspace
from tests.ui_api.fakes import _create_client
from tests.ui_api.test_manual_terminal import TerminalAgent


def test_desktop_expected_target_is_stale_after_root_round_trip(tmp_path: Path):
    root, other = tmp_path / "workspace", tmp_path / "other"
    root.mkdir()
    other.mkdir()

    async def run():
        agent = TerminalAgent(root)
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="desktop")
            headers = {"X-Slavik-Session": session}
            response = await client.get("/ui/api/workspace/root", headers=headers)
            body = await response.json()
            assert response.status == 200 and isinstance(body.get("target"), dict), body
            target = body["target"]
            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers=headers,
                json={"command": "pwd", "expected_target": target},
            )
            assert response.status == 200, await response.text()
            await hub.set_workspace_root(session, str(other))
            await hub.set_workspace_root(session, str(root))
            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers=headers,
                json={"command": "pwd", "expected_target": target},
            )
            assert response.status == 409, await response.text()
            assert (await response.json())["error"]["code"] == "workspace_target_changed"
            assert agent.calls == ["desktop_shell"]
        finally:
            await client.close()

    asyncio.run(run())


def test_index_expected_target_refuses_root_switch(tmp_path: Path, monkeypatch):
    root, other = tmp_path / "workspace", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    indexed = []

    def index(path, **kwargs):
        indexed.append(path)
        return {"indexed": 1}

    monkeypatch.setattr(workspace, "_index_workspace_root", index)

    async def run():
        client = await _create_client(TerminalAgent(root))
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            headers = {"X-Slavik-Session": session}
            body = await (await client.get("/ui/api/workspace/root", headers=headers)).json()
            assert isinstance(body.get("target"), dict), body
            target = body["target"]
            await hub.set_workspace_root(session, str(other))
            response = await client.post(
                "/ui/api/workspace/index", headers=headers, json={"expected_target": target}
            )
            assert response.status == 409, await response.text()
            assert indexed == []
            refreshed = await (await client.get("/ui/api/workspace/root", headers=headers)).json()
            response = await client.post(
                "/ui/api/workspace/index",
                headers=headers,
                json={"expected_target": refreshed["target"]},
            )
            assert response.status == 200, await response.text()
            assert indexed == [other]
        finally:
            await client.close()

    asyncio.run(run())


def test_bound_terminal_refuses_selection_change_during_generation_publication(
    tmp_path: Path, monkeypatch
):
    from server.ui_hub import UIHub

    root, other = tmp_path / "workspace", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    original_publish = UIHub.publish_generation_snapshot

    async def publish_and_switch(self, session_id, **kwargs):
        await original_publish(self, session_id, **kwargs)
        await self.set_workspace_root(session_id, str(other))

    monkeypatch.setattr(UIHub, "publish_generation_snapshot", publish_and_switch)

    async def run():
        agent = TerminalAgent(root)
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="desktop")
            headers = {"X-Slavik-Session": session}
            body = await (await client.get("/ui/api/workspace/root", headers=headers)).json()
            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers=headers,
                json={"command": "pwd", "expected_target": body["target"]},
            )
            assert response.status == 409, await response.text()
            assert agent.calls == []
            assert await client.server.app["chat_cancellation_registry"].snapshot(session) is None
        finally:
            await client.close()

    asyncio.run(run())


def test_bound_terminal_approval_refuses_same_root_after_mode_round_trip(tmp_path: Path):
    root = tmp_path / "workspace"
    root.mkdir()

    async def run():
        agent = TerminalAgent(root)
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="desktop")
            headers = {"X-Slavik-Session": session}
            body = await (await client.get("/ui/api/workspace/root", headers=headers)).json()
            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers=headers,
                json={"command": "echo hello", "expected_target": body["target"]},
            )
            pending = await response.json()
            assert response.status == 202, pending
            await hub.set_session_workflow(session, mode="act")
            await hub.set_session_workflow(session, mode="desktop")
            approved = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session,
                    "decision_id": pending["decision"]["id"],
                    "choice": "approve_once",
                },
            )
            result = await approved.json()
            assert approved.status == 200 and result["resume"]["ok"] is False, result
            assert result["resume"]["error"] == "workspace_target_changed"
            # One gateway invocation asked approval; none during stale resume.
            assert agent.calls == ["desktop_shell"]
        finally:
            await client.close()

    asyncio.run(run())


def test_git_expected_target_is_observed_snapshot_and_stale_request_never_gets_ticket(
    tmp_path: Path, monkeypatch
):
    """Actual HTTP status/admission with engine effects replaced at the boundary."""
    from functools import partial
    from types import SimpleNamespace

    from aiohttp.test_utils import TestClient, TestServer

    from config.http_server_config import HttpAuthConfig
    from core.managed_workspace import ManagedWorkspacePool, WorkspaceLimits, _snapshot_sha256
    from core.workspace_python_execution import RootlessCommandExecutor, WorkspacePythonOutcome
    from server.http.common.auth import _owner_principal_id
    from server.http.common.workspace_git import GitMutationService, observe_workspace_git
    from server.http_api import create_app
    from server.ui_session_storage import InMemoryUISessionStorage
    from tests.test_git_observation import _git, _repo, _run_fixture
    from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent

    parent = tmp_path / "private"
    parent.mkdir(mode=0o700)
    pool = ManagedWorkspacePool(parent / "managed")
    auth = HttpAuthConfig(
        api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
    )
    principal = _owner_principal_id(auth)
    owner = pool.for_principal(principal)
    _repo(owner.root)
    limits = WorkspaceLimits(65536, 1048576, 250, 12)
    profile = object()
    staging = SimpleNamespace(profile=profile, execution_revision="synthetic-env")
    mutations = []

    def observe(executor, binding, *, timeout, expected_snapshot_sha256):
        assert expected_snapshot_sha256 == _snapshot_sha256(owner.capture(binding, limits=limits))
        output = _run_fixture(owner.root)
        return WorkspacePythonOutcome(
            "finished", output.stdout, output.stderr, output.returncode, True, None, "none"
        )

    def forbidden(*args, **kwargs):
        mutations.append(args)
        raise AssertionError("unapproved/stale operation contacted engine")

    monkeypatch.setattr(RootlessCommandExecutor, "is_available", lambda self: True)
    monkeypatch.setattr(RootlessCommandExecutor, "observe_git", observe)
    monkeypatch.setattr(RootlessCommandExecutor, "mutate_git", forbidden)

    async def run():
        app = create_app(
            agent=DummyAgent(), auth_config=auth, ui_storage=InMemoryUISessionStorage()
        )
        app["managed_workspace_pool"] = pool
        app["workspace_target_staging_pool"] = staging
        kwargs = dict(
            pool=pool,
            profile=profile,
            limits=limits,
            staging_pool=staging,
            max_output_bytes=65536,
        )
        service = GitMutationService(**kwargs)
        app["workspace_git_mutations"] = service
        app["workspace_git_observer"] = partial(observe_workspace_git, **kwargs)
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = app["ui_hub"]
            await hub.set_workspace_root(session, str(owner.root))
            await hub.set_session_policy(session, profile="yolo")
            await hub.set_session_workflow(session, mode="act")
            headers = {"X-Slavik-Session": session}
            response = await client.get("/ui/api/workspace/git/status", headers=headers)
            body = await response.json()
            assert response.status == 200 and body["write_available"], body
            assert len(body["target"]["snapshot_sha256"]) == 64
            old = body["target"]

            (owner.root / "edit.txt").write_text("different staged content\n")
            _git(owner.root, "add", "edit.txt")
            response = await client.post(
                "/ui/api/workspace/git/commit",
                headers=headers,
                json={"message": "old observation", "expected_target": old},
            )
            assert response.status == 409, await response.text()
            assert not service._tickets and not mutations
            fresh = await (await client.get("/ui/api/workspace/git/status", headers=headers)).json()
            assert fresh["target"]["snapshot_sha256"] != old["snapshot_sha256"]
            response = await client.post(
                "/ui/api/workspace/git/commit",
                headers=headers,
                json={"message": "fresh observation", "expected_target": fresh["target"]},
            )
            pending = await response.json()
            assert response.status == 202, pending
            assert len(service._tickets) == 1
            with owner.mutation(owner.bind(principal_id=principal, session_id=session)):
                (owner.root / "another.txt").write_text("another client")
            response = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session,
                    "decision_id": pending["decision"]["id"],
                    "choice": "approve_once",
                },
            )
            settled = await response.json()
            assert response.status == 200 and settled["resume"]["ok"] is False, settled
            assert settled["resume"]["error"] == "workspace_target_changed"
            assert not mutations
        finally:
            await client.close()
            pool.close()

    asyncio.run(run())


def test_index_exception_after_admission_is_not_target_refusal(tmp_path: Path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    effected = []

    def index(path, **kwargs):
        effected.append(path)
        raise OSError("synthetic indexing failure after first upsert")

    monkeypatch.setattr(workspace, "_index_workspace_root", index)

    async def run():
        client = await _create_client(TerminalAgent(root))
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            headers = {"X-Slavik-Session": session}
            body = await (await client.get("/ui/api/workspace/root", headers=headers)).json()
            response = await client.post(
                "/ui/api/workspace/index", headers=headers, json={"expected_target": body["target"]}
            )
            result = await response.json()
            assert effected == [root]
            assert response.status == 500, result
            assert result["error"]["code"] == "workspace_index_failed"
            assert "may have" in result["error"]["message"]
        finally:
            await client.close()

    asyncio.run(run())


def test_index_inspection_oserror_before_admission_refuses_without_effect(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from aiohttp.test_utils import TestClient, TestServer

    from config.http_server_config import HttpAuthConfig
    from core.managed_workspace import ManagedWorkspace, ManagedWorkspacePool
    from server.http.common.auth import _owner_principal_id
    from server.http_api import create_app
    from server.ui_session_storage import InMemoryUISessionStorage
    from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent

    parent = tmp_path / "private"
    parent.mkdir(mode=0o700)
    pool = ManagedWorkspacePool(parent / "managed")
    auth = HttpAuthConfig(
        api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
    )
    principal = _owner_principal_id(auth)
    owner = pool.for_principal(principal)
    calls = []

    @contextmanager
    def fail_inspection(self, binding):
        raise OSError("synthetic error acquiring root inspection")
        yield

    def index(path, **kwargs):
        calls.append(path)
        return {"indexed": 1}

    monkeypatch.setattr(ManagedWorkspace, "inspection", fail_inspection)
    monkeypatch.setattr(workspace, "_index_workspace_root", index)

    async def run():
        app = create_app(
            agent=DummyAgent(), auth_config=auth, ui_storage=InMemoryUISessionStorage()
        )
        app["managed_workspace_pool"] = pool
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = app["ui_hub"]
            await hub.set_workspace_root(session, str(owner.root))
            headers = {"X-Slavik-Session": session}
            body = await (await client.get("/ui/api/workspace/root", headers=headers)).json()
            assert body["target"]["revision"] is not None
            response = await client.post(
                "/ui/api/workspace/index", headers=headers, json={"expected_target": body["target"]}
            )
            result = await response.json()
            assert response.status == 500, result
            assert result["error"]["code"] == "workspace_index_failed"
            assert "did not start" in result["error"]["message"]
            assert calls == []
        finally:
            await client.close()
            pool.close()

    asyncio.run(run())


@pytest.mark.parametrize("service_lost", [True, False])
@pytest.mark.parametrize("target_bound", [True, False])
def test_bound_git_decision_service_disappears_cannot_broaden(
    tmp_path: Path, monkeypatch, service_lost, target_bound
):
    """Actual HTTP status/admission with engine effects replaced at the boundary."""
    from functools import partial
    from types import SimpleNamespace

    from aiohttp.test_utils import TestClient, TestServer

    from config.http_server_config import HttpAuthConfig
    from core.managed_workspace import ManagedWorkspacePool, WorkspaceLimits, _snapshot_sha256
    from core.workspace_python_execution import RootlessCommandExecutor, WorkspacePythonOutcome
    from server.http.common.auth import _owner_principal_id
    from server.http.common.workspace_git import GitMutationService, observe_workspace_git
    from server.http_api import create_app
    from server.ui_session_storage import InMemoryUISessionStorage
    from tests.test_git_observation import _repo, _run_fixture
    from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent

    parent = tmp_path / "private"
    parent.mkdir(mode=0o700)
    pool = ManagedWorkspacePool(parent / "managed")
    auth = HttpAuthConfig(
        api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
    )
    principal = _owner_principal_id(auth)
    owner = pool.for_principal(principal)
    _repo(owner.root)
    limits = WorkspaceLimits(65536, 1048576, 250, 12)
    profile = object()
    staging = SimpleNamespace(profile=profile, execution_revision="synthetic-env")
    mutations = []

    def observe(executor, binding, *, timeout, expected_snapshot_sha256):
        assert expected_snapshot_sha256 == _snapshot_sha256(owner.capture(binding, limits=limits))
        output = _run_fixture(owner.root)
        return WorkspacePythonOutcome(
            "finished", output.stdout, output.stderr, output.returncode, True, None, "none"
        )

    def forbidden(*args, **kwargs):
        mutations.append(args)
        raise AssertionError("unapproved/stale operation contacted engine")

    monkeypatch.setattr(RootlessCommandExecutor, "is_available", lambda self: True)
    monkeypatch.setattr(RootlessCommandExecutor, "observe_git", observe)
    monkeypatch.setattr(RootlessCommandExecutor, "mutate_git", forbidden)
    monkeypatch.setattr("server.http.handlers.decision.git_commit", forbidden)

    async def run():
        app = create_app(
            agent=DummyAgent(), auth_config=auth, ui_storage=InMemoryUISessionStorage()
        )
        app["managed_workspace_pool"] = pool
        app["workspace_target_staging_pool"] = staging
        kwargs = dict(
            pool=pool,
            profile=profile,
            limits=limits,
            staging_pool=staging,
            max_output_bytes=65536,
        )
        service = GitMutationService(**kwargs)
        app["workspace_git_mutations"] = service
        app["workspace_git_observer"] = partial(observe_workspace_git, **kwargs)
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = app["ui_hub"]
            await hub.set_workspace_root(session, str(owner.root))
            await hub.set_session_policy(session, profile="yolo")
            await hub.set_session_workflow(session, mode="act")
            headers = {"X-Slavik-Session": session}
            response = await client.get("/ui/api/workspace/git/status", headers=headers)
            body = await response.json()
            assert response.status == 200 and body["write_available"], body
            assert len(body["target"]["snapshot_sha256"]) == 64
            fresh = body
            response = await client.post(
                "/ui/api/workspace/git/commit",
                headers=headers,
                json={
                    "message": "fresh observation",
                    **({"expected_target": fresh["target"]} if target_bound else {}),
                },
            )
            pending = await response.json()
            assert response.status == 202, pending
            assert len(service._tickets) == 1
            # A degraded boot has no qualified service. A qualified restart
            # has a new service but cannot recover an in-memory ticket.
            app["workspace_git_mutations"] = None if service_lost else GitMutationService(**kwargs)
            from server.agent_provider import AgentScope

            for choice in ("approve_session", "always_allow", "edit_and_approve"):
                response = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": pending["decision"]["id"],
                        "choice": choice,
                        **(
                            {"edited_action": {"args": {"message": "different"}}}
                            if choice == "edit_and_approve"
                            else {}
                        ),
                    },
                )
                settled = await response.json()
                categories = await app["session_store"].get_categories(
                    AgentScope(principal, session)
                )
                assert "EXEC_ARBITRARY" not in categories, (response.status, settled, categories)
                assert response.status == 400, settled
            response = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session,
                    "decision_id": pending["decision"]["id"],
                    "choice": "approve_once",
                },
            )
            settled = await response.json()
            assert response.status == 200 and settled["resume"]["ok"] is False, settled
            if service_lost:
                assert settled["resume"]["error"] == "git_mutation_unavailable"
            assert not mutations
            categories = await app["session_store"].get_categories(AgentScope(principal, session))
            assert "EXEC_ARBITRARY" not in categories
            replay = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session,
                    "decision_id": pending["decision"]["id"],
                    "choice": "approve_once",
                },
            )
            assert replay.status == 409, await replay.text()
        finally:
            await client.close()
            pool.close()

    asyncio.run(run())
