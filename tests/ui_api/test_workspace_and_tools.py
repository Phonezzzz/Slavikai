from __future__ import annotations

import os

# ruff: noqa: F403,F405
from .fakes import *


def test_ui_workspace_root_returns_root_payload() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.get("/ui/api/workspace/root")
            assert response.status == 200
            payload = await response.json()
            assert isinstance(payload.get("session_id"), str)
            assert isinstance(payload.get("root_path"), str)
            policy = payload.get("policy")
            assert isinstance(policy, dict)
            assert policy.get("profile") == "sandbox"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_root_select_rejects_outside_workspace_in_sandbox() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            status, policy_payload = await _set_session_policy_via_api(
                client,
                session_id=session_id,
                policy_profile="sandbox",
            )
            assert status == 200
            policy = policy_payload.get("policy")
            assert isinstance(policy, dict)
            assert policy.get("profile") == "sandbox"

            response = await client.post(
                "/ui/api/workspace/root/select",
                headers={"X-Slavik-Session": session_id},
                json={"root_path": str(Path.cwd())},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            message = error.get("message")
            assert isinstance(message, str)
            assert "sandbox директории" in message
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_root_select_applies_without_approval_in_index(tmp_path) -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            outside_home = tmp_path / "outside-index-root"
            outside_home.mkdir(parents=True, exist_ok=True)
            next_outside_home = tmp_path / "outside-index-next"
            next_outside_home.mkdir(parents=True, exist_ok=True)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(outside_home))

            status, policy_payload = await _set_session_policy_via_api(
                client,
                session_id=session_id,
                policy_profile="index",
            )
            assert status == 200
            policy = policy_payload.get("policy")
            assert isinstance(policy, dict)
            assert policy.get("profile") == "index"

            response = await client.post(
                "/ui/api/workspace/root/select",
                headers={"X-Slavik-Session": session_id},
                json={"root_path": str(next_outside_home)},
            )
            assert response.status == 200
            payload = await response.json()
            assert payload.get("applied") is True
            assert payload.get("root_path") == str(next_outside_home)
            assert payload.get("decision") is None
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_root_select_requires_approval_in_yolo(tmp_path: Path) -> None:
    outside = tmp_path / "outside-workspace"
    outside.mkdir()

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            status, policy_payload = await _set_session_policy_via_api(
                client,
                session_id=session_id,
                policy_profile="yolo",
                confirm_yolo=True,
            )
            assert status == 200
            policy = policy_payload.get("policy")
            assert isinstance(policy, dict)
            assert policy.get("profile") == "yolo"

            response = await client.post(
                "/ui/api/workspace/root/select",
                headers={"X-Slavik-Session": session_id},
                json={"root_path": str(outside)},
            )
            assert response.status == 202
            payload = await response.json()
            decision = payload.get("decision")
            assert isinstance(decision, dict)
            proposed_action = decision.get("proposed_action")
            assert isinstance(proposed_action, dict)
            required_categories = proposed_action.get("required_categories")
            assert required_categories == ["FS_OUTSIDE_WORKSPACE"]
        finally:
            await client.close()

    asyncio.run(run())


def test_resolve_workspace_root_candidate_sandbox_accepts_and_rejects(
    monkeypatch, tmp_path
) -> None:
    sandbox_root = tmp_path / "sandbox-root"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    inside = sandbox_root / "inside"
    inside.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("server.http_api.WORKSPACE_ROOT", sandbox_root)

    accepted = _resolve_workspace_root_candidate(str(inside), policy_profile="sandbox")
    assert accepted == inside.resolve()

    try:
        _resolve_workspace_root_candidate(str(outside), policy_profile="sandbox")
    except ValueError as exc:
        assert "sandbox директории" in str(exc)
    else:
        raise AssertionError("sandbox profile must reject outside directories")


def test_resolve_workspace_root_candidate_index_rejects_home(monkeypatch, tmp_path) -> None:
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir(parents=True, exist_ok=True)
    inside_home = fake_home / "project"
    inside_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("server.http_api.Path.home", lambda: fake_home)

    try:
        _resolve_workspace_root_candidate(str(inside_home), policy_profile="index")
    except ValueError as exc:
        assert "домашней директории" in str(exc)
    else:
        raise AssertionError("index profile must reject home subtree")


def test_resolve_workspace_root_candidate_index_accepts_outside_home(monkeypatch, tmp_path) -> None:
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir(parents=True, exist_ok=True)
    outside_home = tmp_path / "outside-home"
    outside_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("server.http_api.Path.home", lambda: fake_home)

    accepted = _resolve_workspace_root_candidate(str(outside_home), policy_profile="index")
    assert accepted == outside_home.resolve()


def test_resolve_workspace_root_candidate_yolo_accepts_outside_home(monkeypatch, tmp_path) -> None:
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir(parents=True, exist_ok=True)
    outside_home = tmp_path / "outside-home-yolo"
    outside_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("server.http_api.Path.home", lambda: fake_home)

    accepted = _resolve_workspace_root_candidate(str(outside_home), policy_profile="yolo")
    assert accepted == outside_home.resolve()


def test_ui_workspace_index_respects_index_enabled_env(monkeypatch) -> None:
    monkeypatch.setenv("SLAVIK_INDEX_ENABLED", "false")

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            response = await client.post(
                "/ui/api/workspace/index",
                headers={"X-Slavik-Session": session_id},
            )
            assert response.status == 200
            payload = await response.json()
            assert payload.get("ok") is False
            assert payload.get("message") == "INDEX disabled"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_index_openai_provider_requires_api_key(monkeypatch, tmp_path) -> None:
    ui_settings_path = tmp_path / "ui_settings.json"
    ui_settings_path.write_text(
        json.dumps(
            {
                "memory": {
                    "embeddings": {
                        "provider": "openai",
                        "local_model": "all-MiniLM-L6-v2",
                        "openai_model": "text-embedding-3-small",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", ui_settings_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            create_resp = await client.post("/ui/api/sessions")
            assert create_resp.status == 200
            create_payload = await create_resp.json()
            session_raw = create_payload.get("session")
            assert isinstance(session_raw, dict)
            session_id = session_raw.get("session_id")
            assert isinstance(session_id, str)

            response = await client.post(
                "/ui/api/workspace/index",
                headers={"X-Slavik-Session": session_id},
            )
            assert response.status == 500
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            message = error.get("message")
            assert isinstance(message, str)
            assert "API key" in message
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_tree_and_file_get_without_selected_model(tmp_path) -> None:
    workspace_root = tmp_path / "workspace-root"
    workspace_root.mkdir(parents=True, exist_ok=True)
    target = workspace_root / "hello.txt"
    target.write_text("hi\n", encoding="utf-8")

    async def run() -> None:
        app = create_app(
            agent=None,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(workspace_root))

            tree_resp = await client.get(
                "/ui/api/workspace/tree",
                headers={"X-Slavik-Session": session_id},
            )
            assert tree_resp.status == 200
            tree_payload = await tree_resp.json()
            tree = tree_payload.get("tree")
            assert isinstance(tree, list)
            tree_meta = tree_payload.get("tree_meta")
            assert isinstance(tree_meta, dict)
            assert "truncated" in tree_meta
            assert "max_entries" in tree_meta

            file_resp = await client.get(
                "/ui/api/workspace/file?path=hello.txt",
                headers={"X-Slavik-Session": session_id},
            )
            assert file_resp.status == 200
            file_payload = await file_resp.json()
            assert file_payload.get("content") == "hi\n"
            version = file_payload.get("version")
            assert isinstance(version, str)
            assert version.startswith("sha256:")
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_tree_returns_truncation_meta_on_large_directory(tmp_path) -> None:
    workspace_root = tmp_path / "workspace-root"
    workspace_root.mkdir(parents=True, exist_ok=True)
    for idx in range(320):
        (workspace_root / f"many_{idx}.txt").write_text("x", encoding="utf-8")

    async def run() -> None:
        app = create_app(
            agent=None,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(workspace_root))

            tree_resp = await client.get(
                "/ui/api/workspace/tree",
                headers={"X-Slavik-Session": session_id},
            )
            assert tree_resp.status == 200
            tree_payload = await tree_resp.json()
            tree_meta = tree_payload.get("tree_meta")
            assert isinstance(tree_meta, dict)
            assert tree_meta.get("truncated") is True
            reasons = tree_meta.get("truncated_reasons")
            assert isinstance(reasons, list)
            assert "max_children_per_dir" in reasons
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_tree_clamps_max_depth(tmp_path) -> None:
    workspace_root = tmp_path / "workspace-root"
    workspace_root.mkdir(parents=True, exist_ok=True)
    nested = workspace_root / "d0" / "d1" / "d2" / "d3"
    nested.mkdir(parents=True, exist_ok=True)
    (nested / "leaf.txt").write_text("x", encoding="utf-8")

    async def run() -> None:
        app = create_app(
            agent=None,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(workspace_root))

            tree_resp = await client.get(
                "/ui/api/workspace/tree?recursive=1&max_depth=999",
                headers={"X-Slavik-Session": session_id},
            )
            assert tree_resp.status == 200
            tree_payload = await tree_resp.json()
            tree_meta = tree_payload.get("tree_meta")
            assert isinstance(tree_meta, dict)
            assert tree_meta.get("max_depth_applied") == 12
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_tree_hides_symlink_escape(tmp_path) -> None:
    # DOT P1 GAP-WALK (PR #234): the HTTP tree calls ListFilesTool.handle
    # directly, so a symlink out of the root must not leak names/structure
    # through /ui/api/workspace/tree either.
    workspace_root = tmp_path / "workspace-root"
    workspace_root.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir(parents=True, exist_ok=True)
    (outside / "secret.txt").write_text("topsecret\n", encoding="utf-8")
    (workspace_root / "escape").symlink_to(outside, target_is_directory=True)
    (workspace_root / "real.txt").write_text("real\n", encoding="utf-8")

    async def run() -> None:
        app = create_app(
            agent=None,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(workspace_root))

            tree_resp = await client.get(
                "/ui/api/workspace/tree?recursive=1",
                headers={"X-Slavik-Session": session_id},
            )
            assert tree_resp.status == 200
            tree_payload = await tree_resp.json()
            tree = tree_payload.get("tree")
            assert isinstance(tree, list)
            flat = json.dumps(tree)
            assert "secret.txt" not in flat
            assert "escape" not in flat
            assert any(isinstance(node, dict) and node.get("name") == "real.txt" for node in tree)
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_tree_skips_fifo_without_hanging(tmp_path) -> None:
    # DOT FINDING P1 FIFO (PR #234): the HTTP tree calls ListFilesTool.handle
    # directly, so a FIFO in the root must not hang /ui/api/workspace/tree.
    workspace_root = tmp_path / "workspace-root"
    workspace_root.mkdir(parents=True, exist_ok=True)
    os.mkfifo(workspace_root / "pipe")
    (workspace_root / "real.txt").write_text("real\n", encoding="utf-8")

    async def run() -> None:
        app = create_app(
            agent=None,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(workspace_root))

            tree_resp = await client.get(
                "/ui/api/workspace/tree?recursive=1",
                headers={"X-Slavik-Session": session_id},
            )
            assert tree_resp.status == 200
            tree_payload = await tree_resp.json()
            tree = tree_payload.get("tree")
            assert isinstance(tree, list)
            flat = json.dumps(tree)
            assert "pipe" not in flat
            assert any(isinstance(node, dict) and node.get("name") == "real.txt" for node in tree)
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_file_put_version_conflict_returns_409(tmp_path) -> None:
    workspace_root = tmp_path / "workspace-root"
    workspace_root.mkdir(parents=True, exist_ok=True)
    target = workspace_root / "main.txt"
    target.write_text("current\n", encoding="utf-8")

    async def run() -> None:
        client = await _create_client(WorkspaceDecisionAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(workspace_root))

            response = await client.put(
                "/ui/api/workspace/file",
                headers={"X-Slavik-Session": session_id},
                json={"path": "main.txt", "content": "next\n", "version": "sha256:wrong"},
            )
            assert response.status == 409
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "workspace_version_conflict"
        finally:
            await client.close()

    asyncio.run(run())


async def _switch_session_to_act(client, session_id: str) -> None:
    """Move the session ask -> plan -> act through the public mode API.

    file_put writes go through the run policy, and ask mode only allows
    read-only tools (ASK_READ_ONLY_BLOCK); a manual UI write needs act mode.
    Same flow as _prepare_approved_plan in test_modes_and_plan.py.
    """
    mode_resp = await client.post(
        "/ui/api/mode",
        headers={"X-Slavik-Session": session_id},
        json={"mode": "plan"},
    )
    assert mode_resp.status == 200
    draft_resp = await client.post(
        "/ui/api/plan/draft",
        headers={"X-Slavik-Session": session_id},
        json={"goal": "Switch to act for a manual UI write test"},
    )
    assert draft_resp.status == 200
    draft_plan = (await draft_resp.json())["active_plan"]
    approve_resp = await client.post(
        "/ui/api/plan/approve",
        headers={"X-Slavik-Session": session_id},
        json=_plan_binding(draft_plan),
    )
    assert approve_resp.status == 200
    to_act = await client.post(
        "/ui/api/mode",
        headers={"X-Slavik-Session": session_id},
        json={"mode": "act", "confirm": True},
    )
    assert to_act.status == 200


def test_ui_workspace_file_put_succeeds_with_binding_and_bumps_revision(tmp_path) -> None:
    # DEC-E04-T02-BUDGET-001: a manual HTTP UI write with a correct binding
    # succeeds through binding/policy/approval/guard/revision — and does not
    # consume any Auto budget (the UI gateway has none). The session root
    # must equal the agent's managed workspace root for a valid binding.
    agent = RealWorkspaceAgent()
    target = agent._managed_workspace.root / "main.txt"
    target.write_text("current\n", encoding="utf-8")

    async def run() -> None:
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(agent._managed_workspace.root))
            await _switch_session_to_act(client, session_id)
            # The write needs the FS_DELETE_OVERWRITE category approved for
            # the session (same as the UI approval flow); without it the
            # gateway raises ApprovalRequired and file_put answers 202.
            from server.agent_provider import AgentScope

            scope = AgentScope(
                principal_id=await hub.get_session_principal_id(session_id),
                session_id=session_id,
            )
            await client.server.app["session_store"].approve(scope, {"FS_DELETE_OVERWRITE"})
            before = agent._managed_workspace.bind(
                principal_id="local", session_id=session_id
            ).revision

            response = await client.put(
                "/ui/api/workspace/file",
                headers={"X-Slavik-Session": session_id},
                json={"path": "main.txt", "content": "next\n"},
            )
            assert response.status == 200
            payload = await response.json()
            assert payload.get("saved") is True
            assert target.read_text(encoding="utf-8") == "next\n"
            after = agent._managed_workspace.bind(
                principal_id="local", session_id=session_id
            ).revision
            assert after != before
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_file_put_invalid_binding_refused(tmp_path) -> None:
    # Same agent, but the session root is a different directory: no binding
    # -> typed refusal through the HTTP layer, no effect, no revision bump.
    agent = RealWorkspaceAgent()
    other_root = tmp_path / "other-root"
    other_root.mkdir(parents=True, exist_ok=True)

    async def run() -> None:
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(other_root))
            before = agent._managed_workspace.bind(
                principal_id="local", session_id=session_id
            ).revision

            response = await client.put(
                "/ui/api/workspace/file",
                headers={"X-Slavik-Session": session_id},
                json={"path": "main.txt", "content": "next\n"},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "workspace_write_failed"
            assert not (other_root / "main.txt").exists()
            after = agent._managed_workspace.bind(
                principal_id="local", session_id=session_id
            ).revision
            assert after == before
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_file_put_fifo_rejected_without_hanging(tmp_path) -> None:
    # DEC-E04-T02-BUDGET-001, S5: a manual HTTP UI write to a FIFO must fail,
    # not hang the handler (the write-side choke point rejects it).
    agent = RealWorkspaceAgent()
    os.mkfifo(agent._managed_workspace.root / "pipe.txt")

    async def run() -> None:
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(agent._managed_workspace.root))
            await _switch_session_to_act(client, session_id)
            # The write needs the FS_DELETE_OVERWRITE category approved for
            # the session (same as the UI approval flow); without it the
            # gateway raises ApprovalRequired and file_put answers 202.
            from server.agent_provider import AgentScope

            scope = AgentScope(
                principal_id=await hub.get_session_principal_id(session_id),
                session_id=session_id,
            )
            await client.server.app["session_store"].approve(scope, {"FS_DELETE_OVERWRITE"})

            response = await client.put(
                "/ui/api/workspace/file",
                headers={"X-Slavik-Session": session_id},
                json={"path": "pipe.txt", "content": "x\n"},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "workspace_write_failed"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_terminal_and_create_require_approval() -> None:
    async def run() -> None:
        client = await _create_client(WorkspaceDecisionAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            refused = await client.post(
                "/ui/api/workspace/terminal/run",
                headers={"X-Slavik-Session": session_id},
                json={"command": "pwd", "cwd_mode": "session_root"},
            )
            assert refused.status == 409
            assert (await refused.json())["error"]["code"] == "terminal_mode_read_only"
            await client.server.app["ui_hub"].set_session_workflow(session_id, mode="act")

            terminal_resp = await client.post(
                "/ui/api/workspace/terminal/run",
                headers={"X-Slavik-Session": session_id},
                json={"command": "pwd", "cwd_mode": "session_root"},
            )
            assert terminal_resp.status == 202
            terminal_payload = await terminal_resp.json()
            terminal_decision = terminal_payload.get("decision")
            assert isinstance(terminal_decision, dict)

            create_resp = await client.post(
                "/ui/api/workspace/file/create",
                headers={"X-Slavik-Session": session_id},
                json={"path": "new.txt", "content": "", "overwrite": False},
            )
            assert create_resp.status == 202
            create_payload = await create_resp.json()
            create_decision = create_payload.get("decision")
            assert isinstance(create_decision, dict)
        finally:
            await client.close()

    asyncio.run(run())


def test_create_app_keeps_workspace_root_and_policy_on_boot(tmp_path) -> None:
    db_path = tmp_path / "ui_sessions.db"
    storage = SQLiteUISessionStorage(db_path)
    storage.save_session(
        PersistedSession(
            session_id="session-reset",
            principal_id="principal-reset",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
            status="ok",
            decision=None,
            messages=[],
            workspace_root="/tmp",
            policy_profile="yolo",
        )
    )

    _ = create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=storage,
        auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
    )

    sessions = storage.load_sessions()
    assert len(sessions) == 1
    restored = sessions[0]
    assert restored.workspace_root == "/tmp"
    assert restored.policy_profile == "yolo"


def test_ui_project_tool_endpoint() -> None:
    async def run() -> None:
        client = await _create_client(ProjectCommandAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)
            await _enter_act_mode(client, session_id, goal="project find command")

            response = await client.post(
                "/ui/api/tools/project",
                headers={"X-Slavik-Session": session_id},
                json={"command": "find", "args": "README"},
            )
            assert response.status == 200
            payload = await response.json()
            assert payload.get("session_id") == session_id
            assert payload.get("lane") == "workspace"
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages == []
            workspace_messages = payload.get("workspace_messages")
            assert isinstance(workspace_messages, list)
            assert len(workspace_messages) >= 2
            last_message = workspace_messages[-1]
            assert isinstance(last_message, dict)
            content = last_message.get("content")
            assert isinstance(content, str)
            assert "Командный режим (без MWV)" in content
            assert "/project find README" in content
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_project_tool_endpoint_rejects_unknown_command() -> None:
    async def run() -> None:
        client = await _create_client(ProjectCommandAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)
            await _enter_act_mode(client, session_id, goal="project import requires approval")

            response = await client.post(
                "/ui/api/tools/project",
                headers={"X-Slavik-Session": session_id},
                json={"command": "drop_db", "args": ""},
            )
            assert response.status == 400
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "invalid_request_error"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_project_github_import_requires_approval() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)
            await _enter_act_mode(client, session_id, goal="project import requires approval")

            response = await client.post(
                "/ui/api/tools/project",
                headers={"X-Slavik-Session": session_id},
                json={
                    "command": "github_import",
                    "args": "https://github.com/example/repo",
                },
            )
            assert response.status == 200
            payload = await response.json()
            approval_request = payload.get("approval_request")
            assert isinstance(approval_request, dict)
            required_categories = approval_request.get("required_categories")
            assert isinstance(required_categories, list)
            assert "NETWORK_RISK" in required_categories
            assert "EXEC_ARBITRARY" in required_categories
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_project_github_import_runs_after_approval(monkeypatch, tmp_path) -> None:
    async def fake_clone(**kwargs):
        del kwargs
        return True, "ok"

    monkeypatch.setattr("server.http_api._clone_github_repository", fake_clone)
    monkeypatch.setattr(
        "server.http_api._resolve_github_target",
        lambda repo_url, **kwargs: (tmp_path / "repo", "github/example/repo"),
    )
    monkeypatch.setattr(
        "server.http_api._index_imported_project",
        lambda relative_path, **kwargs: (True, f"Code=1, Docs=1 ({relative_path})", None),
    )
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            assert session_id
            await _select_local_model(client, session_id)
            await _enter_act_mode(client, session_id, goal="project import after approval")

            approve_resp = await client.post(
                "/slavik/approve-session",
                headers={"Authorization": "Bearer admin-secret"},
                json={
                    "session_id": session_id,
                    "categories": ["NETWORK_RISK", "EXEC_ARBITRARY"],
                },
            )
            assert approve_resp.status == 200

            response = await client.post(
                "/ui/api/tools/project",
                headers={"X-Slavik-Session": session_id},
                json={
                    "command": "github_import",
                    "args": "https://github.com/example/repo",
                },
            )
            assert response.status == 200
            payload = await response.json()
            assert payload.get("lane") == "workspace"
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages == []
            workspace_messages = payload.get("workspace_messages")
            assert isinstance(workspace_messages, list)
            assert workspace_messages
            last_message = workspace_messages[-1]
            assert isinstance(last_message, dict)
            content = last_message.get("content")
            assert isinstance(content, str)
            assert "GitHub import completed" in content
            assert "Code=1, Docs=1" in content
            assert payload.get("github_import") == {
                "cloned": True,
                "indexed": True,
                "index_error_code": None,
            }
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_browse_lists_directories_in_sandbox(tmp_path) -> None:
    sandbox_root = tmp_path / "sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    project_a = sandbox_root / "project-a"
    project_a.mkdir(parents=True, exist_ok=True)
    project_b = sandbox_root / "project-b"
    project_b.mkdir(parents=True, exist_ok=True)
    (sandbox_root / "readme.txt").write_text("hello", encoding="utf-8")
    (project_a / "main.py").write_text("print(1)", encoding="utf-8")
    empty_dir = sandbox_root / "empty-dir"
    empty_dir.mkdir(parents=True, exist_ok=True)

    async def run() -> None:
        app = create_app(
            agent=None,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(sandbox_root))

            browse_resp = await client.get(
                "/ui/api/workspace/browse",
                headers={"X-Slavik-Session": session_id},
            )
            assert browse_resp.status == 200
            browse_payload = await browse_resp.json()
            assert browse_payload.get("path") == str(sandbox_root)
            entries = browse_payload.get("entries")
            assert isinstance(entries, list)
            entry_names = [e["name"] for e in entries]
            assert "project-a" in entry_names
            assert "project-b" in entry_names
            assert "empty-dir" in entry_names
            assert "readme.txt" not in entry_names
            for entry in entries:
                assert not entry["name"].startswith(".")
            assert browse_payload.get("truncated") is False
            parent = browse_payload.get("parent")
            assert isinstance(parent, str) or parent is None

            breadcrumbs = browse_payload.get("breadcrumbs")
            assert isinstance(breadcrumbs, list)
            assert len(breadcrumbs) >= 1

            sub_resp = await client.get(
                "/ui/api/workspace/browse?path=project-a",
                headers={"X-Slavik-Session": session_id},
            )
            assert sub_resp.status == 200
            sub_payload = await sub_resp.json()
            assert sub_payload.get("path") == str(project_a)
            sub_entries = sub_payload.get("entries")
            assert isinstance(sub_entries, list)
            assert sub_entries == []
            assert sub_payload.get("parent") == str(sandbox_root)
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_browse_rejects_outside_sandbox() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            browse_resp = await client.get(
                "/ui/api/workspace/browse?path=/etc",
                headers={"X-Slavik-Session": session_id},
            )
            assert browse_resp.status == 400
            browse_payload = await browse_resp.json()
            error = browse_payload.get("error")
            assert isinstance(error, dict)
            message = error.get("message")
            assert isinstance(message, str)
            assert "разрешённой области" in message or "sandbox" in message.lower()
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_browse_rejects_symlink_escape(tmp_path) -> None:
    sandbox_root = tmp_path / "sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True, exist_ok=True)
    symlink_target = sandbox_root / "escape-link"
    symlink_target.symlink_to(outside_dir)

    async def run() -> None:
        app = create_app(
            agent=None,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        server = TestServer(app)
        client = TestClient(server, headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(sandbox_root))

            browse_resp = await client.get(
                "/ui/api/workspace/browse",
                headers={"X-Slavik-Session": session_id},
            )
            assert browse_resp.status == 200
            browse_payload = await browse_resp.json()
            entries = browse_payload.get("entries")
            assert isinstance(entries, list)
            entry_names = [e["name"] for e in entries]
            assert "escape-link" not in entry_names
        finally:
            await client.close()

    asyncio.run(run())


def test_browse_directories_respects_max_entries(tmp_path) -> None:
    sandbox_root = tmp_path / "sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    for idx in range(250):
        (sandbox_root / f"dir-{idx:03d}").mkdir(parents=True, exist_ok=True)

    from server.http.common.workspace_paths import browse_directories

    result = browse_directories(
        str(sandbox_root),
        policy_profile="yolo",
        workspace_root=sandbox_root,
        max_entries=50,
    )
    entries = result["entries"]
    assert len(entries) == 50
    assert result["truncated"] is True


def test_browse_directories_index_policy_rejects_home(monkeypatch, tmp_path) -> None:
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir(parents=True, exist_ok=True)
    inside_home = fake_home / "projects"
    inside_home.mkdir(parents=True, exist_ok=True)
    outside_home = tmp_path / "outside-home"
    outside_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("server.http.common.workspace_paths.Path.home", lambda: fake_home)

    from server.http.common.workspace_paths import browse_directories

    try:
        browse_directories(
            str(inside_home),
            policy_profile="index",
            workspace_root=fake_home,
        )
        raise AssertionError("index policy must reject home subtree")
    except ValueError as exc:
        assert "домашней директории" in str(exc)

    result = browse_directories(
        str(outside_home),
        policy_profile="index",
        workspace_root=tmp_path,
    )
    assert result["path"] == str(outside_home)


def test_ui_completed_process_failure_preserves_diagnostics() -> None:
    class FailedProcessAgent(WorkspaceDecisionAgent):
        def call_tool(self, name, args=None, raw_input=None):
            if name in {"workspace_run", "workspace_terminal_run"}:
                return ToolResult.failure(
                    "Команда завершилась с кодом 7.",
                    data={
                        "output": "before failure\n",
                        "stderr": "critical error\n",
                        "exit_code": 7,
                    },
                )
            return super().call_tool(name, args, raw_input)

    async def run() -> None:
        client = await _create_client(FailedProcessAgent())
        try:
            status = await (await client.get("/ui/api/status")).json()
            await client.server.app["ui_hub"].set_session_workflow(status["session_id"], mode="act")
            for endpoint, args in [
                ("run", {"path": "result.py"}),
                ("terminal/run", {"command": "pwd"}),
            ]:
                response = await client.post(
                    f"/ui/api/workspace/{endpoint}",
                    headers={"X-Slavik-Session": status["session_id"]},
                    json=args,
                )
                assert response.status == 200
                payload = await response.json()
                assert payload["ok"] is False
                assert payload["exit_code"] == 7
                assert payload["stdout"] == "before failure\n"
                assert payload["stderr"] == "critical error\n"
                assert "7" in payload["error"]
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_workspace_git_observation_without_selected_model(tmp_path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()

    async def run() -> None:
        app = create_app(
            agent=None,
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token=TEST_API_TOKEN, browser_auth_mode="token"),
        )
        calls = []

        def observe(selected, principal, session):
            calls.append((selected, principal, session))
            return {
                "ok": True,
                "error": None,
                "branch": "main",
                "write_available": False,
                "diff": "-old\n+new",
            }

        app["workspace_git_observer"] = observe
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            status = await (await client.get("/ui/api/status")).json()
            session = status["session_id"]
            hub: UIHub = app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            headers = {"X-Slavik-Session": session}
            response = await client.get("/ui/api/workspace/git/status", headers=headers)
            assert response.status == 200
            assert (await response.json())["diff"] == "-old\n+new"
            response = await client.get("/ui/api/workspace/git-diff", headers=headers)
            assert response.status == 200
            assert (await response.json())["diff"] == "-old\n+new"
            assert len(calls) == 2
            assert all(call[0] == root and call[1] and call[2] == session for call in calls)
        finally:
            await client.close()

    asyncio.run(run())
