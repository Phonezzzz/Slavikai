from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from core.desktop_policy import DesktopApprovalRule, DesktopApprovalScope
from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess
from llm.types import ModelConfig
from server.agent_provider import AgentScope
from server.http.common import bounded_auto_scope as module
from server.http.common.approval_store import SessionApprovalStore
from server.http.common.chat_cancellation import ActiveChatGeneration, ChatCancellationRegistry
from server.http.common.request_identity import RequestIdentity
from server.http.common.runtime_model_state import RuntimeModelStateStore
from server.ui_hub import UIHub
from server.ui_session_storage import SQLiteUISessionStorage
from shared.task_run import RunScope

CONFIG = ModelConfig(
    provider="deepseek",
    model="deepseek-flash",
    context_limit_tokens=1_048_576,
    context_limit_source="verified_capability",
    input_budget_chars=65_536,
    max_tokens=4096,
)
SECURITY = ({"safe_mode": True, "workspace_read": True}, {"profile": "sandbox"})


class Fixture:
    def __init__(self, tmp_path):
        self.lock = asyncio.Lock()
        self.registry = ChatCancellationRegistry(lock=self.lock)
        self.hub = UIHub(storage=SQLiteUISessionStorage(tmp_path / "ui.db"), lock=self.lock)
        self.model = RuntimeModelStateStore(CONFIG)
        self.approvals = SessionApprovalStore()
        self.owner = "fixture-owner"
        self.pool = ManagedWorkspacePool(tmp_path / "workspaces", protected_root=tmp_path)
        self.workspace = self.pool.for_principal(self.owner)
        self.security = SECURITY

    async def start(self):
        session = await self.hub.create_session(self.owner)
        self.scope = RunScope(self.owner, session)
        self.identity = RequestIdentity(self.owner, "owner", "bearer")
        self.access = WorkspaceAccess(self.workspace, self.owner, session)
        self.incarnation = await self.hub.capture_owned_session_incarnation(session, self.owner)
        await self.hub.set_session_model(session, CONFIG.provider, CONFIG.model)
        await self.model.set_session_override(session, CONFIG)
        await self.hub.set_session_workflow(session, mode="auto")
        await self.hub.set_workspace_root(session, str(self.workspace.root))
        await self.hub.append_message(
            session,
            self.hub.create_message(role="user", content="synthetic", lane="chat"),
            principal_id=self.owner,
            expected_incarnation=self.incarnation,
        )
        self.generation = await self.registry.start(session_id=session, stream_id="fixture-stream")
        return self

    async def load_security(self):
        return self.security

    async def capture(self, **overrides):
        args = {
            "hub": self.hub,
            "registry": self.registry,
            "identity": self.identity,
            "owner_principal": lambda: self.owner,
            "scope": self.scope,
            "incarnation": self.incarnation,
            "generation": self.generation,
            "runtime_state": self.model,
            "expected_config": CONFIG,
            "approval_store": self.approvals,
            "workspace_pool": self.pool,
            "workspace_access": self.access,
            "load_effective_security": self.load_security,
            "expected_security": SECURITY,
        }
        args.update(overrides)
        return await module.capture_bounded_auto_scope(**args)


def test_same_owned_scope_and_worker_recheck(tmp_path):
    async def run():
        f = await Fixture(tmp_path).start()
        proof = await f.capture()
        assert proof is not None
        assert await proof.is_current()
        assert proof.matches_owned_scope(f.scope, f.incarnation, f.workspace.root)
        assert not proof.matches_owned_scope(
            RunScope(f.scope.principal_id, "other"), f.incarnation, f.workspace.root
        )
        assert not proof.matches_owned_scope(
            RunScope("foreign", f.scope.session_id), f.incarnation, f.workspace.root
        )
        assert not proof.matches_owned_scope(f.scope, "different-incarnation", f.workspace.root)
        assert not proof.matches_owned_scope(f.scope, f.incarnation, tmp_path)
        assert proof.current_from_worker() is False  # cannot block owner loop
        assert await asyncio.to_thread(proof.current_from_worker)

        # The actual official transport uses a worker-local async loop;
        # that loop is not the Hub owner and must marshal back too.
        async def worker_loop():
            return proof.current_from_worker()

        assert await asyncio.to_thread(lambda: asyncio.run(worker_loop()))
        await f.registry.request_cancel(f.scope.session_id, f.generation.stream_id)
        assert not await proof.is_current()
        assert not await asyncio.to_thread(proof.current_from_worker)

    asyncio.run(run())


@pytest.mark.parametrize(
    "change",
    [
        "root_aba",
        "mode_aba",
        "model_aba",
        "policy_aba",
        "grant",
        "desktop_grant",
        "decision",
        "security",
        "owner",
        "finish",
        "workspace_closed",
        "history",
        "erase",
    ],
)
def test_scope_changes_fail_closed(tmp_path, change):
    async def run():
        f = await Fixture(tmp_path).start()
        proof = await f.capture()
        assert proof is not None
        session = f.scope.session_id
        if change == "root_aba":
            await f.hub.set_workspace_root(session, None)
            await f.hub.set_workspace_root(session, str(f.workspace.root))
        elif change == "mode_aba":
            await f.hub.set_session_workflow(session, mode="ask")
            await f.hub.set_session_workflow(session, mode="auto")
        elif change == "model_aba":
            await f.model.set_session_override(session, replace(CONFIG, temperature=0.1))
            await f.model.set_session_override(session, CONFIG)
        elif change == "policy_aba":
            security = await f.hub.get_session_security_snapshot(session, principal_id=f.owner)
            next_security = await f.hub.compare_and_set_session_security(
                session, principal_id=f.owner, expected_revision=security.revision, profile="index"
            )
            await f.hub.compare_and_set_session_security(
                session,
                principal_id=f.owner,
                expected_revision=next_security.revision,
                profile="sandbox",
            )
        elif change == "grant":
            await f.approvals.approve(AgentScope(f.owner, session), {"EXEC_ARBITRARY"})
        elif change == "desktop_grant":
            await f.approvals.add_desktop_rule(
                AgentScope(f.owner, session),
                DesktopApprovalRule.create(
                    effect="allow",
                    source="session",
                    scope=DesktopApprovalScope(
                        tool="desktop_gui", action="click", target_pattern="fixture"
                    ),
                    subject_principal_id=f.owner,
                ),
            )
        elif change == "decision":
            await f.hub.set_session_decision(
                session, {"id": "fixture-pending", "status": "pending", "blocking": False}
            )
        elif change == "security":
            f.security = ({"safe_mode": True, "workspace_read": False}, {"profile": "sandbox"})
        elif change == "owner":
            f.owner = "different-owner"
        elif change == "finish":
            await f.registry.finish(f.generation)
            await f.registry.start(session_id=session, stream_id=f.generation.stream_id)
        elif change == "workspace_closed":
            f.pool.close()
        elif change == "history":
            await f.hub.append_message(
                session, f.hub.create_message(role="user", content="new fixture", lane="chat")
            )
        else:
            assert await f.hub.delete_session(session)
        assert not await proof.is_current()

    asyncio.run(run())


@pytest.mark.parametrize(
    "case",
    ["imitation", "foreign", "local", "wrong_lock", "no_override", "decision", "extra_grant"],
)
def test_unqualified_initial_scope_is_not_proof(tmp_path, case):
    async def run():
        f = await Fixture(tmp_path).start()
        overrides = {}
        if case == "imitation":
            overrides["generation"] = ActiveChatGeneration(
                f.scope.session_id, f.generation.stream_id, asyncio.Event(), asyncio.Event()
            )
        elif case == "foreign":
            overrides["identity"] = RequestIdentity("foreign", "owner", "bearer")
        elif case == "local":
            overrides["identity"] = RequestIdentity(f.owner, "owner", "local")
        elif case == "wrong_lock":
            overrides["registry"] = ChatCancellationRegistry()
        elif case == "no_override":
            await f.model.clear_session_override(f.scope.session_id)
        elif case == "decision":
            await f.hub.set_session_decision(
                f.scope.session_id, {"id": "fixture", "status": "executing"}
            )
        else:
            await f.approvals.approve(AgentScope(f.owner, f.scope.session_id), {"EXEC_ARBITRARY"})
        assert await f.capture(**overrides) is None

    asyncio.run(run())


def test_worker_timeout_is_fail_closed(tmp_path, monkeypatch):
    async def run():
        f = await Fixture(tmp_path).start()
        proof = await f.capture()
        assert proof is not None

        async def late():
            await asyncio.sleep(10)
            return SECURITY

        # The proof retains the same reader object; a service becoming slow
        # is represented by a closure whose delay changes after capture.
        state = [False]

        async def read():
            return await late() if state[0] else SECURITY

        proof = await f.capture(load_effective_security=read)
        assert proof is not None
        monkeypatch.setattr(module, "MAX_CURRENT_CHECK_SECONDS", 0.05)
        state[0] = True
        assert not await asyncio.to_thread(proof.current_from_worker)

    asyncio.run(run())


def test_product_enrollment_rejects_mismatched_owned_proof_and_metadata(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from config.api_keys import capture_saved_deepseek_key, save_api_keys
    from core.task_run_storage import TaskRunStore
    from llm.bounded_deepseek_enrollment import VerifiedBoundedMetadata
    from llm.diagnostic_deepseek_auto import DiagnosticRefused
    from server.http.common import bounded_deepseek_product as product

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "key-fixture.json"
    save_api_keys({"deepseek": "synthetic-bound-key"}, path=path)
    key = capture_saved_deepseek_key(path=path, legacy_path=tmp_path / "absent.json")

    async def run():
        f = await Fixture(tmp_path).start()
        proof = await f.capture()
        other_proof = await f.capture()
        assert proof is not None and other_proof is not None and other_proof is not proof
        metadata = product.BoundedProductMetadata(
            VerifiedBoundedMetadata(
                key.revision,
                "a" * 64,
                "b" * 64,
                datetime.now(UTC) + timedelta(seconds=60),
                key,
                proof.current_from_worker,
            ),
            proof,
        )
        store = TaskRunStore(tmp_path / "runs.db")
        owned = store.admit(
            f.scope, request_key="owned", goal="fixture", mode="auto", request_fingerprint="a" * 64
        )
        foreign = store.admit(
            RunScope("foreign", f.scope.session_id),
            request_key="foreign",
            goal="fixture",
            mode="auto",
            request_fingerprint="b" * 64,
        )
        for candidate, incarnation, root, supplied in (
            (foreign, f.incarnation, f.workspace.root, metadata),
            (owned, "not-current", f.workspace.root, metadata),
            (owned, f.incarnation, tmp_path, metadata),
            (
                owned,
                f.incarnation,
                f.workspace.root,
                product.BoundedProductMetadata(metadata.observed, other_proof),
            ),
        ):
            with pytest.raises(DiagnosticRefused):
                await product.enroll_bounded_run(
                    proof=proof,
                    metadata=supplied,
                    store=store,
                    run=candidate,
                    incarnation=incarnation,
                    config=CONFIG,
                    root=root,
                )
            assert (
                store.run_provider_budget_status(candidate.scope, candidate.task_run_id)["status"]
                == "not_enrolled"
            )
        await product.enroll_bounded_run(
            proof=proof,
            metadata=metadata,
            store=store,
            run=owned,
            incarnation=f.incarnation,
            config=CONFIG,
            root=f.workspace.root,
        )
        second = store.admit(
            f.scope, request_key="second", goal="fixture", mode="auto", request_fingerprint="c" * 64
        )
        with pytest.raises(DiagnosticRefused):
            await product.enroll_bounded_run(
                proof=proof,
                metadata=metadata,
                store=store,
                run=second,
                incarnation=f.incarnation,
                config=CONFIG,
                root=f.workspace.root,
            )
        assert (
            store.run_provider_budget_status(second.scope, second.task_run_id)["status"]
            == "not_enrolled"
        )

    asyncio.run(run())
