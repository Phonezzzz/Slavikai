"""Read-only, fail-closed current-scope proof for an owned bounded Web run.

This is not a grant, provider/funding proof or transaction across stores.
The caller captures after actual admission/source append and session override.
UIHub's shared lock gives a coherent Hub/generation cut; runtime-model and
workspace revisions and repeated current-state reads fence stale context.
Legacy category/decision stores do not prove transient ABA. A bounded read-only
run consumes no category or Desktop grant and requires no unresolved decision.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess
from llm.types import ModelConfig
from server.agent_provider import AgentScope
from server.http.common.approval_store import SessionApprovalStore
from server.http.common.chat_cancellation import ActiveChatGeneration, ChatCancellationRegistry
from server.http.common.request_identity import RequestIdentity
from server.http.common.runtime_model_state import RuntimeModelStateStore
from server.ui_hub import BoundedAutoHubState, BoundedAutoPublication, UIHub
from shared.models import JSONValue
from shared.task_run import RunScope
from shared.workspace_binding import WorkspaceBinding

MAX_CURRENT_CHECK_SECONDS = 2.0
SecurityState = tuple[dict[str, bool], dict[str, JSONValue]]
SecurityReader = Callable[[], Awaitable[SecurityState]]
EffectiveSecurity = tuple[tuple[tuple[str, bool], ...], str]


def _security(state: SecurityState) -> EffectiveSecurity:
    tools, policy = state
    if (
        type(tools) is not dict
        or not all(type(k) is str and type(v) is bool for k, v in tools.items())
        or tools.get("safe_mode") is not True
        or type(policy) is not dict
        or set(policy) != {"profile"}
        or policy.get("profile") not in ("sandbox", "index")
    ):
        raise ValueError("Bounded scope security unavailable")
    profile = policy["profile"]
    assert isinstance(profile, str)
    return tuple(sorted(tools.items())), profile


@dataclass(frozen=True)
class _Snapshot:
    hub: BoundedAutoHubState
    model_revision: int
    workspace: WorkspaceBinding
    security: EffectiveSecurity


@dataclass(frozen=True)
class _Inputs:
    hub: UIHub
    registry: ChatCancellationRegistry
    identity: RequestIdentity = field(repr=False)
    owner_principal: Callable[[], str | None] = field(repr=False)
    scope: RunScope
    incarnation: str
    generation: ActiveChatGeneration = field(repr=False)
    runtime_state: RuntimeModelStateStore
    expected_config: ModelConfig = field(repr=False)
    approval_store: SessionApprovalStore
    workspace_pool: ManagedWorkspacePool
    workspace_access: WorkspaceAccess = field(repr=False)
    load_effective_security: SecurityReader = field(repr=False)
    expected_security: EffectiveSecurity

    def owner_current(self) -> bool:
        return (
            type(self.identity) is RequestIdentity
            and self.identity.role == "owner"
            and self.identity.auth_method in {"bearer", "cookie", "cloudflare_access"}
            and self.identity.principal_id == self.scope.principal_id
            and self.owner_principal() == self.scope.principal_id
        )

    async def hub_state(self) -> BoundedAutoHubState | None:
        return await self.hub.capture_owned_bounded_auto_state(
            self.scope,
            expected_incarnation=self.incarnation,
            registry=self.registry,
            generation=self.generation,
        )

    async def no_grants(self) -> bool:
        agent_scope = AgentScope(self.scope.principal_id, self.scope.session_id)
        return not await self.approval_store.get_categories(
            agent_scope
        ) and not await self.approval_store.get_desktop_rules(agent_scope)

    def workspace(self, selected: str | None) -> WorkspaceBinding | None:
        access = self.workspace_access
        if (
            type(access) is not WorkspaceAccess
            or type(self.workspace_pool) is not ManagedWorkspacePool
            or access.principal_id != self.scope.principal_id
            or access.session_id != self.scope.session_id
            or not self.workspace_pool.owns(access.principal_id, access.workspace)
            or access.workspace.root != self.workspace_pool.expected_root(access.principal_id)
            # Do not call a root resolver which might create fallback roots.
            # Only the actual owned managed root, or its default selection.
            or (selected is not None and Path(selected) != access.workspace.root)
        ):
            return None
        binding = access.bind()
        return binding if self.workspace_pool.owns(access.principal_id, access.workspace) else None

    async def capture(self) -> _Snapshot | None:
        if (
            not self.owner_current()
            or type(self.expected_config) is not ModelConfig
            or self.expected_config.api_key is not None
            or self.expected_config.base_url is not None
            or self.expected_config.extra_headers
            or type(self.runtime_state) is not RuntimeModelStateStore
            or type(self.approval_store) is not SessionApprovalStore
        ):
            return None
        first = await self.hub_state()
        if first is None or (first.provider, first.model) != (
            self.expected_config.provider,
            self.expected_config.model,
        ):
            return None
        # The existing session selection must have installed its exact
        # override. A global fallback cannot silently become the proof.
        revision = await self.runtime_state.get_session_revision(self.scope.session_id)
        if (
            await self.runtime_state.get_session_override(self.scope.session_id)
            != self.expected_config
        ):
            return None
        if not await self.no_grants():
            return None
        security = _security(await self.load_effective_security())
        if security != self.expected_security or security[1] != first.profile:
            return None
        workspace = await asyncio.to_thread(self.workspace, first.selected_root)
        if workspace is None:
            return None
        # Sandwich reads across independent stores; this is a current proof
        # sample, not a linearizable multi-store snapshot or wire permit.
        if (
            security != _security(await self.load_effective_security())
            or not await self.no_grants()
            or workspace != await asyncio.to_thread(self.workspace, first.selected_root)
            or await self.runtime_state.get_session_override(self.scope.session_id)
            != self.expected_config
            or await self.runtime_state.get_session_revision(self.scope.session_id) != revision
            or await self.hub_state() != first
            or not self.owner_current()
        ):
            return None
        return _Snapshot(first, revision, workspace, security)


@dataclass(frozen=True)
class BoundedAutoScopeProof:
    """Opaque process-local scope proof. Nothing here authorizes provider use."""

    _inputs: _Inputs = field(repr=False)
    _snapshot: _Snapshot = field(repr=False)
    _loop: asyncio.AbstractEventLoop = field(repr=False, compare=False)

    def matches_owned_scope(self, scope: RunScope, incarnation: str, root: Path) -> bool:
        """Immutable identity check only; current proof and authorization remain separate."""
        return (
            type(scope) is RunScope
            and scope == self._inputs.scope == self._snapshot.hub.scope
            and incarnation == self._inputs.incarnation == self._snapshot.hub.incarnation
            and isinstance(root, Path)
            and root.is_absolute()
            and root == self._inputs.workspace_access.workspace.root
        )

    def final_publication(self) -> BoundedAutoPublication:
        """Exact Hub snapshot/generation for the separate locked final commit."""
        return BoundedAutoPublication(
            self._snapshot.hub, self._inputs.registry, self._inputs.generation
        )

    async def is_current(self) -> bool:
        """Owning-loop read. Cancellation is not swallowed."""
        if asyncio.get_running_loop() is not self._loop:
            return False
        try:
            async with asyncio.timeout(MAX_CURRENT_CHECK_SECONDS):
                return await self._inputs.capture() == self._snapshot
        except Exception:
            return False

    def current_from_worker(self) -> bool:
        """Bounded worker-to-loop read; never block the owning event loop."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop or self._loop.is_closed() or not self._loop.is_running():
            return False
        coroutine = self.is_current()
        try:
            future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        except Exception:
            coroutine.close()
            return False
        try:
            return future.result(timeout=MAX_CURRENT_CHECK_SECONDS)
        except Exception:
            future.cancel()
            return False


async def capture_bounded_auto_scope(
    *,
    hub: UIHub,
    registry: ChatCancellationRegistry,
    identity: RequestIdentity,
    owner_principal: Callable[[], str | None],
    scope: RunScope,
    incarnation: str,
    generation: ActiveChatGeneration,
    runtime_state: RuntimeModelStateStore,
    expected_config: ModelConfig,
    approval_store: SessionApprovalStore,
    workspace_pool: ManagedWorkspacePool,
    workspace_access: WorkspaceAccess,
    load_effective_security: SecurityReader,
    expected_security: SecurityState,
) -> BoundedAutoScopeProof | None:
    """Trusted composition only; no model/client fields establish authority."""
    loop = asyncio.get_running_loop()
    try:
        inputs = _Inputs(
            hub,
            registry,
            identity,
            owner_principal,
            scope,
            incarnation,
            generation,
            runtime_state,
            expected_config,
            approval_store,
            workspace_pool,
            workspace_access,
            load_effective_security,
            _security(expected_security),
        )
        async with asyncio.timeout(MAX_CURRENT_CHECK_SECONDS):
            snapshot = await inputs.capture()
        if snapshot is None:
            return None
        return BoundedAutoScopeProof(inputs, snapshot, loop)
    except Exception:
        return None
