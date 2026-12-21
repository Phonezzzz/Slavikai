from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from llm.types import ModelConfig
from server.observability import log_event

DEFAULT_AGENT_RETIREMENT_TIMEOUT_SECONDS = 5.0
# Lock registries are keyed by session scope and were never cleaned:
# session churn grew them without bound. Idle locks (unlocked, no
# waiters, no live agent for the scope) are evicted past this bound;
# a held or waited-on lock is never evicted, so mutual exclusion for
# live work is unchanged. Live sessions are capped far below this.
MAX_AGENT_SCOPE_LOCKS = 2048
logger = logging.getLogger("SlavikAI.AgentProvider")


@dataclass(frozen=True, slots=True)
class AgentScope:
    principal_id: str
    session_id: str

    def __post_init__(self) -> None:
        principal_id = self.principal_id.strip()
        session_id = self.session_id.strip()
        if not principal_id:
            raise ValueError("principal_id must be non-empty")
        if not session_id:
            raise ValueError("session_id must be non-empty")
        object.__setattr__(self, "principal_id", principal_id)
        object.__setattr__(self, "session_id", session_id)


@dataclass(slots=True)
class _AgentEntry[T]:
    agent: T
    borrowers: set[asyncio.Future[object]] = field(default_factory=set)
    idle: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.idle.set()


class StaticAgentPrincipalError(PermissionError):
    """A static (shared-instance) Agent was borrowed by a foreign principal.

    The static Agent carries construction-time roots and state (legacy
    memory/vectors DBs, fallback workspace and fs/image sandbox roots,
    fixed user_id) that belong to exactly one principal. Serving any
    other principal from it would silently share those legacy roots, so
    the borrow is refused explicitly instead. Multi-principal serving
    uses the scoped factory (``create_app(agent=None)``), which binds
    per-principal storage and fallback roots.
    """


@dataclass(frozen=True, slots=True)
class AgentApplyFailure:
    scope: AgentScope | None
    error: Exception


class ScopedAgentProvider[T]:
    """Владеет одним mutable Agent и lock на principal/session scope."""

    def __init__(
        self,
        *,
        factory: Callable[[AgentScope, ModelConfig | None], T],
        retirement_timeout_seconds: float = DEFAULT_AGENT_RETIREMENT_TIMEOUT_SECONDS,
    ) -> None:
        if retirement_timeout_seconds <= 0:
            raise ValueError("retirement_timeout_seconds must be positive")
        self._factory = factory
        self._agents: dict[AgentScope, _AgentEntry[T]] = {}
        self._locks: dict[AgentScope, asyncio.Lock] = {}
        self._creation_locks: dict[AgentScope, asyncio.Lock] = {}
        self._retirements: dict[asyncio.Task[None], _AgentEntry[T]] = {}
        self._retirement_timeout_seconds = retirement_timeout_seconds
        self._shared_entry: _AgentEntry[T] | None = None
        self._shared_lock: asyncio.Lock | None = None
        self._shared_principal_id: str | None = None
        self._closed = False

    @classmethod
    def from_instance(cls, agent: T, *, principal_id: str) -> ScopedAgentProvider[T]:
        """Static mode: one pre-built Agent bound to exactly one principal.

        ``principal_id`` is required: an unbound static Agent would be
        borrowable by every principal while carrying the construction
        principal's legacy roots and mutable state.
        """
        normalized = principal_id.strip()
        if not normalized:
            raise ValueError("principal_id must be non-empty")
        provider = cls(factory=lambda _scope, _config: agent)
        provider._shared_entry = _AgentEntry(agent)
        provider._shared_lock = asyncio.Lock()
        provider._shared_principal_id = normalized
        return provider

    @property
    def is_static(self) -> bool:
        return self._shared_entry is not None

    @property
    def static_principal_id(self) -> str | None:
        return self._shared_principal_id

    def assert_scope_allowed(self, scope: AgentScope) -> None:
        """Refuse a foreign principal before any state mutation.

        Handlers that admit/record work before borrowing the Agent
        (session creation, model binding, Run admission) call this
        first; the borrow itself re-checks as defense in depth.
        """
        if self._shared_entry is not None and scope.principal_id != self._shared_principal_id:
            raise StaticAgentPrincipalError(
                "Static agent is bound to another principal; "
                "multi-principal serving requires the scoped agent factory."
            )

    async def get_for_current_task(
        self,
        scope: AgentScope,
        main_config: ModelConfig | None,
    ) -> T:
        """Выдаёт Agent текущей task и удерживает его живым до завершения task."""
        if self._closed:
            raise RuntimeError("Agent provider is closed")
        if self._shared_entry is not None:
            self.assert_scope_allowed(scope)
            self._borrow_for_current_task(self._shared_entry)
            return self._shared_entry.agent
        creation_lock = self._creation_lock_for(scope)
        async with creation_lock:
            if self._closed:
                raise RuntimeError("Agent provider is closed")
            entry = self._agents.get(scope)
            if entry is None:
                entry = _AgentEntry(self._factory(scope, main_config))
                self._agents[scope] = entry
            self._borrow_for_current_task(entry)
            return entry.agent

    async def get_existing_for_current_task(self, scope: AgentScope) -> T | None:
        """Borrow the scoped owner for cleanup without model resolution or creation."""
        if self._closed:
            return None
        if self._shared_entry is not None:
            # Cleanup/decision paths probe for an existing agent: a
            # foreign principal simply has none here. Returning None
            # keeps session cleanup working without granting access to
            # the bound principal's agent or its legacy roots.
            if scope.principal_id != self._shared_principal_id:
                return None
            self._borrow_for_current_task(self._shared_entry)
            return self._shared_entry.agent
        creation_lock = self._creation_lock_for(scope)
        async with creation_lock:
            if self._closed:
                return None
            entry = self._agents.get(scope)
            if entry is None:
                return None
            self._borrow_for_current_task(entry)
            return entry.agent

    def lock_for(self, scope: AgentScope) -> asyncio.Lock:
        # Run locks are handed to callers that may await before
        # acquiring, so evicting an idle one races a holder of the
        # reference: two tasks could hold different locks for one
        # scope. They stay registered for the process lifetime
        # (one small lock per distinct scope ever seen); only the
        # internal creation locks below are bounded, because their
        # handout and acquire attempt never suspend in between.
        if self._shared_lock is not None:
            return self._shared_lock
        lock = self._locks.get(scope)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[scope] = lock
        return lock

    def _creation_lock_for(self, scope: AgentScope) -> asyncio.Lock:
        lock = self._creation_locks.get(scope)
        if lock is None:
            self._evict_idle_locks(self._creation_locks)
            lock = asyncio.Lock()
            self._creation_locks[scope] = lock
        return lock

    def _evict_idle_locks(self, locks: dict[AgentScope, asyncio.Lock]) -> None:
        # Creation locks only: every caller acquires immediately
        # after handout without suspending, so an unlocked lock
        # with no waiters has no reference holder about to acquire.
        if len(locks) < MAX_AGENT_SCOPE_LOCKS:
            return
        for scope, lock in list(locks.items()):
            if len(locks) < MAX_AGENT_SCOPE_LOCKS:
                return
            if scope in self._agents or lock.locked():
                continue
            waiters = getattr(lock, "_waiters", None)
            if waiters:
                continue
            locks.pop(scope, None)

    async def release(self, scope: AgentScope) -> None:
        if self._shared_entry is not None:
            return
        creation_lock = self._creation_lock_for(scope)
        async with creation_lock:
            entry = self._agents.pop(scope, None)
        if entry is None:
            return
        self._schedule_retirement(scope, entry)
        await asyncio.sleep(0)

    def schedule_release(self, scope: AgentScope) -> None:
        """Retire the scope's agent from a synchronous lifecycle callback.

        The entry is popped synchronously, in the same lock section
        that drops the session: deferring the pop to a task let a
        session recreated under the same id create a new agent that
        the stale release task then retired. Only the retirement
        (waiting for borrowers and the run lock) is scheduled.
        Creation paths mutate _agents without an await inside the
        creation lock, so this pop cannot interleave inside one.
        """
        if self._shared_entry is not None or self._closed:
            return
        entry = self._agents.pop(scope, None)
        if entry is None:
            return
        self._schedule_retirement(scope, entry)

    async def apply_to_existing(
        self, callback: Callable[[T], None]
    ) -> tuple[AgentApplyFailure, ...]:
        return await self.apply_to_existing_scoped(lambda agent, _scope: callback(agent))

    async def apply_to_existing_scoped(
        self, callback: Callable[[T, AgentScope], None]
    ) -> tuple[AgentApplyFailure, ...]:
        """Apply to each existing agent with its principal scope.

        Credential-bearing settings (embeddings key) must be resolved
        per agent principal, never broadcast to every scoped agent.
        The static agent reports its bound owner scope.
        """
        if self._shared_entry is not None:
            if self._shared_lock is None or self._shared_principal_id is None:
                raise RuntimeError("Static agent lock is unavailable")
            static_scope = AgentScope(
                principal_id=self._shared_principal_id, session_id="__static__"
            )
            async with self._shared_lock:
                try:
                    callback(self._shared_entry.agent, static_scope)
                except Exception as exc:  # noqa: BLE001
                    return (AgentApplyFailure(scope=None, error=exc),)
            return ()
        failures: list[AgentApplyFailure] = []
        retired: list[tuple[AgentScope, _AgentEntry[T]]] = []
        for scope, entry in list(self._agents.items()):
            async with self.lock_for(scope):
                if self._agents.get(scope) is not entry:
                    continue
                try:
                    callback(entry.agent, scope)
                except Exception as exc:  # noqa: BLE001
                    failures.append(AgentApplyFailure(scope=scope, error=exc))
                    if self._agents.get(scope) is entry:
                        self._agents.pop(scope, None)
                        retired.append((scope, entry))
        for scope, entry in retired:
            self._schedule_retirement(scope, entry)
        if retired:
            await asyncio.sleep(0)
        return tuple(failures)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._shared_entry is not None:
            if self._shared_lock is None:
                raise RuntimeError("Static agent lock is unavailable")
            self._schedule_entry_retirement(self._shared_entry, self._shared_lock)
            self._shared_entry = None
        for scope in list(self._agents):
            await self.release(scope)
        if self._retirements:
            snapshot = dict(self._retirements)
            _, pending = await asyncio.wait(
                tuple(snapshot),
                timeout=self._retirement_timeout_seconds,
            )
            if pending:
                # No count field in the allowlist; the deferred fact is
                # the record, the count stays in process state.
                log_event(
                    logger,
                    logging.WARNING,
                    "agent_provider.shutdown_deferred",
                    "Agent shutdown deferred for active retirements; owners remain retained",
                    component="agent_provider",
                    state="deferred",
                    reason_code="active_retirements",
                )

    def _borrow_for_current_task(self, entry: _AgentEntry[T]) -> None:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("Scoped agent requires an active asyncio task")
        if task in entry.borrowers:
            return
        if not entry.borrowers:
            entry.idle.clear()
        entry.borrowers.add(task)
        task.add_done_callback(lambda completed: self._return_borrower(entry, completed))

    @staticmethod
    def _return_borrower(
        entry: _AgentEntry[T],
        task: asyncio.Future[object],
    ) -> None:
        entry.borrowers.discard(task)
        if not entry.borrowers:
            entry.idle.set()

    def _schedule_retirement(
        self,
        scope: AgentScope,
        entry: _AgentEntry[T],
    ) -> None:
        self._schedule_entry_retirement(entry, self.lock_for(scope))

    def _schedule_entry_retirement(self, entry: _AgentEntry[T], run_lock: asyncio.Lock) -> None:
        current_task = asyncio.current_task()
        if current_task is not None:
            self._return_borrower(entry, current_task)
        retirement = asyncio.create_task(
            self._retire_entry(entry, run_lock),
            name="retire-agent",
        )
        self._retirements[retirement] = entry
        retirement.add_done_callback(self._retirement_done)

    def _retirement_done(self, task: asyncio.Task[None]) -> None:
        self._retirements.pop(task, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            log_event(
                logger,
                logging.ERROR,
                "agent_provider.retirement_failed",
                "Agent retirement failed",
                component="agent_provider",
                state="failed",
                reason_code="retirement_failed",
                exc=error,
            )

    async def _retire_entry(self, entry: _AgentEntry[T], run_lock: asyncio.Lock) -> None:
        await entry.idle.wait()
        async with run_lock:
            self._close_agent(entry.agent)

    @staticmethod
    def _close_agent(agent: T) -> None:
        close = getattr(agent, "close", None)
        if callable(close):
            close()
