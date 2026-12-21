from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from llm.types import ModelConfig, is_chatgpt_plan_provider

# Revisions double as drop tombstones: dropping a session bumps its
# revision so an operation that captured the old value cannot match
# a recreated session by ABA. The registry is bounded (live sessions
# are capped far below this); the oldest tombstones are forgotten
# first, the same bounded-horizon trade-off as artifact tombstones.
MAX_SESSION_MODEL_REVISIONS = 4096


class RuntimeModelStateStore:
    """Server-owned runtime model state.

    Persisted config remains the durable source for cold-start hydration only.
    Runtime active model state lives here and will become the future source of
    truth for request-time model resolution.
    """

    def __init__(self, global_main: ModelConfig | None = None) -> None:
        self._global_main = (
            None
            if global_main is not None and is_chatgpt_plan_provider(global_main.provider)
            else global_main
        )
        self._session_overrides: dict[str, ModelConfig] = {}
        self._session_revisions: dict[str, int] = {}
        self._lock = asyncio.Lock()

    def peek_global_main(self) -> ModelConfig | None:
        return self._global_main

    async def get_global_main(self) -> ModelConfig | None:
        async with self._lock:
            return self._global_main

    async def set_global_main(self, main: ModelConfig | None) -> None:
        if main is not None and is_chatgpt_plan_provider(main.provider):
            raise ValueError("ChatGPT subscription is available only for an owner session.")
        async with self._lock:
            self._global_main = main

    async def get_session_override(self, session_id: str) -> ModelConfig | None:
        normalized = _normalize_session_id(session_id)
        if normalized is None:
            return None
        async with self._lock:
            return self._session_overrides.get(normalized)

    async def get_session_revision(self, session_id: str) -> int:
        async with self._lock:
            return self._session_revisions.get(session_id.strip(), 0)

    async def set_session_override(self, session_id: str, main: ModelConfig | None) -> None:
        normalized = _normalize_session_id(session_id)
        if normalized is None:
            return
        async with self._lock:
            self._set_session_override_locked(normalized, main)

    def set_session_override_now(self, session_id: str, main: ModelConfig | None) -> None:
        """Synchronous override commit for a caller's lock section.

        The model switch binds its hub mutation to the verified
        incarnation under the hub lock and commits the runtime
        override inside that same section, so a successor cannot
        be installed between the incarnation check and the
        override write. Async methods mutate without an await
        inside the store lock, so this cannot interleave inside
        one -- the same reasoning as ``drop_session_now``.
        """
        normalized = _normalize_session_id(session_id)
        if normalized is None:
            return
        self._set_session_override_locked(normalized, main)

    def _set_session_override_locked(self, normalized: str, main: ModelConfig | None) -> None:
        if self._session_overrides.get(normalized) != main:
            self._bump_revision_locked(normalized)
        if main is None:
            self._session_overrides.pop(normalized, None)
        else:
            self._session_overrides[normalized] = main

    async def clear_session_override(self, session_id: str) -> None:
        normalized = _normalize_session_id(session_id)
        if normalized is None:
            return
        await self.set_session_override(normalized, None)

    def drop_session_now(self, session_id: str) -> None:
        """Synchronous drop for the session-prune callback.

        Same reasoning as the approval store: the clear must land
        in the same lock section that drops the session, or a
        recreated/imported session under the same id inherits the
        previous incarnation's model override. The revision stays
        as a bounded tombstone (see MAX_SESSION_MODEL_REVISIONS).
        Async methods mutate without an await inside the lock, so
        this pop cannot interleave inside one.
        """
        normalized = _normalize_session_id(session_id)
        if normalized is None:
            return
        self._session_overrides.pop(normalized, None)
        self._bump_revision_locked(normalized)

    def _bump_revision_locked(self, normalized: str) -> None:
        revision = self._session_revisions.pop(normalized, 0) + 1
        self._session_revisions[normalized] = revision
        while len(self._session_revisions) > MAX_SESSION_MODEL_REVISIONS:
            self._session_revisions.pop(next(iter(self._session_revisions)))


class RuntimeModelResolver:
    """Resolve runtime main model with fixed precedence.

    Resolution order is:
    1. Session override
    2. Persisted session model
    3. Global runtime main model
    4. None
    """

    def __init__(
        self,
        store: RuntimeModelStateStore,
        *,
        load_session_model: Callable[[str], Awaitable[ModelConfig | None]] | None = None,
    ) -> None:
        self._store = store
        self._load_session_model = load_session_model

    async def resolve_main(self, session_id: str | None) -> ModelConfig | None:
        normalized = _normalize_session_id(session_id)
        if normalized is not None:
            session_override = await self._store.get_session_override(normalized)
            if session_override is not None:
                return session_override
            if self._load_session_model is not None:
                persisted_model = await self._load_session_model(normalized)
                if persisted_model is not None:
                    return persisted_model
        return await self._store.get_global_main()


def build_runtime_model_state_from_persisted(
    *,
    load_model_configs_fn: Callable[[], ModelConfig | None],
) -> RuntimeModelStateStore:
    """Hydrate global runtime state once at app startup."""

    try:
        global_main = load_model_configs_fn()
    except (ValueError, KeyError, TypeError, OSError):
        global_main = None
    return RuntimeModelStateStore(global_main=global_main)


def _normalize_session_id(session_id: str | None) -> str | None:
    if not isinstance(session_id, str):
        return None
    normalized = session_id.strip()
    if not normalized:
        return None
    return normalized
