"""Bounded lock registries (slice 80).

Run locks (agent provider) and per-profile browser creation locks
were registered strongly for the process lifetime: one entry per
distinct session scope / browser profile ever seen, so churn grew
both registries without bound. The registries now hold weak values:
a holder or waiter keeps a strong reference through the frame it
acquires and releases with, so identity and mutual exclusion are
preserved exactly while the lock instance can still be acquired,
and an idle lock with no references dies together with its entry.
"""

from __future__ import annotations

import asyncio
import gc
import threading

from core.browser_service import BrowserService
from server.agent_provider import AgentScope, ScopedAgentProvider


def _provider() -> ScopedAgentProvider[object]:
    return ScopedAgentProvider(factory=lambda _scope, _config: object())


def test_agent_run_locks_bounded_under_scope_churn() -> None:
    provider = _provider()
    held_scope = AgentScope(principal_id="owner", session_id="held")
    held = provider.lock_for(held_scope)
    for index in range(2000):
        provider.lock_for(AgentScope(principal_id="owner", session_id=f"churn-{index}"))
    gc.collect()
    # Only the lock somebody still references stays registered.
    assert len(provider._locks) == 1
    assert provider.lock_for(held_scope) is held


def test_agent_run_lock_identity_survives_await_before_acquire() -> None:
    """The race the strong registry protected against: a caller may
    await between lock_for() and acquiring. Its reference keeps the
    entry alive, so a second caller gets the same instance."""
    provider = _provider()
    scope = AgentScope(principal_id="owner", session_id="s1")

    async def run() -> None:
        first = provider.lock_for(scope)
        await asyncio.sleep(0)
        assert provider.lock_for(scope) is first
        async with first:
            assert provider.lock_for(scope) is first
            assert first.locked()

    asyncio.run(run())
    gc.collect()
    assert len(provider._locks) == 0
    # A later caller gets a fresh, unlocked lock for the same scope.
    assert not provider.lock_for(scope).locked()


def test_agent_run_lock_waiter_shares_the_held_instance() -> None:
    provider = _provider()
    scope = AgentScope(principal_id="owner", session_id="s1")

    async def run() -> None:
        held = provider.lock_for(scope)
        await held.acquire()
        entered = asyncio.Event()
        seen: list[asyncio.Lock] = []

        async def waiter() -> None:
            lock = provider.lock_for(scope)
            seen.append(lock)
            async with lock:
                entered.set()

        task = asyncio.create_task(waiter())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert seen == [held]
        assert not entered.is_set()
        held.release()
        await asyncio.wait_for(task, timeout=5)
        assert entered.is_set()

    asyncio.run(run())
    gc.collect()
    assert len(provider._locks) == 0


def test_static_provider_shared_lock_is_not_registered() -> None:
    provider = ScopedAgentProvider.from_instance(object(), principal_id="owner")
    lock = provider.lock_for(AgentScope(principal_id="owner", session_id="any"))
    assert provider.lock_for(AgentScope(principal_id="owner", session_id="other")) is lock
    assert len(provider._locks) == 0


def _browser_service() -> BrowserService:
    return BrowserService(backend_factory=lambda _profile: None)  # type: ignore[arg-type,return-value]


def test_browser_creation_locks_bounded_under_profile_churn() -> None:
    service = _browser_service()
    held = service._creation_lock(("owner", "held"))
    for index in range(2000):
        service._creation_lock(("owner", f"churn-{index}"))
    gc.collect()
    assert len(service._creation_locks) == 1
    assert service._creation_lock(("owner", "held")) is held


def test_browser_creation_lock_waiter_and_reentry_share_instance() -> None:
    service = _browser_service()
    key = ("owner", "profile")
    held = service._creation_lock(key)
    held.acquire()
    entered = threading.Event()
    seen: list[threading.RLock] = []

    def waiter() -> None:
        lock = service._creation_lock(key)
        seen.append(lock)
        with lock:
            entered.set()

    thread = threading.Thread(target=waiter)
    thread.start()
    thread.join(timeout=0.2)
    assert seen == [held]
    assert not entered.is_set()
    held.release()
    thread.join(timeout=5)
    assert entered.is_set()

    # Re-entrant creation (factory re-entering handle() for the same
    # profile on the same thread) still resolves to the same RLock.
    outer = service._creation_lock(key)
    with outer:
        assert service._creation_lock(key) is outer
        with service._creation_lock(key):
            pass
    del held, outer
    seen.clear()
    gc.collect()
    assert len(service._creation_locks) == 0
