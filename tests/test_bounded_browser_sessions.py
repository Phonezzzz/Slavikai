"""Bounded live browser sessions, process-wide (slice 88).

Agents are scoped per principal/session and each owns its own
BrowserService, so the cap must hold across service instances, not
just within one: every live session is a Chromium backend. A refused
creation starts no lease and no backend; live sessions are never
evicted; closing frees a slot and is itself never refused; a
stranded unconfirmed close keeps its slot.
"""

from __future__ import annotations

import gc
import threading
from pathlib import Path

import pytest

from core import browser_service
from core.browser_service import (
    MAX_LIVE_BROWSER_SESSIONS,
    BrowserProfile,
    BrowserService,
    BrowserSessionCapacityError,
)
from core.desktop_security import DesktopPathSecurity
from shared.models import ToolRequest, ToolResult
from tools.desktop_browser_tool import DesktopBrowserTool


@pytest.fixture(autouse=True)
def _reset_capacity():
    """Isolate the process-wide budget between tests.

    Production retains stranded slots until process end and live
    slots until close; a test failing before its cleanup must not
    cascade into every later test through the global counter.
    White-box reset, test process only.
    """
    yield
    gc.collect()
    with browser_service._stranded_lock:
        retained = list(browser_service._stranded_retained)
        browser_service._stranded_retained.clear()
    for _lease, slot in retained:
        if slot is not None:
            slot.release()
    with browser_service._capacity_lock:
        browser_service._capacity_used = 0


class FakeBackend:
    def __init__(self) -> None:
        self.closed = False
        self.requests: list[ToolRequest] = []

    def handle(self, request: ToolRequest) -> ToolResult:
        self.requests.append(request)
        if request.args.get("operation") == "close":
            self.closed = True
        return ToolResult.success({"operation": request.args.get("operation", "")})

    def close(self) -> None:
        self.closed = True


class FailingCloseBackend(FakeBackend):
    def close(self) -> None:
        raise RuntimeError("injected close failure")


def _profile(profile_id: str = "default", owner_id: str = "alice") -> BrowserProfile:
    return BrowserProfile(profile_id=profile_id, owner_id=owner_id)


def _request(operation: str = "snapshot") -> ToolRequest:
    return ToolRequest("desktop_browser", {"operation": operation})


def _fill(services: list[BrowserService]) -> None:
    for index in range(MAX_LIVE_BROWSER_SESSIONS):
        service = BrowserService(lambda _profile: FakeBackend())
        service.handle(_profile(owner_id=f"owner{index}"), _request())
        services.append(service)


def test_cap_holds_across_service_instances_and_refusal_starts_nothing() -> None:
    services: list[BrowserService] = []
    _fill(services)
    created: list[BrowserProfile] = []
    leases: list[BrowserProfile] = []

    def factory(profile: BrowserProfile) -> FakeBackend:
        created.append(profile)
        return FakeBackend()

    def lease_provider(profile: BrowserProfile) -> object:
        leases.append(profile)
        raise AssertionError("lease must not be taken on a capacity refusal")

    extra = BrowserService(factory, lease_provider=lease_provider)  # type: ignore[arg-type]
    with pytest.raises(BrowserSessionCapacityError):
        extra.handle(_profile(owner_id="late"), _request())
    assert created == []
    assert leases == []
    assert not extra.is_active(_profile(owner_id="late"))
    for service in services:
        service.close_all()


def test_cap_holds_across_profiles_in_one_service_and_existing_session_lives() -> None:
    service = BrowserService(lambda _profile: FakeBackend())
    for index in range(MAX_LIVE_BROWSER_SESSIONS):
        service.handle(_profile(profile_id=f"p{index}"), _request())
    with pytest.raises(BrowserSessionCapacityError):
        service.handle(_profile(profile_id="one-too-many"), _request())
    # An already-live session is never evicted and keeps serving.
    assert service.handle(_profile(profile_id="p0"), _request("tabs")).ok
    assert len(service.active_profiles()) == MAX_LIVE_BROWSER_SESSIONS
    service.close_all()


def test_close_frees_a_slot() -> None:
    services: list[BrowserService] = []
    _fill(services)
    services[0].close(_profile(owner_id="owner0"))
    extra = BrowserService(lambda _profile: FakeBackend())
    assert extra.handle(_profile(owner_id="late"), _request()).ok
    extra.close_all()
    for service in services[1:]:
        service.close_all()


def test_close_operation_is_never_refused_at_capacity() -> None:
    services: list[BrowserService] = []
    _fill(services)
    # Closing a live session through the close operation frees it.
    assert services[0].handle(_profile(owner_id="owner0"), _request("close")).ok
    # Closing an absent profile (temporary session) also succeeds at
    # a full budget instead of a capacity refusal.
    absent = BrowserService(lambda _profile: FakeBackend())
    assert absent.handle(_profile(owner_id="nobody"), _request("close")).ok
    for service in services[1:]:
        service.close_all()


def test_failed_creation_releases_the_slot() -> None:
    services: list[BrowserService] = []
    _fill(services)
    services[0].close(_profile(owner_id="owner0"))

    def broken_factory(_profile: BrowserProfile) -> FakeBackend:
        raise RuntimeError("injected factory failure")

    broken = BrowserService(broken_factory)
    with pytest.raises(RuntimeError, match="injected factory failure"):
        broken.handle(_profile(owner_id="broken"), _request())
    # The freed slot was not consumed by the failed creation.
    extra = BrowserService(lambda _profile: FakeBackend())
    assert extra.handle(_profile(owner_id="late"), _request()).ok
    extra.close_all()
    for service in services[1:]:
        service.close_all()


def test_stranded_close_keeps_its_slot() -> None:
    services: list[BrowserService] = []
    _fill(services)
    stranded = BrowserService(lambda _profile: FailingCloseBackend())
    # Replace one live session with a failing-close one.
    services[0].close(_profile(owner_id="owner0"))
    stranded.handle(_profile(owner_id="stranded"), _request())
    with pytest.raises(RuntimeError, match="injected close failure"):
        stranded.close(_profile(owner_id="stranded"))
    # The possibly-live Chromium keeps its slot: no new session.
    extra = BrowserService(lambda _profile: FakeBackend())
    with pytest.raises(BrowserSessionCapacityError):
        extra.handle(_profile(owner_id="late"), _request())
    for service in services[1:]:
        service.close_all()
    # Retention is process-wide, not per-service: dropping the
    # stranded service (its agent ended) must not recycle the slot
    # while the Chromium may still be alive.
    del stranded
    gc.collect()
    refill: list[BrowserService] = []
    for index in range(MAX_LIVE_BROWSER_SESSIONS - 1):
        service = BrowserService(lambda _profile: FakeBackend())
        service.handle(_profile(owner_id=f"refill{index}"), _request())
        refill.append(service)
    with pytest.raises(BrowserSessionCapacityError):
        BrowserService(lambda _profile: FakeBackend()).handle(
            _profile(owner_id="late2"), _request()
        )
    for service in refill:
        service.close_all()
    # Registry cleanup: the autouse fixture resets it white-box.


def test_concurrent_creators_cannot_race_past_the_cap() -> None:
    barrier = threading.Barrier(MAX_LIVE_BROWSER_SESSIONS + 8)
    outcomes: list[str] = []
    lock = threading.Lock()
    services: list[BrowserService] = []

    def create(index: int) -> None:
        service = BrowserService(lambda _profile: FakeBackend())
        with lock:
            services.append(service)
        barrier.wait(timeout=10)
        try:
            service.handle(_profile(owner_id=f"racer{index}"), _request())
        except BrowserSessionCapacityError:
            with lock:
                outcomes.append("refused")
        else:
            with lock:
                outcomes.append("created")

    threads = [
        threading.Thread(target=create, args=(index,))
        for index in range(MAX_LIVE_BROWSER_SESSIONS + 8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert outcomes.count("created") == MAX_LIVE_BROWSER_SESSIONS
    assert outcomes.count("refused") == 8
    for service in services:
        service.close_all()


def test_tool_maps_capacity_refusal_to_stable_code(tmp_path: Path) -> None:
    services: list[BrowserService] = []
    _fill(services)
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop-approvals.json",
    )
    tool = DesktopBrowserTool(
        security,
        backend_factory=FakeBackend,
        profile=_profile(owner_id="late"),
    )
    result = tool.handle(_request())
    assert not result.ok
    assert result.meta.get("reason_code") == "browser_capacity_exceeded"
    assert "late" not in (result.error or "")
    for service in services:
        service.close_all()


def test_slot_release_reenters_capacity_lock() -> None:
    # GC can run a dead slot's __del__ -> release() on a thread
    # already holding _capacity_lock; release must re-enter, not
    # self-deadlock.
    slot = browser_service._acquire_capacity_slot(refuse_when_full=True)
    with browser_service._capacity_lock:
        slot.release()
    assert browser_service._capacity_used == 0
