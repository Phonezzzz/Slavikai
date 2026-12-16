"""Read-only browser session/lease projection (E06 browser target state).

Acceptance from docs/refinement/interaction-e06-browser-state-seam.md:
the fact is scoped to the caller's principal profile, a foreign
session is indistinguishable from an absent one, and reading the fact
creates no session, takes no lease and launches no backend.
"""

from __future__ import annotations

import gc
import threading
import uuid

from core.browser_lease import BrowserProfileBusyError
from core.browser_service import (
    LEASE_HELD_BY_SESSION,
    LEASE_NOT_HELD,
    LEASE_UNCONFIRMED,
    LEASE_UNKNOWN,
    SESSION_ABSENT,
    SESSION_PRESENT,
    SESSION_UNKNOWN,
    BrowserProfile,
    BrowserService,
    browser_state_snapshot,
)
from shared.models import ToolRequest, ToolResult


def _owner() -> str:
    # The live-instance registry is process-wide; unique owners keep
    # tests from observing each other's services.
    return f"projection-test-{uuid.uuid4().hex}"


class _FakeBackend:
    def __init__(self, *, fail_close: bool = False) -> None:
        self.closed = False
        self._fail_close = fail_close

    def handle(self, request: ToolRequest) -> ToolResult:
        if request.args.get("operation") == "close":
            self.closed = True
        return ToolResult.success({"operation": request.args.get("operation", "")})

    def close(self) -> None:
        if self._fail_close:
            raise RuntimeError("injected close failure")
        self.closed = True


class _FakeLease:
    def __init__(self) -> None:
        self.released = False

    def release(self) -> None:
        self.released = True


def _request(operation: str = "snapshot") -> ToolRequest:
    return ToolRequest("desktop_browser", {"operation": operation})


def test_absent_clean_profile_is_absent_not_held() -> None:
    snapshot = browser_state_snapshot(_owner())
    assert snapshot.session == SESSION_ABSENT
    assert snapshot.lease == LEASE_NOT_HELD


def test_blank_owner_is_unknown_never_absent() -> None:
    for owner_id in ("", "   "):
        snapshot = browser_state_snapshot(owner_id)
        assert snapshot.session == SESSION_UNKNOWN
        assert snapshot.lease == LEASE_UNKNOWN


def test_non_string_owner_is_unknown_never_absent() -> None:
    snapshot = browser_state_snapshot(None)  # type: ignore[arg-type]
    assert snapshot.session == SESSION_UNKNOWN
    assert snapshot.lease == LEASE_UNKNOWN


def test_live_session_with_lease_is_present_held_by_session() -> None:
    owner = _owner()
    lease = _FakeLease()
    service = BrowserService(
        lambda _profile: _FakeBackend(),
        lease_provider=lambda _profile: lease,  # type: ignore[arg-type,return-value]
    )
    profile = BrowserProfile.default(owner_id=owner)
    assert service.handle(profile, _request()).ok

    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_PRESENT
    assert snapshot.lease == LEASE_HELD_BY_SESSION
    assert not lease.released


def test_live_session_without_lease_provider_lease_is_unknown() -> None:
    owner = _owner()
    service = BrowserService(lambda _profile: _FakeBackend())
    profile = BrowserProfile.default(owner_id=owner)
    assert service.handle(profile, _request()).ok

    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_PRESENT
    assert snapshot.lease == LEASE_UNKNOWN


def test_stranded_lease_is_unconfirmed_boolean_without_session() -> None:
    owner = _owner()
    lease = _FakeLease()
    service = BrowserService(
        lambda _profile: _FakeBackend(fail_close=True),
        lease_provider=lambda _profile: lease,  # type: ignore[arg-type,return-value]
    )
    profile = BrowserProfile.default(owner_id=owner)
    assert service.handle(profile, _request()).ok
    try:
        service.close(profile)
    except RuntimeError:
        pass
    assert service.unconfirmed_close_count() == 1
    assert not lease.released

    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_ABSENT
    assert snapshot.lease == LEASE_UNCONFIRMED


def test_foreign_session_is_indistinguishable_from_absent() -> None:
    alice = _owner()
    bob = _owner()
    service = BrowserService(
        lambda _profile: _FakeBackend(),
        lease_provider=lambda _profile: _FakeLease(),  # type: ignore[arg-type,return-value]
    )
    assert service.handle(BrowserProfile.default(owner_id=alice), _request()).ok

    # Bob sees exactly the clean-absent fact: no oracle for Alice's
    # session or lease, and no counter that could reveal her.
    assert browser_state_snapshot(bob) == browser_state_snapshot(_owner())
    assert browser_state_snapshot(alice).session == SESSION_PRESENT


def test_snapshot_merges_instances_of_one_principal() -> None:
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    first = BrowserService(lambda _profile: _FakeBackend())
    second = BrowserService(
        lambda _profile: _FakeBackend(),
        lease_provider=lambda _profile: _FakeLease(),  # type: ignore[arg-type,return-value]
    )
    assert first.is_active(profile) is False
    assert second.handle(profile, _request()).ok

    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_PRESENT
    assert snapshot.lease == LEASE_HELD_BY_SESSION


def test_unconfirmed_lease_outranks_disposable_session() -> None:
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    stranded = BrowserService(
        lambda _profile: _FakeBackend(fail_close=True),
        lease_provider=lambda _profile: _FakeLease(),  # type: ignore[arg-type,return-value]
    )
    assert stranded.handle(profile, _request()).ok
    try:
        stranded.close(profile)
    except RuntimeError:
        pass
    disposable = BrowserService(lambda _profile: _FakeBackend())
    assert disposable.handle(profile, _request()).ok

    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_PRESENT
    assert snapshot.lease == LEASE_UNCONFIRMED


def test_snapshot_read_creates_no_session_lease_or_backend() -> None:
    owner = _owner()
    created: list[BrowserProfile] = []
    leased: list[BrowserProfile] = []

    def factory(profile: BrowserProfile) -> _FakeBackend:
        created.append(profile)
        return _FakeBackend()

    def lease_provider(profile: BrowserProfile) -> _FakeLease:
        leased.append(profile)
        return _FakeLease()

    service = BrowserService(factory, lease_provider=lease_provider)  # type: ignore[arg-type]
    profile = BrowserProfile.default(owner_id=owner)

    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_ABSENT
    assert snapshot.lease == LEASE_NOT_HELD
    # Observation did not create the observed state.
    assert created == []
    assert leased == []
    assert service.is_active(profile) is False
    assert service.active_profiles() == ()
    assert service.unconfirmed_close_count() == 0


def test_disposable_clean_close_does_not_clear_unconfirmed_lease() -> None:
    # E02-T04: the stranded fd holds the profile flock until process
    # end, so no later leased session can start; a disposable session
    # closing cleanly proves nothing about the possibly live
    # Chromium and must not clear the unconfirmed fact.
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    stranded = BrowserService(
        lambda _profile: _FakeBackend(fail_close=True),
        lease_provider=lambda _profile: _FakeLease(),  # type: ignore[arg-type,return-value]
    )
    assert stranded.handle(profile, _request()).ok
    try:
        stranded.close(profile)
    except RuntimeError:
        pass
    disposable = BrowserService(lambda _profile: _FakeBackend())
    assert disposable.handle(profile, _request()).ok
    disposable.close(profile)

    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_ABSENT
    assert snapshot.lease == LEASE_UNCONFIRMED


def test_retired_service_leaves_registry_without_breaking_snapshot() -> None:
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    service = BrowserService(
        lambda _profile: _FakeBackend(),
        lease_provider=lambda _profile: _FakeLease(),  # type: ignore[arg-type,return-value]
    )
    assert service.handle(profile, _request()).ok
    assert browser_state_snapshot(owner).session == SESSION_PRESENT

    del service
    gc.collect()

    # The weakref registry forgets the retired instance: its session
    # no longer counts as present and the read stays a clean fact.
    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_ABSENT
    assert snapshot.lease == LEASE_NOT_HELD


def test_concurrent_handle_creates_exactly_one_session() -> None:
    # Per-key creation locks serialize creators: concurrent handle()
    # for one profile constructs one backend and takes one lease;
    # the waiter reuses the installed session. No redundant session
    # is created, overwritten or leaked.
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    backends: list[_FakeBackend] = []
    leases: list[_FakeLease] = []
    guard = threading.Lock()

    def factory(_profile: BrowserProfile) -> _FakeBackend:
        backend = _FakeBackend()
        with guard:
            backends.append(backend)
        return backend

    def lease_provider(_profile: BrowserProfile) -> _FakeLease:
        lease = _FakeLease()
        with guard:
            leases.append(lease)
        return lease

    service = BrowserService(factory, lease_provider=lease_provider)  # type: ignore[arg-type]
    results: list[ToolResult] = []
    threads = [
        threading.Thread(target=lambda: results.append(service.handle(profile, _request())))
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert len(results) == 4
    assert all(result.ok for result in results)
    assert len(backends) == 1
    assert len(leases) == 1
    assert not backends[0].closed
    assert not leases[0].released
    assert service.is_active(profile)
    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_PRESENT
    assert snapshot.lease == LEASE_HELD_BY_SESSION


def test_profile_busy_from_racing_creator_uses_installed_session() -> None:
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    state = {"busy": True}
    service: BrowserService

    def lease_provider(_profile: BrowserProfile) -> _FakeLease:
        if state["busy"]:
            state["busy"] = False
            # A racing creator installs the session in this service,
            # then our own lease acquisition reports the profile busy
            # (the winner holds the flock).
            assert service.handle(profile, _request()).ok
            raise BrowserProfileBusyError("profile held by racing creator")
        return _FakeLease()

    service = BrowserService(
        lambda _profile: _FakeBackend(),
        lease_provider=lease_provider,  # type: ignore[arg-type]
    )
    result = service.handle(profile, _request())
    assert result.ok
    assert service.is_active(profile)


def test_concurrent_handle_waits_for_creator_instead_of_profile_busy() -> None:
    # Real lease provider semantics: the flock is exclusive, so a
    # second acquisition while the winner is still constructing its
    # backend raises profile_busy. Per-key creation locks make the
    # second caller wait and reuse the installed session instead.
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    factory_entered = threading.Event()
    release_factory = threading.Event()
    backends: list[_FakeBackend] = []
    provider_calls: list[BrowserProfile] = []

    def factory(_profile: BrowserProfile) -> _FakeBackend:
        backend = _FakeBackend()
        backends.append(backend)
        factory_entered.set()
        assert release_factory.wait(timeout=10)
        return backend

    def lease_provider(profile_arg: BrowserProfile) -> _FakeLease:
        provider_calls.append(profile_arg)
        if len(provider_calls) > 1:
            raise BrowserProfileBusyError("flock held by creator")
        return _FakeLease()

    service = BrowserService(factory, lease_provider=lease_provider)  # type: ignore[arg-type]
    results: list[ToolResult] = []
    first = threading.Thread(target=lambda: results.append(service.handle(profile, _request())))
    first.start()
    assert factory_entered.wait(timeout=10)
    second = threading.Thread(target=lambda: results.append(service.handle(profile, _request())))
    second.start()
    release_factory.set()
    first.join(timeout=15)
    second.join(timeout=15)

    assert len(results) == 2
    assert all(result.ok for result in results)
    # One creator only: the waiter never reached the lease provider.
    assert len(backends) == 1
    assert len(provider_calls) == 1
    assert service.is_active(profile)


def test_concurrent_close_and_create_serialize_without_profile_busy() -> None:
    # Exclusive-lease semantics: while close() is inside
    # backend.close() the flock is still held. A concurrent creator
    # must wait for the release (creation lock) and then start a
    # fresh session, not fail with a spurious profile_busy.
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    close_entered = threading.Event()
    release_close = threading.Event()
    held = {"lease": False}
    guard = threading.Lock()
    backends: list[_FakeBackend] = []

    class _BlockingCloseBackend(_FakeBackend):
        def close(self) -> None:
            close_entered.set()
            assert release_close.wait(timeout=10)
            super().close()

    def factory(_profile: BrowserProfile) -> _FakeBackend:
        backend = _BlockingCloseBackend() if not backends else _FakeBackend()
        backends.append(backend)
        return backend

    class _ExclusiveLease(_FakeLease):
        def release(self) -> None:
            with guard:
                held["lease"] = False
            super().release()

    def lease_provider(_profile: BrowserProfile) -> _FakeLease:
        with guard:
            if held["lease"]:
                raise BrowserProfileBusyError("flock held")
            held["lease"] = True
        return _ExclusiveLease()

    service = BrowserService(factory, lease_provider=lease_provider)  # type: ignore[arg-type]
    assert service.handle(profile, _request()).ok

    closer = threading.Thread(target=lambda: service.close(profile))
    closer.start()
    assert close_entered.wait(timeout=10)
    results: list[ToolResult] = []
    creator = threading.Thread(target=lambda: results.append(service.handle(profile, _request())))
    creator.start()
    release_close.set()
    closer.join(timeout=15)
    creator.join(timeout=15)

    assert len(results) == 1
    assert results[0].ok
    assert len(backends) == 2
    assert backends[0].closed
    assert service.is_active(profile)


def test_close_operation_temporary_session_is_never_published() -> None:
    # Close with no live session creates a temporary session only to
    # run the close operation. It must never appear in the session
    # map: a concurrent handle() would otherwise discover and use a
    # backend that is already closing (use-after-close), and the
    # projection would report a session that is not usable.
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    factory_entered = threading.Event()
    release_factory = threading.Event()
    backends: list[_FakeBackend] = []

    def factory(_profile: BrowserProfile) -> _FakeBackend:
        backend = _FakeBackend()
        backends.append(backend)
        if len(backends) == 1:
            factory_entered.set()
            assert release_factory.wait(timeout=10)
        return backend

    service = BrowserService(
        factory,
        lease_provider=lambda _profile: _FakeLease(),  # type: ignore[arg-type,return-value]
    )
    close_results: list[ToolResult] = []
    closer = threading.Thread(
        target=lambda: close_results.append(service.handle(profile, _request("close")))
    )
    closer.start()
    assert factory_entered.wait(timeout=10)
    # While the temporary session is being constructed for closing,
    # it is not a live session for anyone: the backend stays
    # unavailable for ordinary work (is_active false), but the lease
    # is already held, so the projection must not claim
    # absent/not_held mid-transition — it is unknown until the
    # transition completes.
    assert service.is_active(profile) is False
    assert browser_state_snapshot(owner).session == SESSION_UNKNOWN
    assert browser_state_snapshot(owner).lease == LEASE_UNKNOWN

    results: list[ToolResult] = []
    creator = threading.Thread(target=lambda: results.append(service.handle(profile, _request())))
    creator.start()
    release_factory.set()
    closer.join(timeout=15)
    creator.join(timeout=15)

    assert len(close_results) == 1
    assert close_results[0].ok
    assert len(results) == 1
    assert results[0].ok
    assert len(backends) == 2
    assert backends[0].closed
    assert service.is_active(profile)
    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_PRESENT
    assert snapshot.lease == LEASE_HELD_BY_SESSION


def test_snapshot_unknown_during_create_transition_then_present_held() -> None:
    # The lease is taken before the backend factory runs, so while
    # creation is in flight the projection must not claim
    # absent/not_held: the profile is mid-transition (unknown) until
    # the session is published, then honestly present/held. A
    # foreign profile stays absent/not_held — unknown is scoped to
    # the caller's own transitioning profile, no oracle.
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    factory_entered = threading.Event()
    release_factory = threading.Event()
    lease = _FakeLease()

    def factory(_profile: BrowserProfile) -> _FakeBackend:
        factory_entered.set()
        assert release_factory.wait(timeout=10)
        return _FakeBackend()

    service = BrowserService(
        factory,
        lease_provider=lambda _profile: lease,  # type: ignore[arg-type,return-value]
    )
    results: list[ToolResult] = []
    creator = threading.Thread(target=lambda: results.append(service.handle(profile, _request())))
    creator.start()
    assert factory_entered.wait(timeout=10)
    assert service.is_active(profile) is False
    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_UNKNOWN
    assert snapshot.lease == LEASE_UNKNOWN
    foreign = browser_state_snapshot(_owner())
    assert foreign.session == SESSION_ABSENT
    assert foreign.lease == LEASE_NOT_HELD
    release_factory.set()
    creator.join(timeout=15)

    assert len(results) == 1
    assert results[0].ok
    assert not lease.released
    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_PRESENT
    assert snapshot.lease == LEASE_HELD_BY_SESSION


def test_snapshot_unknown_during_close_transition_then_absent_not_held() -> None:
    # close() pops the session before the backend close and lease
    # release complete; mid-transition the lease is still held, so
    # absent/not_held would be a false claim. Unknown until the
    # transition completes, then honestly absent/not_held.
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    close_entered = threading.Event()
    release_close = threading.Event()
    lease = _FakeLease()

    class _BlockingCloseBackend(_FakeBackend):
        def close(self) -> None:
            close_entered.set()
            assert release_close.wait(timeout=10)
            super().close()

    service = BrowserService(
        lambda _profile: _BlockingCloseBackend(),
        lease_provider=lambda _profile: lease,  # type: ignore[arg-type,return-value]
    )
    assert service.handle(profile, _request()).ok
    closer = threading.Thread(target=lambda: service.close(profile))
    closer.start()
    assert close_entered.wait(timeout=10)
    assert service.is_active(profile) is False
    assert not lease.released
    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_UNKNOWN
    assert snapshot.lease == LEASE_UNKNOWN
    release_close.set()
    closer.join(timeout=15)

    assert lease.released
    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_ABSENT
    assert snapshot.lease == LEASE_NOT_HELD


def test_failed_close_transition_ends_unknown_as_unconfirmed() -> None:
    # A close that raises strands the lease; the transition marker
    # must not stick — after the failed transition the projection
    # is the honest absent/unconfirmed, not unknown forever.
    owner = _owner()
    profile = BrowserProfile.default(owner_id=owner)
    lease = _FakeLease()
    service = BrowserService(
        lambda _profile: _FakeBackend(fail_close=True),
        lease_provider=lambda _profile: lease,  # type: ignore[arg-type,return-value]
    )
    assert service.handle(profile, _request()).ok
    try:
        service.close(profile)
    except RuntimeError:
        pass
    else:  # pragma: no cover - the injected failure must surface
        raise AssertionError("close failure was swallowed")
    snapshot = browser_state_snapshot(owner)
    assert snapshot.session == SESSION_ABSENT
    assert snapshot.lease == LEASE_UNCONFIRMED


def test_snapshot_unknown_during_close_all_per_profile() -> None:
    # close_all closes profiles one by one: the profile whose close
    # is in flight is unknown, a not-yet-reached profile stays
    # honestly present/held, and after completion both are
    # absent/not_held.
    owner = _owner()
    first = BrowserProfile(profile_id="first", owner_id=owner)
    second = BrowserProfile(profile_id="second", owner_id=owner)
    close_entered = threading.Event()
    release_close = threading.Event()

    class _BlockingCloseBackend(_FakeBackend):
        def close(self) -> None:
            close_entered.set()
            assert release_close.wait(timeout=10)
            super().close()

    def factory(profile: BrowserProfile) -> _FakeBackend:
        return _BlockingCloseBackend() if profile.profile_id == "first" else _FakeBackend()

    service = BrowserService(
        factory,
        lease_provider=lambda _profile: _FakeLease(),  # type: ignore[arg-type,return-value]
    )
    assert service.handle(first, _request()).ok
    assert service.handle(second, _request()).ok
    closer = threading.Thread(target=service.close_all)
    closer.start()
    assert close_entered.wait(timeout=10)
    snapshot = browser_state_snapshot(owner, "first")
    assert snapshot.session == SESSION_UNKNOWN
    assert snapshot.lease == LEASE_UNKNOWN
    snapshot = browser_state_snapshot(owner, "second")
    assert snapshot.session == SESSION_PRESENT
    assert snapshot.lease == LEASE_HELD_BY_SESSION
    release_close.set()
    closer.join(timeout=15)

    for profile_id in ("first", "second"):
        snapshot = browser_state_snapshot(owner, profile_id)
        assert snapshot.session == SESSION_ABSENT
        assert snapshot.lease == LEASE_NOT_HELD
