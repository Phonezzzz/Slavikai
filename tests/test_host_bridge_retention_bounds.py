"""Bounded host-bridge retention (slice 73).

The TTLs alone did not bound retention inside their windows:
fs write sessions (count and aggregate staged bytes), the
positive-only checkout cache, broker connection states (never
pruned, scanned by every reconciliation barrier) and stopped-run
marks in the desktop/process services (distinct (principal, run)
pairs inside the 600 s TTL). Each store now has a cap with a
typed refusal or oldest-first eviction that never evicts a live
session, a bound stopped mark, or another principal's marks.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import host_bridge.desktop as desktop_module
import host_bridge.fs as fs_module
import host_bridge.process as process_module
from host_bridge.broker_server import BrokerServer
from host_bridge.desktop import HostDesktopService
from host_bridge.fs import CancelToken, FsError, HostFsService, Root, RootsRegistry
from host_bridge.process import HostProcessService
from host_bridge.protocol import BridgeRequest


@pytest.fixture()
def registry(tmp_path: Path) -> RootsRegistry:
    home = tmp_path / "home"
    work = home / "work"
    work.mkdir(parents=True)
    return RootsRegistry(
        roots=(Root(id="work", path=work.resolve(), mode="rw"),),
        write_excluded=(),
        home=home.resolve(),
        config_path=None,
        socket_dir=None,
    )


@pytest.fixture()
def service(registry: RootsRegistry, tmp_path: Path) -> HostFsService:
    return HostFsService(registry, trash_root=tmp_path / "Trash")


def _write(service: HostFsService, **params: object) -> dict[str, object]:
    request = BridgeRequest(
        version=1, request_id="r", capability="host.fs.write", params=dict(params)
    )
    return service.handle(request, CancelToken())


def _write_error(service: HostFsService, **params: object) -> str:
    with pytest.raises(FsError) as excinfo:
        _write(service, **params)
    return excinfo.value.code


# --- fs write sessions -------------------------------------------------


def test_write_session_count_cap_refuses_new_but_live_sessions_commit(
    service: HostFsService, registry: RootsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fs_module, "MAX_WRITE_SESSIONS", 2)
    first = _write(service, root_id="work", path="a.txt", content="aaa")
    _write(service, root_id="work", path="b.txt", content="bbb")
    assert (
        _write_error(service, root_id="work", path="c.txt", content="ccc")
        == "write_capacity_exceeded"
    )
    # The refused session left no file and no parents behind.
    root = registry.by_id("work")
    assert root is not None
    assert not (root.path / "c.txt").exists()
    # A live session still commits while the store is full, and
    # committing frees its slot for a new session.
    committed = _write(
        service,
        root_id="work",
        path="a.txt",
        content="",
        offset=3,
        write_id=first["write_id"],
        commit=True,
    )
    assert committed["committed"] is True
    assert (root.path / "a.txt").read_text(encoding="utf-8") == "aaa"
    _write(service, root_id="work", path="c.txt", content="ccc")


def test_write_session_abort_frees_slot(
    service: HostFsService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fs_module, "MAX_WRITE_SESSIONS", 1)
    first = _write(service, root_id="work", path="a.txt", content="aaa")
    assert (
        _write_error(service, root_id="work", path="b.txt", content="bbb")
        == "write_capacity_exceeded"
    )
    _write(
        service,
        root_id="work",
        path="a.txt",
        content="",
        write_id=first["write_id"],
        abort=True,
    )
    _write(service, root_id="work", path="b.txt", content="bbb")


def test_staged_bytes_aggregate_cap_refuses_growth_not_rewrite(
    service: HostFsService, registry: RootsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fs_module, "MAX_STAGED_WRITE_BYTES", 10)
    first = _write(service, root_id="work", path="a.txt", content="123456")
    # A second session whose first chunk would pass the aggregate
    # cap is refused typed at admission and strands no session
    # the client never learns the id of.
    assert (
        _write_error(service, root_id="work", path="b.txt", content="12345")
        == "write_capacity_exceeded"
    )
    assert len(service._sessions) == 1
    # Rewriting inside already-reserved bytes is not growth.
    _write(
        service,
        root_id="work",
        path="a.txt",
        content="ABCDEF",
        offset=0,
        write_id=first["write_id"],
    )
    # Growth up to exactly the cap is admitted.
    _write(
        service,
        root_id="work",
        path="a.txt",
        content="wxyz",
        offset=6,
        write_id=first["write_id"],
    )
    assert (
        _write_error(
            service,
            root_id="work",
            path="a.txt",
            content="!",
            offset=10,
            write_id=first["write_id"],
        )
        == "write_capacity_exceeded"
    )
    # Commit at the cap still publishes the staged bytes.
    committed = _write(
        service,
        root_id="work",
        path="a.txt",
        content="",
        offset=10,
        write_id=first["write_id"],
        commit=True,
    )
    assert committed["committed"] is True
    root = registry.by_id("work")
    assert root is not None
    assert (root.path / "a.txt").read_text(encoding="utf-8") == "ABCDEFwxyz"


def test_abort_holds_reserve_until_discard_completes(
    service: HostFsService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fs_module, "MAX_WRITE_SESSIONS", 1)
    monkeypatch.setattr(fs_module, "MAX_STAGED_WRITE_BYTES", 10)
    first = _write(service, root_id="work", path="a.txt", content="1234567890")
    session = service._sessions[str(first["write_id"])]
    # Hold the session lock as an in-flight chunk would: the abort
    # blocks on it, and the slot/reserve must stay counted while
    # the staging bytes still exist.
    session.lock.acquire()
    abort_result: dict[str, object] = {}

    def run_abort() -> None:
        abort_result.update(
            _write(
                service,
                root_id="work",
                path="a.txt",
                content="",
                write_id=first["write_id"],
                abort=True,
            )
        )

    thread = threading.Thread(target=run_abort)
    thread.start()
    try:
        threading.Event().wait(0.2)
        assert (
            _write_error(service, root_id="work", path="b.txt", content="1234567890")
            == "write_capacity_exceeded"
        )
    finally:
        session.lock.release()
    thread.join(timeout=5)
    assert abort_result.get("aborted") is True
    # After the discard completes the quota is reusable.
    _write(service, root_id="work", path="b.txt", content="1234567890")


def test_failed_first_write_releases_slot(
    service: HostFsService, registry: RootsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fs_module, "MAX_WRITE_SESSIONS", 1)
    root = registry.by_id("work")
    assert root is not None
    (root.path / "exists.txt").write_text("old", encoding="utf-8")
    # Single-shot create against an existing target fails
    # already_exists and its answer carries no write_id; the
    # unreachable session must not pin the only slot until TTL.
    for _ in range(3):
        assert (
            _write_error(
                service,
                root_id="work",
                path="exists.txt",
                content="new",
                commit=True,
            )
            == "already_exists"
        )
    assert service._sessions == {}
    committed = _write(service, root_id="work", path="fresh.txt", content="new", commit=True)
    assert committed["committed"] is True
    assert (root.path / "exists.txt").read_text(encoding="utf-8") == "old"


def test_checkout_cache_evicts_oldest_and_rechecks(
    service: HostFsService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fs_module, "MAX_CHECKOUT_CACHE_ENTRIES", 3)
    checked: list[Path] = []

    def fake_checkout(directory: Path) -> bool:
        checked.append(directory)
        return True

    monkeypatch.setattr(fs_module, "is_slavikai_checkout", fake_checkout)
    for index in range(5):
        assert service._is_slavikai_checkout(Path(f"/tmp/co{index}")) is True
    assert len(service._checkout_cache) == 3
    assert Path("/tmp/co0") not in service._checkout_cache
    assert Path("/tmp/co4") in service._checkout_cache
    # An evicted positive is simply rechecked (fail-closed
    # semantics unchanged); a cached positive is not rechecked.
    checked.clear()
    assert service._is_slavikai_checkout(Path("/tmp/co0")) is True
    assert checked == [Path("/tmp/co0")]
    checked.clear()
    assert service._is_slavikai_checkout(Path("/tmp/co4")) is True
    assert checked == []


# --- broker connection states -------------------------------------------


def test_broker_settled_connection_states_are_pruned(
    registry: RootsRegistry, tmp_path: Path
) -> None:
    server = BrokerServer(registry, socket_dir=tmp_path / "sock")
    for _ in range(20):
        left, right = socket.socketpair()
        right.close()
        server._handle_connection(left)
    assert server._connections == {}
    # The reconciliation barrier still passes with nothing pending.
    server._wait_reconcile_barrier(None)


def test_broker_inflight_connection_state_survives_close_until_settled(
    registry: RootsRegistry, tmp_path: Path
) -> None:
    from host_bridge.broker_server import _ConnectionState

    server = BrokerServer(registry, socket_dir=tmp_path / "sock")
    # A closed connection with an accepted request thread still in
    # flight must stay registered for the reconciliation barrier
    # until that last request settles.
    state = _ConnectionState()
    state.closed = True
    state.inflight = 1
    with server._conn_cond:
        server._connections[999] = state
        pending = [
            s
            for other_id, s in server._connections.items()
            if other_id != 1 and (not s.closed or s.inflight > 0)
        ]
    assert pending == [state]
    server._serve_frame(999, b"not json\n", lambda payload: None)
    assert 999 not in server._connections


# --- stopped-run marks ----------------------------------------------------


def _desktop_service() -> HostDesktopService:
    service = HostDesktopService.__new__(HostDesktopService)
    service._lock = threading.Lock()
    service._backends = {}
    service._backend_last_used = {}
    service._pending_spawns = {}
    service._stopping_backends = {}
    service._stopped_runs = {}
    service._stopped_overflow = {}
    return service


def test_desktop_stopped_marks_overflow_fails_closed_without_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(desktop_module, "MAX_STOPPED_MARKS_PER_PRINCIPAL", 3)
    service = _desktop_service()
    # Another principal's mark and a bound mark (pending spawn)
    # must survive this principal's flood.
    service._stopped_runs[("other", "run-x")] = time.monotonic() + 600.0
    service._stopped_runs[("me", "bound")] = time.monotonic() + 600.0
    service._pending_spawns[("me", "bound")] = 1
    for index in range(6):
        assert service.stop_run("me", f"run-{index}") is None
    mine = {key for key in service._stopped_runs if key[0] == "me"}
    # No mark is evicted (K-12): bound + first two unbound fill
    # the cap, later STOPs set the principal-wide dispatch block
    # instead of dropping an existing prohibition.
    assert mine == {("me", "bound"), ("me", "run-0"), ("me", "run-1")}
    assert ("other", "run-x") in service._stopped_runs
    # Every stopped run -- and any new run of the principal --
    # stays refused while the overflow block is live; the other
    # principal is unaffected.
    for index in range(6):
        assert service._is_run_stopped("me", f"run-{index}") is True
    assert service._is_run_stopped("me", "brand-new") is True
    assert service._is_run_stopped("other", "brand-new") is False


def test_process_stopped_marks_overflow_fails_closed_without_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_module, "MAX_STOPPED_MARKS_PER_PRINCIPAL", 3)
    service = HostProcessService.__new__(HostProcessService)
    service._lock = threading.Lock()
    service._records = {
        "p1": SimpleNamespace(principal_id="me", run_id="bound"),
    }
    service._stopped_runs = {
        ("other", "run-x"): 1.0,
        ("me", "bound"): 2.0,
    }
    service._stopped_overflow = {}
    for index in range(6):
        pair = ("me", f"run-{index}")
        with service._lock:
            service._record_stopped_mark_locked(pair)
    mine = {key for key in service._stopped_runs if key[0] == "me"}
    assert mine == {("me", "bound"), ("me", "run-0"), ("me", "run-1")}
    assert ("other", "run-x") in service._stopped_runs
    with service._lock:
        for index in range(6):
            assert service._is_stopped_locked(("me", f"run-{index}")) is True
        assert service._is_stopped_locked(("me", "brand-new")) is True
        assert service._is_stopped_locked(("other", "brand-new")) is False


def test_desktop_overflow_mark_materializes_on_read_admission() -> None:
    service = _desktop_service()
    service._stopped_overflow["me"] = time.monotonic() + 600.0
    # A read backend admitted during the overflow block pins an
    # individual mark, so the fence survives overflow expiry
    # while the resource lives.
    service._materialize_overflow_mark_locked(("me", "run-1"))
    assert ("me", "run-1") in service._stopped_runs
    service._stopped_overflow["me"] = time.monotonic() - 1.0
    service._backends[("me", "run-1")] = object()  # type: ignore[assignment]
    assert service._is_run_stopped("me", "run-1") is True
    # No overflow, no mark: a fresh run is not stopped.
    assert service._is_run_stopped("me", "run-2") is False
