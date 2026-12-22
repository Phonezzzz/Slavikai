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
    # No prohibition is evicted (K-12, slice 75): at the cap the
    # principal's unbound marks collapse into its principal-wide
    # dispatch block; the bound mark stays individual.
    assert mine == {("me", "bound")}
    assert "me" in service._stopped_overflow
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
    # Slice 75: unbound marks collapse into the overflow block;
    # the bound mark stays individual.
    assert mine == {("me", "bound")}
    assert "me" in service._stopped_overflow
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


# --- slice 75: STOP overflow is principal-scoped (DOT on #626) -------------


def _process_service() -> HostProcessService:
    service = HostProcessService.__new__(HostProcessService)
    service._lock = threading.Lock()
    service._records = {}
    service._stopped_runs = {}
    service._stopped_overflow = {}
    return service


def test_process_overflow_never_blocks_foreign_or_none_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_module, "MAX_STOPPED_MARKS_PER_PRINCIPAL", 2)
    service = _process_service()
    # Many principals overflow: each gets its own entry, no
    # global sentinel appears, and an innocent principal (named
    # or None) that never stopped anything stays admissible.
    for index in range(50):
        for run in range(3):
            with service._lock:
                service._record_stopped_mark_locked((f"p{index}", f"run-{run}"))
    assert None not in service._stopped_overflow
    assert len(service._stopped_overflow) == 50
    with service._lock:
        for index in range(50):
            assert service._is_stopped_locked((f"p{index}", "brand-new")) is True
            assert service._stopped_reason_locked((f"p{index}", "brand-new")) == (
                "principal_overflow"
            )
        assert service._is_stopped_locked(("innocent", "any")) is False
        assert service._is_stopped_locked((None, "any")) is False
    # The None principal overflowing blocks only itself.
    for run in range(3):
        with service._lock:
            service._record_stopped_mark_locked((None, f"run-{run}"))
    with service._lock:
        assert service._is_stopped_locked((None, "brand-new")) is True
        assert service._is_stopped_locked(("innocent", "any")) is False


def test_desktop_overflow_never_blocks_foreign_or_none_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(desktop_module, "MAX_STOPPED_MARKS_PER_PRINCIPAL", 2)
    service = _desktop_service()
    for index in range(50):
        for run in range(3):
            assert service.stop_run(f"p{index}", f"run-{run}") is None
    assert None not in service._stopped_overflow
    assert len(service._stopped_overflow) == 50
    for index in range(50):
        assert service._is_run_stopped(f"p{index}", "brand-new") is True
        assert service._stopped_reason(f"p{index}", "brand-new") == "principal_overflow"
    assert service._is_run_stopped("innocent", "any") is False
    assert service._is_run_stopped(None, "any") is False
    for run in range(3):
        assert service.stop_run(None, f"run-{run}") is None
    assert service._is_run_stopped(None, "brand-new") is True
    assert service._is_run_stopped("innocent", "any") is False
    # Materialization is principal-scoped too: a foreign read
    # admission gains no mark from another principal's overflow.
    service._materialize_overflow_mark_locked(("innocent", "run-1"))
    assert ("innocent", "run-1") not in service._stopped_runs


def test_stopped_marks_total_budget_collapses_own_principal_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Total individual marks bounded across principals: at the
    # global budget a new unbound STOP collapses its OWN
    # principal into overflow; foreign principals keep their
    # marks and an innocent principal stays admissible.
    monkeypatch.setattr(process_module, "MAX_STOPPED_MARKS_PER_PRINCIPAL", 100)
    monkeypatch.setattr(process_module, "MAX_STOPPED_MARKS_TOTAL", 6)
    service = _process_service()
    with service._lock:
        for index in range(3):
            service._record_stopped_mark_locked(("a", f"run-{index}"))
            service._record_stopped_mark_locked(("b", f"run-{index}"))
        assert len(service._stopped_runs) == 6
        service._record_stopped_mark_locked(("c", "run-0"))
        # c collapsed into its own overflow (no individual mark),
        # a/b marks untouched, innocent admissible.
        assert ("c", "run-0") not in service._stopped_runs
        assert service._is_stopped_locked(("c", "anything")) is True
        assert service._is_stopped_locked(("a", "run-0")) is True
        assert service._stopped_reason_locked(("a", "run-0")) == "run_mark"
        assert service._is_stopped_locked(("innocent", "any")) is False
        assert len(service._stopped_runs) <= 6

    monkeypatch.setattr(desktop_module, "MAX_STOPPED_MARKS_PER_PRINCIPAL", 100)
    monkeypatch.setattr(desktop_module, "MAX_STOPPED_MARKS_TOTAL", 6)
    desktop = _desktop_service()
    for index in range(3):
        assert desktop.stop_run("a", f"run-{index}") is None
        assert desktop.stop_run("b", f"run-{index}") is None
    assert len(desktop._stopped_runs) == 6
    assert desktop.stop_run("c", "run-0") is None
    assert ("c", "run-0") not in desktop._stopped_runs
    assert desktop._is_run_stopped("c", "anything") is True
    assert desktop._is_run_stopped("a", "run-0") is True
    assert desktop._stopped_reason("a", "run-0") == "run_mark"
    assert desktop._is_run_stopped("innocent", "any") is False
    assert len(desktop._stopped_runs) <= 6


def test_collapsed_overflow_expiry_covers_collapsed_marks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Collapse must not shorten a prohibition: overflow expiry
    # is no earlier than every collapsed mark's expiry, and a
    # bound mark is never collapsed away.
    monkeypatch.setattr(desktop_module, "MAX_STOPPED_MARKS_PER_PRINCIPAL", 2)
    desktop = _desktop_service()
    far = time.monotonic() + 10_000.0
    desktop._stopped_runs[("me", "run-0")] = far
    desktop._stopped_runs[("me", "bound")] = far
    desktop._pending_spawns[("me", "bound")] = 1
    assert desktop.stop_run("me", "run-1") is None
    assert ("me", "run-0") not in desktop._stopped_runs
    assert ("me", "bound") in desktop._stopped_runs
    assert desktop._stopped_overflow["me"] >= far
    assert desktop._is_run_stopped("me", "run-0") is True

    monkeypatch.setattr(process_module, "MAX_STOPPED_MARKS_PER_PRINCIPAL", 2)
    service = _process_service()
    service._records = {"p1": SimpleNamespace(principal_id="me", run_id="bound")}
    stopped_mono = time.monotonic() + 10_000.0
    service._stopped_runs = {("me", "run-0"): stopped_mono, ("me", "bound"): stopped_mono}
    with service._lock:
        service._record_stopped_mark_locked(("me", "run-1"))
        assert ("me", "run-0") not in service._stopped_runs
        assert ("me", "bound") in service._stopped_runs
        assert service._stopped_overflow["me"] >= (
            stopped_mono + process_module.STOPPED_RUN_MARK_TTL_S
        )
        assert service._is_stopped_locked(("me", "run-0")) is True
