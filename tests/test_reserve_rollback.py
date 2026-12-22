"""Reserve/publish-before-fallible-operation rollback (Interaction).

Class: state is reserved or published (counter incremented, registry
entry installed, flag set, folder stored) and then a fallible
operation runs (``Thread.start()``, storage save) with no rollback on
failure. The wedge outlives the failure: a broker ``inflight`` count
that never settles makes every later ``live_handles`` answer
``live_handles_busy`` until the broker restarts (DOT P2 on #421), and
a folder published before its save occupies budget and answers
duplicate lookups although it was never persisted (DOT P2 on #489).

Every instance of the pattern in ``host_bridge/`` plus
``UIHub.create_folder`` is pinned here: the failure must roll the
reservation/publication back so a retry behaves as if the failed
attempt never happened.
"""

from __future__ import annotations

import asyncio
import os
import socket
import threading
from pathlib import Path
from typing import Any

import pytest

from host_bridge.broker import BrokerError
from host_bridge.broker_client import BrokerClient
from host_bridge.broker_server import BrokerServer, _ConnectionState
from host_bridge.daemon import HostBridgeDaemon
from host_bridge.diag import HostDiagService
from host_bridge.fs import Root
from host_bridge.process import HostProcessService
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedFolder
from shared.identity import principal_id_for_email

OWNER = principal_id_for_email("owner@example.com")

_RealThread = threading.Thread


class _FailingThread:
    """Thread stand-in whose start() fails for selected names."""

    fail_names: set[str] = set()
    started: list[str] = []

    def __init__(
        self,
        target: Any = None,
        args: tuple[Any, ...] = (),
        name: str | None = None,
        daemon: bool | None = None,
    ) -> None:
        self._target = target
        self._args = args
        self.name: str = name or str(getattr(target, "__name__", "thread"))
        self._real: threading.Thread | None = None

    def start(self) -> None:
        if self.name in type(self).fail_names:
            raise RuntimeError("can't start new thread")
        type(self).started.append(self.name)
        # Only short-lived probe targets actually run (on a real
        # thread: the probe takes the registry lock its starter
        # holds); loops (reaper, reader) are recorded, never run.
        if self._target is not None and self.name.startswith("host-diag-disk-probe"):
            self._real = _RealThread(target=self._target, args=self._args, daemon=True)
            self._real.start()

    def join(self, timeout: float | None = None) -> None:
        if self._real is not None:
            self._real.join(timeout)

    def is_alive(self) -> bool:
        return False


@pytest.fixture()
def failing_thread(monkeypatch: pytest.MonkeyPatch) -> type[_FailingThread]:
    _FailingThread.fail_names = set()
    _FailingThread.started = []
    monkeypatch.setattr(threading, "Thread", _FailingThread)
    return _FailingThread


# -- folders: publish-before-save ------------------------------------


class _FlakyFolderStorage(InMemoryUISessionStorage):
    def __init__(self) -> None:
        super().__init__()
        self.fail_saves = 0

    def save_folder(self, folder: PersistedFolder) -> None:
        if self.fail_saves > 0:
            self.fail_saves -= 1
            raise OSError("disk full")
        super().save_folder(folder)


def test_create_folder_save_failure_publishes_nothing_and_retry_works() -> None:
    async def run() -> None:
        storage = _FlakyFolderStorage()
        storage.fail_saves = 1
        hub = UIHub(storage=storage, max_folders=1)
        with pytest.raises(OSError, match="disk full"):
            await hub.create_folder("Work", OWNER)
        # Nothing published: no listing, no budget consumed, and the
        # retry is a genuine create, not a duplicate hit on a folder
        # that was never persisted.
        assert await hub.list_folders(OWNER) == []
        created = await hub.create_folder("Work", OWNER)
        assert created["name"] == "Work"
        assert [item["folder_id"] for item in await hub.list_folders(OWNER)] == [
            created["folder_id"]
        ]
        assert [item.folder_id for item in storage.load_folders()] == [created["folder_id"]]

    asyncio.run(run())


# -- broker: inflight reservation ------------------------------------


def _bare_broker() -> BrokerServer:
    server = object.__new__(BrokerServer)
    server._conn_cond = threading.Condition()
    server._connections = {}
    server._next_conn_id = 0
    server._stop = threading.Event()
    server._max_connections = 16
    server._connection_reserve = 4
    server._max_inflight = 64
    server._inflight_reserve = 8
    server._live_connections = 0
    server._ordinary_connections = 0
    return server


def test_broker_inflight_rolls_back_when_request_thread_fails_to_start(
    failing_thread: type[_FailingThread],
) -> None:
    server = _bare_broker()
    # _serve_frame threads are unnamed in _handle_connection; the
    # stand-in names them after the target.
    failing_thread.fail_names = {"_serve_frame"}
    broker_end, worker_end = socket.socketpair()
    try:
        worker_end.sendall(b'{"version": 1}\n')
        # The failure closes this connection; it must not escape and
        # wedge the reconciliation barrier for every later worker.
        server._handle_connection(broker_end)
    finally:
        worker_end.close()
    # Slice 73: the settled closed state is pruned, not retained.
    assert server._connections == {}
    # The barrier for a later connection settles immediately instead
    # of answering live_handles_busy until the broker restarts.
    server._wait_reconcile_barrier(conn_id=2)


def test_broker_accept_loop_survives_connection_thread_start_failure(
    failing_thread: type[_FailingThread],
) -> None:
    server = _bare_broker()
    conn, peer = socket.socketpair()
    accepts: list[Any] = [(conn, None), OSError("listener closed")]

    class _Listener:
        def accept(self) -> Any:
            item = accepts.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    server._listener = _Listener()  # type: ignore[assignment]
    failing_thread.fail_names = {"_handle_connection_admitted"}
    try:
        server.serve_forever()
        # Accepted connection is closed, not leaked, and the loop
        # kept accepting (second accept ended it).
        assert conn.fileno() == -1
        assert accepts == []
    finally:
        peer.close()


def test_daemon_accept_loop_survives_connection_thread_start_failure(
    failing_thread: type[_FailingThread],
) -> None:
    daemon = object.__new__(HostBridgeDaemon)
    daemon._stop = threading.Event()
    daemon._admission_lock = threading.Lock()
    daemon._max_connections = 64
    daemon._connection_reserve = 16
    daemon._live_connections = 0
    daemon._ordinary_connections = 0
    conn, peer = socket.socketpair()
    accepts: list[Any] = [(conn, None), OSError("listener closed")]

    class _Listener:
        def accept(self) -> Any:
            item = accepts.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    daemon._listener = _Listener()  # type: ignore[assignment]
    failing_thread.fail_names = {"_handle_admitted"}
    try:
        daemon.serve_forever()
        assert conn.fileno() == -1
        assert accepts == []
    finally:
        peer.close()


# -- broker: CUL child published before reader threads start ---------


def _bare_cul_broker(tmp_path: Path) -> tuple[BrokerServer, list[str]]:
    from host_bridge.broker import BrokerHandleRegistry
    from host_bridge.desktop import DesktopConfig

    server = _bare_broker()
    server._children_lock = threading.Lock()
    server._cul_children = {}
    server._spawning = set()
    server._handles = BrokerHandleRegistry()
    binary = tmp_path / "fake-cul"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    server._desktop_config = DesktopConfig(
        backend="cul",
        binary=binary,
        sha256="0" * 64,
        allowlist=(),
        screenshots_dir=tmp_path,
        screenshots_root_id="ws",
    )
    server._reap_cul_children = lambda: None  # type: ignore[method-assign]
    server._open_verified_binary = lambda config: os.open(binary, os.O_RDONLY)  # type: ignore[method-assign]

    class _Proc:
        pid = 424242
        stdout = None
        stderr = None

    server._popen_on_spawn_thread = lambda factory: _Proc()  # type: ignore[method-assign,assignment,return-value]
    killed: list[str] = []

    def fake_kill(child: Any) -> bool:
        killed.append(child.handle_id)
        return True

    server._kill_cul_child = fake_kill  # type: ignore[method-assign]
    return server, killed


def test_broker_cul_reader_start_failure_kills_and_unpublishes_child(
    failing_thread: type[_FailingThread],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from host_bridge.broker import BrokerHandleRegistry
    from host_bridge.desktop import DesktopConfig

    server = _bare_broker()
    server._children_lock = threading.Lock()
    server._cul_children = {}
    server._spawning = set()
    server._handles = BrokerHandleRegistry()
    binary = tmp_path / "fake-cul"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    server._desktop_config = DesktopConfig(
        backend="cul",
        binary=binary,
        sha256="0" * 64,
        allowlist=(),
        screenshots_dir=tmp_path,
        screenshots_root_id="ws",
    )
    server._reap_cul_children = lambda: None  # type: ignore[method-assign]
    server._open_verified_binary = lambda config: os.open(binary, os.O_RDONLY)  # type: ignore[method-assign]

    class _Proc:
        pid = 424242
        stdout = None
        stderr = None

    server._popen_on_spawn_thread = lambda factory: _Proc()  # type: ignore[method-assign,assignment,return-value]
    killed: list[str] = []

    def fake_kill(child: Any) -> bool:
        killed.append(child.handle_id)
        return True

    server._kill_cul_child = fake_kill  # type: ignore[method-assign]
    failing_thread.fail_names = {"broker-cul-reader"}
    with pytest.raises(BrokerError) as excinfo:
        server._cul_spawn({"principal_id": "p1", "run_id": "r1", "for_read": True})
    assert excinfo.value.code == "desktop_unavailable"
    # The child was killed and unpublished, not left running with no
    # reader/stderr drain while the caller was told the spawn failed.
    assert len(killed) == 1
    assert server._cul_children == {}
    handle = server._handles.lookup(killed[0])
    assert handle is not None and handle.stopped is True


# -- broker client / process reaper / diag probe ----------------------


def test_broker_client_reader_publish_rolls_back_on_start_failure(
    failing_thread: type[_FailingThread], tmp_path: Path
) -> None:
    client = BrokerClient(tmp_path / "broker.sock")
    failing_thread.fail_names = {"broker-client-reader"}
    with pytest.raises(RuntimeError, match="can't start new thread"):
        client.start_reader()
    # Not published: request() must not route into the multiplexed
    # path waiting on a reader that never started, and a retry works.
    assert client._reader_thread is None
    failing_thread.fail_names = set()
    client.start_reader()
    assert client._reader_thread is not None
    client.start_reader()  # idempotent: no second thread
    assert failing_thread.started.count("broker-client-reader") == 1


def test_process_reaper_flag_rolls_back_on_start_failure(
    failing_thread: type[_FailingThread],
) -> None:
    service = object.__new__(HostProcessService)
    service._reaper_started = False
    service._reaper_lock = threading.Lock()
    service._reaper = _FailingThread(name="host-process-reaper")  # type: ignore[assignment]
    failing_thread.fail_names = {"host-process-reaper"}
    with pytest.raises(RuntimeError, match="can't start new thread"):
        service.start_reaper()
    assert service._reaper_started is False
    failing_thread.fail_names = set()
    service.start_reaper()
    assert service._reaper_started is True
    service.start_reaper()  # idempotent, no second start
    assert failing_thread.started.count("host-process-reaper") == 1


def test_diag_probe_registry_rolls_back_on_start_failure(
    failing_thread: type[_FailingThread], tmp_path: Path
) -> None:
    service = object.__new__(HostDiagService)
    service._probes = {}
    service._probe_lock = threading.Lock()
    service._disk_usage_fn = lambda path: (10, 4, 6)
    root = Root(id="ws", path=tmp_path, mode="rw")
    failing_thread.fail_names = {"host-diag-disk-probe:ws"}
    # Degrades to null for this call instead of wedging the root:
    # no dead probe stays registered for later calls to reuse.
    assert service._disk_usage_all([root], budget_s=1.0) == {"ws": None}
    assert service._probes == {}
    failing_thread.fail_names = set()
    assert service._disk_usage_all([root], budget_s=1.0) == {"ws": (10, 4, 6)}


def test_connection_state_defaults() -> None:
    state = _ConnectionState()
    assert state.inflight == 0 and state.closed is False


def test_broker_cul_stderr_start_failure_after_reader_kills_child(
    failing_thread: type[_FailingThread], tmp_path: Path
) -> None:
    server, killed = _bare_cul_broker(tmp_path)
    failing_thread.fail_names = {"broker-cul-stderr"}
    with pytest.raises(BrokerError) as excinfo:
        server._cul_spawn({"principal_id": "p1", "run_id": "r1", "for_read": True})
    assert excinfo.value.code == "desktop_unavailable"
    assert failing_thread.started.count("broker-cul-reader") == 1
    assert len(killed) == 1
    assert server._cul_children == {}
    handle = server._handles.lookup(killed[0])
    assert handle is not None and handle.stopped is True


def test_broker_cul_unconfirmed_kill_keeps_child_registered(
    failing_thread: type[_FailingThread], tmp_path: Path
) -> None:
    server, killed = _bare_cul_broker(tmp_path)

    def unconfirmed_kill(child: Any) -> bool:
        killed.append(child.handle_id)
        return False

    server._kill_cul_child = unconfirmed_kill  # type: ignore[method-assign]
    failing_thread.fail_names = {"broker-cul-reader"}
    with pytest.raises(BrokerError):
        server._cul_spawn({"principal_id": "p1", "run_id": "r1", "for_read": True})
    # Unconfirmed: child and handle stay registered so STOP can
    # retry; nothing is reported stopped without proof.
    assert len(killed) == 1
    assert list(server._cul_children) == killed
    handle = server._handles.lookup(killed[0])
    assert handle is not None and handle.stopped is False


def test_broker_cul_spawn_unexpected_error_rolls_back_reservation(
    tmp_path: Path,
) -> None:
    server, _killed = _bare_cul_broker(tmp_path)

    def boom(factory: Any) -> Any:
        raise ValueError("unexpected spawn failure")

    server._popen_on_spawn_thread = boom  # type: ignore[method-assign]
    with pytest.raises(BrokerError) as excinfo:
        server._cul_spawn({"principal_id": "p1", "run_id": "r1", "for_read": True})
    assert excinfo.value.code == "desktop_unavailable"
    assert server._spawning == set()
    assert server._cul_children == {}
    handles = server._handles.live_handles()
    assert handles == ()
