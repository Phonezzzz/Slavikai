"""Bounded host-bridge admission (slice 74).

Thread-per-connection (daemon + broker) and thread-per-request
(daemon dispatch workers, broker frames, broker-client pending)
were unbounded: idle connections and flooded frames each held a
thread without limit, and dispatch workers abandoned at their
deadline accumulated. Admission caps now refuse excess without
evicting live work, with a priority reserve so STOP-class and
liveness requests stay admissible under ordinary saturation.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest

import host_bridge.broker_client as broker_client_module
from host_bridge import client
from host_bridge.broker import BrokerCapability
from host_bridge.broker_client import BrokerClient, BrokerRemoteError
from host_bridge.broker_server import BrokerServer
from host_bridge.daemon import HostBridgeDaemon
from host_bridge.fs import Root, RootsRegistry
from host_bridge.protocol import BridgeRequest


def _wait_for(predicate, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met within timeout")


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


def _start_daemon(daemon: HostBridgeDaemon) -> threading.Thread:
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    return thread


# --- daemon connection admission ---------------------------------------


def test_daemon_connection_cap_refuses_excess_and_recovers(tmp_path: Path) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path, max_connections=2)
    thread = _start_daemon(daemon)
    held: list[socket.socket] = []
    try:
        for _ in range(2):
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.connect(str(socket_path))
            held.append(conn)
        _wait_for(lambda: daemon._live_connections == 2)
        # Excess connection is refused before any protocol bytes.
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.ping(socket_path, timeout=2.0)
        assert excinfo.value.code == "connection_closed"
        # Live connections are never evicted: a held one still serves.
        held[0].settimeout(2.0)
        held[0].sendall(client.encode_request("bridge.ping", request_id="held", params={}))
        frame = client.read_frame(held[0].makefile("rb"))
        assert frame is not None
        assert json.loads(frame)["ok"] is True
        # Closing a held connection frees its slot for a new one.
        held[1].close()
        _wait_for(lambda: daemon._live_connections == 1)
        assert client.ping(socket_path, timeout=2.0)
    finally:
        for conn in held:
            conn.close()
        daemon.shutdown()
        thread.join(timeout=2.0)


# --- daemon dispatch worker admission -----------------------------------


def test_daemon_dispatch_cap_typed_refusal_and_priority_reserve(
    tmp_path: Path,
) -> None:
    gate = threading.Event()
    entered = threading.Event()

    def dispatch(request: BridgeRequest) -> dict[str, object]:
        if request.capability == "host.fs.stat":
            entered.set()
            gate.wait(10.0)
        return {"capability": request.capability}

    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(
        socket_path,
        dispatch_fn=dispatch,
        max_dispatch_workers=2,  # ordinary limit 1 + priority reserve 1
        request_timeout_s=10.0,
    )
    thread = _start_daemon(daemon)
    first: dict[str, object] = {}
    try:
        worker = threading.Thread(
            target=lambda: first.update(
                client.call(socket_path, "host.fs.stat", timeout=10.0, params={})
            ),
            daemon=True,
        )
        worker.start()
        assert entered.wait(5.0)
        # Ordinary work saturates its share: typed refusal, no effect.
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.call(socket_path, "host.fs.stat", timeout=5.0, params={})
        assert excinfo.value.code == "bridge_capacity_exceeded"
        # Priority reserve: liveness and STOP stay admissible.
        assert client.ping(socket_path, timeout=5.0)["capability"] == "bridge.ping"
        stopped = client.call(socket_path, "host.process.stop", timeout=5.0, params={})
        assert stopped["capability"] == "host.process.stop"
        gate.set()
        worker.join(timeout=5.0)
        assert first["capability"] == "host.fs.stat"
        # Slot freed on worker exit: ordinary work admitted again.
        assert (
            client.call(socket_path, "host.fs.stat", timeout=5.0, params={})["capability"]
            == "host.fs.stat"
        )
    finally:
        gate.set()
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_daemon_abandoned_worker_holds_slot_until_exit(tmp_path: Path) -> None:
    gate = threading.Event()
    entered = threading.Event()

    def dispatch(request: BridgeRequest) -> dict[str, object]:
        if request.capability == "host.fs.stat":
            entered.set()
            gate.wait(10.0)
        return {"capability": request.capability}

    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(
        socket_path,
        dispatch_fn=dispatch,
        max_dispatch_workers=2,
        capability_deadlines={"host.fs.stat": 0.3, "bridge.ping": 5.0},
    )
    thread = _start_daemon(daemon)
    try:
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.call(socket_path, "host.fs.stat", timeout=5.0, params={})
        assert excinfo.value.code == "request_timeout"
        assert entered.is_set()
        # The abandoned worker still holds the only ordinary slot:
        # stuck handlers cannot accumulate past the cap.
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.call(socket_path, "host.fs.stat", timeout=5.0, params={})
        assert excinfo.value.code == "bridge_capacity_exceeded"
        assert client.ping(socket_path, timeout=5.0)
        gate.set()
        _wait_for(lambda: daemon._live_dispatch_workers == 0)
        assert client.call(socket_path, "host.fs.stat", timeout=5.0, params={})
    finally:
        gate.set()
        daemon.shutdown()
        thread.join(timeout=2.0)


# --- broker connection admission ----------------------------------------


def test_broker_connection_cap_refuses_excess_and_recovers(
    registry: RootsRegistry, tmp_path: Path
) -> None:
    server = BrokerServer(registry, socket_dir=tmp_path / "sock", max_connections=1)
    socket_path = tmp_path / "broker.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(socket_path))
    listener.listen(4)
    listener.settimeout(0.2)
    server._listener = listener
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        held.connect(str(socket_path))
        _wait_for(lambda: server._live_connections == 1)
        excess = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        excess.settimeout(2.0)
        excess.connect(str(socket_path))
        assert excess.recv(4096) == b""
        excess.close()
        held.close()
        _wait_for(lambda: server._live_connections == 0)
        # Slot freed: a fresh connection is admitted and answered.
        fresh = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        fresh.settimeout(2.0)
        fresh.connect(str(socket_path))
        fresh.sendall(
            (
                json.dumps(
                    {
                        "version": 1,
                        "request_id": "h1",
                        "capability": "broker.hello",
                        "params": {},
                    }
                )
                + "\n"
            ).encode()
        )
        line = fresh.makefile("rb").readline()
        assert json.loads(line)["ok"] is True
        fresh.close()
    finally:
        held.close()
        server.shutdown()
        thread.join(timeout=2.0)


# --- broker inflight frame admission ------------------------------------


def _broker_frame(request_id: str, capability: str, params: dict) -> bytes:
    return (
        json.dumps(
            {
                "version": 1,
                "request_id": request_id,
                "capability": capability,
                "params": params,
            }
        )
        + "\n"
    ).encode()


def test_broker_inflight_cap_typed_refusal_and_stop_reserve(
    registry: RootsRegistry, tmp_path: Path
) -> None:
    server = BrokerServer(
        registry, socket_dir=tmp_path / "sock", max_inflight=2
    )  # ordinary limit 1 + priority reserve 1
    gate = threading.Event()
    entered = threading.Event()

    def dispatch(request, conn_id=None):  # type: ignore[no-untyped-def]
        if request.capability is BrokerCapability.PROCESS_PROBE:
            entered.set()
            gate.wait(10.0)
        return {"capability": request.capability.value}

    server.dispatch = dispatch  # type: ignore[method-assign]
    left, right = socket.socketpair()
    left.settimeout(5.0)
    thread = threading.Thread(target=server._handle_connection, args=(right,), daemon=True)
    thread.start()
    reader = left.makefile("rb")
    try:
        left.sendall(_broker_frame("p1", "broker.process_probe", {}))
        assert entered.wait(5.0)
        # Ordinary saturation: typed refusal frame, connection usable.
        left.sendall(_broker_frame("p2", "broker.process_probe", {}))
        refusal = json.loads(reader.readline())
        assert refusal["request_id"] == "p2"
        assert refusal["ok"] is False
        assert refusal["error"]["code"] == "broker_capacity_exceeded"
        # STOP-class frame admitted through the priority reserve.
        left.sendall(
            _broker_frame(
                "s1",
                "broker.handle_stop",
                {"handle_id": "h" * 32, "generation": 1},
            )
        )
        stopped = json.loads(reader.readline())
        assert stopped["request_id"] == "s1"
        assert stopped["ok"] is True
        gate.set()
        first = json.loads(reader.readline())
        assert first["request_id"] == "p1"
        assert first["ok"] is True
    finally:
        gate.set()
        left.close()
        thread.join(timeout=2.0)


def test_broker_respond_to_gone_peer_does_not_raise(
    registry: RootsRegistry, tmp_path: Path
) -> None:
    server = BrokerServer(registry, socket_dir=tmp_path / "sock")
    gate = threading.Event()
    entered = threading.Event()

    def dispatch(request, conn_id=None):  # type: ignore[no-untyped-def]
        entered.set()
        gate.wait(10.0)
        return {}

    server.dispatch = dispatch  # type: ignore[method-assign]
    left, right = socket.socketpair()
    thread = threading.Thread(target=server._handle_connection, args=(right,), daemon=True)
    thread.start()
    left.sendall(_broker_frame("p1", "broker.process_probe", {}))
    assert entered.wait(5.0)
    left.close()  # peer gone before the answer
    gate.set()
    # Connection state settles (inflight released, state pruned)
    # instead of the request thread dying on BrokenPipe.
    _wait_for(lambda: len(server._connections) == 0)
    thread.join(timeout=2.0)


# --- broker-client pending admission ------------------------------------


def test_broker_client_pending_cap_and_priority_reserve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(broker_client_module, "MAX_PENDING_REQUESTS", 2)
    monkeypatch.setattr(broker_client_module, "_PENDING_RESERVE", 1)
    left, right = socket.socketpair()
    broker = BrokerClient(tmp_path / "broker.sock")
    broker._sock = left
    broker._reader_file = left.makefile("rb")
    broker._dead.clear()
    broker.start_reader()
    outcomes: dict[str, BaseException] = {}

    def call(name: str, capability: BrokerCapability, params: dict) -> None:
        try:
            broker.request(capability, params, timeout_s=10.0)
        except BaseException as exc:  # noqa: BLE001 - recorded for assert
            outcomes[name] = exc

    try:
        first = threading.Thread(
            target=call,
            args=("first", BrokerCapability.PROCESS_PROBE, {}),
            daemon=True,
        )
        first.start()
        _wait_for(lambda: len(broker._pending) == 1)
        # Ordinary share saturated: refused before sending.
        with pytest.raises(BrokerRemoteError) as excinfo:
            broker.request(BrokerCapability.PROCESS_PROBE, {}, timeout_s=2.0)
        assert excinfo.value.code == "broker_capacity_exceeded"
        # STOP admitted through the reserve; beyond the hard cap refused.
        stop = threading.Thread(
            target=call,
            args=(
                "stop",
                BrokerCapability.HANDLE_STOP,
                {"handle_id": "h" * 32, "generation": 1},
            ),
            daemon=True,
        )
        stop.start()
        _wait_for(lambda: len(broker._pending) == 2)
        with pytest.raises(BrokerRemoteError) as excinfo:
            broker.request(
                BrokerCapability.HANDLE_STOP,
                {"handle_id": "h" * 32, "generation": 1},
                timeout_s=2.0,
            )
        assert excinfo.value.code == "broker_capacity_exceeded"
    finally:
        broker.close()
        right.close()
    first.join(timeout=5.0)
    stop.join(timeout=5.0)
    assert outcomes  # blocked callers were released typed, not hung
