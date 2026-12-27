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
    daemon = HostBridgeDaemon(socket_path, max_connections=2, request_timeout_s=2.0)
    thread = _start_daemon(daemon)
    held: list[socket.socket] = []
    try:
        for _ in range(2):
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.connect(str(socket_path))
            held.append(conn)
        _wait_for(lambda: daemon._live_connections == 2)
        # Ordinary work past the cap is refused typed on a
        # priority-only reserve connection...
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.call(socket_path, "host.fs.stat", timeout=2.0, params={})
        assert excinfo.value.code == "bridge_capacity_exceeded"
        # ...while STOP and liveness still get through (Codex P1:
        # one connection per call must not block STOP at the cap).
        assert client.ping(socket_path, timeout=2.0)
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.call(socket_path, "host.process.stop", timeout=2.0, params={})
        assert excinfo.value.code != "bridge_capacity_exceeded"
        assert excinfo.value.code != "connection_closed"
        # Live connections are never evicted: a held one still serves.
        held[0].settimeout(2.0)
        held[0].sendall(client.encode_request("bridge.ping", request_id="held", params={}))
        frame = client.read_frame(held[0].makefile("rb"))
        assert frame is not None
        assert json.loads(frame)["ok"] is True
        # Closing a held connection frees its slot for a new one.
        held[1].close()
        _wait_for(lambda: daemon._live_connections <= 1)
        assert client.ping(socket_path, timeout=2.0)
    finally:
        for conn in held:
            conn.close()
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_one_shot_response_waits_for_reserve_release_before_next_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path, max_connections=1, request_timeout_s=2.0)
    thread = _start_daemon(daemon)
    original_handle = daemon._handle
    settling = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    results: list[dict[str, object]] = []
    errors: list[BaseException] = []
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)

    def hold_cleanup(conn, *, priority_only=False, _class_holder=None):
        result = original_handle(conn, priority_only=priority_only, _class_holder=_class_holder)
        if priority_only and not settling.is_set():
            settling.set()
            assert release.wait(5.0)
        return result

    def ping_once():
        try:
            results.append(client.ping(socket_path, timeout=5.0))
        except BaseException as exc:
            errors.append(exc)
        finally:
            completed.set()

    monkeypatch.setattr(daemon, "_handle", hold_cleanup)
    ping_thread = threading.Thread(target=ping_once, daemon=True)
    try:
        held.connect(str(socket_path))
        _wait_for(lambda: daemon._live_connections == 1)
        ping_thread.start()
        assert settling.wait(5.0)
        # Healthy one-shot client must not expose the response while its
        # reserve socket is still counted, even when cleanup is delayed.
        assert not completed.wait(0.25)
        assert daemon._live_connections == 2
        release.set()
        assert completed.wait(5.0)
        assert not errors and results == [{"pong": True}]
        assert daemon._live_connections == 1
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.call(socket_path, "host.process.stop", params={}, timeout=2.0)
        assert excinfo.value.code not in {"bridge_capacity_exceeded", "connection_closed"}
    finally:
        release.set()
        ping_thread.join(timeout=5.0)
        held.close()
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
        # Past the cap, a priority-only reserve connection still
        # serves hello/STOP-class frames and refuses ordinary ones
        # typed instead of closing before the capability is read.
        reserve = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        reserve.settimeout(2.0)
        reserve.connect(str(socket_path))
        reserve_reader = reserve.makefile("rb")
        reserve.sendall(_broker_frame("x1", "broker.process_probe", {}))
        refusal = json.loads(reserve_reader.readline())
        assert refusal["error"]["code"] == "broker_capacity_exceeded"
        reserve.sendall(_broker_frame("x2", "broker.hello", {}))
        assert json.loads(reserve_reader.readline())["ok"] is True
        # Reserve exhausted too: the next connection is closed
        # before any protocol bytes.
        excess = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        excess.settimeout(2.0)
        excess.connect(str(socket_path))
        assert excess.recv(4096) == b""
        excess.close()
        reserve_reader.close()
        reserve.close()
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


def test_broker_non_string_capability_typed_refusal_connection_usable(
    registry: RootsRegistry, tmp_path: Path
) -> None:
    # Codex P2: capability [] / {} is unhashable; admission must not
    # crash the connection loop, the validator answers typed.
    server = BrokerServer(registry, socket_dir=tmp_path / "sock")
    left, right = socket.socketpair()
    left.settimeout(5.0)
    thread = threading.Thread(target=server._handle_connection, args=(right,), daemon=True)
    thread.start()
    reader = left.makefile("rb")
    try:
        for bad in ([], {}):
            left.sendall(
                (
                    json.dumps(
                        {
                            "version": 1,
                            "request_id": "bad",
                            "capability": bad,
                            "params": {},
                        }
                    )
                    + "\n"
                ).encode()
            )
            answer = json.loads(reader.readline())
            assert answer["ok"] is False
            assert answer["error"]["code"] == "unknown_capability"
        left.sendall(_broker_frame("h1", "broker.hello", {}))
        assert json.loads(reader.readline())["ok"] is True
    finally:
        left.close()
        thread.join(timeout=2.0)


def test_cul_capacity_refusal_does_not_kill_live_backend(tmp_path: Path) -> None:
    # Codex P2: a capacity refusal never relayed the frame; the
    # healthy CUL must not be killed for transient overload.
    from host_bridge.cul_mcp import CulMcpBackend
    from host_bridge.desktop import DesktopConfig, DesktopError

    class _CapacityClient:
        def request(self, capability, params, *, timeout_s):  # type: ignore[no-untyped-def]
            raise BrokerRemoteError("broker_capacity_exceeded", "broker request capacity exceeded")

    config = DesktopConfig(
        backend="cul",
        binary=tmp_path / "fake-cul",
        sha256="a" * 64,
        allowlist=(),
        screenshots_dir=tmp_path,
        screenshots_root_id="ws",
    )
    backend = CulMcpBackend(config, broker_client=_CapacityClient())  # type: ignore[arg-type]
    backend._broker_handle_id = "h" * 32
    backend._broker_generation = 1
    kills: list[bool] = []
    backend._kill_tree = lambda: kills.append(True)  # type: ignore[method-assign]
    with pytest.raises(DesktopError) as excinfo:
        backend._call_via_broker("tools/call", {}, token=None, default_timeout_s=5.0)
    assert excinfo.value.code == "broker_capacity_exceeded"
    assert kills == []
    assert backend._broker_handle_id == "h" * 32


def test_systemctl_settlement_probe_is_priority() -> None:
    # Codex P2: STOP must be able to confirm settlement, not only
    # kill: show_load_active shares the priority reserve with
    # kill_scope in server frame admission (client mirrors it).
    from host_bridge.broker_server import _frame_admission

    for operation, expected in (
        ("kill_scope", True),
        ("show_load_active", True),
        ("list_bridge_scopes", False),
        ("show_control_group", False),
    ):
        line = _broker_frame("r", "broker.systemctl", {"operation": operation})
        assert _frame_admission(line) == ("r", expected)


def test_broker_reserve_connection_promoted_when_slot_frees(
    registry: RootsRegistry, tmp_path: Path
) -> None:
    # Codex P2: priority_only must not stick for the life of the
    # worker connection after ordinary capacity frees.
    server = BrokerServer(registry, socket_dir=tmp_path / "sock", max_connections=1)
    server.dispatch = lambda request, conn_id=None: {"ok": True}  # type: ignore[method-assign]
    socket_path = tmp_path / "broker.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(socket_path))
    listener.listen(4)
    listener.settimeout(0.2)
    server._listener = listener
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    reserve = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        held.connect(str(socket_path))
        _wait_for(lambda: server._live_connections == 1)
        reserve.settimeout(5.0)
        reserve.connect(str(socket_path))
        reader = reserve.makefile("rb")
        reserve.sendall(_broker_frame("o1", "broker.process_probe", {}))
        assert json.loads(reader.readline())["error"]["code"] == ("broker_capacity_exceeded")
        held.close()
        _wait_for(lambda: server._ordinary_connections == 0)
        reserve.sendall(_broker_frame("o2", "broker.process_probe", {}))
        answer = json.loads(reader.readline())
        assert answer["request_id"] == "o2"
        assert answer["ok"] is True
        reader.close()
    finally:
        held.close()
        reserve.close()
        server.shutdown()
        thread.join(timeout=2.0)


def test_daemon_reserve_connection_promoted_when_slot_frees(
    tmp_path: Path,
) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path, max_connections=1, request_timeout_s=10.0)
    thread = _start_daemon(daemon)
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    reserve = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        held.connect(str(socket_path))
        _wait_for(lambda: daemon._live_connections == 1)
        reserve.settimeout(5.0)
        reserve.connect(str(socket_path))
        reader = reserve.makefile("rb")
        reserve.sendall(client.encode_request("bridge.ping", request_id="p1", params={}))
        frame = client.read_frame(reader)
        assert frame is not None and json.loads(frame)["ok"] is True
        held.close()
        _wait_for(lambda: daemon._ordinary_connections == 0)
        reserve.sendall(client.encode_request("host.fs.stat", request_id="s1", params={}))
        frame = client.read_frame(reader)
        assert frame is not None
        payload = json.loads(frame)
        # Promoted: ordinary request reaches dispatch (typed params
        # refusal), not the reserve capacity refusal.
        assert payload["error"]["code"] != "bridge_capacity_exceeded"
        reader.close()
    finally:
        held.close()
        reserve.close()
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_broker_pathological_json_typed_answer_connection_usable(
    registry: RootsRegistry, tmp_path: Path
) -> None:
    # Codex P2: 4400-digit int (ValueError) and deep nesting
    # (RecursionError) in admission pre-parse must not close the
    # multiplexed connection; the frame handler answers typed.
    server = BrokerServer(registry, socket_dir=tmp_path / "sock")
    left, right = socket.socketpair()
    left.settimeout(5.0)
    thread = threading.Thread(target=server._handle_connection, args=(right,), daemon=True)
    thread.start()
    reader = left.makefile("rb")
    try:
        left.sendall(b'{"version":1,"request_id":"n","capability":"broker.hello","params":{"x":')
        left.sendall(b"9" * 4400 + b"}}\n")
        answer = json.loads(reader.readline())
        assert answer["ok"] is False
        left.sendall(b"[" * 10000 + b"]" * 10000 + b"\n")
        answer = json.loads(reader.readline())
        assert answer["ok"] is False
        left.sendall(_broker_frame("h1", "broker.hello", {}))
        assert json.loads(reader.readline())["ok"] is True
    finally:
        left.close()
        thread.join(timeout=2.0)


def test_capacity_refusals_classify_no_effect() -> None:
    # Codex P2: admission refusals precede any mutation; the effect
    # journal must record no_effect (stop_refused), not unknown.
    from core.bridge_effect_recorder import OUTCOME_NO_EFFECT, BridgeEffectRecorder

    for code in (
        "bridge_capacity_exceeded",
        "broker_capacity_exceeded",
        "write_capacity_exceeded",
    ):
        outcome, reason = BridgeEffectRecorder._classify_error(
            code, "capacity exceeded", capability="host.process.stop", is_retry=False
        )
        assert outcome == OUTCOME_NO_EFFECT
        assert reason is None
