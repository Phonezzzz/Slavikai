"""Broker process + confined worker integration (E03-T11 §9.2).

Design: docs/refinement/e03-t11-daemon-fs-boundary-design.md §5.2/§9.2.
Everything runs offline on isolated HOME/XDG_RUNTIME_DIR/config with a
fake CUL binary (pinned by SHA-256 in the test config) — never the
owner's live session, never a real desktop (§9.3 is owner-live only).
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from host_bridge import client
from host_bridge.broker import BrokerCapability
from host_bridge.broker_client import (
    BROKER_ENV_VAR,
    BrokerClient,
    BrokerRemoteError,
    broker_socket_path,
    parse_broker_env,
)
from host_bridge.confinement import CONFINEMENT_ENV_VAR, landlock_abi
from host_bridge.daemon import BridgeConfigError
from host_bridge.desktop import CUL_PINNED_VERSION
from host_bridge.fs import CONFIG_ENV_VAR

_REPO_ROOT = Path(__file__).resolve().parents[1]

_FAKE_CUL = """#!/usr/bin/env python3
import json
import os
import sys

marker = os.path.join(os.environ["HOME"], "cul-spawns.log")
with open(marker, "a", encoding="utf-8") as fh:
    fh.write(str(os.getpid()) + "\\n")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg.get("method")
    if method == "initialize":
        result = {"serverInfo": {"name": "fake-cul", "version": "__VERSION__"}}
    elif method == "tools/call":
        name = (msg.get("params") or {}).get("name")
        if name == "doctor":
            structured = {
                "readiness": {
                    "blockers": [],
                    "can_register_mcp_tools": True,
                    "can_build_accessibility_tree": True,
                    "can_query_windows": True,
                    "can_focus_apps": True,
                    "can_focus_windows": True,
                    "can_send_development_input": True,
                },
                "capabilities": {},
            }
        elif name == "list_windows":
            structured = {"windows": []}
        elif name == "get_app_state":
            trees = os.path.join(
                os.environ["XDG_RUNTIME_DIR"], "computer-use-linux", "trees"
            )
            os.makedirs(trees, exist_ok=True)
            spill_path = os.path.join(trees, "snap-test.json")
            with open(spill_path, "w", encoding="utf-8") as fh:
                json.dump(
                    [
                        {"index": 0, "role": "frame", "name": "Files"},
                        {"index": 1, "role": "text", "name": "tail"},
                    ],
                    fh,
                )
            structured = {
                "accessibility_tree_spill": {"path": spill_path, "node_count": 2}
            }
        elif name == "announce_evil_spill":
            evil_path = os.path.join(os.environ["HOME"], "evil.json")
            with open(evil_path, "w", encoding="utf-8") as fh:
                json.dump([{"index": 0, "role": "frame"}], fh)
            structured = {
                "accessibility_tree_spill": {"path": evil_path, "node_count": 1}
            }
        else:
            structured = {}
        result = {
            "content": [{"type": "text", "text": json.dumps(structured)}],
            "structuredContent": structured,
            "isError": False,
        }
    else:
        result = {}
    sys.stdout.write(
        json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\\n"
    )
    sys.stdout.flush()
"""


class _Env:
    def __init__(self, tmp_path: Path) -> None:
        self.home = tmp_path / "home"
        self.ws = self.home / "Project" / "ws"
        self.docs = self.home / "Documents" / "docs"
        for path in (self.ws, self.docs):
            path.mkdir(parents=True)
        (self.ws / "hello.txt").write_text("hello\n", encoding="utf-8")
        fake = self.home / "fake-cul"
        fake.write_text(_FAKE_CUL.replace("__VERSION__", CUL_PINNED_VERSION), encoding="utf-8")
        fake.chmod(0o755)
        self.fake_cul = fake
        self.fake_sha = hashlib.sha256(fake.read_bytes()).hexdigest()
        config = self.home / ".config" / "slavikai" / "host-bridge.json"
        config.parent.mkdir(parents=True)
        config.write_text(
            json.dumps(
                {
                    "roots": [
                        {"id": "ws", "path": str(self.ws), "mode": "rw"},
                        {"id": "docs", "path": str(self.docs), "mode": "ro"},
                    ],
                    "process_profiles": [
                        {
                            "id": "true",
                            "binary": "/bin/true",
                            "cwd": {"root_id": "ws", "path": "."},
                        },
                        {
                            "id": "sleep",
                            "binary": "/bin/sleep",
                            "args": [
                                {
                                    "name": "seconds",
                                    "kind": "int",
                                    "required": True,
                                    "min": 1,
                                    "max": 30,
                                }
                            ],
                            "cwd": {"root_id": "ws", "path": "."},
                            "timeout_s": 30,
                        },
                    ],
                    "desktop": {
                        "binary": str(fake),
                        "sha256": self.fake_sha,
                        "allowlist": ["org.example.App"],
                        "screenshots_dir": str(self.ws / "shots"),
                    },
                }
            ),
            encoding="utf-8",
        )
        self.runtime_dir = tmp_path / "run"
        self.runtime_dir.mkdir()
        # systemctl --user derives the bus from XDG_RUNTIME_DIR; link
        # the real bus/systemd entries like the slice-1 e2e does (the
        # sweep only touches this socket-dir namespace).
        real_runtime = os.environ.get("XDG_RUNTIME_DIR", "")
        if real_runtime:
            for name in ("bus", "systemd"):
                source = Path(real_runtime) / name
                if source.exists() or source.is_symlink():
                    (self.runtime_dir / name).symlink_to(source)
        self.socket_dir = self.runtime_dir / "slavikai"
        self.worker_socket = self.socket_dir / "host-bridge.sock"
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLAVIK_HOST_BRIDGE_")}
        env.update(
            {
                "HOME": str(self.home),
                "XDG_RUNTIME_DIR": str(self.runtime_dir),
                "PYTHONPATH": str(_REPO_ROOT),
                CONFIG_ENV_VAR: str(config),
                # Read spawns (list_windows/doctor) need no Wayland;
                # keep the session type unset so control stays gated.
                "XDG_SESSION_TYPE": "",
            }
        )
        env.pop("WAYLAND_DISPLAY", None)
        self.env = env

    def cul_pids(self) -> list[int]:
        marker = self.home / "cul-spawns.log"
        if not marker.exists():
            return []
        return [int(line) for line in marker.read_text(encoding="utf-8").splitlines() if line]


def _start(env: _Env, module: str, extra_env: dict[str, str]) -> subprocess.Popen[str]:
    proc_env = dict(env.env)
    proc_env.update(extra_env)
    return subprocess.Popen(
        [sys.executable, "-m", module],
        env=proc_env,
        cwd=_REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _stop(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10.0)


def _wait_socket(proc: subprocess.Popen[str], path: Path, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"process exited {proc.returncode}; stderr={stderr}")
        if path.exists():
            return
        time.sleep(0.1)
    raise AssertionError(f"socket {path} did not appear")


@pytest.fixture()
def broker_env(tmp_path: Path) -> Iterator[tuple[_Env, subprocess.Popen[str]]]:
    env = _Env(tmp_path)
    broker = _start(env, "host_bridge.broker_server", {})
    try:
        _wait_socket(broker, broker_socket_path(env.socket_dir))
        yield env, broker
    finally:
        _stop(broker)


def _broker_client(env: _Env) -> BrokerClient:
    broker = BrokerClient(broker_socket_path(env.socket_dir))
    broker.connect()
    broker.start_reader()
    return broker


def _raw_broker_frame(env: _Env, payload: dict[str, object]) -> dict[str, object]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(10.0)
        sock.connect(str(broker_socket_path(env.socket_dir)))
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        line = sock.makefile("rb").readline()
    return json.loads(line)


def test_parse_broker_env() -> None:
    # Default-on (§9.3 proven 2026-12-19/20): unset means enforced.
    assert parse_broker_env({}) is True
    assert parse_broker_env({BROKER_ENV_VAR: "enforced"}) is True
    assert parse_broker_env({BROKER_ENV_VAR: "disabled"}) is False
    with pytest.raises(BridgeConfigError):
        parse_broker_env({BROKER_ENV_VAR: "yes"})


def test_broker_rejects_outside_closed_protocol(
    broker_env: tuple[_Env, subprocess.Popen[str]],
) -> None:
    env, _broker = broker_env
    cases: list[tuple[dict[str, object], str]] = [
        (
            {"version": 1, "request_id": "r1", "capability": "broker.exec", "params": {}},
            "unknown_capability",
        ),
        (
            {
                "version": 1,
                "request_id": "r2",
                "capability": "broker.cul_spawn",
                "params": {
                    "expected_sha256": env.fake_sha,
                    "argv": ["/bin/sh"],
                },
            },
            "unknown_field",
        ),
        (
            {
                "version": 1,
                "request_id": "r3",
                "capability": "broker.gdbus",
                "params": {"command": "call_anything"},
            },
            "invalid_params",
        ),
        (
            {
                "version": 1,
                "request_id": "r4",
                "capability": "broker.systemctl",
                "params": {
                    "operation": "kill_scope",
                    "unit_name": "someone-else.scope",
                    "signal": "SIGKILL",
                },
            },
            "unit_outside_namespace",
        ),
        (
            {
                "version": 1,
                "request_id": "r5",
                "capability": "broker.cgroup_kill",
                "params": {"unit_name": "slavikai-bridge-000000000000-x.scope"},
            },
            "unit_outside_namespace",
        ),
        (
            {
                "version": 1,
                "request_id": "r6",
                "capability": "broker.process_spawn",
                "params": {
                    "profile_id": "nope",
                    "slot_values": [],
                    "process_id": uuid.uuid4().hex,
                    "timeout_s": 5,
                },
            },
            "unknown_profile",
        ),
        (
            {
                "version": 1,
                "request_id": "r7",
                "capability": "broker.cul_spawn",
                "params": {"expected_sha256": "0" * 64},
            },
            "pinned_hash_mismatch",
        ),
        (
            {
                "version": 1,
                "request_id": "r8",
                "capability": "broker.process_spawn",
                "params": {
                    "profile_id": "sleep",
                    "slot_values": ["999"],
                    "process_id": uuid.uuid4().hex,
                    "timeout_s": 5,
                },
            },
            "invalid_args",
        ),
    ]
    for payload, code in cases:
        answer = _raw_broker_frame(env, payload)
        assert answer["ok"] is False, payload
        error = answer["error"]
        assert isinstance(error, dict) and error["code"] == code, (payload, answer)


def test_broker_cul_spawn_stdio_stop_idempotent_and_generation_bound(
    broker_env: tuple[_Env, subprocess.Popen[str]],
) -> None:
    env, _broker = broker_env
    broker = _broker_client(env)
    try:
        hello = broker.request(BrokerCapability.HELLO, {})
        assert hello["protocol_version"] == 1
        spawned = broker.request(
            BrokerCapability.CUL_SPAWN,
            {
                "expected_sha256": env.fake_sha,
                "principal_id": "p1",
                "run_id": "run-1",
                "for_read": True,
            },
        )
        handle_id = str(spawned["handle_id"])
        generation = int(spawned["generation"])  # type: ignore[arg-type]
        assert spawned["sha256"] == env.fake_sha

        # A second live CUL for the same binding is refused: the
        # restarted-worker duplicate-backend case cannot be created.
        with pytest.raises(BrokerRemoteError) as conflict:
            broker.request(
                BrokerCapability.CUL_SPAWN,
                {
                    "expected_sha256": env.fake_sha,
                    "principal_id": "p1",
                    "run_id": "run-1",
                    "for_read": True,
                },
            )
        assert conflict.value.code == "handle_conflict"

        live = broker.request(BrokerCapability.LIVE_HANDLES, {})["handles"]
        assert isinstance(live, list) and len(live) == 1
        assert live[0]["principal_id"] == "p1" and live[0]["run_id"] == "run-1"

        relayed = broker.request(
            BrokerCapability.CUL_STDIO,
            {
                "handle_id": handle_id,
                "generation": generation,
                "payload": {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            },
        )
        frame = relayed["frame"]
        assert isinstance(frame, dict)
        assert frame["result"]["serverInfo"]["version"] == CUL_PINNED_VERSION

        # Stale generation and foreign handles are typed refusals,
        # never a kill/address of the current incarnation.
        with pytest.raises(BrokerRemoteError) as stale:
            broker.request(
                BrokerCapability.HANDLE_STOP,
                {"handle_id": handle_id, "generation": generation + 1},
            )
        assert stale.value.code == "stale_generation"
        with pytest.raises(BrokerRemoteError) as foreign:
            broker.request(
                BrokerCapability.HANDLE_STOP,
                {"handle_id": uuid.uuid4().hex, "generation": 1},
            )
        assert foreign.value.code == "unknown_handle"

        stopped = broker.request(
            BrokerCapability.HANDLE_STOP,
            {"handle_id": handle_id, "generation": generation},
        )
        assert stopped["confirmed"] is True
        assert stopped["already_stopped"] is False
        again = broker.request(
            BrokerCapability.HANDLE_STOP,
            {"handle_id": handle_id, "generation": generation},
        )
        assert again["confirmed"] is True
        assert again["already_stopped"] is True
        assert broker.request(BrokerCapability.LIVE_HANDLES, {})["handles"] == []
        pids = env.cul_pids()
        assert len(pids) == 1
        with pytest.raises(ProcessLookupError):
            os.kill(pids[0], 0)
    finally:
        broker.close()


def test_broker_gdbus_enum_without_session_is_typed(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    broker = _start(
        env,
        "host_bridge.broker_server",
        {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/nonexistent-broker-test/bus"},
    )
    try:
        _wait_socket(broker, broker_socket_path(env.socket_dir))
        _gdbus_typed_body(env)
    finally:
        _stop(broker)


def _gdbus_typed_body(env: _Env) -> None:
    broker = _broker_client(env)
    try:
        # No session bus in the isolated env: atspi reads answer
        # None (best-effort semantics), indicator is typed refusal.
        address = broker.request(BrokerCapability.GDBUS, {"command": "atspi_bus_address"})
        assert address["address"] is None
        role = broker.request(
            BrokerCapability.GDBUS,
            {"command": "atspi_role", "object_ref": ":1.42/org/a11y/atspi/accessible/1"},
        )
        assert role["role"] is None
        with pytest.raises(BrokerRemoteError) as indicator:
            broker.request(BrokerCapability.GDBUS, {"command": "indicator_state"})
        assert indicator.value.code == "indicator_unavailable"
    finally:
        broker.close()


def _wait_capabilities(env: _Env, proc: subprocess.Popen[str]) -> dict[str, object]:
    _wait_socket(proc, env.worker_socket)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            return client.call(env.worker_socket, "bridge.capabilities", timeout=5.0)
        except (client.BridgeClientError, OSError):
            if proc.poll() is not None:
                raise AssertionError(
                    f"worker exited {proc.returncode}; "
                    f"stderr={proc.stderr.read() if proc.stderr else ''}"
                ) from None
            time.sleep(0.1)
    raise AssertionError("worker did not serve capabilities")


@pytest.mark.skipif(landlock_abi() is None, reason="Landlock unavailable on this host")
def test_confined_worker_with_broker_e2e_and_restart_reconcile(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    broker = _start(env, "host_bridge.broker_server", {})
    worker: subprocess.Popen[str] | None = None
    try:
        _wait_socket(broker, broker_socket_path(env.socket_dir))
        worker_env = {CONFINEMENT_ENV_VAR: "enforced", BROKER_ENV_VAR: "enforced"}
        worker = _start(env, "host_bridge", worker_env)
        capabilities = _wait_capabilities(env, worker)
        # Profiles + desktop configured AND confinement enforced: the
        # worker serves instead of refusing (broker present).
        assert capabilities["confinement"] == "enforced"
        assert capabilities["broker"] == "connected"

        read = client.call(
            env.worker_socket,
            "host.fs.read",
            params={"root_id": "ws", "path": "hello.txt"},
        )
        assert read["content"] == "hello\n"

        # Desktop read spawns the fake CUL through the broker.
        windows = client.call(
            env.worker_socket,
            "host.desktop.list_windows",
            principal_id="p1",
            run_id="run-1",
            timeout=30.0,
        )
        assert windows["windows"] == []
        # Startup doctor probe spawned (and stopped) a transient CUL;
        # the run backend is the last spawn and stays alive.
        first_pids = env.cul_pids()
        assert len(first_pids) >= 1
        run_pid = first_pids[-1]
        os.kill(run_pid, 0)  # alive in the broker

        # Process profile through the broker (skip the assertion
        # path when the enforcement probe cannot pass here, like the
        # process integration tests do).
        caps = capabilities["capabilities"]
        assert isinstance(caps, list)
        if "host.process.run" in caps:
            run = client.call(
                env.worker_socket,
                "host.process.run",
                principal_id="p1",
                run_id="run-1",
                params={"profile_id": "true", "args": []},
                timeout=30.0,
            )
            process_id = str(run["process_id"])
            deadline = time.monotonic() + 30.0
            state = ""
            while time.monotonic() < deadline:
                poll = client.call(
                    env.worker_socket,
                    "host.process.poll",
                    principal_id="p1",
                    run_id="run-1",
                    params={"process_id": process_id},
                    timeout=10.0,
                )
                state = str(poll["state"])
                if state in ("exited", "killed", "timeout", "spawn_failed"):
                    break
                time.sleep(0.1)
            assert state == "exited", poll

        # Worker crash: the CUL stays alive in the broker. The new
        # worker must reconcile live_handles (terminate confirmedly)
        # before admitting new desktop work — no second CUL beside
        # the old one.
        worker.kill()
        worker.wait(timeout=10.0)
        os.kill(run_pid, 0)  # still alive after worker death
        worker = _start(env, "host_bridge", worker_env)
        capabilities = _wait_capabilities(env, worker)
        assert capabilities["broker"] == "connected"
        with pytest.raises(ProcessLookupError):
            os.kill(run_pid, 0)
        windows = client.call(
            env.worker_socket,
            "host.desktop.list_windows",
            principal_id="p1",
            run_id="run-1",
            timeout=30.0,
        )
        assert windows["windows"] == []
        second_pids = env.cul_pids()
        assert len(second_pids) > len(first_pids)
        os.kill(second_pids[-1], 0)

        # Broker death: fs keeps serving, spawn families hide and
        # answer typed unavailable (no silent in-worker fallback).
        broker.kill()
        broker.wait(timeout=10.0)
        deadline = time.monotonic() + 15.0
        broker_state = ""
        while time.monotonic() < deadline:
            capabilities = client.call(env.worker_socket, "bridge.capabilities", timeout=5.0)
            broker_state = str(capabilities["broker"])
            if broker_state == "unavailable":
                break
            time.sleep(0.1)
        assert broker_state == "unavailable"
        caps = capabilities["capabilities"]
        assert isinstance(caps, list)
        assert "host.process.run" not in caps
        assert "host.desktop.list_windows" not in caps
        read = client.call(
            env.worker_socket,
            "host.fs.read",
            params={"root_id": "ws", "path": "hello.txt"},
        )
        assert read["content"] == "hello\n"
    finally:
        if worker is not None:
            _stop(worker)
        _stop(broker)


def test_confined_worker_without_broker_still_refuses_spawn_surfaces(
    tmp_path: Path,
) -> None:
    env = _Env(tmp_path)
    proc_env = dict(env.env)
    proc_env[CONFINEMENT_ENV_VAR] = "enforced"
    # Broker default-on: the "not enabled" refusal is now the
    # explicit opt-out path.
    proc_env[BROKER_ENV_VAR] = "disabled"
    completed = subprocess.run(
        [sys.executable, "-m", "host_bridge"],
        env=proc_env,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 2
    assert "broker not enabled" in completed.stderr
    assert not env.worker_socket.exists()


def test_broker_default_on_absent_refuses_worker_start(tmp_path: Path) -> None:
    # Both flags unset (default-on) and no broker running: the
    # worker refuses startup typed, never serves unconfined.
    env = _Env(tmp_path)
    proc_env = dict(env.env)
    proc_env.pop(CONFINEMENT_ENV_VAR, None)
    proc_env.pop(BROKER_ENV_VAR, None)
    completed = subprocess.run(
        [sys.executable, "-m", "host_bridge"],
        env=proc_env,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 2
    assert "broker" in completed.stderr
    # The socket file was bound before the broker connect, but
    # nothing serves on it after the typed refusal.
    with pytest.raises((ConnectionRefusedError, FileNotFoundError)):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(2.0)
            conn.connect(str(env.worker_socket))


def test_broker_enabled_but_absent_refuses_worker_start(tmp_path: Path) -> None:
    env = _Env(tmp_path)
    proc_env = dict(env.env)
    proc_env[CONFINEMENT_ENV_VAR] = "enforced"
    proc_env[BROKER_ENV_VAR] = "enforced"
    completed = subprocess.run(
        [sys.executable, "-m", "host_bridge"],
        env=proc_env,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 2
    assert "broker" in completed.stderr


def test_registry_unconfirmed_stop_stays_live_and_process_handles_coexist() -> None:
    from host_bridge.broker import (
        BrokerHandleRegistry,
        HandleKind,
        validate_broker_request,
    )

    registry = BrokerHandleRegistry()
    cul = registry.register(HandleKind.CUL, principal_id="p", run_id="r")
    outcome = registry.stop(cul.handle_id, cul.generation)
    assert outcome.already_stopped is False
    # Settlement unconfirmed: still live, binding still occupied.
    assert [h["handle_id"] for h in registry.live_handles()] == [cul.handle_id]
    with pytest.raises(Exception) as conflict:
        registry.register(HandleKind.CUL, principal_id="p", run_id="r")
    assert getattr(conflict.value, "code", "") == "handle_conflict"
    registry.confirm_stopped(cul.handle_id)
    assert registry.live_handles() == ()
    again = registry.register(HandleKind.CUL, principal_id="p", run_id="r")
    assert again.generation == cul.generation + 1

    # Several process handles in one run coexist (worker cap is
    # MAX_RUNNING_PROCESSES, not one-per-run).
    first = registry.register(
        HandleKind.PROCESS, principal_id="p", run_id="r", unit_name="u1.scope"
    )
    second = registry.register(
        HandleKind.PROCESS, principal_id="p", run_id="r", unit_name="u2.scope"
    )
    assert first.handle_id != second.handle_id

    # Slot limit aligns with the process contract (MAX_ARGS = 64).
    request = validate_broker_request(
        {
            "version": 1,
            "request_id": "r",
            "capability": "broker.process_spawn",
            "params": {
                "profile_id": "p",
                "slot_values": ["x"] * 64,
                "process_id": "a" * 32,
                "timeout_s": 5,
            },
        },
        unit_namespace="abc123def456",
        known_profile_ids={"p"},
    )
    assert request.capability == "broker.process_spawn"


def test_broker_client_send_is_deadline_bounded() -> None:
    import socket as socket_module

    from host_bridge.broker_client import BrokerClient, BrokerRequestTimeout

    left, right = socket_module.socketpair()
    try:
        broker = BrokerClient(Path("/nonexistent/broker.sock"))
        broker._sock = left
        broker._dead.clear()
        # Fill the socket buffer: the peer never reads.
        left.setblocking(False)
        try:
            while True:
                left.send(b"x" * 65536)
        except BlockingIOError:
            pass
        left.setblocking(True)
        started = time.monotonic()
        with pytest.raises(BrokerRequestTimeout):
            broker._send(b"y" * 65536, timeout_s=0.2)
        assert time.monotonic() - started < 2.0
        # Nothing was written (buffer stayed full): the stream is
        # still in sync and the connection survives.
        assert broker.alive
    finally:
        left.close()
        right.close()

    # Partial send: a frame larger than the socket buffer is only
    # partly written before the deadline. The stream is then
    # desynced and the transport must be torn down, never reused
    # for the next frame (Codex P2, PR #421).
    left, right = socket_module.socketpair()
    try:
        broker = BrokerClient(Path("/nonexistent/broker.sock"))
        broker._sock = left
        broker._dead.clear()
        with pytest.raises(BrokerRequestTimeout):
            broker._send(b"z" * 1048576, timeout_s=0.2)
        assert not broker.alive
    finally:
        left.close()
        right.close()


def test_unit_kill_primitives_are_generation_bound() -> None:
    """§5.2: kill_scope/cgroup_kill by unit name alone must not kill
    a live handle's scope (DOT P1 on PR #421); only an orphan scope
    with no live owner may be killed name-only (startup sweep)."""
    from host_bridge.broker import (
        BrokerError,
        BrokerHandleRegistry,
        HandleKind,
        validate_broker_request,
    )

    namespace = "abc123def456"
    unit = f"slavikai-bridge-{namespace}-{'a' * 32}.scope"
    orphan = f"slavikai-bridge-{namespace}-{'b' * 32}.scope"

    # Protocol shape: the binding pair is both-or-neither on both
    # kill primitives and on the show probes.
    for capability, params in (
        (
            "broker.systemctl",
            {"operation": "kill_scope", "unit_name": unit, "signal": "SIGKILL"},
        ),
        ("broker.cgroup_kill", {"unit_name": unit}),
    ):
        bound = dict(params, handle_id="h1", generation=1)
        request = validate_broker_request(
            {"version": 1, "request_id": "r", "capability": capability, "params": bound},
            unit_namespace=namespace,
        )
        assert request.params["handle_id"] == "h1"
        for half in ({"handle_id": "h1"}, {"generation": 1}):
            with pytest.raises(BrokerError) as invalid:
                validate_broker_request(
                    {
                        "version": 1,
                        "request_id": "r",
                        "capability": capability,
                        "params": dict(params, **half),
                    },
                    unit_namespace=namespace,
                )
            assert invalid.value.code == "invalid_params"

    registry = BrokerHandleRegistry()
    handle = registry.register(HandleKind.PROCESS, principal_id="p", run_id="r", unit_name=unit)

    def check(
        unit_name: str,
        handle_id: object,
        generation: object,
        *,
        require: bool = True,
    ) -> object:
        return registry.check_unit_binding(
            unit_name, handle_id, generation, require_for_live=require
        )

    # Name-only kill of a live owner's unit: typed refusal.
    with pytest.raises(BrokerError) as missing:
        check(unit, None, None)
    assert missing.value.code == "generation_required"
    # Stale generation and foreign handle: typed refusals, no kill.
    with pytest.raises(BrokerError) as stale:
        check(unit, handle.handle_id, handle.generation + 1)
    assert stale.value.code == "stale_generation"
    with pytest.raises(BrokerError) as foreign:
        check(unit, uuid.uuid4().hex, 1)
    assert foreign.value.code == "unknown_handle"
    # The right handle naming another unit is a mismatch, and a
    # binding supplied for an orphan unit must still resolve.
    with pytest.raises(BrokerError) as mismatch:
        check(orphan, handle.handle_id, handle.generation)
    assert mismatch.value.code == "handle_unit_mismatch"
    with pytest.raises(BrokerError) as orphan_foreign:
        check(orphan, uuid.uuid4().hex, 1)
    assert orphan_foreign.value.code == "unknown_handle"
    # Current generation passes; repeat after settlement stays
    # idempotent, and name-only cleanup of a settled/orphan scope
    # (startup sweep) remains allowed.
    assert check(unit, handle.handle_id, handle.generation) is handle
    assert check(orphan, None, None) is None
    registry.confirm_stopped(handle.handle_id)
    assert check(unit, handle.handle_id, handle.generation) is handle
    assert check(unit, None, None) is None
    # A new live incarnation owning the same unit supersedes the
    # settled binding: the old generation must not kill it.
    successor = registry.register(HandleKind.PROCESS, principal_id="p", run_id="r", unit_name=unit)
    with pytest.raises(BrokerError) as superseded:
        check(unit, handle.handle_id, handle.generation)
    assert superseded.value.code == "stale_generation"
    assert check(unit, successor.handle_id, successor.generation) is successor
    # Read-only probes may omit the binding (orphan sweep), but a
    # supplied stale binding is still rejected.
    assert check(unit, None, None, require=False) is successor
    with pytest.raises(BrokerError) as probe_stale:
        check(unit, successor.handle_id, successor.generation + 1, require=False)
    assert probe_stale.value.code == "stale_generation"


def test_broker_spawner_stop_carries_generation_binding(tmp_path: Path) -> None:
    """Worker side of §5.2: signal/kill/settlement probe carry the
    handle binding; a handle without one sends no name-only kill."""
    from host_bridge.process import BrokerProcessSpawner, SpawnHandle

    calls: list[tuple[object, dict[str, object]]] = []

    class _FakeClient:
        def request(
            self,
            capability: object,
            params: dict[str, object],
            *,
            timeout_s: float = 10.0,
        ) -> dict[str, object]:
            calls.append((capability, dict(params)))
            return {"load_state": "not-found", "active_state": "inactive"}

    spawner = BrokerProcessSpawner(_FakeClient())  # type: ignore[arg-type]
    bound = SpawnHandle(
        popen=None,
        unit_name="slavikai-bridge-abc123def456-x.scope",
        cgroup_path=None,
        run_dir=tmp_path,
        broker_handle_id="handle-1",
        broker_generation=3,
    )
    spawner.signal_tree(bound, signal.SIGTERM)
    spawner.kill_all(bound)
    assert spawner.cgroup_empty(bound) is True
    assert [params.get("handle_id") for _cap, params in calls] == ["handle-1"] * 3
    assert [params.get("generation") for _cap, params in calls] == [3, 3, 3]

    # No binding (spawn outcome unknown): no kill is sent at all —
    # settlement stays unconfirmed instead of a name-only kill.
    calls.clear()
    unbound = SpawnHandle(
        popen=None,
        unit_name=bound.unit_name,
        cgroup_path=None,
        run_dir=tmp_path,
    )
    spawner.signal_tree(unbound, signal.SIGTERM)
    spawner.kill_all(unbound)
    assert calls == []


def test_broker_process_stop_by_unit_name_alone_is_refused(
    broker_env: tuple[_Env, subprocess.Popen[str]],
) -> None:
    """End-to-end DOT P1: a live process scope cannot be killed by
    unit name or stale generation through the broker primitives;
    the current generation stops it and repeats idempotently."""
    env, _broker = broker_env
    if landlock_abi() is None:
        pytest.skip("Landlock is unavailable in this environment")
    broker = _broker_client(env)
    try:
        spawned = broker.request(
            BrokerCapability.PROCESS_SPAWN,
            {
                "profile_id": "sleep",
                "slot_values": ["30"],
                "process_id": uuid.uuid4().hex,
                "timeout_s": 30,
                "principal_id": "p1",
                "run_id": "run-stop",
            },
            timeout_s=30.0,
        )
        handle_id = str(spawned["handle_id"])
        generation = int(spawned["generation"])  # type: ignore[arg-type]
        unit_name = str(spawned["unit_name"])

        def refused(capability: BrokerCapability, params: dict[str, object]) -> str:
            with pytest.raises(BrokerRemoteError) as excinfo:
                broker.request(capability, params, timeout_s=15.0)
            return excinfo.value.code

        assert (
            refused(
                BrokerCapability.SYSTEMCTL,
                {"operation": "kill_scope", "unit_name": unit_name, "signal": "SIGKILL"},
            )
            == "generation_required"
        )
        assert (
            refused(BrokerCapability.CGROUP_KILL, {"unit_name": unit_name}) == "generation_required"
        )
        assert (
            refused(
                BrokerCapability.SYSTEMCTL,
                {
                    "operation": "kill_scope",
                    "unit_name": unit_name,
                    "signal": "SIGKILL",
                    "handle_id": handle_id,
                    "generation": generation + 1,
                },
            )
            == "stale_generation"
        )
        assert (
            refused(
                BrokerCapability.SYSTEMCTL,
                {
                    "operation": "show_load_active",
                    "unit_name": unit_name,
                    "handle_id": handle_id,
                    "generation": generation + 1,
                },
            )
            == "stale_generation"
        )
        # None of the refusals killed it: the handle is still live.
        live = broker.request(BrokerCapability.LIVE_HANDLES, {})["handles"]
        assert isinstance(live, list)
        assert [entry["handle_id"] for entry in live] == [handle_id]

        # Current generation: kill primitive accepted, repeat is
        # idempotent, and HANDLE_STOP confirms settlement.
        killed = broker.request(
            BrokerCapability.SYSTEMCTL,
            {
                "operation": "kill_scope",
                "unit_name": unit_name,
                "signal": "SIGKILL",
                "handle_id": handle_id,
                "generation": generation,
            },
            timeout_s=15.0,
        )
        assert killed["killed"] is True
        again = broker.request(
            BrokerCapability.CGROUP_KILL,
            {"unit_name": unit_name, "handle_id": handle_id, "generation": generation},
            timeout_s=15.0,
        )
        assert again["killed"] is True
        stopped = broker.request(
            BrokerCapability.HANDLE_STOP,
            {"handle_id": handle_id, "generation": generation},
            timeout_s=30.0,
        )
        assert stopped["confirmed"] is True
        repeat = broker.request(
            BrokerCapability.HANDLE_STOP,
            {"handle_id": handle_id, "generation": generation},
            timeout_s=30.0,
        )
        assert repeat["confirmed"] is True
        assert repeat["already_stopped"] is True
    finally:
        broker.close()


def test_roots_digest_is_wired_into_config_digest() -> None:
    """P2 (Freebuff review): roots/write_excluded decide broker-side
    cwd and grants, so the HELLO config digest must cover them — a
    one-sided restart after a root change must mismatch."""
    from host_bridge.broker import broker_config_digest, roots_digest

    base = roots_digest([("ws", "/home/o/ws", "rw")], ["/home/o/ws/secret"])
    # Order-insensitive, but sensitive to path, mode and exclusions.
    assert base == roots_digest([("ws", "/home/o/ws", "rw")], ["/home/o/ws/secret"])
    assert base != roots_digest([("ws", "/home/o/ws", "ro")], ["/home/o/ws/secret"])
    assert base != roots_digest([("ws", "/home/o/other", "rw")], ["/home/o/ws/secret"])
    assert base != roots_digest([("ws", "/home/o/ws", "rw")], [])
    digest = broker_config_digest(
        "profiles", desktop_binary=None, desktop_sha256=None, roots_digest_hex=base
    )
    other = broker_config_digest(
        "profiles",
        desktop_binary=None,
        desktop_sha256=None,
        roots_digest_hex=roots_digest([("ws", "/home/o/ws", "ro")], []),
    )
    assert digest != other


def test_broker_run_dir_grant_uses_qualified_fd_identity(tmp_path: Path) -> None:
    """P3 (Freebuff review): the broker-branch tmp grant identity
    comes from the O_NOFOLLOW-qualified fd, and a planted symlink
    run dir is refused instead of granting its target."""
    from host_bridge.fs import CancelToken, HostFsService, Root, RootsRegistry
    from host_bridge.process import (
        ProcessError,
        ProcessProfile,
        _qualify_run_dirs,
        prepare_process_spawn,
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    registry = RootsRegistry(
        roots=(Root(id="ws", path=ws, mode="rw"),),
        write_excluded=(),
        home=tmp_path,
    )
    binary = Path("/bin/true")
    info = binary.stat()
    profile = ProcessProfile(
        id="true",
        binary=binary,
        binary_dev=info.st_dev,
        binary_ino=info.st_ino,
        binary_size=info.st_size,
        binary_mtime_ns=info.st_mtime_ns,
        argv_prefix=(),
        args=(),
        cwd_root_id="ws",
        cwd_parts=(),
        env={},
        timeout_s=30,
    )
    run_base = tmp_path / "run"
    spec_dir = tmp_path / "specs"
    spec_dir.mkdir()
    process_id = "a" * 32
    spec_path = prepare_process_spawn(
        HostFsService(registry),
        registry,
        profile,
        [],
        process_id=process_id,
        run_base=run_base,
        timeout_s=30,
        token=CancelToken(),
        spec_dir=spec_dir,
    )
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    tmp_dir = run_base / process_id / "tmp"
    tmp_grants = [g for g in spec["grants"] if g["path"] == str(tmp_dir)]
    assert len(tmp_grants) == 1
    qualified = _qualify_run_dirs(run_base, process_id)
    assert tmp_grants[0]["dev"] == qualified.st_dev
    assert tmp_grants[0]["ino"] == qualified.st_ino
    assert tmp_grants[0]["ino"] == tmp_dir.stat().st_ino

    # A symlink planted where the run dir belongs is refused typed,
    # never qualified through to its target.
    outside = tmp_path / "outside"
    outside.mkdir()
    planted_id = "b" * 32
    run_base.mkdir(exist_ok=True)
    (run_base / planted_id).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ProcessError) as refused:
        _qualify_run_dirs(run_base, planted_id)
    assert refused.value.code == "spawn_failed"
    assert not (outside / "tmp").exists()


def test_broker_send_after_teardown_is_typed_unavailable() -> None:
    """Codex P1: a request that captured the socket before a
    partial-send teardown must fail typed after acquiring the write
    lock, never select() on a closed fd (ValueError)."""
    import socket as socket_module

    from host_bridge.broker_client import BrokerClient, BrokerUnavailable

    left, right = socket_module.socketpair()
    try:
        broker = BrokerClient(Path("/nonexistent/broker.sock"))
        broker._sock = left
        broker._dead.clear()
        broker._teardown()  # as the partial-send timeout path does
        broker._sock = left  # waiter captured it before teardown
        broker._dead.clear()
        with pytest.raises(BrokerUnavailable):
            broker._send(b"frame\n", timeout_s=0.2)
    finally:
        left.close()
        right.close()


def test_helper_atomic_writes_never_follow_planted_symlink(tmp_path: Path) -> None:
    """Codex P1: status/tail tmp files are created exclusively
    without following symlinks under an unpredictable name; a
    planted symlink in the worker-writable run dir cannot redirect
    the unconfined helper's write."""
    from host_bridge.spawn_helper import _write_atomic, _write_atomic_at

    outside = tmp_path / "outside.txt"
    outside.write_text("original", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Planted entries at the old predictable tmp names.
    (run_dir / f".status.json.tmp-{os.getpid()}").symlink_to(outside)
    (run_dir / f".stdout.tmp-{os.getpid()}").symlink_to(outside)

    dir_fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _write_atomic_at(dir_fd, "status.json", b'{"state":"running"}')
    finally:
        os.close(dir_fd)
    _write_atomic(run_dir / "stdout", b"tail-bytes")

    assert outside.read_text(encoding="utf-8") == "original"
    assert (run_dir / "status.json").read_bytes() == b'{"state":"running"}'
    assert (run_dir / "stdout").read_bytes() == b"tail-bytes"


def test_broker_request_deadline_covers_lock_wait_and_response() -> None:
    """Codex P2: timeout_s is one budget for write-lock wait, send
    and response — a slow lock wait must not re-grant the full
    timeout for the answer (STOP budget overrun)."""
    import socket as socket_module
    import threading

    from host_bridge.broker_client import BrokerClient, BrokerRequestTimeout

    left, right = socket_module.socketpair()
    try:
        broker = BrokerClient(Path("/nonexistent/broker.sock"))
        broker._sock = left
        broker._dead.clear()
        broker._reader_thread = threading.current_thread()  # type: ignore[assignment]
        broker._write_lock.acquire()
        threading.Timer(0.3, broker._write_lock.release).start()
        started = time.monotonic()
        with pytest.raises(BrokerRequestTimeout):
            broker.request(BrokerCapability.HELLO, {}, timeout_s=0.4)
        elapsed = time.monotonic() - started
        # Old behaviour: 0.3 lock wait + full 0.4 response wait.
        assert elapsed < 0.55, elapsed
    finally:
        left.close()
        right.close()


def test_live_handles_waits_for_previous_connection_to_settle(
    broker_env: tuple[_Env, subprocess.Popen[str]],
) -> None:
    """Codex P1: reconciliation must not snapshot live_handles while
    a previous connection (or its accepted spawn) can still register
    a target a moment later (§5.2)."""
    import threading

    env, _broker = broker_env
    first = _broker_client(env)
    second = _broker_client(env)
    try:
        first.request(BrokerCapability.HELLO, {})
        outcome: dict[str, object] = {}

        def reconcile() -> None:
            try:
                outcome["result"] = second.request(
                    BrokerCapability.LIVE_HANDLES, {}, timeout_s=15.0
                )
            except BaseException as exc:  # noqa: BLE001 - asserted below
                outcome["error"] = exc

        thread = threading.Thread(target=reconcile)
        thread.start()
        thread.join(timeout=0.5)
        # Previous connection still open: no snapshot yet.
        assert thread.is_alive()
        assert outcome == {}
        first.close()
        thread.join(timeout=15.0)
        assert not thread.is_alive()
        # inflight counts requests still running on the caller's own
        # connection (excluding this snapshot): beside inflight > 0
        # an empty snapshot is not proof a spawn never registered.
        assert outcome.get("result") == {"handles": [], "inflight": 0}
    finally:
        first.close()
        second.close()


def test_broker_spawner_never_inflates_stop_budget(tmp_path: Path) -> None:
    """Codex P2: signal/kill timeouts are the caller's remaining
    STOP budget — never floored to a second, and the kill_all
    fallback shares the same deadline."""
    from host_bridge.broker_client import BrokerUnavailable
    from host_bridge.process import BrokerProcessSpawner, SpawnHandle

    calls: list[tuple[object, float]] = []

    class _SlowClient:
        def request(
            self,
            capability: object,
            params: dict[str, object],
            *,
            timeout_s: float = 10.0,
        ) -> dict[str, object]:
            calls.append((capability, timeout_s))
            if capability is BrokerCapability.CGROUP_KILL:
                time.sleep(0.05)
                raise BrokerUnavailable("slow broker")
            return {}

    spawner = BrokerProcessSpawner(_SlowClient())  # type: ignore[arg-type]
    handle = SpawnHandle(
        popen=None,
        unit_name="slavikai-bridge-abc123def456-x.scope",
        cgroup_path=None,
        run_dir=tmp_path,
        broker_handle_id="handle-1",
        broker_generation=1,
    )
    spawner.signal_tree(handle, signal.SIGTERM, timeout_s=0.05)
    assert calls[-1][1] == 0.05
    spawner.kill_all(handle, timeout_s=0.2)
    assert calls[-2] == (BrokerCapability.CGROUP_KILL, 0.2)
    # Fallback signal gets only the remaining budget.
    assert 0 < calls[-1][1] <= 0.16


def test_broker_private_dir_name_keeps_probe_socket_short(tmp_path: Path) -> None:
    """Codex P2: probe.sock under the broker-private dir must fit
    AF_UNIX for runtime dirs whose worker/broker sockets fit."""
    from host_bridge.broker_server import BrokerServer

    server = object.__new__(BrokerServer)
    server._socket_dir = tmp_path / "slavikai"
    private = server._broker_private_dir()
    assert private.name == ".broker"
    assert private.parent == tmp_path
    # 64-byte XDG_RUNTIME_DIR: broker socket 97 bytes, probe socket
    # under the private dir must stay within the 107-byte limit.
    xdg_len = 64
    probe_sock_len = xdg_len + 1 + len(private.name) + 1 + len("p-12345678") + 1 + len("probe.sock")
    assert probe_sock_len <= 107


def test_broker_cul_spill_read_relay_only_recorded(
    broker_env: tuple[_Env, subprocess.Popen[str]],
) -> None:
    # §9.3 fix-pass: the confined worker has no trees grant, so the
    # spill is read back through the broker — ONLY a basename the
    # broker recorded from this handle's own CUL answers. A guessed
    # name, a spill announced outside the trees directory, a stale
    # generation and traversal-shaped names are all typed refusals.
    env, _broker = broker_env
    broker = _broker_client(env)
    try:
        spawned = broker.request(
            BrokerCapability.CUL_SPAWN,
            {
                "expected_sha256": env.fake_sha,
                "principal_id": "p1",
                "run_id": "run-spill",
                "for_read": True,
            },
        )
        handle_id = str(spawned["handle_id"])
        generation = int(spawned["generation"])  # type: ignore[arg-type]

        def stdio_tool(name: str, frame_id: int) -> dict[str, object]:
            return broker.request(
                BrokerCapability.CUL_STDIO,
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "payload": {
                        "jsonrpc": "2.0",
                        "id": frame_id,
                        "method": "tools/call",
                        "params": {"name": name, "arguments": {}},
                    },
                },
            )

        # Before any announcement nothing is readable.
        with pytest.raises(BrokerRemoteError) as unrecorded:
            broker.request(
                BrokerCapability.CUL_SPILL_READ,
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "spill_name": "snap-test.json",
                },
            )
        assert unrecorded.value.code == "spill_not_recorded"

        stdio_tool("get_app_state", 1)
        relayed = broker.request(
            BrokerCapability.CUL_SPILL_READ,
            {
                "handle_id": handle_id,
                "generation": generation,
                "spill_name": "snap-test.json",
            },
        )
        nodes = relayed["nodes"]
        assert isinstance(nodes, list) and len(nodes) == 2
        assert nodes[1]["name"] == "tail"

        # A different (guessed) name in the same directory: refused.
        with pytest.raises(BrokerRemoteError) as guessed:
            broker.request(
                BrokerCapability.CUL_SPILL_READ,
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "spill_name": "other.json",
                },
            )
        assert guessed.value.code == "spill_not_recorded"

        # A spill announced OUTSIDE the trees directory is never
        # recorded, so it can never be read back.
        stdio_tool("announce_evil_spill", 2)
        with pytest.raises(BrokerRemoteError) as evil:
            broker.request(
                BrokerCapability.CUL_SPILL_READ,
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "spill_name": "evil.json",
                },
            )
        assert evil.value.code == "spill_not_recorded"

        # Generation binding applies to the relay like to stdio.
        with pytest.raises(BrokerRemoteError) as stale:
            broker.request(
                BrokerCapability.CUL_SPILL_READ,
                {
                    "handle_id": handle_id,
                    "generation": generation + 1,
                    "spill_name": "snap-test.json",
                },
            )
        assert stale.value.code == "stale_generation"

        # Traversal / path-shaped names and smuggled path fields are
        # refused by the closed protocol before dispatch.
        for params, code in (
            (
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "spill_name": "../snap-test.json",
                },
                "invalid_params",
            ),
            (
                {"handle_id": handle_id, "generation": generation, "spill_name": "a/b.json"},
                "invalid_params",
            ),
            (
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "spill_name": "snap-test.json",
                    "path": "/etc/passwd",
                },
                "unknown_field",
            ),
        ):
            answer = _raw_broker_frame(
                env,
                {
                    "version": 1,
                    "request_id": "spill-raw",
                    "capability": "broker.cul_spill_read",
                    "params": params,
                },
            )
            assert answer["ok"] is False
            error = answer["error"]
            assert isinstance(error, dict) and error["code"] == code, (params, answer)

        # DOT P2: the relay binds to the opened object, not the
        # path. Replacing the recorded spill with a symlink to a
        # file outside trees, or with a different regular file,
        # must refuse (spill_unavailable) — never serve the
        # substituted content.
        trees = env.runtime_dir / "computer-use-linux" / "trees"
        spill_file = trees / "snap-test.json"
        outside = env.home / "outside.json"
        outside.write_text('[{"index": 0, "name": "secret"}]', encoding="utf-8")
        # Rename-over (not unlink+create): the replacement object
        # coexists with the original, so its inode is guaranteed
        # different — unlink+create may reuse the freed inode and
        # make the identity check legitimately pass (CI flake).
        # Create BOTH replacements while the original still exists:
        # after the first rename-over frees the original inode, a
        # later create could reuse it (Antigravity P3).
        link_tmp = trees / "snap-link.tmp"
        link_tmp.symlink_to(outside)
        replacement = trees / "snap-replacement.tmp"
        replacement.write_text('[{"index": 0, "name": "replaced"}]', encoding="utf-8")
        link_tmp.replace(spill_file)
        with pytest.raises(BrokerRemoteError) as swapped_link:
            broker.request(
                BrokerCapability.CUL_SPILL_READ,
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "spill_name": "snap-test.json",
                },
            )
        assert swapped_link.value.code == "spill_unavailable"

        replacement.replace(spill_file)
        with pytest.raises(BrokerRemoteError) as replaced:
            broker.request(
                BrokerCapability.CUL_SPILL_READ,
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "spill_name": "snap-test.json",
                },
            )
        assert replaced.value.code == "spill_unavailable"

        # A fresh announcement rebinds the record to the new object
        # and the relay serves it again.
        stdio_tool("get_app_state", 3)
        relayed_again = broker.request(
            BrokerCapability.CUL_SPILL_READ,
            {
                "handle_id": handle_id,
                "generation": generation,
                "spill_name": "snap-test.json",
            },
        )
        assert isinstance(relayed_again["nodes"], list)
        assert len(relayed_again["nodes"]) == 2
    finally:
        broker.close()


def test_indicator_announce_broker_validation_closed_tool_set() -> None:
    # §9.3 announce seam: only allowlisted tools, tool only with
    # indicator_announce, no text/agent fields can cross.
    from host_bridge.broker import BrokerError, validate_broker_request

    def req(params: dict[str, object]) -> object:
        return validate_broker_request(
            {
                "version": 1,
                "request_id": "r",
                "capability": "broker.gdbus",
                "params": params,
            },
            unit_namespace="abc123def456",
        )

    ok = req({"command": "indicator_announce", "tool": "click"})
    assert ok.params["tool"] == "click"  # type: ignore[attr-defined]
    for bad in (
        {"command": "indicator_announce"},
        {"command": "indicator_announce", "tool": "screenshot"},
        {"command": "indicator_announce", "tool": "click", "text": "secret"},
        {"command": "indicator_announce", "tool": "click", "agent": "someone-else"},
        {"command": "indicator_state", "tool": "click"},
    ):
        with pytest.raises(BrokerError) as invalid:
            req(bad)
        assert invalid.value.code in {"invalid_params", "unknown_field"}
