"""Owner Host Bridge daemon (E03-T02, ADR-0013; wire schema E03-T03).

Lifecycle/auth slice: AF_UNIX socket in a 0700 directory with a 0600
socket file, SO_PEERCRED UID check before any protocol bytes, and the
three ``bridge.*`` capabilities over the versioned E03-T03 schema.
Wrong-UID rejection is simulated with an injected peer-cred reader
(tests run as a single UID); the same-UID path uses the real
SO_PEERCRED. Schema validation itself is covered in
tests/test_host_bridge_protocol.py.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from host_bridge import client
from host_bridge.__main__ import main
from host_bridge.daemon import (
    BridgeConfigError,
    HostBridgeDaemon,
    PeerCred,
    resolve_socket_path,
)
from host_bridge.fs import CancelToken
from host_bridge.process import scope_namespace_for, scope_unit_name
from host_bridge.protocol import MAX_FRAME_BYTES, BridgeRequest, RequestTimeoutError


def _start_daemon(daemon: HostBridgeDaemon) -> threading.Thread:
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    return thread


@pytest.fixture()
def bridge(tmp_path: Path) -> Iterator[Path]:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path)
    thread = _start_daemon(daemon)
    try:
        yield socket_path
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def _raw_roundtrip(socket_path: Path, payload: bytes) -> bytes:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(5.0)
        conn.connect(str(socket_path))
        conn.sendall(payload)
        return conn.makefile("rb").readline(MAX_FRAME_BYTES + 1)


# --- socket path resolution (fail-closed, no persistent fallback) ---


def test_resolve_socket_path_requires_xdg_runtime_dir() -> None:
    with pytest.raises(BridgeConfigError, match="XDG_RUNTIME_DIR is not set"):
        resolve_socket_path({})


def test_resolve_socket_path_rejects_relative_dir(tmp_path: Path) -> None:
    with pytest.raises(BridgeConfigError, match="must be absolute"):
        resolve_socket_path({"XDG_RUNTIME_DIR": "relative/run"})


def test_resolve_socket_path_rejects_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(BridgeConfigError, match="does not exist"):
        resolve_socket_path({"XDG_RUNTIME_DIR": str(tmp_path / "nope")})


def test_resolve_socket_path_builds_bridge_path(tmp_path: Path) -> None:
    assert resolve_socket_path({"XDG_RUNTIME_DIR": str(tmp_path)}) == (
        tmp_path / "slavikai" / "host-bridge.sock"
    )


def test_main_refuses_to_start_without_xdg_runtime_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert main() == 2


# --- socket modes: world-writable impossible ---


def test_socket_and_directory_modes_are_closed(bridge: Path) -> None:
    dir_mode = stat.S_IMODE(bridge.parent.stat().st_mode)
    sock_mode = stat.S_IMODE(bridge.stat().st_mode)
    assert dir_mode == 0o700
    assert sock_mode == 0o600
    assert dir_mode & 0o077 == 0
    assert sock_mode & 0o077 == 0


def test_start_refuses_to_replace_regular_file(tmp_path: Path) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    socket_path.parent.mkdir(parents=True)
    socket_path.write_text("not a socket", encoding="utf-8")
    daemon = HostBridgeDaemon(socket_path)
    with pytest.raises(BridgeConfigError, match="non-socket"):
        daemon.start()


def test_start_refuses_symlinked_socket_directory(tmp_path: Path) -> None:
    """E03-T11: a pre-planted symlink at the socket directory is
    refused, never followed — following it would chmod the target
    to 0700 and serve the socket/lock from an unqualified directory."""
    target = tmp_path / "victim-dir"
    target.mkdir()
    os.chmod(target, 0o755)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "slavikai").symlink_to(target, target_is_directory=True)
    # Refused at construction: the default process service would
    # otherwise mkdir host-bridge-proc inside the symlink target.
    with pytest.raises(BridgeConfigError, match="unqualified"):
        HostBridgeDaemon(runtime / "slavikai" / "host-bridge.sock")
    # The target was not chmodded and nothing was created in it.
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert list(target.iterdir()) == []


def test_construction_refuses_symlinked_process_run_base(tmp_path: Path) -> None:
    """E03-T11: host-bridge-proc inside the socket directory is
    qualified too — a symlink there would put run dirs (and the
    orphan sweep's deletions) in an unqualified directory."""
    target = tmp_path / "victim-proc"
    target.mkdir()
    os.chmod(target, 0o755)
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    socket_path.parent.mkdir(parents=True)
    (socket_path.parent / "host-bridge-proc").symlink_to(target, target_is_directory=True)
    with pytest.raises(BridgeConfigError, match="run base is unqualified"):
        HostBridgeDaemon(socket_path)
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert list(target.iterdir()) == []


def test_start_refuses_symlinked_lock_file(tmp_path: Path) -> None:
    """E03-T11: a symlinked lock file is refused instead of flocking
    (and mode-tightening) its target."""
    victim = tmp_path / "victim.txt"
    victim.write_text("important", encoding="utf-8")
    os.chmod(victim, 0o644)
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    socket_path.parent.mkdir(parents=True)
    (socket_path.parent / "host-bridge.lock").symlink_to(victim)
    daemon = HostBridgeDaemon(socket_path)
    with pytest.raises(BridgeConfigError, match="lock file"):
        daemon.start()
    assert stat.S_IMODE(victim.stat().st_mode) == 0o644
    assert victim.read_text(encoding="utf-8") == "important"
    assert not socket_path.exists()


def test_start_refuses_fifo_lock_file(tmp_path: Path) -> None:
    """E03-T11: a FIFO lock file is refused by fstat, without the
    open blocking on a writer."""
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    socket_path.parent.mkdir(parents=True)
    os.mkfifo(socket_path.parent / "host-bridge.lock")
    daemon = HostBridgeDaemon(socket_path)
    with pytest.raises(BridgeConfigError, match="not a regular file"):
        daemon.start()
    assert not socket_path.exists()


def test_start_tightens_existing_dir_and_lock_modes(tmp_path: Path) -> None:
    """E03-T11: a pre-existing socket directory / lock file owned by
    the daemon UID is reused, with modes tightened through the
    qualified fds (0700 / 0600)."""
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    socket_path.parent.mkdir(parents=True)
    os.chmod(socket_path.parent, 0o777)
    lock_path = socket_path.parent / "host-bridge.lock"
    lock_path.write_text("", encoding="utf-8")
    os.chmod(lock_path, 0o644)
    daemon = HostBridgeDaemon(socket_path)
    thread = _start_daemon(daemon)
    try:
        assert client.ping(socket_path) == {"pong": True}
        assert stat.S_IMODE(socket_path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(socket_path.lstat().st_mode) == 0o600
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


@pytest.mark.parametrize("capability", ["bridge.ping", "bridge.version", "bridge.capabilities"])
def test_bridge_capabilities_reject_unknown_params(bridge: Path, capability: str) -> None:
    """E03-T11: bridge.* take no params — unknown fields are a typed
    invalid_params rejection (like every other capability), never
    silently ignored as if honoured; the connection stays usable."""
    with pytest.raises(client.BridgeClientError) as excinfo:
        client.call(bridge, capability, params={"scope": "all"})
    assert excinfo.value.code == "invalid_params"
    assert client.ping(bridge) == {"pong": True}


def test_start_replaces_stale_socket_file(tmp_path: Path) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    socket_path.parent.mkdir(parents=True)
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(socket_path))
    stale.close()  # socket file remains, nobody listens
    daemon = HostBridgeDaemon(socket_path)
    thread = _start_daemon(daemon)
    try:
        assert client.ping(socket_path) == {"pong": True}
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_shutdown_removes_socket_file(tmp_path: Path) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path)
    thread = _start_daemon(daemon)
    assert socket_path.exists()
    daemon.shutdown()
    thread.join(timeout=2.0)
    assert not socket_path.exists()


def test_second_daemon_on_live_socket_is_refused(tmp_path: Path) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    first = HostBridgeDaemon(socket_path)
    thread = _start_daemon(first)
    try:
        second = HostBridgeDaemon(socket_path)
        with pytest.raises(BridgeConfigError, match="already running"):
            second.start()
        # the refused attempt must not disturb the running instance
        assert client.ping(socket_path) == {"pong": True}
    finally:
        first.shutdown()
        thread.join(timeout=2.0)
    # after the refused second attempt, the first shutdown still
    # removes its own socket
    assert not socket_path.exists()


def test_shutdown_leaves_replaced_socket_in_place(tmp_path: Path) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    first = HostBridgeDaemon(socket_path)
    first_thread = _start_daemon(first)
    # Simulate another instance taking over the path: the first socket
    # file is unlinked and a fresh socket is bound there. A real
    # second daemon can no longer do this while the first holds the
    # exclusive-ownership lock (E03-T06), so the takeover is
    # simulated with a raw socket — exactly the case the identity
    # check in shutdown() still guards.
    socket_path.unlink()
    replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    replacement.bind(str(socket_path))
    replacement.listen(1)
    try:
        first.shutdown()
        first_thread.join(timeout=2.0)
        # first.shutdown() must not unlink the replacement socket
        assert socket_path.exists()
    finally:
        replacement.close()
        socket_path.unlink(missing_ok=True)


# --- same-UID capabilities over the real socket ---


def test_ping(bridge: Path) -> None:
    assert client.ping(bridge) == {"pong": True}


def test_version(bridge: Path) -> None:
    assert client.version(bridge) == {"protocol": 1, "bridge": "0.1.0"}


def test_capabilities(bridge: Path) -> None:
    # E03-T07: the read-only diag capabilities are always visible,
    # even with no profiles (process caps stay hidden when the
    # process subsystem is unavailable) — the diagnosis must answer
    # exactly when the diagnosed subsystem is broken.
    assert client.capabilities(bridge) == [
        "bridge.ping",
        "bridge.version",
        "bridge.capabilities",
        "host.fs.stat",
        "host.fs.list",
        "host.fs.read",
        "host.fs.write",
        "host.fs.patch",
        "host.fs.move",
        "host.fs.delete",
        "host.fs.search",
        "host.diag.service_status",
        "host.diag.process_list",
        "host.diag.disk",
        "host.diag.host",
    ]


def test_unknown_capability_is_typed_rejection(bridge: Path) -> None:
    with pytest.raises(client.BridgeClientError) as excinfo:
        client.call(bridge, "host.fs.bogus")
    assert excinfo.value.code == "unknown_capability"


def test_unknown_capability_keeps_connection_usable(bridge: Path) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(5.0)
        conn.connect(str(bridge))
        reader = conn.makefile("rb")
        conn.sendall(b'{"version": 1, "request_id": "r-1", "capability": "host.process.run"}\n')
        rejected = json.loads(reader.readline(MAX_FRAME_BYTES + 1))
        assert rejected["ok"] is False
        assert rejected["error"]["code"] == "unknown_capability"
        assert rejected["request_id"] == "r-1"
        conn.sendall(b'{"version": 1, "request_id": "r-2", "capability": "bridge.ping"}\n')
        accepted = json.loads(reader.readline(MAX_FRAME_BYTES + 1))
        assert accepted == {
            "version": 1,
            "request_id": "r-2",
            "ok": True,
            "result": {"pong": True},
        }


def test_malformed_json_is_typed_rejection(bridge: Path) -> None:
    line = _raw_roundtrip(bridge, b"this is not json\n")
    payload = json.loads(line)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "malformed_request"
    assert payload["request_id"] is None  # nothing extractable to echo


def test_missing_capability_field_is_malformed(bridge: Path) -> None:
    line = _raw_roundtrip(bridge, b'{"version": 1, "request_id": "r-1"}\n')
    payload = json.loads(line)
    assert payload["error"]["code"] == "malformed_request"


def test_oversized_line_is_rejected(bridge: Path) -> None:
    line = _raw_roundtrip(bridge, b"x" * (MAX_FRAME_BYTES + 10) + b"\n")
    payload = json.loads(line)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "frame_too_large"


# --- peer authentication ---


def test_wrong_uid_peer_gets_no_response(tmp_path: Path) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"

    def foreign_peer(conn: socket.socket) -> PeerCred:
        return PeerCred(pid=4242, uid=os.getuid() + 4242, gid=0)

    daemon = HostBridgeDaemon(socket_path, peer_cred_fn=foreign_peer)
    thread = _start_daemon(daemon)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(5.0)
            conn.connect(str(socket_path))
            conn.sendall(b'{"version": 1, "request_id": "r-1", "capability": "bridge.ping"}\n')
            assert conn.recv(4096) == b""  # closed before any protocol bytes
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_expected_uid_override_is_enforced(tmp_path: Path) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path, expected_uid=os.getuid() + 4242)
    thread = _start_daemon(daemon)
    try:
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.ping(socket_path)
        assert excinfo.value.code == "connection_closed"
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_client_missing_socket_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        client.ping(tmp_path / "no-such.sock")


def test_dispatch_unexpected_error_answers_internal_error(tmp_path: Path) -> None:
    # Codex #213 wave 18, P2 4804371028 (hardening): an unexpected
    # dispatch error (here a plain OSError, as _store_screenshot used
    # to let out) killed the connection thread with NO response frame —
    # and the close itself was delayed by the traceback <-> outcome
    # reference cycle, so the client saw request_timeout instead of even
    # a clean close. The daemon now answers a typed, request-bound
    # internal_error and then closes the connection; the daemon itself
    # stays alive for the next connection.
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"

    def dispatch(request: BridgeRequest) -> dict[str, object]:
        if request.capability == "bridge.ping":
            return {"pong": True}
        raise OSError(28, "No space left on device")

    daemon = HostBridgeDaemon(socket_path, dispatch_fn=dispatch)
    thread = _start_daemon(daemon)
    try:
        with pytest.raises(client.BridgeClientError) as excinfo:
            client.call(
                socket_path,
                "host.desktop.screenshot",
                request_id="req-1",
                principal_id="owner",
                run_id="run-1",
                params={"window_id": 1},
            )
        assert excinfo.value.code == "internal_error"
        # The daemon is still alive: a fresh connection answers.
        assert client.ping(socket_path) == {"pong": True}
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_decode_failure_first_request_closes_without_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # DOT [FINDING] 2026-12-04 21:48 (P2): decode and dispatch shared
    # one try, and the generic fallback read `request.request_id` — a
    # non-BridgeProtocolError from decode left `request` unbound on the
    # first request (UnboundLocalError inside the handler, no frame).
    # The fallback now runs only after a successful decode; a decode
    # failure the protocol layer does not model closes without a frame.
    # (The trigger is injected: the current decode_request happens to
    # raise only BridgeProtocolError subclasses — the C json scanner
    # parses 30000-deep nesting, BridgeRequest has no __post_init__.)
    import host_bridge.daemon as daemon_mod

    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path)
    thread = _start_daemon(daemon)
    try:
        from host_bridge.protocol import encode_request

        def _boom(frame: bytes) -> object:
            raise ValueError("simulated decode failure")

        monkeypatch.setattr(daemon_mod, "decode_request", _boom)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(5.0)
            conn.connect(str(socket_path))
            conn.sendall(encode_request("bridge.ping", request_id="req-fresh"))
            assert conn.makefile("rb").readline(MAX_FRAME_BYTES + 1) == b""
        captured = capsys.readouterr()
        assert "ValueError" in captured.err
        assert "UnboundLocalError" not in captured.err
        # The daemon is still alive: undo the decode patch, then a fresh
        # connection answers.
        monkeypatch.undo()
        assert client.ping(socket_path) == {"pong": True}
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_decode_failure_after_valid_request_sends_no_stale_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding, later request: the generic fallback used to answer
    # with the PREVIOUS request's id (the failing frame carried no
    # request_id at all). After a successful ping, a decode failure
    # closes without a frame — no stale request_id on the wire.
    import host_bridge.daemon as daemon_mod

    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path)
    thread = _start_daemon(daemon)
    try:
        from host_bridge.protocol import encode_request

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(5.0)
            conn.connect(str(socket_path))
            reader = conn.makefile("rb")
            conn.sendall(encode_request("bridge.ping", request_id="req-first"))
            first = json.loads(reader.readline(MAX_FRAME_BYTES + 1))
            assert first["request_id"] == "req-first"
            assert first["ok"] is True

            def _boom(frame: bytes) -> object:
                raise ValueError("simulated decode failure")

            monkeypatch.setattr(daemon_mod, "decode_request", _boom)
            conn.sendall(encode_request("bridge.ping", request_id="req-second"))
            assert reader.readline(MAX_FRAME_BYTES + 1) == b""
        # The daemon is still alive: undo the decode patch, then a fresh
        # connection answers.
        monkeypatch.undo()
        assert client.ping(socket_path) == {"pong": True}
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


# --- E03-T06: exclusive ownership + fail-closed orphan sweep ----------------


def test_concurrent_daemon_starts_have_single_winner(tmp_path: Path) -> None:
    """Approval condition 1: N daemons racing start() on the same
    socket path — exactly one wins, the rest are refused with
    "already running" before they can touch the socket, and the
    winner serves. The flock closes the bind->listen window a
    single inode check cannot: the losers fail at the lock step,
    so none of them can mistake the winner's live socket for stale
    and unlink it. After the winner shuts down, a fresh daemon
    starts fine (the lock is released, not leaked)."""
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    results: list[tuple[str, object]] = []
    barrier = threading.Barrier(4)
    lock = threading.Lock()

    def attempt() -> None:
        daemon = HostBridgeDaemon(socket_path)
        barrier.wait(timeout=10.0)
        try:
            daemon.start()
            outcome: tuple[str, object] = ("ok", daemon)
        except BridgeConfigError as exc:
            outcome = ("refused", str(exc))
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=attempt) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15.0)
    assert len(results) == 4, f"a start attempt hung: {results}"
    winners = [d for status, d in results if status == "ok"]
    losers = [m for status, m in results if status == "refused"]
    assert len(winners) == 1, f"expected exactly one winner, got {len(winners)}"
    assert len(losers) == 3
    assert all("already running" in str(m) for m in losers)
    winner = winners[0]
    assert isinstance(winner, HostBridgeDaemon)
    winner_thread = threading.Thread(target=winner.serve_forever, daemon=True)
    winner_thread.start()
    try:
        assert client.ping(socket_path) == {"pong": True}
    finally:
        winner.shutdown()
        winner_thread.join(timeout=2.0)
    fresh = HostBridgeDaemon(socket_path)
    thread = _start_daemon(fresh)
    try:
        assert client.ping(socket_path) == {"pong": True}
    finally:
        fresh.shutdown()
        thread.join(timeout=2.0)


def _write_systemctl_shim(shim_dir: Path, body: str) -> Path:
    shim = shim_dir / "systemctl"
    shim.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    shim.chmod(0o755)
    return shim


def test_orphan_sweep_list_failure_fails_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Schema §8 test 12a: with list-units sabotaged, the real
    start() path raises BridgeConfigError (orphan sweep cannot
    list scopes), no socket listener exists afterwards, and the
    failed start releases the exclusive lock — a fresh daemon
    starts fine once the shim is gone."""
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    _write_systemctl_shim(
        shim_dir,
        'for arg in "$@"; do\n'
        '  if [ "$arg" = "list-units" ]; then\n'
        '    echo "systemctl shim: list-units sabotaged" >&2\n'
        "    exit 1\n"
        "  fi\n"
        "done\n"
        'exec /usr/bin/systemctl "$@"\n',
    )
    original_path = os.environ["PATH"]
    monkeypatch.setenv("PATH", f"{shim_dir}:{original_path}")
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path)
    with pytest.raises(BridgeConfigError, match="orphan sweep cannot list scopes"):
        daemon.start()
    with pytest.raises(ConnectionRefusedError):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(2.0)
            conn.connect(str(socket_path))
    # The failed start released the lock: a fresh daemon starts.
    monkeypatch.setenv("PATH", original_path)
    fresh = HostBridgeDaemon(socket_path)
    thread = _start_daemon(fresh)
    try:
        assert client.ping(socket_path) == {"pong": True}
    finally:
        fresh.shutdown()
        thread.join(timeout=2.0)


def test_orphan_sweep_destroy_failure_fails_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Schema §8 test 12b: list-units reports an orphan scope but
    the unit stays active after the bounded destroy wait — the
    real start() path raises BridgeConfigError and no listener
    exists afterwards. The shim stands in for a broken systemd;
    the test exercises the real ordering (bind -> identity
    re-check -> sweep -> fail), not a mocked service object."""
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    # The shim must report a scope in THIS daemon's namespace: the
    # sweep only destroys scopes of its own socket directory, so a
    # legacy un-namespaced name would be (correctly) ignored.
    orphan_unit = scope_unit_name(scope_namespace_for(socket_path.parent), "deadbeef")
    _write_systemctl_shim(
        shim_dir,
        'if [ "$2" = "list-units" ]; then\n'
        f'  printf "{orphan_unit} loaded active running\\n"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$2" = "show" ]; then\n'
        '  printf "LoadState=loaded\\nActiveState=active\\n"\n'
        "  exit 0\n"
        "fi\n"
        'exec /usr/bin/systemctl "$@"\n',
    )
    original_path = os.environ["PATH"]
    monkeypatch.setenv("PATH", f"{shim_dir}:{original_path}")
    daemon = HostBridgeDaemon(socket_path)
    with pytest.raises(BridgeConfigError, match="orphan sweep failed"):
        daemon.start()
    with pytest.raises(ConnectionRefusedError):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(2.0)
            conn.connect(str(socket_path))
    monkeypatch.setenv("PATH", original_path)
    fresh = HostBridgeDaemon(socket_path)
    thread = _start_daemon(fresh)
    try:
        assert client.ping(socket_path) == {"pong": True}
    finally:
        fresh.shutdown()
        thread.join(timeout=2.0)


def test_main_exits_nonzero_when_sweep_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Schema §8 test 12a through the real entry point: ``python -m
    host_bridge`` with a sabotaged list-units exits 2 and leaves no
    listener behind."""
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    _write_systemctl_shim(
        shim_dir,
        'for arg in "$@"; do\n'
        '  if [ "$arg" = "list-units" ]; then\n'
        '    echo "systemctl shim: list-units sabotaged" >&2\n'
        "    exit 1\n"
        "  fi\n"
        "done\n"
        'exec /usr/bin/systemctl "$@"\n',
    )
    runtime_dir = tmp_path / "run"
    runtime_dir.mkdir()
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "XDG_RUNTIME_DIR": str(runtime_dir),
        "PATH": f"{shim_dir}:{os.environ['PATH']}",
        # Confinement+broker are default-on; this test exercises the
        # orphan sweep, which runs after the broker connect, so opt
        # both out explicitly to reach it.
        "SLAVIK_HOST_BRIDGE_CONFINEMENT": "disabled",
        "SLAVIK_HOST_BRIDGE_BROKER": "disabled",
    }
    (tmp_path / "home").mkdir()
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "host_bridge"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        timeout=30,
        text=True,
    )
    assert proc.returncode == 2, proc.stderr
    assert "orphan sweep" in proc.stderr
    socket_path = runtime_dir / "slavikai" / "host-bridge.sock"
    with pytest.raises((ConnectionRefusedError, FileNotFoundError)):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(2.0)
            conn.connect(str(socket_path))


# --- E03-T10 Codex fix-pass: desktop STOP as one accounted operation (P1),
# --- observe/control split readiness (P2). Direct _dispatch with injected
# --- fake services (no socket, no CUL, no GUI session).

from host_bridge.desktop import (  # noqa: E402
    CUL_PINNED_SHA256,
    DesktopConfig,
    DesktopError,
    HostDesktopService,
)
from host_bridge.effect import EffectEmitter, validate_effect_shape  # noqa: E402
from host_bridge.process import ProcessError  # noqa: E402
from host_bridge.protocol import (  # noqa: E402
    DESKTOP_CONTROL_CAPABILITIES,
    DESKTOP_OBSERVE_CAPABILITIES,
    UnknownCapabilityError,
)


class _FakeFs:
    def bind_effect_emitter(self, emitter: object) -> None:
        self.emitter = emitter

    def roots_description(self) -> list[dict[str, object]]:
        return []


class _FakeDiag:
    def handle(
        self,
        capability: str,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        **kwargs: object,
    ) -> dict[str, object]:
        return {}


class _FakeProcess:
    """Process service stand-in: records call order, returns a canned
    process.stop answer (with a real-shaped effect) or raises."""

    def __init__(
        self,
        *,
        profiles: bool = True,
        available: bool = True,
        handle_error: Exception | None = None,
    ) -> None:
        self._profiles = profiles
        self._available = available
        self.handle_error = handle_error
        self.calls: list[str] = []

    def bind_effect_emitter(self, emitter: object) -> None:
        self.emitter = emitter

    def has_profiles(self) -> bool:
        return self._profiles

    def is_available(self) -> bool:
        return self._available

    def profiles_description(self) -> list[dict[str, object]]:
        return [{"id": "sleep"}] if self._profiles else []

    def handle(
        self,
        capability: str,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        self.calls.append(f"process:{capability}")
        if self.handle_error is not None:
            raise self.handle_error
        return {
            "run_id": run_id,
            "processes": [],
            "all_final": True,
            "effect": {
                "seq": 7,
                "boot_id": "b" * 32,
                "kind": "process.stop",
                "at": "2026-12-02T00:00:00+00:00",
                "principal_id": principal_id,
                "run_id": run_id,
                "processes": [],
                "all_final": True,
                "mark_set": True,
            },
        }


class _FakeDesktop:
    """Desktop service stand-in with split observe/control readiness."""

    def __init__(
        self,
        *,
        live: bool = True,
        observe: bool = True,
        control: bool = True,
        split: bool = True,
        handle_result: dict[str, object] | None = None,
        # Codex #213 wave 15, P2 4799999757: models whether the timed
        # out work was executing on the run's own backend — the
        # backstop stops the run only then.
        run_backend_stuck: bool = True,
        # DOT [FINDING] P1 2026-12-07 21:21: whether the desktop
        # kill is CONFIRMED (stop_run reports stopped: True) or ran
        # unconfirmed (stopped: False).
        stop_stopped: bool = True,
        # Gemini #213 (daemon.py:848): an exception for stop_run to
        # raise after recording the call — models a stop whose kill
        # is unconfirmed because the call itself failed.
        stop_error: Exception | None = None,
    ) -> None:
        self._live = live
        self._stop_stopped = stop_stopped
        self._stop_error = stop_error
        self._observe = observe
        self._control = control
        self._split = split
        self.run_backend_stuck = run_backend_stuck
        self.handle_result = handle_result if handle_result is not None else {"windows": []}
        self.calls: list[str] = []
        self.stop_calls: list[tuple[str | None, str | None]] = []
        self.stop_stuck_calls: list[tuple[str | None, str | None]] = []
        # DOT [FINDING] P2 2026-12-04 15:43 (residual of wave 15 F4):
        # the token of the call the blocking handler is stuck in —
        # the backstop links the stop to that specific request.
        self.blocked_token: CancelToken | None = None
        # Delay injected into is_observe_available (seconds) — models
        # the availability probe overrunning the daemon deadline.
        self.observe_delay_s: float = 0.0
        self.observe_tokens: list[CancelToken | None] = []
        self.control_tokens: list[CancelToken | None] = []
        self.available_tokens: list[CancelToken | None] = []
        self.handle_tokens: list[CancelToken | None] = []
        # DOT P2 (#369 family): the listing reads this snapshot and
        # must not touch the readiness probes above.
        self.snapshot_calls: list[None] = []

    def bind_effect_emitter(self, emitter: object) -> None:
        self.emitter = emitter

    def is_available(self, *, token: CancelToken | None = None) -> bool:
        self.available_tokens.append(token)
        return self._observe and self._control

    def is_observe_available(self, *, token: CancelToken | None = None) -> bool:
        self.observe_tokens.append(token)
        if not self._split:
            raise AttributeError("no split readiness")
        if self.observe_delay_s:
            # Codex #213 wave 15, P2 4799999757: an overrun inside the
            # availability probe (before the handler) must not stop
            # the run — the run's backend never ran the stuck work.
            time.sleep(self.observe_delay_s)
        return self._observe

    def is_control_available(self, *, token: CancelToken | None = None) -> bool:
        self.control_tokens.append(token)
        if not self._split:
            raise AttributeError("no split readiness")
        return self._control

    def readiness_snapshot(self) -> dict[str, object]:
        self.snapshot_calls.append(None)
        return {
            "checked": True,
            "age_s": 0.0,
            "observe": self._observe,
            "control": self._control,
        }

    def probe(self) -> bool:
        return self.is_available()

    def shutdown(self) -> None:
        pass

    def stop_run(self, principal_id: str | None, run_id: str | None) -> dict[str, object] | None:
        self.stop_calls.append((principal_id, run_id))
        self.calls.append("desktop:stop_run")
        if self._stop_error is not None:
            raise self._stop_error
        if not self._live:
            return None
        return {"run_id": run_id, "desktop": {"stopped": self._stop_stopped}}

    def stop_run_if_backend_stuck(
        self,
        principal_id: str | None,
        run_id: str | None,
        token: CancelToken | None = None,
    ) -> bool:
        # Codex #213 wave 15, P2 4799999757: the backstop stops a run
        # only when its own backend is mid-call. The fake models the
        # stuck case with run_backend_stuck (the blocking handler in
        # the E6 test runs on the run backend); an idle run backend
        # answers False and is never stopped. DOT [FINDING] P2
        # 2026-12-04 15:43 (residual of wave 15 F4): with a token,
        # only the blocking handler's own token matches — a backend
        # busy with someone else's call never stops the run.
        # token=None keeps the old flag-only answer.
        self.stop_stuck_calls.append((principal_id, run_id))
        if not self.run_backend_stuck:
            return False
        if token is not None and self.blocked_token is not token:
            return False
        self.stop_run(principal_id, run_id)
        return True

    def handle(
        self,
        capability: str,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        self.calls.append(f"desktop:{capability}")
        self.handle_tokens.append(token)
        return dict(self.handle_result)


class _FakeDesktopLegacy(_FakeDesktop):
    """Old-shape service: only the single is_available() bool."""

    def is_observe_available(  # type: ignore[override]
        self, *, token: CancelToken | None = None
    ) -> bool:
        raise AttributeError("legacy service has no split readiness")

    def is_control_available(  # type: ignore[override]
        self, *, token: CancelToken | None = None
    ) -> bool:
        raise AttributeError("legacy service has no split readiness")


def _stop_daemon(
    tmp_path: Path,
    *,
    process: _FakeProcess,
    desktop: _FakeDesktop,
) -> HostBridgeDaemon:
    daemon = HostBridgeDaemon(
        tmp_path / "slavikai" / "host-bridge.sock",
        fs_service=_FakeFs(),  # type: ignore[arg-type]
        process_service=process,  # type: ignore[arg-type]
        diag_service=_FakeDiag(),  # type: ignore[arg-type]
        desktop_service=desktop,  # type: ignore[arg-type]
    )
    return daemon


def _request(
    capability: str,
    *,
    request_id: str = "r-1",
    principal_id: str | None = "owner",
    run_id: str | None = "run-1",
    params: dict[str, object] | None = None,
) -> BridgeRequest:
    return BridgeRequest(
        version=1,
        request_id=request_id,
        capability=capability,
        principal_id=principal_id,
        run_id=run_id,
        params=params if params is not None else {},
    )


def _dispatch(daemon: HostBridgeDaemon, request: BridgeRequest) -> dict[str, object]:
    return daemon._dispatch(request, CancelToken())


# --- finding 1 (P1): one accounted effect for desktop STOP ---


def test_process_stop_no_profiles_desktop_stop_without_live_backend_carries_effect(
    tmp_path: Path,
) -> None:
    # Codex #213 wave 5, P1 4780801576: stop_run sets the stopped mark
    # and returns None when there is no live backend — the STOP is real
    # (the run can no longer dispatch desktop input), so the daemon
    # must return the effect it projected for the STOP instead of
    # discarding it as an unknown capability.
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop(live=False)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert result["desktop"] == {"stopped": True, "unconfirmed": False}
    assert desktop.stop_calls == [("owner", "run-1")]
    effect = result.get("effect")
    assert isinstance(effect, dict)
    assert validate_effect_shape(effect) is None
    assert effect["kind"] == "process.stop"
    assert effect["run_id"] == "run-1"
    assert effect.get("desktop_stopped") is True


def test_process_stop_no_profiles_desktop_stop_carries_effect(tmp_path: Path) -> None:
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert result["desktop"] == {"stopped": True, "unconfirmed": False}
    assert desktop.stop_calls == [("owner", "run-1")]
    effect = result.get("effect")
    assert isinstance(effect, dict)
    assert validate_effect_shape(effect) is None
    assert effect["kind"] == "process.stop"
    assert effect["run_id"] == "run-1"
    assert effect.get("desktop_stopped") is True


def test_process_stop_probe_failed_does_not_stop_desktop(tmp_path: Path) -> None:
    process = _FakeProcess(profiles=True, available=False)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    with pytest.raises(ProcessError) as excinfo:
        _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert excinfo.value.code == "process_unavailable"
    assert desktop.stop_calls == []


def test_process_stop_invalid_params_does_not_stop_desktop(tmp_path: Path) -> None:
    process = _FakeProcess(
        profiles=True,
        available=True,
        handle_error=ProcessError("invalid_params", "params.run_id is required"),
    )
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    with pytest.raises(ProcessError) as excinfo:
        _dispatch(daemon, _request("host.process.stop", params={}))
    assert excinfo.value.code == "invalid_params"
    assert desktop.stop_calls == []


def test_process_stop_happy_path_stops_desktop_after_process_effect(
    tmp_path: Path,
) -> None:
    process = _FakeProcess(profiles=True, available=True)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    order: list[str] = []
    process.calls = order
    desktop.calls = order
    result = _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert order == ["process:host.process.stop", "desktop:stop_run"]
    assert result["desktop"] == {"stopped": True, "unconfirmed": False}
    effect = result.get("effect")
    assert isinstance(effect, dict)
    assert validate_effect_shape(effect) is None
    assert effect["kind"] == "process.stop"
    assert effect["seq"] == 7
    assert effect.get("desktop_stopped") is True


def test_process_stop_no_profiles_unconfirmed_desktop_stop(tmp_path: Path) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21: the desktop kill ran but
    # its completion is unconfirmed — the daemon must not report the
    # desktop as stopped, in the result or in the effect. The STOP
    # itself is still real (the mark blocks new input), so the
    # process.stop effect is still emitted, with desktop_stopped False.
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop(live=True, stop_stopped=False)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert result["desktop"] == {"stopped": False, "unconfirmed": True}
    assert result["unconfirmed"] is True
    effect = result.get("effect")
    assert isinstance(effect, dict)
    assert validate_effect_shape(effect) is None
    assert effect["kind"] == "process.stop"
    assert effect.get("desktop_stopped") is False
    assert effect.get("desktop_unconfirmed") is True
    assert effect.get("unconfirmed") is True


def test_process_stop_profiles_unconfirmed_desktop_stop(tmp_path: Path) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21: same, on the profiles path
    # (the desktop stop rides on the process-service answer and must
    # not be hardcoded to stopped: True there either).
    process = _FakeProcess(profiles=True, available=True)
    desktop = _FakeDesktop(live=True, stop_stopped=False)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert result["desktop"] == {"stopped": False, "unconfirmed": True}
    assert result["unconfirmed"] is True
    effect = result.get("effect")
    assert isinstance(effect, dict)
    assert validate_effect_shape(effect) is None
    assert effect["kind"] == "process.stop"
    assert effect.get("desktop_stopped") is False
    assert effect.get("desktop_unconfirmed") is True
    assert effect.get("unconfirmed") is True


def test_process_stop_profiles_desktop_stop_without_live_backend_carries_effect(
    tmp_path: Path,
) -> None:
    # Gemini #213 (daemon.py:848): stop_run sets the stopped mark and
    # returns None when there is no live backend — on the profiles path
    # the daemon used to return the process answer with NO desktop
    # annotation at all, while the no-profiles branch answers the same
    # situation with stopped: True. One semantics: the STOP annotation
    # is present and equal in both branches.
    process = _FakeProcess(profiles=True, available=True)
    desktop = _FakeDesktop(live=False)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert result["desktop"] == {"stopped": True, "unconfirmed": False}
    assert desktop.stop_calls == [("owner", "run-1")]
    effect = result.get("effect")
    assert isinstance(effect, dict)
    assert validate_effect_shape(effect) is None
    assert effect["kind"] == "process.stop"
    assert effect["run_id"] == "run-1"
    assert effect.get("desktop_stopped") is True


def test_process_stop_profiles_desktop_stop_raising_reports_unconfirmed(
    tmp_path: Path,
) -> None:
    # Same finding, the raise arm: stop_run raised after the mark was
    # set, so the kill is unconfirmed — the annotation must still be
    # present, as stopped: False (the confirmed-death rule), never
    # missing.
    process = _FakeProcess(profiles=True, available=True)
    desktop = _FakeDesktop(live=True, stop_error=RuntimeError("cul doctor died"))
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert result["desktop"] == {"stopped": False, "unconfirmed": True}
    assert desktop.stop_calls == [("owner", "run-1")]
    effect = result.get("effect")
    assert isinstance(effect, dict)
    assert validate_effect_shape(effect) is None
    assert effect["kind"] == "process.stop"
    assert effect.get("desktop_stopped") is False
    assert effect.get("desktop_unconfirmed") is True
    assert effect.get("unconfirmed") is True


def test_process_stop_no_profiles_no_desktop_service_is_unknown(
    tmp_path: Path,
) -> None:
    # Codex #213 wave 5, P1 4780801576: the old expectation (no live
    # backend -> unknown_capability) is gone — stop_run returning None
    # still sets the stopped mark, so the daemon returns the projected
    # effect; see
    # test_process_stop_no_profiles_desktop_stop_without_live_backend_carries_effect.
    # The unknown_capability raise survives only when there is no
    # desktop service at all.
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop(live=False)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    # No desktop service at all (the constructor would build a default
    # one from the FS registry, which the fake FS lacks, so clear it
    # after construction): the raise below is the only remaining
    # unknown_capability path for host.process.stop.
    daemon._desktop_service = None  # type: ignore[attr-defined]
    with pytest.raises(UnknownCapabilityError) as excinfo:
        _dispatch(daemon, _request("host.process.stop", params={"run_id": "run-1"}))
    assert excinfo.value.code == "unknown_capability"


# --- Codex #213 fix-pass (wave 2, P1 4765426173): one validated STOP target ---


def test_process_stop_mismatched_run_id_is_binding_mismatch(tmp_path: Path) -> None:
    """Envelope run_id != params.run_id: refuse BEFORE any mutation.

    The process service keys on params.run_id while the desktop stop
    used the envelope run_id, so a mismatched STOP killed one run's
    processes and another run's desktop. Now both sides use one
    validated target (params.run_id) and a mismatch is refused up
    front: neither service is touched.
    """
    process = _FakeProcess(profiles=True, available=True)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    with pytest.raises(ProcessError) as excinfo:
        _dispatch(
            daemon,
            _request("host.process.stop", run_id="run-1", params={"run_id": "run-2"}),
        )
    assert excinfo.value.code == "binding_mismatch"
    assert process.calls == []
    assert desktop.stop_calls == []


def test_process_stop_no_profiles_mismatched_run_id_is_binding_mismatch(
    tmp_path: Path,
) -> None:
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    with pytest.raises(ProcessError) as excinfo:
        _dispatch(
            daemon,
            _request("host.process.stop", run_id="run-1", params={"run_id": "run-2"}),
        )
    assert excinfo.value.code == "binding_mismatch"
    assert desktop.stop_calls == []


def test_process_stop_no_profiles_missing_run_id_is_invalid_params(
    tmp_path: Path,
) -> None:
    """params.run_id is required: without it there is no target to stop.

    The no-profiles branch used to stop the desktop from the envelope
    run_id alone; now a missing params.run_id is invalid_params
    before any mutation, matching _stop_run's own validation.
    """
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    with pytest.raises(ProcessError) as excinfo:
        _dispatch(daemon, _request("host.process.stop", params={}))
    assert excinfo.value.code == "invalid_params"
    assert desktop.stop_calls == []


@pytest.mark.parametrize("bad", ["", "x" * 257, 7, None])
def test_process_stop_bad_params_run_id_is_invalid_params(tmp_path: Path, bad: object) -> None:
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    with pytest.raises(ProcessError) as excinfo:
        _dispatch(daemon, _request("host.process.stop", params={"run_id": bad}))
    assert excinfo.value.code == "invalid_params"
    assert desktop.stop_calls == []


def test_process_stop_absent_envelope_run_id_uses_params_target(
    tmp_path: Path,
) -> None:
    """No envelope run_id: the validated params target is used everywhere.

    The process service and the desktop stop both receive
    params.run_id (the fake echoes it into the effect), never the
    absent envelope.
    """
    process = _FakeProcess(profiles=True, available=True)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(
        daemon,
        _request("host.process.stop", run_id=None, params={"run_id": "run-2"}),
    )
    assert result["run_id"] == "run-2"
    assert desktop.stop_calls == [("owner", "run-2")]
    effect = result.get("effect")
    assert isinstance(effect, dict)
    assert effect["run_id"] == "run-2"


class _FakeDesktopNoSnapshot(_FakeDesktop):
    """Old service shape: no readiness snapshot at all."""

    readiness_snapshot = None  # type: ignore[assignment]


def test_capabilities_use_the_readiness_snapshot_without_probing(tmp_path: Path) -> None:
    # DOT P2 (#369 family): the listing must not run the readiness
    # probes (they fall through to the doctor probe: slot reservation,
    # transient spawn, possible retained STOP). It reads the snapshot.
    desktop = _FakeDesktop(observe=True, control=True)
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("bridge.capabilities"))
    caps = [str(c) for c in result["capabilities"]]  # type: ignore[union-attr]
    assert all(cap in caps for cap in DESKTOP_OBSERVE_CAPABILITIES)
    assert all(cap in caps for cap in DESKTOP_CONTROL_CAPABILITIES)
    assert desktop.observe_tokens == []
    assert desktop.control_tokens == []
    assert desktop.available_tokens == []
    assert desktop.snapshot_calls == [None]
    assert result["desktop_readiness"] == {"checked": True, "age_s": 0}


def test_capabilities_hide_desktop_without_a_readiness_snapshot(tmp_path: Path) -> None:
    # Fail-closed: a service that cannot report the readiness it
    # already knows hides both families instead of probing for them.
    desktop = _FakeDesktopNoSnapshot(observe=True, control=True)
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("bridge.capabilities"))
    caps = [str(c) for c in result["capabilities"]]  # type: ignore[union-attr]
    # Only the registry diagnostic (outside both families) stays.
    assert [c for c in caps if c.startswith("host.desktop.")] == ["host.desktop.stop_state"]
    assert result["desktop_readiness"] == {"checked": False, "age_s": None}
    assert desktop.observe_tokens == []
    assert desktop.control_tokens == []


# --- finding 2 (P2): observe stays visible when only control is down ---


def test_capabilities_keep_observe_when_only_control_unavailable(
    tmp_path: Path,
) -> None:
    desktop = _FakeDesktop(observe=True, control=False)
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("bridge.capabilities"))
    caps = [str(c) for c in result["capabilities"]]  # type: ignore[union-attr]
    for cap in DESKTOP_OBSERVE_CAPABILITIES:
        assert cap in caps
    for cap in DESKTOP_CONTROL_CAPABILITIES:
        assert cap not in caps


def test_capabilities_hide_all_desktop_when_observe_unavailable(
    tmp_path: Path,
) -> None:
    desktop = _FakeDesktop(observe=False, control=False)
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("bridge.capabilities"))
    caps = [str(c) for c in result["capabilities"]]  # type: ignore[union-attr]
    # DOT P2 #368: the retained-unconfirmed-STOP counter is a registry
    # read outside both readiness families, so it stays visible exactly
    # when the desktop is not ready — that is when an operator needs it.
    assert "host.desktop.stop_state" in caps
    assert [c for c in caps if c.startswith("host.desktop.")] == ["host.desktop.stop_state"]


def test_capabilities_keep_process_stop_when_desktop_stop_available(
    tmp_path: Path,
) -> None:
    # Greptile #213 (host.process.stop capability): with no profiles
    # the process service is unavailable, so the listing hid all of
    # PROCESS_CAPABILITIES — including host.process.stop, which the
    # desktop branch serves whenever a desktop service is configured
    # (see _process_stop). The supported STOP must stay visible; the
    # other process capabilities stay hidden.
    process = _FakeProcess(profiles=False, available=False)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(daemon, _request("bridge.capabilities"))
    caps = [str(c) for c in result["capabilities"]]  # type: ignore[union-attr]
    assert "host.process.stop" in caps
    assert "host.process.run" not in caps
    assert "host.process.poll" not in caps
    assert "host.process.kill" not in caps


def test_capabilities_hide_process_stop_when_probe_failed(
    tmp_path: Path,
) -> None:
    # The same listing with profiles but a failed enforcement probe:
    # the STOP is refused (process_unavailable) before any mutation,
    # so it stays hidden — only the no-profiles desktop branch keeps
    # it visible.
    process = _FakeProcess(profiles=True, available=False)
    desktop = _FakeDesktop(live=True)
    daemon = _stop_daemon(tmp_path, process=process, desktop=desktop)
    result = _dispatch(daemon, _request("bridge.capabilities"))
    caps = [str(c) for c in result["capabilities"]]  # type: ignore[union-attr]
    assert "host.process.stop" not in caps


def test_observe_call_succeeds_when_only_control_unavailable(tmp_path: Path) -> None:
    desktop = _FakeDesktop(observe=True, control=False, handle_result={"windows": []})
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("host.desktop.list_windows"))
    assert result == {"windows": []}
    assert desktop.calls == ["desktop:host.desktop.list_windows"]


def test_health_answers_when_only_control_unavailable(tmp_path: Path) -> None:
    desktop = _FakeDesktop(
        observe=True,
        control=False,
        handle_result={"available": False, "blockers": ["no input"]},
    )
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("host.desktop.health"))
    assert result["available"] is False


def test_health_answers_when_observe_unavailable(tmp_path: Path) -> None:
    # Gemini #213 (daemon.py:980): health is the diagnostic that
    # reports the observe blocker, so it must answer exactly when
    # observe is down — with the blocker named — instead of being
    # refused with desktop_unavailable by the observe gate.
    desktop = _FakeDesktop(
        observe=False,
        control=True,
        handle_result={"available": False, "blockers": ["no input"]},
    )
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("host.desktop.health"))
    assert result["available"] is False
    assert result["blockers"] == ["no input"]
    assert desktop.calls == ["desktop:host.desktop.health"]


def test_stop_state_answers_without_running_the_availability_probe(tmp_path: Path) -> None:
    # DOT P2 #368: the counter read must not run the doctor probe —
    # the availability check itself spawns a transient backend (a
    # process the counter would then count). The read answers even
    # while observe is down, and both readiness probes stay untouched.
    desktop = _FakeDesktop(
        observe=False,
        control=False,
        handle_result={"unconfirmed_stop_count": 2},
    )
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("host.desktop.stop_state"))
    assert result == {"unconfirmed_stop_count": 2}
    assert desktop.calls == ["desktop:host.desktop.stop_state"]
    assert desktop.observe_tokens == []
    assert desktop.control_tokens == []


def test_observe_call_refused_when_observe_unavailable(tmp_path: Path) -> None:
    # Guard for the health exemption above: ordinary observe calls
    # are still refused while observe is down — only health, the
    # diagnostic, bypasses the gate.
    desktop = _FakeDesktop(observe=False, control=True, handle_result={"windows": []})
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    with pytest.raises(DesktopError) as excinfo:
        _dispatch(daemon, _request("host.desktop.list_windows"))
    assert excinfo.value.code == "desktop_unavailable"
    assert desktop.calls == []


def test_control_call_refused_when_only_control_unavailable(tmp_path: Path) -> None:
    desktop = _FakeDesktop(observe=True, control=False)
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    with pytest.raises(DesktopError) as excinfo:
        _dispatch(daemon, _request("host.desktop.click", params={}))
    assert excinfo.value.code == "desktop_unavailable"
    assert desktop.calls == []


def test_legacy_desktop_service_falls_back_to_single_availability(
    tmp_path: Path,
) -> None:
    desktop = _FakeDesktopLegacy(observe=False, control=False, split=False)
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("bridge.capabilities"))
    caps = [str(c) for c in result["capabilities"]]  # type: ignore[union-attr]
    # Same rule as the split service below: only the registry
    # diagnostic survives an unavailable desktop.
    assert [c for c in caps if c.startswith("host.desktop.")] == ["host.desktop.stop_state"]
    with pytest.raises(DesktopError) as excinfo:
        _dispatch(daemon, _request("host.desktop.list_windows"))
    assert excinfo.value.code == "desktop_unavailable"


# --- Codex #213 wave 12, P2 4790338034: the request token must reach the
# desktop availability check. The daemon ran _desktop_availability()
# (and through it _doctor_cached) WITHOUT a token before every handler,
# so a stale doctor cache cost up to 30 s spawn + 60 s doctor against a
# 30 s observe deadline — bypassing the wave-8 fix inside health().


def test_desktop_availability_receives_request_token(tmp_path: Path) -> None:
    # The pre-handler availability check (:797) must receive the same
    # request token the handler gets — the token the daemon hands to
    # _dispatch, not None.
    desktop = _FakeDesktop(observe=True, control=True)
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    result = _dispatch(daemon, _request("host.desktop.list_windows"))
    assert result["windows"] == []
    assert len(desktop.observe_tokens) == 1
    assert len(desktop.handle_tokens) == 1
    assert desktop.observe_tokens[0] is not None
    assert desktop.observe_tokens[0] is desktop.handle_tokens[0]


def test_capabilities_listing_passes_request_token_to_availability(
    tmp_path: Path,
) -> None:
    # DOT P2 (#369 family): the listing no longer reaches the
    # availability calls at all — those fall through to a doctor probe
    # (spawn + possible retained STOP). The request token therefore
    # stops at the snapshot read, and the families follow the cached
    # readiness the fake reports.
    desktop = _FakeDesktop(observe=True, control=True)
    daemon = _stop_daemon(tmp_path, process=_FakeProcess(), desktop=desktop)
    token = CancelToken(deadline=time.monotonic() + 30.0, request_id="r-cap")
    result = daemon._dispatch(_request("bridge.capabilities"), token)
    caps = [str(c) for c in result["capabilities"]]  # type: ignore[union-attr]
    assert any(c.startswith("host.desktop.") for c in caps)
    assert desktop.observe_tokens == []
    assert desktop.control_tokens == []
    assert desktop.snapshot_calls == [None]


# --- Codex #213 wave 14 fix-pass (DOT DEC-W14-D41-001, strict D4-1) ------


class _BlockingDesktop(_FakeDesktop):
    """A desktop service whose handle stays wedged until the test
    releases it — the stand-in for a handler wedged in a check-free
    zone (finding B's blocked stdin write, which never returns).

    The hold is an Event the test releases in finally, NOT the token
    deadline: a fake that returns success as soon as the token
    expires races the daemon's join/is_alive check at the deadline
    boundary, and under CI scheduling the worker can win that race
    and answer success instead of request_timeout (DOT [FINDING]
    2026-12-13 15:37 on #358 — six quality jobs, DID NOT RAISE).
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.release = threading.Event()

    def handle(
        self,
        capability: str,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        self.calls.append(f"desktop:{capability}")
        self.handle_tokens.append(token)
        # The blocking call runs on the run backend with this token —
        # the backstop links the stop to it (residual of wave 15 F4).
        self.blocked_token = token
        self.release.wait(timeout=10.0)
        return dict(self.handle_result)


def test_desktop_timeout_stops_stuck_run(tmp_path: Path) -> None:
    # Codex #213 wave 14, P2 4792460314 (class 3, finding B; backstop
    # E6): a daemon timeout only cancelled the token and abandoned
    # the worker — when the worker was blocked in a check-free zone
    # (the stdin write), it never returned, _record_cancelled_call
    # never ran, the run was never marked stopped, and the next
    # control call wedged forever on the unbounded tx-lock. The
    # backstop stops the desktop run on the overrun path, so the
    # backend's tree is killed and the run is marked stopped.
    process = _FakeProcess(profiles=False)
    desktop = _BlockingDesktop()
    daemon = HostBridgeDaemon(
        tmp_path / "slavikai" / "host-bridge.sock",
        fs_service=_FakeFs(),  # type: ignore[arg-type]
        process_service=process,  # type: ignore[arg-type]
        diag_service=_FakeDiag(),  # type: ignore[arg-type]
        desktop_service=desktop,  # type: ignore[arg-type]
        capability_deadlines={"host.desktop.click": 0.5},
    )
    try:
        with pytest.raises(RequestTimeoutError):
            daemon._dispatch_with_deadline(
                _request("host.desktop.click", principal_id="owner", run_id="run-1")
            )
    finally:
        desktop.release.set()
    assert desktop.stop_calls == [("owner", "run-1")]


def test_non_desktop_timeout_does_not_stop_run(tmp_path: Path) -> None:
    # Same backstop, boundary: a timeout on a NON-desktop capability
    # must not stop any desktop run — the backstop is desktop-only.
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop()
    parked = threading.Event()

    def _parked_dispatch(request: BridgeRequest) -> dict[str, object]:
        parked.wait(10.0)
        return {"parked": True}

    daemon = HostBridgeDaemon(
        tmp_path / "slavikai" / "host-bridge.sock",
        dispatch_fn=_parked_dispatch,
        fs_service=_FakeFs(),  # type: ignore[arg-type]
        process_service=process,  # type: ignore[arg-type]
        diag_service=_FakeDiag(),  # type: ignore[arg-type]
        desktop_service=desktop,  # type: ignore[arg-type]
        capability_deadlines={"host.fs.read": 0.5},
    )
    try:
        with pytest.raises(RequestTimeoutError):
            daemon._dispatch_with_deadline(_request("host.fs.read"))
    finally:
        parked.set()
    assert desktop.stop_calls == []


def test_health_timeout_does_not_stop_run(tmp_path: Path) -> None:
    # Codex #213 wave 15, P2 4799999757: health is a read-only
    # diagnostic on the separate doctor backend — a health timeout
    # must never stop the attributed run, even when that run's backend
    # is mid-call elsewhere. The probe cancels itself through its own
    # token + finally; the backstop does not consult the service at
    # all for health.
    process = _FakeProcess(profiles=False)
    desktop = _BlockingDesktop()
    daemon = HostBridgeDaemon(
        tmp_path / "slavikai" / "host-bridge.sock",
        fs_service=_FakeFs(),  # type: ignore[arg-type]
        process_service=process,  # type: ignore[arg-type]
        diag_service=_FakeDiag(),  # type: ignore[arg-type]
        desktop_service=desktop,  # type: ignore[arg-type]
        capability_deadlines={"host.desktop.health": 0.5},
    )
    try:
        with pytest.raises(RequestTimeoutError):
            daemon._dispatch_with_deadline(
                _request("host.desktop.health", principal_id="owner", run_id="run-1")
            )
    finally:
        desktop.release.set()
    assert desktop.stop_calls == []
    assert desktop.stop_stuck_calls == []


def test_availability_probe_overrun_does_not_stop_run(tmp_path: Path) -> None:
    # Same finding, sweep: the availability probe runs BEFORE the
    # handler for every desktop capability, on the doctor backend —
    # an overrun there must not stop the run either, because the run's
    # backend is idle (the stuck work never ran on it). The backstop
    # consults the service, which declines to stop.
    process = _FakeProcess(profiles=False)
    desktop = _FakeDesktop(run_backend_stuck=False)
    desktop.observe_delay_s = 2.0
    daemon = HostBridgeDaemon(
        tmp_path / "slavikai" / "host-bridge.sock",
        fs_service=_FakeFs(),  # type: ignore[arg-type]
        process_service=process,  # type: ignore[arg-type]
        diag_service=_FakeDiag(),  # type: ignore[arg-type]
        desktop_service=desktop,  # type: ignore[arg-type]
        capability_deadlines={"host.desktop.list_windows": 0.5},
    )
    with pytest.raises(RequestTimeoutError):
        daemon._dispatch_with_deadline(
            _request("host.desktop.list_windows", principal_id="owner", run_id="run-1")
        )
    assert desktop.stop_stuck_calls == [("owner", "run-1")]
    assert desktop.stop_calls == []


# --- wave 15 F4, real service + real daemon (the exact defect) ---


_HEALTHY_DOCTOR: dict[str, object] = {
    # CUL-faithful: a healthy real doctor always reports the six
    # can_* readiness flags. Mirrors FakeBackend.doctor_result in
    # test_host_bridge_desktop.py.
    "readiness": {
        "ready": True,
        "blockers": [],
        "can_register_mcp_tools": True,
        "can_build_accessibility_tree": True,
        "can_query_windows": True,
        "can_focus_apps": True,
        "can_focus_windows": True,
        "can_send_development_input": True,
    },
    "capabilities": {"screenshot": True, "windows": True, "focus": True},
}


class _RealRunBackend:
    """A run backend that is idle by construction: no call in flight."""

    def __init__(self) -> None:
        self.stopped = False
        # DOT [FINDING] P2 2026-12-04 15:43 (residual of wave 15 F4):
        # tests pin a foreign in-flight call here — the backstop must
        # not stop the run for someone else's call.
        self.call_in_flight = False
        self.call_in_flight_token: CancelToken | None = None

    def spawn(self, *args: object, **kwargs: object) -> None:
        pass

    def stop(self) -> bool:
        self.stopped = True
        return True

    def is_call_in_flight(self, token: CancelToken | None = None) -> bool:
        if not self.call_in_flight:
            return False
        if token is None:
            return True
        return self.call_in_flight_token is token


class _RealDoctorBackend:
    """A doctor backend whose doctor() call follows the given script."""

    def __init__(self, *, doctor_delay_s: float, tail_s: float) -> None:
        self.doctor_delay_s = doctor_delay_s
        self.tail_s = tail_s
        self.stopped = False
        self.doctor_calls = 0

    def spawn(self, *args: object, **kwargs: object) -> None:
        pass

    def stop(self) -> bool:
        self.stopped = True
        return True

    def doctor(self, *, token: CancelToken | None = None) -> dict[str, object]:
        self.doctor_calls += 1
        # Wait out the daemon deadline like a wedged CUL _call, then
        # model the _kill_tree tail: sleep past the deadline and only
        # then raise the timeout the probe itself observes.
        if token is not None:
            while not token.cancelled and token.remaining_s > 0:
                time.sleep(0.05)
        time.sleep(self.tail_s)
        raise RequestTimeoutError("doctor probe timed out")


def _real_desktop_daemon(
    tmp_path: Path,
    *,
    factory: object,
    deadlines: dict[str, float],
) -> tuple[HostDesktopService, HostBridgeDaemon, _RealRunBackend]:
    config = DesktopConfig(
        backend="cul-gnome",
        binary=Path("/nonexistent/computer-use-linux"),
        sha256=CUL_PINNED_SHA256,
        allowlist=("org.gnome.TextEditor",),
        screenshots_dir=tmp_path / "shots",
        screenshots_root_id="work",
    )
    service = HostDesktopService(
        config,
        backend_factory=factory,
        effect_emitter=EffectEmitter(),  # type: ignore[arg-type]
    )
    run_backend = _RealRunBackend()
    service._backends[("owner", "run-1")] = run_backend  # type: ignore[assignment]
    daemon = HostBridgeDaemon(
        tmp_path / "host-bridge.sock",
        desktop_service=service,  # type: ignore[arg-type]
        capability_deadlines=deadlines,
        request_timeout_s=1.0,
    )
    return service, daemon, run_backend


class _HealthyDoctorBackend(_RealDoctorBackend):
    def __init__(self) -> None:
        super().__init__(doctor_delay_s=0.0, tail_s=0.0)

    def doctor(self, *, token: CancelToken | None = None) -> dict[str, object]:
        self.doctor_calls += 1
        return dict(_HEALTHY_DOCTOR)


def test_health_probe_timeout_does_not_stop_live_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 15, P2 4799999757, real service + real daemon:
    # a health request whose doctor probe overruns the daemon deadline
    # (the probe's _kill_tree tail keeps the worker alive past it)
    # must time out WITHOUT stopping the healthy backend of the
    # attributed run or setting a stop-mark. The probe stops itself
    # through its own finally.
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    slow = _RealDoctorBackend(doctor_delay_s=0.0, tail_s=1.0)
    doctors: list[object] = [_HealthyDoctorBackend(), slow]

    def factory() -> object:
        return doctors.pop(0)

    service, daemon, run_backend = _real_desktop_daemon(
        tmp_path, factory=factory, deadlines={"host.desktop.health": 1.0}
    )
    with pytest.raises(RequestTimeoutError):
        daemon._dispatch_with_deadline(
            _request("host.desktop.health", principal_id="owner", run_id="run-1")
        )
    assert not run_backend.stopped
    assert ("owner", "run-1") not in service._stopped_runs
    # The slow probe finishes its tail and stops itself via its own
    # finally — the run backend is still untouched afterwards.
    time.sleep(1.5)
    assert slow.stopped
    assert not run_backend.stopped
    assert ("owner", "run-1") not in service._stopped_runs


def test_availability_probe_overrun_does_not_stop_live_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding, sweep, real service + real daemon: a list_windows
    # request stuck inside the availability probe (before the handler)
    # must time out WITHOUT stopping the run — the stuck work never
    # ran on the run's backend.
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    slow = _RealDoctorBackend(doctor_delay_s=0.0, tail_s=1.0)

    def factory() -> object:
        return slow

    service, daemon, run_backend = _real_desktop_daemon(
        tmp_path, factory=factory, deadlines={"host.desktop.list_windows": 1.0}
    )
    with pytest.raises(RequestTimeoutError):
        daemon._dispatch_with_deadline(
            _request("host.desktop.list_windows", principal_id="owner", run_id="run-1")
        )
    assert not run_backend.stopped
    assert ("owner", "run-1") not in service._stopped_runs
    time.sleep(1.5)
    assert slow.stopped
    assert not run_backend.stopped
    assert ("owner", "run-1") not in service._stopped_runs


def test_availability_probe_overrun_does_not_stop_busy_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] P2 2026-12-04 15:43, residual of wave 15 F4, real
    # service + real daemon (the exact defect): a list_windows
    # request stuck inside the availability probe (before the handler)
    # must time out WITHOUT stopping the run — even when the run's
    # backend is mid-call on an UNRELATED call. The backstop links
    # the stop to the specific cancelled request: the timed-out
    # request's token is in flight on the doctor backend (inside the
    # probe), never on the run backend.
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    slow = _RealDoctorBackend(doctor_delay_s=0.0, tail_s=1.0)

    def factory() -> object:
        return slow

    service, daemon, run_backend = _real_desktop_daemon(
        tmp_path, factory=factory, deadlines={"host.desktop.list_windows": 1.0}
    )
    run_backend.call_in_flight = True
    run_backend.call_in_flight_token = CancelToken(
        deadline=time.monotonic() + 30.0, request_id="other-request"
    )
    with pytest.raises(RequestTimeoutError):
        daemon._dispatch_with_deadline(
            _request("host.desktop.list_windows", principal_id="owner", run_id="run-1")
        )
    assert not run_backend.stopped
    assert ("owner", "run-1") not in service._stopped_runs
    time.sleep(1.5)
    assert slow.stopped
    assert not run_backend.stopped
    assert ("owner", "run-1") not in service._stopped_runs
