"""Broker process for the split boundary (E03-T11 §9.2, design §5).

The broker is the ONLY spawn surface of the confined worker: CUL
spawn + stdio relay, the three allowlisted ``gdbus`` calls, process
profile spawns, ``systemctl`` operations and ``cgroup.kill`` — all
behind the closed protocol of ``host_bridge.broker`` (§5.2), where
arbitrary argv/env/paths are inexpressible. It runs as a separate
systemd user service of the same UID (Owner decision §8.2), loads
the same owner config as the worker (desktop pin, process profiles)
and derives every argv/env/grant from that config itself; the
worker sends only enum commands, a pinned-hash expectation, a
profile id with raw slot values, and ownership bindings.

Honest exception (design §5.4): the broker itself has NO OS FS
boundary. Compromise of the broker is compromise of the owner's
UID, as daemon compromise is today; the split narrows the exposed
surface to this small process and its closed protocol, it does not
eliminate the risk. The claim names this directly.

Lifecycle (§5.2): the broker starts before the worker; at startup
it sweeps leftover bridge scopes of its namespace (process scopes
survive a broker restart; CUL dies by PDEATHSIG). Handle bindings
``(principal_id, run_id, generation)`` live here, so a restarted
worker reconciles ``broker.live_handles`` before admitting new
desktop/process work. STOP is generation-bound and idempotent;
settlement (``confirmed``) is reported separately from the request.
"""

from __future__ import annotations

import fcntl
import json
import os
import queue
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any, Final, cast

from host_bridge.broker import (
    BROKER_PROTOCOL_VERSION,
    SPILL_NAME_RE,
    BrokerCapability,
    BrokerError,
    BrokerHandleRegistry,
    BrokerRequest,
    GdbusCommand,
    HandleKind,
    SystemctlOperation,
    broker_config_digest,
    roots_digest,
    unit_namespace_prefix,
    validate_broker_request,
)
from host_bridge.broker_client import MAX_BROKER_FRAME_BYTES, broker_socket_path
from host_bridge.cul_mcp import (
    _ATSPI_ACCESSIBLE_INTERFACE,
    _ATSPI_BUS_OBJECT_PATH,
    _ATSPI_BUS_SERVICE,
    _DBUS_OBJECT_PATH,
    _DBUS_SERVICE,
    _MAX_QUEUE_BYTES,
    _MAX_REPLY_LINE_CHARS,
    _STDERR_LINE_CHARS,
    _STDERR_TAIL_CHARS,
    _TRAMPOLINE_SRC,
    _parse_gdbus_string,
    _read_pinned_spill,
)
from host_bridge.daemon import (
    _qualify_socket_dir,
    read_peer_cred,
    resolve_socket_path,
)
from host_bridge.desktop import (
    CUL_STOP_WAIT_S,
    INDICATOR_HELPER_BINARY_NAME,
    DesktopConfig,
    DesktopError,
    _check_binary,
    _open_and_hash_pinned_binary,
    desktop_subprocess_env,
    desktop_subprocess_env_for_read,
    send_indicator_announce,
)
from host_bridge.fs import CancelToken, HostFsService, RootsRegistry, load_registry
from host_bridge.process import (
    HostProcessService,
    ProcessError,
    SpawnHandle,
    SystemdRunSpawner,
    load_profiles,
    prepare_process_spawn,
    profiles_digest,
    run_enforcement_probe,
    scope_namespace_for,
    scope_unit_name,
)
from host_bridge.protocol import BridgeConfigError

_ACCEPT_TIMEOUT_S: Final[float] = 0.2
_GDBUS_TIMEOUT_S: Final[float] = 10.0
# Broker-side wait for one CUL reply frame; the worker's own request
# deadline (<= 300 s tool budget) fires first in practice.
_CUL_REPLY_WAIT_S: Final[float] = 330.0
_KILL_GROUP_SETTLE_S: Final[float] = 1.0

# Admission bounds (slice 74): thread-per-connection and
# thread-per-frame were unbounded -- 60 idle connections held 60
# threads and one connection flooded 100 inflight request threads.
# Live connections/requests are never evicted; excess connections
# are closed before any protocol bytes and excess frames are
# answered typed broker_capacity_exceeded on a connection that
# stays usable. A priority reserve inside the inflight cap keeps
# STOP-class frames (handle_stop, cgroup_kill, systemctl
# kill_scope) and reconciliation/liveness (live_handles, hello)
# admissible while ordinary frames saturate the rest (K-12).
MAX_CONCURRENT_CONNECTIONS: Final[int] = 16
MAX_INFLIGHT_REQUESTS: Final[int] = 64
_PRIORITY_CAPABILITIES: Final[frozenset[str]] = frozenset(
    {
        BrokerCapability.HANDLE_STOP.value,
        BrokerCapability.CGROUP_KILL.value,
        BrokerCapability.LIVE_HANDLES.value,
        BrokerCapability.HELLO.value,
    }
)


def _frame_admission(line: bytes) -> tuple[str, bool]:
    """Best-effort (request_id, is_priority) for admission only.

    The authoritative validation still runs in _serve_frame_inner;
    a malformed frame is ordinary class with no id to answer to,
    exactly as the malformed arm there answers request_id "".
    """
    try:
        payload = json.loads(line)
    except (ValueError, UnicodeDecodeError, RecursionError):
        # JSONDecodeError is a ValueError; a 4400-digit integer is a
        # plain ValueError and ~10000-deep nesting RecursionError
        # (Codex P2 on slice 74). Admission must not crash the
        # connection loop: the frame handler answers typed
        # (malformed_request / broker_internal) and the multiplexed
        # connection stays usable for other pending requests.
        return "", False
    if not isinstance(payload, dict):
        return "", False
    request_id = payload.get("request_id")
    capability = payload.get("capability")
    # A non-string capability (list/dict) is unhashable: it must
    # reach validate_broker_request for its typed refusal, not
    # crash the connection loop here (Codex P2 on slice 74).
    priority = isinstance(capability, str) and capability in _PRIORITY_CAPABILITIES
    if capability == BrokerCapability.SYSTEMCTL.value:
        params = payload.get("params")
        # kill_scope is the STOP itself; show_load_active is its
        # settlement probe (unit-gone confirmation) -- a STOP that
        # can kill but cannot confirm settlement reports unconfirmed
        # over an empty scope (Codex P2 on slice 74).
        priority = isinstance(params, dict) and params.get("operation") in (
            SystemctlOperation.KILL_SCOPE.value,
            SystemctlOperation.SHOW_LOAD_ACTIVE.value,
        )
    return (request_id if isinstance(request_id, str) else ""), priority


class _CulChild:
    """One CUL subprocess owned by the broker + its stdio queues."""

    def __init__(self, handle_id: str, proc: subprocess.Popen[str]) -> None:
        self.handle_id = handle_id
        self.proc = proc
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.lines_bytes = 0
        self.stderr_tail: list[str] = []
        self.stderr_chars = 0
        self.lock = threading.Lock()  # one stdio frame in flight
        self.state_lock = threading.Lock()
        self.kill_signalled = False
        # Spill basenames CUL announced in THIS child's answers
        # (§9.3 fix-pass relay), each bound to the (st_dev, st_ino)
        # identity of the object opened at announce time: only these
        # may be read back through broker.cul_spill_read, and only
        # while the name still resolves (pinned, O_NOFOLLOW) to that
        # same object. Bounded, oldest evicted.
        self.spill_names: dict[str, tuple[int, int]] = {}

    def record_spill_name(self, name: str, identity: tuple[int, int]) -> None:
        with self.state_lock:
            self.spill_names.pop(name, None)
            self.spill_names[name] = identity
            while len(self.spill_names) > 16:
                self.spill_names.pop(next(iter(self.spill_names)))

    def spill_identity(self, name: str) -> tuple[int, int] | None:
        with self.state_lock:
            return self.spill_names.get(name)

    def stderr_text(self) -> str:
        with self.state_lock:
            return "".join(self.stderr_tail)[-_STDERR_TAIL_CHARS:]


class _ConnectionState:
    """Accepted-request accounting for the reconciliation barrier."""

    __slots__ = ("inflight", "closed")

    def __init__(self) -> None:
        self.inflight = 0
        self.closed = False


def _write_spec_run_dir_locator(spec_path: Path, run_dir: Path) -> None:
    """Write the trusted run-dir locator beside a broker spec.

    The helper routes a bad_spec refusal by this locator when the
    spec itself cannot be parsed (DOT P2 on #674); it lives in the
    same broker-private dir as the spec, created O_EXCL 0600 so a
    planted file is never adopted. Raises OSError on failure; the
    caller refuses the spawn typed instead of launching a helper
    whose refusal would be unroutable.
    """
    locator_path = spec_path.with_name(spec_path.name + ".run_dir")
    fd = os.open(
        locator_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600
    )
    try:
        payload = str(run_dir).encode("utf-8")
        view = memoryview(payload)
        while view:
            view = view[os.write(fd, view) :]
    finally:
        os.close(fd)


class BrokerServer:
    """Closed-protocol broker: dispatch + handle ownership."""

    def __init__(
        self,
        registry: RootsRegistry,
        *,
        socket_dir: Path,
        desktop_config: DesktopConfig | None = None,
        max_connections: int = MAX_CONCURRENT_CONNECTIONS,
        max_inflight: int = MAX_INFLIGHT_REQUESTS,
    ) -> None:
        self._registry = registry
        self._socket_dir = socket_dir
        self._namespace = scope_namespace_for(socket_dir)
        self._desktop_config = desktop_config
        self._handles = BrokerHandleRegistry()
        self._cul_children: dict[str, _CulChild] = {}
        self._process_handles: dict[str, SpawnHandle] = {}
        # Handles registered but whose child/scope is not published
        # yet: a STOP landing here is unconfirmed, never proof of
        # absence, and the spawn thread must not launch past it.
        self._spawning: set[str] = set()
        # PR_SET_PDEATHSIG binds to the creating THREAD on Linux.
        # CUL Popen therefore runs on this long-lived thread, never
        # on a per-request thread whose exit would SIGTERM the CUL
        # while the broker is alive.
        self._spawn_queue: queue.Queue[
            tuple[Callable[[], subprocess.Popen[str]], threading.Event, dict[str, object]]
        ] = queue.Queue()
        self._spawn_thread = threading.Thread(
            target=self._spawn_loop, name="broker-spawn", daemon=True
        )
        self._spawn_thread.start()
        self._children_lock = threading.Lock()
        # Reconciliation barrier (§5.2): a spawn frame accepted from
        # a previous worker connection may register its handle after
        # that worker dies. live_handles therefore waits until every
        # other connection is closed and its accepted request
        # threads have settled, so the snapshot cannot miss a target
        # that registers a moment later.
        self._conn_cond = threading.Condition()
        self._connections: dict[int, _ConnectionState] = {}
        self._next_conn_id = 0
        if max_connections < 1 or max_inflight < 2:
            raise BridgeConfigError(
                "admission caps must allow at least one connection and "
                "two inflight requests (ordinary + priority reserve)"
            )
        self._max_connections = max_connections
        self._max_inflight = max_inflight
        self._inflight_reserve = max(1, min(8, max_inflight // 8))
        # Connections past the ordinary cap enter a bounded
        # priority-only reserve, so a reconnecting worker can still
        # deliver STOP/reconciliation frames while ordinary
        # connections saturate the cap (same class as the daemon).
        self._connection_reserve = max(1, min(4, max_connections // 4))
        self._live_connections = 0
        self._ordinary_connections = 0
        self._a11y_bus_address: str | None = None
        self._a11y_bus_address_at: float = 0.0
        self._a11y_lock = threading.Lock()
        # Process preparation/validation runs broker-side from the
        # same config: the service is used for profile validation
        # and the enforcement probe, never for worker registries.
        fs_service = HostFsService(registry)
        self._profiles = {p.id: p for p in load_profiles(registry)}
        self._process_service = HostProcessService(
            fs_service,
            registry,
            runtime_dir=socket_dir,
            profiles=tuple(self._profiles.values()),
            autostart_reaper=False,
        )
        self._spawner = SystemdRunSpawner()
        self._listener: socket.socket | None = None
        self._socket_identity: tuple[int, int] | None = None
        self._lock_file: IO[Any] | None = None
        self._stop = threading.Event()

    @property
    def namespace(self) -> str:
        return self._namespace

    def config_digest(self) -> str:
        """Digest of the spawn-relevant config this broker loaded.

        The worker computes the same digest from its own config and
        refuses to start spawn surfaces on mismatch: restarting only
        one side after a profile/desktop/root change must not execute a
        stale definition.
        """
        return broker_config_digest(
            profiles_digest(tuple(self._profiles.values())),
            desktop_binary=(str(self._desktop_config.binary) if self._desktop_config else None),
            desktop_sha256=(self._desktop_config.sha256 if self._desktop_config else None),
            roots_digest_hex=roots_digest(
                ((root.id, str(root.path), root.mode) for root in self._registry.roots),
                (str(path) for path in self._registry.write_excluded),
            ),
        )

    # -- lifecycle -----------------------------------------------------

    def start(self) -> None:
        """Qualify socket dir, take the flock, bind, sweep, listen.

        Startup orphan sweep (§5.2): process scopes survive a broker
        restart, so leftover scopes of this namespace are destroyed
        checked before serving; failure is fatal (fail-closed), the
        same discipline as the worker's sweep. CUL children of a dead
        broker died by PDEATHSIG and need no sweep.
        """
        parent = self._socket_dir
        dir_fd = _qualify_socket_dir(parent)
        lock_path = parent / "host-bridge-broker.lock"
        try:
            lock_fd = os.open(
                lock_path.name,
                os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                0o600,
                dir_fd=dir_fd,
            )
        except OSError as exc:
            os.close(dir_fd)
            raise BridgeConfigError(f"cannot open broker lock file {lock_path}: {exc}") from exc
        os.close(dir_fd)
        info = os.fstat(lock_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            os.close(lock_fd)
            raise BridgeConfigError(
                f"broker lock file {lock_path} is not a regular file owned by the broker UID"
            )
        os.fchmod(lock_fd, 0o600)
        lock_file = os.fdopen(lock_fd, "w")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            lock_file.close()
            raise BridgeConfigError(f"host bridge broker already running ({exc})") from exc
        self._lock_file = lock_file
        listener: socket.socket | None = None
        try:
            socket_path = broker_socket_path(parent)
            if socket_path.exists() or socket_path.is_symlink():
                existing = socket_path.lstat()
                if not stat.S_ISSOCK(existing.st_mode) or existing.st_uid != os.getuid():
                    raise BridgeConfigError(
                        f"refusing to replace non-socket or foreign file: {socket_path}"
                    )
                if self._socket_has_live_listener(socket_path):
                    raise BridgeConfigError(f"host bridge broker already running: {socket_path}")
                socket_path.unlink(missing_ok=True)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            old_umask = os.umask(0o177)
            try:
                listener.bind(str(socket_path))
            finally:
                os.umask(old_umask)
            bound = socket_path.lstat()
            if (
                not stat.S_ISSOCK(bound.st_mode)
                or bound.st_uid != os.getuid()
                or stat.S_IMODE(bound.st_mode) != 0o600
            ):
                raise BridgeConfigError(f"bound broker socket {socket_path} is unqualified")
            self._socket_identity = (bound.st_dev, bound.st_ino)
            listener.listen(4)
            listener.settimeout(_ACCEPT_TIMEOUT_S)
            self._listener = listener
            current = socket_path.lstat()
            if (current.st_dev, current.st_ino) != self._socket_identity:
                raise BridgeConfigError(f"broker socket {socket_path} was replaced at startup")
            self._sweep_orphan_scopes()
        except BaseException:
            if listener is not None:
                listener.close()
            self._listener = None
            self._socket_identity = None
            lock_file.close()
            self._lock_file = None
            raise

    @staticmethod
    def _socket_has_live_listener(path: Path) -> bool:
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            probe.connect(str(path))
        except OSError:
            return False
        finally:
            probe.close()
        return True

    def _sweep_orphan_scopes(self) -> None:
        prefix = unit_namespace_prefix(self._namespace)
        for unit_name in SystemdRunSpawner.list_bridge_scopes():
            if not unit_name.startswith(prefix):
                continue
            if not self._spawner.destroy_scope_checked(unit_name):
                raise BridgeConfigError(
                    f"broker orphan sweep failed: scope {unit_name} still present"
                )

    def _broker_private_dir(self) -> Path:
        """Broker-private dir for trusted helper specs.

        Sibling of the socket dir: outside the confined worker's
        Landlock RW grant on socket_dir, so a compromised worker
        cannot rewrite a spec between broker preparation and
        helper read. Qualified fail-closed (no symlink, own UID).
        The name is deliberately short: the enforcement probe binds
        probe.sock under this dir, and a long private-dir name pushed
        that path past the AF_UNIX limit for runtime dirs whose
        worker/broker sockets still fit (Codex P2, PR #421).
        """
        private = self._socket_dir.parent / ".broker"
        try:
            private.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(private, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                info = os.fstat(fd)
                if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
                    raise BrokerError("spawn_failed", "broker private dir is unqualified")
                os.fchmod(fd, 0o700)
            finally:
                os.close(fd)
        except OSError as exc:
            raise BrokerError("spawn_failed", f"broker private dir unusable: {exc}") from exc
        return private

    def _spawn_loop(self) -> None:
        while True:
            factory, done, box = self._spawn_queue.get()
            try:
                box["proc"] = factory()
            except BaseException as exc:  # noqa: BLE001 - relayed to caller
                box["error"] = exc
            finally:
                done.set()

    def _popen_on_spawn_thread(
        self, factory: Callable[[], subprocess.Popen[str]]
    ) -> subprocess.Popen[str]:
        done = threading.Event()
        box: dict[str, object] = {}
        self._spawn_queue.put((factory, done, box))
        done.wait()
        error = box.get("error")
        if error is not None:
            raise error  # type: ignore[misc]
        return box["proc"]  # type: ignore[return-value]

    def _reaper_loop(self) -> None:
        while not self._stop.wait(5.0):
            try:
                self._reap_cul_children()
                self._reap_process_leaders()
            except Exception:  # noqa: BLE001 - reaper must not die
                pass

    def serve_forever(self) -> None:
        if self._listener is None:
            raise BridgeConfigError("broker is not started")
        threading.Thread(target=self._reaper_loop, name="broker-reaper", daemon=True).start()
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._conn_cond:
                admitted = self._live_connections < self._max_connections + self._connection_reserve
                priority_only = self._ordinary_connections >= self._max_connections
                if admitted:
                    self._live_connections += 1
                    if not priority_only:
                        self._ordinary_connections += 1
            if not admitted:
                # Admission bound (slice 74): refuse before any
                # protocol bytes; live connections (the worker's
                # one multiplexed connection above all) are never
                # evicted to make room.
                conn.close()
                continue
            try:
                threading.Thread(
                    target=self._handle_connection_admitted,
                    args=(conn, priority_only),
                    daemon=True,
                ).start()
            except RuntimeError:
                # Thread creation failed (resource exhaustion): close
                # the accepted connection instead of leaking it, and
                # keep accepting — one failed start must not kill the
                # broker's only accept loop.
                with self._conn_cond:
                    self._live_connections -= 1
                    if not priority_only:
                        self._ordinary_connections -= 1
                conn.close()
                continue

    def _handle_connection_admitted(self, conn: socket.socket, priority_only: bool) -> None:
        # The holder tracks the connection's current class even if
        # the handler raises after promotion, so the ordinary slot
        # is never leaked by an escaping exception.
        class_holder = [priority_only]
        try:
            self._handle_connection(conn, priority_only=priority_only, _class_holder=class_holder)
        finally:
            with self._conn_cond:
                self._live_connections -= 1
                if not class_holder[0]:
                    self._ordinary_connections -= 1

    def shutdown(self) -> None:
        self._stop.set()
        # Kill every live child: a broker shutdown must not orphan a
        # CUL that keeps sending desktop input or a process tree.
        for entry in self._handles.live_handles():
            try:
                self._stop_handle(str(entry["handle_id"]), cast(int, entry["generation"]))
            except BrokerError:
                pass
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        identity = self._socket_identity
        self._socket_identity = None
        if identity is not None:
            socket_path = broker_socket_path(self._socket_dir)
            try:
                current = socket_path.lstat()
            except FileNotFoundError:
                current = None
            if current is not None and (current.st_dev, current.st_ino) == identity:
                socket_path.unlink(missing_ok=True)
        lock_file = self._lock_file
        self._lock_file = None
        if lock_file is not None:
            lock_file.close()

    # -- connection handling -------------------------------------------

    def _handle_connection(
        self,
        conn: socket.socket,
        *,
        priority_only: bool = False,
        _class_holder: list[bool] | None = None,
    ) -> bool:
        with self._conn_cond:
            self._next_conn_id += 1
            conn_id = self._next_conn_id
            self._connections[conn_id] = _ConnectionState()
        reader = None
        try:
            cred = read_peer_cred(conn)
            if cred.uid != os.getuid():
                return priority_only
            reader = conn.makefile("rb")
            write_lock = threading.Lock()

            def respond(payload: dict[str, object]) -> None:
                data = (json.dumps(payload) + "\n").encode("utf-8")
                with write_lock:
                    try:
                        conn.sendall(data)
                    except (OSError, ValueError):
                        # Peer already gone: the answer has nowhere
                        # to go; an unhandled BrokenPipe in the
                        # request thread proves nothing and only
                        # spams stderr (slice 74 sweep).
                        pass

            while not self._stop.is_set():
                line = reader.readline(MAX_BROKER_FRAME_BYTES + 1)
                if not line or len(line) > MAX_BROKER_FRAME_BYTES:
                    return priority_only
                # Each request runs on its own thread: a long CUL
                # stdio relay must not block a STOP for the same run
                # (K-12: STOP is never queued behind a control call).
                # Admission (slice 74) bounds those threads: count
                # before starting (the reconciliation barrier must
                # see accepted-but-unregistered spawns), refuse
                # excess typed without closing the connection, and
                # keep a priority reserve for STOP-class frames.
                request_id, priority = _frame_admission(line)
                with self._conn_cond:
                    # Promotion (Codex P2 on slice 74): a reserve
                    # connection admitted under saturation becomes
                    # ordinary once a slot frees -- the worker's one
                    # multiplexed connection must not refuse ordinary
                    # frames for its whole life after reconciliation.
                    if priority_only and self._ordinary_connections < self._max_connections:
                        self._ordinary_connections += 1
                        priority_only = False
                        if _class_holder is not None:
                            _class_holder[0] = False
                    total_inflight = sum(s.inflight for s in self._connections.values())
                    limit = self._max_inflight
                    if not priority:
                        limit -= self._inflight_reserve
                    admitted = total_inflight < limit and (priority or not priority_only)
                    if admitted:
                        state = self._connections[conn_id]
                        state.inflight += 1
                if not admitted:
                    refusal = BrokerError(
                        "broker_capacity_exceeded",
                        "broker request capacity exceeded; retry later",
                    )
                    respond(
                        {
                            "version": BROKER_PROTOCOL_VERSION,
                            "request_id": request_id,
                            "ok": False,
                            "error": {"code": refusal.code, "message": str(refusal)},
                        }
                    )
                    continue
                try:
                    threading.Thread(
                        target=self._serve_frame,
                        args=(conn_id, line, respond),
                        daemon=True,
                    ).start()
                except RuntimeError:
                    # The decrement lives in the thread that never
                    # started: roll the reservation back under the
                    # same lock or the reconciliation barrier answers
                    # live_handles_busy until the broker restarts
                    # (DOT P2). This connection closes; later workers
                    # reconcile normally.
                    with self._conn_cond:
                        self._connections[conn_id].inflight -= 1
                        self._conn_cond.notify_all()
                    return priority_only
        except (OSError, ValueError):
            pass
        finally:
            with self._conn_cond:
                state = self._connections[conn_id]
                state.closed = True
                # Retention bound (slice 73): a closed connection
                # with no accepted request threads left can no
                # longer block the reconciliation barrier (it is
                # exactly the settled state the barrier waits
                # for), so its state is dropped instead of being
                # retained -- and scanned by every barrier --
                # for the broker's whole life. If request threads
                # are still in flight, the last one drops it in
                # _serve_frame.
                if state.inflight <= 0:
                    del self._connections[conn_id]
                self._conn_cond.notify_all()
            if reader is not None:
                try:
                    reader.close()
                except OSError:
                    pass
            try:
                conn.close()
            except OSError:
                pass
        return priority_only

    def _serve_frame(self, conn_id: int, line: bytes, respond: Any) -> None:
        try:
            self._serve_frame_inner(conn_id, line, respond)
        finally:
            with self._conn_cond:
                state = self._connections[conn_id]
                state.inflight -= 1
                if state.closed and state.inflight <= 0:
                    del self._connections[conn_id]
                self._conn_cond.notify_all()

    def _serve_frame_inner(self, conn_id: int, line: bytes, respond: Any) -> None:
        request_id: object = None
        try:
            payload = json.loads(line)
            if isinstance(payload, dict):
                request_id = payload.get("request_id")
            request = validate_broker_request(
                payload,
                unit_namespace=self._namespace,
                pinned_cul_sha256=(self._desktop_config.sha256 if self._desktop_config else None),
                known_profile_ids=self._profiles.keys(),
            )
            result = self.dispatch(request, conn_id=conn_id)
            respond(
                {
                    "version": BROKER_PROTOCOL_VERSION,
                    "request_id": request.request_id,
                    "ok": True,
                    "result": result,
                }
            )
        except BrokerError as exc:
            respond(
                {
                    "version": BROKER_PROTOCOL_VERSION,
                    "request_id": request_id if isinstance(request_id, str) else "",
                    "ok": False,
                    "error": {"code": exc.code, "message": str(exc)},
                }
            )
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            respond(
                {
                    "version": BROKER_PROTOCOL_VERSION,
                    "request_id": "",
                    "ok": False,
                    "error": {"code": "malformed_request", "message": str(exc)},
                }
            )
        except Exception as exc:  # typed, never a dropped connection
            respond(
                {
                    "version": BROKER_PROTOCOL_VERSION,
                    "request_id": request_id if isinstance(request_id, str) else "",
                    "ok": False,
                    "error": {"code": "broker_internal", "message": f"{type(exc).__name__}: {exc}"},
                }
            )

    # -- dispatch --------------------------------------------------------

    def _wait_reconcile_barrier(self, conn_id: int | None) -> None:
        """Wait out previous connections before a live_handles snapshot.

        Every other connection must be closed and its accepted
        request threads settled: a spawn accepted from the previous
        worker registers its handle before the snapshot, so
        reconciliation terminates it instead of admitting new work
        beside an unaccounted target. Bounded and fail-closed: a
        previous connection that never settles is a typed refusal,
        not an empty snapshot.
        """
        deadline = time.monotonic() + 55.0
        with self._conn_cond:
            while True:
                pending = [
                    state
                    for other_id, state in self._connections.items()
                    if other_id != conn_id and (not state.closed or state.inflight > 0)
                ]
                if not pending:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BrokerError(
                        "live_handles_busy",
                        "previous broker connection has not settled; "
                        "reconciliation cannot snapshot live handles yet",
                    )
                self._conn_cond.wait(timeout=remaining)

    def dispatch(self, request: BrokerRequest, *, conn_id: int | None = None) -> dict[str, object]:
        capability = request.capability
        params = request.params
        if capability is BrokerCapability.HELLO:
            return {
                "protocol_version": BROKER_PROTOCOL_VERSION,
                "pid": os.getpid(),
                "namespace": self._namespace,
                "capabilities": [c.value for c in BrokerCapability],
                "config_digest": self.config_digest(),
            }
        if capability is BrokerCapability.LIVE_HANDLES:
            self._wait_reconcile_barrier(conn_id)
            # Requests still in flight on the caller's own connection
            # (the barrier only settles OTHER connections): a spawn
            # frame accepted before this snapshot may not have
            # registered its handle yet, so an empty snapshot beside
            # inflight > 0 is not proof of absence. Read the count
            # BEFORE the snapshot: a spawn that registers and settles
            # between the reads is then either in the snapshot or
            # still counted, never neither. The count excludes this
            # live_handles request itself.
            with self._conn_cond:
                inflight = max(
                    0,
                    sum(state.inflight for state in self._connections.values())
                    - (1 if conn_id is not None else 0),
                )
            self._reap_process_leaders()
            self._reap_cul_children()
            return {
                "handles": list(self._handles.live_handles()),
                "inflight": inflight,
            }
        if capability is BrokerCapability.CUL_SPAWN:
            return self._cul_spawn(params)
        if capability is BrokerCapability.CUL_STDIO:
            return self._cul_stdio(params)
        if capability is BrokerCapability.CUL_SPILL_READ:
            return self._cul_spill_read(params)
        if capability is BrokerCapability.GDBUS:
            return self._gdbus(params)
        if capability is BrokerCapability.PROCESS_SPAWN:
            return self._process_spawn(params)
        if capability is BrokerCapability.PROCESS_PROBE:
            probe = run_enforcement_probe(
                self._spawner,
                runtime_dir=self._broker_private_dir(),
                namespace=self._namespace,
            )
            return {
                "available": probe.available,
                "checks": probe.checks,
                "reason": probe.reason,
            }
        if capability is BrokerCapability.SYSTEMCTL:
            return self._systemctl(params)
        if capability is BrokerCapability.CGROUP_KILL:
            return self._cgroup_kill(params)
        if capability is BrokerCapability.HANDLE_STOP:
            return self._stop_handle(
                str(params["handle_id"]),
                cast(int, params["generation"]),
            )
        raise BrokerError("unknown_capability", f"unknown broker capability: {capability}")

    # -- CUL -------------------------------------------------------------

    def _desktop(self) -> DesktopConfig:
        if self._desktop_config is None:
            raise BrokerError(
                "desktop_unavailable", "no desktop section is configured for the broker"
            )
        return self._desktop_config

    def _cul_spawn(self, params: Mapping[str, object]) -> dict[str, object]:
        self._reap_cul_children()
        config = self._desktop()
        for_read = params.get("for_read") is True
        try:
            env = (
                desktop_subprocess_env_for_read(config)
                if for_read
                else desktop_subprocess_env(config)
            )
        except DesktopError as exc:
            raise BrokerError(exc.code, str(exc)) from exc
        # Register first: the binding conflict check (a live CUL for
        # the same run) must refuse BEFORE a second process exists.
        handle = self._handles.register(
            HandleKind.CUL,
            principal_id=params.get("principal_id"),  # type: ignore[arg-type]
            run_id=params.get("run_id"),  # type: ignore[arg-type]
        )
        with self._children_lock:
            self._spawning.add(handle.handle_id)
        verified_fd: int | None = None
        try:
            verified_fd = self._open_verified_binary(config)
            proc = self._popen_on_spawn_thread(
                lambda: subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        _TRAMPOLINE_SRC,
                        str(config.binary),
                        "mcp",
                        str(verified_fd),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    start_new_session=True,
                    pass_fds=(verified_fd,),
                )
            )
        except Exception as exc:
            # Any failure after register() rolls the reservation
            # back (same discipline as _process_spawn): a rarer
            # exception type must not leave the handle in _spawning
            # with a live-looking registry entry and no child.
            with self._children_lock:
                self._spawning.discard(handle.handle_id)
            self._handles.note_exited(handle.handle_id)
            if isinstance(exc, BrokerError):
                raise
            raise BrokerError(
                "desktop_unavailable", f"could not spawn the CUL backend: {exc}"
            ) from exc
        finally:
            if verified_fd is not None:
                os.close(verified_fd)
        child = _CulChild(handle.handle_id, proc)
        with self._children_lock:
            self._cul_children[handle.handle_id] = child
            self._spawning.discard(handle.handle_id)
        current = self._handles.lookup(handle.handle_id)
        if current is not None and current.stop_requested:
            # STOP landed while the spawn was in flight: never launch
            # past it. Kill the just-started tree and confirm. An
            # unconfirmed kill is NOT an ordinary refusal (DOT P2 on
            # #507): the child stays registered and the typed code
            # makes the worker reconcile through live_handles and
            # retain the addressable handle instead of assuming
            # nothing started.
            if self._kill_cul_child(child):
                self._handles.confirm_stopped(handle.handle_id)
                with self._children_lock:
                    self._cul_children.pop(handle.handle_id, None)
                raise BrokerError(
                    "desktop_unavailable", "CUL spawn was stopped before it completed"
                )
            raise BrokerError(
                "desktop_stop_unconfirmed",
                "CUL spawn was stopped before it completed and the "
                "kill is unconfirmed; the handle stays live for STOP",
            )
        try:
            threading.Thread(
                target=self._read_cul_lines,
                args=(child,),
                daemon=True,
                name="broker-cul-reader",
            ).start()
            threading.Thread(
                target=self._drain_cul_stderr,
                args=(child,),
                daemon=True,
                name="broker-cul-stderr",
            ).start()
        except RuntimeError as exc:
            # The child is already published but has no reader/stderr
            # drain (its pipes would fill and wedge it): kill it and
            # unpublish, exactly like the stopped-before-launch path
            # above, instead of reporting a failed spawn beside a
            # live unmonitored CUL. An unconfirmed kill keeps the
            # child registered so STOP can retry it, and crosses the
            # seam typed (DOT P2 on #507) so the worker reconciles
            # and retains the handle instead of reading an ordinary
            # refusal over a possibly-live tree.
            if self._kill_cul_child(child):
                self._handles.confirm_stopped(handle.handle_id)
                with self._children_lock:
                    self._cul_children.pop(handle.handle_id, None)
                raise BrokerError(
                    "desktop_unavailable",
                    f"could not start CUL relay threads: {exc}",
                ) from exc
            raise BrokerError(
                "desktop_stop_unconfirmed",
                f"could not start CUL relay threads ({exc}) and the "
                "kill is unconfirmed; the handle stays live for STOP",
            ) from exc
        return {
            "handle_id": handle.handle_id,
            "generation": handle.generation,
            "sha256": config.sha256,
        }

    @staticmethod
    def _open_verified_binary(config: DesktopConfig) -> int:
        """Open + hash the pinned binary over one fd (fexecve target)."""
        try:
            fd, digest = _open_and_hash_pinned_binary(config.binary)
        except (OSError, BridgeConfigError) as exc:
            raise BrokerError(
                "desktop_unavailable",
                f"desktop backend binary is unreadable: {config.binary} ({exc})",
            ) from exc
        if digest != config.sha256:
            os.close(fd)
            raise BrokerError(
                "desktop_unavailable",
                "desktop backend binary SHA-256 mismatch against the pin",
            )
        return fd

    def _read_cul_lines(self, child: _CulChild) -> None:
        stream = child.proc.stdout
        try:
            if stream is not None:
                while True:
                    line = stream.readline(_MAX_REPLY_LINE_CHARS + 1)
                    if not line:
                        break
                    if len(line) == _MAX_REPLY_LINE_CHARS + 1 and not line.endswith("\n"):
                        if self._kill_cul_child(child):
                            self._handles.confirm_stopped(child.handle_id)
                        return
                    with child.state_lock:
                        child.lines_bytes += len(line)
                        over = child.lines_bytes > _MAX_QUEUE_BYTES
                    if over:
                        if self._kill_cul_child(child):
                            self._handles.confirm_stopped(child.handle_id)
                        return
                    child.lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            child.lines.put(None)
            # EOF is transport loss, not tree death: a descendant may
            # survive the leader in its process group. Only a reaped
            # leader AND a dead group confirm settlement; otherwise
            # the handle stays live for STOP/reconciliation/shutdown.
            if child.proc.poll() is not None and not self._group_alive(child.proc.pid):
                self._handles.note_exited(child.handle_id)
                with self._children_lock:
                    self._cul_children.pop(child.handle_id, None)

    def _drain_cul_stderr(self, child: _CulChild) -> None:
        stream = child.proc.stderr
        try:
            if stream is not None:
                while True:
                    line = stream.readline(_STDERR_LINE_CHARS + 1)
                    if not line:
                        break
                    if len(line) == _STDERR_LINE_CHARS + 1 and not line.endswith("\n"):
                        line = line[:_STDERR_LINE_CHARS] + "\n"
                        while True:
                            rest = stream.readline(_STDERR_LINE_CHARS + 1)
                            if not rest or rest.endswith("\n"):
                                break
                    with child.state_lock:
                        child.stderr_tail.append(line)
                        child.stderr_chars += len(line)
                        while (
                            child.stderr_chars > _STDERR_TAIL_CHARS and len(child.stderr_tail) > 1
                        ):
                            child.stderr_chars -= len(child.stderr_tail.pop(0))
        except (OSError, ValueError):
            pass

    def _cul_child_for(self, params: Mapping[str, object]) -> _CulChild:
        handle_id = str(params["handle_id"])
        generation = cast(int, params["generation"])
        handle = self._handles.lookup(handle_id)
        if handle is None or handle.kind is not HandleKind.CUL:
            raise BrokerError("unknown_handle", f"unknown broker handle: {handle_id!r:.64}")
        if generation != handle.generation:
            raise BrokerError(
                "stale_generation",
                "stdio names a stale generation; the current incarnation "
                "is not addressed by an old binding",
            )
        with self._children_lock:
            child = self._cul_children.get(handle_id)
        if child is None:
            raise BrokerError("cul_exited", "CUL subprocess is not running")
        return child

    def _cul_stdio(self, params: Mapping[str, object]) -> dict[str, object]:
        child = self._cul_child_for(params)
        payload = params["payload"]
        assert isinstance(payload, dict)
        with child.lock:
            proc = child.proc
            if proc.poll() is not None or proc.stdin is None:
                raise BrokerError(
                    "cul_exited",
                    f"CUL subprocess exited (rc={proc.returncode}); "
                    f"stderr: {child.stderr_text()[-500:]!r}",
                )
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise BrokerError(
                    "cul_exited", f"could not write to the CUL subprocess: {exc}"
                ) from exc
            if "id" not in payload:
                return {"frame": None, "ack": True}
            deadline = time.monotonic() + _CUL_REPLY_WAIT_S
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BrokerError("cul_timeout", "CUL subprocess did not reply in time")
                try:
                    line = child.lines.get(timeout=min(remaining, 0.5))
                except queue.Empty:
                    if proc.poll() is not None:
                        raise BrokerError(
                            "cul_exited",
                            f"CUL subprocess exited (rc={proc.returncode}); "
                            f"stderr: {child.stderr_text()[-500:]!r}",
                        ) from None
                    continue
                if line is not None:
                    with child.state_lock:
                        child.lines_bytes = max(0, child.lines_bytes - len(line))
                if line is None:
                    raise BrokerError(
                        "cul_exited",
                        f"CUL subprocess closed its stdout; stderr: {child.stderr_text()[-500:]!r}",
                    )
                try:
                    frame = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise BrokerError(
                        "cul_protocol", f"CUL subprocess sent a non-JSON line: {exc}"
                    ) from exc
                if not isinstance(frame, dict):
                    raise BrokerError("cul_protocol", "CUL subprocess sent a non-object response")
                if frame.get("id") != payload.get("id"):
                    continue  # server notification or stray message; skip
                self._record_announced_spill(child, frame)
                return {"frame": frame}

    @staticmethod
    def _trees_dir() -> Path | None:
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "")
        if not runtime_dir:
            return None
        return Path(os.path.realpath(os.path.join(runtime_dir, "computer-use-linux", "trees")))

    def _record_announced_spill(self, child: _CulChild, frame: dict[str, object]) -> None:
        """Record the spill basename CUL announced in this answer.

        The structured content is ``result.structuredContent`` or,
        as a fallback, the JSON text block (same shapes the worker's
        ``_structured`` accepts). Only a path DIRECTLY inside the
        CUL trees directory with a valid basename is recorded —
        anything else is ignored, never recorded, so the relay can
        only ever read back a file CUL itself named for this child.
        """
        result = frame.get("result")
        if not isinstance(result, dict):
            return
        structured = result.get("structuredContent")
        if not isinstance(structured, dict):
            structured = None
            content = result.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        try:
                            parsed = json.loads(str(block["text"]))
                        except ValueError:
                            continue
                        if isinstance(parsed, dict):
                            structured = parsed
                            break
        if not isinstance(structured, dict):
            return
        spill = structured.get("accessibility_tree_spill")
        if not isinstance(spill, dict):
            return
        path_raw = spill.get("path")
        if not isinstance(path_raw, str) or not path_raw:
            return
        trees_dir = self._trees_dir()
        if trees_dir is None:
            return
        resolved = Path(os.path.realpath(path_raw))
        if resolved.parent != trees_dir:
            return
        name = resolved.name
        if ".." in name or not SPILL_NAME_RE.match(name):
            return
        # Bind the record to the opened object's identity now; a
        # name that is already a symlink / non-regular / oversize at
        # announce time is never recorded.
        pinned = _read_pinned_spill(str(trees_dir), (name,), read_bytes=False)
        if pinned is None:
            return
        child.record_spill_name(name, pinned[1])

    def _cul_spill_read(self, params: Mapping[str, object]) -> dict[str, object]:
        """Read back one recorded spill file for the confined worker.

        Generation-bound like stdio; the name must have been
        announced by this child's CUL (``spill_not_recorded``
        otherwise — a guessed or foreign name is never read). The
        file is re-validated at read time on the opened object
        (pinned trees fd, O_NOFOLLOW, recorded identity, size cap,
        JSON array) — never by re-resolving the path.
        """
        child = self._cul_child_for(params)
        name = str(params["spill_name"])
        identity = child.spill_identity(name)
        if identity is None:
            raise BrokerError(
                "spill_not_recorded",
                "spill_name was not announced by this CUL handle; "
                "the broker reads back only recorded spills",
            )
        trees_dir = self._trees_dir()
        if trees_dir is None:
            raise BrokerError("spill_unavailable", "XDG_RUNTIME_DIR is not set for the broker")
        # Pinned read (DOT P2): relative to the opened trees fd,
        # O_NOFOLLOW, fstat type/size/identity on the opened object,
        # bytes capped while reading. A swapped symlink or a
        # replaced file is spill_unavailable — honest truncated in
        # the worker — never the substituted content.
        pinned = _read_pinned_spill(str(trees_dir), (name,), expected_identity=identity)
        if pinned is None:
            raise BrokerError(
                "spill_unavailable",
                "spill file is no longer the recorded object or exceeds the size cap",
            )
        try:
            data = json.loads(pinned[0].decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise BrokerError("spill_unavailable", f"spill file cannot be read: {exc}") from exc
        if not isinstance(data, list):
            raise BrokerError("spill_unavailable", "spill file is not a JSON array")
        return {"nodes": data}

    def _kill_cul_child(self, child: _CulChild) -> bool:
        """SIGTERM the group, SIGKILL survivors; True iff confirmed dead.

        Same criterion as the worker-local kill: leader reaped AND
        no group member alive. Never raises.
        """
        proc = child.proc
        pgid = proc.pid
        with child.state_lock:
            already_signalled = child.kill_signalled
            child.kill_signalled = True
        if already_signalled:
            # Repeat STOP after an unconfirmed kill: re-probe only.
            # The numeric PGID may have been recycled by an unrelated
            # group; never signal it again (same discipline as the
            # worker-local _kill_tree).
            return proc.poll() is not None and not self._group_alive(pgid)
        try:
            if proc.poll() is None:
                self._signal_group(pgid, signal.SIGTERM)
                deadline = time.monotonic() + CUL_STOP_WAIT_S
                while proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
            if self._group_alive(pgid):
                self._signal_group(pgid, signal.SIGKILL)
            try:
                proc.wait(timeout=CUL_STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                pass
        except (subprocess.TimeoutExpired, OSError):
            pass
        deadline = time.monotonic() + _KILL_GROUP_SETTLE_S
        while self._group_alive(pgid) and time.monotonic() < deadline:
            time.sleep(0.02)
        return proc.poll() is not None and not self._group_alive(pgid)

    @staticmethod
    def _signal_group(pgid: int, sig: int) -> None:
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    @staticmethod
    def _group_alive(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True  # fail-closed: a check error is not absence
        return True

    # -- gdbus (enum only) -----------------------------------------------

    def _gdbus(self, params: Mapping[str, object]) -> dict[str, object]:
        config = self._desktop()
        command = GdbusCommand(str(params["command"]))
        if command is GdbusCommand.ATSPI_BUS_ADDRESS:
            return {"address": self._atspi_bus_address(config)}
        if command is GdbusCommand.ATSPI_ROLE:
            return {"role": self._atspi_role(config, str(params["object_ref"]))}
        if command is GdbusCommand.INDICATOR_ANNOUNCE:
            return {"announced": self._indicator_announce(config, str(params["tool"]))}
        return {"state": self._indicator_state(config)}

    def _indicator_announce(self, config: DesktopConfig, tool: str) -> bool:
        """Pre-dispatch pill announce (§9.3): agent from broker config
        + allowlisted tool (validated in broker.py), datagram to the
        upstream indicator helper in the session runtime dir. No
        text/keys/coords cross the seam. Failure is typed
        indicator_unavailable; the worker refuses before dispatch."""
        try:
            env = desktop_subprocess_env(config)
        except DesktopError as exc:
            raise BrokerError("indicator_unavailable", f"indicator announce failed: {exc}") from exc
        runtime_dir = env.get("XDG_RUNTIME_DIR", "")
        if not runtime_dir:
            raise BrokerError(
                "indicator_unavailable",
                "indicator announce failed: XDG_RUNTIME_DIR is not set",
            )
        try:
            send_indicator_announce(
                Path(runtime_dir),
                agent=config.client_name,
                tool=tool,
                # Fresh session: start the helper CUL would start on
                # its first action, before the announce (Codex #542
                # P1) — sibling of the pinned CUL binary, session env.
                helper_binary=config.binary.parent / INDICATOR_HELPER_BINARY_NAME,
                env=env,
            )
        except DesktopError as exc:
            raise BrokerError("indicator_unavailable", str(exc)) from exc
        return True

    def _run_gdbus(
        self, argv: list[str], *, env: dict[str, str]
    ) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_GDBUS_TIMEOUT_S,
                env=env,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return None

    def _atspi_bus_address(self, config: DesktopConfig) -> str | None:
        with self._a11y_lock:
            if (
                self._a11y_bus_address is not None
                and time.monotonic() - self._a11y_bus_address_at < 60.0
            ):
                return self._a11y_bus_address
        try:
            env = desktop_subprocess_env_for_read(config)
        except DesktopError:
            return None
        completed = self._run_gdbus(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                _ATSPI_BUS_SERVICE,
                "--object-path",
                _ATSPI_BUS_OBJECT_PATH,
                "--method",
                f"{_ATSPI_BUS_SERVICE}.GetAddress",
            ],
            env=env,
        )
        address: str | None = None
        if completed is not None and completed.returncode == 0:
            try:
                parsed = _parse_gdbus_string(completed.stdout)
            except DesktopError:
                parsed = None
            if parsed is not None and parsed.startswith("unix:"):
                address = parsed
        with self._a11y_lock:
            if address is not None:
                self._a11y_bus_address = address
                self._a11y_bus_address_at = time.monotonic()
            return self._a11y_bus_address

    def _atspi_role(self, config: DesktopConfig, object_ref: str) -> int | None:
        bus, _, rest = object_ref.partition("/")
        if not bus or not rest:
            return None
        address = self._atspi_bus_address(config)
        if address is None:
            return None
        try:
            env = desktop_subprocess_env_for_read(config)
        except DesktopError:
            return None
        completed = self._run_gdbus(
            [
                "gdbus",
                "call",
                "--address",
                address,
                "--dest",
                bus,
                "--object-path",
                "/" + rest,
                "--method",
                f"{_ATSPI_ACCESSIBLE_INTERFACE}.GetRole",
            ],
            env=env,
        )
        if completed is None or completed.returncode != 0:
            # The bus may have restarted under a new address: drop
            # the cache so the next lookup re-resolves instead of
            # pinning every future run to a dead bus.
            with self._a11y_lock:
                self._a11y_bus_address = None
                self._a11y_bus_address_at = 0.0
            return None
        match = re.search(r"\(uint32 (\d+),\)", completed.stdout)
        return int(match.group(1)) if match else None

    def _indicator_state(self, config: DesktopConfig) -> dict[str, object]:
        try:
            env = desktop_subprocess_env(config)
        except DesktopError as exc:
            raise BrokerError(
                "indicator_unavailable",
                f"GNOME Shell extension indicator is not reachable: {exc}",
            ) from exc
        completed = self._run_gdbus(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                _DBUS_SERVICE,
                "--object-path",
                _DBUS_OBJECT_PATH,
                "--method",
                f"{_DBUS_SERVICE}.GetIndicatorState",
            ],
            env=env,
        )
        if completed is None:
            raise BrokerError("indicator_unavailable", "gdbus is not available")
        if completed.returncode != 0:
            raise BrokerError(
                "indicator_unavailable",
                "GetIndicatorState failed: "
                f"{completed.stderr.strip()[:300] or completed.stdout.strip()[:300]}",
            )
        try:
            parsed = json.loads(_parse_gdbus_string(completed.stdout))
        except (DesktopError, json.JSONDecodeError) as exc:
            raise BrokerError(
                "indicator_unavailable", f"GetIndicatorState returned unparsable output: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise BrokerError(
                "indicator_unavailable", "GetIndicatorState returned a non-object result"
            )
        return parsed

    # -- process -----------------------------------------------------------

    def _process_spawn(self, params: Mapping[str, object]) -> dict[str, object]:
        self._reap_process_leaders()
        profile_id = str(params["profile_id"])
        profile = self._profiles.get(profile_id)
        if profile is None:
            raise BrokerError("unknown_profile", f"unknown process profile: {profile_id!r}")
        slot_values = params.get("slot_values", [])
        assert isinstance(slot_values, list)
        process_id = str(params["process_id"])
        timeout_s = cast(int, params["timeout_s"])
        if timeout_s > profile.timeout_s:
            raise BrokerError(
                "invalid_args", f"timeout_s exceeds the profile timeout {profile.timeout_s}"
            )
        unit_name = scope_unit_name(self._namespace, process_id)
        # Register first for the binding conflict check, like CUL: a
        # duplicate live binding refuses before any spec is written.
        handle = self._handles.register(
            HandleKind.PROCESS,
            principal_id=params.get("principal_id"),  # type: ignore[arg-type]
            run_id=params.get("run_id"),  # type: ignore[arg-type]
            unit_name=unit_name,
        )
        with self._children_lock:
            self._spawning.add(handle.handle_id)
        token = CancelToken(deadline=time.monotonic() + 30.0)
        run_base = self._socket_dir / "host-bridge-proc"
        try:
            spec_dir = self._broker_private_dir()
            args = self._process_service._validate_args(profile, slot_values, token)
            spec_path = prepare_process_spawn(
                self._process_service.fs_service,
                self._registry,
                profile,
                args,
                process_id=process_id,
                run_base=run_base,
                spec_dir=spec_dir,
                timeout_s=timeout_s,
                token=token,
            )
            _write_spec_run_dir_locator(spec_path, run_base / process_id)
            spawn_handle = self._spawner.spawn(
                spec_path, unit_name=unit_name, run_dir=run_base / process_id
            )
        except BrokerError:
            with self._children_lock:
                self._spawning.discard(handle.handle_id)
            self._handles.note_exited(handle.handle_id)
            raise
        except ProcessError as exc:
            with self._children_lock:
                self._spawning.discard(handle.handle_id)
            self._handles.note_exited(handle.handle_id)
            raise BrokerError(exc.code, str(exc)) from exc
        except Exception as exc:
            with self._children_lock:
                self._spawning.discard(handle.handle_id)
            self._handles.note_exited(handle.handle_id)
            raise BrokerError("spawn_failed", str(exc)) from exc
        with self._children_lock:
            self._process_handles[handle.handle_id] = spawn_handle
            self._spawning.discard(handle.handle_id)
        current = self._handles.lookup(handle.handle_id)
        if current is not None and current.stop_requested:
            if self._spawner.destroy_scope_checked(unit_name):
                self._handles.confirm_stopped(handle.handle_id)
                with self._children_lock:
                    self._process_handles.pop(handle.handle_id, None)
                raise BrokerError("spawn_failed", "process spawn was stopped before it completed")
            # Same class as the CUL paths above: an unconfirmed
            # destroy reported as ordinary spawn_failed would let
            # the worker finalize the record over a possibly-live
            # scope. Typed, the worker retains the addressable
            # record instead.
            raise BrokerError(
                "process_stop_unconfirmed",
                "process spawn was stopped before it completed and "
                "the scope destroy is unconfirmed; the handle stays "
                "live for STOP",
            )
        return {
            "handle_id": handle.handle_id,
            "generation": handle.generation,
            "unit_name": unit_name,
        }

    # -- systemctl / cgroup primitives --------------------------------------

    def _systemctl(self, params: Mapping[str, object]) -> dict[str, object]:
        operation = SystemctlOperation(str(params["operation"]))
        if operation is SystemctlOperation.LIST_BRIDGE_SCOPES:
            try:
                units = SystemdRunSpawner.list_bridge_scopes()
            except BridgeConfigError as exc:
                raise BrokerError("systemctl_failed", str(exc)) from exc
            prefix = unit_namespace_prefix(self._namespace)
            return {"units": [u for u in units if u.startswith(prefix)]}
        unit_name = str(params["unit_name"])
        # §5.2 generation binding: kill_scope of a live handle's unit
        # must name the current generation; a supplied binding on the
        # read-only show probes is validated too, so settlement is
        # never confirmed for a stale incarnation. Name-only stays
        # valid for orphan scopes (startup sweep) and show probes.
        self._handles.check_unit_binding(
            unit_name,
            params.get("handle_id"),
            params.get("generation"),
            require_for_live=operation is SystemctlOperation.KILL_SCOPE,
        )
        if operation is SystemctlOperation.SHOW_CONTROL_GROUP:
            cgroup = self._spawner._cgroup_of(unit_name)
            return {"control_group": str(cgroup) if cgroup is not None else None}
        if operation is SystemctlOperation.SHOW_LOAD_ACTIVE:
            load_state, active_state = self._unit_states(unit_name)
            return {"load_state": load_state, "active_state": active_state}
        # KILL_SCOPE
        sig = signal.SIGTERM if params.get("signal") == "SIGTERM" else signal.SIGKILL
        # SystemdRunSpawner.signal_tree no-ops without a popen (the
        # broker may not hold the systemd-run leader for a scope it
        # only knows by unit name), so call systemctl directly.
        try:
            subprocess.run(
                ["systemctl", "--user", "kill", f"--signal={sig.name}", unit_name],
                capture_output=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BrokerError("systemctl_failed", f"systemctl kill failed: {exc}") from exc
        return {"killed": True}

    @staticmethod
    def _unit_states(unit_name: str) -> tuple[str | None, str | None]:
        try:
            out = subprocess.run(
                [
                    "systemctl",
                    "--user",
                    "show",
                    unit_name,
                    "-p",
                    "LoadState,ActiveState",
                ],
                capture_output=True,
                timeout=5,
                text=True,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None, None
        fields = dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line)
        return fields.get("LoadState"), fields.get("ActiveState")

    def _cgroup_kill(self, params: Mapping[str, object]) -> dict[str, object]:
        unit_name = str(params["unit_name"])
        # Same generation binding as kill_scope (§5.2): cgroup.kill
        # by unit name alone must not kill a live handle's scope.
        self._handles.check_unit_binding(
            unit_name,
            params.get("handle_id"),
            params.get("generation"),
            require_for_live=True,
        )
        cgroup = self._spawner._cgroup_of(unit_name)
        if cgroup is not None:
            try:
                (cgroup / "cgroup.kill").write_text("1", encoding="utf-8")
                return {"killed": True, "via": "cgroup.kill"}
            except OSError:
                pass
        fallback: dict[str, object] = {
            "operation": "kill_scope",
            "unit_name": unit_name,
            "signal": "SIGKILL",
        }
        if "handle_id" in params:
            fallback["handle_id"] = params["handle_id"]
            fallback["generation"] = params["generation"]
        result = self._systemctl(fallback)
        result["via"] = "systemctl"
        return result

    def _reap_cul_children(self) -> None:
        """Settle CUL handles whose leader AND group are both dead.

        Reader EOF alone is not settlement (a descendant may outlive
        the leader); without this opportunistic reap such a handle
        would stay live forever after the descendant dies, leaking
        the binding. Called on live_handles and CUL spawn.
        """
        with self._children_lock:
            items = list(self._cul_children.items())
        for handle_id, child in items:
            if child.proc.poll() is not None and not self._group_alive(child.proc.pid):
                self._handles.note_exited(handle_id)
                with self._children_lock:
                    self._cul_children.pop(handle_id, None)

    def _reap_process_leaders(self) -> None:
        """Reap exited systemd-run leaders; mark finished handles.

        The broker owns the launcher Popen; without reaping, every
        finished process leaves a zombie for the broker's lifetime.
        A handle whose scope unit is gone is stopped (live_handles
        excludes it; STOP stays idempotent).
        """
        with self._children_lock:
            items = list(self._process_handles.items())
        for handle_id, spawn_handle in items:
            popen = spawn_handle.popen
            if popen is not None and popen.poll() is None:
                # Leader alive => scope active; skip the systemctl
                # subprocess/IPC for every live process on each reap.
                continue
            load_state, active_state = self._unit_states(spawn_handle.unit_name)
            if load_state == "not-found" or active_state == "inactive":
                if popen is not None and popen.poll() is None:
                    try:
                        popen.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
                self._handles.note_exited(handle_id)
                with self._children_lock:
                    self._process_handles.pop(handle_id, None)

    # -- STOP ----------------------------------------------------------------

    def _stop_handle(self, handle_id: str, generation: int) -> dict[str, object]:
        """Generation-bound idempotent STOP with confirmed settlement."""
        outcome = self._handles.stop(handle_id, generation)
        handle = self._handles.lookup(handle_id)
        assert handle is not None
        if handle.kind is HandleKind.CUL:
            with self._children_lock:
                child = self._cul_children.get(handle_id)
                spawning = handle_id in self._spawning
            if child is None:
                # Absence of a child proves death only when no spawn
                # is in flight for this handle.
                confirmed = not spawning
            else:
                confirmed = self._kill_cul_child(child)
                if confirmed:
                    with self._children_lock:
                        self._cul_children.pop(handle_id, None)
        else:
            unit_name = handle.unit_name
            with self._children_lock:
                spawning = handle_id in self._spawning
            if unit_name is None:
                confirmed = True
            elif spawning:
                # The scope may not exist yet; its absence now is not
                # settlement. The spawn thread destroys it on publish.
                confirmed = False
            else:
                confirmed = self._spawner.destroy_scope_checked(unit_name)
                if confirmed:
                    with self._children_lock:
                        spawn_handle = self._process_handles.pop(handle_id, None)
                    if spawn_handle is not None and spawn_handle.popen is not None:
                        try:
                            spawn_handle.popen.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
        if confirmed:
            # Settlement confirmed: only now does the handle leave
            # live_handles and free its binding. An unconfirmed stop
            # stays live for reconciliation and broker shutdown.
            self._handles.confirm_stopped(handle_id)
        return {
            "handle_id": outcome.handle_id,
            "generation": outcome.generation,
            "already_stopped": outcome.already_stopped,
            "confirmed": confirmed,
        }


def build_broker_server(registry: RootsRegistry, *, socket_dir: Path) -> BrokerServer:
    """Build the broker from the same owner config as the worker."""
    desktop_config = DesktopConfig.from_raw(
        registry.desktop_raw, home=registry.home, registry=registry
    )
    if desktop_config is not None:
        _check_binary(desktop_config)
    return BrokerServer(registry, socket_dir=socket_dir, desktop_config=desktop_config)


def main() -> int:
    """Entry point: ``python -m host_bridge.broker_server`` (user service)."""
    try:
        socket_path = resolve_socket_path()
        os.close(_qualify_socket_dir(socket_path.parent))
        registry = load_registry(env=os.environ, socket_dir=socket_path.parent)
        server = build_broker_server(registry, socket_dir=socket_path.parent)
        server.start()
    except BridgeConfigError as exc:
        print(f"host-bridge-broker: {exc}", file=sys.stderr)
        return 2
    stop = threading.Event()

    def _request_stop(signum: int, frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stop.wait()
    server.shutdown()
    thread.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
