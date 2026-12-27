"""Owner Host Bridge daemon (E03-T02, protocol validation E03-T03,
bounded host FS API E03-T04).

AF_UNIX stream daemon implementing the ADR-0013 trust model:
``bridge.ping`` / ``bridge.version`` / ``bridge.capabilities`` plus the
bounded ``host.fs.*`` capabilities (enforced daemon-side in
``host_bridge.fs``). Process capabilities are E03-T05.

Trust-model points enforced here (ADR-0013):
- AF_UNIX only, no TCP listener.
- Socket at ``$XDG_RUNTIME_DIR/slavikai/host-bridge.sock``; the directory
  is mode 0700 and the socket mode 0600, so a world-writable (or
  group-writable) socket is impossible by construction. The socket
  directory, the ownership lock file and the bound socket are
  qualified before serving (E03-T11): a symlinked socket directory
  or lock file, a non-regular lock file, or an entry owned by
  another UID is refused instead of followed, and modes are set
  through the qualified fd (or the bind umask), never by chmod on
  a path another process could have swapped.
- No persistent fallback: without ``XDG_RUNTIME_DIR`` the daemon refuses
  to start (fail-closed).
- Every connection is authenticated with ``SO_PEERCRED`` before any
  protocol bytes are processed; only the expected UID (the owner's UID,
  equal to the daemon's own UID) is accepted.
- Non-root: the daemon runs as the owner's UID under a systemd user
  service and never invokes sudo/pkexec/setuid helpers.
- Single instance: an flock(2) lock file in the socket directory,
  held for the daemon's whole lifetime, refuses a second daemon
  before it can touch the socket; only a provably stale socket
  file (connection refused) is replaced, and shutdown unlinks
  only the socket this instance created. The lock closes the
  bind->listen window a single inode check cannot (E03-T06).
- Protocol validation (E03-T03): every frame is checked against the
  versioned schema in ``host_bridge.protocol`` (frame limit, protocol
  version, request ID, unknown fields); dispatch runs under a
  per-request deadline (``request_timeout``). ``principal_id`` /
  ``run_id`` in a request are attribution data only and are never used
  for authorization (ADR-0013 §4).
"""

from __future__ import annotations

import fcntl
import os
import socket
import stat
import struct
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Final

from host_bridge.broker import (
    BrokerCapability,
    BrokerError,
    broker_config_digest,
    reconcile_live_handles,
    roots_digest,
)
from host_bridge.broker_client import (
    BrokerClient,
    BrokerRemoteError,
    BrokerUnavailable,
)
from host_bridge.confinement import ConfinementState, apply_worker_confinement
from host_bridge.desktop import DesktopError, HostDesktopService, build_desktop_service
from host_bridge.diag import HostDiagService
from host_bridge.effect import EFFECT_BUILD_FAILED, EFFECT_KINDS, EffectEmitter
from host_bridge.fs import CancelToken, FsError, HostFsService, _check_params
from host_bridge.process import HostProcessService, ProcessError, build_process_service
from host_bridge.protocol import (
    BRIDGE_VERSION,
    CAPABILITIES,
    CAPABILITY_CAPABILITIES,
    CAPABILITY_DESKTOP_HEALTH,
    CAPABILITY_PING,
    CAPABILITY_PROCESS_KILL,
    CAPABILITY_PROCESS_STOP,
    CAPABILITY_VERSION,
    DESKTOP_CAPABILITIES,
    DESKTOP_CONTROL_CAPABILITIES,
    DESKTOP_DIAG_CAPABILITIES,
    DESKTOP_OBSERVE_CAPABILITIES,
    DIAG_CAPABILITIES,
    FS_CAPABILITIES,
    MAX_FRAME_BYTES,
    PROCESS_CAPABILITIES,
    PROTOCOL_VERSION,
    BridgeProtocolError,
    BridgeRequest,
    FrameTooLargeError,
    MalformedRequestError,
    RequestTimeoutError,
    UnknownCapabilityError,
    capability_deadline,
    decode_request,
    encode_error,
    encode_success,
    read_frame,
)
from host_bridge.protocol import (
    BridgeConfigError as BridgeConfigError,
)

SOCKET_DIR_NAME: Final[str] = "slavikai"
SOCKET_FILE_NAME: Final[str] = "host-bridge.sock"
_DIR_MODE: Final[int] = 0o700
_SOCKET_MODE: Final[int] = 0o600
_ACCEPT_TIMEOUT_S: Final[float] = 0.2
_PROBE_TIMEOUT_S: Final[float] = 2.0

# Per-request deadline (E03-T03): dispatch must finish within this bound
# or the request fails with request_timeout and the connection closes.
DEFAULT_REQUEST_TIMEOUT_S: Final[float] = 5.0

# Admission bounds (slice 74): thread-per-connection and
# thread-per-dispatch were unbounded -- 150 idle connections held
# 150 handler threads, and dispatch workers abandoned at their
# deadline accumulated without limit. Live connections/requests are
# never evicted; excess is refused (connection closed before any
# protocol bytes, dispatch answered typed bridge_capacity_exceeded
# on a connection that stays usable). A priority reserve inside the
# dispatch cap keeps process kill/STOP and liveness answerable while
# ordinary work saturates the rest (K-12: STOP is never queued
# behind, or refused because of, ordinary control work).
MAX_CONCURRENT_CONNECTIONS: Final[int] = 64
MAX_DISPATCH_WORKERS: Final[int] = 128
_PRIORITY_CAPABILITIES: Final[frozenset[str]] = frozenset(
    {
        CAPABILITY_PING,
        CAPABILITY_VERSION,
        CAPABILITY_CAPABILITIES,
        CAPABILITY_PROCESS_KILL,
        CAPABILITY_PROCESS_STOP,
    }
)


@dataclass(frozen=True)
class PeerCred:
    pid: int
    uid: int
    gid: int


def resolve_socket_path(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the bridge socket path from XDG_RUNTIME_DIR (ADR-0013 §1)."""
    source = os.environ if env is None else env
    raw = source.get("XDG_RUNTIME_DIR", "").strip()
    if not raw:
        raise BridgeConfigError(
            "XDG_RUNTIME_DIR is not set; the host bridge has no persistent "
            "fallback and refuses to start"
        )
    runtime_dir = Path(raw)
    if not runtime_dir.is_absolute():
        raise BridgeConfigError(f"XDG_RUNTIME_DIR must be absolute: {raw!r}")
    if not runtime_dir.is_dir():
        raise BridgeConfigError(f"XDG_RUNTIME_DIR does not exist: {raw!r}")
    return runtime_dir / SOCKET_DIR_NAME / SOCKET_FILE_NAME


def _socket_has_live_listener(socket_path: Path) -> bool:
    """Return True when a live listener accepts connections at socket_path.

    A stale socket file (bound once, listener gone) refuses the
    connection. Any other probe outcome means staleness cannot be
    proven, so startup fails closed instead of stealing the path.
    """
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(_PROBE_TIMEOUT_S)
    try:
        probe.connect(str(socket_path))
    except (ConnectionRefusedError, FileNotFoundError):
        return False
    except OSError as exc:
        raise BridgeConfigError(
            f"cannot verify existing socket {socket_path} is stale: {exc}"
        ) from exc
    finally:
        probe.close()
    return True


def read_peer_cred(conn: socket.socket) -> PeerCred:
    """Read SO_PEERCRED (pid, uid, gid) for a connected AF_UNIX socket."""
    if not hasattr(socket, "SO_PEERCRED"):
        raise BridgeConfigError("SO_PEERCRED is unavailable on this platform")
    raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("III"))
    values = struct.unpack("III", raw)
    return PeerCred(pid=int(values[0]), uid=int(values[1]), gid=int(values[2]))


def _qualify_socket_dir(parent: Path) -> int:
    """Create (if missing) and qualify the socket directory; return its fd.

    The directory is opened ``O_DIRECTORY | O_NOFOLLOW`` and qualified
    by ``fstat`` (a real directory owned by the daemon UID), and its
    mode is tightened to 0700 through that fd. A pre-planted symlink
    is refused instead of followed: following it would chmod the
    symlink target to 0700 and serve the socket (and the lock, and
    the run dirs) from a directory the daemon never qualified — the
    same discipline ``core.browser_lease`` applies to lease files.
    The caller closes the fd once the lock file is open relative
    to it.
    """
    try:
        parent.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
    except OSError as exc:
        raise BridgeConfigError(f"cannot create socket directory {parent}: {exc}") from exc
    try:
        dir_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise BridgeConfigError(
            f"socket directory is unqualified (symlink or not a directory): {parent}: {exc}"
        ) from exc
    try:
        info = os.fstat(dir_fd)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise BridgeConfigError(
                f"socket directory {parent} is not a directory owned by the daemon UID"
            )
        os.fchmod(dir_fd, _DIR_MODE)
    except BridgeConfigError:
        os.close(dir_fd)
        raise
    except OSError as exc:
        os.close(dir_fd)
        raise BridgeConfigError(f"cannot qualify socket directory {parent}: {exc}") from exc
    return dir_fd


def _open_lock_file(dir_fd: int, lock_path: Path) -> IO[Any]:
    """Open and qualify the ownership lock file relative to the socket dir.

    ``O_NOFOLLOW | O_NONBLOCK`` relative to the qualified directory
    fd: a symlinked lock file is refused instead of flocking (and
    mode-tightening) its target, and a FIFO opens without blocking
    so ``fstat`` can refuse it. The file must be regular and owned
    by the daemon UID; its mode is tightened to 0600 through the
    fd. The caller takes the flock on the returned file.
    """
    try:
        lock_fd = os.open(
            lock_path.name,
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            0o600,
            dir_fd=dir_fd,
        )
    except OSError as exc:
        raise BridgeConfigError(f"cannot open daemon lock file {lock_path}: {exc}") from exc
    try:
        info = os.fstat(lock_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise BridgeConfigError(
                f"daemon lock file {lock_path} is not a regular file owned by the daemon UID"
            )
        os.fchmod(lock_fd, _SOCKET_MODE)
    except BridgeConfigError:
        os.close(lock_fd)
        raise
    except OSError as exc:
        os.close(lock_fd)
        raise BridgeConfigError(f"cannot qualify daemon lock file {lock_path}: {exc}") from exc
    return os.fdopen(lock_fd, "w")


class HostBridgeDaemon:
    """AF_UNIX daemon serving bridge.* lifecycle + host.fs.* capabilities."""

    def __init__(
        self,
        socket_path: Path,
        *,
        expected_uid: int | None = None,
        peer_cred_fn: Callable[[socket.socket], PeerCred] | None = None,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        dispatch_fn: Callable[[BridgeRequest], dict[str, object]] | None = None,
        fs_service: HostFsService | None = None,
        process_service: HostProcessService | None = None,
        diag_service: HostDiagService | None = None,
        desktop_service: HostDesktopService | None = None,
        capability_deadlines: Mapping[str, float] | None = None,
        max_connections: int = MAX_CONCURRENT_CONNECTIONS,
        max_dispatch_workers: int = MAX_DISPATCH_WORKERS,
        worker_confinement: bool = False,
        confinement_apply_fn: Callable[..., ConfinementState] | None = None,
        broker_client: BrokerClient | None = None,
    ) -> None:
        self._socket_path = socket_path
        # Qualify the socket directory before building any service
        # that creates state inside it (E03-T11): the default
        # process service mkdirs host-bridge-proc under it in its
        # constructor, so a symlinked socket directory must be
        # refused here, not only in start(). start() re-qualifies
        # (the directory could have been swapped in between).
        os.close(_qualify_socket_dir(socket_path.parent))
        self._expected_uid = os.getuid() if expected_uid is None else expected_uid
        self._peer_cred_fn = read_peer_cred if peer_cred_fn is None else peer_cred_fn
        self._request_timeout_s = request_timeout_s
        self._custom_dispatch = dispatch_fn is not None
        self._dispatch_fn: Callable[[BridgeRequest], dict[str, object]] | None = dispatch_fn
        self._capability_deadlines = capability_deadlines
        # Effect emission (E03-T08): one emitter per daemon, shared
        # by the FS and process services so both stamp effects from
        # a single (boot_id, seq) sequence. Injected services are
        # re-bound to it below (their own default emitter is
        # replaced); the boot identity rotates in start().
        self._effect_emitter = EffectEmitter()
        self._fs_service = (
            fs_service
            if fs_service is not None
            else HostFsService.default(
                home=Path.home(),
                socket_dir=socket_path.parent,
                effect_emitter=self._effect_emitter,
            )
        )
        self._fs_service.bind_effect_emitter(self._effect_emitter)
        self._worker_confinement = worker_confinement
        self._confinement_apply_fn = (
            confinement_apply_fn if confinement_apply_fn is not None else apply_worker_confinement
        )
        self._confinement_state: ConfinementState | None = None
        self._process_service = (
            process_service
            if process_service is not None
            else build_process_service(
                self._fs_service.registry,
                self._fs_service,
                runtime_dir=socket_path.parent,
                effect_emitter=self._effect_emitter,
                # Confined worker: the reaper must start after
                # restrict or it stays outside the Landlock domain.
                autostart_reaper=not worker_confinement,
            )
        )
        self._process_service.bind_effect_emitter(self._effect_emitter)
        # Read-only diagnostics (E03-T07): built from the daemon's
        # own services by default; injectable for tests (same
        # pattern as fs_service / process_service).
        self._diag_service = (
            diag_service
            if diag_service is not None
            else HostDiagService(
                fs_service=self._fs_service,
                process_service=self._process_service,
                daemon_pid=os.getpid(),
            )
        )
        # Hybrid DesktopBackend (E03-T10): built from the
        # registry's desktop section by default; injectable
        # for tests (same pattern as fs/process/diag).
        # None when the config has no desktop section: the
        # desktop capabilities are hidden, not degraded.
        self._desktop_service = (
            desktop_service
            if desktop_service is not None
            else build_desktop_service(
                self._fs_service.registry,
                effect_emitter=self._effect_emitter,
            )
        )
        if self._desktop_service is not None:
            self._desktop_service.bind_effect_emitter(self._effect_emitter)
        self._broker_client = broker_client
        if (
            worker_confinement
            and broker_client is None
            and (self._process_service.has_profiles() or self._desktop_service is not None)
        ):
            # Split boundary (E03-T11 §9.1/§9.2): spawn surfaces
            # belong to the broker. Confined + configured spawn
            # without a broker is a typed startup refusal, never a
            # silently degraded desktop/process capability; with a
            # broker client wired, start() connects and reconciles
            # live_handles before restrict and spawn routes through
            # the broker.
            raise BridgeConfigError(
                "worker confinement is enabled but process profiles or a "
                "desktop section are configured; spawn surfaces require "
                "the broker (E03-T11 split, broker not enabled)"
            )
        self._listener: socket.socket | None = None
        self._socket_identity: tuple[int, int] | None = None
        # Exclusive-ownership lock file (E03-T06): held from start()
        # until shutdown(); never unlinked (see start()).
        self._lock_file: IO[Any] | None = None
        self._stop = threading.Event()
        if max_connections < 1 or max_dispatch_workers < 2:
            raise BridgeConfigError(
                "admission caps must allow at least one connection and "
                "two dispatch workers (ordinary + priority reserve)"
            )
        self._max_connections = max_connections
        self._max_dispatch_workers = max_dispatch_workers
        self._dispatch_reserve = max(1, min(16, max_dispatch_workers // 8))
        # Connections past the ordinary cap are admitted into a
        # bounded priority-only reserve: the client opens one
        # connection per call, so a connection-level refusal would
        # block STOP before its capability is ever read (Codex P1
        # on slice 74). Reserve connections serve only priority
        # capabilities; ordinary requests on them are refused typed
        # and the connection closes, freeing the reserve slot.
        self._connection_reserve = max(1, min(16, max_connections // 4))
        self._admission_lock = threading.Lock()
        self._live_connections = 0
        self._ordinary_connections = 0
        self._live_dispatch_workers = 0

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    def start(self) -> None:
        """Create the socket directory/file with closed modes and listen.

        Startup order is the E03-T06 fail-closed sequence (schema
        §5.3): bind -> identity re-check -> orphan sweep -> probe ->
        serve. Exclusive ownership of the namespace is held for the
        daemon's whole lifetime by an flock(2) lock file, taken
        BEFORE any socket probing: the bind->listen window is closed
        because a second daemon fails at the lock step before it can
        touch the socket, and a single inode check never has to
        carry ownership through the sweep.
        """
        # Diagnostics start time (E03-T07): service_status reports
        # when this instance started serving.
        self._diag_service.note_started()
        # Effect boot identity (E03-T08): a (re)start rotates the
        # boot_id and resets the effect sequence, so a restarted
        # daemon never re-uses a (boot_id, seq) pair.
        self._effect_emitter.note_started()
        parent = self._socket_path.parent
        # Qualify the socket directory before anything is created
        # in it (E03-T11): O_NOFOLLOW + fstat owner check + fchmod
        # through the fd — a pre-planted symlink is refused, never
        # followed and chmodded at its target.
        dir_fd = _qualify_socket_dir(parent)
        # Exclusive ownership (E03-T06, approval condition 1):
        # flock on a lock file in the same directory as the socket,
        # held until shutdown. LOCK_NB fails immediately when
        # another daemon holds it — before any socket probe, so a
        # second daemon can never mistake the first's live socket
        # for stale and unlink it, and the sweep below runs under
        # ownership that lasts the whole sweep. The lock file is
        # never unlinked: unlinking races with a concurrent opener,
        # and a stale file is harmless — flock is released when
        # its holder dies, so the next daemon re-locks the same
        # inode.
        lock_path = parent / "host-bridge.lock"
        try:
            lock_file = _open_lock_file(dir_fd, lock_path)
        finally:
            os.close(dir_fd)
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            lock_file.close()
            raise BridgeConfigError(
                f"host bridge daemon already running: {self._socket_path} ({exc})"
            ) from exc
        self._lock_file = lock_file
        listener: socket.socket | None = None
        try:
            if self._socket_path.exists() or self._socket_path.is_symlink():
                existing = self._socket_path.lstat()
                if not stat.S_ISSOCK(existing.st_mode):
                    raise BridgeConfigError(
                        f"refusing to replace non-socket file: {self._socket_path}"
                    )
                if existing.st_uid != os.getuid():
                    raise BridgeConfigError(
                        f"refusing to replace socket owned by another UID: {self._socket_path}"
                    )
                if _socket_has_live_listener(self._socket_path):
                    raise BridgeConfigError(
                        f"host bridge daemon already running: {self._socket_path}"
                    )
                self._socket_path.unlink(missing_ok=True)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            # Bind under umask 0177 so the socket file is created
            # mode 0600 directly: no chmod by path afterwards, which
            # would follow a symlink swapped in between bind and
            # chmod and tighten the target instead of the socket.
            old_umask = os.umask(0o177)
            try:
                listener.bind(str(self._socket_path))
            finally:
                os.umask(old_umask)
            bound = self._socket_path.lstat()
            if (
                not stat.S_ISSOCK(bound.st_mode)
                or bound.st_uid != os.getuid()
                or stat.S_IMODE(bound.st_mode) != _SOCKET_MODE
            ):
                raise BridgeConfigError(
                    f"bound socket {self._socket_path} is unqualified "
                    f"(mode {oct(stat.S_IMODE(bound.st_mode))}, uid {bound.st_uid})"
                )
            self._socket_identity = (bound.st_dev, bound.st_ino)
            listener.listen(16)
            listener.settimeout(_ACCEPT_TIMEOUT_S)
            self._listener = listener
            # Identity re-check (E03-T06 §5.3): the socket at the
            # path must still be the one this daemon just bound —
            # if another process replaced it between bind and
            # listen, serving would hand out the wrong socket.
            current = self._socket_path.lstat()
            if (current.st_dev, current.st_ino) != self._socket_identity:
                raise BridgeConfigError(f"socket {self._socket_path} was replaced during startup")
            # Split boundary (§9.2): connect to the broker and
            # reconcile its live handles BEFORE restrict (seccomp
            # bans new connect afterwards) and before any new
            # desktop/process work is admitted. A fresh worker knows
            # no bindings (registries are in-memory), so every live
            # handle from a previous worker incarnation is
            # terminated confirmedly here — a second CUL beside the
            # old one can never be created, and STOP addressability
            # is restored by termination, not by adoption of unknown
            # state. Any failure refuses startup (fail-closed).
            if self._broker_client is not None:
                self._connect_broker_and_reconcile()
            # Orphan sweep (E03-T06): kill scopes and run dirs left
            # by a dead daemon. Any failure is fatal — serving with
            # an unknown tree alive would violate ownership. In
            # split mode the sweep itself routes through the broker.
            self._process_service.reap_orphans()
            # Worker confinement (E03-T11 split §9.1): restrict after
            # lock/bind/orphan sweep (all of which need unconfined
            # startup access: systemctl exec, socket bind) and before
            # probes/serve. Fail-closed: any confinement failure is a
            # BridgeConfigError and the daemon does not serve. The
            # reaper starts only now, inheriting the domain.
            if self._worker_confinement:
                self._confinement_state = self._confinement_apply_fn(
                    self._fs_service.registry,
                    socket_dir=parent,
                )
            # The broker reader thread starts only now: the
            # confinement thread audit requires one live thread at
            # restrict time, and the reader inherits the domain.
            if self._broker_client is not None:
                self._broker_client.start_reader()
            self._process_service.start_reaper()
        except BaseException:
            if listener is not None:
                listener.close()
            self._listener = None
            self._socket_identity = None
            self._lock_file.close()
            self._lock_file = None
            raise
        # Eager enforcement probe (E03-T05): when profiles exist, verify
        # the whole enforcement stack through the real spawner now, in
        # this daemon's context. A probe failure does not stop the
        # daemon — it hides the process capabilities (fail-closed) and
        # any direct run answers process_unavailable.
        if self._process_service.has_profiles():
            try:
                self._process_service.probe()
            except BaseException:
                pass
        # Eager desktop health check (E03-T10): when the desktop
        # section exists, verify the CUL doctor check now, in
        # this daemon's context. A failure does not stop the
        # daemon — it hides the desktop capabilities
        # (fail-closed) and any direct desktop call answers
        # desktop_unavailable.
        if self._desktop_service is not None:
            try:
                self._desktop_service.probe()
            except BaseException:
                pass

    def _connect_broker_and_reconcile(self) -> None:
        """Connect + live_handles reconciliation (design §5.2).

        Runs synchronously on the main thread before restrict. The
        restore/terminate plan is ``reconcile_live_handles`` with the
        bindings this worker knows — none at fresh start, so live
        handles of a previous incarnation are terminated and each
        termination must be confirmed by the broker before serving.
        """
        assert self._broker_client is not None
        try:
            hello = self._broker_client.connect()
            desktop_config = (
                self._desktop_service.config if self._desktop_service is not None else None
            )
            registry = self._fs_service.registry
            expected_digest = broker_config_digest(
                self._process_service.profiles_digest(),
                desktop_binary=(str(desktop_config.binary) if desktop_config is not None else None),
                desktop_sha256=(desktop_config.sha256 if desktop_config is not None else None),
                roots_digest_hex=roots_digest(
                    ((root.id, str(root.path), root.mode) for root in registry.roots),
                    (str(path) for path in registry.write_excluded),
                ),
            )
            if hello.get("config_digest") != expected_digest:
                raise BridgeConfigError(
                    "broker config digest does not match the worker config; "
                    "restart the broker so both sides load the same "
                    "profile/desktop/root definitions"
                )
            # The broker waits out the previous connection's
            # accepted spawns before snapshotting (§5.2 barrier);
            # allow that bounded wait to complete.
            result = self._broker_client.request(BrokerCapability.LIVE_HANDLES, {}, timeout_s=60.0)
            handles = result.get("handles")
            if not isinstance(handles, list):
                raise BridgeConfigError("broker live_handles answer is malformed")
            actions = reconcile_live_handles(handles, known_bindings=())
            for action in actions:
                if action.action != "terminate":
                    continue
                stopped = self._broker_client.request(
                    BrokerCapability.HANDLE_STOP,
                    {"handle_id": action.handle_id, "generation": action.generation},
                    timeout_s=30.0,
                )
                if stopped.get("confirmed") is not True:
                    raise BridgeConfigError(
                        "broker live handle could not be confirmed terminated "
                        f"at worker startup ({action.reason})"
                    )
        except BridgeConfigError:
            raise
        except (BrokerUnavailable, BrokerRemoteError, BrokerError) as exc:
            raise BridgeConfigError(
                f"broker is required for spawn surfaces but unavailable: {exc}"
            ) from exc

    def serve_forever(self) -> None:
        if self._listener is None:
            raise BridgeConfigError("daemon is not started")
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._admission_lock:
                admitted = self._live_connections < self._max_connections + self._connection_reserve
                priority_only = self._ordinary_connections >= self._max_connections
                if admitted:
                    self._live_connections += 1
                    if not priority_only:
                        self._ordinary_connections += 1
            if not admitted:
                # Admission bound (slice 74): refuse before any
                # protocol bytes, the same deterministic close as
                # the wrong-UID refusal; live connections are never
                # evicted to make room.
                conn.close()
                continue
            try:
                threading.Thread(
                    target=self._handle_admitted,
                    args=(conn, priority_only),
                    daemon=True,
                ).start()
            except RuntimeError:
                # Same class as the broker accept loop: close the
                # accepted connection instead of leaking it, and keep
                # accepting — one failed thread start must not kill
                # the daemon's only accept loop.
                with self._admission_lock:
                    self._live_connections -= 1
                    if not priority_only:
                        self._ordinary_connections -= 1
                conn.close()
                continue

    def _handle_admitted(self, conn: socket.socket, priority_only: bool) -> None:
        # The holder tracks the connection's current class even if
        # the handler raises after promotion, so the ordinary slot
        # is never leaked by an escaping exception.
        class_holder = [priority_only]
        try:
            self._handle(conn, priority_only=priority_only, _class_holder=class_holder)
        finally:
            # One-shot clients observe EOF as connection settlement. Close
            # and release the slot under the same admission lock: accept
            # cannot observe an already closed socket as still admitted.
            # The reader is already closed and no new frame can dispatch.
            with self._admission_lock:
                try:
                    conn.close()
                finally:
                    self._live_connections -= 1
                    if not class_holder[0]:
                        self._ordinary_connections -= 1

    def _try_promote_connection(self, priority_only: bool) -> bool:
        """Promote a reserve connection once an ordinary slot frees.

        A connection admitted priority-only under saturation must
        not stay priority-only for its whole life after the load
        drops (Codex P2 on slice 74: the worker's one multiplexed
        broker connection, and any held daemon connection). The
        ordinary cap is never exceeded: promotion claims a free
        ordinary slot under the admission lock.
        """
        if not priority_only:
            return False
        with self._admission_lock:
            if self._ordinary_connections < self._max_connections:
                self._ordinary_connections += 1
                return False
        return True

    def shutdown(self) -> None:
        self._stop.set()
        self._process_service.shutdown()
        # E03-T10: kill every live CUL subprocess, so a daemon shutdown
        # cannot orphan a process that keeps sending desktop input.
        if self._desktop_service is not None:
            self._desktop_service.shutdown()
        if self._broker_client is not None:
            self._broker_client.close()
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        identity = self._socket_identity
        self._socket_identity = None
        if identity is not None:
            try:
                current = self._socket_path.lstat()
            except FileNotFoundError:
                current = None
            # Unlink only the socket this instance created; if the path now
            # refers to another instance's socket, leave it in place.
            if current is not None and (current.st_dev, current.st_ino) == identity:
                self._socket_path.unlink(missing_ok=True)
        # Release the exclusive-ownership lock last (E03-T06): until
        # here the socket above was still ours, and a new daemon
        # starting in between must not be able to take the lock
        # while this instance's socket is still being unlinked.
        lock_file = self._lock_file
        self._lock_file = None
        if lock_file is not None:
            lock_file.close()

    @staticmethod
    def _close_gracefully(conn: socket.socket) -> None:
        """Close without RST: half-close, drain pending input, then close.

        Closing a socket with unread received data sends RST, which the
        peer sees as a reset instead of a clean EOF. Draining first makes
        the refusal deterministic and observable as EOF.
        """
        try:
            conn.shutdown(socket.SHUT_WR)
        except OSError:
            return
        conn.settimeout(0.5)
        try:
            while conn.recv(4096):
                pass
        except OSError:
            pass

    @staticmethod
    def _send(conn: socket.socket, payload: bytes) -> bool:
        """Send one response frame; False when the peer is gone."""
        try:
            conn.sendall(payload)
        except OSError:
            return False
        return True

    def _handle(
        self,
        conn: socket.socket,
        *,
        priority_only: bool = False,
        _class_holder: list[bool] | None = None,
    ) -> bool:
        # The admitted wrapper owns socket closure and slot accounting;
        # this reader must settle first, even on exceptions.
        with conn.makefile("rb") as reader:
            try:
                peer = self._peer_cred_fn(conn)
            except (BridgeConfigError, OSError):
                self._close_gracefully(conn)
                return priority_only
            if peer.uid != self._expected_uid:
                # deterministic refusal before any protocol bytes
                self._close_gracefully(conn)
                return priority_only
            conn.settimeout(self._request_timeout_s)
            while not self._stop.is_set():
                try:
                    frame = read_frame(reader)
                except FrameTooLargeError as exc:
                    self._send(conn, encode_error(exc))
                    return priority_only
                except (TimeoutError, OSError):
                    return priority_only
                if frame is None:
                    return priority_only
                # DOT [FINDING] 2026-12-04 21:48 (P2): decode runs in
                # its own try — the fallback below answers a
                # request-bound internal_error, so it may run ONLY
                # after a successful decode. Decode and dispatch used
                # to share one try, and the generic arm read
                # `request.request_id`: a non-BridgeProtocolError from
                # decode left `request` unbound on the first request
                # (UnboundLocalError inside the handler, no frame) or
                # stale on later ones (the previous request's id on
                # the wire). decode_request happens to raise only
                # BridgeProtocolError subclasses today (the C json
                # scanner parses 30000-deep nesting; BridgeRequest has
                # no __post_init__), but the fallback must not rely on
                # that assumption.
                try:
                    request = decode_request(frame)
                except MalformedRequestError as exc:
                    # peer does not speak the protocol: answer, then close
                    self._send(conn, encode_error(exc))
                    return priority_only
                except BridgeProtocolError as exc:
                    # semantic rejection (unknown capability/version/field,
                    # invalid request ID): framing is intact, stay usable
                    if not self._send(conn, encode_error(exc)):
                        return priority_only
                    continue
                except Exception:
                    # No current request exists to bind an answer to,
                    # so close without a frame — the same discipline as
                    # an unreadable frame. Answering internal_error
                    # with a null or stale request_id would make the
                    # client reject it as malformed_response (wave 17).
                    # The traceback stays on stderr: an unexpected
                    # error must stay visible, not silently converted.
                    traceback.print_exc()
                    return priority_only
                priority_only = self._try_promote_connection(priority_only)
                if _class_holder is not None:
                    _class_holder[0] = priority_only
                if _class_holder is not None:
                    _class_holder[0] = priority_only
                if priority_only and request.capability not in _PRIORITY_CAPABILITIES:
                    # Reserve connection (slice 74): ordinary work
                    # is refused typed and the connection closes so
                    # the reserve slot returns to STOP/liveness.
                    self._send(
                        conn,
                        encode_error(
                            BridgeProtocolError(
                                "bridge_capacity_exceeded",
                                "host bridge connection capacity exceeded; retry later",
                                request_id=request.request_id,
                            )
                        ),
                    )
                    return priority_only
                try:
                    result = self._dispatch_with_deadline(request)
                except RequestTimeoutError as exc:
                    # handler was abandoned; its state is unknown: close
                    self._send(conn, encode_error(exc))
                    return priority_only
                except BridgeProtocolError as exc:
                    # semantic rejection (unknown capability/version/field,
                    # invalid request ID): framing is intact, stay usable.
                    # MalformedRequestError cannot come from dispatch
                    # (only protocol.py raises it), so no arm is lost
                    # by the split.
                    if not self._send(conn, encode_error(exc)):
                        return priority_only
                    continue
                except Exception:
                    # Codex #213 wave 18, P2 4804371028 (hardening,
                    # TAKEN): an unexpected dispatch error used to kill
                    # the connection thread with NO response frame — and
                    # the close itself was delayed by the traceback <->
                    # outcome reference cycle (the makefile fd stays
                    # open until cyclic GC, and an idle daemon allocates
                    # nothing), so the client saw request_timeout instead
                    # of even a clean close. Answer a typed
                    # internal_error (request-bound — decode succeeded,
                    # so `request` is the current request), then close:
                    # the handler's state is unknown after an unexpected
                    # failure, so the connection is not reused — the
                    # same discipline as the RequestTimeoutError arm.
                    # DOT [FINDING] 2026-12-04 21:48 (P2): the message
                    # is stable — no exception text on the wire (a file
                    # error's text can carry an absolute host path).
                    # The traceback is still printed to stderr.
                    traceback.print_exc()
                    if not self._send(
                        conn,
                        encode_error(
                            BridgeProtocolError(
                                "internal_error",
                                "dispatch failed",
                                request_id=request.request_id,
                            )
                        ),
                    ):
                        return priority_only
                    return priority_only
                payload = encode_success(result, request.request_id)
                if len(payload) - 1 > MAX_FRAME_BYTES:
                    # Backstop: handlers budget their own output, but a
                    # success frame must never exceed the frame limit.
                    payload = encode_error(
                        BridgeProtocolError(
                            "internal_error",
                            "response exceeds the frame limit",
                            request_id=request.request_id,
                        )
                    )
                if not self._send(conn, payload):
                    return priority_only
            return priority_only

    def _deadline_for(self, capability: str) -> float:
        """Per-capability deadline (E03-T04): 30 s for tree walks/moves,
        ``request_timeout_s`` otherwise; an explicit override map wins."""
        if self._capability_deadlines is not None:
            return self._capability_deadlines.get(capability, self._request_timeout_s)
        return capability_deadline(capability, default=self._request_timeout_s)

    def _dispatch_with_deadline(self, request: BridgeRequest) -> dict[str, object]:
        """Run dispatch in a worker thread bounded by the request deadline.

        A handler that overruns is abandoned (daemon thread) and the
        request fails with request_timeout; the caller closes the
        connection because the abandoned handler's state is unknown.
        The request's CancelToken is cancelled when the deadline fires:
        FS handlers check it immediately before any publish syscall,
        so a timed-out mutation never commits late (E03-T04).
        """
        with self._admission_lock:
            limit = self._max_dispatch_workers
            if request.capability not in _PRIORITY_CAPABILITIES:
                limit -= self._dispatch_reserve
            admitted = self._live_dispatch_workers < limit
            if admitted:
                self._live_dispatch_workers += 1
        if not admitted:
            # Typed refusal before any effect; the connection stays
            # usable (semantic-rejection arm in _handle). Workers
            # abandoned at their deadline hold their slot until
            # they actually exit, so stuck handlers cannot
            # accumulate past the cap.
            raise BridgeProtocolError(
                "bridge_capacity_exceeded",
                "host bridge dispatch capacity exceeded; retry later",
                request_id=request.request_id,
            )
        # Slot ownership transfers to the worker thread, which
        # releases it on exit (including after abandonment).
        return self._dispatch_admitted(request)

    def _dispatch_admitted(self, request: BridgeRequest) -> dict[str, object]:
        deadline = self._deadline_for(request.capability)
        token = CancelToken(deadline=time.monotonic() + deadline, request_id=request.request_id)
        outcome: dict[str, object] = {}

        def run() -> None:
            try:
                if self._custom_dispatch:
                    assert self._dispatch_fn is not None
                    outcome["result"] = self._dispatch_fn(request)
                else:
                    outcome["result"] = self._dispatch(request, token)
            except BaseException as exc:  # re-raised in the connection thread
                outcome["error"] = exc
            finally:
                with self._admission_lock:
                    self._live_dispatch_workers -= 1

        worker = threading.Thread(target=run, daemon=True)
        try:
            worker.start()
        except RuntimeError:
            with self._admission_lock:
                self._live_dispatch_workers -= 1
            raise
        worker.join(deadline)
        if worker.is_alive():
            token.cancel()
            self._stop_stuck_desktop_run(request, token)
            raise RequestTimeoutError(request_id=request.request_id)
        error = outcome.get("error")
        if isinstance(error, BaseException):
            raise error
        result = outcome.get("result")
        if not isinstance(result, dict):
            raise BridgeProtocolError(
                "internal_error",
                "dispatch returned no result",
                request_id=request.request_id,
            )
        return result

    def _stop_stuck_desktop_run(
        self, request: BridgeRequest, token: CancelToken | None = None
    ) -> None:
        """Best-effort STOP of a desktop run whose handler overran its deadline.

        Codex #213 wave 14, P2 4792460314 (class 3, finding B; backstop
        E6): a daemon timeout only cancelled the token and abandoned
        the worker — when the worker was blocked in a check-free zone
        (the stdin write), it never returned, _record_cancelled_call
        never ran, the run was never marked stopped, and the next
        control call wedged forever on the unbounded tx-lock. Stopping
        the run here kills the backend's process tree (the blocked
        write then fails with EPIPE and the worker exits, releasing
        the locks), and marks the run stopped so the next control call
        answers run_stopped instead of hanging. Only for desktop
        capabilities, only on the overrun path; never raises — the
        timeout error is the answer either way. The unbounded tx-lock
        wait itself is unchanged (a recorded separate decision).

        Codex #213 wave 15, P2 4799999757 (precision): health is
        excluded outright (a read-only diagnostic on the doctor
        backend, which cancels itself through its own token +
        finally), and for the rest the run is stopped only when the
        timed-out work was executing on that run's own backend
        (stop_run_if_backend_stuck) — an overrun inside the
        availability probe that runs before the handler never stops
        the run. DOT [FINDING] P2 2026-12-04 15:43 (residual of
        wave 15 F4): busyness is not the link — the timed-out
        request's token is passed through, and the run is stopped
        only when THAT token is still in flight on the run's own
        backend. A probe overrun, or a lock wait, while the run's
        backend is busy with someone else's call leaves the run
        alone.
        """
        if request.capability not in DESKTOP_CAPABILITIES:
            return
        # Codex #213 wave 15, P2 4799999757: a health timeout must
        # never stop a run — health is a read-only diagnostic on the
        # separate doctor backend, and the probe cancels itself
        # through its own token + finally. Stopping the attributed
        # run would kill a healthy backend and set a stop-mark for a
        # timeout the run had nothing to do with.
        if request.capability == CAPABILITY_DESKTOP_HEALTH:
            return
        service = self._desktop_service
        if service is None:
            return
        try:
            # Precision (same finding, DOT residual 2026-12-04): stop
            # the run only when the timed-out work was executing on
            # that run's own backend — the timed-out request's token
            # still in flight there (mid-call, including the
            # _kill_tree tail). An overrun inside the
            # _desktop_availability probe — which runs before the
            # handler for every desktop capability — leaves the run
            # alone: the probe's token is in flight on the doctor
            # backend, never on the run backend, and the probe stops
            # itself. A run backend busy with someone else's call is
            # left alone too.
            service.stop_run_if_backend_stuck(request.principal_id, request.run_id, token)
        except Exception:  # noqa: BLE001 - best-effort backstop, never masks the timeout
            pass

    def _desktop_availability(self, token: CancelToken | None = None) -> tuple[bool, bool]:
        """(observe_available, control_available) for the desktop service.

        The service exposes split readiness via
        ``is_observe_available`` / ``is_control_available``
        (E03-T10 Codex fix-pass; computed in
        ``host_bridge/desktop.py`` from the doctor readiness
        flags). A service without the split methods falls back
        to the single ``is_available()`` bool for both families,
        preserving the old hide-everything behaviour.

        ``token`` bounds the doctor probe (Codex #213 wave 12,
        P2 4790338034): the availability check runs BEFORE the
        handler, so a token-less probe could spend up to 30 s
        spawn + 60 s doctor against a 30 s observe deadline
        before the handler even started. The legacy fallback
        stays token-less on purpose: a service old enough to
        lack the split methods predates the token parameter, and
        the real service always takes the split path.
        """
        service = self._desktop_service
        if service is None:
            return False, False
        observe_fn = getattr(service, "is_observe_available", None)
        control_fn = getattr(service, "is_control_available", None)
        if callable(observe_fn) and callable(control_fn):
            try:
                return bool(observe_fn(token=token)), bool(control_fn(token=token))
            except Exception:  # noqa: BLE001 - fall back to the single bool
                pass
        available = service.is_available()
        return available, available

    def _desktop_readiness_snapshot(self) -> dict[str, object]:
        """Desktop readiness from the last doctor result (never a probe).

        DOT P2 (#369 family): ``bridge.capabilities`` used to call
        ``_desktop_availability``, whose readiness read falls through
        to a real doctor probe when the cache is missing or stale —
        that reserves a live-backend slot and spawns a transient
        backend, which a failed stop can leave in the retained
        registry. A listing must not create the processes it reports
        on, so it reads the service's last result instead.

        Fail-closed: a service without the snapshot (legacy shape) or
        a snapshot that raises hides both families — the listing never
        probes to find out.
        """
        unknown: dict[str, object] = {
            "checked": False,
            "age_s": None,
            "observe": False,
            "control": False,
        }
        service = self._desktop_service
        if service is None:
            return unknown
        snapshot_fn = getattr(service, "readiness_snapshot", None)
        if not callable(snapshot_fn):
            return unknown
        try:
            raw = snapshot_fn()
        except Exception:  # noqa: BLE001 - a listing never fails open
            return unknown
        if not isinstance(raw, dict):
            return unknown
        checked = raw.get("checked") is True
        age = raw.get("age_s")
        return {
            "checked": checked,
            "age_s": age if checked and isinstance(age, (int, float)) else None,
            "observe": checked and raw.get("observe") is True,
            "control": checked and raw.get("control") is True,
        }

    def _process_stop(self, request: BridgeRequest, token: CancelToken) -> dict[str, object]:
        """Run-scoped STOP (E03-T10 §4.4) as one accounted operation.

        The desktop backend used to be stopped BEFORE the
        process-service checks, so a STOP could mutate the
        desktop and still answer without an effect: with no
        profiles the bare ``desktop_stop`` result carried no
        effect block (the recorder stored a real mutation as
        ``unknown``), and with a failed enforcement probe the
        ``process_unavailable`` error was classified
        ``no_effect`` even though the desktop was already
        stopped. Now no desktop mutation happens before the
        final response is decided, and every path that does
        stop the desktop returns a ``process.stop`` effect:
        - no profiles: the daemon emits the effect itself
          (frame-budgeted BEFORE the mutation, owner
          condition 5); a stop with no live backend still sets
          the stopped mark (the STOP is real), so the daemon
          returns the effect it projected for the STOP instead
          of discarding it as an unknown capability.
        - probe failed: the whole STOP is refused before any
          mutation, so ``process_unavailable`` truthfully
          means ``no_effect``.
        - profiles + probe OK: the process service stops
          first (its refusals happen before the desktop is
          touched) and emits the effect; the desktop stop
          then rides on the same answer, best-effort and
          never masking the process answer, annotated into
          the effect as ``desktop_stopped``.

        One validated target (Codex #213 wave 2, P1 4765426173):
        ``params.run_id`` is required (a string of 1..256
        characters, like ``_stop_run`` enforces) and, when the
        envelope carries a run_id, it must match it — otherwise
        the process service would stop one run's processes (it
        keys on params.run_id) while the desktop stop killed
        another run's backend (it used the envelope run_id).
        The target is computed BEFORE any mutation and used
        everywhere: the projection, the process-service call and
        the desktop stop. A mismatch is ``binding_mismatch``;
        a missing/malformed params.run_id is ``invalid_params``.
        """
        # One validated target for BOTH stops (see the docstring):
        # params.run_id is the target; the envelope run_id, when
        # present, must agree with it. Validated before any
        # mutation, so a refusal never stops half a run.
        target_run_id = request.params.get("run_id")
        if not isinstance(target_run_id, str) or not 1 <= len(target_run_id) <= 256:
            raise ProcessError(
                "invalid_params",
                "params.run_id must be a string of 1..256 characters",
                request_id=request.request_id,
            )
        if request.run_id is not None and request.run_id != target_run_id:
            raise ProcessError(
                "binding_mismatch",
                f"envelope run_id {request.run_id!r} does not match "
                f"params.run_id {target_run_id!r}",
                request_id=request.request_id,
            )
        if not self._process_service.has_profiles():
            if self._desktop_service is None:
                raise UnknownCapabilityError(request.capability, request_id=request.request_id)
            projection = self._effect_emitter.build_projection(
                kind=EFFECT_KINDS[CAPABILITY_PROCESS_STOP],
                principal_id=request.principal_id,
                run_id=target_run_id,
                fields={
                    "run_id": target_run_id,
                    "processes": [],
                    "all_final": True,
                    "unconfirmed": False,
                    "desktop_stopped": True,
                    "desktop_unconfirmed": False,
                },
            )
            projected_result: dict[str, object] = {
                "run_id": target_run_id,
                "unconfirmed": False,
                "desktop": {"stopped": True, "unconfirmed": False},
                "effect": projection,
            }
            if not self._effect_emitter.frame_fits(projected_result, request.request_id):
                raise ProcessError(
                    EFFECT_BUILD_FAILED,
                    "effect does not fit the response frame budget",
                    request_id=request.request_id,
                )
            desktop_stop = self._desktop_service.stop_run(request.principal_id, target_run_id)
            if desktop_stop is None:
                # No live backend and no retained unconfirmed kill —
                # but stop_run still set the stopped mark before
                # returning None, so the STOP is real: the run can no
                # longer dispatch desktop input. Slice S: None is
                # only reachable when nothing is known alive (an
                # unconfirmed kill is retained past the TTL and
                # re-probed, never pruned into this vacuous answer),
                # so stopped: True / unconfirmed: False is a
                # confirmed statement here, not an expiry artifact.
                # The prepared projection already budgets the effect,
                # so return it finalized instead of discarding the
                # STOP as an unknown capability (Codex #213 wave 5,
                # P1 4780801576).
                result = dict(projected_result)
                result["effect"] = self._effect_emitter.finalize(projection)
                return result
            # DOT [FINDING] P1 2026-12-07 21:21: the desktop stop's
            # ``stopped`` is True only when the kill is CONFIRMED
            # (stop_run mirrors the process service's ``all_final``);
            # an unconfirmed kill is reported as stopped: False and
            # recorded so in the effect — the run can no longer
            # dispatch input (the mark is set), but the CUL tree may
            # still be alive. Finalize with the actual flag (the
            # projection's True is only the pre-mutation prediction).
            result = dict(desktop_stop)
            desktop = desktop_stop.get("desktop")
            stopped = isinstance(desktop, dict) and desktop.get("stopped") is True
            # Typed unconfirmed (slice S): anything but a confirmed
            # stop is unconfirmed, in the result and in the effect.
            unconfirmed = not stopped
            result["desktop"] = {"stopped": stopped, "unconfirmed": unconfirmed}
            result["unconfirmed"] = unconfirmed
            result["effect"] = self._effect_emitter.finalize(
                projection,
                fields={
                    "unconfirmed": unconfirmed,
                    "desktop_stopped": stopped,
                    "desktop_unconfirmed": unconfirmed,
                },
            )
            return result
        if not self._process_service.is_available():
            raise ProcessError(
                "process_unavailable",
                "process execution is unavailable: the enforcement probe failed",
                request_id=request.request_id,
            )
        result = self._process_service.handle(
            request.capability,
            request.params,
            request.request_id,
            token,
            principal_id=request.principal_id,
            run_id=target_run_id,
        )
        if self._desktop_service is not None:
            stop_failed = False
            try:
                desktop_stop = self._desktop_service.stop_run(request.principal_id, target_run_id)
            except Exception:  # noqa: BLE001 - best-effort, never masks the answer
                desktop_stop = None
                stop_failed = True
            if desktop_stop is not None:
                # DOT [FINDING] P1 2026-12-07 21:21: read the flag,
                # do not hardcode it — an unconfirmed desktop kill
                # is stopped: False (the run is still blocked from
                # dispatching input by the mark, but the CUL tree
                # may be alive). Slice S: typed unconfirmed rides
                # beside it, and the top-level unconfirmed is the
                # OR of the process and desktop outcomes.
                desktop = desktop_stop.get("desktop")
                stopped = isinstance(desktop, dict) and desktop.get("stopped") is True
                desktop_unconfirmed = not stopped
                result["desktop"] = {
                    "stopped": stopped,
                    "unconfirmed": desktop_unconfirmed,
                }
                result["unconfirmed"] = result.get("unconfirmed") is True or desktop_unconfirmed
                effect = result.get("effect")
                if isinstance(effect, dict):
                    # The finalized effect already reserved far
                    # more frame budget than these flags need
                    # (the process.stop projection budgets 64
                    # placeholder process entries), so annotating
                    # it cannot overflow the response frame.
                    effect["desktop_stopped"] = stopped
                    effect["desktop_unconfirmed"] = desktop_unconfirmed
                    effect["unconfirmed"] = result["unconfirmed"]
            else:
                # Gemini #213 (daemon.py:848): a missing desktop
                # annotation here is not "nothing to report" — the
                # no-profiles branch answers the same situation with
                # stopped: True, so this branch must annotate too.
                # A clean None means stop_run found no live backend
                # and no retained unconfirmed kill (slice S: an
                # unconfirmed kill is retained past the TTL, so None
                # cannot be an expiry artifact; the mark is set and
                # nothing is known alive); a raised
                # stop_run leaves the kill unconfirmed, so stopped
                # is False — the confirmed-death rule (DOT [FINDING]
                # P1 2026-12-07 21:21) holds in both branches alike.
                stopped = not stop_failed
                desktop_unconfirmed = not stopped
                result["desktop"] = {
                    "stopped": stopped,
                    "unconfirmed": desktop_unconfirmed,
                }
                result["unconfirmed"] = result.get("unconfirmed") is True or desktop_unconfirmed
                effect = result.get("effect")
                if isinstance(effect, dict):
                    effect["desktop_stopped"] = stopped
                    effect["desktop_unconfirmed"] = desktop_unconfirmed
                    effect["unconfirmed"] = result["unconfirmed"]
        return result

    def _dispatch(self, request: BridgeRequest, token: CancelToken) -> dict[str, object]:
        # The bridge.* capabilities take no params (E03-T11): every
        # other capability rejects unknown params fields through
        # _check_params, and these three silently ignored them — a
        # smuggled field (e.g. a scope marker meant for another
        # capability) must be a deterministic typed rejection, not
        # a successful answer that looks like it was honoured.
        if request.capability in (CAPABILITY_PING, CAPABILITY_VERSION, CAPABILITY_CAPABILITIES):
            try:
                _check_params(request.params, frozenset())
            except FsError as exc:
                raise BridgeProtocolError(
                    exc.code, str(exc), request_id=request.request_id
                ) from exc
        if request.capability == CAPABILITY_PING:
            return {"pong": True}
        if request.capability == CAPABILITY_VERSION:
            return {"protocol": PROTOCOL_VERSION, "bridge": BRIDGE_VERSION}
        if request.capability == CAPABILITY_CAPABILITIES:
            capabilities = list(CAPABILITIES)
            profiles: list[dict[str, object]] = []
            if self._process_service.is_available():
                profiles = self._process_service.profiles_description()
            else:
                # Process capabilities are hidden, not degraded: when
                # the enforcement probe failed (or no profiles exist),
                # the client must not see them at all — except
                # host.process.stop, which the desktop branch serves
                # whenever a desktop service is configured and no
                # profiles exist (see _process_stop): hiding it would
                # make a supported STOP invisible to the client.
                # (Greptile #213: only host.process.stop is kept; a
                # failed probe with profiles still hides all of
                # PROCESS_CAPABILITIES, and with no desktop service
                # the STOP is unknown, not available.)
                keep: set[str] = set()
                if not self._process_service.has_profiles() and self._desktop_service is not None:
                    keep.add(CAPABILITY_PROCESS_STOP)
                capabilities = [c for c in capabilities if c not in PROCESS_CAPABILITIES - keep]
            desktop_readiness: dict[str, object] | None = None
            if self._desktop_service is None:
                # Desktop capabilities are hidden, not degraded:
                # when the desktop section is absent, the client
                # must not see them at all.
                capabilities = [c for c in capabilities if c not in DESKTOP_CAPABILITIES]
            else:
                # Observe/control readiness is tracked separately
                # (E03-T10 Codex fix-pass): a control-only blocker
                # (input, GNOME control extension) hides the
                # control family but leaves the observe family —
                # and a separately granted sensitive-read grant —
                # usable. Each family is hidden only when its own
                # readiness fails.
                # DOT P2 (#369 family): readiness comes from the LAST
                # doctor result, never from a probe — a listing must
                # not spawn a transient backend or re-stop a retained
                # tree. An unknown answer hides the families
                # (fail-closed) and says so in ``desktop_readiness``.
                snapshot = self._desktop_readiness_snapshot()
                age_raw = snapshot.get("age_s")
                desktop_readiness = {
                    "checked": snapshot.get("checked") is True,
                    "age_s": int(age_raw) if isinstance(age_raw, (int, float)) else None,
                }
                if snapshot.get("observe") is not True:
                    capabilities = [
                        c for c in capabilities if c not in DESKTOP_OBSERVE_CAPABILITIES
                    ]
                if snapshot.get("control") is not True:
                    capabilities = [
                        c for c in capabilities if c not in DESKTOP_CONTROL_CAPABILITIES
                    ]
            result: dict[str, object] = {
                "capabilities": capabilities,
                "roots": self._fs_service.roots_description(),
                "profiles": profiles,
                # Honest confinement state (E03-T11 §4.2): "enforced"
                # only after a successful restrict + self-probe in
                # start(); a failed restrict never reaches serve.
                "confinement": ("enforced" if self._confinement_state is not None else "disabled"),
                # Honest broker state (§9.2): "connected" only while
                # the pre-restrict connection lives; broker death
                # hides spawn families below and direct calls answer
                # typed unavailable. fs/diag keep serving.
                "broker": (
                    "disabled"
                    if self._broker_client is None
                    else "connected"
                    if self._broker_client.alive
                    else "unavailable"
                ),
            }
            if self._broker_client is not None and not self._broker_client.alive:
                capabilities = [
                    c
                    for c in capabilities
                    if c not in PROCESS_CAPABILITIES and c not in DESKTOP_CAPABILITIES
                ]
                result["capabilities"] = capabilities
                result["profiles"] = []
            if desktop_readiness is not None:
                # Additive: existing clients read ``capabilities`` only
                # (host_bridge.client.capabilities), and no field is
                # renamed or replaced.
                result["desktop_readiness"] = desktop_readiness
            return result
        if request.capability in FS_CAPABILITIES:
            return self._fs_service.handle(
                request,
                token,
                # Envelope attribution (E03-T08): the mutation
                # handlers stamp it into the effect block; read-only
                # handlers ignore it. Never used for authorization.
                principal_id=request.principal_id,
                run_id=request.run_id,
            )
        if request.capability in PROCESS_CAPABILITIES:
            if request.capability == CAPABILITY_PROCESS_STOP:
                # Run-scoped STOP (E03-T10 §4.4): one accounted
                # operation — the process stop and the desktop
                # stop share a single effect (see _process_stop).
                return self._process_stop(request, token)
            if not self._process_service.has_profiles():
                # No profiles configured: the process API does not
                # exist on this daemon at all — it is unknown, not
                # unavailable. (A daemon without profiles must answer
                # exactly like a daemon that never had the capability.)
                raise UnknownCapabilityError(request.capability, request_id=request.request_id)
            if not self._process_service.is_available():
                # Profiles exist but the enforcement probe failed:
                # the capability is hidden and a direct run is refused
                # with the typed process_unavailable (never degraded).
                raise ProcessError(
                    "process_unavailable",
                    "process execution is unavailable: the enforcement probe failed",
                    request_id=request.request_id,
                )
            return self._process_service.handle(
                request.capability,
                request.params,
                request.request_id,
                token,
                # Envelope attribution (E03-T06): the process
                # service records it as the ownership binding.
                principal_id=request.principal_id,
                run_id=request.run_id,
            )
        if request.capability in DIAG_CAPABILITIES:
            # Read-only diagnostics (E03-T07): always visible, even
            # when the enforcement probe failed — the diagnosis must
            # answer exactly when the diagnosed subsystem is broken.
            # The envelope principal_id is the ownership key for the
            # process_list filter (E03-T06 pair), never read from
            # params; process_list is principal-scoped by default
            # and refuses a principal-less request unless params
            # carry the trusted-context marker scope="all"
            # (E03-T11 fail-closed scoping).
            return self._diag_service.handle(
                request.capability,
                request.params,
                request.request_id,
                token,
                principal_id=request.principal_id,
            )
        if request.capability in DESKTOP_CAPABILITIES:
            # Hybrid DesktopBackend (E03-T10): unconfigured
            # means the capability does not exist (unknown, not
            # unavailable — same discipline as the process
            # branch); configured but not ready means a typed
            # desktop_unavailable, never a degraded answer.
            # Readiness is per-family (observe vs control): a
            # control-only blocker refuses control calls but
            # leaves observe (and health, the diagnostic that
            # reports the blocker) usable.
            if self._desktop_service is None:
                raise UnknownCapabilityError(request.capability, request_id=request.request_id)
            if request.capability in DESKTOP_DIAG_CAPABILITIES:
                # DOT P2 #368: the retained-unconfirmed-STOP counter is
                # a registry read. The availability check below runs
                # the doctor probe (a transient backend spawn), so a
                # diagnostic read must answer before it — otherwise
                # reading the counter creates the processes it counts.
                # No readiness gate: the counter is exactly what an
                # operator needs when the desktop is not ready.
                return self._desktop_service.handle(
                    request.capability,
                    request.params,
                    request.request_id,
                    token,
                    principal_id=request.principal_id,
                    run_id=request.run_id,
                )
            observe_available, control_available = self._desktop_availability(token)
            if request.capability in DESKTOP_CONTROL_CAPABILITIES:
                if not control_available:
                    raise DesktopError(
                        "desktop_unavailable",
                        "desktop control is unavailable: the CUL doctor check failed",
                        request_id=request.request_id,
                    )
            elif request.capability != CAPABILITY_DESKTOP_HEALTH and not observe_available:
                # Gemini #213 (daemon.py:980): health is the
                # diagnostic that reports the observe blocker, so it
                # is exempt from the observe gate — the service's
                # health() re-probes the doctor and names the
                # blockers instead of being refused by them.
                raise DesktopError(
                    "desktop_unavailable",
                    "desktop observe is unavailable: the CUL doctor check failed",
                    request_id=request.request_id,
                )
            return self._desktop_service.handle(
                request.capability,
                request.params,
                request.request_id,
                token,
                principal_id=request.principal_id,
                run_id=request.run_id,
            )
        raise UnknownCapabilityError(request.capability, request_id=request.request_id)
