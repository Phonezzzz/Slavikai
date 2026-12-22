"""Worker-side client for the split-boundary broker (E03-T11 §9.2).

The confined worker connects to the broker BEFORE Landlock/seccomp
restrict: after restrict, seccomp bans new ``connect`` syscalls, so
this pre-established AF_UNIX connection is the worker's only spawn
surface for its whole lifetime. Consequences are honest and typed:

- broker death is ``BrokerUnavailable`` for desktop/process
  capabilities; fs/diag keep serving (design §5.2 degradation by
  capability, never silent);
- there is no reconnect: a dead broker means a worker restart (the
  design's stated price of the seccomp connect ban).

Startup order contract with the daemon: ``connect()`` (hello +
version check) and the ``live_handles`` reconciliation run
synchronously on the main thread before restrict — the confinement
thread audit requires exactly one live thread at restrict time, so
the multiplexing reader thread starts only via ``start_reader()``
after restrict. Requests issued before ``start_reader()`` are
synchronous write/read on the calling thread; afterwards they are
multiplexed by request_id over the one connection.
"""

from __future__ import annotations

import json
import os
import select
import socket
import struct
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Final

from host_bridge.broker import BROKER_PROTOCOL_VERSION, BrokerCapability
from host_bridge.protocol import BridgeConfigError

BROKER_SOCKET_NAME: Final[str] = "host-bridge-broker.sock"
BROKER_ENV_VAR: Final[str] = "SLAVIK_HOST_BRIDGE_BROKER"
_BROKER_ENFORCED: Final[str] = "enforced"
_BROKER_DISABLED: Final[str] = "disabled"
# A broker response can carry one CUL stdio frame; a screenshot image
# block is capped at 96 MiB base64 worker-side, the MCP reply line at
# 128 MiB. The broker frame budget leaves headroom above that and
# still bounds a misbehaving peer.
MAX_BROKER_FRAME_BYTES: Final[int] = 160 * 1024 * 1024
_CONNECT_TIMEOUT_S: Final[float] = 5.0
_DEFAULT_TIMEOUT_S: Final[float] = 30.0

# Pending-request admission (slice 74): the multiplexed pending map
# was unbounded. The cap mirrors the broker's inflight cap, with
# the same priority reserve for STOP-class capabilities; refusal is
# before anything is sent, so no effect can have happened.
MAX_PENDING_REQUESTS: Final[int] = 64
_PENDING_RESERVE: Final[int] = 8
_PRIORITY_CAPABILITIES: Final[frozenset[BrokerCapability]] = frozenset(
    {
        BrokerCapability.HANDLE_STOP,
        BrokerCapability.CGROUP_KILL,
        BrokerCapability.LIVE_HANDLES,
        BrokerCapability.HELLO,
    }
)


def parse_broker_env(env: Mapping[str, str]) -> bool:
    """Parse the broker flag; invalid values are config errors.

    Unset means ENFORCED: the broker is default-on alongside worker
    confinement since the §9.3 owner-live proof (2026-12-19/20), so
    a missing/unreachable broker refuses worker startup typed
    (fail-closed, design §8) instead of silently serving spawn
    surfaces unconfined. Opting out is explicit (``disabled``);
    only ``enforced``/``disabled`` are accepted, mirroring the
    confinement flag.
    """
    raw = env.get(BROKER_ENV_VAR)
    if raw is None:
        return True
    value = raw.strip()
    if value == _BROKER_ENFORCED:
        return True
    if value == _BROKER_DISABLED:
        return False
    raise BridgeConfigError(
        f"{BROKER_ENV_VAR} must be {_BROKER_ENFORCED!r} or {_BROKER_DISABLED!r}, got {raw!r}"
    )


def broker_socket_path(socket_dir: Path) -> Path:
    return socket_dir / BROKER_SOCKET_NAME


class BrokerUnavailable(Exception):
    """The broker connection is dead or never came up (typed)."""

    code = "broker_unavailable"


class BrokerOutcomeUnknown(BrokerUnavailable):
    """The request was sent but its outcome is unknown.

    A spawn that timed out or lost the connection after sending may
    still have been accepted by the broker; callers must treat the
    target as possibly live (addressable cleanup), never as proof
    that nothing started.
    """

    code = "broker_outcome_unknown"


class BrokerRequestTimeout(BrokerOutcomeUnknown):
    """One broker request exceeded its deadline; connection may live."""

    code = "broker_timeout"


class BrokerRemoteError(Exception):
    """A typed rejection answered by the broker; ``code`` is its code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Pending:
    __slots__ = ("event", "result", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: dict[str, object] | None = None
        self.error: BaseException | None = None


class BrokerClient:
    """One pre-restrict connection to the broker, multiplexed after."""

    def __init__(self, socket_path: Path) -> None:
        self._socket_path = socket_path
        self._sock: socket.socket | None = None
        self._reader_file: IO[bytes] | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, _Pending] = {}
        self._reader_thread: threading.Thread | None = None
        self._dead = threading.Event()
        self._dead.set()  # until connect() succeeds
        self.broker_pid: int | None = None
        self.broker_version: int | None = None

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def alive(self) -> bool:
        return not self._dead.is_set()

    def connect(self, *, timeout_s: float = _CONNECT_TIMEOUT_S) -> dict[str, object]:
        """Connect, verify the peer UID and hello; synchronous phase.

        Fail-closed: any failure raises ``BrokerUnavailable`` and the
        daemon refuses to start confined spawn surfaces without a
        broker — never a silent fallback to in-worker spawn.
        """
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        try:
            sock.connect(str(self._socket_path))
            cred = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
            _pid, uid, _gid = struct.unpack("iII", cred)
            if uid != os.getuid():
                raise BrokerUnavailable(
                    f"broker peer uid {uid} is not the daemon uid {os.getuid()}"
                )
            self._sock = sock
            self._reader_file = sock.makefile("rb")
            self._dead.clear()
            hello = self.request(BrokerCapability.HELLO, {}, timeout_s=timeout_s)
            version = hello.get("protocol_version")
            if version != BROKER_PROTOCOL_VERSION:
                raise BrokerUnavailable(
                    f"broker protocol version {version!r} != {BROKER_PROTOCOL_VERSION}"
                )
            pid = hello.get("pid")
            self.broker_pid = pid if isinstance(pid, int) else None
            self.broker_version = version
            return hello
        except BrokerUnavailable:
            self._teardown()
            raise
        except (OSError, BrokerRemoteError) as exc:
            self._teardown()
            raise BrokerUnavailable(f"cannot connect to broker {self._socket_path}: {exc}") from exc

    def start_reader(self) -> None:
        """Start the multiplexing reader (after confinement restrict)."""
        with self._pending_lock:
            if self._reader_thread is not None:
                return
            thread = threading.Thread(
                target=self._read_loop, name="broker-client-reader", daemon=True
            )
            # Publish only after a successful start: request() routes
            # into the multiplexed path on _reader_thread alone, so a
            # published-but-unstarted reader would wedge every later
            # request and block any retry of start_reader().
            thread.start()
            self._reader_thread = thread

    def request(
        self,
        capability: BrokerCapability,
        params: Mapping[str, object],
        *,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> dict[str, object]:
        """One broker request; returns the result object.

        Raises ``BrokerRemoteError`` for a typed broker rejection,
        ``BrokerRequestTimeout`` past the deadline, and
        ``BrokerUnavailable`` when the connection is dead.
        """
        if self._dead.is_set() or self._sock is None:
            raise BrokerUnavailable("broker connection is not available")
        request_id = uuid.uuid4().hex
        frame = {
            "version": BROKER_PROTOCOL_VERSION,
            "request_id": request_id,
            "capability": capability.value,
            "params": dict(params),
        }
        payload = (json.dumps(frame) + "\n").encode("utf-8")
        # One monotonic deadline for lock wait + send + response:
        # callers pass a remaining STOP budget, and re-granting the
        # full timeout_s after a slow send would overrun it.
        deadline = time.monotonic() + timeout_s
        if self._reader_thread is None:
            return self._request_sync(request_id, payload, timeout_s=timeout_s)
        pending = _Pending()
        with self._pending_lock:
            if self._dead.is_set():
                raise BrokerUnavailable("broker connection is not available")
            priority = capability in _PRIORITY_CAPABILITIES or (
                capability is BrokerCapability.SYSTEMCTL
                and params.get("operation") in ("kill_scope", "show_load_active")
            )
            limit = MAX_PENDING_REQUESTS
            if not priority:
                limit -= _PENDING_RESERVE
            if len(self._pending) >= limit:
                raise BrokerRemoteError(
                    "broker_capacity_exceeded",
                    "broker request capacity exceeded; retry later",
                )
            self._pending[request_id] = pending
        try:
            self._send(payload, timeout_s=max(0.0, deadline - time.monotonic()))
        except BrokerUnavailable:
            with self._pending_lock:
                self._pending.pop(request_id, None)
            raise
        if not pending.event.wait(max(0.0, deadline - time.monotonic())):
            with self._pending_lock:
                self._pending.pop(request_id, None)
            raise BrokerRequestTimeout(
                f"broker request {capability.value} exceeded {timeout_s:.1f}s"
            )
        if pending.error is not None:
            raise pending.error
        assert pending.result is not None
        return pending.result

    def _send(self, payload: bytes, *, timeout_s: float) -> None:
        """Send one frame bounded by the request deadline.

        The write lock acquisition and the send itself share the
        deadline: a broker that stopped reading must not wedge the
        caller (or a queued HANDLE_STOP behind it) forever. The send
        loop uses select + os.write on the fd so the reader thread's
        blocking buffered read on the same socket is undisturbed.
        """
        sock = self._sock
        if sock is None:
            raise BrokerUnavailable("broker connection is not available")
        deadline = time.monotonic() + timeout_s
        if not self._write_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise BrokerRequestTimeout("broker write lock exceeded the request deadline")
        try:
            # A partial-send timeout in the previous holder tears the
            # transport down while this request waits on the lock:
            # the captured socket may already be closed (fd == -1).
            # Recheck under the lock and fail typed, never select()
            # on a closed fd (ValueError escaping STOP handling).
            if self._dead.is_set() or self._sock is not sock or sock.fileno() < 0:
                raise BrokerUnavailable("broker connection is not available")
            fd = sock.fileno()
            view = memoryview(payload)
            while view:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                    if len(view) < len(payload):
                        # Part of the frame is already on the wire:
                        # the stream is desynced and the next frame
                        # would be appended to this unfinished JSON,
                        # corrupting both. The transport is unusable
                        # (typed unavailable from here on, pending
                        # waiters get outcome-unknown); the operation
                        # itself may still have been accepted.
                        self._teardown()
                    raise BrokerRequestTimeout("broker send exceeded the request deadline")
                # SO_SNDTIMEO bounds this write without disturbing
                # the reader thread's blocking read (select alone
                # only guarantees one writable byte).
                sock.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_SNDTIMEO,
                    struct.pack("ll", int(remaining), int((remaining % 1) * 1_000_000)),
                )
                try:
                    written = os.write(fd, view)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    self._mark_dead()
                    raise BrokerOutcomeUnknown(f"broker connection lost on send: {exc}") from exc
                view = view[written:]
        finally:
            self._write_lock.release()

    def _request_sync(
        self, request_id: str, payload: bytes, *, timeout_s: float
    ) -> dict[str, object]:
        """Pre-reader phase: one request in flight, main thread only."""
        sock = self._sock
        reader = self._reader_file
        if sock is None or reader is None:
            raise BrokerUnavailable("broker connection is not available")
        deadline = time.monotonic() + timeout_s
        sock.settimeout(timeout_s)
        try:
            self._send(payload, timeout_s=max(0.0, deadline - time.monotonic()))
            sock.settimeout(max(0.0, deadline - time.monotonic()))
            line = reader.readline(MAX_BROKER_FRAME_BYTES + 1)
        except TimeoutError as exc:
            raise BrokerRequestTimeout("broker request exceeded its deadline") from exc
        except OSError as exc:
            self._mark_dead()
            raise BrokerUnavailable(f"broker connection lost: {exc}") from exc
        finally:
            sock.settimeout(None)
        if not line or len(line) > MAX_BROKER_FRAME_BYTES:
            self._mark_dead()
            raise BrokerUnavailable("broker closed the connection during startup")
        return self._decode_response(line, expect_id=request_id)

    def _read_loop(self) -> None:
        reader = self._reader_file
        if reader is None:
            return
        try:
            while True:
                line = reader.readline(MAX_BROKER_FRAME_BYTES + 1)
                if not line or len(line) > MAX_BROKER_FRAME_BYTES:
                    break
                try:
                    payload = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    break
                if not isinstance(payload, dict):
                    break
                request_id = payload.get("request_id")
                if not isinstance(request_id, str):
                    continue
                with self._pending_lock:
                    pending = self._pending.pop(request_id, None)
                if pending is None:
                    continue  # late answer to a timed-out request
                try:
                    pending.result = self._decode_response(line, expect_id=request_id)
                except BaseException as exc:  # delivered to the waiter
                    pending.error = exc
                pending.event.set()
        except (OSError, ValueError):
            pass
        finally:
            self._mark_dead()

    @staticmethod
    def _decode_response(line: bytes, *, expect_id: str) -> dict[str, object]:
        try:
            payload = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise BrokerUnavailable(f"broker sent a non-JSON frame: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("request_id") != expect_id:
            raise BrokerUnavailable("broker response does not match the request")
        if payload.get("ok") is True:
            result = payload.get("result")
            if not isinstance(result, dict):
                raise BrokerUnavailable("broker result is not an object")
            return result
        error = payload.get("error")
        if isinstance(error, dict):
            raise BrokerRemoteError(
                str(error.get("code") or "broker_error"),
                str(error.get("message") or "broker request failed"),
            )
        raise BrokerUnavailable("broker sent a malformed error frame")

    def _mark_dead(self) -> None:
        if self._dead.is_set():
            return
        self._dead.set()
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for entry in pending:
            entry.error = BrokerOutcomeUnknown("broker connection lost after send")
            entry.event.set()

    def _teardown(self) -> None:
        self._mark_dead()
        reader, self._reader_file = self._reader_file, None
        sock, self._sock = self._sock, None
        if sock is not None:
            # Wake the reader thread blocked in readline: closing the
            # buffered file alone blocks until the read returns.
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if reader is not None:
            try:
                reader.close()
            except OSError:
                pass

    def close(self) -> None:
        self._teardown()


__all__ = [
    "BROKER_ENV_VAR",
    "BROKER_SOCKET_NAME",
    "MAX_BROKER_FRAME_BYTES",
    "BrokerClient",
    "BrokerOutcomeUnknown",
    "BrokerRemoteError",
    "BrokerRequestTimeout",
    "BrokerUnavailable",
    "broker_socket_path",
    "parse_broker_env",
]
