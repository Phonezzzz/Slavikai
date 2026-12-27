"""Minimal client for the Owner Host Bridge (E03-T03 schema, E03-T04 FS).

One request per connection: connect to the AF_UNIX socket, send one
versioned request frame (protocol version, client-generated request ID,
capability, optional attribution fields), read one response frame and
validate it against the schema (protocol version, echoed request ID).
Used by tests today; the SlavikAI server becomes the real client when
``owner_host`` is adopted as an execution target (later E03 tickets).

Timeout semantics (E03-T04): the client never retries. A
``request_timeout`` on a mutation means the outcome is unknown — the
daemon guarantees cancel-before-commit (a timed-out mutation never
publishes late), but if the publish syscall already ran when the
response was lost, the mutation may have taken effect. Callers must
verify the outcome (e.g. ``host.fs.stat``) instead of blindly
retrying.
"""

from __future__ import annotations

import json
import socket
import time
import uuid
from pathlib import Path
from typing import Final

from host_bridge.effect import EFFECT_KINDS, validate_effect_shape
from host_bridge.protocol import (
    CAPABILITY_CAPABILITIES,
    CAPABILITY_DESKTOP_HEALTH,
    CAPABILITY_DIAG_DISK,
    CAPABILITY_DIAG_HOST,
    CAPABILITY_DIAG_PROCESS_LIST,
    CAPABILITY_DIAG_SERVICE_STATUS,
    CAPABILITY_PING,
    CAPABILITY_PROCESS_STOP,
    CAPABILITY_VERSION,
    ERROR_BRIDGE_ERROR,
    PROTOCOL_VERSION,
    REGISTERED_BRIDGE_ERROR_CODES,
    FrameTooLargeError,
    capability_deadline,
    encode_request,
    read_frame,
)

_DEFAULT_TIMEOUT_S: Final[float] = 5.0

# Typed rejections the daemon emits before a request ID could be
# extracted -- the frame was rejected before parsing
# (``frame_too_large``), the frame was not a JSON object
# (``malformed_request``), or the request ID itself was invalid
# (``invalid_request_id``) -- carry ``request_id: null`` by design.
# The client surfaces their typed code instead of masking them as a
# correlation failure. Successful responses and errors echoing an ID
# keep strict correlation.
_PRE_ID_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {"frame_too_large", "invalid_request_id", "malformed_request"}
)


# The wire error code is daemon-controlled text. Consumers publish
# it as a stable machine code (diagnostics/target-state/run_stop
# payloads, effect journal, structured logs), so only codes in the
# closed protocol registry (``REGISTERED_BRIDGE_ERROR_CODES``) pass
# this boundary as themselves; anything else -- a path, free text, a
# newline injection, or a formally valid snake_case string the
# protocol never registered -- collapses to ``bridge_error``
# instead of travelling further (E08 stable codes, DOT P2 #455).
# ``ERROR_BRIDGE_ERROR`` is re-exported here for consumers that
# branch on the fallback (run_stop treats it as unknown outcome).


def stable_bridge_error_code(code: object) -> str:
    """The code if it is registered, else ``bridge_error``."""
    if isinstance(code, str) and code in REGISTERED_BRIDGE_ERROR_CODES:
        return code
    return ERROR_BRIDGE_ERROR


class BridgeClientError(Exception):
    """Typed bridge failure; ``code`` is always a stable machine code.

    The message stays free text for internal diagnostics and is
    never published by the server surfaces; ``code`` is sanitized
    here so no consumer can republish daemon-controlled text.
    """

    def __init__(self, code: object, message: str) -> None:
        super().__init__(message)
        self.code = stable_bridge_error_code(code)


def _validate_effect(result: dict[str, object], capability: str) -> None:
    """Validate the E03-T08 effect block when present (shape + kind
    pairing with the capability). A malformed effect is a malformed
    response: the client fails closed instead of handing the caller
    an effect the journal cannot trust. Read-only capabilities never
    carry an effect."""
    effect = result.get("effect")
    if effect is None:
        return
    if not isinstance(effect, dict):
        raise BridgeClientError("malformed_response", "effect must be an object")
    problem = validate_effect_shape(effect)
    if problem is not None:
        raise BridgeClientError("malformed_response", f"malformed effect: {problem}")
    expected_kind = EFFECT_KINDS.get(capability)
    if expected_kind is None:
        raise BridgeClientError(
            "malformed_response", f"read-only capability {capability} must not carry an effect"
        )
    if effect.get("kind") != expected_kind:
        raise BridgeClientError(
            "malformed_response",
            f"effect kind {effect.get('kind')!r} does not match {capability}",
        )


def call(
    socket_path: Path,
    capability: str,
    *,
    timeout: float | None = None,
    request_id: str | None = None,
    principal_id: str | None = None,
    run_id: str | None = None,
    params: dict[str, object] | None = None,
) -> dict[str, object]:
    """Send one capability request and return its result object.

    ``timeout=None`` uses the per-capability deadline shared with the
    daemon (``host_bridge.protocol.capability_deadline``) so the two
    sides stay aligned.
    """
    effective_timeout = timeout if timeout is not None else capability_deadline(capability)
    rid = request_id if request_id is not None else uuid.uuid4().hex
    deadline = time.monotonic() + effective_timeout
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(effective_timeout)
            conn.connect(str(socket_path))
            conn.sendall(
                encode_request(
                    capability,
                    request_id=rid,
                    principal_id=principal_id,
                    run_id=run_id,
                    params=params,
                )
            )
            # This client sends exactly one request. Signal EOF early so
            # the daemon can settle the connection without waiting for the
            # caller to return (especially on the STOP/liveness reserve).
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                # A peer may already have answered and closed. Still read
                # any buffered response rather than erase a valid result.
                pass
            with conn.makefile("rb") as reader:
                frame = read_frame(reader)
                if frame is not None:
                    # In the current daemon EOF and reservation release
                    # share one admission lock. Wait only within the
                    # original call budget; a slow/legacy peer may not
                    # close promptly. A cleanup-only timeout/reset cannot
                    # erase the response we already received, and no
                    # operation is repeated.
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        try:
                            conn.settimeout(remaining)
                            reader.read(1)
                        except OSError:
                            pass
    except TimeoutError as exc:
        raise BridgeClientError(
            "request_timeout", "bridge did not answer within the timeout"
        ) from exc
    except FrameTooLargeError as exc:
        raise BridgeClientError(
            "malformed_response", "bridge response exceeds the frame limit"
        ) from exc
    except (BrokenPipeError, ConnectionResetError) as exc:
        raise BridgeClientError(
            "connection_closed", "bridge closed the connection without a response"
        ) from exc
    if frame is None:
        raise BridgeClientError(
            "connection_closed", "bridge closed the connection without a response"
        )
    try:
        payload = json.loads(frame.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BridgeClientError("malformed_response", "bridge response is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise BridgeClientError("malformed_response", "bridge response must be a JSON object")
    version = payload.get("version")
    if isinstance(version, bool) or version != PROTOCOL_VERSION:
        raise BridgeClientError(
            "malformed_response", f"bridge response carries unsupported version: {version!r}"
        )
    response_rid = payload.get("request_id")
    if response_rid != rid:
        error = payload.get("error")
        if response_rid is None and payload.get("ok") is False and isinstance(error, dict):
            code = error.get("code")
            if isinstance(code, str) and code in _PRE_ID_ERROR_CODES:
                # The daemon rejected the frame before an ID could be
                # extracted (or the ID itself was invalid), so there is
                # nothing to correlate; surface the typed error instead
                # of masking it as a correlation failure.
                message = error.get("message")
                raise BridgeClientError(
                    code,
                    message if isinstance(message, str) else "bridge rejected the request",
                )
        raise BridgeClientError(
            "malformed_response", "bridge response request_id does not match the request"
        )
    if payload.get("ok") is True:
        result = payload.get("result")
        if not isinstance(result, dict):
            raise BridgeClientError("malformed_response", "bridge result must be a JSON object")
        _validate_effect(result, capability)
        return result
    error = payload.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        message = error.get("message")
        # The constructor collapses any unregistered wire code to
        # ``bridge_error``; no second validation here.
        raise BridgeClientError(
            code,
            message if isinstance(message, str) else "bridge returned an error",
        )
    raise BridgeClientError("malformed_response", "bridge response carries no result or error")


def ping(socket_path: Path, *, timeout: float | None = None) -> dict[str, object]:
    return call(socket_path, CAPABILITY_PING, timeout=timeout)


def version(socket_path: Path, *, timeout: float | None = None) -> dict[str, object]:
    return call(socket_path, CAPABILITY_VERSION, timeout=timeout)


def capabilities(socket_path: Path, *, timeout: float | None = None) -> list[str]:
    result = call(socket_path, CAPABILITY_CAPABILITIES, timeout=timeout)
    raw = result.get("capabilities")
    if not isinstance(raw, list):
        raise BridgeClientError("malformed_response", "capabilities must be a list of strings")
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise BridgeClientError("malformed_response", "capabilities must be a list of strings")
        names.append(item)
    return names


def roots(socket_path: Path, *, timeout: float | None = None) -> list[dict[str, object]]:
    """Approved filesystem roots as ``{id, mode}`` (host paths never leak)."""
    result = call(socket_path, CAPABILITY_CAPABILITIES, timeout=timeout)
    raw = result.get("roots")
    if not isinstance(raw, list):
        raise BridgeClientError("malformed_response", "roots must be a list")
    entries: list[dict[str, object]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise BridgeClientError("malformed_response", "roots must be a list of objects")
        entries.append(item)
    return entries


def stop(
    socket_path: Path,
    run_id: str,
    *,
    principal_id: str | None = None,
    timeout: float | None = None,
) -> dict[str, object]:
    """Kill every non-final process bound to one run (E03-T06).

    The ownership key is (principal_id, run_id); the principal
    goes in the envelope, the run id in the params — exactly
    where the daemon reads them.
    """
    return call(
        socket_path,
        CAPABILITY_PROCESS_STOP,
        principal_id=principal_id,
        run_id=run_id,
        params={"run_id": run_id},
        timeout=timeout,
    )


def service_status(socket_path: Path, *, timeout: float | None = None) -> dict[str, object]:
    """Read-only daemon + systemd unit state (E03-T07)."""
    return call(socket_path, CAPABILITY_DIAG_SERVICE_STATUS, timeout=timeout)


def process_list(
    socket_path: Path,
    run_id: str | None = None,
    *,
    principal_id: str | None = None,
    all_principals: bool = False,
    timeout: float | None = None,
) -> dict[str, object]:
    """Read-only process listing (E03-T07, scoped E03-T11).

    Principal-scoped by default (fail-closed at the daemon):
    without ``run_id`` every record of ``principal_id`` (all its
    runs) is returned; with ``run_id``, only the processes bound
    to the (principal_id, run_id) ownership pair. The principal
    goes in the envelope, the run id in the params — exactly
    where the daemon reads them (same shape as ``stop``). A
    request with no principal is refused by the daemon
    (``principal_required``) unless ``all_principals=True`` asks
    for the whole registry via the explicit ``scope="all"``
    marker — that global listing is for a trusted context only.
    The server-side caller must take principal/scope from its
    trusted run context, never from model arguments: envelope
    attribution is not authentication (ADR-0013 §4,
    DEC-E03-T11-ARCH-001 Q2). ``all_principals`` together with
    ``run_id`` is ambiguous and the daemon rejects it
    (``invalid_params``). The result carries ``processes``,
    ``count`` (total matching) and ``truncated`` (true when the
    frame budget trimmed it).
    """
    params: dict[str, object] = {}
    if run_id is not None:
        params["run_id"] = run_id
    if all_principals:
        params["scope"] = "all"
    result = call(
        socket_path,
        CAPABILITY_DIAG_PROCESS_LIST,
        principal_id=principal_id,
        run_id=run_id,
        params=params or None,
        timeout=timeout,
    )
    processes = result.get("processes")
    count = result.get("count")
    if not isinstance(processes, list) or not isinstance(count, int) or isinstance(count, bool):
        raise BridgeClientError(
            "malformed_response", "process_list must return a list of processes and a count"
        )
    return result


def disk(
    socket_path: Path, root_id: str | None = None, *, timeout: float | None = None
) -> dict[str, object]:
    """Read-only per-root disk usage (E03-T07)."""
    result = call(
        socket_path,
        CAPABILITY_DIAG_DISK,
        params={"root_id": root_id} if root_id is not None else None,
        timeout=timeout,
    )
    disks = result.get("disks")
    if not isinstance(disks, list):
        raise BridgeClientError("malformed_response", "disk must return a list of roots")
    return result


def host(socket_path: Path, *, timeout: float | None = None) -> dict[str, object]:
    """Read-only host facts (E03-T07)."""
    return call(socket_path, CAPABILITY_DIAG_HOST, timeout=timeout)


def desktop_call(
    socket_path: Path,
    capability: str,
    *,
    params: dict[str, object] | None = None,
    timeout: float | None = None,
    request_id: str | None = None,
    principal_id: str | None = None,
    run_id: str | None = None,
) -> dict[str, object]:
    """One desktop capability call (E03-T10).

    The per-capability timeout comes from the shared deadline
    map (control calls wait on the portal dialog, up to 120 s),
    so callers pass an explicit timeout only to shorten it.
    """
    return call(
        socket_path,
        capability,
        params=params,
        timeout=timeout,
        request_id=request_id,
        principal_id=principal_id,
        run_id=run_id,
    )


def desktop_health(socket_path: Path, *, timeout: float | None = None) -> dict[str, object]:
    """DesktopBackend health (E03-T10): CUL doctor result + availability."""
    return call(socket_path, CAPABILITY_DESKTOP_HEALTH, timeout=timeout)
