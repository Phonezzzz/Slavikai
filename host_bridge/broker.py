"""Closed broker protocol contract for the split boundary (E03-T11).

Design §5.2: in variant 2 the confined worker never spawns. A small
broker process (separate user service, §8.2) is the only spawn
surface — CUL, the allowlisted ``gdbus`` calls, process-profile
spawns, ``systemctl`` operations and ``cgroup.kill`` — reached over a
versioned NDJSON protocol whose capability list is closed and in
which arbitrary argv/env/paths are inexpressible.

Slice 1 shipped this contract as checkable code only; §9.2 adds the
broker process (``host_bridge.broker_server``) and the worker client
(``host_bridge.broker_client``) on top of it. This module itself
still spawns, connects and touches nothing: it is the shared
validation + registry both sides (and the tests) check against. The
broker runs without an OS FS boundary — that exception is named in
the design (§5.4) and the claim, and this module does not pretend
otherwise.

Validation rules that carry the boundary:

- unknown top-level or params fields are typed rejections, so a
  smuggled ``argv``/``env``/``path`` field can never become a command
  argument (same discipline as the bridge protocol);
- ``broker.gdbus`` and ``broker.systemctl`` take an enum command,
  never a destination/method/unit chosen freely — units must carry
  this daemon's namespace prefix, signals are an enum;
- ``broker.cul_spawn`` carries only the pinned-hash expectation from
  config; the broker opens and hashes the binary from its own
  config and the worker verifies the answer. No binary path crosses
  the seam;
- ``broker.process_spawn`` carries a profile id (checked against the
  configured set), the raw bounded slot values, the worker's
  process_id and timeout; the broker re-validates the slot values
  against the profile, assembles argv/env/grants itself and writes
  the helper spec — argv/env/paths are never sent by the worker;
- ``broker.cul_spill_read`` carries only a spill BASENAME plus the
  CUL handle binding: the confined worker has no grant on
  ``$XDG_RUNTIME_DIR/computer-use-linux/trees`` (§9.3 owner-live
  2026-12-19: the spill read failed under confinement and the tree
  stayed truncated), so the broker — which already relays the CUL
  stdio frames — records the spill names CUL itself announced for
  that handle and reads back ONLY a recorded name. No path crosses
  the seam, the worker FS boundary does not widen, and a name the
  broker never saw in this handle's CUL answers is a typed refusal;
- STOP is generation-bound: a kill is accepted only for the current
  generation of a handle, a repeated STOP is idempotent, and a stale
  generation is a typed rejection, not a kill of the new incarnation.
  That binds every kill primitive, not only ``broker.handle_stop``:
  ``kill_scope``/``broker.cgroup_kill`` naming a unit owned by a live
  handle must carry that handle's id + current generation; a
  name-only kill is accepted only for an orphan scope with no live
  owner (the startup sweep after a broker restart, when no registry
  survives to name a generation). A supplied binding is always
  validated, including on the read-only ``show_*`` probes the worker
  uses to confirm settlement.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

BROKER_PROTOCOL_VERSION: Final[int] = 1

_MAX_ID_CHARS: Final[int] = 128
_MAX_SLOT_VALUES: Final[int] = 64  # == process MAX_ARGS
_MAX_SLOT_VALUE_CHARS: Final[int] = 4096
# One MCP frame worker->CUL. The bridge request frame is 64 KiB, but
# json.dumps ensure_ascii expands non-ASCII text up to x6 in the MCP
# frame (type_text), so the cap leaves headroom above that expansion
# while still bounding a misbehaving worker.
_MAX_STDIO_PAYLOAD_BYTES: Final[int] = 1024 * 1024
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_OBJECT_REF_RE: Final[re.Pattern[str]] = re.compile(r"^:[0-9]+\.[0-9]+(?:/[A-Za-z0-9_]+)+$")
_UNIT_SUFFIX: Final[str] = ".scope"
_UNIT_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.\-]+$")
# Spill basename only: no slash, no leading dot, bounded, .json.
# The ".." substring is refused separately in validation (the regex
# alone would admit "a..json", harmless as a basename but refused
# anyway so no traversal-shaped name ever reaches the broker).
SPILL_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}\.json$")


class BrokerError(Exception):
    """Typed broker-protocol rejection; ``code`` is the wire code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class BrokerCapability(StrEnum):
    CUL_SPAWN = "broker.cul_spawn"
    CUL_STDIO = "broker.cul_stdio"
    # Spill relay (§9.3 fix-pass): read back one CUL tree spill file
    # the broker recorded from this handle's own CUL answers.
    CUL_SPILL_READ = "broker.cul_spill_read"
    GDBUS = "broker.gdbus"
    PROCESS_SPAWN = "broker.process_spawn"
    SYSTEMCTL = "broker.systemctl"
    CGROUP_KILL = "broker.cgroup_kill"
    # STOP primitive (§5.2): generation-bound kill of a broker handle.
    HANDLE_STOP = "broker.handle_stop"
    LIVE_HANDLES = "broker.live_handles"
    # Worker startup liveness/version check (§5.2 lifecycle).
    HELLO = "broker.hello"
    # Enforcement probe runs in the broker (it owns the real spawner);
    # the worker only receives the typed result.
    PROCESS_PROBE = "broker.process_probe"


# Closed set of indicator tools the service may announce before
# dispatch (§9.3): exactly the control ops' pill names. The announce
# carries agent (from broker config, never the worker) + one of
# these tools — no text/keys/coords can cross the seam, so a
# compromised worker cannot put arbitrary text on the Owner's screen
# or spoof another agent.
INDICATOR_ANNOUNCE_TOOLS: Final[frozenset[str]] = frozenset(
    {"activate_window", "click", "set_text", "type_text", "press_key"}
)


class GdbusCommand(StrEnum):
    """The allowlisted gdbus/indicator calls of today's daemon.

    ``atspi_role`` needs an object reference (``:bus/path``); the
    AT-SPI bus address itself never crosses the seam — the broker
    resolves and caches it via ``atspi_bus_address``.
    ``indicator_announce`` needs a ``tool`` from
    INDICATOR_ANNOUNCE_TOOLS; the broker shows the pill through the
    upstream indicator helper (agent from its own config).
    """

    ATSPI_BUS_ADDRESS = "atspi_bus_address"
    ATSPI_ROLE = "atspi_role"
    INDICATOR_STATE = "indicator_state"
    INDICATOR_ANNOUNCE = "indicator_announce"


class SystemctlOperation(StrEnum):
    LIST_BRIDGE_SCOPES = "list_bridge_scopes"
    SHOW_CONTROL_GROUP = "show_control_group"
    SHOW_LOAD_ACTIVE = "show_load_active"
    KILL_SCOPE = "kill_scope"


class KillSignal(StrEnum):
    SIGTERM = "SIGTERM"
    SIGKILL = "SIGKILL"


@dataclass(frozen=True)
class BrokerRequest:
    """One validated broker request; params are already typed."""

    request_id: str
    capability: BrokerCapability
    params: Mapping[str, object]


def _invalid(message: str) -> BrokerError:
    return BrokerError("invalid_params", message)


def _check_fields(params: Mapping[str, object], allowed: frozenset[str]) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        shown = ", ".join(name[:64] for name in unknown[:8])
        raise BrokerError("unknown_field", f"unknown params field(s): {shown}")


def _bounded_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_ID_CHARS:
        raise _invalid(f"params.{name} must be a non-empty string")
    if "\x00" in value:
        raise _invalid(f"params.{name} must not contain NUL")
    return value


# Attribution ids keep the outer bridge contract limit
# (MAX_ATTRIBUTION_CHARS = 256 in host_bridge.protocol): a request
# the worker accepted must not become invalid at the broker seam.
_MAX_ATTRIBUTION_CHARS: Final[int] = 256


def _optional_id(params: Mapping[str, object], name: str) -> str | None:
    value = params.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > _MAX_ATTRIBUTION_CHARS:
        raise _invalid(f"params.{name} must be a non-empty string")
    if "\x00" in value:
        raise _invalid(f"params.{name} must not contain NUL")
    return value


def _generation(params: Mapping[str, object]) -> int:
    value = params.get("generation")
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise _invalid("params.generation must be a positive integer")
    return value


def _optional_handle_binding(params: Mapping[str, object]) -> None:
    """Validate an optional (handle_id, generation) pair: both or neither.

    The pair binds a unit-addressed primitive to the broker handle
    that owns the unit (§5.2 generation binding). Half a binding is
    malformed, never a weaker check.
    """
    if ("handle_id" in params) != ("generation" in params):
        raise _invalid("params.handle_id and params.generation must be sent together")
    if "handle_id" in params:
        _bounded_id(params.get("handle_id"), "handle_id")
        _generation(params)


def unit_namespace_prefix(namespace: str) -> str:
    """Scope-unit prefix of one daemon namespace (see process.py)."""
    return f"slavikai-bridge-{namespace}-"


def _check_unit_name(value: object, *, namespace: str) -> str:
    unit = _bounded_id(value, "unit_name")
    prefix = unit_namespace_prefix(namespace)
    if (
        not unit.startswith(prefix)
        or not unit.endswith(_UNIT_SUFFIX)
        or len(unit) <= len(prefix) + len(_UNIT_SUFFIX)
        or not _UNIT_CHARS_RE.match(unit)
    ):
        raise BrokerError(
            "unit_outside_namespace",
            "unit_name must be a bridge scope of this daemon namespace",
        )
    return unit


def validate_broker_request(
    payload: object,
    *,
    unit_namespace: str,
    pinned_cul_sha256: str | None = None,
    known_profile_ids: Collection[str] = (),
) -> BrokerRequest:
    """Validate one decoded NDJSON frame against the closed contract.

    ``unit_namespace`` binds systemctl/cgroup operations to this
    daemon's scopes; ``pinned_cul_sha256`` (when configured) is the
    only hash a ``cul_spawn`` may expect; ``known_profile_ids`` is
    the configured profile set a ``process_spawn`` may name.
    """
    if not isinstance(payload, dict):
        raise BrokerError("malformed_request", "broker request must be a JSON object")
    unknown = sorted(set(payload) - {"version", "request_id", "capability", "params"})
    if unknown:
        shown = ", ".join(name[:64] for name in unknown[:8])
        raise BrokerError("unknown_field", f"unknown field(s): {shown}")
    if payload.get("version") != BROKER_PROTOCOL_VERSION:
        raise BrokerError("unsupported_version", "broker protocol version must be 1")
    request_id = payload.get("request_id")
    if not isinstance(request_id, str) or not request_id or len(request_id) > _MAX_ID_CHARS:
        raise BrokerError("invalid_request_id", "request_id must be a non-empty string")
    raw_capability = payload.get("capability")
    try:
        capability = BrokerCapability(raw_capability if isinstance(raw_capability, str) else "")
    except ValueError:
        raise BrokerError(
            "unknown_capability", f"unknown broker capability: {raw_capability!r:.64}"
        ) from None
    raw_params = payload.get("params", {})
    if not isinstance(raw_params, dict):
        raise _invalid("params must be an object")
    params: dict[str, object] = dict(raw_params)

    if capability is BrokerCapability.CUL_SPAWN:
        _check_fields(
            params,
            frozenset({"expected_sha256", "principal_id", "run_id", "for_read"}),
        )
        for_read = params.get("for_read", False)
        if not isinstance(for_read, bool):
            raise _invalid("params.for_read must be a boolean")
        params["for_read"] = for_read
        expected = params.get("expected_sha256")
        if not isinstance(expected, str) or not _SHA256_RE.match(expected):
            raise _invalid("params.expected_sha256 must be a lowercase SHA-256 hex digest")
        if pinned_cul_sha256 is not None and expected != pinned_cul_sha256:
            raise BrokerError(
                "pinned_hash_mismatch",
                "cul_spawn expected_sha256 does not match the pinned hash",
            )
        _optional_id(params, "principal_id")
        _optional_id(params, "run_id")
    elif capability is BrokerCapability.CUL_STDIO:
        _check_fields(params, frozenset({"handle_id", "generation", "payload"}))
        _bounded_id(params.get("handle_id"), "handle_id")
        _generation(params)
        frame = params.get("payload")
        if not isinstance(frame, dict):
            raise _invalid("params.payload must be an object (one MCP frame)")
        try:
            size = len(json.dumps(frame).encode("utf-8"))
        except (TypeError, ValueError, RecursionError) as exc:
            raise _invalid("params.payload must be JSON-serializable") from exc
        if size > _MAX_STDIO_PAYLOAD_BYTES:
            raise BrokerError("frame_too_large", "cul_stdio payload exceeds the frame budget")
    elif capability is BrokerCapability.CUL_SPILL_READ:
        _check_fields(params, frozenset({"handle_id", "generation", "spill_name"}))
        _bounded_id(params.get("handle_id"), "handle_id")
        _generation(params)
        spill_name = params.get("spill_name")
        if (
            not isinstance(spill_name, str)
            or ".." in spill_name
            or not SPILL_NAME_RE.match(spill_name)
        ):
            raise _invalid("params.spill_name must be a spill file basename")
    elif capability is BrokerCapability.GDBUS:
        _check_fields(params, frozenset({"command", "object_ref", "tool"}))
        raw_command = params.get("command")
        try:
            command = GdbusCommand(raw_command if isinstance(raw_command, str) else "")
        except ValueError:
            raise _invalid("params.command must be an allowlisted gdbus command") from None
        params["command"] = command.value
        if command is GdbusCommand.ATSPI_ROLE:
            ref = params.get("object_ref")
            if (
                not isinstance(ref, str)
                or len(ref) > _MAX_ID_CHARS * 2
                or not _OBJECT_REF_RE.match(ref)
            ):
                raise _invalid("params.object_ref must be an AT-SPI object reference")
        elif "object_ref" in params:
            raise _invalid("params.object_ref is only valid for atspi_role")
        if command is GdbusCommand.INDICATOR_ANNOUNCE:
            if params.get("tool") not in INDICATOR_ANNOUNCE_TOOLS:
                raise _invalid("params.tool must be an allowlisted indicator announce tool")
        elif "tool" in params:
            raise _invalid("params.tool is only valid for indicator_announce")
    elif capability is BrokerCapability.PROCESS_SPAWN:
        _check_fields(
            params,
            frozenset(
                {
                    "profile_id",
                    "slot_values",
                    "principal_id",
                    "run_id",
                    "process_id",
                    "timeout_s",
                }
            ),
        )
        process_id = params.get("process_id")
        if (
            not isinstance(process_id, str)
            or len(process_id) != 32
            or any(c not in "0123456789abcdef" for c in process_id)
        ):
            raise _invalid("params.process_id must be a 32-char lowercase hex id")
        timeout_s = params.get("timeout_s")
        if (
            not isinstance(timeout_s, int)
            or isinstance(timeout_s, bool)
            or not 1 <= timeout_s <= 120
        ):
            raise _invalid("params.timeout_s must be an integer in 1..120")
        profile_id = _bounded_id(params.get("profile_id"), "profile_id")
        if profile_id not in known_profile_ids:
            raise BrokerError("unknown_profile", f"unknown process profile: {profile_id!r}")
        slot_values = params.get("slot_values", [])
        if not isinstance(slot_values, list) or len(slot_values) > _MAX_SLOT_VALUES:
            raise _invalid("params.slot_values must be a bounded list of strings")
        for value in slot_values:
            if not isinstance(value, str) or len(value) > _MAX_SLOT_VALUE_CHARS or "\x00" in value:
                raise _invalid("params.slot_values entries must be bounded strings")
        _optional_id(params, "principal_id")
        _optional_id(params, "run_id")
    elif capability is BrokerCapability.SYSTEMCTL:
        _check_fields(
            params,
            frozenset({"operation", "unit_name", "signal", "handle_id", "generation"}),
        )
        raw_operation = params.get("operation")
        try:
            operation = SystemctlOperation(raw_operation if isinstance(raw_operation, str) else "")
        except ValueError:
            raise _invalid("params.operation must be an allowlisted systemctl operation") from None
        params["operation"] = operation.value
        if operation is SystemctlOperation.LIST_BRIDGE_SCOPES:
            if any(field in params for field in ("unit_name", "signal", "handle_id", "generation")):
                raise _invalid("list_bridge_scopes takes no unit_name or signal")
        else:
            _check_unit_name(params.get("unit_name"), namespace=unit_namespace)
            _optional_handle_binding(params)
            if operation is SystemctlOperation.KILL_SCOPE:
                raw_signal = params.get("signal")
                try:
                    signal = KillSignal(raw_signal if isinstance(raw_signal, str) else "")
                except ValueError:
                    raise _invalid("params.signal must be SIGTERM or SIGKILL") from None
                params["signal"] = signal.value
            elif "signal" in params:
                raise _invalid("params.signal is only valid for kill_scope")
    elif capability is BrokerCapability.CGROUP_KILL:
        _check_fields(params, frozenset({"unit_name", "handle_id", "generation"}))
        _check_unit_name(params.get("unit_name"), namespace=unit_namespace)
        _optional_handle_binding(params)
    elif capability is BrokerCapability.HANDLE_STOP:
        _check_fields(params, frozenset({"handle_id", "generation"}))
        _bounded_id(params.get("handle_id"), "handle_id")
        _generation(params)
    elif capability in (
        BrokerCapability.LIVE_HANDLES,
        BrokerCapability.HELLO,
        BrokerCapability.PROCESS_PROBE,
    ):
        _check_fields(params, frozenset())
    return BrokerRequest(request_id=request_id, capability=capability, params=params)


# --- handle registry: generation binding + restart reconciliation -------


class HandleKind(StrEnum):
    CUL = "cul"
    PROCESS = "process"


@dataclass
class BrokerHandle:
    """One live (or stopped) broker child with its STOP binding."""

    handle_id: str
    kind: HandleKind
    generation: int
    principal_id: str | None
    run_id: str | None
    unit_name: str | None
    spawned_at: float
    # STOP requested vs settlement confirmed are separate facts
    # (§5.2): an unconfirmed stop keeps the handle live for
    # reconciliation and keeps its binding occupied; only a
    # confirmed kill (or observed exit) frees it.
    stop_requested: bool = False
    stopped: bool = False

    def describe(self) -> dict[str, object]:
        return {
            "handle_id": self.handle_id,
            "kind": self.kind.value,
            "generation": self.generation,
            "principal_id": self.principal_id,
            "run_id": self.run_id,
            "unit_name": self.unit_name,
            "spawned_at": self.spawned_at,
        }


@dataclass(frozen=True)
class StopOutcome:
    handle_id: str
    generation: int
    already_stopped: bool


@dataclass(frozen=True)
class ReconcileAction:
    """One live_handles entry's restart decision (§5.2)."""

    handle_id: str
    generation: int
    action: str  # "restore" | "terminate"
    reason: str


@dataclass
class BrokerHandleRegistry:
    """Broker-side registry of live children and their generations.

    A binding is ``(kind, principal_id, run_id)``. A second live
    handle for the same attributed binding is refused — a restarted
    worker must reconcile ``live_handles`` before new spawn work, so
    two CUL backends never stand beside each other. Generation
    increments per binding incarnation; STOP names the generation it
    means and a stale one is rejected.
    """

    _handles: dict[str, BrokerHandle] = field(default_factory=dict)
    _generations: dict[tuple[str, str | None, str | None], int] = field(default_factory=dict)
    # The broker serves requests from multiple threads; the
    # conflict check + generation increment in register and the
    # stopped-flag transition in stop are check-then-act sequences
    # that must be atomic (Gemini review, PR #413).
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def register(
        self,
        kind: HandleKind,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
        unit_name: str | None = None,
        now: float | None = None,
    ) -> BrokerHandle:
        # A plain string kind (dynamic reconstruction across the
        # seam) must not bypass the conflict check via identity
        # comparison; coerce to the enum or refuse typed.
        if not isinstance(kind, HandleKind):
            try:
                kind = HandleKind(kind)
            except (ValueError, TypeError):
                raise BrokerError(
                    "invalid_handle_kind", f"unknown handle kind: {kind!r:.64}"
                ) from None
        with self._lock:
            return self._register_locked(
                kind,
                principal_id=principal_id,
                run_id=run_id,
                unit_name=unit_name,
                now=now,
            )

    def _register_locked(
        self,
        kind: HandleKind,
        *,
        principal_id: str | None,
        run_id: str | None,
        unit_name: str | None,
        now: float | None,
    ) -> BrokerHandle:
        # The one-live-handle-per-binding rule is the CUL rule (a
        # second backend beside the old one). Process profiles may
        # run several processes in one run (MAX_RUNNING_PROCESSES in
        # the worker), so PROCESS handles are identified by their
        # process_id/unit, not by the run binding.
        if kind is HandleKind.CUL and (principal_id is not None or run_id is not None):
            for handle in self._handles.values():
                if (
                    not handle.stopped
                    and handle.kind == kind
                    and handle.principal_id == principal_id
                    and handle.run_id == run_id
                ):
                    raise BrokerError(
                        "handle_conflict",
                        "a live handle already exists for this binding; "
                        "reconcile live_handles before spawning again",
                    )
        key = (kind.value, principal_id, run_id)
        generation = self._generations.get(key, 0) + 1
        self._generations[key] = generation
        handle = BrokerHandle(
            handle_id=uuid.uuid4().hex,
            kind=kind,
            generation=generation,
            principal_id=principal_id,
            run_id=run_id,
            unit_name=unit_name,
            spawned_at=time.time() if now is None else now,
        )
        self._handles[handle.handle_id] = handle
        return handle

    def stop(self, handle_id: str, generation: int) -> StopOutcome:
        with self._lock:
            return self._stop_locked(handle_id, generation)

    def _stop_locked(self, handle_id: str, generation: int) -> StopOutcome:
        handle = self._handles.get(handle_id)
        if handle is None:
            raise BrokerError("unknown_handle", f"unknown broker handle: {handle_id!r:.64}")
        if generation != handle.generation:
            raise BrokerError(
                "stale_generation",
                "STOP names a stale generation; the current incarnation "
                "is not killed by an old binding",
            )
        already = handle.stop_requested or handle.stopped
        handle.stop_requested = True
        return StopOutcome(
            handle_id=handle.handle_id,
            generation=handle.generation,
            already_stopped=already,
        )

    def lookup(self, handle_id: str) -> BrokerHandle | None:
        with self._lock:
            return self._handles.get(handle_id)

    def check_unit_binding(
        self,
        unit_name: str,
        handle_id: object,
        generation: object,
        *,
        require_for_live: bool,
    ) -> BrokerHandle | None:
        """Generation check for a unit-addressed primitive (§5.2).

        A kill (``require_for_live``) of a unit owned by a live handle
        is accepted only with that handle's id + current generation:
        addressing the unit by name alone must never kill the current
        incarnation on a stale binding's behalf. Name-only remains
        valid for an orphan scope with no live owner — the startup
        sweep after a broker restart, when the registry that held
        the generation is gone — and for a scope whose owner already
        settled (idempotent cleanup). A supplied binding is always
        validated: unknown handle, a handle owning a different unit,
        a stale generation, or a settled binding superseded by a new
        live owner of the same unit are typed rejections.
        """
        with self._lock:
            live_owner = next(
                (
                    handle
                    for handle in self._handles.values()
                    if handle.unit_name == unit_name and not handle.stopped
                ),
                None,
            )
            if handle_id is None and generation is None:
                if require_for_live and live_owner is not None:
                    raise BrokerError(
                        "generation_required",
                        "kill of a live broker handle's unit must name "
                        "its handle_id and current generation",
                    )
                return live_owner
            handle = self._handles.get(handle_id) if isinstance(handle_id, str) else None
            if handle is None:
                raise BrokerError("unknown_handle", f"unknown broker handle: {handle_id!r:.64}")
            if handle.unit_name != unit_name:
                raise BrokerError(
                    "handle_unit_mismatch",
                    "the named handle does not own the named unit",
                )
            if generation != handle.generation:
                raise BrokerError(
                    "stale_generation",
                    "kill names a stale generation; the current "
                    "incarnation is not killed by an old binding",
                )
            if handle.stopped and live_owner is not None and live_owner is not handle:
                raise BrokerError(
                    "stale_generation",
                    "the named binding already settled and a new "
                    "incarnation owns the unit; it is not killed by "
                    "the old binding",
                )
            return handle

    def confirm_stopped(self, handle_id: str) -> None:
        """Mark settlement confirmed: the handle leaves live_handles
        and its binding is freed for a new incarnation."""
        with self._lock:
            handle = self._handles.get(handle_id)
            if handle is not None:
                handle.stop_requested = True
                handle.stopped = True

    def note_exited(self, handle_id: str) -> None:
        """Mark a handle whose child exited on its own as stopped.

        ``live_handles`` then excludes it and a later STOP is the
        idempotent already-stopped outcome, never a kill of a
        recycled pid/group.
        """
        with self._lock:
            handle = self._handles.get(handle_id)
            if handle is not None:
                handle.stopped = True

    def live_handles(self) -> tuple[dict[str, object], ...]:
        """Wire description of every not-yet-stopped handle."""
        with self._lock:
            return tuple(
                handle.describe() for handle in self._handles.values() if not handle.stopped
            )


def reconcile_live_handles(
    live: Iterable[Mapping[str, object]],
    *,
    known_bindings: Collection[tuple[str | None, str | None]],
) -> tuple[ReconcileAction, ...]:
    """Plan worker-restart reconciliation of broker live handles.

    A handle whose ``(principal_id, run_id)`` binding the new worker
    knows is restored into its registry (STOP addressable again);
    anything else — unknown binding, or no binding at all — is
    terminated confirmedly before new desktop/process work is
    admitted. Malformed entries are typed rejections, never skipped:
    an unparseable live child is exactly the one that must not be
    forgotten.
    """
    known = set(known_bindings)
    actions: list[ReconcileAction] = []
    for entry in live:
        if not isinstance(entry, Mapping):
            raise BrokerError("malformed_handle", "live handle entry is not an object")
        handle_id = entry.get("handle_id")
        generation = entry.get("generation")
        if not isinstance(handle_id, str) or not handle_id:
            raise BrokerError("malformed_handle", "live handle entry has no handle_id")
        if not isinstance(generation, int) or isinstance(generation, bool) or generation < 1:
            raise BrokerError("malformed_handle", "live handle entry has no generation")
        principal_id = entry.get("principal_id")
        run_id = entry.get("run_id")
        if principal_id is not None and not isinstance(principal_id, str):
            raise BrokerError("malformed_handle", "live handle principal_id is invalid")
        if run_id is not None and not isinstance(run_id, str):
            raise BrokerError("malformed_handle", "live handle run_id is invalid")
        if principal_id is None and run_id is None:
            actions.append(
                ReconcileAction(handle_id, generation, "terminate", "no binding recorded")
            )
        elif (principal_id, run_id) in known:
            actions.append(
                ReconcileAction(handle_id, generation, "restore", "binding known to worker")
            )
        else:
            actions.append(
                ReconcileAction(handle_id, generation, "terminate", "binding unknown to worker")
            )
    return tuple(actions)


def roots_digest(
    roots: Iterable[tuple[str, str, str]],
    write_excluded: Iterable[str],
) -> str:
    """Digest of the FS policy process grants are computed from.

    Roots (id, canonical path, mode) and write-excluded prefixes
    decide cwd and grants broker-side; a one-sided restart after a
    root/mode/exclusion change must mismatch, not silently keep the
    old grants.
    """
    canonical = {
        "roots": sorted([list(root) for root in roots]),
        "write_excluded": sorted(write_excluded),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


def broker_config_digest(
    profiles_digest_hex: str,
    *,
    desktop_binary: str | None,
    desktop_sha256: str | None,
    roots_digest_hex: str = "",
) -> str:
    """Digest binding worker and broker to the same spawn config.

    Both sides load the owner config independently; the worker
    verifies the broker's digest at connect so a one-sided restart
    after a profile/desktop change refuses instead of executing a
    stale definition.
    """
    desktop = (
        None if desktop_binary is None else {"binary": desktop_binary, "sha256": desktop_sha256}
    )
    return hashlib.sha256(
        json.dumps(
            {
                "profiles": profiles_digest_hex,
                "desktop": desktop,
                "roots": roots_digest_hex,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


__all__ = [
    "BROKER_PROTOCOL_VERSION",
    "BrokerCapability",
    "BrokerError",
    "BrokerHandle",
    "BrokerHandleRegistry",
    "BrokerRequest",
    "SPILL_NAME_RE",
    "broker_config_digest",
    "roots_digest",
    "GdbusCommand",
    "INDICATOR_ANNOUNCE_TOOLS",
    "HandleKind",
    "KillSignal",
    "ReconcileAction",
    "StopOutcome",
    "SystemctlOperation",
    "reconcile_live_handles",
    "unit_namespace_prefix",
    "validate_broker_request",
]
