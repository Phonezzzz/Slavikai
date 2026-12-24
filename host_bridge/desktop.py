"""Hybrid DesktopBackend (E03-T10, ADR-0013 §6 + schema rev.3).

Semantic AT-SPI + visual screenshot/coordinate control via the EXISTING
pinned CUL backend (v0.7.62) inside the Owner Host Bridge, behind
ToolGateway (permissions, audit, STOP). The daemon-side contract is the
schema (``~/workspace/slavikai-e03-t10/t10-schema-proposal.md`` rev.3,
implementation fixes for gates 5/7 + source re-verification F1-F6).

Design points (schema §4.1-§4.12, ADR-0013 amendment ADR-A1..ADR-A14):

- One fresh CUL subprocess per run (portal session cache dies with the
  process, ``server.rs:7055``); the daemon owns its lifecycle and kills
  the whole tree on STOP/timeout (SIGTERM then SIGKILL, 4 s discipline
  as T06). A run whose CUL process was stopped refuses further control
  calls (``run_stopped``).
- Route enforcement is PRE-DISPATCH: env pins at spawn + the daemon's
  own ``XDG_SESSION_TYPE=wayland`` assert (a daemon not running as a
  service does not offer ``desktop.control``) + the target window's
  ``client_type`` (gate 1: portal-routed ops require a Wayland window;
  ``x11``/``unknown`` is refused, never attempted). Post-action route
  assertion is a detector only: route is message text, never a
  structured field (``PointerRoute`` is internal-only, ``server.rs:353``,
  never serialized; only ``BackgroundReport.route`` is structured).
- Two-phase grant -> re-check -> dispatch is IMPOSSIBLE via MCP (gate 2,
  verified 2026-12-02: no tool starts/inspects a portal session without
  sending input). Enforcement is: fresh pre-dispatch checks immediately
  before the call, CUL's in-call exact-focus verification (asserted from
  the result), and daemon post-action re-observation (§4.9) with
  UNVERIFIED + run stop on window change. The residual "dialog in the
  gap" (§4.10 p.6) stays disclosed.
- Screenshot bytes never ride a bridge frame (64 KiB limit): the daemon
  writes them to a file inside an allowed root and returns metadata
  (``ScreenshotMeta`` + root_id/relative path). Screenshot bytes never
  enter the effect journal.
- Read-audit is metadata-only: effects and observations carry app/window/
  snapshot/screenshot ids, coordinates, scale, route — never element
  names, window titles, typed text, or screenshot bytes.
- Visual-only mode (no accessibility tree): clicks only. Text input
  without a tree is forbidden, and ``press_key`` is NOT a backdoor for
  it (gate 6): in visual-only mode ``press_key`` is refused, and with a
  tree it checks the focused element for password state first.
- Password fields (AT-SPI role ``password text``) and elevation dialogs
  are a hard deny on both layers (test A19). The backend rewrites the
  role of a text-ish node from the AT-SPI enum (GetRole == 40,
  Atspi.Role.PASSWORD_TEXT) before the service ever sees the tree
  (cul_mcp._enrich_password_roles, verified live 2026-12-02) — the
  enum is ground truth where a toolkit's tree name hides the
  password-ness; the service additionally matches any role name
  containing "password".
- Semantic click binds the element by identity and action (live A2
  2026-12-02): the observed snapshot stores each node's ``object_ref``
  (stable across snapshots — probe 2026-12-02: 85/85 refs common, 0
  moved); ``click``/``set_text`` refuse ``stale_snapshot`` when the
  fresh node at the same index carries a different ``object_ref`` —
  an index alone can name a different element after the tree floats.
  ``click`` additionally refuses ``no_atspi_action`` unless the fresh
  node's FIRST action is click/press/toggle (CUL's own rule,
  ``server.rs:10482``/``:10496``): otherwise CUL falls through to a
  pointer click at the element's center, and a semantic click must
  never become a pointer click.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import socket
import stat
import subprocess
import threading
import time
import typing
import uuid
import weakref
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Protocol

from core.desktop_security import DesktopPathSecurity
from host_bridge.broker import INDICATOR_ANNOUNCE_TOOLS
from host_bridge.broker_client import BrokerClient
from host_bridge.effect import EffectEmitter
from host_bridge.fs import (
    CancelToken,
    FsError,
    RootsRegistry,
    _bool_param,
    _check_params,
    _int_param,
    _str_param,
    compute_builtin_exclusions,
    is_slavikai_checkout,
)
from host_bridge.protocol import (
    CAPABILITY_DESKTOP_STOP_STATE,
    DESKTOP_CONTROL_CAPABILITIES,
    DESKTOP_DIAG_CAPABILITIES,
    DESKTOP_OBSERVE_CAPABILITIES,
    BridgeConfigError,
    BridgeProtocolError,
    RequestTimeoutError,
)
from shared.sandbox import read_mount_bindings, source_mount_root

if typing.TYPE_CHECKING:  # typing only; avoids a runtime import cycle (desktop <- daemon)
    pass

# MCP client name: shown in the GNOME Shell extension pill
# ("<agent> is using your computer · <operation>").
DESKTOP_CLIENT_NAME: Final[str] = "slavikai-desktop"

logger = logging.getLogger("SlavikAI.HostDesktopService")

# Pinned CUL backend (schema §4.2): binary + SHA256, verified at load.
CUL_PINNED_VERSION: Final[str] = "0.7.62"
CUL_PINNED_SHA256: Final[str] = "daeb115f36deb6099c7bc4a4fe913f8454d541c40e5d3506571dadf8ecf87d2d"
CUL_DEFAULT_BINARY: Final[str] = "~/.local/bin/computer-use-linux"

# Q-KEYS allowlist (owner decision 2026-12-02 01:30, binding): Enter, Tab,
# Escape, Backspace, Delete, arrows, Home, End, PageUp, PageDown. No
# modifiers, no system shortcuts, no F-keys. These are the exact CUL
# press_key key names (K1 experiment); anything else is refused
# pre-dispatch with key_not_allowed. No character keys exist in the
# list, so char-by-char typing via press_key is structurally impossible.
KEY_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        "Enter",
        "Tab",
        "Escape",
        "Backspace",
        "Delete",
        "Up",
        "Down",
        "Left",
        "Right",
        "Home",
        "End",
        "PageUp",
        "PageDown",
    }
)

# Route strings pinned from CUL v0.7.62 sources (re-verified 2026-12-02,
# F1): route is MESSAGE TEXT only. The backend normalizes these to a
# route enum; the service asserts on the enum, never on raw text.
ROUTE_PORTAL_MSG: Final[str] = "Action sent through the remote desktop portal."
ROUTE_XDOTOOL_MSG_PREFIX: Final[str] = "Action sent through xdotool (X11 XTEST)"
ROUTE_UINPUT_MSG: Final[str] = "Action sent through the uinput absolute pointer."
ROUTE_PORTAL: Final[str] = "portal"
ROUTE_XDOTOOL: Final[str] = "xdotool"
ROUTE_UINPUT: Final[str] = "uinput"
ROUTE_ATSPI: Final[str] = "atspi"
ROUTE_WTYPE: Final[str] = "wtype"
ROUTE_UNKNOWN: Final[str] = "unknown"

# Env pins at CUL spawn (schema §4.3 / ADR-A12): portal-first, no uinput
# abs pointer, portal-only screenshot. NEVER set: FORCE_XDOTOOL_*,
# FORCE_YDOTOOL_*, ENABLE_SHELL, ENABLE_REPL, PERSIST_REMOTE_DESKTOP,
# MCP token vars (they would enable the HTTP --listen mode).
CUL_ENV_PINS: Final[dict[str, str]] = {
    "COMPUTER_USE_LINUX_FORCE_PORTAL_KEYBOARD": "1",
    "COMPUTER_USE_LINUX_FORCE_PORTAL_POINTER": "1",
    "CU_DISABLE_ABS_POINTER": "1",
    "COMPUTER_USE_LINUX_SCREENSHOT_BACKEND": "portal",
}
CUL_ENV_FORBIDDEN: Final[frozenset[str]] = frozenset(
    {
        "COMPUTER_USE_LINUX_ENABLE_SHELL",
        "COMPUTER_USE_LINUX_ENABLE_REPL",
        "COMPUTER_USE_LINUX_REPL_ONLY",
        "COMPUTER_USE_LINUX_PERSIST_REMOTE_DESKTOP",
        "COMPUTER_USE_LINUX_FORCE_XDOTOOL_KEYBOARD",
        "COMPUTER_USE_LINUX_FORCE_YDOTOOL_KEYBOARD",
        "COMPUTER_USE_LINUX_FORCE_YDOTOOL_POINTER",
        "COMPUTER_USE_LINUX_MCP_TOKEN",
        "COMPUTER_USE_LINUX_MCP_TOKEN_FILE",
        "COMPUTER_USE_LINUX_NOTIFY_ON_COMPLETE",
    }
)
# Minimal env inherited into the CUL subprocess (allowlist, never full
# inheritance — same discipline as _desktop_subprocess_env).
CUL_ENV_INHERIT: Final[frozenset[str]] = frozenset(
    {
        "PATH",
        "HOME",
        "XDG_RUNTIME_DIR",
        "XDG_SESSION_TYPE",
        "XDG_CURRENT_DESKTOP",
        "WAYLAND_DISPLAY",
        "DISPLAY",
        "DBUS_SESSION_BUS_ADDRESS",
    }
)

# Observation caps (same bounds as DesktopGuiTool): a tree larger than
# this is truncated, never unbounded.
MAX_OBSERVE_NODES: Final[int] = 500
MAX_OBSERVE_DEPTH: Final[int] = 8
MAX_TREE_BYTES: Final[int] = 32000
# Public node string caps (Codex #213 wave 4, P2 4780436835): a single
# unbounded name/text/value would blow the 64 KiB bridge frame on its
# own. The caps are in CHARACTERS, not bytes, so they do not by
# themselves guarantee the worst case fits (Codex #213 wave 18,
# P2 4804371008: 4096 astral emoji serialize to ~98 KiB, so one node
# alone exceeds the frame); the byte budget in _bounded_nodes_public
# is what keeps the page in the frame (see TreeNode.to_public).
_MAX_NODE_NAME_CHARS: Final[int] = 256
_MAX_NODE_TEXT_CHARS: Final[int] = 4096
# Screenshot/snapshot bindings expire (stale -> refuse before input).
SCREENSHOT_TTL_S: Final[float] = 300.0
# Startup-GC scan bound (Codex #213 wave 9, P2 4784432239): the GC
# streams the screenshots directory and stops after this many entries
# examined — the scan only counts, it deletes nothing (DOT 17:49), but
# a directory of millions of files still must not hold daemon startup
# hostage.
_GC_STARTUP_SCAN_LIMIT: Final[int] = 1024
SNAPSHOT_TTL_S: Final[float] = 300.0
# Screenshot payload bounds (Codex #213 wave 8, P2 4783631597):
# _MAX_SCREENSHOT_BYTES is the disk-write seam of the same limit
# cul_mcp._image_block enforces on the MCP surface (same value,
# enforced independently — no shared import: cul_mcp already
# imports desktop at module level, so desktop cannot import cul_mcp
# back; test_store_screenshot_and_image_block_caps_agree pins the
# two together). _MAX_SCREENSHOT_DIMENSION_PX caps the claimed
# frame size (8K is 7680 wide; anything larger is a corrupt reply
# that would poison the coordinate mapping).
_MAX_SCREENSHOT_BYTES: Final[int] = 64 * 1024 * 1024
_MAX_SCREENSHOT_DIMENSION_PX: Final[int] = 16384
# Post-action re-observation budget (schema §4.9); bounded further by
# the request token's remaining time.
REOBSERVE_BUDGET_S: Final[float] = 90.0
REOBSERVE_POLL_S: Final[float] = 2.0
# STOP kill discipline (T06): SIGTERM, then SIGKILL after this long.
CUL_STOP_WAIT_S: Final[float] = 4.0
# Stopped-run mark retention (TD decision 2026-12-12, variant B):
# 600 s is idle/re-probe retention, NOT proof of death. A mark whose
# kill is CONFIRMED (or that never had a backend) expires after this
# retention; a mark with an UNCONFIRMED kill is retained past it
# until a re-probe confirms the tree dead — expiry alone never
# yields stopped: true and never re-admits the run.
STOPPED_RUN_MARK_TTL_S: Final[float] = 600.0
# Retention bound (slice 73): inside the TTL window the number of
# distinct stopped (principal, run) marks was unbounded. K-12
# forbids evicting a live STOP prohibition, so at the per-principal
# cap admission fails closed instead: further STOPs of unbound
# runs set a principal-wide dispatch block for a full TTL (a
# superset of the individual marks, refreshed by each such STOP)
# and no existing mark is dropped. Marks with a run-bound
# resource are always recorded individually -- their count is
# already bounded by MAX_LIVE_BACKENDS admission.
MAX_STOPPED_MARKS_PER_PRINCIPAL: Final[int] = 1024
# Slice 75 (DOT finding on #626): the overflow block is strictly
# principal-scoped -- there is no global sentinel, so one
# principal exhausting its mark capacity never refuses another
# principal (the None key is the unbound principal itself, not a
# global fallback). Individual marks are additionally bounded in
# total across principals; at either cap the principal's own
# unbound marks collapse into its single overflow entry (expiry
# no earlier than any collapsed mark), so retention is the total
# mark budget plus one expiring entry per distinct authenticated
# principal that overflowed. Bound marks stay individual.
MAX_STOPPED_MARKS_TOTAL: Final[int] = 16384
# Doctor availability cache: a doctor run is a subprocess spawn; the
# cached result is refreshed by health() and by probe().
DOCTOR_CACHE_TTL_S: Final[float] = 30.0
# Bound for shutdown() waiting on in-flight spawns (DOT [FINDING]
# 2026-12-03 16:51, P2, shutdown recovery; 17:22, P2): one spawn
# attempt is bounded by the 30 s spawn timeout (cul_mcp
# _SPAWN_TIMEOUT_S) and the stop of the just-spawned backend by
# CUL_STOP_WAIT_S (SIGTERM wait + SIGKILL + reader joins); the bound
# covers both with margin. A spawn that exceeds its own timeout is
# already violating its contract — the wait then expires, shutdown
# records the timeout (_shutdown_spawns_settled is False, visible via
# health()) and re-sweeps the registered backends. The launch ban
# itself does not rest on the wait: every in-flight spawn's backend
# is stopped before the fork (pre-spawn registration + spawn()
# refusing a stopped backend), so no process can start after
# shutdown() returns even when the wait times out.
_SHUTDOWN_SPAWN_SETTLE_TIMEOUT_S: Final[float] = 30.0 + 2 * CUL_STOP_WAIT_S + 10.0
# Bound for one doctor probe (Codex #213 wave 5, P1 4780801546):
# the probe's doctor() call gets a CancelToken with this deadline
# (spawn itself is bounded by _SPAWN_TIMEOUT_S), and a waiter for
# an in-flight probe waits at most this long for the shared result.
# A request token caps both legs at its remaining time (Codex #213
# wave 8, P2 4783631590); without one the probe keeps this 60 s budget.
DOCTOR_PROBE_TIMEOUT_S: Final[float] = 60.0
# Pre-dispatch indicator quiesce (Codex #213 wave 6, DEC-T11-F6-001
# variant A): when the visible pill already names this agent and the
# operation about to run, the service waits this long for it to hide
# before dispatching — a pill with no event id cannot otherwise be
# told apart from the previous call's. The extension auto-hides the
# pill 8 s after an event, so 10 s covers it with margin.
INDICATOR_QUIESCE_TIMEOUT_S: Final[float] = 10.0
INDICATOR_QUIESCE_POLL_S: Final[float] = 0.25
# Indicator sampler poll during a control call (§9.3 fix-pass
# 2026-12-19): 0.1 s instead of 0.5 s, so a fast AT-SPI call is
# observed WHILE it runs (pill emitted inside the call, just before
# dispatch) rather than only by the post-return sample — the timing
# evidence below then proves the order indicator -> effect return.
# The pill's appearance/duration is upstream CUL extension property
# (auto-hide 8 s); this service cannot widen it, only sample faster
# and record when the pill was first seen.
INDICATOR_SAMPLE_POLL_S: Final[float] = 0.1
# Pre-dispatch indicator announce (§9.3 repeat live 2026-12-19): a fast
# AT-SPI click returns in ~6 ms, before any sampler poll can observe
# the pill CUL emits INSIDE the call just before dispatch, so
# indicator_observed_before_return was stably False and the Owner did
# not see the pill before the effect. The service therefore announces
# its OWN pill before dispatch through the same upstream overlay
# helper CUL reports to (datagram socket in XDG_RUNTIME_DIR, agent +
# tool only — never text/keys/coords), waits until the extension
# state proves that exact pill visible, and dwells briefly so a human
# can see it before the effect. CUL still emits its own event inside
# the call; the announce precedes it, it does not replace it. An
# announce that cannot be observed refuses the call before dispatch
# (indicator_unavailable) — no unindicated input.
INDICATOR_ANNOUNCE_TIMEOUT_S: Final[float] = 2.0
INDICATOR_ANNOUNCE_POLL_S: Final[float] = 0.02
INDICATOR_ANNOUNCE_DWELL_S: Final[float] = 0.3
INDICATOR_HELPER_SOCKET_NAME: Final[str] = "computer-use-linux-indicator.sock"
# The helper is the sibling binary CUL itself starts lazily on its
# first action; the pre-dispatch announce must start it first or the
# first control op of a fresh session deadlocks on
# indicator_unavailable (Codex #542 P1: observe/_pre_dispatch read
# the tree without a screenshot, so nothing created the socket).
INDICATOR_HELPER_BINARY_NAME: Final[str] = "computer-use-linux-indicator"
INDICATOR_HELPER_START_TIMEOUT_S: Final[float] = 2.0
INDICATOR_HELPER_START_POLL_S: Final[float] = 0.02
# Window ids are unsigned 32-bit (Mutter/X11): owner-live §9.3
# 2026-12-19 discovery returned window_id=2470903499 (> 2**31 - 1)
# and the signed bound refused targeted screenshot/click/activate
# before the backend. Every window_id parameter shares this bound;
# bool/non-int garbage is still refused by _int_param, and the
# scope/target checks (allowlist, window list membership, snapshot
# binding) are unchanged. pid keeps its own signed bound.
MAX_WINDOW_ID: Final[int] = 2**32 - 1
# Reservation key for a transient doctor probe in _pending_spawns
# (Codex #213 wave 5, P1 4780801546): the probe backend counts
# against MAX_LIVE_BACKENDS like any live backend.
_DOCTOR_RESERVATION_KEY: Final[tuple[str | None, str | None]] = ("__doctor_probe__", None)
# Reservation key for a transient recovery backend in _pending_spawns
# (Codex #213 wave 15, P2 4799999732): a recovery observation backend
# counts against MAX_LIVE_BACKENDS like the doctor probe — without a
# slot, _record_cancelled_call spawned one CUL process per cancelled
# call past the cap.
_RECOVERY_RESERVATION_KEY: Final[tuple[str | None, str | None]] = ("__recovery_observe__", None)
# Registry key for pre-spawn backends stopped by shutdown() before
# they were ever published to a run (STOP/TTL slice S): an unconfirmed
# kill is retained under this key like any other, never orphaned.
_PRE_SPAWN_STOP_KEY: Final[tuple[str | None, str | None]] = ("__pre_spawn__", None)
# Live-backend bound (Codex #213 wave 1, P1 4764730628): one CUL
# process per live run, reaped after BACKEND_IDLE_TTL_S of inactivity
# (a finished run backend goes idle and is reaped — this IS the
# run-completion lifecycle cleanup); the cap is fail-closed
# (too_many_backends) and unreachable in single-user practice (16 runs
# active within the grace). The grace exceeds CUL longest single
# in-flight wait (the 120 s portal REQUEST_TIMEOUT), so an evicted
# backend cannot be mid-consent-wait. Slice S: retained
# in-flight/unconfirmed kills count against the same cap — a
# possibly-live tree holds its slot until death is confirmed, so
# retention is bounded without evicting a live risk.
MAX_LIVE_BACKENDS: Final[int] = 16

# list_windows bound (Codex #213 wave 3, P2 4765426228): the response must
# fit the 64 KiB bridge frame. 32 entries matches the journal's own bound
# (the recorder caps the recorded window list at 32). The char trims
# alone do NOT bound the page in bytes (Codex #213 wave 18,
# P2 4804371008: astral emoji escape to 12 chars each under ensure_ascii,
# not 6, so 32 emoji titles serialize to ~82 KiB); the byte budget in
# _bounded_windows_public is what keeps the page in the frame.
# MAX_WINDOWS_PAGE_BYTES leaves 4 KiB of the frame for the response
# envelope (count/truncated) — the existing BMP worst case (~58 KiB)
# still fits the page whole.
MAX_LIST_WINDOWS: Final[int] = 32
MAX_WINDOWS_PAGE_BYTES: Final[int] = 60 * 1024
_LIST_WINDOW_TITLE_CHARS: Final[int] = 128
_LIST_WINDOW_APP_ID_CHARS: Final[int] = 64
_LIST_WINDOW_WM_CLASS_CHARS: Final[int] = 64
BACKEND_IDLE_TTL_S: Final[float] = 600.0
BACKEND_IDLE_GRACE_S: Final[float] = 180.0
# Doctor readiness flags for the observe family (Codex #213 wave 2,
# P2 4764782022 — the daemon gates observe and control separately).
# Observe needs only the tree/window machinery. Control readiness is
# NOT a flag subset: is_control_available is the full doctor
# readiness (cul_mcp._DOCTOR_READY_FLAGS, all six flags, plus
# blockers and the Wayland session check) — never weaker than
# is_available. can_capture_screenshots is in neither set (doctor
# never screenshots; it reports "unverified", which is not a
# blocker).
OBSERVE_READY_FLAGS: Final[tuple[str, ...]] = (
    "can_register_mcp_tools",
    "can_build_accessibility_tree",
    "can_query_windows",
)

# AT-SPI role that marks a password field (verified: atspi_tree.rs,
# AccessibilityNode has no boolean; role == "password text" is the
# indicator). Elevation dialogs are matched by app_id (config deny-list).
# The backend rewrites the role of a text-ish node to "password text"
# when the AT-SPI role enum says PASSWORD_TEXT (GetRole == 40;
# cul_mcp._enrich_password_roles, verified live 2026-12-02) — the
# enum is ground truth for toolkits whose tree name does not say
# password. (GTK4's Gtk.PasswordEntry already reports "password
# text" natively; Gtk.Entry with visibility=False is NOT a password
# field — its enum is TEXT.) The service check below additionally
# matches any role name containing "password" (CUL's confirmed list
# also includes "password entry").
PASSWORD_ROLE: Final[str] = "password text"
DEFAULT_ELEVATION_APP_IDS: Final[tuple[str, ...]] = (
    "org.gnome.Shell",
    "polkit-gnome-authentication-agent-1",
    "org.freedesktop.PolicyKit1",
)
# Node roles that are window chrome, not content: a tree with only
# these has NO content controls (E2: 2 nodes, window + menu) and the
# window is visual-only.
CHROME_ROLES: Final[frozenset[str]] = frozenset(
    {"frame", "window", "menu bar", "menu", "menu item", "separator"}
)


class DesktopError(BridgeProtocolError):
    """Typed desktop failure; ``code`` is the wire error code."""

    def __init__(self, code: str, message: str, *, request_id: str | None = None) -> None:
        super().__init__(code, message, request_id=request_id)


def _invalid_params(message: str) -> DesktopError:
    return DesktopError("invalid_params", message)


# ToolGateway policy classes (schema section 4.4, U5): the bridge
# exposes exactly two policy capabilities — observe-family is
# sensitive_read, control-family is ui_interaction. The daemon-side
# enforcement is the capability split itself (protocol.py); this
# mapping is the testable statement of it for the agent-side policy.
DESKTOP_POLICY_OBSERVE: Final[str] = "sensitive_read"
DESKTOP_POLICY_CONTROL: Final[str] = "ui_interaction"


def desktop_policy_class(capability: str) -> str:
    """Policy class of a desktop capability; unknown capabilities fail
    closed (a capability with no policy class is not offered)."""
    if capability in DESKTOP_OBSERVE_CAPABILITIES or capability in DESKTOP_DIAG_CAPABILITIES:
        return DESKTOP_POLICY_OBSERVE
    if capability in DESKTOP_CONTROL_CAPABILITIES:
        return DESKTOP_POLICY_CONTROL
    raise DesktopError("unknown_capability", f"desktop capability is unknown: {capability}")


def _is_portal_denied(message: str) -> bool:
    """The portal's Deny text (CUL v0.7.62, pinned from the D-series
    experiment logs): "RemoteDesktop Start denied or cancelled". A
    control call the owner refused at the Remote Desktop prompt —
    the input was not sent. Reported as the typed code "denied"
    (ADR-A13 / schema §4.10 п.5), not as a generic backend_error,
    so the run stops with a clear reason and a Deny is
    distinguishable from other backend failures. Shared by the
    service (ok=false result) and the backend (isError) paths."""
    return "denied or cancelled" in message.lower()


def _is_portal_coordinate_unmapped(message: str) -> bool:
    """CUL's portal coordinate-mapping refusal (pinned v0.7.62
    ``portal_coordinate_error``): the capture point could not be
    mapped safely to the complete shared desktop (multi-monitor:
    the portal session shared only part of the desktop, monitor
    scales differ, or CUL has no capture size for this session) and
    input was NOT sent. Reported as the typed code
    ``coordinate_unmapped``, not a generic backend_error, so the
    caller knows sharing the complete desktop is the remedy and no
    effect happened."""
    return "could not be mapped safely to the complete shared desktop" in message.lower()


def _route_from_message(message: str | None) -> str:
    """Normalize a CUL action result message to a route enum (U3).

    Route is message text only (F1: ``PointerRoute`` is internal-only,
    never serialized). Pinned strings from CUL v0.7.62; a version
    change without re-verifying these strings must fail the U3 parsing
    test (the test pins the exact strings)."""
    text = message or ""
    if text.startswith(ROUTE_PORTAL_MSG):
        return ROUTE_PORTAL
    if text.startswith(ROUTE_XDOTOOL_MSG_PREFIX):
        return ROUTE_XDOTOOL
    if text.startswith(ROUTE_UINPUT_MSG):
        return ROUTE_UINPUT
    lowered = text.lower()
    if "at-spi" in lowered or "atspi" in lowered:
        return ROUTE_ATSPI
    if "wtype" in lowered:
        return ROUTE_WTYPE
    return ROUTE_UNKNOWN


@dataclass(frozen=True)
class DesktopConfig:
    """Validated desktop section of the host-bridge config (ADR-A4/A5).

    Owner-managed, deny-all: the allowlist names exact app_ids, no
    wildcards. ``screenshots_dir`` must live inside an allowed root.
    ``allow_full_desktop_capture`` is False by default (gate 3):
    full-desktop capture needs this explicit owner authorization AND an
    explicit per-call ``full_desktop: true`` flag.
    """

    backend: str
    binary: Path
    sha256: str
    allowlist: tuple[str, ...]
    screenshots_dir: Path
    screenshots_root_id: str
    # Canonical path of the root that contains ``screenshots_dir``
    # (set by ``from_raw``; None only for directly-constructed configs
    # in tests). ``ScreenshotMeta.path`` is relative to THIS path, not
    # to ``screenshots_dir`` — a consumer resolving root_id + path must
    # land on the file even when screenshots_dir is a subdirectory of
    # the root (Codex #213 wave 2, P1 4764782007).
    screenshots_root_path: Path | None = None
    # Home the config was validated against (set by ``from_raw``; None
    # only for directly-constructed configs in tests). The mount-aware
    # screenshots-dir check needs it for the credential / protected
    # prefixes (Codex #213 wave 10, P2 4786068872).
    home: Path | None = None
    # Write-exclusion prefixes the screenshot write path is checked
    # against (set by ``from_raw``; () only for directly-constructed
    # configs in tests): the registry list + the built-in exclusions.
    # _store_screenshot applies them to the ACTUAL snapshot path
    # before mkdir/chmod/open (Codex #213 wave 15, P2 4799999749).
    write_excluded: tuple[Path, ...] = ()
    client_name: str = DESKTOP_CLIENT_NAME
    allow_full_desktop_capture: bool = False
    elevation_app_ids: tuple[str, ...] = DEFAULT_ELEVATION_APP_IDS

    @classmethod
    def from_raw(
        cls, raw: dict[str, object] | None, *, home: Path, registry: RootsRegistry
    ) -> DesktopConfig | None:
        """Validate the raw ``desktop`` config section; None = absent.

        Fail-closed: any malformed section raises BridgeConfigError and
        the daemon refuses to start (same discipline as roots/profiles).
        """
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise BridgeConfigError("host bridge config desktop must be an object")
        unknown = sorted(
            set(raw)
            - {
                "backend",
                "binary",
                "sha256",
                "allowlist",
                "screenshots_dir",
                "client_name",
                "allow_full_desktop_capture",
                "elevation_app_ids",
            }
        )
        if unknown:
            raise BridgeConfigError(
                f"host bridge config desktop has unknown field(s): {', '.join(unknown)}"
            )
        backend = raw.get("backend", "cul-gnome")
        if backend != "cul-gnome":
            # U1: an unknown backend starts NO desktop capabilities (the
            # daemon runs without them). A malformed section still fails
            # the daemon, but an unsupported backend name is a
            # capability-absence, not a config error.
            return None
        binary_raw = raw.get("binary", CUL_DEFAULT_BINARY)
        if not isinstance(binary_raw, str) or not binary_raw.strip():
            raise BridgeConfigError("host bridge config desktop.binary must be a path")
        binary = Path(os.path.expanduser(binary_raw.strip())).expanduser()
        if not binary.is_absolute():
            binary = home / binary
        sha256 = raw.get("sha256", CUL_PINNED_SHA256)
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise BridgeConfigError(
                "host bridge config desktop.sha256 must be a SHA-256 hex digest"
            )
        allowlist_raw = raw.get("allowlist")
        if not isinstance(allowlist_raw, list) or not allowlist_raw:
            raise BridgeConfigError(
                "host bridge config desktop.allowlist must be a non-empty list of app ids"
            )
        allowlist: list[str] = []
        for entry in allowlist_raw:
            if not isinstance(entry, str) or not entry.strip() or "*" in entry:
                raise BridgeConfigError(
                    "host bridge config desktop.allowlist entries must be exact "
                    f"app ids, no wildcards: {entry!r}"
                )
            allowlist.append(entry.strip())
        screenshots_raw = raw.get("screenshots_dir")
        if not isinstance(screenshots_raw, str) or not screenshots_raw.strip():
            raise BridgeConfigError("host bridge config desktop.screenshots_dir must be a path")
        screenshots_dir = Path(os.path.expanduser(screenshots_raw.strip())).expanduser()
        if not screenshots_dir.is_absolute():
            screenshots_dir = home / screenshots_dir
        screenshots_dir = screenshots_dir.resolve()
        screenshots_root_id = _root_id_for_path(registry, screenshots_dir)
        if screenshots_root_id is None:
            raise BridgeConfigError(
                "host bridge config desktop.screenshots_dir must be inside an allowed root: "
                f"{screenshots_dir}"
            )
        # The containing root must be read-write AND the directory must
        # not sit inside a write-excluded prefix: otherwise the daemon
        # would mkdir + write screenshot files into a root the FS
        # boundary says is read-only / excluded (Codex #213 wave 2,
        # P2 4764781987). _root_id_for_path just found this id, so
        # by_id cannot miss; the None branch is fail-closed defence.
        screenshots_root = registry.by_id(screenshots_root_id)
        if screenshots_root is None:
            raise BridgeConfigError(
                f"host bridge config desktop.screenshots_dir root not found: {screenshots_root_id}"
            )
        if screenshots_root.mode != "rw":
            raise BridgeConfigError(
                "host bridge config desktop.screenshots_dir must live in a "
                "read-write root: "
                f"{screenshots_dir} is in root {screenshots_root_id!r} "
                f"(mode {screenshots_root.mode!r})"
            )
        # Codex #213 wave 15, P2 4799999749: every screenshot write
        # goes to the appended child dir ``desktop-screenshots/<uuid>``
        # under screenshots_dir — a config whose screenshots_dir
        # CONTAINS an excluded child dir passed the old one-sided
        # check (it refused only a dir INSIDE an excluded prefix).
        # Check the effective child dir too, in both loops below.
        screenshots_child = screenshots_dir / "desktop-screenshots"
        for excluded in registry.write_excluded:
            for candidate in (screenshots_dir, screenshots_child):
                if candidate == excluded or candidate.is_relative_to(excluded):
                    raise BridgeConfigError(
                        "host bridge config desktop.screenshots_dir must not live "
                        "inside a write-excluded prefix: "
                        f"{candidate} is under {excluded}"
                    )
        # Codex #213 wave 7, P2 4782114073: the screenshots dir must
        # pass the SAME write policy HostFsService enforces for every
        # other host write (fs.py _check_write_excluded): the config
        # exclusions above are only the first layer. A wide rw root
        # (e.g. ~/Project) must not admit a screenshots dir inside a
        # built-in exclusion or a SlavikAI checkout — the daemon would
        # otherwise mkdir + write screenshot files into a tree every
        # other host write must refuse. Structural checkout detection
        # walks every ancestor from the filesystem root down (owner
        # correction 2026-11-23: the config may forget to list it).
        for excluded in compute_builtin_exclusions(registry):
            for candidate in (screenshots_dir, screenshots_child):
                if candidate == excluded or candidate.is_relative_to(excluded):
                    raise BridgeConfigError(
                        "host bridge config desktop.screenshots_dir must not live "
                        "inside a built-in write-excluded prefix: "
                        f"{candidate} is under {excluded}"
                    )
        for ancestor in (screenshots_child, *screenshots_child.parents):
            if is_slavikai_checkout(ancestor):
                raise BridgeConfigError(
                    "host bridge config desktop.screenshots_dir must not live "
                    "inside a SlavikAI checkout: "
                    f"the screenshots path passes through checkout {ancestor}"
                )
        # Codex #213 wave 10, P2 4786068872: the prefix checks above
        # cannot see a nested mount — run the directory through the
        # same mount-aware mutation policy HostFsService enforces
        # (DesktopPathSecurity: nested mounts under the dir, and a
        # bind-mount source in a deny area or a checkout, are refused).
        try:
            _check_screenshots_dir_mounts(screenshots_dir, home=home)
        except (PermissionError, ValueError) as exc:
            raise BridgeConfigError(
                "host bridge config desktop.screenshots_dir fails the "
                f"mount-aware mutation policy: {exc}"
            ) from exc
        client_name = raw.get("client_name", DESKTOP_CLIENT_NAME)
        if not isinstance(client_name, str) or not client_name.strip():
            raise BridgeConfigError(
                "host bridge config desktop.client_name must be a non-empty string"
            )
        allow_full = raw.get("allow_full_desktop_capture", False)
        if not isinstance(allow_full, bool):
            raise BridgeConfigError(
                "host bridge config desktop.allow_full_desktop_capture must be a boolean"
            )
        # The owner list AUGMENTS the built-in elevation denials, it
        # never replaces them: a user list of [] (or one that omits an
        # entry) must not open control inside elevation windows
        # (Codex #213 wave 1, P1 4764730606).
        elevation_raw = raw.get("elevation_app_ids", [])
        if not isinstance(elevation_raw, list) or not all(
            isinstance(item, str) and item.strip() for item in elevation_raw
        ):
            raise BridgeConfigError(
                "host bridge config desktop.elevation_app_ids must be a list of app ids"
            )
        return cls(
            backend=str(backend),
            binary=binary,
            sha256=str(sha256),
            allowlist=tuple(allowlist),
            screenshots_dir=screenshots_dir,
            screenshots_root_id=screenshots_root_id,
            screenshots_root_path=screenshots_root.path,
            home=home,
            write_excluded=tuple(
                dict.fromkeys([*registry.write_excluded, *compute_builtin_exclusions(registry)])
            ),
            client_name=str(client_name.strip()),
            allow_full_desktop_capture=bool(allow_full),
            elevation_app_ids=tuple(
                dict.fromkeys(
                    [
                        *DEFAULT_ELEVATION_APP_IDS,
                        *(str(item).strip() for item in elevation_raw),
                    ]
                )
            ),
        )


def _check_screenshots_dir_mounts(screenshots_dir: Path, *, home: Path | None) -> None:
    """Mount-aware mutation-policy check for the screenshots dir.

    Codex #213 wave 10, P2 4786068872: path-prefix validation cannot
    see a nested mount — a screenshots dir inside an allowed rw root
    could sit on a bind mount whose source is a deny area (or another
    checkout), and desktop writes bypass the mount-aware policy every
    other host write goes through (HostFsService._open_dirs,
    DesktopPathSecurity.resolve). Run the directory through that same
    policy: nested mounts under it are refused, and a bind-mount source
    classified deny (or inside a SlavikAI checkout) is refused.

    Raises PermissionError / ValueError; callers map to BridgeConfigError
    (config load) or DesktopError("screenshot_failed") (write path).
    """
    security = DesktopPathSecurity(home=home)
    security.require_not_denied(str(screenshots_dir), mutation=True, includes_descendants=True)
    # The bind-mount SOURCE is not covered by the ancestor walk in
    # from_raw: a source inside a SlavikAI checkout must refuse too.
    try:
        mounts = read_mount_bindings()
    except (OSError, ValueError) as exc:
        raise PermissionError(f"mount topology unavailable for {screenshots_dir}: {exc}") from exc
    source = source_mount_root(screenshots_dir.resolve(), mounts)
    if source is not None:
        for ancestor in (source, *source.parents):
            if is_slavikai_checkout(ancestor):
                raise PermissionError(
                    f"screenshots dir {screenshots_dir} is a bind mount "
                    f"from a SlavikAI checkout: {source} is under checkout {ancestor}"
                )


def _check_screenshot_write_excluded(path: Path, *, write_excluded: tuple[Path, ...]) -> None:
    """Refuse a screenshot write whose actual path is write-excluded.

    Codex #213 wave 15, P2 4799999749: from_raw checked only the
    screenshots DIR against the exclusions, but every write goes to
    the appended child dir ``desktop-screenshots/<uuid>.jpg`` — which
    can itself be excluded — and _store_screenshot checked only the
    mount topology, never the registry exclusions. Apply the same
    layers HostFsService enforces for every other host write
    (registry + built-in prefixes, plus structural checkout
    detection) to the ACTUAL snapshot path, BEFORE mkdir/chmod/open:
    creating the excluded directory or changing its mode is itself a
    mutation of excluded state.

    Raises PermissionError; callers map to DesktopError("screenshot_failed").
    """
    for excluded in write_excluded:
        if path == excluded or path.is_relative_to(excluded):
            raise PermissionError(f"screenshot path {path} is write-excluded: under {excluded}")
    for ancestor in (path, *path.parents):
        if is_slavikai_checkout(ancestor):
            raise PermissionError(
                f"screenshot path {path} is inside a SlavikAI checkout: {ancestor}"
            )


def _root_id_for_path(registry: RootsRegistry, path: Path) -> str | None:
    """Root id whose root contains ``path`` (canonical, resolved)."""
    for root in registry.roots:
        if path == root.path or path.is_relative_to(root.path):
            return root.id
    return None


def _open_and_hash_pinned_binary(binary: Path) -> tuple[int, str]:
    """Open the pinned binary qualified and SHA-256 it over that fd.

    Qualified streaming hash (slice 102): O_NONBLOCK so a FIFO (or a
    symlink to one, or /dev/zero) cannot block or feed the check
    forever, regular-file qualification on the opened object, and
    exactly the fstat size is hashed in chunks -- the whole binary
    never materializes in memory, and a file that grows or shrinks
    during the check is refused instead of hashing a moving target.
    A symlink to a regular binary stays legitimate operator config;
    the opened object is what is qualified, hashed, and (for the
    spawn paths) exec'd. O_NONBLOCK is cleared before return so the
    fd handed to fexecve carries its original status flags.

    Returns (fd, hexdigest); the caller owns the fd. Raises
    BridgeConfigError for a non-regular or size-changing file,
    OSError for open/read failures; the fd is closed on failure.
    """
    fd = os.open(binary, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise BridgeConfigError(f"desktop backend binary is not a regular file: {binary}")
        hasher = hashlib.sha256()
        remaining = info.st_size
        while remaining > 0:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                raise BridgeConfigError(
                    f"desktop backend binary changed size during check: {binary}"
                )
            hasher.update(chunk)
            remaining -= len(chunk)
        if os.read(fd, 1):
            raise BridgeConfigError(f"desktop backend binary changed size during check: {binary}")
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
        return fd, hasher.hexdigest()
    except BaseException:
        os.close(fd)
        raise


def _check_binary(config: DesktopConfig) -> None:
    """Verify the pinned CUL binary exists and matches its SHA-256.

    The pin is load-bearing (schema §4.2, ADR-A12): a missing binary or
    a hash mismatch is a config error, never a silent fallback.
    """
    try:
        fd, digest = _open_and_hash_pinned_binary(config.binary)
    except BridgeConfigError:
        raise
    except OSError as exc:
        raise BridgeConfigError(
            f"desktop backend binary is unreadable: {config.binary} ({exc})"
        ) from exc
    os.close(fd)
    if digest != config.sha256:
        raise BridgeConfigError(
            f"desktop backend binary SHA-256 mismatch: {config.binary} "
            f"(expected {config.sha256}, got {digest})"
        )


@dataclass(frozen=True)
class IndicatorEvidence:
    """Pill observation evidence for one control call (§9.3).

    ``announced_before_dispatch`` is True when the service's own
    pre-dispatch announce pill (agent + this op) was observed visible
    and dwelled on BEFORE the backend call started — the pre-effect
    indication the repeat owner-live check needs. In that case
    ``first_observed_ms`` is negative: the offset from dispatch start
    back to the announce observation. Without an announce (never on
    the control path today; kept for sampler-only callers) it is the
    offset from dispatch start to the first sampler observation, and
    ``observed_before_return`` is True only when that observation
    happened while the backend call was still running. Timing fields
    are never upgraded: a pill first seen by the post-return sample
    keeps ``observed_before_return=False``.
    """

    observed: bool
    first_observed_ms: int | None
    observed_before_return: bool
    announced_before_dispatch: bool = False

    def to_public(self) -> dict[str, object]:
        return {
            "indicator_observed": self.observed,
            "indicator_first_observed_ms": self.first_observed_ms,
            "indicator_observed_before_return": self.observed_before_return,
            "indicator_announced_before_dispatch": self.announced_before_dispatch,
        }


@dataclass(frozen=True)
class IndicatorBaseline:
    """Clean pre-call pill state + announce proof for one control call.

    ``state`` is the baseline BEFORE the announce (hidden, or a
    different tool — a stale same-op pill quiesces/refuses first), so
    the sampler can attribute a pill to this call.
    ``announced_observed_at_mono`` is when the announced pill was
    first observed visible, before dispatch.
    """

    state: dict[str, object]
    announced_observed_at_mono: float


def _indicator_helper_socket_ready(path: Path) -> bool:
    """True when the helper socket exists and is owner-owned.

    A present-but-foreign path (not a socket, or another uid) raises
    indicator_unavailable: never announce into it and never spawn a
    helper over it. Absence is False — the caller may start the
    helper, mirroring CUL's lazy start on its first action.
    """
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise DesktopError(
            "indicator_unavailable",
            f"indicator helper socket is not present: {exc}",
        ) from exc
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise DesktopError(
            "indicator_unavailable",
            "indicator helper socket is not an owner-owned socket; refusing to announce",
        )
    return True


def _ensure_indicator_helper(
    runtime_dir: Path,
    *,
    helper_binary: Path | None,
    env: typing.Mapping[str, str] | None,
) -> None:
    """Start the upstream indicator helper if its socket is absent.

    CUL starts the sibling ``computer-use-linux-indicator`` lazily
    inside its first action; the pre-dispatch announce runs BEFORE
    that action, so in a fresh session nothing has created the
    socket yet and every first control op would refuse
    indicator_unavailable (Codex #542 P1). Spawn the same sibling
    binary (derived from the pinned CUL binary path by the caller,
    no arguments, session env) detached and wait bounded for its
    owner-owned socket. The helper is one-per-session and exits
    after ten idle minutes; a racing second spawn exits on its lock
    while the winner's socket satisfies the wait. Any failure is
    indicator_unavailable — the caller refuses before dispatch, and
    the visible-pill wait after the announce is unchanged.
    """
    path = runtime_dir / INDICATOR_HELPER_SOCKET_NAME
    if _indicator_helper_socket_ready(path):
        return
    if helper_binary is None:
        raise DesktopError(
            "indicator_unavailable",
            "indicator helper socket is not present and no helper binary is configured",
        )
    spawn_env = dict(env) if env is not None else dict(os.environ)
    spawn_env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    try:
        proc = subprocess.Popen(
            [str(helper_binary)],
            env=spawn_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        raise DesktopError(
            "indicator_unavailable",
            f"indicator helper could not be started: {exc}",
        ) from exc
    started = time.monotonic()
    deadline = started + INDICATOR_HELPER_START_TIMEOUT_S
    while True:
        if _indicator_helper_socket_ready(path):
            return
        now = time.monotonic()
        if now >= deadline or (proc.poll() is not None and now - started > 0.5):
            # Our spawn may exit on the one-per-session lock while
            # the winner binds; past a brief grace with no socket,
            # fail closed instead of waiting out the full bound.
            raise DesktopError(
                "indicator_unavailable",
                "indicator helper socket did not appear within "
                f"{INDICATOR_HELPER_START_TIMEOUT_S:.0f} s of starting the helper",
            )
        time.sleep(INDICATOR_HELPER_START_POLL_S)


def send_indicator_announce(
    runtime_dir: Path,
    *,
    agent: str,
    tool: str,
    helper_binary: Path | None = None,
    env: typing.Mapping[str, str] | None = None,
) -> None:
    """Send one announce datagram to the upstream indicator helper.

    The helper (``computer-use-linux-indicator``, started by CUL on
    its first action — or here, before the first announce of a fresh
    session) forwards events to the GNOME Shell extension over a
    connection it holds open, so the pill persists; a one-shot
    ``gdbus ShowIndicator`` caller would hide the pill again when its
    unique bus name disappears (extension owner-disconnect hide).
    Only agent + tool are sent — the closed tool set is validated
    here and again at the broker seam, and no text/keys/coords ever
    ride the announce. Raises DesktopError(indicator_unavailable)
    on any failure; the caller refuses before dispatch.
    """
    if tool not in INDICATOR_ANNOUNCE_TOOLS:
        raise DesktopError(
            "indicator_unavailable", f"indicator announce tool {tool!r} is not allowlisted"
        )
    _ensure_indicator_helper(runtime_dir, helper_binary=helper_binary, env=env)
    path = runtime_dir / INDICATOR_HELPER_SOCKET_NAME
    payload = json.dumps({"agent": agent, "tool": tool}).encode("utf-8")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.settimeout(1.0)
        sock.sendto(payload, str(path))
    except OSError as exc:
        raise DesktopError(
            "indicator_unavailable", f"indicator announce datagram failed: {exc}"
        ) from exc
    finally:
        sock.close()


@dataclass
class WindowInfo:
    """Normalized window (service-facing). ``title`` is for the caller
    only and NEVER enters effects or the journal (metadata-only audit).
    ``client_type`` is the X11-vs-Wayland discriminator (gate 1):
    ``wayland`` | ``x11`` | ``unknown`` (CUL WindowInfo.client_type,
    windowing/types.rs:30)."""

    window_id: int
    app_id: str | None
    title: str | None
    bounds: dict[str, int]
    client_type: str
    backend: str
    focused: bool
    hidden: bool
    pid: int | None = None
    wm_class: str | None = None
    # Codex #213 wave 14, P1 4792460302 (class 4, finding A): the
    # workspace index from CUL (windowing/types.rs:30-44; < 0 =
    # sticky, on all workspaces). Internal only — it never enters
    # to_public (the overlap checks need it, the public list does
    # not).
    workspace: int | None = None

    def to_public(self) -> dict[str, object]:
        return {
            "window_id": self.window_id,
            "app_id": self.app_id,
            "title": self.title,
            "bounds": dict(self.bounds),
            "client_type": self.client_type,
            "backend": self.backend,
            "focused": self.focused,
            "hidden": self.hidden,
            "pid": self.pid,
            "wm_class": self.wm_class,
        }

    def to_audit(self) -> dict[str, object]:
        """Metadata-only projection for effects/journal (no title)."""
        return {
            "window_id": self.window_id,
            "app_id": self.app_id,
            "client_type": self.client_type,
            "focused": self.focused,
        }


@dataclass
class TreeNode:
    """Normalized accessibility node (service-facing). ``name``/``text``/
    ``value`` are caller data only and NEVER enter effects or the journal."""

    index: int
    role: str
    name: str | None = None
    states: tuple[str, ...] = ()
    bounds: dict[str, int] | None = None
    value: str | None = None
    text: str | None = None
    caret_offset: int | None = None
    object_ref: str | None = None
    parent_index: int | None = None
    depth: int = 0
    # AT-SPI action names, in order (CUL compact form: plain strings).
    # The FIRST action decides a semantic click: only click/press/toggle
    # are invoked as the primary action (server.rs:10482/:10496).
    actions: tuple[str, ...] = ()

    def to_public(self) -> dict[str, object]:
        # Codex #213 wave 4, P2 4780436835: name/text/value are caller
        # data and unbounded — a single text node with a large document
        # blew the 64 KiB bridge frame. The public form is bounded by
        # construction (same silent-trim discipline as
        # _bounded_window_public); _bounded_nodes_public sets the
        # response-level truncated flag when a trim fires.
        return {
            "index": self.index,
            "role": self.role,
            "name": _trim_str(self.name, _MAX_NODE_NAME_CHARS),
            "states": list(self.states),
            "bounds": dict(self.bounds) if self.bounds is not None else None,
            "value": _trim_str(self.value, _MAX_NODE_TEXT_CHARS),
            "text": _trim_str(self.text, _MAX_NODE_TEXT_CHARS),
            "caret_offset": self.caret_offset,
            "object_ref": self.object_ref,
            "parent_index": self.parent_index,
            "depth": self.depth,
            "actions": list(self.actions),
        }


def _bounds_tuple(bounds: dict[str, int]) -> tuple[int, int, int, int]:
    """Window bounds as a comparable (x, y, width, height) tuple."""
    return (bounds["x"], bounds["y"], bounds["width"], bounds["height"])


def _read_capture_windows(backend: DesktopBackend, token: CancelToken) -> list[WindowInfo]:
    """Best-effort window list (Codex #213 wave 14, P1 4792460302).

    A failed read returns an empty list. Callers that need a
    trustworthy map treat an empty list as "unverifiable", not as
    "no windows": the overlap checks refuse on it (fail-closed),
    and click_at refuses a frame with no captured bounds for its
    target (the bounds map below is empty then, as before).
    """
    try:
        return list(backend.list_windows(token=token))
    except Exception:
        return []


def _windows_to_bounds_map(
    windows: list[WindowInfo],
) -> dict[int, tuple[int, int, int, int]]:
    """Window-bounds map (window_id -> (x, y, w, h)) for one capture side."""
    return {window.window_id: _bounds_tuple(window.bounds) for window in windows}


def _rects_intersect(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    """True when two (x, y, w, h) rects share area (Codex #213 wave 14)."""
    fx, fy, fw, fh = first
    sx, sy, sw, sh = second
    return fx < sx + sw and sx < fx + fw and fy < sy + sh and sy < fy + fh


def _point_in_rect(x: int, y: int, rect: tuple[int, int, int, int]) -> bool:
    """True when the point is inside the (x, y, w, h) rect (half-open)."""
    rx, ry, rw, rh = rect
    return rx <= x < rx + rw and ry <= y < ry + rh


def _same_workspace(first: int | None, second: int | None) -> bool:
    """Same-workspace test with CUL check_point_on_target semantics
    (virtual_pen.rs:536-600): unknown (None) or sticky (< 0, on all
    workspaces) counts as same (fail-closed); equal indices are same;
    different known indices are different (excluded from the check)."""
    if first is None or second is None or first < 0 or second < 0:
        return True
    return first == second


def _overlapping_window_ids(
    windows: list[WindowInfo],
    *,
    target_window_id: int,
    target_rect: tuple[int, int, int, int],
    target_workspace: int | None,
) -> list[int]:
    """Ids of other visible same-workspace windows intersecting target_rect.

    The service has no stacking order (CUL sorts list_windows by
    window_id), so ANY intersecting window counts — including one
    below the target. That over-refuses by design (DOT
    DEC-W14-D41-001, strict D4-1): false refusals are acceptable
    until a precise stacking check exists.
    """
    found: list[int] = []
    for other in windows:
        if other.window_id == target_window_id or other.hidden:
            continue
        if not _same_workspace(other.workspace, target_workspace):
            continue
        if _rects_intersect(target_rect, _bounds_tuple(other.bounds)):
            found.append(other.window_id)
    return found


def _windowed_frame_refusal(
    pre_windows: list[WindowInfo],
    post_windows: list[WindowInfo],
    *,
    target_window_id: int,
    context: str,
) -> str | None:
    """Refusal reason for a windowed frame, or None when both sides confirm it.

    Common fail-closed criterion (DOT DEC-W14-D41-001, strict D4-1)
    shared by all three frame-publication surfaces: standalone
    screenshot(), the post-click frame in click_at, and the observe
    frame (Codex #213 wave 16, P1 4801378240). A windowed frame is stored
    only when BOTH sides of the capture confirm it: both window lists
    were readable, the target is present on both sides, its bounds
    agree on both sides, and no other visible same-workspace window
    intersects the target's rect on either side — each side checked
    against its OWN target rect. Unknown or incomplete metadata is not
    a clean map: an unreadable list, an absent target, or a moved
    target refuses the same way. The bounds-agree check is what makes
    a stale-geometry check impossible (DOT [FINDING] P1 post-click,
    2026-12-04 01:59): the post-click path has no movement refusal, so
    without it the post side would be checked against the first
    sample's geometry. The service has no stacking order, so any
    intersection refuses (false refusals are acceptable until a
    precise stacking check exists).
    """
    if not pre_windows or not post_windows:
        return (
            f"{context} refused: the window list could not be read on one "
            "side of the capture, so a static overlap cannot be ruled out "
            "(take a fresh screenshot)"
        )
    pre_target = next((w for w in pre_windows if w.window_id == target_window_id), None)
    post_target = next((w for w in post_windows if w.window_id == target_window_id), None)
    if pre_target is None or post_target is None:
        return (
            f"{context} refused: the target window {target_window_id} is "
            "absent from one side of the capture, so a static overlap "
            "cannot be ruled out (take a fresh screenshot)"
        )
    if _bounds_tuple(pre_target.bounds) != _bounds_tuple(post_target.bounds):
        return (
            f"{context} refused: the target window {target_window_id} moved "
            "during the capture (its bounds differ on the two sides), so "
            "the frame cannot be bound to its geometry "
            "(take a fresh screenshot)"
        )
    for windows, target, side in (
        (pre_windows, pre_target, "pre-capture"),
        (post_windows, post_target, "post-capture"),
    ):
        overlapping = _overlapping_window_ids(
            windows,
            target_window_id=target_window_id,
            target_rect=_bounds_tuple(target.bounds),
            target_workspace=target.workspace,
        )
        if overlapping:
            return (
                f"{context} ({side}): window(s) {sorted(overlapping)} overlap "
                f"the target window {target_window_id} (a static overlap is "
                "invisible to the movement check, and the service has no "
                "stacking order — refusing fail-closed; take a fresh "
                "screenshot with the overlapping window moved or closed)"
            )
    return None


def _check_point_uncovered(
    windows: list[WindowInfo],
    *,
    x: int,
    y: int,
    target_window_id: int,
    target_workspace: int | None,
) -> None:
    """Refuse when another visible same-workspace window covers the point."""
    covering = [
        other.window_id
        for other in windows
        if other.window_id != target_window_id
        and not other.hidden
        and _same_workspace(other.workspace, target_workspace)
        and _point_in_rect(x, y, _bounds_tuple(other.bounds))
    ]
    if covering:
        raise DesktopError(
            "overlapping_window",
            f"point ({x},{y}) is covered by window(s) {sorted(covering)} above "
            f"the target window {target_window_id} (the click would land in "
            "another window; the service has no stacking order — refusing "
            "fail-closed)",
        )


@dataclass
class ScreenshotMeta:
    """Screenshot metadata (schema §4.1). Bytes live in a file inside an
    allowed root (``root_id`` + relative ``path``); the bridge result
    carries this metadata only, never the bytes."""

    screenshot_id: str
    width: int
    height: int
    coordinate_width: int
    coordinate_height: int
    scale: float
    source: str
    byte_count: int
    sha256: str
    root_id: str
    path: str
    target_window_id: int | None
    cropped_to_window: bool
    created_at_mono: float = field(default_factory=time.monotonic)
    # INTERNAL ONLY (never in to_public): absolute file path for
    # eviction/expiry deletion, and the window bounds captured at
    # screenshot time (window_id -> (x, y, width, height)) for the
    # click_at geometry binding (Codex #213 wave 1 P1 4764730588,
    # wave 2 P1 4764782007 / P2 4764730555).
    file_path: Path | None = None
    # Store binding recorded at write time (DOT [FINDING] 2026-12-03
    # 16:51, P1): the device/inode of the file and the device of its
    # parent directory. Deletion re-validates the binding — after a
    # mount-topology change the same path may name a file on another
    # store, so a delete must prove it removes the registered file.
    # None = no binding recorded (never for _store_screenshot output);
    # a delete that cannot establish the binding removes nothing.
    file_dev: int | None = None
    file_ino: int | None = None
    file_parent_dev: int | None = None
    capture_bounds: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    # Window ids whose captured bounds are trustworthy for a
    # coordinate click (Codex #213 wave 5, DOT residual PD-005):
    # either the bounds were read on BOTH sides of the capture and
    # agree, or they were obtained in the same backend call as the
    # frame. A frame whose target is not in this set was bound to
    # geometry from a single measurement and must not be clicked
    # (its pixels and its bounds may come from different window
    # positions).
    bounds_two_sided: frozenset[int] = field(default_factory=frozenset)

    def to_public(self) -> dict[str, object]:
        return {
            "screenshot_id": self.screenshot_id,
            "width": self.width,
            "height": self.height,
            "coordinate_width": self.coordinate_width,
            "coordinate_height": self.coordinate_height,
            "scale": self.scale,
            "source": self.source,
            "bytes": self.byte_count,
            "sha256": self.sha256,
            "root_id": self.root_id,
            "path": self.path,
            "target_window_id": self.target_window_id,
            "cropped_to_window": self.cropped_to_window,
        }

    def to_audit(self) -> dict[str, object]:
        return {
            "screenshot_id": self.screenshot_id,
            "scale": self.scale,
            "source": self.source,
            "target_window_id": self.target_window_id,
        }


class DesktopBackend(Protocol):
    """CUL backend: one instance = one fresh CUL subprocess for one run.

    Implemented by ``host_bridge.cul_mcp`` (stdio MCP client to the
    pinned binary). All methods take the request's CancelToken and must
    kill the CUL subprocess tree when it fires, so a timed-out control
    call can never deliver input late (R1). Results are NORMALIZED dicts
    (see each method): the service asserts on the normalized ``route``
    enum, never on raw CUL message text.
    """

    @property
    def client_name(self) -> str: ...

    def spawn(self, *, for_read: bool = False, token: CancelToken | None = None) -> None: ...
    def stop(self) -> bool:
        """Kill the CUL process tree; True only when its death is confirmed.

        Returns True only when the process tree is confirmed dead (the
        leader reaped and no group member alive) or there was no process
        to kill. Returns False when the kill ran but completion is
        unconfirmed — the bounded wait timed out, or the group is still
        alive (DOT [FINDING] P1 2026-12-07 21:21: a normal return of
        stop() is not proof the tree died). The backend is terminal
        either way (it refuses further calls after stop()); a repeat
        call re-probes the recorded group and may upgrade an
        unconfirmed outcome. Never raises.
        """

    @property
    def stopped(self) -> bool: ...

    def is_call_in_flight(self, token: CancelToken | None = None) -> bool:
        """True while this backend is inside a call (see _call).

        The daemon-timeout backstop (E6, wave 15 F4) uses it to stop
        a run only when the timed-out work was executing on that
        run's own backend — a timeout in the doctor/availability
        probe must not kill a healthy run backend. With a token
        (DOT [FINDING] P2 2026-12-04 15:43, residual of wave 15
        F4), True only while THAT request's call is in flight on
        this backend; a backend busy with someone else's call
        answers False. token=None keeps the any-call answer.
        """

    def doctor(self, *, token: CancelToken | None = None) -> dict[str, object]:
        """Raw doctor result: readiness + blockers + capabilities."""

    def list_windows(self, *, token: CancelToken | None = None) -> list[WindowInfo]: ...
    def focused_window(self, *, token: CancelToken | None = None) -> WindowInfo | None: ...
    def get_app_state(
        self,
        *,
        app_id: str | None = None,
        pid: int | None = None,
        window_id: int | None = None,
        include_screenshot: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        """Normalized: snapshot_id, app_id, window (WindowInfo|None),
        nodes (list[TreeNode]), node_count, truncated, tree_scoped,
        backend, message."""

    def activate_window(
        self, *, window_id: int, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Normalized action result: ok, route, message, snapshot_id."""

    def click_element(
        self, *, element_index: int, snapshot_id: str, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Semantic AT-SPI invoke. Normalized action result."""

    def set_value(
        self, *, element_index: int, snapshot_id: str, text: str, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Semantic AT-SPI set. Normalized action result (+verified)."""

    def type_text_focused(
        self, *, text: str, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Portal (or AT-SPI fallback, F6) text input. Normalized action result."""

    def press_key(
        self, *, key: str, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Portal-chord key press. Normalized action result."""

    def click_at(
        self, *, x: int, y: int, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Coordinate click (portal pointer session). Normalized action result."""

    def screenshot(
        self,
        *,
        window_id: int | None = None,
        full_screen: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        """Normalized: mime_type, source, width, height,
        coordinate_width, coordinate_height, scale, data (bytes),
        cropped_to_window, window_title, format."""

    def get_indicator_state(self, *, token: CancelToken | None = None) -> dict[str, object]:
        """Parsed GetIndicatorState JSON from the GNOME Shell extension
        D-Bus interface (visible, agent, tool, text, pointer, ...)."""

    def announce_indicator(self, *, tool: str, token: CancelToken | None = None) -> None:
        """Show this agent's pill for ``tool`` before dispatch (§9.3).

        Agent + tool only, through the upstream indicator helper;
        raises DesktopError(indicator_unavailable) when the helper
        cannot be reached. The service then waits for the extension
        state to prove the pill visible before dispatching."""


def _normalize_client_type(raw: object) -> str:
    """Map CUL's WindowInfo.client_type to wayland|x11|unknown."""
    value = str(raw or "").strip().lower()
    if value in ("wayland", "x11"):
        return value
    return "unknown"


def _normalize_app_id(app_id: str | None) -> str | None:
    """Bare app_id for comparison: CUL/extension windows report a
    trailing '.desktop' suffix (live probe 2026-12-02: list_windows
    returns 'org.gnome.TextEditor.desktop'), while the config
    allowlist/elevation lists name the bare id (schema §9a). Strip one
    trailing '.desktop' for COMPARISON only — the verbatim id is still
    passed to the backend (get_app_state needs the suffixed form; a
    bare app_id poisons the call to 0 nodes, probe 2026-12-02)."""
    if app_id is None:
        return None
    if app_id.endswith(".desktop"):
        return app_id[: -len(".desktop")]
    return app_id


def _as_int(value: object, default: int = 0) -> int:
    """Coerce an untyped mapping value to int (a bool is not an int here)."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _as_float(value: object, default: float = 0.0) -> float:
    """Coerce an untyped mapping value to float (a bool is not a number here)."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _window_from_raw(raw: dict[str, object]) -> WindowInfo:
    bounds_raw = raw.get("bounds")
    bounds: dict[str, int] = {"x": 0, "y": 0, "width": 0, "height": 0}
    if isinstance(bounds_raw, dict):
        for key in ("x", "y", "width", "height"):
            value = bounds_raw.get(key)
            if isinstance(value, (int, float)):
                bounds[key] = int(value)
    pid = raw.get("pid")
    workspace_raw = raw.get("workspace")
    workspace = (
        int(workspace_raw)
        if isinstance(workspace_raw, (int, float)) and not isinstance(workspace_raw, bool)
        else None
    )
    return WindowInfo(
        window_id=_as_int(raw.get("window_id", 0)),
        app_id=(str(raw["app_id"]) if raw.get("app_id") is not None else None),
        title=(str(raw["title"]) if raw.get("title") is not None else None),
        bounds=bounds,
        client_type=_normalize_client_type(raw.get("client_type")),
        backend=str(raw.get("backend", "") or ""),
        focused=bool(raw.get("focused", False)),
        hidden=bool(raw.get("hidden", False)),
        pid=int(pid) if isinstance(pid, (int, float)) else None,
        wm_class=(str(raw["wm_class"]) if raw.get("wm_class") is not None else None),
        workspace=workspace,
    )


def _node_from_raw(raw: dict[str, object]) -> TreeNode:
    bounds_raw = raw.get("bounds")
    bounds: dict[str, int] | None = None
    if isinstance(bounds_raw, dict):
        bounds = {}
        for key in ("x", "y", "width", "height"):
            value = bounds_raw.get(key)
            if isinstance(value, (int, float)):
                bounds[key] = int(value)
    states_raw = raw.get("states") or []
    states = tuple(str(item) for item in states_raw) if isinstance(states_raw, list) else ()
    caret = raw.get("caret_offset")
    parent = raw.get("parent_index")
    depth = raw.get("depth")
    actions_raw = raw.get("actions")
    actions: tuple[str, ...] = ()
    if isinstance(actions_raw, list):
        parsed: list[str] = []
        for item in actions_raw:
            if isinstance(item, str) and item:
                parsed.append(item)
            elif isinstance(item, dict):
                name = item.get("name")
                if isinstance(name, str) and name:
                    parsed.append(name)
        actions = tuple(parsed)
    return TreeNode(
        index=_as_int(raw.get("index", 0)),
        role=str(raw.get("role", "") or ""),
        name=(str(raw["name"]) if raw.get("name") is not None else None),
        states=states,
        bounds=bounds,
        value=(str(raw["value"]) if raw.get("value") is not None else None),
        text=(str(raw["text"]) if raw.get("text") is not None else None),
        caret_offset=int(caret) if isinstance(caret, (int, float)) else None,
        object_ref=(str(raw["object_ref"]) if raw.get("object_ref") is not None else None),
        parent_index=int(parent) if isinstance(parent, (int, float)) else None,
        depth=int(depth) if isinstance(depth, (int, float)) else 0,
        actions=actions,
    )


def _has_content_tree(nodes: list[TreeNode]) -> bool:
    """True when the tree exposes content controls, not just chrome.

    E2 (VS Code with accessibility off): 2 nodes, window + menu — no
    content. A window whose tree has only CHROME_ROLES is visual-only.
    """
    return any(node.role not in CHROME_ROLES for node in nodes)


def _focused_node(nodes: list[TreeNode]) -> TreeNode | None:
    for node in nodes:
        if "focused" in node.states:
            return node
    return None


# CUL's own click rule (server.rs:10482/10496, pinned v0.7.62):
# the element's FIRST AT-SPI action decides. Only click/press/toggle
# are invoked as the primary action; anything else (activate,
# clipboard.copy, buffer.delete-line, ...) — or no action at all —
# falls through to a POINTER click at the element's center. The
# service's semantic click is AT-SPI-only, so a node without a
# click-equivalent first action is refused pre-dispatch
# (``no_atspi_action``) instead of reaching CUL.
CLICK_EQUIVALENT_ACTIONS: Final = frozenset({"click", "press", "toggle"})


def _has_click_equivalent_action(node: TreeNode) -> bool:
    return bool(node.actions) and node.actions[0].lower() in CLICK_EQUIVALENT_ACTIONS


def _is_password_node(node: TreeNode | None) -> bool:
    # Any role name containing "password" is a password field: CUL's
    # own confirmed list is "password text" / "PasswordText" /
    # "PASSWORD TEXT" / "password entry" (server.rs:20634), and the
    # role vocabulary has no non-password role with "password" in
    # its name. The backend additionally rewrites the role of real
    # GTK4 password entries to "password text" (their role NAME is
    # "text box"; only the AT-SPI enum says password).
    return node is not None and "password" in node.role.lower()


def _require_unique_focused_node(nodes: list[TreeNode], op: str) -> TreeNode:
    """The single focused node an input op may target (Codex #213 wave 4,
    P1 4780436819).

    With no focused node the password/editable checks were skipped
    (_is_password_node(None) is False, the editable check is guarded by
    `focused is not None`) and the input went to whatever the OS had
    focused — possibly a password field. With several nodes claiming
    focus the target is ambiguous (the first one wins by accident).
    Input needs exactly one known focused node; the caller still runs
    the password/editable checks on it.
    """
    focused = [node for node in nodes if "focused" in node.states]
    if not focused:
        raise DesktopError(
            "no_focused_element",
            f"{op}: no focused element in the fresh tree; refusing input "
            "into an unverified OS-focused element (it may be a password field)",
        )
    if len(focused) > 1:
        raise DesktopError(
            "ambiguous_focus",
            f"{op}: {len(focused)} elements claim focus "
            f"({[node.index for node in focused]}); refusing input into an ambiguous target",
        )
    return focused[0]


def _require_complete_tree(pre_state: dict[str, object], op: str) -> None:
    """Refuse a dispatch decision on a truncated tree (Codex #213 wave 6,
    P1 4781425030).

    ``pre_state["truncated"]`` is set on incomplete trees: the CUL walk
    itself stopped early (Codex #213 wave 12, P1 4790338019 — the
    adapter latches the walk flag, so a successful spill/page fetch
    never clears it), the CUL spill/page fetch failed, or the service
    caps MAX_OBSERVE_DEPTH / MAX_OBSERVE_NODES dropped nodes — but
    nothing checked it before dispatch. A focused password node in the
    dropped tail is invisible: the visible prefix yields exactly one
    focused node, it passes the password/editable checks, and the input
    goes to real OS focus. The same holds for click_at's point-check
    (_node_at_point sees only the truncated list). Refuse BEFORE
    dispatch (typed error, no dispatch). Visual-only calls (no tree at
    all) do not consult a tree and are unaffected — that boundary is
    F1/PD-002, not this finding.
    """
    if pre_state.get("truncated"):
        raise DesktopError(
            "truncated_tree",
            f"{op}: the accessibility tree is truncated (nodes were "
            "dropped by the CUL fetch or the service caps); a focused "
            "or password element may be in the unseen tail, so no input "
            "is dispatched on this tree — observe the app again",
        )


def _is_elevation_window(window: WindowInfo, elevation_app_ids: tuple[str, ...]) -> bool:
    normalized = _normalize_app_id(window.app_id)
    return normalized is not None and normalized in {
        _normalize_app_id(entry) for entry in elevation_app_ids
    }


def _trim_str(value: str | None, cap: int) -> str | None:
    """Silent trim for unbounded caller-data strings (same discipline
    as _bounded_window_public)."""
    return value[:cap] if isinstance(value, str) else value


def _shorten_public_node(public: dict[str, object], budget: int) -> dict[str, object] | None:
    """Trim name/value/text (by code points) until the serialized form fits ``budget``.

    (Codex #213 wave 18, P2 4804371008): a first node that alone exceeds
    the page budget is shortened to fit instead of dropping the whole
    page — its identity (index/role/bounds) is kept and as much content
    as fits. One code point serializes to 1-12 escaped chars (an astral
    emoji is 12), so removing ``excess`` code points from the longest
    field removes at least ``excess`` serialized chars; the loop moves
    to the next field when one is emptied. Returns None when even the
    fixed overhead alone exceeds the budget (the node cannot be
    represented at all) — the caller then excludes it.
    """
    public = dict(public)
    size = len(json.dumps(public).encode("utf-8"))
    while size > budget:
        fields = [
            name
            for name in ("name", "value", "text")
            if isinstance(public.get(name), str) and public[name]
        ]
        if not fields:
            return None
        longest = max(fields, key=lambda name: len(str(public[name])))
        value = str(public[longest])
        cut = min(len(value), size - budget)
        public[longest] = value[: len(value) - cut]
        size = len(json.dumps(public).encode("utf-8"))
    return public


def _bounded_nodes_public(nodes: list[TreeNode]) -> tuple[list[dict[str, object]], bool]:
    """Public node list within MAX_TREE_BYTES, with an honest truncated flag.

    (Codex #213 wave 4, P2 4780436835): _read_app_state caps only node
    count/depth; a single text node with a large document blew the 64 KiB
    bridge frame and the daemon backstop replaced a successful observe
    with internal_error. The page is by serialized bytes (like
    list_windows): nodes are kept in order until the budget is spent,
    long strings are trimmed by TreeNode.to_public, and any cut or trim
    sets truncated. The internal state is untouched — the verification
    paths (_pre_dispatch/_reobserve) keep the full tree.

    (Codex #213 wave 18, P2 4804371008): the budget also applies to the
    FIRST node — the old ``if public_nodes and ...`` skipped the check
    while the page was empty, so one emoji-heavy node (4096 astral chars
    per field serialize to ~98 KiB) was returned whole with
    ``truncated=false``. A first node that does not fit is shortened to
    the remaining budget (see _shorten_public_node) instead of dropping
    the whole page; only a node whose fixed overhead alone exceeds the
    budget is excluded.
    """
    public_nodes: list[dict[str, object]] = []
    used = 0
    trimmed = False
    for node in nodes:
        public = node.to_public()
        for attr in ("name", "value", "text"):
            raw = getattr(node, attr)
            shown = public[attr]
            if isinstance(raw, str) and isinstance(shown, str) and len(shown) < len(raw):
                trimmed = True
        size = len(json.dumps(public).encode("utf-8"))
        if used + size > MAX_TREE_BYTES:
            if not public_nodes:
                # First node: shorten it to the budget instead of
                # returning an empty page.
                shortened = _shorten_public_node(public, MAX_TREE_BYTES - used)
                if shortened is not None:
                    public_nodes.append(shortened)
                    used += len(json.dumps(shortened).encode("utf-8"))
                    trimmed = True
                    continue
            trimmed = True
            break
        public_nodes.append(public)
        used += size
    return public_nodes, trimmed


def _bounded_window_public(window: WindowInfo) -> dict[str, object]:
    """Public window record with long strings trimmed (list_windows bound).

    Titles / app ids / wm_class come from the window manager and are
    unbounded; a single 100 KiB title would blow the bridge frame on its
    own. The char caps bound ONE record only — the page is bounded in
    bytes by _bounded_windows_public (Codex #213 wave 18, P2 4804371008).
    """
    public = window.to_public()
    for name, cap in (
        ("app_id", _LIST_WINDOW_APP_ID_CHARS),
        ("title", _LIST_WINDOW_TITLE_CHARS),
        ("wm_class", _LIST_WINDOW_WM_CLASS_CHARS),
    ):
        value = public.get(name)
        if isinstance(value, str) and len(value) > cap:
            public[name] = value[:cap]
    return public


def _bounded_windows_public(
    windows: list[WindowInfo],
) -> tuple[list[dict[str, object]], bool]:
    """Public window page within MAX_WINDOWS_PAGE_BYTES, with an honest truncated flag.

    (Codex #213 wave 18, P2 4804371008, sweep): the count cap
    (MAX_LIST_WINDOWS) + char trims in _bounded_window_public do not
    bound the page in BYTES — 32 emoji titles serialize to ~82 KiB and
    the daemon backstop replaces the list with internal_error. Windows
    are kept in order until the budget is spent; a cut sets truncated.
    A single record (~2.6 KiB worst: 128/64/64 chars at 12 escaped
    chars each + fixed fields) always fits the budget, so no shortening
    path is needed here — unlike _bounded_nodes_public, whose first
    node can exceed the whole budget on its own.
    """
    public_windows: list[dict[str, object]] = []
    used = 0
    truncated = False
    for window in windows:
        public = _bounded_window_public(window)
        size = len(json.dumps(public).encode("utf-8"))
        if used + size > MAX_WINDOWS_PAGE_BYTES:
            truncated = True
            break
        public_windows.append(public)
        used += size
    return public_windows, truncated


# Observe wait for the run transaction lock (Codex #213 wave 9,
# P2 4784432272): an observe that cannot acquire the lock within the
# request token's remaining time (capped at this value — a token with
# no deadline would otherwise wait forever behind an abandoned
# control worker) fails as request_timeout instead of wedging.
_TX_LOCK_OBSERVE_WAIT_S: Final[float] = 30.0


def _bounded_str_page(
    values: list[object], *, max_entries: int, max_chars: int
) -> tuple[list[str], int, bool]:
    """Bounded page of strings for a response (Codex #213 wave 9,
    P2 4784432224): at most ``max_entries`` entries, each trimmed to
    ``max_chars``. Returns (page, total, truncated) — the same shape
    as list_windows, so a merely-large config keeps working and the
    64 KiB bridge frame can never be blown by a verbatim list.
    ``truncated`` marks dropped entries only (a trimmed entry is
    still present, as in _bounded_window_public).
    """
    total = len(values)
    page = [str(value)[:max_chars] for value in values[:max_entries]]
    return page, total, total > len(page)


class _StoppingBackend:
    """Backends of one run whose kill is in flight or unconfirmed.

    ``backends`` holds every backend of the run whose tree death is
    not yet CONFIRMED (a live read backend can be spawned after an
    unconfirmed STOP, so one run can accumulate several); ``done``
    is set while no stop() call for this entry is in flight;
    ``stopped`` is True only when every kill is confirmed — the
    backend reported the process tree dead (DOT [FINDING] P1
    2026-12-07 21:21: a normal return of stop() is not proof, the
    bounded kill can time out with the tree alive). A repeat STOP
    joins ``done`` and re-probes an unconfirmed kill; a confirmed
    kill unregisters that backend, an unconfirmed one keeps it
    retained PAST the stopped-mark TTL (TD 2026-12-12 variant B:
    600 s is retention, not proof of death) so a repeat STOP or
    shutdown() can re-probe it instead of orphaning a possibly-live
    process. Retained backends count against MAX_LIVE_BACKENDS, so
    retention is bounded by fail-closed admission, never by
    evicting a live risk.
    """

    def __init__(self, backend: DesktopBackend) -> None:
        self.backends: list[DesktopBackend] = [backend]
        self.done = threading.Event()
        self.done.set()
        self.in_flight = 0
        # id()s of backends whose stop() is in flight right now
        # (review 6318485458 P3-1): a second _stop_one for the same
        # backend joins that stop instead of calling stop() on the
        # same object concurrently. The entry holds a strong ref to
        # every backend in ``backends``, so the id is stable while
        # it is in this set.
        self.stopping: set[int] = set()

    @property
    def stopped(self) -> bool:
        return not self.backends


class _RunTxLockEntry:
    """One run's transaction lock + its live-reference count.

    The count is the number of threads that fetched the lock and have
    not released it yet (holders + waiters). The entry is deleted only
    when the count reaches zero — so a thread that fetched the lock
    while another held it never sees the entry vanish under it and
    never creates a second lock for the same run (which would silently
    break the wave-7 Option-A serialization).
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.refs = 0


class _RunTxLockGuard:
    """One fetch of a run's transaction lock (``with`` protocol).

    Acquiring is the ``with`` entry; release + unref is the exit.
    The guard holds the ENTRY (not just the key): if the entry was
    already replaced in the map by the time this guard exits, the
    unref lands on the orphaned entry and never deletes a live one.
    """

    def __init__(
        self,
        service: HostDesktopService,
        key: tuple[str | None, str | None],
        entry: _RunTxLockEntry,
        *,
        timeout: float | None = None,
    ) -> None:
        self._service = service
        self._key = key
        self._entry = entry
        self._timeout = timeout
        self._acquired = False

    def __enter__(self) -> threading.Lock:
        if self._timeout is None:
            self._entry.lock.acquire()
        elif not self._entry.lock.acquire(timeout=self._timeout):
            # Timed out: __exit__ never runs when __enter__ raises,
            # so unref the fetch here — otherwise the entry leaks and
            # the delete-at-zero never fires (Codex #213 wave 9,
            # P2 4784432272).
            self._service._release_run_tx_lock(self._key, self._entry)
            raise DesktopError(
                "request_timeout",
                "could not acquire the run transaction lock within the "
                "request deadline: a control transaction of the same "
                "run is still in flight; the read is refused rather "
                "than wedged behind it",
            )
        self._acquired = True
        return self._entry.lock

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            if self._acquired:
                self._entry.lock.release()
        finally:
            self._service._release_run_tx_lock(self._key, self._entry)


class HostDesktopService:
    """Daemon-side hybrid DesktopBackend (schema §4, ADR-A1..A14).

    Owns the CUL subprocess lifecycle (one fresh process per run),
    pre-dispatch gates (allowlist, route, window, indicator, snapshot/
    screenshot binding, password/elevation hard deny), post-action route
    assertion + re-observation (§4.9), metadata-only effects, and STOP.
    """

    def __init__(
        self,
        config: DesktopConfig,
        *,
        backend_factory: typing.Callable[[], DesktopBackend] | None = None,
        effect_emitter: EffectEmitter | None = None,
        broker_client: BrokerClient | None = None,
    ) -> None:
        self.config = config
        # Split boundary (§9.2): backends spawn CUL through the
        # broker when a client is wired; default None = local spawn.
        self._broker_client = broker_client
        self._effect_emitter = effect_emitter
        self._lock = threading.RLock()
        # run_key -> entry serializing the whole control transaction
        # (pre-dispatch check -> dispatch -> re-observation) of the
        # focus-addressed ops for one run (Codex #213 wave 7,
        # P1 4782114055). The lock is per (principal_id, run_id): two
        # concurrent connections for the SAME run serialize; different
        # runs proceed independently. STOP never takes this lock —
        # _mark_run_stopped / _is_run_stopped use only self._lock — so
        # a run can always be stopped mid-transaction. Entries are
        # refcounted (Codex #213 wave 8, P2 4783631569): the entry is
        # deleted when its last holder/waiter releases it, so the map
        # holds only locks of live transactions, never finished runs.
        self._run_tx_locks: dict[tuple[str | None, str | None], _RunTxLockEntry] = {}
        # Set by shutdown(): no new backend may be published after
        # this service is closed (Codex #213 wave 5, P1 4780801540).
        self._closed = False
        # run_key (principal_id, run_id) -> backend (one CUL process each)
        self._backends: dict[tuple[str | None, str | None], DesktopBackend] = {}
        # run_key -> last-use monotonic time, for the idle reap / LRU
        # eviction (Codex #213 wave 1, P1 4764730628).
        self._backend_last_used: dict[tuple[str | None, str | None], float] = {}
        # run_key -> spawns in flight (Codex #213 wave 3, P1 4765426205):
        # the live-backend cap counts reservations as well as live
        # backends, so concurrent spawns cannot over-commit it.
        self._pending_spawns: dict[tuple[str | None, str | None], int] = {}
        # screenshot_id -> ScreenshotMeta (bounded registry, TTL)
        self._screenshots: dict[str, ScreenshotMeta] = {}
        # snapshot_id -> (app_id, window_id, created_at_mono, identities)
        # identities: element_index -> object_ref of the OBSERVED tree
        # (fail-closed identity binding for click/set_text, live A2).
        self._snapshots: dict[str, tuple[str | None, int | None, float, dict[int, str | None]]] = {}
        # run_key -> expiry_mono for runs stopped by UNVERIFIED/window change
        self._stopped_runs: dict[tuple[str | None, str | None], float] = {}
        # principal_id -> expiry_mono of the fail-closed dispatch
        # block set when the principal's stopped-mark capacity is
        # exhausted (slice 73, K-12). Strictly principal-scoped
        # (slice 75): the None key is the unbound principal
        # itself, never a global block for other principals.
        self._stopped_overflow: dict[str | None, float] = {}
        # Doctor availability cache (probe()).
        self._doctor_cache: dict[str, object] | None = None
        self._doctor_cache_at: float = 0.0
        # In-flight doctor probe (Codex #213 wave 5, P1 4780801546):
        # (event, cache_at) of the probe currently running, or None.
        # Concurrent health()/probe() callers wait on the event and
        # share the result instead of spawning a backend each.
        self._doctor_inflight: tuple[threading.Event, float] | None = None
        # Transient doctor-probe backend (Codex #213 wave 9,
        # P2 4784432284): the prober's backend is not in _backends, so
        # shutdown() takes it from here instead — otherwise the probe
        # outlives shutdown and the daemon exit orphans it.
        self._doctor_backend: DesktopBackend | None = None
        # Transient recovery backends (Codex #213 wave 10,
        # P2 4786068880): _best_effort_observe spawns one per cancelled
        # call; like _doctor_backend they are not in _backends, so
        # shutdown() takes them from here instead — otherwise a
        # shutdown racing the abandoned worker returns while a CUL
        # process is still alive.
        self._recovery_backends: set[DesktopBackend] = set()
        # In-flight spawns (DOT [FINDING] 2026-12-03 16:51, P2):
        # every spawn — _backend_for, doctor probe, recovery observe
        # — reserves here before spawning outside the lock and
        # releases only once the spawn attempt has settled (spawned
        # backend stopped on the closed path, or published).
        # shutdown() waits on the event (bounded, lock released) so
        # no CUL process can start after shutdown() returns.
        self._spawns_inflight: int = 0
        self._spawns_settled: threading.Event = threading.Event()
        self._spawns_settled.set()
        # DOT [FINDING] 2026-12-03 17:22 (P2, shutdown recovery):
        # the spawn-settle wait result — None until shutdown() runs,
        # True when every reserved spawn settled inside the bounded
        # wait, False when the wait timed out. Reported by health()
        # so a timeout is distinguishable from completion instead of
        # silently equated with it.
        self._shutdown_spawns_settled: bool | None = None
        # Pre-spawn backends (same finding): _backend_for creates its
        # backend by factory but publishes it nowhere until Phase 3,
        # so shutdown() could not reach it to stop it before the fork.
        # The backend is registered here at reservation time (under
        # the same lock, with a closed re-check) and discarded at
        # settle, so the shutdown sweep stops it and spawn() refuses
        # it before exec. The doctor/recovery backends need no set
        # of their own — they are already registered (_doctor_backend
        # / _recovery_backends) before spawning.
        self._pre_spawn_backends: set[DesktopBackend] = set()
        # In-flight/unconfirmed STOPs (Greptile #213: STOP/shutdown
        # race; slice S): a backend popped from _backends stays
        # registered here — run_key -> _StoppingBackend — until its
        # kill is CONFIRMED, past the stopped-mark TTL; a repeat STOP
        # joins/re-probes it and shutdown() waits for it. Retained
        # entries count against MAX_LIVE_BACKENDS (bounded capacity,
        # fail-closed admission).
        self._stopping_backends: dict[tuple[str | None, str | None], _StoppingBackend] = {}
        # id(backend) -> weakref for backends whose kill is CONFIRMED
        # (review 6318485458 P3-2): a stale _stop_one caller holding
        # an already-confirmed backend must not re-register the dead
        # backend (a raising repeat stop() would retain it forever).
        # The weakref drops the record with the object, so a recycled
        # id can never alias a fresh backend; the identity re-check
        # in _stop_confirmed_locked is the second guard. A spawn of
        # the same object clears the record (the real backend is
        # terminal after stop, but the service never assumes it).
        self._confirmed_stop_ids: dict[int, weakref.ref[DesktopBackend]] = {}
        # Cancelled-but-possibly-sent calls (U7 rev.2): the daemon
        # answers request_timeout and closes the connection before the
        # best-effort re-observe finishes, so the observed state is
        # recorded here (metadata-only, bounded) and exposed via
        # health() instead of riding the (already sent) response.
        self._unverified_observations: list[dict[str, object]] = []
        if backend_factory is None:
            backend_factory = self._default_backend_factory
        self._backend_factory = backend_factory
        # Count unconfirmed stale screenshot files left by a previous
        # run (Codex #213 wave 5, P2 4780801560 — see
        # _gc_startup_screenshots; the GC deletes nothing since DOT
        # [FINDING] 2026-12-03 17:49 — no trusted creation record).
        self._gc_startup_screenshots()

    # -- lifecycle -----------------------------------------------------

    def _default_backend_factory(self) -> DesktopBackend:
        # Lazy import: cul_mcp imports DesktopError/DesktopBackend from
        # this module, so a top-level import would cycle.
        from host_bridge.cul_mcp import CulMcpBackend

        return CulMcpBackend(self.config, broker_client=self._broker_client)

    def bind_effect_emitter(self, emitter: EffectEmitter | None) -> None:
        self._effect_emitter = emitter

    # -- retained unconfirmed stops (STOP/TTL slice S) ------------------

    def _backend_load_locked(self) -> int:
        """Backends counting against MAX_LIVE_BACKENDS; caller holds the lock.

        Live backends + pending spawn reservations + retained
        in-flight/unconfirmed kills. A retained unconfirmed backend
        is a possibly-live CUL tree, so it holds its slot until a
        re-probe confirms death: admission fails closed
        (too_many_backends) instead of evicting the live risk or
        letting retention grow past the cap (TD 2026-12-12 variant
        B, bounded capacity).
        """
        return (
            len(self._backends)
            + sum(self._pending_spawns.values())
            + sum(len(entry.backends) for entry in self._stopping_backends.values())
        )

    def _register_stopping_locked(
        self, run_key: tuple[str | None, str | None], backend: DesktopBackend
    ) -> _StoppingBackend:
        """Track ``backend`` as stopping/unconfirmed for ``run_key``.

        Caller holds the lock. Registration happens BEFORE the lock
        is released for stop(), so a concurrent STOP/shutdown/admission
        always sees the possibly-live tree. Merges into the run's
        existing entry (a read backend spawned after an unconfirmed
        STOP is a second tree of the same run, not a replacement).
        """
        entry = self._stopping_backends.get(run_key)
        if entry is None:
            entry = _StoppingBackend(backend)
            self._stopping_backends[run_key] = entry
        elif all(existing is not backend for existing in entry.backends):
            entry.backends.append(backend)
        return entry

    def _stop_confirmed_locked(self, backend: DesktopBackend) -> bool:
        """True when ``backend``'s kill was already confirmed.

        Caller holds the lock. The record is keyed by id() but
        verified by identity through the weakref, so a recycled id
        of a dead backend never aliases a fresh one.
        """
        ref = self._confirmed_stop_ids.get(id(backend))
        return ref is not None and ref() is backend

    def _mark_stop_confirmed_locked(self, backend: DesktopBackend) -> None:
        """Record ``backend``'s confirmed kill; caller holds the lock."""
        backend_id = id(backend)

        def forget(_ref: weakref.ref[DesktopBackend], bid: int = backend_id) -> None:
            self._confirmed_stop_ids.pop(bid, None)

        try:
            self._confirmed_stop_ids[backend_id] = weakref.ref(backend, forget)
        except TypeError:
            # A backend that cannot be weak-referenced gets no
            # record: _stop_one then re-probes it like before
            # (fail-closed, never a skipped kill).
            pass

    def _forget_stop_confirmed_locked(self, backend: DesktopBackend) -> None:
        """Drop the confirmed record before (re)spawning ``backend``.

        Caller holds the lock. Spawn sites call this so a backend
        object that starts a new tree is never treated as already
        confirmed dead by a later _stop_one.
        """
        if self._stop_confirmed_locked(backend):
            self._confirmed_stop_ids.pop(id(backend), None)

    def _drop_stopping_entry_locked(
        self, run_key: tuple[str | None, str | None], entry: _StoppingBackend
    ) -> None:
        """Unregister an emptied stopping entry; caller holds the lock.

        Refreshes the stopped mark by a full retention TTL from the
        confirmation — confirmation after the original expiry must
        not instantly re-admit the stopped run.
        """
        if not entry.backends and self._stopping_backends.get(run_key) is entry:
            del self._stopping_backends[run_key]
            if run_key in self._stopped_runs:
                self._stopped_runs[run_key] = time.monotonic() + STOPPED_RUN_MARK_TTL_S

    def _stop_one(self, run_key: tuple[str | None, str | None], backend: DesktopBackend) -> bool:
        """Stop (or re-probe) one backend; retain it while unconfirmed.

        True only when the tree death is CONFIRMED. A raise from
        stop() is an unconfirmed kill, never a success and never
        propagated as one: the backend stays registered so a repeat
        STOP/shutdown re-probes it. When the last retained backend
        of a stopped run confirms, the stopped mark is refreshed by
        a full retention TTL from the confirmation — confirmation
        after the original expiry must not instantly re-admit the
        stopped run.

        One stop() per backend at a time (review 6318485458 P3-1):
        a caller that finds the same backend's stop already in
        flight joins it, then re-checks — confirmed means done,
        still retained means it re-probes sequentially itself. A
        backend whose kill a parallel caller already confirmed is
        never re-registered (P3-2): the confirmed record answers
        True without another stop() that could raise and retain a
        dead backend forever.
        """
        while True:
            with self._lock:
                if self._stop_confirmed_locked(backend):
                    # Drop a stale registration a racing stop_run
                    # may have made before this check.
                    stale = self._stopping_backends.get(run_key)
                    if stale is not None and any(b is backend for b in stale.backends):
                        stale.backends = [b for b in stale.backends if b is not backend]
                        if stale.in_flight <= 0:
                            self._drop_stopping_entry_locked(run_key, stale)
                    return True
                entry = self._register_stopping_locked(run_key, backend)
                if id(backend) not in entry.stopping:
                    entry.stopping.add(id(backend))
                    entry.in_flight += 1
                    entry.done.clear()
                    break
                wait_entry = entry
            wait_entry.done.wait()
        confirmed = False
        try:
            confirmed = backend.stop() is True
        except Exception:  # noqa: BLE001 - a failed stop is unconfirmed
            confirmed = False
        finally:
            with self._lock:
                if confirmed:
                    self._mark_stop_confirmed_locked(backend)
                    entry.backends = [b for b in entry.backends if b is not backend]
                entry.stopping.discard(id(backend))
                entry.in_flight -= 1
                if entry.in_flight <= 0:
                    entry.in_flight = 0
                    entry.done.set()
                self._drop_stopping_entry_locked(run_key, entry)
        return confirmed

    def _reprobe_transient_stops(self) -> None:
        """Re-probe retained doctor/recovery/pre-spawn kills (slice S).

        Transient entries have no run STOP to re-probe them, so
        admission paths call this before refusing on the cap: a tree
        that died since frees its slot, a still-live one keeps it
        (fail-closed). The cul re-probe is read-only and bounded.

        Budget (review 6318485458 P3-3): each re-probe is a full
        kill (up to ~8 s), so it runs only under cap pressure —
        below MAX_LIVE_BACKENDS no admission needs the slot — and
        stops as soon as the load drops below the cap. Callers on
        a cached/fast path therefore never pay it.
        """
        with self._lock:
            if self._closed or self._backend_load_locked() < MAX_LIVE_BACKENDS:
                return
            targets = [
                (key, backend)
                for key in (
                    _DOCTOR_RESERVATION_KEY,
                    _RECOVERY_RESERVATION_KEY,
                    _PRE_SPAWN_STOP_KEY,
                )
                for backend in (
                    self._stopping_backends[key].backends if key in self._stopping_backends else []
                )
            ]
        for key, backend in targets:
            with self._lock:
                if self._backend_load_locked() < MAX_LIVE_BACKENDS:
                    return
            self._stop_one(key, backend)

    def _backend_for(
        self,
        principal_id: str | None,
        run_id: str | None,
        *,
        for_control: bool = False,
        token: CancelToken | None = None,
    ) -> DesktopBackend:
        """The run's CUL backend; spawn a fresh process on first use.

        A stopped run never gets a new backend FOR CONTROL (Codex #213
        wave 2, P1 4764782001), and neither does a run whose previous
        backend kill is still UNCONFIRMED (STOP/TTL slice S: expiry,
        idle reap and LRU eviction are retention, not proof of death —
        the fetch re-probes the retained tree once and refuses typed
        ``desktop_stop_unconfirmed`` while it may still be alive).
        Reads keep working on a stopped/unconfirmed run (final-state
        observation). The spawn itself runs OUTSIDE the lock (Codex
        #213 wave 3, P1 4765426205): reserve -> spawn -> publish, with
        the stopped/unconfirmed state re-checked atomically at publish
        — a STOP that landed mid-spawn refuses the fresh backend
        instead of publishing it. The spawn carries the request's
        CancelToken (wave 13, P2 4791390036). A concurrent spawn for
        the same run publishes exactly one backend; the duplicate is
        stopped (and retained while its kill is unconfirmed).

        Live backends are bounded (wave 1, P1 4764730628): idle
        backends are reaped and the LRU idle backend is evicted past
        the cap. Victims are stopped BEFORE the admission decision
        that their slot would fund (never while holding the lock):
        a confirmed victim frees its slot, an unconfirmed one keeps
        it as a retained entry and admission fails closed with
        too_many_backends instead of evicting the live risk.
        """
        run_key = (principal_id, run_id)
        spawned: DesktopBackend | None = None
        published: DesktopBackend | None = None
        spawn_reserved = False
        # DOT P1 2026-12-13 (#358): the pending-spawn count is
        # settled exactly once, in the same lock hold that either
        # publishes the backend or registers it as stopping. Settling
        # first and registering later (the finally _stop_one) left a
        # window where a concurrent stop_run saw pending=0 and no
        # stopping entry and answered None / stopped: true while the
        # unpublished tree's kill was still unconfirmed.
        pending_settled = False
        pending_discarded = False

        def settle_unpublished_locked(*, pending_already_discarded: bool = False) -> None:
            """Register ``spawned`` as stopping and settle pending.

            Caller holds the lock; the finally _stop_one performs
            the kill (registration is idempotent by identity).
            Phase 3 discards the pending count before its re-checks
            (expiry semantics below) and passes
            ``pending_already_discarded`` — registration still
            lands in the same lock hold, so no observer can see
            the spawn as neither pending nor stopping.
            """
            nonlocal pending_settled, pending_discarded
            assert spawned is not None
            self._register_stopping_locked(run_key, spawned)
            if not pending_already_discarded:
                self._discard_pending(run_key)
                pending_discarded = True
            pending_settled = True

        eviction_attempted = False
        reprobed_own = False
        reprobed_transient = False
        try:
            # Phase 1 — admission under the lock, stopping reap/evict
            # victims outside it and re-checking (each iteration
            # removes at least one backend from _backends, evicts at
            # most once, and re-probes the run's own retained entry at
            # most once, so the loop is bounded).
            while True:
                victims: list[tuple[tuple[str | None, str | None], DesktopBackend]] = []
                with self._lock:
                    # Codex #213 wave 6, P2 4781425017: the control
                    # gate lives HERE, at the fetch — a live
                    # read-spawned backend must never be handed to a
                    # control fetch in a non-Wayland session.
                    if for_control and os.environ.get("XDG_SESSION_TYPE") != "wayland":
                        raise DesktopError(
                            "desktop_unavailable",
                            "desktop.control is unavailable: the daemon is not in a "
                            f"Wayland session (XDG_SESSION_TYPE="
                            f"{os.environ.get('XDG_SESSION_TYPE')!r}); "
                            "run the daemon as a service to offer desktop control",
                        )
                    # Codex #213 wave 5, P1 4780801540: a closed
                    # service publishes no new backend.
                    if self._closed:
                        raise DesktopError(
                            "desktop_unavailable",
                            "desktop service is shut down; no new backend is started",
                        )
                    # Wave 4, P1 4780436823 + slice S: a control fetch
                    # refuses a stopped run even when a backend exists
                    # (a read publish after the mark), and the mark
                    # does not expire while its kill is unconfirmed.
                    if for_control and self._is_run_stopped_locked(run_key):
                        raise DesktopError(
                            "run_stopped",
                            f"run {run_id!r} is stopped "
                            f"({self._stopped_reason_locked(run_key)}); "
                            "no further desktop input is accepted",
                        )
                    entry = self._stopping_backends.get(run_key)
                    if for_control and entry is not None and entry.backends:
                        # The run is not marked stopped (idle reap /
                        # LRU eviction / internal kill), but a previous
                        # tree may still be alive: re-probe it once,
                        # then refuse typed while unconfirmed — new
                        # input is never dispatched beside a
                        # possibly-live tree of the same run.
                        if reprobed_own:
                            raise DesktopError(
                                "desktop_stop_unconfirmed",
                                f"run {run_id!r}: the previous desktop backend "
                                "stop is unconfirmed; no further desktop input "
                                "is accepted until its death is confirmed",
                            )
                        reprobed_own = True
                        victims = [(run_key, backend) for backend in entry.backends]
                    else:
                        backend = self._backends.get(run_key)
                        if backend is not None and not backend.stopped:
                            if not for_control:
                                self._materialize_overflow_mark_locked(run_key)
                            self._backend_last_used[run_key] = time.monotonic()
                            return backend
                        if backend is not None:
                            # Wave 12, P2 4790338042: a cached backend
                            # whose tree was killed internally (a read
                            # timeout in _call) is terminal — drop it
                            # and fall through to a fresh spawn. Slice
                            # S: the internal kill's outcome was never
                            # recorded, so re-probe/retain it like any
                            # other victim instead of orphaning a
                            # possibly-live tree. DOT 2026-12-03 22:05:
                            # dropping the last run-bound resource of a
                            # stopped run refreshes its mark by a full
                            # TTL (existing marks only).
                            del self._backends[run_key]
                            self._backend_last_used.pop(run_key, None)
                            if run_key in self._stopped_runs:
                                self._stopped_runs[run_key] = (
                                    time.monotonic() + STOPPED_RUN_MARK_TTL_S
                                )
                            self._register_stopping_locked(run_key, backend)
                            victims = [(run_key, backend)]
                        else:
                            victims = self._reap_idle_backends_locked()
                            if (
                                not victims
                                and not reprobed_transient
                                and self._backend_load_locked() >= MAX_LIVE_BACKENDS
                                and any(
                                    key in self._stopping_backends
                                    for key in (
                                        _DOCTOR_RESERVATION_KEY,
                                        _RECOVERY_RESERVATION_KEY,
                                        _PRE_SPAWN_STOP_KEY,
                                    )
                                )
                            ):
                                # Retained transient kills have no run
                                # STOP: re-probe them before evicting
                                # or refusing (slice S).
                                reprobed_transient = True
                                victims = [
                                    (key, backend)
                                    for key in (
                                        _DOCTOR_RESERVATION_KEY,
                                        _RECOVERY_RESERVATION_KEY,
                                        _PRE_SPAWN_STOP_KEY,
                                    )
                                    for backend in (
                                        self._stopping_backends[key].backends
                                        if key in self._stopping_backends
                                        else []
                                    )
                                ]
                            if (
                                not victims
                                and self._backend_load_locked() >= MAX_LIVE_BACKENDS
                                and not eviction_attempted
                            ):
                                eviction_attempted = True
                                evicted = self._evict_lru_backend_locked()
                                if evicted is not None:
                                    victims.append(evicted)
                            if not victims:
                                if self._backend_load_locked() >= MAX_LIVE_BACKENDS:
                                    raise DesktopError(
                                        "too_many_backends",
                                        f"too many live desktop backends ({MAX_LIVE_BACKENDS}); "
                                        "wait for a run to finish and retry",
                                    )
                                if not for_control:
                                    self._materialize_overflow_mark_locked(run_key)
                                self._pending_spawns[run_key] = (
                                    self._pending_spawns.get(run_key, 0) + 1
                                )
                                # DOT 2026-12-03 16:51: the spawn
                                # reservation for shutdown().
                                self._reserve_spawn_locked()
                                spawn_reserved = True
                                break
                for victim_key, victim in victims:
                    self._stop_one(victim_key, victim)
            # Phase 2 — spawn OUTSIDE the lock (up to 30 s); stop_run
            # and _mark_run_stopped stay unblocked while this runs.
            spawned = self._backend_factory()
            # Split boundary (§9.2): the broker records the ownership
            # binding at CUL spawn for live_handles reconciliation.
            bind_run = getattr(spawned, "bind_run", None)
            if callable(bind_run):
                bind_run(principal_id, run_id)
            # DOT 2026-12-03 17:22: register the pre-spawn backend
            # where shutdown() can reach it; check + register atomic.
            with self._lock:
                if self._closed:
                    settle_unpublished_locked()
                    raise DesktopError(
                        "desktop_unavailable",
                        "desktop service is shut down; no new backend is started",
                    )
                self._pre_spawn_backends.add(spawned)
                self._forget_stop_confirmed_locked(spawned)
            try:
                spawned.spawn(for_read=not for_control, token=token)
            except Exception:
                with self._lock:
                    # A shutdown stop may have confirmed the
                    # pre-spawn backend while spawn ran; the
                    # partially started tree still needs its own
                    # _stop_one below, not the stale record.
                    self._forget_stop_confirmed_locked(spawned)
                    settle_unpublished_locked()
                raise
            with self._lock:
                # Same staleness on the success path: a confirmed
                # record from a stop that landed mid-spawn predates
                # this tree generation.
                self._forget_stop_confirmed_locked(spawned)
            # Phase 3 — publish under the lock, re-checking the
            # stopped/unconfirmed state (a STOP may have landed while
            # we spawned).
            with self._lock:
                # DOT P1 2026-12-13 (#358): every branch settles the
                # pending count in THIS hold, together with the
                # stopping registration (refusals, duplicate) or the
                # publish — a concurrent stop_run can never observe
                # the spawn as neither pending, published nor
                # stopping while its kill is unconfirmed. The
                # discard itself stays FIRST, before the stopped
                # re-check: the pending count holds the stopped
                # mark against the expiry prune, and an expired
                # mark must stop refusing once the spawn settles
                # (documented expiry semantics) — the registration
                # below is in the same hold, so the order is
                # invisible outside it.
                self._discard_pending(run_key)
                pending_discarded = True
                if self._closed:
                    settle_unpublished_locked(pending_already_discarded=True)
                    raise DesktopError(
                        "desktop_unavailable",
                        "desktop service is shut down; no new backend is started",
                    )
                if for_control and self._is_run_stopped_locked(run_key):
                    settle_unpublished_locked(pending_already_discarded=True)
                    raise DesktopError(
                        "run_stopped",
                        f"run {run_id!r} is stopped "
                        f"({self._stopped_reason_locked(run_key)}); "
                        "no further desktop input is accepted",
                    )
                entry = self._stopping_backends.get(run_key)
                if for_control and entry is not None and entry.backends:
                    settle_unpublished_locked(pending_already_discarded=True)
                    raise DesktopError(
                        "desktop_stop_unconfirmed",
                        f"run {run_id!r}: the previous desktop backend "
                        "stop is unconfirmed; no further desktop input "
                        "is accepted until its death is confirmed",
                    )
                existing = self._backends.get(run_key)
                if existing is not None:
                    # A concurrent spawn published first: keep the winner.
                    settle_unpublished_locked(pending_already_discarded=True)
                    if not for_control:
                        self._materialize_overflow_mark_locked(run_key)
                    self._backend_last_used[run_key] = time.monotonic()
                    published = existing
                    return existing
                if not for_control:
                    self._materialize_overflow_mark_locked(run_key)
                self._backends[run_key] = spawned
                pending_settled = True
                self._backend_last_used[run_key] = time.monotonic()
                published = spawned
                return spawned
        finally:
            if spawn_reserved and not pending_settled:
                # DOT P1 2026-12-13 (#358): the factory raised (no
                # backend exists — settling the pending count is
                # the whole cleanup; before this it leaked, wedging
                # stop_run unconfirmed and holding a cap slot
                # forever), or an unexpected path bypassed the
                # settle sites above. Pending stayed in place until
                # here, so stop_run read the spawn as unconfirmed
                # throughout; register + settle atomically now,
                # before the kill below.
                with self._lock:
                    if spawned is not None and spawned is not published:
                        self._register_stopping_locked(run_key, spawned)
                    if not pending_discarded:
                        self._discard_pending(run_key)
            if spawned is not None and spawned is not published:
                # Our fresh backend lost the publish race, the run was
                # stopped/unconfirmed while we spawned, or spawn
                # raised mid-way — stop it; it must never serve this
                # run, and an unconfirmed kill is retained, not
                # orphaned (slice S).
                self._stop_one(run_key, spawned)
            if spawn_reserved:
                # Settle the reservation only after the unpublished
                # backend above is stopped (DOT 2026-12-03 16:51).
                with self._lock:
                    if spawned is not None:
                        self._pre_spawn_backends.discard(spawned)
                    self._release_spawn_locked()

    def _discard_pending(self, run_key: tuple[str | None, str | None]) -> None:
        """Decrement the pending-spawn count; caller holds the lock."""
        count = self._pending_spawns.get(run_key, 0)
        if count <= 1:
            self._pending_spawns.pop(run_key, None)
        else:
            self._pending_spawns[run_key] = count - 1

    def _reserve_spawn_locked(self) -> None:
        """Mark one spawn in flight; caller holds self._lock.

        DOT [FINDING] 2026-12-03 16:51 (P2, shutdown recovery): the
        reservation covers the spawn window only — from the
        pre-spawn closed check to the post-spawn check (and stop, on
        the closed path). The doctor/recovery leg that follows runs
        outside the reservation, so shutdown() waits at most one
        spawn attempt, never a 60 s doctor leg or an observation.
        """
        self._spawns_inflight += 1
        self._spawns_settled.clear()

    def _release_spawn_locked(self) -> None:
        """Mark one spawn settled; caller holds self._lock."""
        if self._spawns_inflight <= 0:
            return  # defensive: never negative; a double release is swallowed
        self._spawns_inflight -= 1
        if self._spawns_inflight == 0:
            self._spawns_settled.set()

    def _reap_idle_backends_locked(
        self,
    ) -> list[tuple[tuple[str | None, str | None], DesktopBackend]]:
        """Pop backends idle longer than BACKEND_IDLE_TTL_S; caller holds the lock.

        Victims are registered as stopping before the lock is
        released and stopped by the caller outside it: idle expiry
        is retention, not proof of death (slice S), so an
        unconfirmed reap kill is retained and keeps its cap slot.
        """
        now = time.monotonic()
        victims: list[tuple[tuple[str | None, str | None], DesktopBackend]] = []
        for run_key, backend in list(self._backends.items()):
            last_used = self._backend_last_used.get(run_key, 0.0)
            if now - last_used > BACKEND_IDLE_TTL_S:
                del self._backends[run_key]
                self._backend_last_used.pop(run_key, None)
                # Codex #213 wave 10, P1 4786068858: the reap removes
                # the last run-bound resource of a stopped run — the
                # mark must outlive it by a full TTL (process-service
                # rule), or a control call after the original expiry
                # would spawn a fresh backend for the stopped run.
                if run_key in self._stopped_runs:
                    self._stopped_runs[run_key] = now + STOPPED_RUN_MARK_TTL_S
                self._register_stopping_locked(run_key, backend)
                victims.append((run_key, backend))
        return victims

    def _evict_lru_backend_locked(
        self,
    ) -> tuple[tuple[str | None, str | None], DesktopBackend] | None:
        """Pop the least-recently-used backend idle past the grace; caller holds the lock.

        The grace (180 s) exceeds CUL longest single in-flight wait
        (the 120 s portal REQUEST_TIMEOUT), so an evicted backend
        cannot be mid-consent-wait. None = nothing qualifies; the
        caller then fails closed with too_many_backends. The victim
        is registered as stopping before the lock is released and
        stopped by the caller BEFORE the admission its slot would
        fund: eviction is not proof of death (slice S), so an
        unconfirmed eviction kill is retained, keeps its cap slot,
        and the new spawn is refused instead of evicting the live
        risk.
        """
        now = time.monotonic()
        oldest_key: tuple[str | None, str | None] | None = None
        oldest_used = float("inf")
        for run_key, last_used in self._backend_last_used.items():
            if run_key not in self._backends:
                continue
            if now - last_used > BACKEND_IDLE_GRACE_S and last_used < oldest_used:
                oldest_key = run_key
                oldest_used = last_used
        if oldest_key is None:
            return None
        backend = self._backends.pop(oldest_key, None)
        self._backend_last_used.pop(oldest_key, None)
        # Codex #213 wave 10, P1 4786068858: as in the idle reap above —
        # evicting the last run-bound resource of a stopped run refreshes
        # its mark by a full TTL instead of letting the original expiry
        # admit a fresh backend for the stopped run.
        if oldest_key in self._stopped_runs:
            self._stopped_runs[oldest_key] = now + STOPPED_RUN_MARK_TTL_S
        assert backend is not None
        self._register_stopping_locked(oldest_key, backend)
        return oldest_key, backend

    def stop_run(self, principal_id: str | None, run_id: str | None) -> dict[str, object] | None:
        """Kill the run's CUL process tree (STOP semantics: "nothing more
        is sent"). Mirrors the process service's stop result shape:
        ``stopped`` is True only when the tree's death is CONFIRMED
        (like the process service's ``all_final``) — never merely
        because the kill attempt returned, and never because a
        retention TTL expired (TD 2026-12-12 variant B). An
        unconfirmed kill answers the typed ``stopped: False`` +
        ``unconfirmed: True`` and stays retained past the mark TTL
        until a repeat STOP re-probes it to confirmation. The
        stopped-run mark (the admission point that blocks new
        commands) is set unconditionally on every STOP, scoped to
        ``(principal_id, run_id)``, whether or not the kill is
        confirmed. ``None`` means no live backend, no retained
        unconfirmed kill and no pending spawn of this run — nothing
        known alive or still launching to stop. A pending spawn is
        an unconfirmed settlement (DOT P1 2026-12-13 on #358): the
        mark refuses its control publish, but until the spawn
        settles (and its backend is stopped/confirmed) STOP must not
        claim stopped — the daemon would read ``None`` as success.
        """
        run_key = (principal_id, run_id)
        with self._lock:
            # Codex #213 wave 11, P2 4787993801: prune first — every
            # STOP is an admission point. Slice S: the prune never
            # drops a mark/entry whose kill is unconfirmed.
            self._prune_stopped_marks_locked(time.monotonic())
            backend = self._backends.pop(run_key, None)
            self._backend_last_used.pop(run_key, None)
            # Every STOP is an admission point: the mark lands even
            # when there is no live backend — a run with a pending
            # spawn, an already stopped run, or a never-spawned run
            # still refuses further control.
            if backend is not None:
                self._register_stopping_locked(run_key, backend)
            self._record_stopped_mark_locked(run_key)
            pending_spawn = self._pending_spawns.get(run_key, 0) > 0
            entry = self._stopping_backends.get(run_key)
            if entry is None:
                if pending_spawn:
                    return {
                        "run_id": run_id,
                        "desktop": {"stopped": False, "unconfirmed": True},
                    }
                return None
            targets = list(entry.backends)
            join_inflight = backend is None and entry.in_flight > 0
        while join_inflight:
            # Greptile #213 (STOP/shutdown race): a STOP is already in
            # flight for this run — join it instead of reporting
            # success while CUL is still alive, then re-probe below
            # if it finished unconfirmed.
            entry.done.wait()
            with self._lock:
                current = self._stopping_backends.get(run_key)
                if current is None:
                    # The joined STOP confirmed every retained tree.
                    # Review 6318485458 P2: that alone is not
                    # stopped — a spawn reserved while we waited
                    # may still publish a live read backend, and
                    # one may already have published. Re-check
                    # both under the lock before claiming stopped.
                    settled = (
                        self._pending_spawns.get(run_key, 0) == 0
                        and run_key not in self._backends
                        and not pending_spawn
                    )
                    return {
                        "run_id": run_id,
                        "desktop": {"stopped": settled, "unconfirmed": not settled},
                    }
                entry = current
                join_inflight = entry.in_flight > 0
                targets = list(entry.backends)
        # Stop/re-probe every retained tree of the run (a read backend
        # spawned after an earlier unconfirmed STOP is a second tree):
        # stopped only when ALL of them confirm.
        results = [self._stop_one(run_key, target) for target in targets]
        with self._lock:
            retained = run_key in self._stopping_backends
            # Review 6318485458 P2 (same class, main path): the
            # pending-spawn snapshot above predates the kill — a
            # read spawn reserved and/or published while the kill
            # ran must also block the stopped claim.
            pending_now = self._pending_spawns.get(run_key, 0) > 0
            live_now = run_key in self._backends
        # A spawn pending at STOP time may still publish a read
        # backend after the retained trees confirm: settlement is
        # unconfirmed until a repeat STOP sees it settled.
        stopped = (
            all(results) and not retained and not pending_spawn and not pending_now and not live_now
        )
        return {
            "run_id": run_id,
            "desktop": {"stopped": stopped, "unconfirmed": not stopped},
        }

    def stop_run_if_backend_stuck(
        self,
        principal_id: str | None,
        run_id: str | None,
        token: CancelToken | None = None,
    ) -> bool:
        """Stop a run only when the timed-out call is in flight on its own backend (E6 precision).

        Codex #213 wave 15, P2 4799999757: the daemon-timeout backstop
        stopped the run on ANY desktop overrun — including a health
        probe (which runs on the separate doctor backend) and an
        overrun inside the _desktop_availability probe that runs
        BEFORE the handler for every desktop capability. Both killed
        a HEALTHY run backend and set a stop-mark, while the hung
        probe stopped itself through its own lifecycle. DOT [FINDING]
        P2 2026-12-04 15:43 (residual of wave 15 F4): checking only
        that the run's backend is busy is not enough — an
        availability-probe overrun (or a lock wait) can stop the run
        because of someone else's active call. The criterion is the
        link to the specific cancelled request: the run is stopped
        only when the timed-out call's token is still in flight on
        the run's own backend (is_call_in_flight(token): inside
        _call, including the _kill_tree tail after the token fires);
        a run whose backend is busy with another call, or idle, is
        left alone. Returns True when the run was stopped. Never
        raises. (Check-then-stop race, fail-closed: if the worker
        exits _call between the check and the stop, the run is still
        stopped — at check time the timed-out call was in flight on
        this backend, so its state was unknown, and a stopped run is
        the safe outcome for it.)
        """
        run_key = (principal_id, run_id)
        with self._lock:
            backend = self._backends.get(run_key)
            if backend is None:
                return False
            if not backend.is_call_in_flight(token):
                return False
        self.stop_run(principal_id, run_id)
        return True

    def shutdown(self) -> None:
        """Kill every live CUL subprocess (daemon shutdown path)."""
        with self._lock:
            # Codex #213 wave 5, P1 4780801540: close the service
            # FIRST, under the same lock as the publish re-check — a
            # spawn in flight sees the flag in Phase 3 and is refused
            # instead of publishing after shutdown. (In-flight spawns
            # release their own _pending_spawns reservation in Phase 3.)
            self._closed = True
            backends = list(self._backends.items())
            self._backends.clear()
            self._backend_last_used.clear()
            # Codex #213 wave 9, P2 4784432284: the doctor probe's
            # transient backend is not in _backends — take it here so
            # shutdown() stops it too, and wake the probe's waiters
            # (they read the best available state instead of waiting
            # for the probe's deadline).
            doctor_backend = self._doctor_backend
            self._doctor_backend = None
            # Codex #213 wave 10, P2 4786068880: same for the recovery
            # backends (see _best_effort_observe) — a shutdown racing
            # an abandoned worker must stop them too.
            recovery_backends = list(self._recovery_backends)
            self._recovery_backends.clear()
            # DOT [FINDING] 2026-12-03 17:22 (P2, shutdown recovery):
            # same for the pre-spawn backends — _backend_for's backend
            # registered at reservation time, published nowhere yet.
            pre_spawn_backends = list(self._pre_spawn_backends)
            self._pre_spawn_backends.clear()
            # Greptile #213 (STOP/shutdown race): a backend whose
            # STOP is in flight was popped from _backends by
            # stop_run() but is not stopped yet — take it here so
            # shutdown() waits for its kill instead of returning
            # while CUL is still alive.
            stopping_backends = list(self._stopping_backends.items())
            inflight = self._doctor_inflight
            if inflight is not None:
                inflight[0].set()
            # Codex #213 wave 5, P2 4780801560: delete the registered
            # screenshot files — a persistent screenshots dir would
            # otherwise accumulate sensitive frames across restarts.
            # Best-effort; shutdown must not raise.
            screenshots = list(self._screenshots.values())
            self._screenshots.clear()
        # Slice S: every shutdown stop goes through _stop_one, so an
        # unconfirmed kill stays registered (and countable in
        # health()) instead of being silently dropped; _stop_one
        # never raises, so shutdown still cannot raise here.
        for run_key, backend in backends:
            self._stop_one(run_key, backend)
        if doctor_backend is not None:
            self._stop_one(_DOCTOR_RESERVATION_KEY, doctor_backend)
        for backend in recovery_backends:
            self._stop_one(_RECOVERY_RESERVATION_KEY, backend)
        for backend in pre_spawn_backends:
            self._stop_one(_PRE_SPAWN_STOP_KEY, backend)
        for stopping_key, stopping in stopping_backends:
            # The first STOP owns the kill; wait for it to finish
            # (bounded by the backend's own stop, ~2 * CUL_STOP_WAIT_S
            # + joins). No lock held: the first STOP needs it in its
            # finally to unregister. A timeout leaves a warning, as
            # with the spawn-settle wait below.
            if not stopping.done.wait(timeout=_SHUTDOWN_SPAWN_SETTLE_TIMEOUT_S):
                logger.warning(
                    "shutdown() stop wait timed out after %.1fs "
                    "with a STOP still in flight; returning with the "
                    "backend possibly alive",
                    _SHUTDOWN_SPAWN_SETTLE_TIMEOUT_S,
                )
            elif not stopping.stopped:
                # DOT [FINDING] P1 2026-12-07 21:21: the kill
                # finished but its completion is unconfirmed — re-probe
                # the recorded group before returning: the tree may
                # have died since (a pending SIGKILL taking effect).
                # A still-unconfirmed tree stays registered in the
                # closed service (health() counts it); durable
                # retention across a daemon restart is the Execution
                # seam, not claimed here.
                for retained in list(stopping.backends):
                    self._stop_one(stopping_key, retained)
        # DOT [FINDING] 2026-12-03 16:51 (P2, shutdown recovery),
        # hardened 17:22: stopping the collected set alone cannot
        # guarantee no process starts after this returns — a spawn
        # reserved before shutdown may still be in flight, its backend
        # in no collected set yet (not published / registered
        # pre-spawn). The guarantee now has two halves: (1) the
        # pre-spawn registration above + stop() before the fork —
        # every in-flight spawn's backend is stopped here, and
        # spawn() refuses a stopped backend before exec, so a spawn
        # that settles after the sweep cannot fork; a spawn that
        # registered before the sweep is stopped the same way; (2)
        # wait (bounded, lock released — the settling paths need the
        # lock) until every reserved spawn has settled: spawned and
        # stopped on the closed path, or published (then it was taken
        # above). The stops above run first, so a spawn blocked on
        # being stopped (doctor probe) settles at once instead of
        # holding the wait.
        settled = self._spawns_settled.wait(timeout=_SHUTDOWN_SPAWN_SETTLE_TIMEOUT_S)
        with self._lock:
            self._shutdown_spawns_settled = settled
        if not settled:
            # DOT [FINDING] 2026-12-03 17:22 (P2): the 16:51 code
            # ignored the wait result, so a 48 s expiry and real
            # completion were indistinguishable — and the claim said
            # the ban was unconditional. The timeout is recorded
            # (above + health()) and re-swept: a spawn that settles
            # late is stopped here too. No spawn site today can
            # register a backend after the first sweep without
            # consulting _closed (all three re-check it under the
            # lock), so the second sweep is defense-in-depth for a
            # path that does not exist yet — it costs a few stop()
            # calls and closes the window if one ever appears. The
            # pre-fork refusal in (1) is what guarantees the ban,
            # not the wait: the wait only bounds how long shutdown()
            # blocks for the settle.
            logger.warning(
                "shutdown() spawn-settle wait timed out after %.1fs "
                "with spawns still in flight; re-sweeping registered backends",
                _SHUTDOWN_SPAWN_SETTLE_TIMEOUT_S,
            )
            with self._lock:
                late_backends = list(self._backends.items())
                self._backends.clear()
                self._backend_last_used.clear()
                late_doctor = self._doctor_backend
                self._doctor_backend = None
                late_recovery = list(self._recovery_backends)
                self._recovery_backends.clear()
                late_pre_spawn = list(self._pre_spawn_backends)
                self._pre_spawn_backends.clear()
            for late_key, late_backend in late_backends:
                self._stop_one(late_key, late_backend)
            if late_doctor is not None:
                self._stop_one(_DOCTOR_RESERVATION_KEY, late_doctor)
            for late_backend in late_recovery:
                self._stop_one(_RECOVERY_RESERVATION_KEY, late_backend)
            for late_backend in late_pre_spawn:
                self._stop_one(_PRE_SPAWN_STOP_KEY, late_backend)
        with self._lock:
            unconfirmed = sum(len(entry.backends) for entry in self._stopping_backends.values())
        if unconfirmed:
            logger.warning(
                "shutdown() returning with %d unconfirmed desktop "
                "backend kill(s) retained in the closed service; "
                "their trees may still be alive",
                unconfirmed,
            )
        for meta in screenshots:
            self._delete_screenshot_file(meta)

    def _is_run_stopped(self, principal_id: str | None, run_id: str | None) -> bool:
        with self._lock:
            return self._is_run_stopped_locked((principal_id, run_id))

    def _is_run_stopped_locked(self, run_key: tuple[str | None, str | None]) -> bool:
        """Stopped-mark check; caller must hold ``self._lock``.

        Codex #213 wave 10, P1 4786068858: the mark is the ONLY control
        gate for a stopped run. Slice S (TD 2026-12-12 variant B):
        the 600 s expiry is retention, not proof of death — the mark
        is dropped only when no run-bound resource remains AND no
        retained unconfirmed kill exists for the run. While a kill
        is unconfirmed the mark never expires, so expiry can neither
        re-admit the run nor manufacture a vacuous stopped: true.
        Once the kill confirms, _stop_one refreshes the mark by a
        full TTL from the confirmation.
        """
        now = time.monotonic()
        # Strictly principal-scoped (slice 75): only the run's own
        # principal overflow refuses; the None principal's
        # overflow never refuses a named principal and vice versa.
        if now <= self._stopped_overflow.get(run_key[0], 0.0):
            return True
        expiry = self._stopped_runs.get(run_key)
        if expiry is None:
            return False
        if now > expiry:
            if (
                run_key in self._backends
                or run_key in self._pending_spawns
                or run_key in self._stopping_backends
            ):
                return True
            del self._stopped_runs[run_key]
            return False
        return True

    def _prune_stopped_marks_locked(self, now_mono: float) -> None:
        """Drop stopped-run marks that can no longer refuse a control
        call (Codex #213 wave 11, P2 4787993801). Caller must hold
        ``self._lock``. A mark is kept while a run-bound resource
        remains — a live backend, a pending spawn, or a retained
        unconfirmed kill (slice S: the entry is NEVER pruned by TTL;
        only a confirmed re-probe unregisters it, and retention is
        bounded by the MAX_LIVE_BACKENDS admission cap instead of by
        evicting the live risk). Once the last resource is gone the
        mark lives only until its stored expiry, so a STOP of an
        unknown run (no records at all) does not pin the run forever.
        Prune on the STORED expiry, not on raw age — the reap/evict/
        confirm paths refresh the expiry by a full TTL, and pruning
        on age would undo that refresh.
        """
        for run_key, expiry in list(self._stopped_runs.items()):
            if (
                run_key not in self._backends
                and run_key not in self._pending_spawns
                and run_key not in self._stopping_backends
                and now_mono > expiry
            ):
                del self._stopped_runs[run_key]
        for principal_id, expiry in list(self._stopped_overflow.items()):
            if now_mono > expiry:
                del self._stopped_overflow[principal_id]

    def _record_stopped_mark_locked(self, run_key: tuple[str | None, str | None]) -> None:
        """Record a STOP prohibition, fail-closed at capacity.

        Caller must hold ``self._lock``; any backend of the run must
        already be registered as stopping so bound-ness is visible.
        An existing mark refreshes, and a mark with a run-bound
        resource (backend, pending spawn, retained unconfirmed
        kill) is always recorded individually. While the
        principal's overflow block is live a new unbound STOP only
        refreshes it. A new unbound mark is recorded while the
        principal is under MAX_STOPPED_MARKS_PER_PRINCIPAL and
        the total mark budget MAX_STOPPED_MARKS_TOTAL holds; at
        either cap no existing prohibition is evicted (K-12) --
        instead the principal's own unbound marks collapse into
        its principal-wide dispatch block (expiry no earlier
        than any collapsed mark), which refuses control for
        this run and every other run of the same principal
        until it expires. Another principal is never refused
        by this principal's overflow (slice 75).
        """
        now = time.monotonic()
        bound = (
            run_key in self._backends
            or run_key in self._pending_spawns
            or run_key in self._stopping_backends
        )
        if bound or run_key in self._stopped_runs:
            self._stopped_runs[run_key] = now + STOPPED_RUN_MARK_TTL_S
            return
        if now <= self._stopped_overflow.get(run_key[0], 0.0):
            self._stopped_overflow[run_key[0]] = now + STOPPED_RUN_MARK_TTL_S
            return
        same_principal = sum(1 for key in self._stopped_runs if key[0] == run_key[0])
        if (
            same_principal < MAX_STOPPED_MARKS_PER_PRINCIPAL
            and len(self._stopped_runs) < MAX_STOPPED_MARKS_TOTAL
        ):
            self._stopped_runs[run_key] = now + STOPPED_RUN_MARK_TTL_S
            return
        expiry = now + STOPPED_RUN_MARK_TTL_S
        for key, mark_expiry in list(self._stopped_runs.items()):
            if key[0] == run_key[0] and not (
                key in self._backends
                or key in self._pending_spawns
                or key in self._stopping_backends
            ):
                expiry = max(expiry, mark_expiry)
                del self._stopped_runs[key]
        self._stopped_overflow[run_key[0]] = expiry

    def _stopped_reason_locked(self, run_key: tuple[str | None, str | None]) -> str:
        """Diagnostics for a stopped refusal; caller holds the lock.

        ``run_mark`` is the local prohibition for this exact run;
        ``principal_overflow`` is the principal-wide fail-closed
        block set at mark capacity. The two must stay
        distinguishable (DOT finding on #626); neither is a
        global refusal.
        """
        if run_key in self._stopped_runs:
            return "run_mark"
        return "principal_overflow"

    def _stopped_reason(self, principal_id: str | None, run_id: str | None) -> str:
        with self._lock:
            return self._stopped_reason_locked((principal_id, run_id))

    def _materialize_overflow_mark_locked(self, run_key: tuple[str | None, str | None]) -> None:
        """Pin the overflow fence to a run gaining a resource.

        Caller must hold ``self._lock``. A read backend may be
        admitted while the principal-wide overflow block is live
        (final observation of a stopped run); without an individual
        mark the fence would lapse with the overflow TTL while the
        backend lives and a later control fetch would be admitted
        (K-12). Materializing the mark at the overflow expiry keeps
        the bound-mark retention rules in charge from here.
        """
        if run_key in self._stopped_runs:
            return
        overflow_expiry = self._stopped_overflow.get(run_key[0], 0.0)
        if time.monotonic() <= overflow_expiry:
            self._stopped_runs[run_key] = overflow_expiry

    def _mark_run_stopped(self, principal_id: str | None, run_id: str | None) -> None:
        run_key = (principal_id, run_id)
        with self._lock:
            # Codex #213 wave 11, P2 4787993801: same prune as
            # stop_run — this is the other insert site.
            self._prune_stopped_marks_locked(time.monotonic())
            backend = self._backends.pop(run_key, None)
            self._backend_last_used.pop(run_key, None)
            if backend is not None:
                self._register_stopping_locked(run_key, backend)
            self._record_stopped_mark_locked(run_key)
        if backend is not None:
            # Slice S: the internal stop's outcome is recorded like
            # any STOP — an unconfirmed kill is retained for a repeat
            # STOP/shutdown re-probe instead of being discarded here
            # (the same vacuous-stopped defect class as the TTL prune).
            self._stop_one(run_key, backend)

    # -- availability --------------------------------------------------

    def probe(self) -> bool:
        """Eager doctor check (daemon start()): the read probe via a
        transient CUL process, plus the daemon-session assert. The
        result is cached; health() refreshes it. This is the DOCTOR
        result, not control availability: the probe spawns through the
        read env (Codex #213 wave 6, P2 4781425017), so it can be True
        from a non-Wayland session — is_available() (control) applies
        the Wayland check on top of the cached doctor result."""
        available, _ = self._doctor_cached(force=True)
        return available

    def is_available(self, *, token: CancelToken | None = None) -> bool:
        """Cached availability (the daemon's start() eager-probes; a
        never-probed service probes lazily on first use).

        ``token`` bounds the doctor probe (Codex #213 wave 12,
        P2 4790338034): without it the daemon's pre-handler
        availability check probed with the probe's own 60 s budget
        plus a 30 s spawn — up to 90 s against a 30 s observe
        deadline, before the handler even started.
        """
        available, _ = self._doctor_cached(force=False, token=token)
        return available

    def is_observe_available(self, *, token: CancelToken | None = None) -> bool:
        """Observe-family readiness from the cached doctor result: no
        doctor error and all of OBSERVE_READY_FLAGS are True. Blockers
        and XDG_SESSION_TYPE do NOT gate observe: AT-SPI reads need
        neither the input path nor the portal, so a daemon run from SSH
        can still observe (control stays fail-closed via
        is_control_available / is_available). The doctor probe itself
        spawns through the read env (Codex #213 wave 6, P2 4781425017),
        so this is now true from a non-Wayland session when the doctor
        is healthy — verified live 2026-12-03: the pinned CUL server
        spawns and reports all six readiness flags True with
        XDG_SESSION_TYPE unset and even without WAYLAND_DISPLAY.

        ``token`` bounds the doctor probe (Codex #213 wave 12,
        P2 4790338034) — see is_available."""
        _, doctor = self._doctor_cached(force=False, token=token)
        return self._doctor_flags_ready(doctor, OBSERVE_READY_FLAGS)

    def is_control_available(self, *, token: CancelToken | None = None) -> bool:
        """Control-family readiness: the existing fail-closed
        definition (is_available — all doctor flags + no blockers +
        Wayland session). Never weaker than is_available.

        ``token`` bounds the doctor probe (Codex #213 wave 12,
        P2 4790338034) — see is_available."""
        return self.is_available(token=token)

    def readiness_snapshot(self) -> dict[str, object]:
        """Readiness from the LAST doctor result — never a new probe.

        DOT P2 (#369 family): ``bridge.capabilities`` used to call
        ``is_observe_available`` / ``is_control_available``, and with
        no fresh cache those fall through ``_doctor_cached(force=False)``
        — which re-probes retained transient stops and spawns a
        transient backend, and that spawn can itself be retained as an
        unconfirmed stop. Listing capabilities must not create the
        processes the listing reports on, so the daemon reads this
        snapshot instead.

        ``checked`` is True only when a doctor result exists AND is
        younger than ``DOCTOR_CACHE_TTL_S``: an older result is not
        evidence of CURRENT readiness, so both families read False
        until something refreshes the cache (``host.desktop.health``,
        or any real desktop call's pre-handler check). No probe runs
        here, ``_reprobe_transient_stops`` is not called, and no lock
        is held into a doctor call.
        """
        with self._lock:
            cached = self._doctor_cache
            cached_at = self._doctor_cache_at
        if cached is None:
            return {"checked": False, "age_s": None, "observe": False, "control": False}
        age = max(0.0, time.monotonic() - cached_at)
        if age >= DOCTOR_CACHE_TTL_S:
            return {"checked": False, "age_s": age, "observe": False, "control": False}
        doctor = dict(cached)
        return {
            "checked": True,
            "age_s": age,
            "observe": self._doctor_flags_ready(doctor, OBSERVE_READY_FLAGS),
            "control": self._doctor_control_ready(doctor),
        }

    @staticmethod
    def _doctor_control_ready(doctor: dict[str, object]) -> bool:
        """Control readiness from a doctor result (fail-closed).

        Shared by ``_doctor_from_cache`` and ``readiness_snapshot`` so
        the two can never drift: Wayland session, no doctor error, all
        blockers clear, ready True.
        """
        if os.environ.get("XDG_SESSION_TYPE") != "wayland":
            return False
        if "error" in doctor:
            return False
        readiness = doctor.get("readiness")
        if not isinstance(readiness, dict):
            return False
        if readiness.get("blockers"):
            return False
        return bool(readiness.get("ready", False))

    @staticmethod
    def _doctor_flags_ready(doctor: dict[str, object], flags: tuple[str, ...]) -> bool:
        if "error" in doctor:
            return False
        readiness = doctor.get("readiness")
        if not isinstance(readiness, dict):
            return False
        return all(readiness.get(flag) is True for flag in flags)

    def _release_doctor_reservation_locked(self) -> None:
        """Release one doctor cap reservation; caller holds self._lock."""
        remaining = self._pending_spawns.get(_DOCTOR_RESERVATION_KEY, 0) - 1
        if remaining <= 0:
            self._pending_spawns.pop(_DOCTOR_RESERVATION_KEY, None)
        else:
            self._pending_spawns[_DOCTOR_RESERVATION_KEY] = remaining

    def _refuse_doctor_probe_locked(self) -> tuple[bool, dict[str, object]]:
        """Refuse a doctor probe after close; caller holds self._lock.

        Releases the cap reservation exactly once, clears the in-flight
        probe and wakes its waiters, and returns the best available
        state (stale cache, else an unavailable error) without
        spawning. (Codex #213 wave 9, P2 4784432284.)
        """
        self._release_doctor_reservation_locked()
        inflight = self._doctor_inflight
        self._doctor_inflight = None
        if inflight is not None:
            inflight[0].set()
        if self._doctor_cache is not None:
            return self._doctor_from_cache()
        return False, {"error": "doctor probe unavailable: service is closed"}

    def _doctor_cached(
        self, *, force: bool, token: CancelToken | None = None
    ) -> tuple[bool, dict[str, object]]:
        # Codex #213 wave 8, P2 4783631590: the whole probe (spawn +
        # doctor) is bounded by the request deadline when one exists.
        # Without a request token (daemon-start probe) the probe keeps
        # its own 60 s budget.
        request_token = token
        probe_budget = (
            DOCTOR_PROBE_TIMEOUT_S
            if request_token is None
            else max(0.0, min(DOCTOR_PROBE_TIMEOUT_S, request_token.remaining_s))
        )
        # Fast path first (review 6318485458 P3-3): a fresh cached
        # result needs no probe and must not pay a transient-stop
        # re-probe (a full kill, up to ~8 s) before answering.
        with self._lock:
            if (
                not force
                and self._doctor_cache is not None
                and time.monotonic() - self._doctor_cache_at < DOCTOR_CACHE_TTL_S
            ):
                return self._doctor_from_cache()
        # Slice S: a retained unconfirmed doctor kill holds a cap
        # slot; re-probe it before admission so a tree that died
        # since frees the slot instead of wedging probes to shutdown.
        # The re-probe itself is cap-gated (P3-3 budget): below
        # MAX_LIVE_BACKENDS it is a no-op.
        self._reprobe_transient_stops()
        # Fast path (under the lock): a fresh cached result needs no probe.
        # The probe itself runs OUTSIDE the lock (Codex #213 wave 3,
        # P1 4765426205): spawn+doctor take up to 90 s (30 s spawn +
        # 60 s doctor), and holding the lock that long blocked
        # stop_run/_mark_run_stopped.
        with self._lock:
            now = time.monotonic()
            if (
                not force
                and self._doctor_cache is not None
                and now - self._doctor_cache_at < DOCTOR_CACHE_TTL_S
            ):
                return self._doctor_from_cache()
            # Codex #213 wave 9, P2 4784432284: no new probe after
            # close — a health() racing shutdown() must not spawn a
            # transient backend nothing tracks. Return the best
            # available state instead (stale cache, else unavailable).
            if self._closed:
                if self._doctor_cache is not None:
                    return self._doctor_from_cache()
                return False, {"error": "doctor probe unavailable: service is closed"}
            # Codex #213 wave 5, P1 4780801546: coalesce concurrent
            # probes — one in-flight probe, shared result. A caller
            # that finds a probe already running waits for it instead
            # of spawning another transient backend (unbounded
            # processes when health() is called repeatedly).
            if self._doctor_inflight is not None:
                event, _ = self._doctor_inflight
                join = True
            else:
                # Become the prober: reserve a cap slot for the
                # transient backend (it counts against
                # MAX_LIVE_BACKENDS) and publish the in-flight event
                # for waiters.
                if self._backend_load_locked() >= MAX_LIVE_BACKENDS:
                    # No room to probe: report the best available
                    # state (stale cache) rather than spawning past
                    # the cap.
                    if self._doctor_cache is not None:
                        return self._doctor_from_cache()
                    return False, {
                        "error": "too_many_backends: cannot probe doctor; "
                        "too many live desktop backends"
                    }
                self._pending_spawns[_DOCTOR_RESERVATION_KEY] = (
                    self._pending_spawns.get(_DOCTOR_RESERVATION_KEY, 0) + 1
                )
                event = threading.Event()
                self._doctor_inflight = (event, self._doctor_cache_at)
                join = False
        if join:
            # Wait for the in-flight probe (bounded: the probe itself
            # is bounded by its token, so the event fires within the
            # timeout). On timeout fall back to the best available
            # state instead of spawning a second probe.
            if event.wait(timeout=probe_budget):
                with self._lock:
                    return self._doctor_from_cache()
            with self._lock:
                if self._doctor_cache is not None:
                    return self._doctor_from_cache()
                return False, {"error": "doctor probe timed out"}
        # Prober: run the probe outside the lock. The doctor() call
        # gets a bounded token (spawn itself is bounded by
        # _SPAWN_TIMEOUT_S); a token-less probe is bounded by the 30 s
        # spawn timeout plus its own 60 s doctor token. The probe is
        # a READ (Codex #213 wave 6,
        # P2 4781425017): it spawns through the read env, so a healthy
        # doctor is visible from a non-Wayland session instead of
        # caching a spawn error — control availability is decided
        # separately by is_available() (_doctor_from_cache's Wayland
        # check), never by this probe.
        cached: dict[str, object] = {}
        backend: DesktopBackend | None = None
        # DOT P1 2026-12-13 (#358): whether _stop_one already ran
        # for this probe backend (closed-after-spawn, doctor-leg
        # finally) — the except path stops a partially started tree
        # exactly once, never twice.
        backend_stop_attempted = False
        try:
            backend = self._backend_factory()
            # Codex #213 wave 9, P2 4784432284: refuse a probe that
            # would start after shutdown, and register the transient
            # backend so shutdown() can stop it. Check + register are
            # atomic under the lock; the spawn itself stays outside it
            # (wave-3 rule: spawn+doctor take up to 90 s).
            with self._lock:
                if self._closed:
                    return self._refuse_doctor_probe_locked()
                self._doctor_backend = backend
                self._forget_stop_confirmed_locked(backend)
                self._reserve_spawn_locked()
            spawn_raised = True
            try:
                backend.spawn(for_read=True, token=request_token)
                spawn_raised = False
                with self._lock:
                    # A confirmed record from a stop that landed
                    # mid-spawn predates this tree generation.
                    self._forget_stop_confirmed_locked(backend)
                # The spawn ran after the check: a shutdown may have landed
                # between them (stop() on the unspawned backend is a no-op,
                # and spawn() after stop() restarts) — re-check before the
                # doctor leg, and stop the just-spawned backend at once.
                with self._lock:
                    closed_after_spawn = self._closed
                    if closed_after_spawn and self._doctor_backend is backend:
                        self._doctor_backend = None
                if closed_after_spawn:
                    backend_stop_attempted = True
                    self._stop_one(_DOCTOR_RESERVATION_KEY, backend)
                    with self._lock:
                        return self._refuse_doctor_probe_locked()
            finally:
                # DOT [FINDING] 2026-12-03 16:51 (P2, shutdown
                # recovery): the spawn has settled — spawned and
                # stopped on the closed path, or spawned and cleared
                # to run the doctor leg. Release here, before the (up
                # to 60 s) doctor leg, so shutdown() waits only for
                # the spawn, never for the leg. The finally runs on
                # every path (spawn raised, closed after spawn,
                # normal) and after the stop above.
                with self._lock:
                    if spawn_raised:
                        self._forget_stop_confirmed_locked(backend)
                    self._release_spawn_locked()
            try:
                # Cap the doctor leg at the request deadline left
                # after the spawn, so spawn+doctor together stay
                # inside it (Codex #213 wave 8, P2 4783631590).
                doctor_budget = (
                    DOCTOR_PROBE_TIMEOUT_S
                    if request_token is None
                    else max(0.0, min(DOCTOR_PROBE_TIMEOUT_S, request_token.remaining_s))
                )
                probe_token = CancelToken(
                    deadline=time.monotonic() + doctor_budget,
                    request_id="doctor",
                )
                cached = backend.doctor(token=probe_token)
            finally:
                # Slice S: an unconfirmed transient kill is retained
                # under the reservation key (counting against the
                # cap), never orphaned.
                backend_stop_attempted = True
                self._stop_one(_DOCTOR_RESERVATION_KEY, backend)
        except Exception as exc:  # noqa: BLE001 - availability is a bool
            if backend is not None and not backend_stop_attempted:
                # DOT P1 2026-12-13 (#358): spawn() raised mid-start
                # (or the probe failed before the doctor leg) — the
                # partially started tree never passed _stop_one and
                # was orphaned while the cap reservation was
                # released below. Stop it now; an unconfirmed kill
                # is retained under the reservation key.
                backend_stop_attempted = True
                self._stop_one(_DOCTOR_RESERVATION_KEY, backend)
            cached = {"error": str(exc)}
        with self._lock:
            self._release_doctor_reservation_locked()
            if backend is not None and self._doctor_backend is backend:
                self._doctor_backend = None
            # Store the result and wake the waiters. Coalescing
            # guarantees a single prober, so there is no newer result
            # to protect against (the wave-3 first-finisher-wins
            # store is replaced by the shared in-flight probe).
            self._doctor_cache = cached
            self._doctor_cache_at = time.monotonic()
            event.set()
            self._doctor_inflight = None
            if "error" in cached:
                return False, dict(cached)
            return self._doctor_from_cache()

    def _doctor_from_cache(self) -> tuple[bool, dict[str, object]]:
        cached = dict(self._doctor_cache or {})
        # The daemon itself must be in a Wayland session: a daemon run
        # from SSH (XDG_SESSION_TYPE=tty) cannot prove a portal route,
        # so desktop.control is unavailable (fail-closed, §4.3).
        if os.environ.get("XDG_SESSION_TYPE") != "wayland":
            cached["session_type"] = os.environ.get("XDG_SESSION_TYPE")
            return False, cached
        # Same fail-closed rule as readiness_snapshot (one helper, so
        # the cached answer and the non-probing snapshot cannot drift).
        return self._doctor_control_ready(cached), cached

    # -- dispatch ------------------------------------------------------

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
        """Dispatch one desktop call (daemon calls this from the desktop
        branch; every operation is recorded in the journal upstream)."""
        try:
            return self._handle_inner(
                capability,
                params,
                request_id,
                token,
                principal_id=principal_id,
                run_id=run_id,
            )
        except DesktopError as exc:
            # Bind the error to the request it answers (Codex #213 wave 2,
            # P1 4764782016): encode_error uses error.request_id and the
            # client rejects a mismatched request_id as malformed_response,
            # so an unbound DesktopError loses its typed outcome.
            exc.request_id = request_id
            raise
        except FsError as exc:
            # The shared param validators (_check_params, _str_param,
            # _int_param, _bool_param) raise FsError, not DesktopError
            # (Codex #213 wave 17, P2 4803510373): bind it the same way
            # the FS service binds it in its own handle (fs.py:828-831),
            # or the client rejects the unbound error as
            # malformed_response and hides the typed invalid_params.
            if exc.request_id is None:
                exc.request_id = request_id
            raise

    def _handle_inner(
        self,
        capability: str,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        if capability == "host.desktop.health":
            _check_params(params, frozenset())
            # The request token bounds the doctor probe (Codex #213
            # wave 8, P2 4783631590): a health call against a 30 s
            # observe deadline must not spend up to 90 s probing.
            health_token = token
            return self.health(principal_id=principal_id, token=health_token)
        if capability == CAPABILITY_DESKTOP_STOP_STATE:
            _check_params(params, frozenset())
            return self.stop_state()
        if capability == "host.desktop.observe":
            return self.observe(params, token, principal_id=principal_id, run_id=run_id)
        if capability == "host.desktop.list_windows":
            _check_params(params, frozenset())
            return self.list_windows(token, principal_id=principal_id, run_id=run_id)
        if capability == "host.desktop.focused_window":
            _check_params(params, frozenset())
            return self.focused_window(token, principal_id=principal_id, run_id=run_id)
        if capability == "host.desktop.screenshot":
            return self.screenshot(params, token, principal_id=principal_id, run_id=run_id)
        if capability in DESKTOP_CONTROL_CAPABILITIES:
            # Control calls require run attribution (Codex #213 wave 1,
            # P1 4764730622): without principal_id/run_id the service
            # would share one backend (one CUL process, one cached portal
            # session) across unattributed runs, and a STOP of one run
            # would affect all of them.
            if not principal_id or not run_id:
                raise DesktopError(
                    "missing_run_attribution",
                    "desktop control requires principal_id and run_id attribution",
                )
            try:
                return self._dispatch_control(
                    capability,
                    params,
                    request_id,
                    token,
                    principal_id=principal_id,
                    run_id=run_id,
                )
            except RequestTimeoutError:
                # U7 (rev.2): the call was cancelled mid-flight — its
                # input may already have been sent. Record the
                # best-effort observation, then re-raise (the daemon
                # has already answered request_timeout).
                self._record_cancelled_call(capability, params, principal_id, run_id)
                raise
            except DesktopError as exc:
                # A portal Deny or an unexpected route ends the run: the
                # portal session is dead (Deny) or untrusted (wrong
                # route), so the run must not prompt or dispatch again
                # (Codex #213 wave 1, P1 4764730582 / P1 4764730586).
                if exc.code in ("denied", "route_not_portal", "route_not_atspi"):
                    self._mark_run_stopped(principal_id, run_id)
                raise
        raise BridgeProtocolError(
            "unknown_capability",
            f"desktop capability is unknown: {capability}",
            request_id=request_id,
        )

    def _run_tx_lock(
        self,
        principal_id: str | None,
        run_id: str | None,
        *,
        timeout: float | None = None,
    ) -> _RunTxLockGuard:
        """Per-run transaction lock (Codex #213 wave 7, P1 4782114055;
        extended to ALL control branches by the DOT F1 remainder
        fix-pass, 2026-12-03).

        Created lazily under ``self._lock``; the returned guard holds
        the lock for the whole focus-addressed control transaction —
        from the pre-dispatch check through dispatch — for EVERY
        focus-changing control branch (activate_window, click,
        click_at, set_text, type_text_focused, press_key), so no
        control op of the same run can interleave and stale another's
        pre-dispatch focus/password check. Never held while taking
        ``self._lock`` (the fetch above releases it first), and never
        taken by the stop path.

        The fetch refcounts the entry (Codex #213 wave 8,
        P2 4783631569): the entry is deleted when its last
        holder/waiter releases it. A naive delete-after-release would
        race — a fetcher that already holds the old lock would be
        joined by a second lock for the same run — so deletion happens
        only at refcount zero, under ``self._lock``.
        """
        key = (principal_id, run_id)
        with self._lock:
            entry = self._run_tx_locks.get(key)
            if entry is None:
                entry = _RunTxLockEntry()
                self._run_tx_locks[key] = entry
            entry.refs += 1
            return _RunTxLockGuard(self, key, entry, timeout=timeout)

    def _release_run_tx_lock(
        self, key: tuple[str | None, str | None], entry: _RunTxLockEntry
    ) -> None:
        """Unref one fetch of a run's transaction lock; delete the
        entry at zero refs. The identity check (``is entry``) keeps a
        stale guard from deleting a live replacement entry."""
        with self._lock:
            entry.refs -= 1
            if entry.refs <= 0 and self._run_tx_locks.get(key) is entry:
                del self._run_tx_locks[key]

    def _dispatch_control(
        self,
        capability: str,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        # DOT [FINDING] P1 2026-12-03 11:50:46, remainder of Codex #213
        # wave 7 P1 4782114055: serializing only type_text_focused +
        # press_key left the other focus-changing branches —
        # activate_window, click, click_at, set_text — free to
        # interleave with a type_text_focused transaction of the same
        # run and stale its pre-dispatch focus/password check. ONE rule
        # covers them all: every control branch runs whole, from the
        # pre-dispatch check through dispatch, under this run's
        # transaction lock (see _run_tx_lock). The per-branch lock
        # wrapping is gone — threading.Lock is not re-entrant, so a
        # second acquisition by the same thread would deadlock. STOP
        # never waits on it: the stopped-check stays outside the lock
        # (_pre_dispatch / _is_run_stopped use self._lock only).
        with self._run_tx_lock(principal_id, run_id):
            if capability == "host.desktop.activate_window":
                return self.activate_window(
                    params, request_id, token, principal_id=principal_id, run_id=run_id
                )
            if capability == "host.desktop.click":
                return self.click(
                    params, request_id, token, principal_id=principal_id, run_id=run_id
                )
            if capability == "host.desktop.click_at":
                return self.click_at(
                    params, request_id, token, principal_id=principal_id, run_id=run_id
                )
            if capability == "host.desktop.set_text":
                return self.set_text(
                    params, request_id, token, principal_id=principal_id, run_id=run_id
                )
            if capability == "host.desktop.type_text_focused":
                return self.type_text_focused(
                    params, request_id, token, principal_id=principal_id, run_id=run_id
                )
            if capability == "host.desktop.press_key":
                return self.press_key(
                    params, request_id, token, principal_id=principal_id, run_id=run_id
                )
            raise BridgeProtocolError(
                "unknown_capability",
                f"desktop capability is unknown: {capability}",
                request_id=request_id,
            )

    def _record_cancelled_call(
        self,
        capability: str,
        params: dict[str, object],
        principal_id: str | None,
        run_id: str | None,
    ) -> None:
        """Best-effort observation after a cancelled control call (U7
        rev.2). The run is stopped (its state is unknown; no further
        input), and the observed state is recorded metadata-only for
        the coordinator to read via health(). Never raises."""
        window_id: int | None = None
        app_id: str | None = None
        raw_window = params.get("window_id")
        if isinstance(raw_window, int) and not isinstance(raw_window, bool):
            window_id = raw_window
        if window_id is None:
            snapshot_id = params.get("snapshot_id")
            if isinstance(snapshot_id, str):
                with self._lock:
                    entry = self._snapshots.get(snapshot_id)
                if entry is not None:
                    app_id, window_id, _, _ = entry
        # Codex #213 wave 3, P1 4765426182: the stop is unconditional.
        # The call was cancelled mid-flight and input may already have
        # been sent, even when no window_id/snapshot is known (type_text /
        # press_key with an omitted window_id). Only the best-effort
        # re-observation depends on a known window.
        self._mark_run_stopped(principal_id, run_id)
        if window_id is None:
            return
        observed = self._best_effort_observe(app_id=app_id, window_id=window_id)
        with self._lock:
            self._unverified_observations.append(
                {
                    "op": capability,
                    "principal_id": principal_id,
                    "run_id": run_id,
                    "window_id": window_id,
                    "app_id": app_id,
                    "observed": observed,
                    "at": datetime.now(UTC).isoformat(),
                }
            )
            del self._unverified_observations[: max(0, len(self._unverified_observations) - 8)]

    def _best_effort_observe(self, *, app_id: str | None, window_id: int) -> dict[str, object]:
        """One best-effort read after a cancelled control call, with a
        fresh short token and a transient backend (never the run's —
        it is dead). Metadata-only; failures are recorded, never raised."""
        token = CancelToken(deadline=time.monotonic() + 10.0, request_id=None)
        closed_record: dict[str, object] = {
            "window_id": window_id,
            "app_id": app_id,
            "focused": None,
            "snapshot_id": None,
            "error": "desktop service is shut down; no new backend is started",
        }
        backend: DesktopBackend | None = None
        cap_reserved = False
        # Slice S: re-probe retained transient kills before admission.
        self._reprobe_transient_stops()
        try:
            # Codex #213 wave 10, P2 4786068880: no new backend after
            # close — a cancelled call recorded after shutdown() must
            # not spawn a CUL process nothing tracks. The check is
            # under the lock; the spawn itself stays outside it
            # (wave-3 rule: spawn takes up to 30 s).
            # Codex #213 wave 15, P2 4799999732: the recovery spawn
            # counts against MAX_LIVE_BACKENDS (same discipline as the
            # doctor probe: a slot in _pending_spawns, reserved BEFORE
            # the factory call and released only after the backend is
            # stopped). Without the slot, concurrent cancelled calls
            # spawned one recovery CUL each past the cap. On
            # exhaustion the observation returns a metadata error and
            # starts no process.
            with self._lock:
                if self._closed:
                    return closed_record
                if self._backend_load_locked() >= MAX_LIVE_BACKENDS:
                    return {
                        "window_id": window_id,
                        "app_id": app_id,
                        "focused": None,
                        "snapshot_id": None,
                        "error": (
                            "too_many_backends: cannot start recovery "
                            "observation; too many live desktop backends"
                        ),
                    }
                self._pending_spawns[_RECOVERY_RESERVATION_KEY] = (
                    self._pending_spawns.get(_RECOVERY_RESERVATION_KEY, 0) + 1
                )
                cap_reserved = True
            backend = self._backend_factory()
            # Register the transient backend before spawning so
            # shutdown() can stop it if it lands mid-observation
            # (same discipline as _doctor_backend); removed in the
            # finally below.
            with self._lock:
                if self._closed:
                    return closed_record
                self._recovery_backends.add(backend)
                self._forget_stop_confirmed_locked(backend)
                self._reserve_spawn_locked()
            spawn_raised = True
            try:
                backend.spawn(for_read=True, token=token)
                spawn_raised = False
                with self._lock:
                    # A confirmed record from a stop that landed
                    # mid-spawn predates this tree generation.
                    self._forget_stop_confirmed_locked(backend)
                # The spawn ran after the check: a shutdown may have landed
                # between them (stop() on the unspawned backend is a no-op,
                # and spawn() after stop() restarts) — re-check before the
                # observe leg, and stop the just-spawned backend at once.
                with self._lock:
                    closed_after_spawn = self._closed
                    if closed_after_spawn:
                        self._recovery_backends.discard(backend)
                if closed_after_spawn:
                    self._stop_one(_RECOVERY_RESERVATION_KEY, backend)
                    return closed_record
            finally:
                # DOT [FINDING] 2026-12-03 16:51 (P2, shutdown
                # recovery): the spawn has settled — spawned and
                # stopped on the closed path, or spawned and cleared
                # to run the observe leg. Release here, before the
                # leg, so shutdown() waits only for the spawn, never
                # for the observation. The finally runs on every path
                # (spawn raised, closed after spawn, normal) and
                # after the stop above.
                with self._lock:
                    if spawn_raised:
                        self._forget_stop_confirmed_locked(backend)
                    self._release_spawn_locked()
            state = backend.get_app_state(app_id=app_id, window_id=window_id, token=token)
            state_window = state.get("window")
            if isinstance(state_window, WindowInfo):
                return {
                    "window_id": state_window.window_id,
                    "app_id": state_window.app_id,
                    "focused": state_window.focused,
                    "snapshot_id": str(state.get("snapshot_id", "") or ""),
                }
            return {
                "window_id": window_id,
                "app_id": app_id,
                "focused": None,
                "snapshot_id": str(state.get("snapshot_id", "") or ""),
            }
        except Exception as exc:  # noqa: BLE001 - best-effort: record, never raise
            return {
                "window_id": window_id,
                "app_id": app_id,
                "focused": None,
                "snapshot_id": None,
                "error": str(exc),
            }
        finally:
            if backend is not None:
                with self._lock:
                    self._recovery_backends.discard(backend)
                # Slice S: retain an unconfirmed transient kill under
                # the reservation key instead of orphaning it.
                self._stop_one(_RECOVERY_RESERVATION_KEY, backend)
            if cap_reserved:
                # Release the cap slot only after the backend is
                # stopped: the process must be dead before another
                # recovery spawn may take its place. Runs on every
                # path where the slot was reserved (factory raised,
                # closed after spawn, normal) — the flag, not the
                # backend, is the record of the reservation.
                with self._lock:
                    self._discard_pending(_RECOVERY_RESERVATION_KEY)

    def _unconfirmed_stop_count(self) -> int:
        with self._lock:
            return sum(len(entry.backends) for entry in self._stopping_backends.values())

    def stop_state(self) -> dict[str, object]:
        """Retained unconfirmed-STOP count: a registry read, nothing else.

        DOT P2 #368: health() answered the server's counter read, but it
        forces the doctor probe (a transient backend spawn that takes a
        shared slot and can be retained when its own kill is
        unconfirmed) — the read created the processes it reported on.
        This read holds only the service lock and reads the retained
        STOP registry: no doctor, no spawn, no stop, no effect.

        ``unconfirmed_stop_count == 0`` means the registry is empty
        right now. It is not proof that a Run finished, that its tree
        died, or that no tree is alive off-registry — the retention
        TTL and the re-probe decide that, never this number.
        """
        return {"unconfirmed_stop_count": self._unconfirmed_stop_count()}

    def health(
        self, *, principal_id: str | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Service health + the caller's own unverified observations.

        Codex #213 wave 6, P1 4781425024: the cancelled-call records
        (principal_id + run_id + app_id + window_id of another run) were
        returned to ANY principal. They are per-principal now: health()
        returns only the records whose principal_id matches the caller.
        There is NO all-records view, by design: principal_id is
        self-declared attribution (ADR-0013 §4 — the bridge never
        authorizes from request JSON), so letting a caller see every
        principal's records by naming "owner" would be a silent
        owner-bypass. The coordinator reads its runs' records by
        calling health() under the same principal_id it attributes its
        runs to. Health without a principal returns no records.

        ``token`` bounds the doctor probe (Codex #213 wave 8, P2
        4783631590): a health call against a 30 s observe deadline
        must not spend up to 90 s probing.
        """
        request_token = token
        available, doctor = self._doctor_cached(force=True, token=request_token)
        readiness = doctor.get("readiness") if isinstance(doctor, dict) else None
        blockers: list[object] = []
        if isinstance(readiness, dict) and isinstance(readiness.get("blockers"), list):
            blockers = list(readiness["blockers"])
        capabilities = doctor.get("capabilities") if isinstance(doctor, dict) else None
        can_screenshot = bool(
            isinstance(capabilities, dict) and capabilities.get("screenshot", False)
        )
        # Codex #213 wave 9, P2 4784432224: the verbatim allowlist
        # (and the CUL-supplied blockers) overflow the 64 KiB bridge
        # frame with many/long entries, and the daemon backstop then
        # replaces the healthy health with internal_error. Bounded
        # pages, same shape as list_windows.
        allowlist_page, allowlist_total, allowlist_truncated = _bounded_str_page(
            list(self.config.allowlist),
            max_entries=MAX_LIST_WINDOWS,
            max_chars=_LIST_WINDOW_APP_ID_CHARS,
        )
        blockers_page, blockers_total, blockers_truncated = _bounded_str_page(
            blockers,
            max_entries=MAX_LIST_WINDOWS,
            max_chars=_LIST_WINDOW_TITLE_CHARS,
        )
        return {
            "available": available,
            "observe_available": self.is_observe_available(),
            "control_available": self.is_control_available(),
            "backend": self.config.backend,
            "version": CUL_PINNED_VERSION,
            "session_type": os.environ.get("XDG_SESSION_TYPE"),
            "allowlist": allowlist_page,
            "allowlist_count": allowlist_total,
            "allowlist_truncated": allowlist_truncated,
            "allow_full_desktop_capture": self.config.allow_full_desktop_capture,
            "blockers": blockers_page,
            "blockers_count": blockers_total,
            "blockers_truncated": blockers_truncated,
            "can_capture_screenshots": can_screenshot,
            "indicator": {"extension": "computer-use-linux@avifenesh.dev"},
            # DOT [FINDING] 2026-12-03 17:22 (P2): the shutdown
            # spawn-settle outcome — None until shutdown() runs, True
            # when every reserved spawn settled inside the bounded
            # wait, False when the wait timed out (a late-settling
            # spawn is still stopped by the re-sweep, but the
            # completion was not observed inside the bound).
            "shutdown_spawns_settled": self._shutdown_spawns_settled,
            # Slice S: retained unconfirmed desktop kills (possibly-live
            # trees) — count only, no run/principal attribution.
            "unconfirmed_stop_count": self._unconfirmed_stop_count(),
            "unverified_observations": [
                record
                for record in self._unverified_observations
                if principal_id is not None
                and isinstance(record, dict)
                and record.get("principal_id") == principal_id
            ],
        }

    # -- read-only operations ------------------------------------------

    def observe(
        self,
        params: dict[str, object],
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        _check_params(params, frozenset({"app_id", "pid", "window_id", "include_screenshot"}))
        app_id = _str_param(params, "app_id", required=False)
        pid = _int_param(params, "pid", default=0, minimum=0, maximum=2**31 - 1) or None
        window_id = (
            _int_param(params, "window_id", default=0, minimum=0, maximum=MAX_WINDOW_ID) or None
        )
        include_screenshot = _bool_param(params, "include_screenshot", default=False)
        if app_id is None and pid is None and window_id is None:
            raise _invalid_params("observe requires app_id, pid or window_id")
        # Codex #213 wave 9, P2 4784432272: observe reads the same
        # CUL snapshot cache as control — a concurrent observe
        # between a click/set_text pre-dispatch read and its dispatch
        # replaces the cached snapshot and the backend rejects the
        # correct pre_snapshot_id. Serialize the read with the run's
        # control transaction. The lock is taken at this entry only:
        # _read_app_state is also called from _pre_dispatch/_reobserve
        # while the lock is already held, and threading.Lock is not
        # re-entrant. The acquire is timed by the request token
        # (capped): an abandoned control worker must not wedge
        # observes past their deadline — on expiry the observe fails
        # as request_timeout, never hangs. The alternative (a separate
        # snapshot cache for observe) is a bigger redesign of backend
        # lifecycle + CUL session semantics; the lock is the minimal
        # correct fix and keeps one cache.
        wait_s = min(token.remaining_s, _TX_LOCK_OBSERVE_WAIT_S)
        with self._run_tx_lock(principal_id, run_id, timeout=wait_s):
            state = self._read_app_state(
                token,
                principal_id,
                run_id,
                app_id=app_id,
                pid=pid,
                window_id=window_id,
                include_screenshot=include_screenshot,
            )
        return self._app_state_public(state, include_screenshot=include_screenshot)

    def list_windows(
        self, token: CancelToken, *, principal_id: str | None, run_id: str | None
    ) -> dict[str, object]:
        backend = self._backend_for(principal_id, run_id, token=token)
        windows = backend.list_windows(token=token)
        # Codex #213 wave 3, P2 4765426228: the unbounded list exceeds the
        # 64 KiB bridge frame with many windows or long titles, and the
        # daemon backstop replaces the successful read with internal_error.
        # Bounded page: at most MAX_LIST_WINDOWS entries, long strings
        # trimmed, total count + truncated flag explicit. Codex #213
        # wave 18, P2 4804371008 (sweep): the count cap + char trims do
        # not bound the page in BYTES (32 emoji titles serialize to
        # ~82 KiB) — the page is additionally bounded by
        # _bounded_windows_public, and any cut (count or bytes) sets
        # truncated.
        total = len(windows)
        # The byte-budget cut is visible in the page length (a cut page
        # is always shorter than the total), so truncated needs no
        # separate byte-cut flag.
        page, _ = _bounded_windows_public(windows[:MAX_LIST_WINDOWS])
        return {
            "windows": page,
            "count": total,
            "truncated": total > len(page),
        }

    def focused_window(
        self, token: CancelToken, *, principal_id: str | None, run_id: str | None
    ) -> dict[str, object]:
        backend = self._backend_for(principal_id, run_id, token=token)
        window = backend.focused_window(token=token)
        # Codex #213 wave 5, P2 4780801533: the single-window answer
        # must be bounded like list_windows — a verbatim title could
        # overflow the 64 KiB bridge frame (backstop -> internal_error).
        return {"window": _bounded_window_public(window) if window is not None else None}

    def screenshot(
        self,
        params: dict[str, object],
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        _check_params(params, frozenset({"window_id", "full_desktop", "full_screen"}))
        window_id = (
            _int_param(params, "window_id", default=0, minimum=0, maximum=MAX_WINDOW_ID) or None
        )
        full_desktop = _bool_param(params, "full_desktop", default=False)
        full_screen = _bool_param(params, "full_screen", default=False)
        if full_desktop and full_screen:
            raise _invalid_params("screenshot takes either full_desktop or full_screen, not both")
        if window_id is None and not (full_desktop or full_screen):
            # Codex #213 wave 15, P1 4799999715: an untargeted frame
            # is a FULL-PORTAL capture (pinned CUL returns the whole
            # screen uncropped when the target is None), not a
            # windowed one — it bypassed both the gate-3 scope gate
            # below and the shared windowed-frame isolation check, and
            # click_at accepts it as a full-desktop frame. Empty {}
            # is not a valid frame address: pass a window_id, or
            # request the full-desktop scope explicitly (full_desktop
            # / full_screen with the owner-authorized config). Refused
            # before any backend is spawned: no frame is published.
            raise _invalid_params(
                "screenshot requires window_id when neither full_desktop "
                "nor full_screen is set (an untargeted screenshot would "
                "publish a full-portal frame without the gate-3 scope)"
            )
        if full_desktop or full_screen:
            # Gate 3: a full-screen frame shows the whole desktop, so it
            # needs the explicit owner-authorized scope (config) AND an
            # explicit per-call flag — whether or not it is bound to a
            # target window (a window-targeted full frame without the
            # scope would make the scope trivially bypassable).
            if not self.config.allow_full_desktop_capture:
                raise DesktopError(
                    "full_desktop_not_authorized",
                    "full-desktop capture is not authorized: config "
                    "allow_full_desktop_capture is false (owner scope required)",
                )
            if full_desktop and window_id is not None:
                raise _invalid_params("screenshot with full_desktop=true takes no window_id")
        backend = self._backend_for(principal_id, run_id, token=token)
        # Geometry binding (Codex #213 wave 4, P1 4780436809; wave 5,
        # DOT residual PD-005): the bounds must be read on BOTH sides
        # of the capture. Reading them only after the shot stored NEW
        # geometry against OLD pixels when a window moved in between,
        # and click_at then trusted the frame. A window whose bounds
        # differ across the capture makes the frame untrustworthy —
        # refuse it (fail-closed, take a fresh screenshot).
        # Best-effort: if a read fails, that side's map is empty; the
        # surviving side is used for VIEWING, but the frame is only
        # clickable for windows whose bounds agree on both sides
        # (bounds_two_sided below) — a single measurement never binds
        # pixels to coordinates.
        pre_windows = _read_capture_windows(backend, token)
        shot = backend.screenshot(
            window_id=window_id, full_screen=(full_desktop or full_screen), token=token
        )
        post_windows = _read_capture_windows(backend, token)
        pre_bounds = _windows_to_bounds_map(pre_windows)
        post_bounds = _windows_to_bounds_map(post_windows)
        # DOT [FINDING] 2026-12-03 23:37 (P1, on 9818fb8): the
        # wave-13 scoping of this refusal rested on a false premise —
        # "the pixels show the target window alone". A portal crop is
        # a rectangle cut from a full-screen capture (pinned CUL
        # v0.7.62, server.rs:1452-1543: capture the screen through the
        # portal, then crop_png() the raw bytes), so another window's
        # pixels may be inside the target's rectangle. Until pixel
        # isolation is proven independently, ANY window moving during
        # a portal-crop capture refuses the frame — the pre-wave-13
        # behaviour is restored. A window absent from one side still
        # refuses nothing here (a single measurement never bound its
        # pixels — it just drops out of bounds_two_sided below);
        # the STATIC overlap is refused by the check after this one
        # (Codex #213 wave 14, P1 4792460302).
        if pre_bounds and post_bounds:
            moved = [
                wid
                for wid in pre_bounds.keys() & post_bounds.keys()
                if pre_bounds[wid] != post_bounds[wid]
            ]
            if moved:
                raise DesktopError(
                    "stale_screenshot",
                    f"window geometry changed during screenshot capture: "
                    f"windows {sorted(moved)} moved or resized "
                    "(take a fresh screenshot)",
                )
        # Codex #213 wave 14, P1 4792460302 (class 4, finding A;
        # DOT DEC-W14-D41-001, strict D4-1): a STATIC overlap is
        # invisible to the movement refusal above — an overlapping
        # window that does not move during the capture still leaves
        # its pixels in the target's rectangle. For a windowed
        # capture the frame must not be published when another
        # visible same-workspace window intersects the target's rect
        # on either side: refuse fail-closed. The check is the shared
        # criterion in _windowed_frame_refusal (also used by the
        # post-click frame in click_at, DOT [FINDING] P1 post-click,
        # 2026-12-04 01:59, and by the observe frame, Codex #213 wave 16,
        # P1 4801378240): both sides must confirm the frame — the
        # lists readable, the target present on both sides, its
        # bounds agreeing on both sides, no overlap on either side.
        # The service has no stacking order, so any intersection
        # refuses — including a window below the target (false
        # refusals are acceptable until a precise stacking check
        # exists). Unknown or incomplete metadata is not a clean map:
        # an unreadable window list, or a target absent from either
        # side, refuses the same way. Full-desktop frames are not
        # refused here — they show the whole desktop by design under
        # the separate gate-3 scope; the click on them is guarded by
        # the point-cover check in click_at. Residuals (not a
        # refusal): shell-UI transients (notifications, OSD, the
        # pill) are not windows and are invisible to this check, and
        # a window that appears and disappears between the two reads
        # is invisible to both — the same Q-VISUAL-RESIDUAL class as
        # the movement check (ADR-0013:215).
        if window_id is not None and not (full_desktop or full_screen):
            refusal = _windowed_frame_refusal(
                pre_windows,
                post_windows,
                target_window_id=window_id,
                context="windowed screenshot",
            )
            if refusal is not None:
                raise DesktopError("overlapping_window", refusal)
        # The pre-capture map is the capture-time estimate; the post
        # map is only a fallback when the pre read failed. Windows that
        # appeared after the pre read are absent (fail-closed: click_at
        # refuses a frame with no captured bounds for its target).
        capture_bounds = pre_bounds or post_bounds
        # Two-sided confirmation (DOT residual PD-005): only a window
        # whose bounds agree on BOTH sides of the capture is
        # trustworthy for a coordinate click. A window seen on one
        # side only was bound to geometry from a single measurement.
        bounds_two_sided = frozenset(
            wid
            for wid in pre_bounds.keys() & post_bounds.keys()
            if pre_bounds[wid] == post_bounds[wid]
        )
        data = shot.get("data")
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise DesktopError("screenshot_failed", "CUL returned an empty screenshot")
        meta = self._store_screenshot(
            shot,
            data=bytes(data),
            target_window_id=None if full_desktop else window_id,
            capture_bounds=capture_bounds,
            bounds_two_sided=bounds_two_sided,
        )
        return {
            "screenshot": meta.to_public(),
            "cropped_to_window": bool(shot.get("cropped_to_window", False)),
            "source": meta.source,
        }

    def _store_screenshot(
        self,
        shot: dict[str, object],
        *,
        data: bytes,
        target_window_id: int | None,
        capture_bounds: dict[int, tuple[int, int, int, int]] | None = None,
        bounds_two_sided: frozenset[int] | None = None,
    ) -> ScreenshotMeta:
        """Write the bytes to a file inside the screenshots root and
        register the metadata (bytes never ride a bridge frame).

        Metadata is validated BEFORE the file is written: an invalid
        result must not leave an orphan file on disk (Codex #213 wave 1,
        P2 4764730555).
        """
        # U8: scale mapping is load-bearing — a screenshot result
        # without scale / coordinate dims is an error, never a silent
        # default (scale=1.0 would mis-map every coordinate). Validate
        # FIRST, before any file is created.
        for field_name in ("width", "height", "coordinate_width", "coordinate_height", "scale"):
            if shot.get(field_name) is None:
                raise DesktopError(
                    "screenshot_failed",
                    f"screenshot result has no {field_name} (scale mapping requires it)",
                )
        width = _as_int(shot.get("width", 0))
        height = _as_int(shot.get("height", 0))
        coord_w = _as_int(shot.get("coordinate_width", 0))
        coord_h = _as_int(shot.get("coordinate_height", 0))
        scale = _as_float(shot.get("scale", 0))
        if width <= 0 or height <= 0 or coord_w <= 0 or coord_h <= 0 or scale <= 0:
            raise DesktopError(
                "screenshot_failed",
                "screenshot result has non-positive dimensions or scale",
            )
        # Codex #213 wave 8, P2 4783631597: dimensions had only a
        # lower bound, and the bytes had no bound at this seam at
        # all — validate both BEFORE any file is created.
        if (
            width > _MAX_SCREENSHOT_DIMENSION_PX
            or height > _MAX_SCREENSHOT_DIMENSION_PX
            or coord_w > _MAX_SCREENSHOT_DIMENSION_PX
            or coord_h > _MAX_SCREENSHOT_DIMENSION_PX
        ):
            raise DesktopError(
                "screenshot_failed",
                "screenshot result has absurd dimensions "
                f"({width}x{height}, coord {coord_w}x{coord_h})",
            )
        if len(data) > _MAX_SCREENSHOT_BYTES:
            raise DesktopError(
                "screenshot_failed",
                f"screenshot data exceeds the size limit "
                f"({len(data)} bytes > {_MAX_SCREENSHOT_BYTES})",
            )
        mime = str(shot.get("mime_type", "image/jpeg") or "image/jpeg")
        suffix = ".png" if "png" in mime else ".jpg"
        screenshot_id = uuid.uuid4().hex
        relative = f"desktop-screenshots/{screenshot_id}{suffix}"
        path = (self.config.screenshots_dir / relative).resolve()
        if not path.is_relative_to(self.config.screenshots_dir):
            raise DesktopError("screenshot_failed", "screenshot path escaped the screenshots dir")
        # Codex #213 wave 15, P2 4799999749: the mount check below
        # never consults the registry exclusions — check the ACTUAL
        # path (not just the dir) before mkdir/chmod/open.
        try:
            _check_screenshot_write_excluded(path, write_excluded=self.config.write_excluded)
        except PermissionError as exc:
            # DOT [FINDING] 2026-12-04 21:48 (P2): the exclusion reason
            # carries the absolute path — it stays server-side (logger),
            # the wire message is the stable step name.
            logger.warning("screenshot path is write-excluded: %s", exc)
            raise DesktopError(
                "screenshot_failed",
                "screenshot path is write-excluded",
            ) from exc
        # Codex #213 wave 10, P2 4786068872: mounts can appear AFTER
        # daemon start (the config is loaded once) — re-validate the
        # mount topology on every write, not only at config load.
        try:
            _check_screenshots_dir_mounts(path.parent, home=self.config.home)
        except (PermissionError, ValueError) as exc:
            # DOT [FINDING] 2026-12-04 21:48 (P2): same discipline as
            # the exclusion check above — the policy detail carries the
            # absolute path and stays server-side; the wire message is
            # the stable step name.
            logger.warning("screenshots dir fails the mount-aware mutation policy: %s", exc)
            raise DesktopError(
                "screenshot_failed",
                "screenshots dir fails the mount-aware mutation policy",
            ) from exc
        # Codex #213 wave 3, P2 4765426218: private modes regardless of
        # the daemon's umask (022 would otherwise leave 0755/0644,
        # readable by any local user). mkdir's mode is masked by umask,
        # so chmod after; the file is created O_EXCL so a pre-existing
        # file is never silently replaced.
        # Codex #213 wave 18, P2 4804371028: mkdir/chmod were unguarded —
        # ENOSPC/EACCES/EROFS escaped as a plain OSError, which handle()
        # does not catch, so the daemon connection died with no response
        # frame. Converted here, at the file seam, like the open below.
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            # Confined worker seccomp denies chmod; a directory this
            # process created already carries 0o700 (mkdir mode is
            # only masked by umask group/other bits, which 0o700
            # lacks). Chmod only a pre-existing wrong-mode dir.
            parent_stat = os.lstat(path.parent)
            if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(parent_stat.st_mode):
                raise OSError("screenshots dir is not a real directory")
            if stat.S_IMODE(parent_stat.st_mode) != 0o700:
                os.chmod(path.parent, 0o700)
        except OSError as exc:
            # DOT [FINDING] 2026-12-04 21:48 (P2): str(exc) carries the
            # absolute host path for a real filesystem error — it stays
            # server-side (logger), the wire message is the stable
            # step name.
            logger.warning("screenshot directory cannot be prepared: %s", exc)
            raise DesktopError(
                "screenshot_failed",
                "screenshot directory cannot be prepared",
            ) from exc
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise DesktopError(
                "screenshot_failed",
                f"screenshot file already exists: {screenshot_id} (refusing to replace it)",
            ) from exc
        except OSError as exc:
            # Codex #213 wave 18, P2 4804371028: only FileExistsError
            # was converted — any other open failure (ENOSPC, EACCES,
            # EROFS) escaped as a plain OSError. Converted here, at
            # the file seam where the cause is known.
            # DOT [FINDING] 2026-12-04 21:48 (P2): the exception text
            # carries the absolute host path — it stays server-side
            # (logger), the wire message is the stable step name.
            logger.warning("screenshot file cannot be created: %s", exc)
            raise DesktopError(
                "screenshot_failed",
                "screenshot file cannot be created",
            ) from exc
        # DOT [FINDING] 2026-12-03 17:22 (P1, failed-write cleanup):
        # the identity of the file THIS call created — (device, inode)
        # from fstat on the open fd. The cleanup below unlinks the
        # path only while it still names this exact file.
        try:
            created_stat = os.fstat(fd)
        except OSError:
            created_stat = None
        try:
            if stat.S_IMODE(os.fstat(fd).st_mode) != 0o600:
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                # DOT [FINDING] 2026-12-03 16:51 (P1): record the
                # store binding while the fd is open — the exact file
                # we created (fstat on the open fd, no path race) and
                # its parent directory's device. Deletion re-validates
                # it; a file whose binding cannot be confirmed is
                # never deleted.
                written_stat = os.fstat(fd)
            parent_stat = os.stat(path.parent)
        except OSError as exc:
            # The fd is already closed when the write failed inside the
            # `with` block; closing again only errors (EBADF) — this
            # matters only when fchmod itself failed.
            try:
                os.close(fd)
            except OSError:
                pass
            # A failed write must not leave a partial file behind —
            # but only the file this call created. The path may have
            # been replaced between the create and the cleanup (a
            # same-UID actor unlinking our file and writing its own
            # at the same name); unlinking by name then would delete a
            # file that is not ours. Compare (device, inode) with the
            # create-time fstat and skip the unlink on any mismatch
            # (same discipline as _delete_screenshot_file; the
            # nanosecond stat->unlink window is the same residual
            # there — a same-UID actor racing it could delete the file
            # directly anyway).
            if created_stat is not None:
                try:
                    current_stat = os.stat(path)
                except OSError:
                    current_stat = None
                if current_stat is not None and (current_stat.st_dev, current_stat.st_ino) == (
                    created_stat.st_dev,
                    created_stat.st_ino,
                ):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
            # Codex #213 wave 18, P2 4804371028: the write-error handler
            # re-raised the original OSError after cleanup, and handle()
            # does not catch OSError — the daemon connection died with
            # no response. The cleanup above is kept exactly; the error
            # is converted to a request-bound DesktopError instead.
            # DOT [FINDING] 2026-12-04 21:48 (P2): the exception text
            # carries the absolute host path — it stays server-side
            # (logger), the wire message is the stable step name.
            logger.warning("screenshot write failed: %s", exc)
            raise DesktopError(
                "screenshot_failed",
                "screenshot write failed",
            ) from exc
        # The public path is relative to the CONTAINING ROOT, not to
        # screenshots_dir: a consumer resolving root_id + path must land
        # on the file when screenshots_dir is a subdirectory of the root
        # (Codex #213 wave 2, P1 4764782007). Directly-constructed
        # configs (tests) carry no root path and keep the legacy
        # screenshots_dir-relative form.
        root_path = self.config.screenshots_root_path
        public_path = str(path.relative_to(root_path)) if root_path is not None else relative
        meta = ScreenshotMeta(
            screenshot_id=screenshot_id,
            width=width,
            height=height,
            coordinate_width=coord_w,
            coordinate_height=coord_h,
            scale=scale,
            source=str(shot.get("source", "") or ""),
            byte_count=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            root_id=self.config.screenshots_root_id,
            path=public_path,
            target_window_id=target_window_id,
            cropped_to_window=bool(shot.get("cropped_to_window", False)),
            file_path=path,
            capture_bounds=dict(capture_bounds) if capture_bounds else {},
            bounds_two_sided=frozenset(bounds_two_sided) if bounds_two_sided else frozenset(),
            file_dev=written_stat.st_dev,
            file_ino=written_stat.st_ino,
            file_parent_dev=parent_stat.st_dev,
        )
        with self._lock:
            # Codex #213 wave 7, P2 4782114068: check the closed flag
            # atomically with the registration — shutdown() clears the
            # registry under this same lock, so a screenshot that
            # finished writing after shutdown must not be published
            # (its file would otherwise stay on disk unregistered
            # until a late startup-GC). Delete the just-written file
            # instead of leaving an orphan sensitive frame.
            if self._closed:
                self._delete_screenshot_file(meta)
                raise DesktopError(
                    "desktop_unavailable",
                    "desktop service is shut down; refusing to register a screenshot",
                )
            self._screenshots[screenshot_id] = meta
            self._evict_stale_screenshots_locked()
        return meta

    def _gc_startup_screenshots(self) -> None:
        """Count unconfirmed stale screenshot files left by a previous run.

        Codex #213 wave 5, P2 4780801560: shutdown() deletes the
        registered files, but a daemon that crashed never runs
        shutdown — its screenshots would accumulate across restarts.

        DOT [FINDING] 2026-12-03 17:49 (P1, startup GC — the same P1
        as 17:22): the previous GC deleted a leftover when it matched
        an identity conjunction (service filename scheme, mode 0600,
        this UID, image magic, same device, stale, mount policy) —
        but those checks only DESCRIBE a file, they do not prove
        SlavikAI created it: a foreign screenshot of the same user
        can match them without deliberate forgery, and dirfd pins the
        directory, not the origin of the files inside it. So the
        startup GC deletes NOTHING: a previous-run file has no trusted
        record of its creation, and auto-deletion without one risks
        deleting foreign files. The scan still runs (bounded,
        streaming — see the 14:37 note below) and logs how many
        unconfirmed stale files were left in place; only files the
        service itself registered are deleted, at TTL eviction and
        shutdown, where the (device, inode) binding is proven.
        Follow-up (NOT built here): a trusted creation record — e.g.
        a registry persisted across restarts — would let a future GC
        delete unconfirmed files safely; until one exists, they stay.
        Best-effort and bounded; never raises.
        """
        subdir = self.config.screenshots_dir / "desktop-screenshots"
        cutoff = time.time() - SCREENSHOT_TTL_S
        examined = 0
        stale_unconfirmed = 0
        # DOT [FINDING] 2026-12-03 14:37: the wave-9 bound counted
        # iterations of the outer loop, but Path.iterdir() in CPython
        # 3.14.4 first collects the whole scandir into a list
        # (coordinator-measured: +12 MiB RSS on a 60k-entry directory
        # after a single next(), vs 0 for os.scandir()) — so the scan
        # bound never bounded the memory. Read through the streaming
        # os.scandir() and count the records READ (examined), one at a
        # time; nothing is retained per entry. The explicit next() loop
        # is deliberate: a for loop pulls one entry past the limit
        # before the check breaks.
        try:
            scandir_it = os.scandir(subdir)
        except OSError:
            return
        with scandir_it:
            while examined < _GC_STARTUP_SCAN_LIMIT:
                try:
                    entry = next(scandir_it)
                except StopIteration:
                    break
                except OSError:
                    return
                examined += 1
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                        continue
                except OSError:
                    continue
                stale_unconfirmed += 1
        if stale_unconfirmed:
            logger.warning(
                "startup GC: %d unconfirmed stale screenshot file(s) left in place "
                "(no trusted creation record; not deleted)",
                stale_unconfirmed,
            )

    def _delete_screenshot_file(self, meta: ScreenshotMeta) -> None:
        """Best-effort delete of an evicted/expired screenshot file.

        Eviction used to drop only the registry entry and leak the file
        (Codex #213 wave 1, P2 4764730555). Deletion is
        containment-checked and never raises: a failed delete must not
        break the call that triggered the eviction.

        DOT [FINDING] 2026-12-03 16:51 (P1, file-mutation boundary):
        the old check proved only string nesting under
        screenshots_dir — after a mount-topology change the same path
        may name a file on another store, so cleanup could delete a
        file that is not the registered snapshot. Deletion now proves
        the store binding, the same boundary as the write path: the
        mount-aware policy is re-validated, the parent directory is
        pinned by file descriptor and its device compared with the
        device recorded at write time, and the file's (device, inode)
        is compared with the recorded one. Any mismatch, any failed
        re-validation, or a missing binding skips the delete (the
        registry entry is still dropped by the caller) — a delete
        that cannot prove it removes the registered snapshot removes
        nothing. The residual check-then-unlink window (a mount
        appearing between the validation and the unlink) is closed
        for the directory itself by the pinned dirfd; a same-directory
        rename in that window would need write access to the 0700
        screenshots dir, the same trust the write path already places
        in it.
        """
        path = meta.file_path
        if path is None:
            return
        if meta.file_dev is None or meta.file_ino is None or meta.file_parent_dev is None:
            return
        try:
            resolved = path.resolve()
        except OSError:
            return
        if not resolved.is_relative_to(self.config.screenshots_dir):
            return
        try:
            _check_screenshots_dir_mounts(resolved.parent, home=self.config.home)
        except (PermissionError, ValueError):
            return
        try:
            dir_fd = os.open(resolved.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError:
            return
        try:
            if os.fstat(dir_fd).st_dev != meta.file_parent_dev:
                return
            try:
                st = os.stat(resolved.name, dir_fd=dir_fd, follow_symlinks=False)
            except OSError:
                return
            if st.st_dev != meta.file_dev or st.st_ino != meta.file_ino:
                return
            try:
                os.unlink(resolved.name, dir_fd=dir_fd)
            except OSError:
                pass
        finally:
            os.close(dir_fd)

    def _evict_stale_screenshots_locked(self) -> None:
        now = time.monotonic()
        stale = [
            sid
            for sid, meta in self._screenshots.items()
            if now - meta.created_at_mono > SCREENSHOT_TTL_S
        ]
        for sid in stale:
            self._delete_screenshot_file(self._screenshots[sid])
            del self._screenshots[sid]
        # Bound the registry: keep the newest 32.
        if len(self._screenshots) > 32:
            ordered = sorted(self._screenshots.items(), key=lambda item: item[1].created_at_mono)
            for sid, meta in ordered[: len(self._screenshots) - 32]:
                self._delete_screenshot_file(meta)
                del self._screenshots[sid]

    def _screenshot_meta(self, screenshot_id: str) -> ScreenshotMeta:
        with self._lock:
            meta = self._screenshots.get(screenshot_id)
            if meta is None:
                raise DesktopError(
                    "stale_screenshot",
                    f"unknown or expired screenshot_id: {screenshot_id} "
                    "(take a fresh screenshot and use its id)",
                )
            if time.monotonic() - meta.created_at_mono > SCREENSHOT_TTL_S:
                self._delete_screenshot_file(meta)
                del self._screenshots[screenshot_id]
                raise DesktopError(
                    "stale_screenshot",
                    f"screenshot_id expired: {screenshot_id} (take a fresh screenshot)",
                )
            return meta

    def _record_snapshot(
        self,
        snapshot_id: str,
        app_id: str | None,
        window_id: int | None,
        identities: dict[int, str | None] | None = None,
    ) -> None:
        with self._lock:
            self._snapshots[snapshot_id] = (
                app_id,
                window_id,
                time.monotonic(),
                dict(identities) if identities is not None else {},
            )
            if len(self._snapshots) > 64:
                ordered = sorted(self._snapshots.items(), key=lambda item: item[1][2])
                for sid, _ in ordered[: len(self._snapshots) - 64]:
                    del self._snapshots[sid]

    def _check_snapshot(self, snapshot_id: str) -> tuple[str | None, int | None]:
        with self._lock:
            entry = self._snapshots.get(snapshot_id)
            if entry is None:
                raise DesktopError(
                    "stale_snapshot",
                    f"unknown or expired snapshot_id: {snapshot_id} "
                    "(observe the app again and use the fresh snapshot id)",
                )
            app_id, window_id, created_at, _identities = entry
            if time.monotonic() - created_at > SNAPSHOT_TTL_S:
                del self._snapshots[snapshot_id]
                raise DesktopError(
                    "stale_snapshot",
                    f"snapshot_id expired: {snapshot_id} (observe the app again)",
                )
            return app_id, window_id

    def _check_element_identity(
        self, snapshot_id: str, element_index: int, fresh_node: TreeNode
    ) -> None:
        """Bind the fresh node to the OBSERVED element by ``object_ref``.

        Indices float: the tree compacts differently between two
        get_app_state calls (live A2 2026-12-02: 17 vs 9 tab panels),
        so the same index can name a different element. ``object_ref``
        is stable across snapshots for the same element (live probe
        2026-12-02: 85/85 refs common, 0 index-changed). A mismatch —
        or an index the observed snapshot never had — is
        ``stale_snapshot``: refuse, never dispatch at the wrong
        element. When the observed node carried no ``object_ref`` the
        backend gave no identity anchor and the check is skipped (CUL
        always provides one; the skip exists for backends that do not
        — the index-only resolution then stands, as before).
        """
        with self._lock:
            entry = self._snapshots.get(snapshot_id)
            if entry is None:
                raise DesktopError(
                    "stale_snapshot",
                    f"unknown or expired snapshot_id: {snapshot_id} "
                    "(observe the app again and use the fresh snapshot id)",
                )
            identities = entry[3]
        if element_index not in identities:
            raise DesktopError(
                "stale_snapshot",
                f"element {element_index} was not in the observed snapshot "
                f"{snapshot_id} (observe the app again and use the fresh snapshot id)",
            )
        observed_ref = identities[element_index]
        if observed_ref is None:
            return
        if fresh_node.object_ref != observed_ref:
            raise DesktopError(
                "stale_snapshot",
                f"element {element_index} changed between observe and dispatch "
                f"(object_ref {observed_ref!r} -> {fresh_node.object_ref!r}); "
                "the tree shifted — observe the app again and use the fresh snapshot id",
            )

    # -- internal reads ------------------------------------------------

    def _read_app_state(
        self,
        token: CancelToken,
        principal_id: str | None,
        run_id: str | None,
        *,
        app_id: str | None = None,
        pid: int | None = None,
        window_id: int | None = None,
        include_screenshot: bool = False,
    ) -> dict[str, object]:
        """Fresh get_app_state, normalized + capped, snapshot recorded.

        Only ever called for the TARGET app/window (gate 3: no tree or
        observation of non-target apps)."""
        backend = self._backend_for(principal_id, run_id, token=token)
        # Codex #213 wave 16, P1 4801378240: the observe frame is a
        # windowed portal crop like screenshot() and the post-click
        # frame, so the same shared criterion applies — the window
        # lists must be read on BOTH sides of the get_app_state RPC
        # that captures it. Only for an explicit screenshot request:
        # _pre_dispatch/_reobserve call this without
        # include_screenshot and must not gain extra RPCs.
        pre_windows = _read_capture_windows(backend, token) if include_screenshot else []
        raw = backend.get_app_state(
            app_id=app_id,
            pid=pid,
            window_id=window_id,
            include_screenshot=include_screenshot,
            token=token,
        )
        post_windows = _read_capture_windows(backend, token) if include_screenshot else []
        nodes_raw = raw.get("nodes")
        nodes: list[TreeNode] = []
        truncated = bool(raw.get("truncated", False))
        if isinstance(nodes_raw, list):
            for item in nodes_raw:
                # The backend normalizes to TreeNode (Protocol); raw
                # dicts are accepted too (defense-in-depth).
                if isinstance(item, TreeNode):
                    node = item
                elif isinstance(item, dict):
                    node = _node_from_raw(item)
                else:
                    continue
                if node.depth > MAX_OBSERVE_DEPTH:
                    truncated = True
                    continue
                nodes.append(node)
                if len(nodes) >= MAX_OBSERVE_NODES:
                    truncated = True
                    break
        window_raw = raw.get("window")
        window: WindowInfo | None = None
        if isinstance(window_raw, WindowInfo):
            window = window_raw
        elif isinstance(window_raw, dict):
            window = _window_from_raw(window_raw)
        # The backend window must be the requested one (Codex #213 wave 1,
        # P1 4764730613): the allowlist/password checks in _pre_dispatch
        # run against the REQUESTED identity, so a tree from a different
        # window would let window A identity authorize window B tree.
        # A missing window (None) is NOT an error here — _reobserve
        # detects it as window_changed; raising would turn window-change
        # detection into retries until the budget expires.
        if window is not None and window_id is not None and window.window_id != window_id:
            raise DesktopError(
                "window_mismatch",
                f"backend returned window {window.window_id} for requested window {window_id}",
            )
        if window is not None and app_id is not None:
            state_app_id = raw.get("app_id")
            if isinstance(state_app_id, str) and (
                _normalize_app_id(state_app_id) != _normalize_app_id(app_id)
            ):
                raise DesktopError(
                    "window_mismatch",
                    f"backend returned app {state_app_id!r} for requested app {app_id!r}",
                )
        # CUL reports tree node bounds WINDOW-RELATIVE (live probe
        # 2026-12-02: Text Editor window node (0,0,792,587) vs WindowInfo
        # (884,407,792,587)). _node_at_point compares
        # SCREEN coords (password check, caret tracking), so translate
        # the nodes into the screen frame when the tree's top container
        # sits at (0,0) with the window's size. A window at the screen
        # origin needs no translation; a tree already in the screen
        # frame (top node matches the WindowInfo bounds) is left alone.
        if window is not None and (window.bounds["x"] != 0 or window.bounds["y"] != 0):
            for top in nodes:
                if (
                    top.role in ("window", "frame")
                    and top.bounds is not None
                    and top.bounds.get("x") == 0
                    and top.bounds.get("y") == 0
                    and top.bounds.get("width") == window.bounds["width"]
                    and top.bounds.get("height") == window.bounds["height"]
                ):
                    origin_x = window.bounds["x"]
                    origin_y = window.bounds["y"]
                    for node in nodes:
                        if node.bounds is not None and "x" in node.bounds and "y" in node.bounds:
                            node.bounds = {
                                **node.bounds,
                                "x": node.bounds["x"] + origin_x,
                                "y": node.bounds["y"] + origin_y,
                            }
                    break
        snapshot_id = str(raw.get("snapshot_id", "") or "")
        state_app_id = raw.get("app_id")
        if snapshot_id:
            # Identity binding for click/set_text: the observed tree's
            # index -> object_ref map. Indices float between snapshots
            # (live A2: 17 vs 9 tab panels); object_ref is stable for
            # the same element (probe 2026-12-02: 85/85 refs common).
            self._record_snapshot(
                snapshot_id,
                str(state_app_id) if state_app_id is not None else app_id,
                window.window_id if window is not None else window_id,
                identities={node.index: node.object_ref for node in nodes},
            )
        state: dict[str, object] = {
            "snapshot_id": snapshot_id,
            "app_id": state_app_id if state_app_id is not None else app_id,
            "window": window,
            "nodes": nodes,
            "node_count": _as_int(raw.get("node_count", len(nodes)) or len(nodes), len(nodes)),
            "truncated": truncated,
            "tree_scoped": bool(raw.get("tree_scoped", False)),
            "backend": str(raw.get("backend", "") or ""),
            "has_tree": _has_content_tree(nodes),
            "screenshot": None,
        }
        shot = raw.get("screenshot")
        if include_screenshot and isinstance(shot, dict):
            data = shot.get("data")
            if isinstance(data, (bytes, bytearray)) and data:
                # Codex #213 wave 16, P1 4801378240: the observe frame
                # is the third frame-publication surface — a windowed
                # portal crop (pinned CUL get_app_state captures the
                # whole screen via the portal, then crop_png cuts a
                # dumb rectangle), so a static overlap leaves foreign
                # pixels in it exactly as on screenshot() and the
                # post-click frame. The view-only/unclickable property
                # (bounds_two_sided=frozenset(), click_at refuses
                # stale_screenshot) does NOT prevent the disclosure:
                # the file exists and its path is returned in the
                # answer. The frame is stored only when the SHARED
                # criterion in _windowed_frame_refusal confirms it on
                # both sides (lists readable, target present on both
                # sides, bounds agreeing, no overlap on either side,
                # each side against its own geometry). On refusal no
                # frame is stored, no file is created, and the answer
                # carries no screenshot path — only the frame is
                # withheld, the tree still returns (the agent can call
                # screenshot() for the diagnostic refusal). A frame
                # with no known target is refused the same way: an
                # untargeted frame is a full-portal capture (wave 15,
                # P1 4799999715), not a windowed one.
                target_id = window.window_id if window is not None else window_id
                refusal: str | None
                if target_id is None:
                    refusal = (
                        "observe frame refused: no target window is known "
                        "for the frame, so the capture cannot be bound to "
                        "a window (take a fresh screenshot)"
                    )
                else:
                    refusal = _windowed_frame_refusal(
                        pre_windows,
                        post_windows,
                        target_window_id=target_id,
                        context="observe frame",
                    )
                if refusal is None:
                    state["screenshot"] = self._store_screenshot(
                        shot,
                        data=bytes(data),
                        target_window_id=window.window_id if window is not None else window_id,
                        capture_bounds=(
                            {window.window_id: _bounds_tuple(window.bounds)}
                            if window is not None
                            else None
                        ),
                        # DOT residual PD-005 (Codex #213 wave 6): the bounds
                        # come from the SAME get_app_state call as the frame,
                        # but that is ONE RPC — in pinned CUL the window is
                        # determined before a separate frame capture, so a
                        # single RPC does not confirm the bounds relate to
                        # the frame's pixels. A single measurement NEVER
                        # binds pixels to coordinates: the observe frame
                        # stays VIEWABLE, but it is NOT clickable (click_at
                        # refuses it with stale_screenshot). For clicking,
                        # take a dedicated screenshot — it reads bounds on
                        # BOTH sides of the capture.
                        bounds_two_sided=frozenset(),
                    )
        return state

    def _app_state_public(
        self, state: dict[str, object], *, include_screenshot: bool
    ) -> dict[str, object]:
        nodes = state["nodes"]
        assert isinstance(nodes, list)
        window = state["window"]
        assert window is None or isinstance(window, WindowInfo)
        screenshot = state.get("screenshot")
        nodes_public, nodes_trimmed = _bounded_nodes_public(nodes)
        result: dict[str, object] = {
            "snapshot_id": state["snapshot_id"],
            "app_id": state["app_id"],
            # Codex #213 wave 5, P2 4780801533: bounded like
            # list_windows (see focused_window above).
            "window": _bounded_window_public(window) if window is not None else None,
            "nodes": nodes_public,
            "node_count": state["node_count"],
            "truncated": bool(state["truncated"]) or nodes_trimmed,
            "has_tree": state["has_tree"],
            "tree_scoped": state["tree_scoped"],
            "backend": state["backend"],
        }
        if include_screenshot:
            result["screenshot"] = (
                screenshot.to_public() if isinstance(screenshot, ScreenshotMeta) else None
            )
        return result

    # -- pre-dispatch gates --------------------------------------------

    def _check_allowlist(self, app_id: str | None) -> None:
        normalized = _normalize_app_id(app_id)
        allowed = {_normalize_app_id(entry) for entry in self.config.allowlist}
        if normalized is None or normalized not in allowed:
            # Codex #213 wave 9, P2 4784432224 (sweep): the verbatim
            # allowlist in this error message is unbounded output —
            # bound it the same way as the health page (error frames
            # are safe by construction, but the message need not carry
            # the whole list).
            page, total, truncated = _bounded_str_page(
                list(self.config.allowlist),
                max_entries=MAX_LIST_WINDOWS,
                max_chars=_LIST_WINDOW_APP_ID_CHARS,
            )
            allowed_text = str(page)
            if truncated:
                allowed_text += f" (+{total - len(page)} more, {total} total)"
            raise DesktopError(
                "not_allowlisted",
                f"app {app_id!r} is not in the desktop allowlist "
                f"(owner-managed, deny-all; allowed: {allowed_text})",
            )

    def _resolve_window(
        self,
        token: CancelToken,
        principal_id: str | None,
        run_id: str | None,
        *,
        window_id: int | None,
    ) -> WindowInfo:
        """Fresh window list; the target must be present and identified
        by id. A window that is not in the fresh list is refused."""
        backend = self._backend_for(principal_id, run_id, token=token)
        if window_id is not None:
            for window in backend.list_windows(token=token):
                if window.window_id == window_id:
                    return window
            raise DesktopError(
                "window_not_found",
                f"window {window_id} is not in the current window list (closed or moved)",
            )
        focused = backend.focused_window(token=token)
        if focused is None:
            raise DesktopError("window_not_found", "no focused window")
        return focused

    def _pre_dispatch(
        self,
        token: CancelToken,
        principal_id: str | None,
        run_id: str | None,
        *,
        window_id: int | None,
        require_portal: bool,
        require_tree_scope: bool = False,
    ) -> tuple[WindowInfo, dict[str, object]]:
        """Shared pre-dispatch gate (schema §4.4/§4.7, gates 1/6).

        Order: run stop -> fresh window -> elevation -> allowlist ->
        portal route (gate 1) -> fresh tree (password/focus baseline,
        tree scope: an unscoped tree is refused wherever control
        consults nodes (require_tree_scope per call site).
        Every check is fresh, immediately before the call (gate 2's
        achievable half: the post-grant re-check is impossible via MCP,
        so the pre-dispatch checks are the last ones before the call;
        re-observation after the action only detects a window change,
        it cannot undo an executed action)."""
        if self._is_run_stopped(principal_id, run_id):
            raise DesktopError(
                "run_stopped",
                "this run was stopped "
                f"({self._stopped_reason(principal_id, run_id)}); "
                "no further desktop control calls are accepted for it",
            )
        window = self._resolve_window(token, principal_id, run_id, window_id=window_id)
        if _is_elevation_window(window, self.config.elevation_app_ids):
            raise DesktopError(
                "elevation_denied",
                f"window {window.window_id} belongs to an elevation agent "
                f"({window.app_id}); interaction with elevation dialogs is a hard deny (test A19)",
            )
        self._check_allowlist(window.app_id)
        if require_portal and window.client_type != "wayland":
            # Gate 1: env pins alone do NOT prove portal-only for X11
            # windows. A window whose route cannot be proven portal is
            # refused pre-dispatch, never attempted.
            raise DesktopError(
                "route_not_guaranteed",
                f"window {window.window_id} client_type={window.client_type!r}: "
                "the portal route cannot be guaranteed before dispatch; "
                "X11/unknown windows are refused, not attempted (gate 1)",
            )
        state = self._read_app_state(
            token,
            principal_id,
            run_id,
            app_id=window.app_id,
            window_id=window.window_id,
        )
        if (state.get("has_tree") or require_tree_scope) and not state.get("tree_scoped"):
            # Codex #213 wave 11, P1 4787993784 + DOT [FINDING]
            # 2026-12-03 19:18 (P1 follow-up): the tree_scoped flag was
            # stored but never checked — click/set_text resolved
            # element_index against whatever tree this returned, so a
            # tree carrying another window's nodes passed the checks
            # run for the REQUESTED window. A tree the backend does
            # not scope to the requested window is refused before ANY
            # control dispatch that consults nodes. Reads are unaffected
            # (observe keeps returning unscoped trees). The wave-11
            # gate applied only when the tree carried content, but
            # has_tree=False means chrome-only nodes, not no nodes:
            # a chrome-only tree still carries nodes (frame, menu bar,
            # menu item) that semantic commands resolve targets from,
            # so scope is required wherever control uses nodes,
            # regardless of has_tree. Ops that consult no tree keep
            # the has_tree-only gate: visual-only click_at (coordinates,
            # no tree consulted) and activate_window (window_id only).
            raise DesktopError(
                "tree_not_scoped",
                f"the accessibility tree is not scoped to window "
                f"{window.window_id}: the backend returned nodes that "
                f"are not proven to belong to the requested window, so "
                f"no input is dispatched on this tree — observe the app again",
            )
        return window, state

    def _read_indicator_state(
        self, backend: DesktopBackend, token: CancelToken
    ) -> dict[str, object]:
        """One validated pill read (mechanism answers + well-formed +
        ours when visible). Any failure is indicator_unavailable —
        the pill is mandatory, so an unreadable mechanism refuses the
        call instead of letting it run unindicated."""
        try:
            state = backend.get_indicator_state(token=token)
        except Exception as exc:  # noqa: BLE001 - any failure is unavailable
            raise DesktopError(
                "indicator_unavailable",
                f"GNOME Shell extension indicator is not reachable: {exc}",
            ) from exc
        if not isinstance(state, dict) or "visible" not in state:
            raise DesktopError(
                "indicator_unavailable",
                "GNOME Shell extension indicator returned no state",
            )
        visible = state.get("visible")
        if not isinstance(visible, bool):
            raise DesktopError(
                "indicator_unavailable",
                "GNOME Shell extension indicator returned a malformed visible flag",
            )
        if visible and state.get("agent") != self.config.client_name:
            raise DesktopError(
                "indicator_unavailable",
                "GNOME Shell extension pill names a different agent "
                f"(agent={state.get('agent')!r}, expected {self.config.client_name!r})",
            )
        return state

    def _check_indicator(
        self, backend: DesktopBackend, token: CancelToken, *, op: str, dwell: bool = True
    ) -> IndicatorBaseline:
        """Pre-dispatch indicator gate (§4.7 + F6 + §9.3 announce).

        1. Mechanism + freshness baseline (DEC-T11-F6-001 variant A):
        the extension must answer, a visible pill must be ours, and a
        stale same-op pill (no event id exists to tell it from a fresh
        one) quiesces until it hides or refuses typed — no dispatch
        on a pill that may be the previous call's.
        2. Announce (§9.3 repeat live 2026-12-19): pinned CUL emits
        its pill INSIDE the tool call milliseconds before dispatch
        with no wait (semantic click: indicator.action("click") then
        immediately invoke_accessibility_action, server.rs:2476), and
        a fast AT-SPI click returns in ~6 ms — before any sampler
        poll, and before a human can see the pill. There is no
        announce-only CUL tool. The service therefore shows its own
        pill for this op BEFORE dispatch through the same upstream
        indicator helper CUL reports to (agent + tool only, closed
        tool set; see send_indicator_announce), waits until the
        extension state proves that exact pill visible (bounded by
        INDICATOR_ANNOUNCE_TIMEOUT_S), and dwells
        INDICATOR_ANNOUNCE_DWELL_S so the Owner can see it before
        the effect. ``dwell=False`` only for click_at, whose CUL
        pointer path already glides 350 ms after its own emission
        before input. An announce that fails or is never observed
        refuses typed (indicator_unavailable) BEFORE dispatch — the
        call never runs unindicated. CUL still emits its own event
        inside the call (resetting the pill's 8 s auto-hide); the
        announce precedes the effect, it does not forge CUL's event
        or claim the effect happened.
        """
        state = self._read_indicator_state(backend, token)
        if state.get("visible") and state.get("tool") == op:
            # Stale same-op pill: quiesce until it hides (or shows a
            # different tool), bounded; a pill that never hides
            # refuses the call before any dispatch.
            deadline = time.monotonic() + INDICATOR_QUIESCE_TIMEOUT_S
            while True:
                token.check()
                if time.monotonic() >= deadline:
                    raise DesktopError(
                        "indicator_unavailable",
                        "GNOME Shell extension pill still shows this agent "
                        f"and operation {op!r} from a previous call after "
                        f"{INDICATOR_QUIESCE_TIMEOUT_S:.0f} s: a fresh pill "
                        "for this call cannot be proven, refusing before dispatch",
                    )
                time.sleep(INDICATOR_QUIESCE_POLL_S)
                state = self._read_indicator_state(backend, token)
                if not state.get("visible") or state.get("tool") != op:
                    break
        baseline_state = state
        token.check()
        try:
            backend.announce_indicator(tool=op, token=token)
        except DesktopError:
            raise
        except Exception as exc:  # noqa: BLE001 - any failure is unavailable
            raise DesktopError(
                "indicator_unavailable", f"indicator announce failed: {exc}"
            ) from exc
        deadline = time.monotonic() + INDICATOR_ANNOUNCE_TIMEOUT_S
        while True:
            token.check()
            announced = self._read_indicator_state(backend, token)
            if announced.get("visible") and announced.get("tool") == op:
                observed_at = time.monotonic()
                break
            if time.monotonic() >= deadline:
                raise DesktopError(
                    "indicator_unavailable",
                    f"announced indicator pill for operation {op!r} was not "
                    f"observed visible within {INDICATOR_ANNOUNCE_TIMEOUT_S:.0f} s; "
                    "refusing before dispatch",
                )
            time.sleep(INDICATOR_ANNOUNCE_POLL_S)
        if dwell:
            # Human-visible dwell before the effect; token-checked in
            # slices so STOP during the dwell still prevents dispatch.
            dwell_deadline = time.monotonic() + INDICATOR_ANNOUNCE_DWELL_S
            while True:
                token.check()
                remaining = dwell_deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(remaining, 0.05))
        # Post-dwell re-read: a pill replaced or hidden during the
        # dwell (concurrent agent/event) must not dispatch on the
        # strength of the pre-dwell observation. One extra state read
        # immediately before dispatch; anything but this exact pill
        # still visible refuses typed, fail-closed.
        token.check()
        final = self._read_indicator_state(backend, token)
        if not final.get("visible") or final.get("tool") != op:
            raise DesktopError(
                "indicator_unavailable",
                f"announced indicator pill for operation {op!r} was "
                "replaced or hidden before dispatch; refusing before "
                "dispatch",
            )
        return IndicatorBaseline(state=baseline_state, announced_observed_at_mono=observed_at)

    def _sample_indicator(
        self,
        backend: DesktopBackend,
        token: CancelToken,
        *,
        op: str,
        baseline: IndicatorBaseline | None = None,
    ) -> bool:
        """One pill observation: visible + our agent + this op's tool.

        A sample that fails (extension unreachable mid-call) is not an
        observation — it returns False, never raises. With a baseline
        (the pre-announce pill from _check_indicator), a sample counts
        only when the baseline could not be the pill being seen: the
        baseline was hidden, or it showed a different tool.
        _check_indicator already guarantees a clean baseline at
        dispatch (it quiesces or refuses on a same-op pill), so this
        is defense-in-depth — and it is what makes the sampler's
        verdict attributable to THIS call rather than to a stale pill.
        """
        try:
            state = backend.get_indicator_state(token=token)
        except Exception:  # noqa: BLE001 - sampling never fails the call
            return False
        if (
            not isinstance(state, dict)
            or not bool(state.get("visible"))
            or state.get("agent") != self.config.client_name
            or state.get("tool") != op
        ):
            return False
        if (
            baseline is not None
            and baseline.state.get("visible")
            and baseline.state.get("tool") == op
        ):
            return False
        return True

    def _run_with_indicator_sampling(
        self,
        backend: DesktopBackend,
        fn: typing.Callable[[], dict[str, object]],
        token: CancelToken,
        *,
        op: str,
        baseline: IndicatorBaseline | None = None,
    ) -> tuple[dict[str, object], IndicatorEvidence]:
        """Run a control call while sampling the extension pill.

        The announce in _check_indicator already proved this op's
        pill visible BEFORE dispatch; that proof is the evidence
        (announced_before_dispatch, negative first_observed_ms). The
        sampler (immediate first sample, then every
        INDICATOR_SAMPLE_POLL_S) plus a final synchronous sample stay
        as the during/after observation for sampler-only callers and
        as defense-in-depth: a call whose pill was never observed by
        any path is never confirmed (unverified), even when
        re-observation agrees (Codex #213 wave 5, P1 4780801570).
        Timing is honest: a pill first seen by the post-return sample
        keeps observed_before_return=False.
        """
        done = threading.Event()
        started = time.monotonic()
        first_observed_ms: list[int] = []

        def note_observed() -> None:
            if not first_observed_ms:
                first_observed_ms.append(int((time.monotonic() - started) * 1000))

        def sampler() -> None:
            # Immediate first sample: the announced pill is already
            # visible at dispatch start, and a fast AT-SPI call can
            # return before a 0.1 s poll would ever run (§9.3).
            if self._sample_indicator(backend, token, op=op, baseline=baseline):
                note_observed()
                return
            while not done.wait(INDICATOR_SAMPLE_POLL_S):
                if self._sample_indicator(backend, token, op=op, baseline=baseline):
                    note_observed()
                    return

        thread = threading.Thread(target=sampler, daemon=True, name="desktop-indicator-sampler")
        thread.start()
        try:
            result = fn()
        finally:
            done.set()
            thread.join(timeout=2.0)
        observed_before_return = bool(first_observed_ms)
        if not first_observed_ms and self._sample_indicator(
            backend, token, op=op, baseline=baseline
        ):
            note_observed()
        if baseline is not None:
            # Announce proof predates dispatch: first observation is
            # the announce observation, before the effect and before
            # return, by construction of _check_indicator.
            return result, IndicatorEvidence(
                observed=True,
                # floor, not int(): a sub-ms announce offset must
                # stay negative evidence, never truncate to 0.
                first_observed_ms=math.floor(
                    (baseline.announced_observed_at_mono - started) * 1000
                ),
                observed_before_return=True,
                announced_before_dispatch=True,
            )
        evidence = IndicatorEvidence(
            observed=bool(first_observed_ms),
            first_observed_ms=first_observed_ms[0] if first_observed_ms else None,
            observed_before_return=observed_before_return,
        )
        return result, evidence

    # -- result handling -----------------------------------------------

    @staticmethod
    def _check_result_ok(result: dict[str, object], op: str) -> None:
        if not result.get("ok"):
            message = str(result.get("message", "") or "")
            if _is_portal_denied(message):
                code = "denied"
            elif _is_portal_coordinate_unmapped(message):
                code = "coordinate_unmapped"
            else:
                code = "backend_error"
            raise DesktopError(code, f"{op} failed: {message!r}")

    def _assert_route(
        self, result: dict[str, object], *, expected: tuple[str, ...], op: str
    ) -> str:
        """Post-action route assertion (detector only — the guarantee is
        pre-dispatch). Route is message text, never a structured field
        (F1); the backend normalizes it to an enum."""
        route = str(result.get("route", ROUTE_UNKNOWN) or ROUTE_UNKNOWN)
        if route not in expected:
            code = "route_not_portal" if ROUTE_PORTAL in expected else "route_not_atspi"
            raise DesktopError(
                code,
                f"{op}: route was {route!r}, expected one of {sorted(expected)}; "
                f"result: {result.get('message', '')!r}",
            )
        return route

    def _build_effect_projection(
        self,
        *,
        kind: str,
        fields: dict[str, object],
        request_id: str,
        principal_id: str | None,
        run_id: str | None,
        window_id: int,
        app_id: str | None,
    ) -> dict[str, object] | None:
        """Pre-dispatch effect projection + frame check (schema §4.4).

        Built BEFORE dispatch; finalized only after verification. A
        projection that does not fit raises effect_build_failed and the
        call is never dispatched.

        The check budgets the WORST-CASE full answer (Codex #213 wave 3,
        P1 4765426222), not just {"ok": true, "effect": ...}: the real
        answer repeats app_id/window_id and adds route/verified, and the
        finalized effect gains the route/verified fields — so a
        projection that fits alone can still overflow once the answer is
        assembled, after the input was already sent and the effect
        finalized. The route is the longest any control answer can carry
        ("portal"). The unverified answers carry no effect block and are
        smaller where it matters: their only extra is a fixed-size
        post_screenshot meta (~400 bytes, independent of the fields that
        can blow the frame), while the verified answer repeats the
        unbounded app_id — so the verified shape is the binding case.
        """
        if self._effect_emitter is None:
            return None
        projection = self._effect_emitter.build_projection(
            kind=kind, principal_id=principal_id, run_id=run_id, fields=fields
        )
        effect_worst = dict(projection)
        effect_worst.update({"route": "portal", "verified": True})
        worst_answer: dict[str, object] = {
            "ok": True,
            "verified": True,
            "route": "portal",
            "window_id": window_id,
            "app_id": app_id,
            "indicator_observed": True,
            "indicator_first_observed_ms": 999999,
            "indicator_observed_before_return": True,
            "indicator_announced_before_dispatch": True,
            "effect": effect_worst,
        }
        if not self._effect_emitter.frame_fits(worst_answer, request_id):
            raise DesktopError(
                "effect_build_failed",
                f"effect projection for {kind} does not fit the response frame",
            )
        return projection

    def _finalize_effect(
        self,
        projection: dict[str, object] | None,
        *,
        fields: dict[str, object],
    ) -> dict[str, object] | None:
        if projection is None or self._effect_emitter is None:
            return None
        return self._effect_emitter.finalize(projection, fields=fields)

    def _reobserve(
        self,
        token: CancelToken,
        principal_id: str | None,
        run_id: str | None,
        *,
        app_id: str | None,
        window_id: int,
        check: typing.Callable[[dict[str, object]], bool],
        require_scoped_tree: bool = True,
    ) -> tuple[bool, bool, dict[str, object] | None]:
        """Post-action re-observation (§4.9): poll the target app's
        state until ``check`` holds, the budget (90 s, bounded by the
        request token) ends, or the focused window changes.

        Returns (confirmed, window_changed, last_state). A window
        change is a safety event (the run stops); an unconfirmed effect
        with the window unchanged is UNVERIFIED, never success.

        A fresh state whose tree is not scoped to the requested window
        never confirms anything (require_scoped_tree, DOT [FINDING]
        2026-12-03 19:18): its nodes may belong to another window, so
        target disappearance (or any node-based change) in it proves
        nothing about the requested window. Such a poll returns
        UNVERIFIED at once — scope mismatch is a property of the
        window/backend pairing, not a transient read failure, so
        polling to the budget would hold the run's transaction lock
        for up to 90 s for an outcome already determined. Callers
        whose check consults no nodes (activate_window: the check is
        trivially True, window focus only) pass
        require_scoped_tree=False.
        """
        budget = min(REOBSERVE_BUDGET_S, token.remaining_s)
        deadline = time.monotonic() + budget
        last_state: dict[str, object] | None = None
        while True:
            if time.monotonic() >= deadline:
                # The re-observation budget expired: UNVERIFIED, never
                # a timeout — the input may or may not have landed.
                return False, False, last_state
            try:
                token.check()
            except RequestTimeoutError:
                # The request deadline fired while the budget was still
                # open: an explicit cancel (STOP) — unless the token's
                # own deadline has also passed (remaining_s == 0),
                # which is the budget expiring, not a cancel.
                if token.remaining_s <= 0:
                    return False, False, last_state
                raise
            try:
                state = self._read_app_state(
                    token, principal_id, run_id, app_id=app_id, window_id=window_id
                )
            except Exception:  # noqa: BLE001 - a transient read failure retries until the budget ends
                state = None
            if state is not None:
                last_state = state
                window = state.get("window")
                if not isinstance(window, WindowInfo):
                    return False, True, state
                if window.window_id != window_id or not window.focused:
                    return False, True, state
                if require_scoped_tree and not state.get("tree_scoped"):
                    # DOT [FINDING] 2026-12-03 19:18 (P1 follow-up to
                    # wave 11): an unscoped tree must not confirm
                    # anything — its nodes may belong to another window,
                    # so target disappearance (or any node-based change)
                    # in it proves nothing about the requested window.
                    # Return UNVERIFIED at once (see the docstring):
                    # the window-change check above still fires on
                    # unscoped states — the window field is verified to
                    # be the requested window by _read_app_state
                    # (window_mismatch), so focus loss stays a safety
                    # event even when the tree cannot be trusted.
                    return False, False, state
                if check(state):
                    return True, False, state
            if time.monotonic() >= deadline:
                return False, False, last_state
            time.sleep(min(REOBSERVE_POLL_S, max(0.0, deadline - time.monotonic())))

    def _fail_window_changed(
        self, principal_id: str | None, run_id: str | None, op: str
    ) -> typing.NoReturn:
        """Window change after an action (§4.10 p.5): the run stops and
        no further input is sent for it."""
        self._mark_run_stopped(principal_id, run_id)
        raise DesktopError(
            "unverified",
            f"{op}: the focused window changed after the action; the run is "
            "stopped and no further desktop input will be sent for it",
        )

    # -- control operations --------------------------------------------

    def activate_window(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        _check_params(params, frozenset({"window_id"}))
        if params.get("window_id") is None:
            raise _invalid_params("params.window_id is required")
        window_id = _int_param(params, "window_id", default=0, minimum=1, maximum=MAX_WINDOW_ID)
        window, _state = self._pre_dispatch(
            token,
            principal_id,
            run_id,
            window_id=window_id,
            require_portal=False,
            require_tree_scope=False,
        )
        backend = self._backend_for(principal_id, run_id, for_control=True, token=token)
        baseline = self._check_indicator(backend, token, op="activate_window")
        projection = self._build_effect_projection(
            kind="desktop.window",
            fields={"window_id": window.window_id, "app_id": window.app_id},
            request_id=request_id,
            principal_id=principal_id,
            run_id=run_id,
            window_id=window.window_id,
            app_id=window.app_id,
        )
        # Codex #213 wave 5, P1 4780801570: activate_window runs under
        # the indicator sampler like the other control ops.
        result, indicator_evidence = self._run_with_indicator_sampling(
            backend,
            lambda: backend.activate_window(window_id=window.window_id, token=token),
            token,
            op="activate_window",
            baseline=baseline,
        )
        self._check_result_ok(result, "activate_window")
        confirmed, window_changed, _ = self._reobserve(
            token,
            principal_id,
            run_id,
            app_id=window.app_id,
            window_id=window.window_id,
            check=lambda state: True,
            # No tree-scope cutoff here: this check consults no nodes
            # (window focus only), so an unscoped tree cannot
            # mis-confirm it — DOT [FINDING] 2026-12-03 19:18 scopes
            # the cutoff to node-based confirmations.
            require_scoped_tree=False,
        )
        if window_changed or not confirmed:
            self._fail_window_changed(principal_id, run_id, "activate_window")
        if not indicator_evidence.observed:
            # Unobserved pill: never confirm the call (wave 5
            # minimum), even though re-observation agrees.
            return {
                "ok": True,
                "verified": False,
                "verification": "unverified",
                "route": "none",
                "window_id": window.window_id,
                "app_id": window.app_id,
                **indicator_evidence.to_public(),
            }
        effect = self._finalize_effect(projection, fields={"route": "none", "verified": True})
        answer: dict[str, object] = {
            "ok": True,
            "verified": True,
            "route": "none",
            "window_id": window.window_id,
            "app_id": window.app_id,
            **indicator_evidence.to_public(),
        }
        if effect is not None:
            answer["effect"] = effect
        return answer

    def click(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        """Semantic AT-SPI click on an element of a fresh snapshot."""
        _check_params(params, frozenset({"snapshot_id", "element_index"}))
        snapshot_id = _str_param(params, "snapshot_id")
        if params.get("element_index") is None:
            raise _invalid_params("params.element_index is required")
        element_index = _int_param(params, "element_index", default=0, minimum=0, maximum=100000)
        if snapshot_id is None:
            raise _invalid_params("params.snapshot_id is required")
        _app_id, window_id = self._check_snapshot(snapshot_id)
        window, pre_state = self._pre_dispatch(
            token,
            principal_id,
            run_id,
            window_id=window_id,
            require_portal=False,
            require_tree_scope=True,
        )
        # Codex #213 wave 14 (class 2 sweep, E8): a truncated tree may
        # hide a password node in the dropped tail while the target
        # is visible — refuse before dispatch, as type_text_focused,
        # press_key and click_at already do.
        _require_complete_tree(pre_state, "click")
        target = self._target_node(pre_state, element_index, "click")
        self._check_element_identity(snapshot_id, element_index, target)
        if _is_password_node(target):
            raise DesktopError(
                "password_field",
                f"element {element_index} is a password field; interaction with "
                "password fields is a hard deny (test A19)",
            )
        if not _has_click_equivalent_action(target):
            first = target.actions[0] if target.actions else None
            raise DesktopError(
                "no_atspi_action",
                f"element {element_index} (role {target.role!r}) exposes no "
                "click-equivalent AT-SPI action "
                f"(first action: {first!r}); CUL would fall through to a "
                "pointer click at the element's center — refused "
                "pre-dispatch (live A2 2026-12-02)",
            )
        # CUL caches only the LATEST snapshot: _pre_dispatch's fresh
        # get_app_state replaced the caller's snapshot in the cache, so
        # dispatching with the caller's id is rejected ("not the cached
        # snapshot", live A2 2026-12-02). The element index was resolved
        # against the fresh tree by _target_node AND bound to the
        # observed element by _check_element_identity (object_ref), so
        # the fresh snapshot id is the consistent pair — and the effect
        # records it.
        pre_snapshot_id = str(pre_state.get("snapshot_id", "") or "")
        backend = self._backend_for(principal_id, run_id, for_control=True, token=token)
        baseline = self._check_indicator(backend, token, op="click")
        projection = self._build_effect_projection(
            kind="desktop.action",
            fields={
                "window_id": window.window_id,
                "app_id": window.app_id,
                "snapshot_id": pre_snapshot_id,
                "element_index": element_index,
            },
            request_id=request_id,
            principal_id=principal_id,
            run_id=run_id,
            window_id=window.window_id,
            app_id=window.app_id,
        )
        # Codex #213 wave 5, P1 4780801570: semantic click runs under
        # the indicator sampler like the other control ops.
        result, indicator_evidence = self._run_with_indicator_sampling(
            backend,
            lambda: backend.click_element(
                element_index=element_index, snapshot_id=pre_snapshot_id, token=token
            ),
            token,
            op="click",
            baseline=baseline,
        )
        self._check_result_ok(result, "click")
        route = self._assert_route(result, expected=(ROUTE_ATSPI,), op="click")
        pre_signature = self._node_signature(target)
        confirmed, window_changed, _ = self._reobserve(
            token,
            principal_id,
            run_id,
            app_id=window.app_id,
            window_id=window.window_id,
            check=lambda state: self._click_confirmed(
                state,
                target.object_ref,
                pre_signature,
            ),
        )
        if window_changed:
            self._fail_window_changed(principal_id, run_id, "click")
        if not confirmed or not indicator_evidence.observed:
            # Codex #213 wave 5, P1 4780801570: an unobserved pill
            # is never confirmed, even when re-observation agrees.
            return {
                "ok": True,
                "verified": False,
                "verification": "unverified",
                "route": route,
                "window_id": window.window_id,
                "app_id": window.app_id,
                **indicator_evidence.to_public(),
            }
        effect = self._finalize_effect(projection, fields={"route": route, "verified": True})
        answer: dict[str, object] = {
            "ok": True,
            "verified": True,
            "route": route,
            "window_id": window.window_id,
            "app_id": window.app_id,
            **indicator_evidence.to_public(),
        }
        if effect is not None:
            answer["effect"] = effect
        return answer

    def click_at(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        """Coordinate click from a fresh screenshot (visual mode).

        x/y are SCREENSHOT coordinates (pixels of the returned image);
        the service maps them to screen coordinates by DIVIDING by the
        screenshot's scale (schema §4.1: scale is CUL's
        ScreenshotCapture.scale, returned pixels per coordinate pixel)
        and asserts the mapped point is inside the target window's FRESH
        bounds (A18: screenshot pixels -> screen coordinates -> target
        window). A window-cropped screenshot is refused: CUL does not
        report the crop origin, so its pixels have no screen mapping.

        E03-T10 slice C2 (PD-002): with no accessibility tree the
        password status of the point is unverifiable, so the click is
        refused with ``password_status_unverified`` by default. The
        ``allow_unverified_password_status=true`` parameter is a
        caller-supplied assertion of the PD-002 residual risk (the
        point may be a password field), NOT a scoped authorization:
        no trusted grant seam binds it to an approval, principal or
        run, and no production caller sets it. PD-002 (Owner decision,
        PR #213 comment 7490302299) permits screenshot-bound
        visual-only click with authorization preserved; the scoped
        authorization mechanism is not implemented. With a tree the
        password check runs on the point node and the flag is ignored.
        """
        _check_params(
            params,
            frozenset(
                {
                    "window_id",
                    "screenshot_id",
                    "x",
                    "y",
                    "allow_unverified_password_status",
                }
            ),
        )
        if params.get("window_id") is None:
            raise _invalid_params("params.window_id is required")
        window_id = _int_param(params, "window_id", default=0, minimum=1, maximum=MAX_WINDOW_ID)
        screenshot_id = _str_param(params, "screenshot_id")
        if params.get("x") is None or params.get("y") is None:
            raise _invalid_params("params.x and params.y are required")
        x = _int_param(params, "x", default=0, minimum=0, maximum=100000)
        y = _int_param(params, "y", default=0, minimum=0, maximum=100000)
        allow_unverified_password_status = _bool_param(
            params, "allow_unverified_password_status", default=False
        )
        if screenshot_id is None:
            raise _invalid_params("params.screenshot_id is required")
        meta = self._screenshot_meta(screenshot_id)
        if meta.target_window_id is not None and meta.target_window_id != window_id:
            raise DesktopError(
                "stale_screenshot",
                f"screenshot {screenshot_id} belongs to window {meta.target_window_id}, "
                f"not window {window_id} (take a fresh screenshot of the target window)",
            )
        if meta.cropped_to_window:
            # CUL does not report the crop origin (server.rs:1342: "The
            # crop origin is not reported; use relative=true on click ...
            # for window-relative input"). This contract has no
            # relative-click surface (schema §4.1 defines absolute
            # capture coords only), so a cropped frame cannot be mapped:
            # refuse instead of mis-delivering (a maximized window at
            # the screen origin would pass the bounds check with the
            # wrong point). Take a full-screen frame for coordinate
            # clicks (screenshot with full_screen=true).
            raise DesktopError(
                "cropped_screenshot",
                f"screenshot {screenshot_id} is cropped to its window; "
                "coordinate clicks need a full-screen frame "
                "(screenshot with full_screen=true) — crop pixels have no screen origin",
            )
        if not (0 <= x < meta.width and 0 <= y < meta.height):
            raise DesktopError(
                "out_of_bounds",
                f"point ({x},{y}) is outside the screenshot image ({meta.width}x{meta.height})",
            )
        # Coordinate-mapping consistency (§9.3 multi-monitor): the
        # scale must actually relate the image to the coordinate
        # space on BOTH axes. A frame whose scale disagrees with its
        # coordinate dims (partial-monitor capture, stale cache)
        # cannot map a point safely — refuse before dispatch instead
        # of letting the portal fail (or worse, land elsewhere). The
        # tolerance is one image pixel (1/scale coordinate px) plus
        # rounding: pinned CUL floors BOTH image dims when shrinking
        # under its byte cap and derives scale from the width, so a
        # sound full-desktop frame's height can disagree by up to
        # one image pixel (Codex #542 P2: 7680x2160 -> 1410x396 at
        # scale 0.18359375 disagrees by 3.064 coordinate px) — that
        # flooring is not a partial capture.
        scale_tolerance = 1.0 / meta.scale + 1.0
        if (
            abs(meta.width / meta.scale - meta.coordinate_width) > scale_tolerance
            or abs(meta.height / meta.scale - meta.coordinate_height) > scale_tolerance
        ):
            raise DesktopError(
                "stale_screenshot",
                f"screenshot {screenshot_id} scale {meta.scale} does not map "
                f"image {meta.width}x{meta.height} to coordinate space "
                f"{meta.coordinate_width}x{meta.coordinate_height}; "
                "the coordinate mapping is unproven (take a fresh "
                "full-screen screenshot sharing the complete desktop)",
            )
        # Schema §4.1: image -> coordinate maps through CUL's scale.
        # Per-axis ratios (coordinate dim / image dim) instead of a
        # single division by scale: CUL floors the image dims
        # independently under its byte cap, so each axis carries its
        # own sub-pixel flooring and the ratio maps the frame edges
        # exactly (Codex #542 P2). With an unfloored frame both
        # ratios equal 1/scale and this is the plain division.
        screen_x = round(x * meta.coordinate_width / meta.width)
        screen_y = round(y * meta.coordinate_height / meta.height)
        if not (0 <= screen_x < meta.coordinate_width and 0 <= screen_y < meta.coordinate_height):
            raise DesktopError(
                "out_of_bounds",
                f"point ({screen_x},{screen_y}) is outside the screenshot "
                f"coordinate space ({meta.coordinate_width}x{meta.coordinate_height})",
            )
        window, pre_state = self._pre_dispatch(
            token,
            principal_id,
            run_id,
            window_id=window_id,
            require_portal=True,
            require_tree_scope=False,
        )
        # Geometry binding (Codex #213 wave 1, P1 4764730588): the
        # mapped point is only valid for the window geometry the
        # screenshot was taken at. A window that moved or resized but
        # still contains the point would otherwise receive the click
        # on different content. The fresh bounds must EQUAL the
        # captured bounds; a frame without captured bounds is refused.
        # (A layout change that leaves the target window bounds
        # identical cannot mis-map the click: the stored scale and
        # the bounds together pin the mapping.)
        captured_bounds = meta.capture_bounds.get(window.window_id)
        if captured_bounds is None:
            raise DesktopError(
                "stale_screenshot",
                f"screenshot {screenshot_id} has no captured bounds for window "
                f"{window.window_id} (take a fresh screenshot)",
            )
        if window.window_id not in meta.bounds_two_sided:
            # DOT residual PD-005 (Codex #213 wave 5): the captured
            # bounds come from a single measurement — the frame's
            # pixels and the bounds may be from different window
            # positions, so the coordinate-to-pixel binding is
            # unproven. Refuse the click; the screenshot stays
            # viewable, only the click is blocked.
            raise DesktopError(
                "stale_screenshot",
                f"screenshot {screenshot_id} has no two-sided bounds for window "
                f"{window.window_id}: the geometry was measured only once "
                "(take a fresh screenshot)",
            )
        fresh_bounds = _bounds_tuple(window.bounds)
        if fresh_bounds != captured_bounds:
            raise DesktopError(
                "stale_screenshot",
                f"target window moved or resized after the screenshot: "
                f"captured bounds {captured_bounds}, fresh bounds {fresh_bounds} "
                "(take a fresh screenshot)",
            )
        if (
            window.bounds["x"] < 0
            or window.bounds["y"] < 0
            or window.bounds["x"] + window.bounds["width"] > meta.coordinate_width
            or window.bounds["y"] + window.bounds["height"] > meta.coordinate_height
        ):
            # Multi-monitor partial capture (§9.3): the frame's
            # coordinate space does not cover the whole target window
            # (e.g. the portal shared only one of two monitors, or
            # the logical origin is offset from the capture origin).
            # The absolute point cannot be proven to land where the
            # image shows — refuse before dispatch; sharing the
            # complete desktop is the remedy.
            raise DesktopError(
                "stale_screenshot",
                f"target window bounds {window.bounds} are not covered by "
                f"screenshot coordinate space "
                f"{meta.coordinate_width}x{meta.coordinate_height}; the "
                "coordinate mapping is unproven (take a fresh full-screen "
                "screenshot sharing the complete desktop)",
            )
        if meta.target_window_id is None:
            # Full-desktop frame (gate 3): the point must be inside the
            # target window's fresh bounds (the frame shows the whole
            # desktop; the click must still land in the target window).
            if not self._point_in_bounds(screen_x, screen_y, window.bounds):
                raise DesktopError(
                    "out_of_bounds",
                    f"point ({screen_x},{screen_y}) is outside the target window's "
                    f"fresh bounds {window.bounds} (the window moved since the screenshot)",
                )
        elif not self._point_in_bounds(screen_x, screen_y, window.bounds):
            raise DesktopError(
                "out_of_bounds",
                f"point ({screen_x},{screen_y}) is outside the target window's "
                f"fresh bounds {window.bounds} (the window moved since the screenshot)",
            )
        # Codex #213 wave 14, P1 4792460302 (class 4, finding A;
        # DOT DEC-W14-D41-001, strict D4-1): the bounds checks above
        # prove the point is inside the TARGET's fresh bounds, but a
        # static overlay on top of the target is invisible to them —
        # the click would land in the other window. The service has
        # no stacking order, so any other visible same-workspace
        # window covering the point refuses the click (fail-closed).
        # An unreadable window list refuses too: an unverifiable
        # point is not a free point. Checked in BOTH branches (tree
        # and visual-only — the point is dispatched in both).
        overlap_backend = self._backend_for(principal_id, run_id, token=token)
        overlap_windows = _read_capture_windows(overlap_backend, token)
        if not overlap_windows:
            raise DesktopError(
                "overlapping_window",
                f"click_at refused: the window list could not be read, so "
                f"point ({screen_x},{screen_y}) cannot be proven free of an "
                "overlay (take a fresh screenshot)",
            )
        if not any(w.window_id == window.window_id for w in overlap_windows):
            raise DesktopError(
                "overlapping_window",
                f"click_at refused: the target window {window.window_id} is "
                f"absent from the fresh window list, so point "
                f"({screen_x},{screen_y}) cannot be proven free of an overlay",
            )
        _check_point_uncovered(
            overlap_windows,
            x=screen_x,
            y=screen_y,
            target_window_id=window.window_id,
            target_workspace=window.workspace,
        )
        # The node under the point in the PRE tree, observed once and
        # reused for the password check, the caret baseline and the
        # confirmation identity below (one _node_at_point scan).
        pre_point_node = self._node_at_point(pre_state, screen_x, screen_y)
        if pre_state.get("has_tree"):
            # Codex #213 wave 6, P1 4781425030 (sweep): the point-check
            # reads the same possibly-truncated tree as focused input —
            # a password node in the dropped tail is invisible to
            # _node_at_point. Refuse before dispatch; the no-tree
            # case is refused below without the caller assertion
            # (E03-T10 slice C2).
            _require_complete_tree(pre_state, "click_at")
            self._click_at_password_deny(pre_state, window, screen_x, screen_y)
        if not pre_state.get("has_tree") and not allow_unverified_password_status:
            # E03-T10 slice C2 (PD-002): with no tree the password
            # status of the point is unverifiable — the service cannot
            # prove the click does not land in a password field. The
            # old F1/PD-002 boundary let the visual-only click proceed
            # silently; it now refuses with a typed error by default.
            # allow_unverified_password_status=true is a caller
            # assertion of the residual risk, not a scoped
            # authorization — no trusted grant seam exists and no
            # production caller sets it. The flag bypasses ONLY this
            # refusal: elevation is still denied upstream in
            # _pre_dispatch, and allowlist, overlap, geometry binding
            # and indicator checks above/below still apply. No
            # dispatch, no indicator check, no side effect.
            raise DesktopError(
                "password_status_unverified",
                f"point ({screen_x},{screen_y}) has no accessibility tree, so its "
                "password status cannot be verified; visual-only click_at refuses "
                "by default (allow_unverified_password_status=true is a caller "
                "assertion of the PD-002 residual risk, not a scoped authorization)",
            )
        pre_caret = pre_point_node.caret_offset if pre_point_node is not None else None
        pre_focused = _focused_node(pre_state["nodes"])  # type: ignore[arg-type]
        pre_focused_ref = pre_focused.object_ref if pre_focused is not None else None
        # DOT [FINDING] 2026-12-03 15:02/15:29: the confirmation below
        # must compare against the SAME node observed here. _node_at_point
        # picks the deepest node under the point, so the pre-call node
        # may be a PARENT and the post-call node its CHILD — the
        # parent's presence proves nothing about the child's prior
        # focus, and pre_caret is the parent's caret, not the child's.
        # The stable identity is the binding — object_ref and nothing
        # else. The positional index never substitutes for identity:
        # a click_at without a stable identity on both sides stays
        # unverified. This replaces the 14:37 pre_focus_known flag,
        # which any node under the point could set.
        pre_point_ref = pre_point_node.object_ref if pre_point_node is not None else None
        backend = self._backend_for(principal_id, run_id, for_control=True, token=token)
        baseline = self._check_indicator(backend, token, op="click", dwell=False)
        projection = self._build_effect_projection(
            kind="desktop.click",
            fields={
                "window_id": window.window_id,
                "app_id": window.app_id,
                "screenshot_id": screenshot_id,
                "x": x,
                "y": y,
                "scale": meta.scale,
            },
            request_id=request_id,
            principal_id=principal_id,
            run_id=run_id,
            window_id=window.window_id,
            app_id=window.app_id,
        )

        # Codex #213 wave 10, P2 4786068901: the frame TTL is
        # re-checked immediately before dispatch, inside the sampled
        # call — the first check ran before _pre_dispatch + indicator
        # quiescence (up to 10 s), and a parallel screenshot() can
        # evict the frame from the registry mid-call. A stale or
        # evicted frame refuses here, before any input is sent.
        def _dispatch_click_at() -> dict[str, object]:
            self._screenshot_meta(screenshot_id)
            return backend.click_at(x=screen_x, y=screen_y, window_id=window.window_id, token=token)

        result, indicator_evidence = self._run_with_indicator_sampling(
            backend,
            _dispatch_click_at,
            token,
            op="click",
            baseline=baseline,
        )
        self._check_result_ok(result, "click_at")
        route = self._assert_route(result, expected=(ROUTE_PORTAL,), op="click_at")
        if not pre_state.get("has_tree"):
            # Visual-only (no tree): the daemon cannot confirm a click's
            # effect from pixels. The click was delivered via the portal
            # (route asserted), a fresh post-click screenshot is taken
            # for the caller to compare, and the result is honestly
            # UNVERIFIED with no effect. A14's success confirmation is
            # the owner's live observation (caret/move on screen).
            # Codex #213 wave 4, P2 4780436813: the click was already
            # sent (route asserted above), so a failed post-click
            # screenshot must not turn the delivered click into an
            # error — that journaled a real click as no_effect. The
            # answer stays unverified, with no post screenshot. A
            # request cancel (STOP) still propagates.
            # Two-sided bounds around the post-click capture (DOT
            # residual PD-005): the pre-dispatch bounds are from
            # BEFORE the click, so they cannot bind this frame — the
            # window may have moved during the click. Read the bounds
            # on both sides of the capture instead; only a window
            # whose bounds agree on both sides is clickable on this
            # frame. Best-effort (the whole post-click screenshot
            # is): a failed read leaves that side empty. DOT [FINDING]
            # P1 post-click, 2026-12-04 01:59 (D4-1): an empty side
            # no longer leaves the frame viewable — the frame is
            # DISCARDED unless the shared criterion in
            # _windowed_frame_refusal confirms it on both sides (a
            # view-only frame with foreign pixels is not published).
            post_pre_windows = _read_capture_windows(backend, token)
            try:
                post = backend.screenshot(
                    window_id=window.window_id, full_screen=False, token=token
                )
            except RequestTimeoutError:
                raise
            except Exception:  # noqa: BLE001 - post-click evidence is best-effort (see above)
                post = None
            post_post_windows = _read_capture_windows(backend, token) if post is not None else []
            post_pre_bounds = _windows_to_bounds_map(post_pre_windows)
            post_post_bounds = _windows_to_bounds_map(post_post_windows)
            post_data = post.get("data") if post is not None else None
            post_meta = None
            if post is not None and isinstance(post_data, (bytes, bytearray)) and post_data:
                # Codex #213 wave 14, P1 4792460302 (class 4, finding A;
                # DOT DEC-W14-D41-001): the post-click frame is a
                # windowed capture, and a static overlap leaves foreign
                # pixels in it. The audit's E4 (view-only + unclickable)
                # was NOT approved — a view-only frame with foreign
                # pixels is not published. The click was already sent
                # (route asserted above), so the frame is DISCARDED
                # and the answer stays honestly unverified — the effect
                # is never rewritten to no_effect.
                # DOT [FINDING] P1 post-click, 2026-12-04 01:59 (D4-1):
                # this branch used a weaker check than screenshot() —
                # a target absent from the first sample meant
                # overlapped=False, an unreadable second sample meant
                # no refusal, and both sides were checked against the
                # first sample's geometry. The frame is now stored only
                # when the SHARED criterion in _windowed_frame_refusal
                # confirms it on both sides (lists readable, target
                # present on both sides, bounds agreeing, no overlap
                # on either side, each side against its own geometry);
                # otherwise it is discarded, as above.
                post_refusal = _windowed_frame_refusal(
                    post_pre_windows,
                    post_post_windows,
                    target_window_id=window.window_id,
                    context="post-click frame",
                )
                if post_refusal is None:
                    # DOT [OBLIGATION] 2026-12-04 21:12, point 2 (wave 18
                    # P2 4804371028): the post-click store is best-effort
                    # evidence like the capture above (wave 4, P2
                    # 4780436813) — the click was already sent (route
                    # asserted), so a save failure (ENOSPC, EACCES, ...)
                    # must not turn the delivered click into an error:
                    # the typed screenshot_failed surfacing from here
                    # would be journaled as no_effect for a real click.
                    # The frame is not published, the answer stays
                    # unverified, and the click outcome stays
                    # UNCONFIRMED. A request cancel (STOP) still
                    # propagates.
                    try:
                        post_meta = self._store_screenshot(
                            post,
                            data=bytes(post_data),
                            target_window_id=window.window_id,
                            capture_bounds=post_pre_bounds or post_post_bounds,
                            bounds_two_sided=frozenset(
                                wid
                                for wid in post_pre_bounds.keys() & post_post_bounds.keys()
                                if post_pre_bounds[wid] == post_post_bounds[wid]
                            ),
                        )
                    except RequestTimeoutError:
                        raise
                    except Exception:  # noqa: BLE001 - post-click evidence is best-effort (see above)
                        post_meta = None
            return {
                "ok": True,
                "verified": False,
                "verification": "unverified",
                "route": route,
                "window_id": window.window_id,
                "app_id": window.app_id,
                **indicator_evidence.to_public(),
                "post_screenshot": post_meta.to_public() if post_meta is not None else None,
            }
        confirmed, window_changed, _ = self._reobserve(
            token,
            principal_id,
            run_id,
            app_id=window.app_id,
            window_id=window.window_id,
            check=lambda state: self._click_at_confirmed(
                state,
                screen_x,
                screen_y,
                pre_caret,
                pre_focused_ref,
                pre_point_ref=pre_point_ref,
            ),
        )
        if window_changed:
            self._fail_window_changed(principal_id, run_id, "click_at")
        if not confirmed or not indicator_evidence.observed:
            return {
                "ok": True,
                "verified": False,
                "verification": "unverified",
                "route": route,
                "window_id": window.window_id,
                "app_id": window.app_id,
                **indicator_evidence.to_public(),
            }
        effect = self._finalize_effect(projection, fields={"route": route, "verified": True})
        answer: dict[str, object] = {
            "ok": True,
            "verified": True,
            "route": route,
            "window_id": window.window_id,
            "app_id": window.app_id,
            **indicator_evidence.to_public(),
        }
        if effect is not None:
            answer["effect"] = effect
        return answer

    def set_text(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        """Semantic AT-SPI set (whole text of an editable element)."""
        _check_params(params, frozenset({"snapshot_id", "element_index", "text"}))
        snapshot_id = _str_param(params, "snapshot_id")
        if params.get("element_index") is None:
            raise _invalid_params("params.element_index is required")
        element_index = _int_param(params, "element_index", default=0, minimum=0, maximum=100000)
        text = _str_param(params, "text")
        if snapshot_id is None:
            raise _invalid_params("params.snapshot_id is required")
        if text is None:
            raise _invalid_params("params.text is required")
        _app_id, window_id = self._check_snapshot(snapshot_id)
        window, pre_state = self._pre_dispatch(
            token,
            principal_id,
            run_id,
            window_id=window_id,
            require_portal=False,
            require_tree_scope=True,
        )
        # Codex #213 wave 14 (class 2 sweep, E8): same truncated-tail
        # hole as click() — a password node in the dropped tail is
        # invisible while the target is visible; refuse before dispatch.
        _require_complete_tree(pre_state, "set_text")
        target = self._target_node(pre_state, element_index, "set_text")
        self._check_element_identity(snapshot_id, element_index, target)
        # DOT [FINDING] 2026-12-03 19:51 (P1): the postcondition binds
        # to the ORIGINAL node by object_ref — the element index floats
        # between snapshots, so a different node at the index must never
        # confirm the effect. The ref is known here: _target_node
        # resolved the fresh node and _check_element_identity bound it
        # to the observed element. When the backend reported no ref
        # (None) there is no binding — _text_matches then stays
        # unconfirmed, never an index guess (CUL always provides a ref).
        # Dispatch itself still uses element_index + the fresh snapshot
        # id — the index is the dispatch address inside one snapshot,
        # only the postcondition binding changes.
        target_ref = target.object_ref
        if _is_password_node(target):
            raise DesktopError(
                "password_field",
                f"element {element_index} is a password field; setting text in a "
                "password field is a hard deny (test A19)",
            )
        if not _is_editable_node(target):
            raise _invalid_params(f"element {element_index} (role {target.role!r}) is not editable")
        # CUL caches only the LATEST snapshot: _pre_dispatch's fresh
        # get_app_state replaced the caller's snapshot in the cache, so
        # dispatching with the caller's id is rejected ("not the cached
        # snapshot", live A2 2026-12-02). The element index was resolved
        # against the fresh tree by _target_node AND bound to the
        # observed element by _check_element_identity (object_ref), so
        # the fresh snapshot id is the consistent pair — and the effect
        # records it.
        pre_snapshot_id = str(pre_state.get("snapshot_id", "") or "")
        backend = self._backend_for(principal_id, run_id, for_control=True, token=token)
        baseline = self._check_indicator(backend, token, op="set_text")
        projection = self._build_effect_projection(
            kind="desktop.type",
            fields={
                "window_id": window.window_id,
                "app_id": window.app_id,
                "snapshot_id": pre_snapshot_id,
                "element_index": element_index,
            },
            request_id=request_id,
            principal_id=principal_id,
            run_id=run_id,
            window_id=window.window_id,
            app_id=window.app_id,
        )
        # Codex #213 wave 5, P1 4780801570: set_text runs under the
        # indicator sampler like the other control ops.
        result, indicator_evidence = self._run_with_indicator_sampling(
            backend,
            lambda: backend.set_value(
                element_index=element_index, snapshot_id=pre_snapshot_id, text=text, token=token
            ),
            token,
            op="set_text",
            baseline=baseline,
        )
        self._check_result_ok(result, "set_text")
        route = self._assert_route(result, expected=(ROUTE_ATSPI,), op="set_text")
        cul_verified = result.get("verified")
        confirmed, window_changed, post_state = self._reobserve(
            token,
            principal_id,
            run_id,
            app_id=window.app_id,
            window_id=window.window_id,
            check=lambda state: self._text_matches(state, target_ref, text),
        )
        if window_changed:
            self._fail_window_changed(principal_id, run_id, "set_text")
        if not confirmed or cul_verified is not True or not indicator_evidence.observed:
            # Codex #213 wave 5, P1 4780801570: an unobserved pill
            # is never confirmed, even when re-observation agrees.
            return {
                "ok": True,
                "verified": False,
                "verification": "unverified",
                "route": route,
                "window_id": window.window_id,
                "app_id": window.app_id,
                **indicator_evidence.to_public(),
            }
        effect = self._finalize_effect(projection, fields={"route": route, "verified": True})
        answer: dict[str, object] = {
            "ok": True,
            "verified": True,
            "route": route,
            "window_id": window.window_id,
            "app_id": window.app_id,
            **indicator_evidence.to_public(),
        }
        if effect is not None:
            answer["effect"] = effect
        return answer

    def type_text_focused(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        """Portal (or AT-SPI fallback, F6) text input into the focused
        element. Requires a tree (visual-only text input is forbidden)."""
        _check_params(params, frozenset({"window_id", "text"}))
        window_id = (
            _int_param(params, "window_id", default=0, minimum=0, maximum=MAX_WINDOW_ID) or None
        )
        text = _str_param(params, "text")
        if text is None or not text:
            raise _invalid_params("params.text is required and must be non-empty")
        window, pre_state = self._pre_dispatch(
            token,
            principal_id,
            run_id,
            window_id=window_id,
            require_portal=True,
            require_tree_scope=True,
        )
        if not pre_state.get("has_tree"):
            # Gate 6 / §4.10 p.1: text input without a tree is forbidden.
            raise DesktopError(
                "type_text_requires_tree",
                "type_text_focused requires an accessibility tree (visual-only "
                "text input is forbidden); use click_at + observe, or a window with a tree",
            )
        _require_complete_tree(pre_state, "type_text_focused")
        focused = _require_unique_focused_node(pre_state["nodes"], "type_text_focused")  # type: ignore[arg-type]
        if _is_password_node(focused):
            raise DesktopError(
                "password_field",
                "the focused element is a password field; typing into a "
                "password field is a hard deny (test A19)",
            )
        if not _is_editable_node(focused):
            raise _invalid_params(f"the focused element (role {focused.role!r}) is not editable")
        pre_text = focused.text
        pre_caret = focused.caret_offset
        # Codex #213 wave 11, P1 4787993793 + DOT [FINDING]
        # 2026-12-03 19:18 (P1 follow-up): the confirmation below must
        # compare against THIS node — _typed_text_confirmed used to
        # check only the CURRENT focused node, so a focus move to
        # another editable node already holding the expected text
        # confirmed ignored input. Bind the pre-call identity by
        # object_ref ONLY: the positional index never substitutes for
        # identity (an index between snapshots does not certify the
        # same node — the same proof defect already removed from
        # click_at, DOT 15:29), so a ref-less post-tree can never
        # confirm type_text: without a stable ref match the result
        # stays UNVERIFIED, never no_effect.
        pre_focused_ref = focused.object_ref
        backend = self._backend_for(principal_id, run_id, for_control=True, token=token)
        baseline = self._check_indicator(backend, token, op="type_text")
        projection = self._build_effect_projection(
            kind="desktop.type",
            fields={"window_id": window.window_id, "app_id": window.app_id},
            request_id=request_id,
            principal_id=principal_id,
            run_id=run_id,
            window_id=window.window_id,
            app_id=window.app_id,
        )
        result, indicator_evidence = self._run_with_indicator_sampling(
            backend,
            lambda: backend.type_text_focused(text=text, window_id=window.window_id, token=token),
            token,
            op="type_text",
            baseline=baseline,
        )
        self._check_result_ok(result, "type_text_focused")
        # F6: CUL's AT-SPI fallback inside the portal branch is an
        # accepted route for type_text (recorded as route=atspi).
        route = self._assert_route(
            result, expected=(ROUTE_PORTAL, ROUTE_ATSPI), op="type_text_focused"
        )
        expected_text = self._expected_typed_text(pre_text, pre_caret, text)
        confirmed, window_changed, _ = self._reobserve(
            token,
            principal_id,
            run_id,
            app_id=window.app_id,
            window_id=window.window_id,
            check=lambda state: self._typed_text_confirmed(state, expected_text, pre_focused_ref),
        )
        if window_changed:
            self._fail_window_changed(principal_id, run_id, "type_text_focused")
        if not confirmed or not indicator_evidence.observed:
            return {
                "ok": True,
                "verified": False,
                "verification": "unverified",
                "route": route,
                "window_id": window.window_id,
                "app_id": window.app_id,
                **indicator_evidence.to_public(),
            }
        effect = self._finalize_effect(projection, fields={"route": route, "verified": True})
        answer: dict[str, object] = {
            "ok": True,
            "verified": True,
            "route": route,
            "window_id": window.window_id,
            "app_id": window.app_id,
            **indicator_evidence.to_public(),
        }
        if effect is not None:
            answer["effect"] = effect
        return answer

    def press_key(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object]:
        """Portal-chord key press from the Q-KEYS allowlist (gate 6).

        Visual-only (no tree): refused — press_key is not a backdoor
        for typing (no character keys exist in the allowlist, and a key
        sent into an unseen password field or elevation dialog would be
        invisible input). With a tree, the focused element's password
        state is checked first."""
        _check_params(params, frozenset({"window_id", "key"}))
        window_id = (
            _int_param(params, "window_id", default=0, minimum=0, maximum=MAX_WINDOW_ID) or None
        )
        key = _str_param(params, "key")
        if key is None or not key:
            raise _invalid_params("params.key is required")
        if key not in KEY_ALLOWLIST:
            raise DesktopError(
                "key_not_allowed",
                f"key {key!r} is not in the Q-KEYS allowlist "
                f"({sorted(KEY_ALLOWLIST)}); no modifiers, no system shortcuts, no character keys",
            )
        window, pre_state = self._pre_dispatch(
            token,
            principal_id,
            run_id,
            window_id=window_id,
            require_portal=True,
            require_tree_scope=True,
        )
        if not pre_state.get("has_tree"):
            raise DesktopError(
                "press_key_requires_tree",
                "press_key requires an accessibility tree (visual-only "
                "press_key is forbidden: it must not become a backdoor for "
                "typing into a password field or an elevation dialog)",
            )
        _require_complete_tree(pre_state, "press_key")
        focused = _require_unique_focused_node(pre_state["nodes"], "press_key")  # type: ignore[arg-type]
        if _is_password_node(focused):
            raise DesktopError(
                "password_field",
                "the focused element is a password field; sending keys into a "
                "password field is a hard deny (test A19)",
            )
        pre_signature = self._node_signature(focused)
        # Codex #213 wave 13, P2 4791390053: Delete's only observable
        # effect is the text change, and the signature above cannot see
        # it (names/text are excluded on purpose). Capture the pre-text
        # for the ref-bound text postcondition in _key_confirmed (both
        # fields, mirroring _text_matches): it is held in memory for
        # the comparison only and never reaches the effect journal —
        # the projection below records window/app/key only.
        pre_text = focused.text if focused.text is not None else focused.value
        backend = self._backend_for(principal_id, run_id, for_control=True, token=token)
        baseline = self._check_indicator(backend, token, op="press_key")
        projection = self._build_effect_projection(
            kind="desktop.key",
            fields={"window_id": window.window_id, "app_id": window.app_id, "key": key},
            request_id=request_id,
            principal_id=principal_id,
            run_id=run_id,
            window_id=window.window_id,
            app_id=window.app_id,
        )
        result, indicator_evidence = self._run_with_indicator_sampling(
            backend,
            lambda: backend.press_key(key=key, window_id=window.window_id, token=token),
            token,
            op="press_key",
            baseline=baseline,
        )
        self._check_result_ok(result, "press_key")
        route = self._assert_route(result, expected=(ROUTE_PORTAL,), op="press_key")
        confirmed, window_changed, _ = self._reobserve(
            token,
            principal_id,
            run_id,
            app_id=window.app_id,
            window_id=window.window_id,
            check=lambda state: self._key_confirmed(
                state,
                focused.object_ref,
                pre_signature,
                key=key,
                pre_text=pre_text,
            ),
        )
        if window_changed:
            self._fail_window_changed(principal_id, run_id, "press_key")
        if not confirmed or not indicator_evidence.observed:
            # Honest UNVERIFIED: a navigation/edit key on an unchanged
            # tree (e.g. arrows on an empty box, K1) has no observable
            # effect to confirm — never claim success.
            return {
                "ok": True,
                "verified": False,
                "verification": "unverified",
                "route": route,
                "window_id": window.window_id,
                "app_id": window.app_id,
                **indicator_evidence.to_public(),
            }
        effect = self._finalize_effect(projection, fields={"route": route, "verified": True})
        answer: dict[str, object] = {
            "ok": True,
            "verified": True,
            "route": route,
            "window_id": window.window_id,
            "app_id": window.app_id,
            **indicator_evidence.to_public(),
        }
        if effect is not None:
            answer["effect"] = effect
        return answer

    # -- re-observation checks -----------------------------------------

    @staticmethod
    def _target_node(state: dict[str, object], element_index: int, op: str) -> TreeNode:
        nodes = state["nodes"]
        assert isinstance(nodes, list)
        for node in nodes:
            if node.index == element_index:
                assert isinstance(node, TreeNode)
                return node
        raise DesktopError(
            "stale_snapshot",
            f"{op}: element {element_index} is not in the fresh tree "
            "(observe the app again and use the fresh snapshot id)",
        )

    @staticmethod
    def _node_signature(node: TreeNode) -> tuple[object, ...]:
        """Stable identity of ONE node for confirmation: role, bounds,
        states and caret — everything EXCEPT text about this element
        that a control action can observably change. The volatile
        ``node.index`` is deliberately excluded: indices float between
        snapshots (live A2 2026-12-02: 17 vs 9 tab panels), so an index
        change alone proves nothing about the target (Codex #213 wave 7,
        P1 4782114092). Names/text are excluded on purpose (they can
        carry sensitive content) — so a text change is invisible to
        this signature: Delete's only observable effect in an editable
        field is a text change, and press_key confirms it through a
        separate in-memory text postcondition bound to the same
        object_ref (Codex #213 wave 13, P2 4791390053), never through
        this signature and never in the effect journal."""
        bounds = node.bounds
        return (
            node.role,
            tuple(sorted(bounds.items())) if bounds else None,
            tuple(node.states),
            node.caret_offset,
        )

    @staticmethod
    def _target_in_fresh_tree(nodes: list[TreeNode], target_ref: str | None) -> TreeNode | None:
        """Find the pre-call target in a fresh tree, by stable identity.

        ``object_ref`` is stable across snapshots for the same element
        (live A2 2026-12-02: 85/85 refs common, 0 index-changed); the
        positional index never substitutes for identity — an index
        between snapshots does not certify the same node (DOT [FINDING]
        2026-12-03 19:51, P1 follow-up: the same proof defect already
        removed from click_at (DOT 15:29), _typed_text_confirmed (DOT
        19:18) and _text_matches (this commit)).

        Returns the node carrying ``target_ref``, or None when no node
        carries it. None proves NOTHING about disappearance: the target
        may sit in a branch the walk silently dropped (DOT [FINDING]
        2026-12-03 20:41, P1 — see _click_confirmed). The wave-7 rule
        (P1 4782114092) survives only in the negative sense: a node at
        the old index whose ref names a DIFFERENT element is never the
        target — but that no longer proves the target is gone, so it
        yields no confirmation either. The caller treats None as
        UNKNOWN (return False, keep polling).

        Ref-exhaustiveness (DOT [FINDING] 2026-12-03 20:21, scoped by
        DOT [FINDING] 2026-12-03 20:41): every node in a tree the
        pinned CUL returns carries a non-empty ``object_ref`` — so the
        ref scan above is exhaustive over the identities the walk
        ISSUED. That guarantee is pinned CUL v0.7.62 (tag a3c5543):
        the only production node constructor is ``read_node``
        (atspi_tree.rs), which sets ``object_ref`` from the opened
        AT-SPI object (``object_ref_id`` = bus name + object path,
        never empty); null refs fail to open (``as_accessible_proxy``
        returns Err on Null, atspi-proxies 0.13.0) and are skipped,
        never emitted; both encodings serialize ``object_ref``
        unconditionally (``AccessibilityNode``, ``CompactNode``); the
        tree code is identical between the tag and the clone HEAD, and
        the service enforces the pin at spawn (SHA-256 +
        ``serverInfo.version`` check, cul_mcp.py). It makes a matched
        ref a real node (the presence-based checks still rely on it),
        but it does NOT prove walk completeness — a read error can
        silently drop a whole branch (atspi_tree.rs:441-501) and the
        adapter's ``truncated`` flag describes collected nodes only
        (cul_mcp.py:1404-1417) — so absence by ref scan never proves
        disappearance. The guarantee is pin-scoped: re-verify it on
        any CUL re-pin.

        A None ref is a programming error here, not "not found": with
        no identity anchor neither presence nor absence can be
        established, so the callers must treat it as UNKNOWN (return
        False, keep polling) and never call this helper with it.
        """
        if target_ref is None:
            raise ValueError(
                "target_ref is required: a None ref cannot prove the "
                "target present or gone — callers must treat it as "
                "unknown, never as disappearance"
            )
        for node in nodes:
            if node.object_ref == target_ref:
                return node
        return None

    @staticmethod
    def _click_confirmed(
        state: dict[str, object],
        target_ref: str | None,
        pre_signature: tuple[object, ...],
    ) -> bool:
        """A semantic click is confirmed only by a concrete change to
        the TARGET element itself: its own signature changed (role,
        bounds, states, caret — e.g. it became focused, or the caret
        moved). A change to any OTHER node — or a mere re-indexing of
        the tree — proves nothing about this click (Codex #213 wave 7,
        P1 4782114092: the old global fingerprint confirmed a click on
        any tree change, including an unrelated node's update). Focus
        that was already there before the call proves nothing (Codex
        #213 wave 1, P2 4764730594). Absence NEVER confirms (DOT
        [FINDING] 2026-12-03 20:41, P1): a target missing from the
        fresh tree may sit in a branch the CUL walk silently dropped —
        there is no positive proof of walk completeness (a read error
        drops a branch without truncated=true, atspi_tree.rs:441-501;
        the adapter's truncated flag describes collected nodes only,
        cul_mcp.py:1404-1417) — so a disappeared target (menu item
        consumed, dialog closed) stays UNVERIFIED; only a matched ref
        with a changed signature confirms. The wave-7
        different-ref-at-index rule no longer yields confirmation
        either, for the same reason. Unknown identity confirms nothing
        either (DOT [FINDING] 2026-12-03 19:51, P1 follow-up): with no
        object_ref anchor the target can be neither found nor proven
        gone — the check stays unconfirmed."""
        if target_ref is None:
            # DOT [FINDING] 2026-12-03 19:51 (P1 follow-up): unknown
            # identity is not proven disappearance. With no identity
            # anchor the index can certify neither presence (a changed
            # signature at the index may belong to another node) nor
            # absence (the target may have been re-indexed, not
            # consumed) — so the check stays unconfirmed and the
            # re-observation keeps polling to the budget (UNVERIFIED),
            # exactly like the truncated-tree absence branch below.
            # Polling, not an immediate return: the check protocol is
            # bool-only and the outcome is the same (unverified); the
            # path is unreachable with CUL, which always provides refs.
            return False
        nodes = state["nodes"]
        assert isinstance(nodes, list)
        target = HostDesktopService._target_in_fresh_tree(nodes, target_ref)
        if target is None:
            # DOT [FINDING] 2026-12-03 20:41 (P1): absence NEVER
            # confirms — not even on a complete tree. The wave-9 rule
            # (Codex #213 wave 9, P1 4784432253: absence proves the
            # click only in a COMPLETE tree) is withdrawn: truncated
            # describes collected nodes only, and a read error can
            # silently drop a whole branch from the CUL walk
            # (atspi_tree.rs:441-501), so the target may sit in a
            # dropped branch instead of being consumed. Unverified:
            # the re-observation keeps polling to the budget — the
            # absence may be a transient walk drop, and a later
            # re-observation may include the target again, letting
            # signature comparison confirm. (The 20:21 pinned-CUL
            # guarantee still stands, but scoped to issued nodes — see
            # _target_in_fresh_tree; it cannot prove disappearance.)
            return False
        return HostDesktopService._node_signature(target) != pre_signature

    @staticmethod
    def _click_at_password_deny(
        state: dict[str, object], window: WindowInfo, screen_x: int, screen_y: int
    ) -> None:
        """Password hard deny for a coordinate point, pre-dispatch.

        §9.3 repeat live 2026-12-19: the deepest-node check alone
        missed the password field — the tree's node bounds all sat at
        the window origin (Gtk/Wayland AT-SPI extents are not reliable
        screen geometry for every node), so point->node was ambiguous,
        the click dispatched, and only CUL's portal coordinate mapping
        refused it (input not sent, but NOT a password deny). Rules,
        fail-closed class-wide:
        - ANY password node whose bounds contain the point denies,
          not only the deepest/smallest node under it;
        - a password node whose geometry cannot reliably EXCLUDE the
          point denies too: bounds missing/degenerate, bounds covering
          the whole window, a tree whose content bounds share a single
          origin (degenerate extents — including the single-content-
          node tree, where the password node is the only bounded
          content and there is no cross-check that its bounds are
          screen geometry at all), or password bounds sitting exactly
          at the window origin (indistinguishable from the degenerate
          extents-at-origin live shape even when other content nodes
          have varied origins — varied neighbours prove their own
          geometry, not the password node's);
        - a password node present but no node at all under the point
          is password_status_unverified, never a dispatch.
        A password node with sound bounds that exclude the point, in
        a tree with varied content geometry, does not block clicks
        elsewhere in the window. Semantic click/set_text and focused
        type/press deny by element identity and are unaffected.
        """
        nodes = state["nodes"]
        assert isinstance(nodes, list)
        password_nodes = [node for node in nodes if _is_password_node(node)]
        if not password_nodes:
            return
        for node in password_nodes:
            if node.bounds is not None and HostDesktopService._point_in_bounds(
                screen_x, screen_y, node.bounds
            ):
                raise DesktopError(
                    "password_field",
                    f"point ({screen_x},{screen_y}) is inside a password field; "
                    "interaction with password fields is a hard deny (test A19)",
                )
        content_bounds = [
            node.bounds
            for node in nodes
            if node.bounds is not None and node.role not in CHROME_ROLES
        ]
        # A single shared origin is degenerate regardless of count:
        # with one bounded content node (the password node itself)
        # there is no varied geometry to cross-check its bounds
        # against, so no point can be proven outside it. Allow only
        # when at least two content bounds with varied origins exist
        # (and the password bounds are not at the window origin).
        degenerate_origins = len({(bounds["x"], bounds["y"]) for bounds in content_bounds}) == 1
        window_tuple = _bounds_tuple(window.bounds)
        window_origin = (window.bounds["x"], window.bounds["y"])
        for node in password_nodes:
            bounds = node.bounds
            if (
                bounds is None
                or bounds["width"] <= 0
                or bounds["height"] <= 0
                or _bounds_tuple(bounds) == window_tuple
                or (bounds["x"], bounds["y"]) == window_origin
                or degenerate_origins
            ):
                raise DesktopError(
                    "password_field",
                    f"point ({screen_x},{screen_y}) may be inside a password "
                    "field: the tree bounds geometry is ambiguous (password "
                    "node bounds do not reliably exclude the point), so "
                    "click_at refuses before dispatch (hard deny, test A19)",
                )
        if HostDesktopService._node_at_point(state, screen_x, screen_y) is None:
            raise DesktopError(
                "password_status_unverified",
                f"point ({screen_x},{screen_y}) has no node under it while the "
                "window tree contains a password field; its password status "
                "cannot be verified, refusing before dispatch",
            )

    @staticmethod
    def _node_at_point(state: dict[str, object], screen_x: int, screen_y: int) -> TreeNode | None:
        nodes = state["nodes"]
        assert isinstance(nodes, list)
        best: TreeNode | None = None
        for node in nodes:
            bounds = node.bounds
            if bounds is None:
                continue
            if (
                bounds["x"] <= screen_x < bounds["x"] + bounds["width"]
                and bounds["y"] <= screen_y < bounds["y"] + bounds["height"]
            ):
                # Deepest (smallest) node wins: the most specific element.
                if best is None or (
                    bounds["width"] * bounds["height"]
                    < (best.bounds or {"width": 1 << 30, "height": 1 << 30})["width"]
                    * (best.bounds or {"width": 1 << 30, "height": 1 << 30})["height"]
                ):
                    best = node
        return best

    @staticmethod
    def _click_at_confirmed(
        state: dict[str, object],
        screen_x: int,
        screen_y: int,
        pre_caret: int | None,
        pre_focused_ref: str | None,
        *,
        pre_point_ref: str | None,
    ) -> bool:
        """A coordinate click is confirmed when the element under the
        point BECAME focused (a different element is focused now than
        before the call — judged by object_ref, not the positional
        index, which floats between snapshots: Codex #213 wave 9,
        P1 4784432260), or (for text elements) the caret moved. A node
        that was already focused before the call proves nothing (Codex
        #213 wave 1, P2 4764730594).

        ``pre_point_ref`` identifies the node the pre-dispatch read
        observed under the point (None when no node was observed
        there). Both the "nothing focused" branch and the caret branch
        compare against THIS node only: a different node under the same
        coordinates proves nothing about it (DOT [FINDING] 2026-12-03
        15:02). Identity is the object_ref and nothing else (DOT
        [FINDING] 2026-12-03 15:29): the positional index floats
        between snapshots (live A2: 17 vs 9 tab panels), so it never
        proves a focus change, a caret change, or that two nodes at
        the same coordinates are the same element. A click_at without
        a stable identity on both sides stays unverified; never infer
        from the coordinate or the index alone."""
        node = HostDesktopService._node_at_point(state, screen_x, screen_y)
        if node is None:
            return False
        # DOT [FINDING] 2026-12-03 15:02/15:29: the post-call node is
        # the pre-call point node only when the stable identity
        # matches — object_ref equality and nothing else. A parent
        # pre-call and its child post-call have different refs, so the
        # parent's presence proves nothing about the child's prior
        # focus; and when either side reports no ref, comparability
        # is not established at all — the positional index never
        # substitutes for identity, so the effect stays unverified.
        same_point_node = (
            pre_point_ref is not None
            and node.object_ref is not None
            and node.object_ref == pre_point_ref
        )
        if "focused" in node.states:
            # Codex #213 wave 9, P1 4784432260: compare stable identity,
            # not the positional index — indexes float between snapshots
            # (live A2: 17 vs 9 tab panels), so an ignored click over
            # the already-focused element confirmed after any
            # re-indexing. Both refs present: the ref decides. Nothing
            # focused pre-call (no pre-focused ref): the focused node
            # under the point became focused — but only when it is the
            # SAME node the pre-dispatch read observed there (DOT
            # [FINDING] 2026-12-03 15:02): _node_at_point picks the
            # deepest node, so the pre-call node may be a PARENT and
            # this one its CHILD, and the parent's presence proves
            # nothing about the child's prior focus. Without an
            # established identity (same_point_node above), keep
            # polling instead of confirming from the same coordinate
            # alone. DOT [FINDING] 2026-12-03 15:29: there is no index
            # fallback — an index difference proves no focus change,
            # so a ref-less click_at stays unverified.
            if pre_focused_ref is not None and node.object_ref is not None:
                if node.object_ref != pre_focused_ref:
                    return True
            elif pre_focused_ref is None:
                if same_point_node:
                    return True
        # DOT [FINDING] 2026-12-03 15:02/15:29: the caret comparison is
        # only meaningful for the SAME node — pre_caret is the caret of
        # the pre-call point node, and same_point_node is ref-only now.
        # Offsets of a different node (parent pre-call, child
        # post-call) prove no change, and a ref-less node cannot
        # establish sameness at all.
        if same_point_node and node.caret_offset is not None and pre_caret is not None:
            return node.caret_offset != pre_caret
        return False

    @staticmethod
    def _text_matches(state: dict[str, object], target_ref: str | None, expected: str) -> bool:
        """Set_text postcondition, bound to the ORIGINAL node by object_ref.

        DOT [FINDING] 2026-12-03 19:51 (P1): the text of a different
        node sitting at the pre-call index does not confirm the effect
        on the original node — the index floats between snapshots. With
        no stable ref (a backend that reports none — CUL always
        provides one) there is no binding and the check stays
        unconfirmed, never an index guess; the caller then returns
        UNVERIFIED, never no_effect (the input was sent).
        """
        if target_ref is None:
            return False
        nodes = state["nodes"]
        assert isinstance(nodes, list)
        for node in nodes:
            if isinstance(node, TreeNode) and node.object_ref == target_ref:
                return node.text == expected or node.value == expected
        return False

    @staticmethod
    def _expected_typed_text(pre_text: str | None, pre_caret: int | None, typed: str) -> str | None:
        """Expected text after typing at the caret (exact when the
        caret is known; None when the exact text cannot be computed —
        and then the confirmation is UNVERIFIED, never a substring
        guess: Codex #213 wave 2, P2 4764781994)."""
        if pre_text is None:
            return None
        if pre_caret is None:
            return None
        caret = max(0, min(pre_caret, len(pre_text)))
        return pre_text[:caret] + typed + pre_text[caret:]

    @staticmethod
    def _typed_text_confirmed(
        state: dict[str, object],
        expected_text: str | None,
        focused_ref: str | None,
    ) -> bool:
        """Exact-match confirmation only, bound to the PRE-call focused
        node. With no caret baseline the exact expected text cannot be
        computed, and a substring check would confirm input that was
        ignored ("ell" is already in "hello" — Codex #213 wave 2,
        P2 4764781994). Nothing observable = UNVERIFIED, never a
        substring guess. And the observed text must be the ORIGINAL
        node's: if focus moved after dispatch to another editable node
        already holding the expected text, the ignored input would
        otherwise confirm from that node's text (Codex #213 wave 11,
        P1 4787993793) — so the target is resolved by object_ref ONLY
        (DOT [FINDING] 2026-12-03 19:18, P1 follow-up): the positional
        index never substitutes for identity — an index between
        snapshots does not certify the same node, the same proof defect
        already removed from click_at (DOT 15:29). Without a stable ref
        match the result stays UNVERIFIED, never no_effect (the input
        was sent; the caller returns before _finalize_effect).
        There is no "disappearance confirms" rule anywhere: a gone
        target is simply unconfirmed (DOT [FINDING] 2026-12-03 20:41
        withdrew it from _click_confirmed/_key_confirmed too — absence
        never proves the effect, the target may sit in a
        silently-dropped walk branch)."""
        if focused_ref is None:
            return False
        nodes = state["nodes"]
        assert isinstance(nodes, list)
        for node in nodes:
            if isinstance(node, TreeNode) and node.object_ref == focused_ref:
                text = node.text if node.text is not None else node.value
                if text is None:
                    return False
                if expected_text is not None:
                    return text == expected_text
                return False
        return False

    @staticmethod
    def _key_confirmed(
        state: dict[str, object],
        focused_ref: str | None,
        pre_signature: tuple[object, ...],
        *,
        key: str | None = None,
        pre_text: str | None = None,
    ) -> bool:
        """A key press is confirmed only by a concrete change to the
        pre-call FOCUSED element. Per-key expectations (Codex #213 wave 7,
        P1 4782114092): Tab moves focus off it; arrows move its caret;
        Enter/Escape close its dialog (the element disappears —
        UNVERIFIED, absence never confirms) or change its states; a key
        with no observable effect on it (arrows on an empty box) is
        UNVERIFIED, never success. Absence NEVER confirms (DOT
        [FINDING] 2026-12-03 20:41, P1): a focused element missing
        from the fresh tree may sit in a branch the CUL walk silently
        dropped — there is no positive proof of walk completeness — so
        a dialog closed by Enter/Escape stays UNVERIFIED; only a
        matched ref with a changed signature (or focus moving off it)
        confirms. The wave-9 complete-tree disappearance rule (Codex
        #213 wave 9, P1 4784432253) is withdrawn for the same reason.
        A change to any OTHER node — or a mere re-indexing — proves
        nothing (the old global fingerprint confirmed on any tree
        change). Unknown identity confirms nothing either (DOT
        [FINDING] 2026-12-03 19:51, P1 follow-up): with no object_ref
        anchor the focused element can be neither found nor proven
        gone — the check stays unconfirmed. Delete is the one exception
        to the signature path (Codex #213 wave 13, P2 4791390053): its
        only observable effect in an editable field is the text change,
        which the signature cannot see (names/text are excluded from it
        on purpose) — so for Delete only, a ref-bound text change on
        the same editable node also confirms. Every other allowlisted
        key has a signature-visible effect (Backspace/Enter/arrows move
        the caret, Tab moves focus, Escape closes a dialog), so they
        never reach the text check. The pre-text is compared in memory
        only; no field contents reach the effect journal."""
        if focused_ref is None:
            # DOT [FINDING] 2026-12-03 19:51 (P1 follow-up): same
            # unknown-identity rule as _click_confirmed — no anchor,
            # no confirmation and no proven disappearance; the
            # re-observation keeps polling to the budget (UNVERIFIED).
            # Polling, not an immediate return: see _click_confirmed.
            return False
        nodes = state["nodes"]
        assert isinstance(nodes, list)
        target = HostDesktopService._target_in_fresh_tree(nodes, focused_ref)
        if target is None:
            # DOT [FINDING] 2026-12-03 20:41 (P1): same absence rule
            # as _click_confirmed — absence NEVER confirms, not even
            # on a complete tree (the wave-9 rule is withdrawn: no
            # positive proof of walk completeness). Unverified: the
            # re-observation keeps polling to the budget.
            return False
        if "focused" not in target.states:
            return True
        if HostDesktopService._node_signature(target) != pre_signature:
            return True
        # Codex #213 wave 13, P2 4791390053: Delete's only observable
        # effect in an editable field is the text change — the
        # signature above cannot see it (names/text are excluded from
        # it on purpose, they can carry sensitive content). Confirm on
        # a ref-bound text change, Delete only, on the SAME editable
        # node the key was sent to: the target was resolved by
        # object_ref above, so a change on any other node cannot
        # confirm. Without a pre-text baseline (the node reported
        # neither text nor value) there is nothing to compare against,
        # and a Delete that changed nothing (end-of-text) stays
        # unverified. The comparison is in memory only — no field
        # contents reach the effect journal.
        if key == "Delete" and pre_text is not None and _is_editable_node(target):
            post_text = target.text if target.text is not None else target.value
            if post_text is not None and post_text != pre_text:
                return True
        return False

    @staticmethod
    def _point_in_bounds(x: int, y: int, bounds: dict[str, int]) -> bool:
        return (
            bounds["x"] <= x < bounds["x"] + bounds["width"]
            and bounds["y"] <= y < bounds["y"] + bounds["height"]
        )


def _is_editable_role(role: str) -> bool:
    """AT-SPI roles that accept text input (set_value / type_text)."""
    return role in {
        "text",
        "text box",
        "entry",
        "document",
        "paragraph",
        "editable text",
        "text field",
        "combo box",
        "spin button",
        "terminal",
    }


def _is_editable_node(node: TreeNode) -> bool:
    """A node accepts text input: its role is editable, or AT-SPI marks
    it "editable" (the live Text Editor node is role "text box" with
    the editable state — the role set alone missed it, probe
    2026-12-02). The password check runs before this in both call
    sites, so a password node never reaches here."""
    return _is_editable_role(node.role) or "editable" in node.states


def _build_desktop_subprocess_env(config: DesktopConfig, *, for_read: bool) -> dict[str, str]:
    """Clean env for the CUL subprocess (schema §4.3, ADR-A12).

    Allowlisted inheritance only (never the full daemon env) + the
    portal pins; forbidden vars are removed even if the daemon's env
    somehow contains them. ``for_read=True`` is the OBSERVE spawn path
    (Codex #213 wave 6, P2 4781425017): AT-SPI reads need neither the
    input path nor the portal, so the Wayland refusal below does not
    apply — verified live 2026-12-03 that the pinned CUL server
    spawns, reports a healthy doctor, and returns AT-SPI trees with
    XDG_SESSION_TYPE unset and even without WAYLAND_DISPLAY (the
    session bus is all the reads need). ``for_read=False`` is the
    CONTROL spawn path: the daemon's own ``XDG_SESSION_TYPE`` must be
    ``wayland`` — a daemon run from SSH (tty) cannot prove a portal
    route, so spawning refuses (fail-closed) instead of lying to CUL
    about the session type. The two builders differ ONLY in that
    refusal: in a Wayland session they produce identical envs, so a
    read-spawned backend serving a later control fetch (same run, same
    session) is not a weaker spawn — and control fetches additionally
    refuse a non-Wayland session in _backend_for before returning any
    backend."""
    if not for_read and os.environ.get("XDG_SESSION_TYPE") != "wayland":
        raise DesktopError(
            "desktop_unavailable",
            "desktop.control is unavailable: the daemon is not in a "
            f"Wayland session (XDG_SESSION_TYPE={os.environ.get('XDG_SESSION_TYPE')!r}); "
            "run the daemon as a service to offer desktop control",
        )
    env: dict[str, str] = {}
    for name in CUL_ENV_INHERIT:
        value = os.environ.get(name)
        if value:
            env[name] = value
    env.update(CUL_ENV_PINS)
    for name in CUL_ENV_FORBIDDEN:
        env.pop(name, None)
    return env


def desktop_subprocess_env(config: DesktopConfig) -> dict[str, str]:
    """Control spawn env: refuses a non-Wayland session (fail-closed).

    See _build_desktop_subprocess_env. Read spawns use
    desktop_subprocess_env_for_read instead."""
    return _build_desktop_subprocess_env(config, for_read=False)


def desktop_subprocess_env_for_read(config: DesktopConfig) -> dict[str, str]:
    """Observe spawn env: same pins/inheritance as the control env,
    minus the Wayland refusal (Codex #213 wave 6, P2 4781425017).

    AT-SPI reads need neither the input path nor the portal. This env
    must NEVER spawn a backend that serves control: control fetches
    refuse a non-Wayland session in _backend_for, and the control
    spawn path stays gated."""
    return _build_desktop_subprocess_env(config, for_read=True)


def build_desktop_service(
    registry: RootsRegistry,
    *,
    effect_emitter: EffectEmitter | None = None,
    backend_factory: typing.Callable[[], DesktopBackend] | None = None,
    broker_client: BrokerClient | None = None,
) -> HostDesktopService | None:
    """Build the desktop service from the registry's raw ``desktop``
    section; None when the section is absent (no desktop capabilities).

    Fail-closed: a malformed section, a missing binary, or a SHA-256
    mismatch raises BridgeConfigError and the daemon refuses to start."""
    config = DesktopConfig.from_raw(registry.desktop_raw, home=registry.home, registry=registry)
    if config is None:
        return None
    _check_binary(config)
    # Codex #213 wave 10, P2 4786068872: same mount check as
    # from_raw, re-run here so a mount appearing between config load
    # and the first mkdir is still refused at startup.
    try:
        _check_screenshots_dir_mounts(config.screenshots_dir, home=config.home)
    except (PermissionError, ValueError) as exc:
        raise BridgeConfigError(
            "host bridge config desktop.screenshots_dir fails the "
            f"mount-aware mutation policy: {exc}"
        ) from exc
    # Codex #213 wave 3, P2 4765426218: 0700 — mkdir's mode is masked
    # by umask (022 would leave 0755).
    config.screenshots_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(config.screenshots_dir, 0o700)
    if broker_client is not None:
        # Split boundary (§9.2): import the CUL backend NOW, before
        # worker confinement restrict. The grant matrix has no code
        # tree, so the lazy factory import after restrict would be
        # denied by Landlock and desktop would silently never spawn.
        from host_bridge import cul_mcp as _cul_mcp  # noqa: F401
    return HostDesktopService(
        config,
        backend_factory=backend_factory,
        effect_emitter=effect_emitter,
        broker_client=broker_client,
    )


__all__ = [
    "CUL_ENV_FORBIDDEN",
    "CUL_ENV_INHERIT",
    "CUL_ENV_PINS",
    "CUL_PINNED_SHA256",
    "CUL_PINNED_VERSION",
    "DESKTOP_CLIENT_NAME",
    "KEY_ALLOWLIST",
    "MAX_OBSERVE_DEPTH",
    "MAX_OBSERVE_NODES",
    "MAX_TREE_BYTES",
    "PASSWORD_ROLE",
    "ROUTE_ATSPI",
    "ROUTE_PORTAL",
    "ROUTE_UINPUT",
    "ROUTE_UNKNOWN",
    "ROUTE_WTYPE",
    "ROUTE_XDOTOOL",
    "DESKTOP_POLICY_CONTROL",
    "DESKTOP_POLICY_OBSERVE",
    "DesktopBackend",
    "DesktopConfig",
    "DesktopError",
    "HostDesktopService",
    "ScreenshotMeta",
    "TreeNode",
    "WindowInfo",
    "build_desktop_service",
    "desktop_policy_class",
    "desktop_subprocess_env",
    "desktop_subprocess_env_for_read",
]
