"""CUL MCP client: ``DesktopBackend`` over the pinned computer-use-linux binary (E03-T10).

One instance owns one fresh CUL subprocess (``<binary> mcp`` on stdio,
NDJSON JSON-RPC 2.0) for one run. The daemon spawns a fresh backend per
run (portal session cache dies with the process); this class never
reuses a process across runs and never retries a failed call — a
retried control call could double-deliver input.

Pinned facts (CUL v0.7.62, verified 2026-12-02 against the tag source
``/tmp/cul-src`` HEAD ``a3c5543`` and a live probe of the pinned binary,
SHA-256 ``daeb115f36deb6099c7bc4a4fe913f8454d541c40e5d3506571dadf8ecf87d2d``):

- Spawn: argv ``[binary, "mcp"]`` (no ``--listen``, no token vars).
  Env from ``desktop_subprocess_env`` (raises ``desktop_unavailable``
  when the daemon is not in a Wayland session). ``start_new_session``
  (own process group) + ``PDEATHSIG`` via a ``python3 -c`` trampoline
  that sets it with ``ctypes`` and then execs the binary with
  ``os.execv`` — never ``preexec_fn`` from the multithreaded daemon
  (same discipline as ``host_bridge.spawn_helper``). The binary is
  re-verified at EVERY spawn, not only at service build: spawn opens
  the binary, hashes it over that fd against ``config.sha256``, and
  the trampoline execs the SAME fd with ``fexecve`` — a binary
  replaced at the path after the daemon started (or between the check
  and the exec) is never executed. Handshake: ``initialize``
  (``protocolVersion`` ``2025-03-26``, ``clientInfo`` name =
  ``config.client_name``, version = pinned ``0.7.62``), then
  ``notifications/initialized``. The server's ``serverInfo.version``
  must equal the pin, or spawn fails closed.
- Tool mapping (all 20 tools verified from the live ``tools/list``;
  only the ones used here are listed):

  ==================  ================================================
  backend method      MCP tool (arguments pinned from tools/list)
  ==================  ================================================
  ``doctor``          ``doctor`` (no arguments)
  ``list_windows``    ``list_windows`` (no arguments)
  ``focused_window``  ``focused_window`` (no arguments)
  ``get_app_state``   ``get_app_state`` (``app_id``/``pid``/``window_id``,
                      ``max_nodes=1000``, ``max_depth=32``,
                      ``max_tree_bytes=32000``, ``include_screenshot``)
  ``activate_window`` ``activate_window`` (``window_id``)
  ``click_element``   ``click`` (``element_index``, ``snapshot_id``)
  ``set_value``       ``set_value`` (``element_index``, ``snapshot_id``,
                      ``value``)
  ``type_text_focused`` ``type_text`` (``text``, ``window_id``,
                      ``delivery="focus"``)
  ``press_key``       ``press_key`` (``key``, ``window_id``,
                      ``delivery="focus"``)
  ``click_at``        ``click`` (``x``, ``y``, ``window_id``,
                      ``coordinate_space="capture"``)
  ``screenshot``      ``screenshot`` (``window_id``, ``full_screen``)
  ==================  ================================================

  Windows and activation go through MCP tools — no D-Bus call is
  needed for them (the tools exist). Only the indicator has no MCP
  tool: ``get_indicator_state`` calls the GNOME Shell extension over
  D-Bus (``gdbus``; service/object/interface
  ``dev.avifenesh.ComputerUseLinux.WindowControl``,
  object path ``/dev/avifenesh/ComputerUseLinux/WindowControl``).

- ``click_at`` coordinates: the ``ClickCoordinateSpace`` enum
  (``server.rs:5876``) has exactly two values, ``capture`` (default)
  and ``atspi`` — there is NO ``"screen"`` value. ``"capture"`` IS the
  coordinate space: raw screenshot capture pixels, i.e. the
  ``coordinate_width``/``coordinate_height`` space, which is the
  screen-pixel space the service passes in. So this backend passes
  ``coordinate_space="capture"`` explicitly.
- Route normalization uses the shared ``desktop._route_from_message``
  (portal / xdotool / uinput exact pinned strings, case-insensitive
  ``at-spi``/``atspi`` and ``wtype`` substring markers, else
  ``unknown``). Route is message text only: ``PointerRoute`` is
  internal-only and never serialized (``server.rs:353``).
- Tool results arrive as MCP ``CallToolResult``: ``content`` blocks
  (a JSON text block duplicating the output, plus an image block for
  screenshots) and ``structuredContent`` holding the output struct —
  EXCEPT the ``screenshot`` tool, which returns NO ``structuredContent``:
  its metadata is a JSON caption in the text block and the bytes are
  the image block. There is no ``data_url`` anywhere on the MCP
  surface (``ScreenshotCapture.data_url`` is internal-only); image
  bytes come from the image content block, base64-decoded.
- ``get_app_state`` nodes arrive in CUL's compact encoding
  (``atspi_tree.rs`` ``AccessibilityNode``): ``text`` is an OBJECT
  ``{character_count, caret_offset?, content?}`` — the caret lives at
  ``node.text.caret_offset`` — and ``value`` is an OBJECT, never a
  string. ``desktop._node_from_raw`` consumes a FLAT shape
  (``text: str``, top-level ``caret_offset``), so this backend flattens
  each node first (``text.content`` -> ``text``, ``text.caret_offset``
  -> ``caret_offset``, ``value.text`` -> ``value``) and then normalizes
  with ``_node_from_raw``/``_window_from_raw``: ``get_app_state``
  returns ``WindowInfo``/``TreeNode`` objects, exactly as the Protocol
  says (the service also accepts raw dicts as a fallback, but the
  normalized form is the contract).
- Tree ``depth`` is RECOMPUTED from ``parent_index`` over the returned
  nodes (see ``_recompute_depths``): CUL compacts the snapshot but
  keeps full-tree depths, which would put all real content past the
  service's ``MAX_OBSERVE_DEPTH=8``.
- ``node_count`` is the number of nodes in the returned ``nodes`` list
  (matching the service's fake backend), and ``truncated`` is set when
  CUL's own flags say so OR when the snapshot's raw count exceeds the
  returned nodes (compaction dropped nodes) — the returned tree is
  then not the whole tree, and the consumer must know.
- Screenshot ``scale`` is CUL's ``ScreenshotCapture.scale`` verbatim
  (returned pixels per coordinate pixel, schema §4.1): the service maps
  image -> coordinate pixels by DIVIDING by it (``screen = round(x /
  meta.scale)``; live: full-desktop 2560x1440 -> 1920x1080 at scale
  0.75, window crop at 1.0). Widths keep their CUL meanings (``width``
  = returned image, ``coordinate_width`` = coordinate space). A missing
  scale is passed through as None so the service's U8 check (a
  screenshot without scale is an error, never a silent 1.0) fires.
- ``doctor`` returns the raw ``DoctorReport`` plus a synthesized
  ``readiness["ready"]``: the real report has NO ``ready`` field, so
  the backend derives it as "no blockers AND all of
  ``can_register_mcp_tools`` / ``can_build_accessibility_tree`` /
  ``can_query_windows`` / ``can_focus_apps`` / ``can_focus_windows`` /
  ``can_send_development_input`` are true". ``can_capture_screenshots``
  is deliberately NOT required: doctor never screenshots, it stays
  ``false`` ("unverified") by design.
- On cancel/timeout the whole CUL process tree is killed (SIGTERM,
  then SIGKILL after ``CUL_STOP_WAIT_S``) and ``RequestTimeoutError``
  is raised — a timed-out control call must never deliver input late.
"""

from __future__ import annotations

import ast
import base64
import binascii
import hashlib
import json
import os
import queue
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Final, cast

from host_bridge.broker import SPILL_NAME_RE, BrokerCapability
from host_bridge.broker_client import (
    BrokerClient,
    BrokerOutcomeUnknown,
    BrokerRemoteError,
    BrokerRequestTimeout,
    BrokerUnavailable,
)
from host_bridge.desktop import (
    CUL_PINNED_VERSION,
    CUL_STOP_WAIT_S,
    INDICATOR_HELPER_BINARY_NAME,
    MAX_TREE_BYTES,
    PASSWORD_ROLE,
    DesktopBackend,
    DesktopConfig,
    DesktopError,
    TreeNode,
    WindowInfo,
    _is_editable_node,
    _is_portal_coordinate_unmapped,
    _is_portal_denied,
    _node_from_raw,
    _route_from_message,
    _window_from_raw,
    desktop_subprocess_env,
    desktop_subprocess_env_for_read,
    send_indicator_announce,
)
from host_bridge.fs import CancelToken
from host_bridge.protocol import RequestTimeoutError

# JSON-RPC protocol version offered at initialize (accepted live by
# the pinned binary, 2026-12-02).
_MCP_PROTOCOL_VERSION: Final[str] = "2025-03-26"
# Spawn handshake budget (local, no portal dialog can block it).
_SPAWN_TIMEOUT_S: Final[float] = 30.0
# Bound for the group-settle wait in _kill_tree (DOT [FINDING] P1
# 2026-12-07 21:21): a SIGKILLed child takes a moment to exit, and
# the kill's confirmation must not report a just-killed group as
# alive. A group still alive after this bound is unconfirmed.
_KILL_GROUP_SETTLE_S: Final[float] = 1.0
# Codex #213 wave 14, P2 4792460314 (class 3, finding B): how long the
# main thread waits for a writer thread killed by _kill_tree to exit
# after its pipe broke (EPIPE). Best-effort — the writer is a daemon
# thread, so a thread that somehow survives this long never blocks a
# request; it just leaks one thread on a path that already stopped
# the backend.
_WRITE_KILL_JOIN_S: Final[float] = 5.0
# Backstop for a tool call with no request deadline (the daemon always
# passes a token; a portal dialog can legitimately wait on the owner,
# so this is generous on purpose).
_DEFAULT_TOOL_TIMEOUT_S: Final[float] = 300.0
# D-Bus indicator query budget.
_DBUS_TIMEOUT_S: Final[float] = 10.0
_ATSPI_ROLE_TIMEOUT_S: Final[float] = 5.0
# Image payload bounds (Codex #213 wave 8, P2 4783631597): a CUL
# screenshot was decoded whole from base64 and written to disk with
# no size check — one anomalously large capture could exhaust memory
# (and 32 unbounded files, disk). Measured worst case for a real 4K
# capture (2026-12-03): a noise 4K RGB PNG is ~25 MB on disk
# (~33.2M base64 chars); 4K RGBA pixels are 33,177,600 bytes. The
# caps sit ~2x above that, so no legitimate capture is refused.
# CUL is pinned local code, so this is defense-in-depth, not a
# remote-exploit fix — the bounds are generous on purpose.
_MAX_IMAGE_BYTES: Final[int] = 64 * 1024 * 1024
_MAX_IMAGE_BASE64_CHARS: Final[int] = 96 * 1024 * 1024
# Backstop for one MCP reply line (the reader thread's queue holds
# whole lines): a legitimate line is an image block (<= the base64
# cap above) + JSON + a bounded tree (MAX_TREE_BYTES), so 128 MiB
# leaves headroom and still bounds the queue.
_MAX_REPLY_LINE_CHARS: Final[int] = 128 * 1024 * 1024
# Total budget for the stdout reply queue (DOT [FINDING] 2026-12-03
# 13:27 on 5a6f22c): the per-line cap alone does not bound the queue -
# many small lines from a misbehaving CUL grow it without limit when
# the caller stops draining. Two max-size lines' worth: one full-size
# reply plus headroom for notifications; a runaway stream trips the
# same fail-closed refusal as an overlong line.
_MAX_QUEUE_BYTES: Final[int] = 2 * _MAX_REPLY_LINE_CHARS
_ATSPI_PASSWORD_ROLE: Final[int] = 40
# Atspi.Role.PASSWORD_TEXT == 40 (gi.repository.Atspi, verified live on
# host ki 2026-12-02). NOT Atk's 39: Atk.Role.PASSWORD_TEXT == 39 — the
# two enums differ by one, so a value taken from Atk would mislabel
# every text field. The AT-SPI role ENUM is the ground truth (CUL's
# own control paths check the enum: atspi_tree.rs:1098/1580); the
# tree's role NAME usually agrees (GTK4's Gtk.PasswordEntry already
# reports "password text"), but a toolkit may hide the password-ness
# in the name while the enum says PASSWORD_TEXT — so the backend
# rewrites the role of an editable node to "password text" when the
# enum says so (see _enrich_password_roles). Note: Gtk.Entry with
# visibility=False is NOT a password field — its enum is TEXT (61),
# it only hides characters visually (verified live 2026-12-02).
_ATSPI_BUS_SERVICE: Final[str] = "org.a11y.Bus"
_ATSPI_BUS_OBJECT_PATH: Final[str] = "/org/a11y/bus"
_ATSPI_ACCESSIBLE_INTERFACE: Final[str] = "org.a11y.atspi.Accessible"
# Last stderr lines kept for failure diagnostics.
_STDERR_TAIL_CHARS: Final[int] = 8192
# One stderr line is never kept longer than this (same class as the
# stdout overlong-line defect, DOT [FINDING] 2026-12-03 13:27): the
# tail is trimmed to _STDERR_TAIL_CHARS in total, but a single
# unbounded line would sit in memory as one tail entry.
_STDERR_LINE_CHARS: Final[int] = 64 * 1024

# get_app_state request caps (task pins; max_tree_bytes is the shared
# constant from desktop.py).
_GET_APP_STATE_MAX_NODES: Final[int] = 1000
_GET_APP_STATE_MAX_DEPTH: Final[int] = 32
# Full-tree fetch bounds for a truncated get_app_state (live 2026-12-02:
# the editor tree compacts to 119 nodes, 97 inline, the textbox in the
# tail). A spill file is tens of KB; anything over 1 MiB is refused.
_SPILL_MAX_BYTES: Final[int] = 1_048_576


def _read_pinned_spill(
    trees_dir: str,
    rel_parts: tuple[str, ...],
    *,
    expected_identity: tuple[int, int] | None = None,
    read_bytes: bool = True,
) -> tuple[bytes, tuple[int, int]] | None:
    """Open a spill file pinned to the trees directory fd (DOT P2).

    The check binds to the OPENED object, never to a path re-resolved
    at read time: the trees directory is opened once, every component
    below it is opened relative to that fd with O_NOFOLLOW (a swapped
    symlink component or final symlink is refused, not followed),
    the final object must be a regular file within _SPILL_MAX_BYTES
    by fstat, its (st_dev, st_ino) identity must match
    ``expected_identity`` when the broker recorded one at announce
    time, and the bytes actually read are capped at the same bound
    (a file growing past it mid-read is refused). Any failure is
    None — the caller degrades to honest truncated/paging.
    """
    if not rel_parts or any(part in ("", ".", "..") for part in rel_parts):
        return None
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fds: list[int] = []
    try:
        fd = os.open(trees_dir, dir_flags)
        fds.append(fd)
        for part in rel_parts[:-1]:
            fd = os.open(part, dir_flags, dir_fd=fd)
            fds.append(fd)
        file_fd = os.open(
            rel_parts[-1],
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
            dir_fd=fd,
        )
        fds.append(file_fd)
        info = os.fstat(file_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _SPILL_MAX_BYTES:
            return None
        identity = (info.st_dev, info.st_ino)
        if expected_identity is not None and identity != expected_identity:
            return None
        if not read_bytes:
            return b"", identity
        chunks: list[bytes] = []
        remaining = _SPILL_MAX_BYTES + 1
        while remaining > 0:
            chunk = os.read(file_fd, min(remaining, 65_536))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > _SPILL_MAX_BYTES:
            return None
        return data, identity
    except OSError:
        return None
    finally:
        for fd in reversed(fds):
            try:
                os.close(fd)
            except OSError:
                pass


# get_tree_page paging bounds (a misbehaving backend must not loop us).
_TREE_PAGE_MAX_PAGES: Final[int] = 20
_TREE_PAGE_MAX_NODES: Final[int] = 10000

# Doctor readiness flags that define "ready" (see module docstring).
# can_capture_screenshots is excluded by design (doctor never
# screenshots; it reports "unverified", which is not a blocker).
_DOCTOR_READY_FLAGS: Final[tuple[str, ...]] = (
    "can_register_mcp_tools",
    "can_build_accessibility_tree",
    "can_query_windows",
    "can_focus_apps",
    "can_focus_windows",
    "can_send_development_input",
)

# GNOME Shell extension D-Bus endpoint (extension.js: service name,
# object path, interface are all the same string).
_DBUS_SERVICE: Final[str] = "dev.avifenesh.ComputerUseLinux.WindowControl"
_DBUS_OBJECT_PATH: Final[str] = "/dev/avifenesh/ComputerUseLinux/WindowControl"

# PDEATHSIG trampoline: runs as ``python3 -c <src> <binary> mcp [<fd>]``.
# Sets PDEATHSIG (SIGTERM if the daemon dies) in the trampoline, which
# survives the exec into CUL, and refuses to exec if the parent is
# already gone (reparented to init). Never preexec_fn: the daemon is
# multithreaded and preexec_fn is documented-unsafe there.
# With a third argument (an fd opened + SHA-256-verified by spawn, see
# ``_open_verified_binary``) the binary is exec'd from THAT fd with
# ``fexecve`` — the hash and the exec name one file object, so a
# binary replaced at the path after verification is never executed
# (verified live: a rename-over replacement still runs the old inode).
# Without the fd argument it execs the path as before (kept for the
# direct-invocation unit test; spawn always passes the fd).
_TRAMPOLINE_SRC: Final[str] = (
    "import ctypes, os, signal, sys\n"
    "libc = ctypes.CDLL(None, use_errno=True)\n"
    "if libc.prctl(1, signal.SIGTERM) != 0:\n"
    "    raise OSError('prctl PR_SET_PDEATHSIG failed')\n"
    "if os.getppid() == 1:\n"
    "    sys.exit(1)\n"
    "if len(sys.argv) > 3:\n"
    "    fd = int(sys.argv[3])\n"
    "    argv = (ctypes.c_char_p * 3)(sys.argv[1].encode(), sys.argv[2].encode(), None)\n"
    "    env = [f'{k}={v}'.encode() for k, v in os.environ.items()]\n"
    "    envp = (ctypes.c_char_p * (len(env) + 1))(*env, None)\n"
    "    fexecve = getattr(libc, 'fexecve', None)\n"
    "    if fexecve is None:\n"
    "        raise OSError('fexecve is not available on this libc')\n"
    "    _ptr = ctypes.POINTER(ctypes.c_char_p)\n"
    "    fexecve.argtypes = [ctypes.c_int, _ptr, _ptr]\n"
    "    fexecve.restype = ctypes.c_int\n"
    "    if fexecve(fd, argv, envp) != 0:\n"
    "        raise OSError(ctypes.get_errno(), 'fexecve failed')\n"
    "    sys.exit(1)\n"
    "os.execv(sys.argv[1], sys.argv[1:])\n"
)


def _flatten_node(raw: dict[str, object]) -> dict[str, object]:
    """Flatten one CUL compact node into the shape ``_node_from_raw`` consumes.

    CUL's ``AccessibilityNode`` (``atspi_tree.rs``) nests the text as an
    object (``text: {character_count, caret_offset?, content?}``) and
    the value as an object (``value: {current, minimum, maximum,
    minimum_increment, text?}``). The flat shape carries the text
    content as a string, the caret as a top-level int, and the value's
    display text as a string. ``actions`` is KEPT (list of names; the
    compact form carries plain strings, the full form objects with a
    ``name`` field): the service needs the FIRST action — CUL invokes
    the primary AT-SPI action only when it is click/press/toggle
    (``server.rs:10482``/``:10496``) and otherwise falls through to a
    pointer click at the element's center (live A2 2026-12-02). The
    other unknown/extra CUL fields (``description``, ``child_count``,
    ``supports_editable_text``) are dropped: the service has no field
    for them.
    """
    text_raw = raw.get("text")
    text: str | None = None
    caret: int | None = None
    if isinstance(text_raw, dict):
        content = text_raw.get("content")
        if isinstance(content, str):
            text = content
        caret_raw = text_raw.get("caret_offset")
        if isinstance(caret_raw, int) and not isinstance(caret_raw, bool):
            caret = caret_raw
    elif isinstance(text_raw, str):
        text = text_raw
    value_raw = raw.get("value")
    value: str | None = None
    if isinstance(value_raw, dict):
        value_text = value_raw.get("text")
        if isinstance(value_text, str):
            value = value_text
    elif isinstance(value_raw, (str, int, float)) and not isinstance(value_raw, bool):
        value = str(value_raw)
    actions_raw = raw.get("actions")
    actions: list[str] = []
    if isinstance(actions_raw, list):
        for item in actions_raw:
            if isinstance(item, str) and item:
                actions.append(item)
            elif isinstance(item, dict):
                name = item.get("name")
                if isinstance(name, str) and name:
                    actions.append(name)
    return {
        "index": raw.get("index", 0),
        "role": raw.get("role", ""),
        "name": raw.get("name"),
        "states": raw.get("states", []),
        "bounds": raw.get("bounds"),
        "value": value,
        "text": text,
        "caret_offset": caret,
        "object_ref": raw.get("object_ref"),
        "parent_index": raw.get("parent_index"),
        "depth": raw.get("depth", 0),
        "actions": actions,
    }


def _node_index(node: dict[str, object]) -> int:
    """Sort key: the node's int index, else 0 (unindexed nodes sort first)."""
    index = node.get("index")
    return index if isinstance(index, int) and not isinstance(index, bool) else 0


def _merge_nodes_by_index(
    base: list[dict[str, object]], extra: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Union of two flat node lists by ``index`` (first wins), sorted.

    The spill file holds the whole compacted tree (indices 0..N) and a
    get_tree_page tail holds the nodes past the inline head; both use
    the same element_index values, so merging by index is exact.
    Nodes without an int index are kept as-is (never deduped away).
    """
    seen: set[int] = set()
    merged: list[dict[str, object]] = []
    for node in list(base) + list(extra):
        index = node.get("index")
        if isinstance(index, int) and not isinstance(index, bool):
            if index in seen:
                continue
            seen.add(index)
        merged.append(node)
    merged.sort(key=_node_index)
    return merged


def _recompute_depths(nodes: list[dict[str, object]]) -> None:
    """Recompute ``depth`` from ``parent_index`` over the RETURNED nodes.

    CUL compacts the snapshot (``compact_accessibility_tree_with_note``,
    ``server.rs``: the editor snapshot has 206 nodes, 73 survive) but
    keeps each node's depth from the FULL tree, so the returned depths
    have gaps (2..14 missing) and real content sits at depth 15-24 --
    past the service's ``MAX_OBSERVE_DEPTH=8``, which would drop the
    whole content tree including the only editable node (live: textbox
    at CUL depth 23). Indices and ``parent_index`` ARE compacted-tree
    local (the parent chain is intact inside the returned set), so
    depth is recomputed as the parent-chain length: root 0, its
    children 1, ... Cycles or dangling parents stop the walk (the
    steps counted so far stand).
    """
    by_index: dict[int, dict[str, object]] = {}
    for node in nodes:
        index = node.get("index")
        if isinstance(index, int) and not isinstance(index, bool):
            by_index[index] = node
    for node in nodes:
        depth = 0
        seen: set[int] = set()
        current = node
        while True:
            parent = current.get("parent_index")
            if not isinstance(parent, int) or isinstance(parent, bool):
                break
            if parent in seen:
                break
            seen.add(parent)
            parent_node = by_index.get(parent)
            if parent_node is None:
                break
            depth += 1
            current = parent_node
        node["depth"] = depth


def _parse_gdbus_string(output: str) -> str:
    """Unwrap one ``gdbus call`` string result: ``('...',)`` -> the inner string."""
    text = output.strip()
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = None
    if isinstance(parsed, tuple) and len(parsed) == 1 and isinstance(parsed[0], str):
        return parsed[0]
    if text.startswith("('") and text.endswith("',)"):
        return text[2:-3]
    raise DesktopError(
        "indicator_unavailable",
        f"unexpected gdbus output (not a single-string tuple): {text[:200]!r}",
    )


class CulMcpBackend(DesktopBackend):
    """One fresh CUL subprocess for one run (see the module docstring)."""

    def __init__(self, config: DesktopConfig, *, broker_client: BrokerClient | None = None) -> None:
        self.config = config
        # Split boundary (§9.2): with a broker client the CUL process
        # lives in the broker; this backend holds only the broker
        # handle (id + generation) and relays MCP frames over the
        # closed protocol. Without one, the local subprocess path is
        # unchanged (default).
        self._broker_client = broker_client
        self._broker_handle_id: str | None = None
        self._broker_generation: int | None = None
        self._kill_broker_handle: tuple[str, int] | None = None
        # A broker spawn may have created a CUL whose handle this
        # backend never learned and whose reconciliation could not
        # prove absence (live_handles failed, or a broker request
        # was still in flight at snapshot time). While set, stop()
        # re-runs the reconciliation and never reports confirmed
        # over the possibly-live tree (DOT P2 on #507).
        self._broker_spawn_unknown = False
        self._binding: tuple[str | None, str | None] = (None, None)
        self._state_lock = threading.RLock()
        # RLock (not Lock): spawn() holds it across the handshake _call.
        # It still serializes different threads to one in-flight request.
        self._call_lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._stopped = False
        # In-flight kill tracking (Codex #213 wave 18, P2 4804371015):
        # set while NO kill is running, cleared by the thread that
        # claims _proc and set again when its kill finishes. A
        # concurrent stop() that finds _proc already taken waits on
        # this event instead of returning while the process is still
        # alive. Guarded by _state_lock at claim time; set() needs no
        # lock, so the kill itself never holds _state_lock.
        self._kill_done = threading.Event()
        self._kill_done.set()
        # Outcome of the last kill (DOT [FINDING] P1 2026-12-07 21:21):
        # True only when the tree was confirmed dead, False when the
        # bounded kill ran but completion is unconfirmed. True before
        # any kill: there is no process to kill. Guarded by _state_lock;
        # a concurrent stop() reads it after _kill_done is set.
        self._kill_confirmed = True
        # pgid of the last killed tree, for the re-probe in _kill_tree
        # (None until the first kill). Guarded by _state_lock.
        self._kill_pgid: int | None = None
        # Popen of the last killed leader, for the re-probe in
        # _kill_tree: the re-probe uses the SAME confirmation criterion
        # as the first kill (leader reaped AND group dead — DOT
        # [FINDING] 2026-12-07 22:50), and poll() on the stored Popen
        # reaps the leader if it exited since the first kill, so the
        # criterion is evaluated fresh instead of frozen. None until
        # the first kill; same lifetime as _kill_pgid (the backend is
        # terminal after stop, so the reference dies with it and never
        # resurrects a stopped backend). Guarded by _state_lock.
        self._kill_proc: subprocess.Popen[str] | None = None
        # Requests currently inside _call (see the _call wrapper):
        # RLock exposes no locked(), so the backstop reads this
        # counter instead. Guarded by _state_lock.
        self._calls_in_flight = 0
        # The token of the call currently inside _call (same guard):
        # the daemon-timeout backstop links the stop to the specific
        # cancelled request (DOT [FINDING] P2 2026-12-04 15:43,
        # residual of wave 15 F4). None when no call is in flight.
        self._in_flight_token: CancelToken | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        # Bytes currently queued in _lines (see _MAX_QUEUE_BYTES).
        self._lines_bytes = 0
        self._reader: threading.Thread | None = None
        self._stderr_tail: list[str] = []
        self._stderr_chars = 0
        self._stderr_thread: threading.Thread | None = None
        self._next_id = 0
        self._a11y_bus_address: str | None = None
        self._a11y_bus_address_tried = False

    # -- lifecycle -----------------------------------------------------

    @property
    def client_name(self) -> str:
        return self.config.client_name

    @property
    def stopped(self) -> bool:
        with self._state_lock:
            return self._stopped

    def is_call_in_flight(self, token: CancelToken | None = None) -> bool:
        """True while a request is inside _call (or spawn's handshake).

        The counter is raised by the _call wrapper for the whole
        request, including the _kill_tree tail after the token fires
        — so the flag is True exactly while the worker thread is
        stuck in this backend's call. (threading.RLock exposes no
        locked(), hence the counter.) A spawning backend is never
        visible here: spawn runs before the service registers the
        backend for its run.

        With a token (DOT [FINDING] P2 2026-12-04 15:43, residual of
        wave 15 F4), True only while THAT request's call is in
        flight on this backend: the wrapper records the token of
        the call currently inside _call (it holds _call_lock for
        the whole call, so the recorded token is exact — a thread
        waiting for the lock has not recorded its token yet). A
        backend busy with someone else's call answers False.
        token=None keeps the old any-call answer.
        """
        with self._state_lock:
            if self._calls_in_flight <= 0:
                return False
            if token is None:
                return True
            return self._in_flight_token is token

    def _open_verified_binary(self) -> int:
        """Open the pinned binary and verify its SHA-256 over that fd.

        Returns the open fd (the caller owns it and must close it after
        the child has it). The trampoline execs this SAME fd with
        ``fexecve``, so the check and the exec name one file object:
        a binary updated/replaced at ``config.binary`` after the daemon
        started — or between the check and the exec — is never run.
        ``build_desktop_service`` checks the same pin once at load
        (``_check_binary``); this repeats it at every spawn, because a
        backend is spawned per run, long after load. Any failure is
        ``desktop_unavailable``; the fd is closed on failure.
        """
        binary = str(self.config.binary)
        try:
            fd = os.open(binary, os.O_RDONLY)
        except OSError as exc:
            raise DesktopError(
                "desktop_unavailable",
                f"desktop backend binary is unreadable: {binary} ({exc})",
            ) from exc
        try:
            digest = hashlib.sha256()
            while True:
                chunk = os.read(fd, 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        except OSError as exc:
            os.close(fd)
            raise DesktopError(
                "desktop_unavailable",
                f"desktop backend binary is unreadable: {binary} ({exc})",
            ) from exc
        actual = digest.hexdigest()
        if actual != self.config.sha256:
            os.close(fd)
            raise DesktopError(
                "desktop_unavailable",
                f"desktop backend binary SHA-256 mismatch: {binary} "
                f"(expected {self.config.sha256}, got {actual})",
            )
        return fd

    def bind_run(self, principal_id: str | None, run_id: str | None) -> None:
        """Record the ownership binding the broker stores at spawn.

        The desktop service calls this before spawn (split mode);
        transient doctor/recovery backends stay unattributed and a
        worker restart terminates their handles at reconciliation.
        """
        self._binding = (principal_id, run_id)

    def _spawn_via_broker(self, *, for_read: bool, token: CancelToken | None) -> None:
        """Broker spawn + the same MCP handshake as the local path."""
        assert self._broker_client is not None
        with self._call_lock:
            with self._state_lock:
                if self._broker_handle_id is not None:
                    raise DesktopError(
                        "desktop_unavailable",
                        "CUL subprocess is already running; stop it first",
                    )
                if self._stopped:
                    raise DesktopError(
                        "desktop_unavailable",
                        "CUL backend is stopped; a stopped backend never "
                        "spawns again (create a fresh backend)",
                    )
                self._lines = queue.Queue()
                self._lines_bytes = 0
                self._stderr_tail = []
                self._stderr_chars = 0
                self._next_id = 0
            if token is not None:
                token.check()
            timeout_s = self._timeout_for(token, _SPAWN_TIMEOUT_S)
            principal_id, run_id = self._binding
            try:
                result = self._broker_client.request(
                    BrokerCapability.CUL_SPAWN,
                    {
                        "expected_sha256": self.config.sha256,
                        "principal_id": principal_id,
                        "run_id": run_id,
                        "for_read": for_read,
                    },
                    timeout_s=max(timeout_s, 1.0),
                )
            except BrokerRemoteError as exc:
                if exc.code == "desktop_stop_unconfirmed":
                    # The broker spawned the CUL, killed it, and
                    # could not confirm the tree dead (DOT P2 on
                    # #507): not an ordinary refusal. Reconcile
                    # through live_handles; only a confirmed
                    # reconciliation downgrades this to a plain
                    # spawn failure, otherwise the typed code and
                    # the retained addressable handle stand.
                    if self._reconcile_unknown_cul_spawn() == "confirmed":
                        raise DesktopError(
                            "desktop_unavailable",
                            f"broker CUL spawn failed and its cleanup "
                            f"kill is confirmed dead: {exc}",
                        ) from exc
                    raise DesktopError(
                        "desktop_stop_unconfirmed",
                        f"broker CUL spawn cleanup kill is unconfirmed: {exc}",
                    ) from exc
                raise DesktopError(
                    "desktop_unavailable", f"broker refused CUL spawn: {exc}"
                ) from exc
            except BrokerOutcomeUnknown as exc:
                # The broker may have spawned the CUL: reconcile this
                # binding through live_handles and stop it confirmedly
                # instead of leaving an unaddressed backend beside
                # the next spawn. Symmetric with the typed-unconfirmed
                # and malformed branches: only a confirmed
                # reconciliation is a plain spawn failure; unproven
                # death surfaces typed.
                if self._reconcile_unknown_cul_spawn() == "confirmed":
                    raise DesktopError(
                        "desktop_unavailable",
                        f"broker CUL spawn outcome unknown: {exc}",
                    ) from exc
                raise DesktopError(
                    "desktop_stop_unconfirmed",
                    f"broker CUL spawn outcome unknown and the spawned "
                    f"tree is not confirmed dead: {exc}",
                ) from exc
            except BrokerUnavailable as exc:
                raise DesktopError(
                    "desktop_unavailable", f"broker unavailable for CUL spawn: {exc}"
                ) from exc
            handle_id = result.get("handle_id")
            generation = result.get("generation")
            if (
                not isinstance(handle_id, str)
                or not handle_id
                or not isinstance(generation, int)
                or isinstance(generation, bool)
                or result.get("sha256") != self.config.sha256
            ):
                # The broker accepted the spawn, so a live CUL may
                # exist behind the malformed description: reconcile
                # by binding instead of leaving it unaddressed
                # beside the next spawn (same class as the
                # outcome-unknown branch above).
                if self._reconcile_unknown_cul_spawn() == "confirmed":
                    raise DesktopError(
                        "desktop_unavailable",
                        "broker returned a malformed or unverified CUL handle",
                    )
                raise DesktopError(
                    "desktop_stop_unconfirmed",
                    "broker returned a malformed or unverified CUL "
                    "handle and the spawned tree is not confirmed dead",
                )
            with self._state_lock:
                self._broker_handle_id = handle_id
                self._broker_generation = generation
                self._broker_spawn_unknown = False
                self._stopped = False
            try:
                handshake = self._call(
                    "initialize",
                    {
                        "protocolVersion": _MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {
                            "name": self.config.client_name,
                            "version": CUL_PINNED_VERSION,
                        },
                    },
                    token=token,
                    default_timeout_s=_SPAWN_TIMEOUT_S,
                )
                server = handshake.get("serverInfo")
                version = server.get("version") if isinstance(server, dict) else None
                if version != CUL_PINNED_VERSION:
                    raise DesktopError(
                        "desktop_unavailable",
                        "CUL backend version mismatch: expected "
                        f"{CUL_PINNED_VERSION!r}, got {version!r} "
                        "(the message pins are version-specific)",
                    )
                self._notify("notifications/initialized", token=token)
            except Exception:
                self._kill_tree()
                raise

    def _reconcile_unknown_cul_spawn(self) -> str:
        """Stop a possibly-spawned CUL for this binding; report proof.

        Returns ``"confirmed"`` only with proof the tree is dead:
        every matching live handle stopped confirmedly, or no
        matching handle in a snapshot taken while no broker request
        was in flight (a spawn accepted before the snapshot would
        have registered by then; beside ``inflight > 0`` an empty
        snapshot proves nothing). ``"unconfirmed"`` means a matching
        handle was found and retained addressably but its stop is
        not confirmed. ``"unknown"`` means the snapshot itself
        failed or was inconclusive: the backend is marked so stop()
        re-runs this reconciliation instead of reporting confirmed
        over a possibly-live tree (DOT P2 on #507).
        """
        assert self._broker_client is not None
        try:
            live = self._broker_client.request(BrokerCapability.LIVE_HANDLES, {}, timeout_s=10.0)
        except (BrokerUnavailable, BrokerRemoteError):
            with self._state_lock:
                self._broker_spawn_unknown = True
                self._kill_confirmed = False
            return "unknown"
        handles = live.get("handles")
        if not isinstance(handles, list):
            with self._state_lock:
                self._broker_spawn_unknown = True
                self._kill_confirmed = False
            return "unknown"
        matched = False
        for entry in handles:
            if not isinstance(entry, dict):
                continue
            if entry.get("kind") != "cul":
                continue
            if (entry.get("principal_id"), entry.get("run_id")) != self._binding:
                continue
            handle_id = entry.get("handle_id")
            generation = entry.get("generation")
            if not (
                isinstance(handle_id, str)
                and handle_id
                and isinstance(generation, int)
                and not isinstance(generation, bool)
            ):
                # A matching handle we cannot name is not absence.
                with self._state_lock:
                    self._broker_spawn_unknown = True
                    self._kill_confirmed = False
                return "unknown"
            matched = True
            try:
                stopped = self._broker_client.request(
                    BrokerCapability.HANDLE_STOP,
                    {"handle_id": handle_id, "generation": generation},
                    timeout_s=CUL_STOP_WAIT_S * 2 + 5.0,
                )
                confirmed = stopped.get("confirmed") is True
            except (BrokerUnavailable, BrokerRemoteError):
                confirmed = False
            if not confirmed:
                # Settlement unconfirmed: keep the addressable
                # target so cleanup/stop() re-checks it instead of
                # reporting success over a live CUL.
                with self._state_lock:
                    self._broker_handle_id = handle_id
                    self._broker_generation = generation
                    self._broker_spawn_unknown = False
                    self._kill_confirmed = False
                return "unconfirmed"
        if matched:
            with self._state_lock:
                self._broker_spawn_unknown = False
                self._kill_confirmed = True
            return "confirmed"
        inflight = live.get("inflight")
        if isinstance(inflight, int) and not isinstance(inflight, bool) and inflight == 0:
            with self._state_lock:
                self._broker_spawn_unknown = False
                self._kill_confirmed = True
            return "confirmed"
        with self._state_lock:
            self._broker_spawn_unknown = True
            self._kill_confirmed = False
        return "unknown"

    def spawn(self, *, for_read: bool = False, token: CancelToken | None = None) -> None:
        """Start a fresh CUL subprocess and run the MCP handshake.

        ``desktop_subprocess_env`` raises ``desktop_unavailable`` when
        the daemon is not in a Wayland session; ``for_read=True`` uses
        the read env instead (Codex #213 wave 6, P2 4781425017 — AT-SPI
        reads work without Wayland, verified live 2026-12-03). A
        read-spawned backend must never serve control: the service's
        _backend_for refuses control fetches in a non-Wayland session
        before returning any backend, and control spawns stay gated.
        A stopped backend never spawns again (DOT [FINDING] 2026-12-03
        17:22, P2, shutdown recovery): ``stop`` marks the backend
        stopped, and ``spawn`` refuses a stopped backend — checked
        immediately before the exec, serialized against ``stop`` on
        ``_state_lock``, so a shutdown that stops the backend before
        the fork guarantees no process starts afterwards. A stopped
        backend is terminal; the service always uses a fresh backend
        from the factory. Spawning while a process is already live is
        refused.
        The binary is re-verified against ``config.sha256`` over an
        open fd immediately before the exec (see
        ``_open_verified_binary``): a spawn after the daemon started
        never runs a binary replaced since load. ``token`` (when
        given) bounds the MCP initialize handshake: the doctor probe
        passes the request token so spawn+doctor stay inside the
        request deadline (Codex #213 wave 8, P2 4783631590).
        """
        if self._broker_client is not None:
            self._spawn_via_broker(for_read=for_read, token=token)
            return
        with self._call_lock:
            with self._state_lock:
                if self._proc is not None:
                    raise DesktopError(
                        "desktop_unavailable",
                        "CUL subprocess is already running; stop it first",
                    )
                env = (
                    desktop_subprocess_env_for_read(self.config)
                    if for_read
                    else desktop_subprocess_env(self.config)
                )
                binary = str(self.config.binary)
                self._lines = queue.Queue()
                self._lines_bytes = 0
                self._stderr_tail = []
                self._stderr_chars = 0
                self._next_id = 0
                verified_fd = self._open_verified_binary()
                # Codex #213 wave 13, P2 4791390036: the same
                # pre-fork cancellation for the request token, beside
                # the stopped check above and under the same lock. A
                # spawn used to get token=None — a fresh 30 s wait
                # beside the request deadline — so a request whose
                # deadline already fired still forked a CUL process
                # and handshook while the daemon had answered
                # request_timeout. The token is threaded through
                # _backend_for from every call site that has one; a
                # cancelled token refuses here, before the exec, and
                # the verified fd is closed like in the stopped
                # branch. The handshake below already honors the
                # token (a 0 s budget for an expired one), so this
                # check closes the fork gap only — a token that fires
                # mid-handshake is still caught there.
                if token is not None:
                    try:
                        token.check()
                    except RequestTimeoutError:
                        os.close(verified_fd)
                        raise
                # DOT [FINDING] 2026-12-03 17:22 (P2, shutdown
                # recovery): the pre-fork cancellation. Checked
                # immediately before the exec, under _state_lock —
                # the same lock stop() takes to set the flag — so
                # the check and the fork serialize against a
                # concurrent stop(): either the stop ran first and
                # the spawn refuses (no process), or the fork ran
                # first and stop() kills the just-started process.
                # Either way a backend stopped before this point
                # never starts a process.
                if self._stopped:
                    os.close(verified_fd)
                    raise DesktopError(
                        "desktop_unavailable",
                        "CUL backend is stopped; a stopped backend never "
                        "spawns again (create a fresh backend)",
                    )
                try:
                    proc = subprocess.Popen(
                        [sys.executable, "-c", _TRAMPOLINE_SRC, binary, "mcp", str(verified_fd)],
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
                except OSError as exc:
                    raise DesktopError(
                        "desktop_unavailable",
                        f"could not spawn the CUL backend {binary!r}: {exc}",
                    ) from exc
                finally:
                    # The child holds its own dup of the fd past the
                    # exec; the parent copy is closed here.
                    os.close(verified_fd)
                self._proc = proc
                self._stopped = False
            try:
                self._reader = threading.Thread(
                    target=self._read_lines, daemon=True, name="cul-mcp-reader"
                )
                self._reader.start()
                self._stderr_thread = threading.Thread(
                    target=self._drain_stderr, daemon=True, name="cul-mcp-stderr"
                )
                self._stderr_thread.start()
                # The request token (when one exists) bounds the
                # handshake: a probe against a 30 s observe deadline
                # must not spend the full 30 s spawn budget and then a
                # fresh 60 s doctor budget (Codex #213 wave 8, P2
                # 4783631590). Callers without a token keep the plain
                # 30 s spawn timeout.
                handshake_token = token
                result = self._call(
                    "initialize",
                    {
                        "protocolVersion": _MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {
                            "name": self.config.client_name,
                            "version": CUL_PINNED_VERSION,
                        },
                    },
                    token=handshake_token,
                    default_timeout_s=_SPAWN_TIMEOUT_S,
                )
                server = result.get("serverInfo")
                version = server.get("version") if isinstance(server, dict) else None
                if version != CUL_PINNED_VERSION:
                    raise DesktopError(
                        "desktop_unavailable",
                        "CUL backend version mismatch: expected "
                        f"{CUL_PINNED_VERSION!r}, got {version!r} "
                        "(the message pins are version-specific)",
                    )
                self._notify("notifications/initialized", token=token)
            except Exception:
                self._kill_tree()
                raise

    def stop(self) -> bool:
        """SIGTERM the process group, SIGKILL after ``CUL_STOP_WAIT_S``.

        Idempotent. After ``stop`` the backend is terminal: it refuses
        further calls, and ``spawn`` refuses a stopped backend (DOT
        [FINDING] 2026-12-03 17:22, P2) — start a fresh backend from
        the factory instead. Returns True only when the process tree
        is confirmed dead (leader reaped and no group member alive)
        or there was no process to kill; False when the kill ran but
        completion is unconfirmed (DOT [FINDING] P1 2026-12-07 21:21).
        A repeat call re-probes the recorded tree (read-only — it
        never re-signals) using the same confirmation criterion and
        may upgrade an unconfirmed outcome (DOT [FINDING] 2026-12-07
        22:50: group absence alone is not confirmation).
        """
        return self._kill_tree()

    # -- internals: process tree ----------------------------------------

    def _kill_tree(self, expected: object | None = None) -> bool:
        """Kill the whole CUL process group; mark the backend stopped.

        Never raises: kill failures (already dead, no such group) just
        mean there is nothing left to kill. Returns True only when the
        process tree is confirmed dead (the leader reaped AND no group
        member alive) or there was no process to kill; False when the
        kill ran but completion is unconfirmed — the bounded wait timed
        out with the leader still alive, or a group member survived
        (DOT [FINDING] P1 2026-12-07 21:21: the old code returned
        normally in both cases and the service read that as
        ``stopped: true``). The confirmation is a point-in-time check
        at the end of the kill; a repeat stop() re-probes the recorded
        tree (read-only — a pgid cannot be recycled while its group
        is alive, and the probe never re-signals, so a recycled pgid
        is never killed) using the SAME criterion (``_tree_confirmed_dead``
        on the stored leader Popen — DOT [FINDING] 2026-12-07 22:50:
        group absence alone is not confirmation) and may upgrade an
        unconfirmed outcome when the tree has died since.

        The group is checked independently of the leader (Codex #213
        wave 3, P1 4765426210): a SIGTERM-ignoring child can outlive the
        leader, and the old loop ended on the leader's exit (proc.poll())
        without ever SIGKILLing the surviving group. After the leader
        exits (or the deadline passes), the group's liveness is probed
        with killpg(pgid, 0) and the whole group is SIGKILLed if it is
        still alive — a surviving child keeps the portal session (and
        the input path) alive otherwise.

        (Codex #213 wave 18, P2 4804371015): the in-flight kill is
        tracked separately from _proc (_kill_done) — a concurrent
        stop() (shutdown, STOP, or another timeout) waits for the
        running kill to finish instead of seeing proc=None and
        returning while the process is still alive. The wait never
        holds _state_lock: _call takes it, so holding it across the
        ~8 s kill would wedge the handshake and is_call_in_flight.

        ``expected`` (Gemini #312 round 5, medium): when given, only the
        proc identical to ``expected`` is killed — the identity check
        and the claim are one atomic section under ``_state_lock``, so
        a stale caller can never kill a newer generation's process
        even if ``self._proc`` changed between its own check and this
        call. Without ``expected`` the current proc (if any) is killed.
        """
        if self._broker_client is not None:
            return self._kill_tree_via_broker()
        # Claim the kill, or wait for the one already running.
        while True:
            with self._state_lock:
                if expected is not None and self._proc is not expected:
                    # A stale reader cannot claim a different proc or
                    # turn a backend with no proc into stopped state.
                    return self._kill_confirmed
                proc, self._proc = self._proc, None
                self._stopped = True
                reader, self._reader = self._reader, None
                stderr_thread, self._stderr_thread = self._stderr_thread, None
                if proc is not None:
                    # This call owns the kill.
                    self._kill_done.clear()
                    self._kill_pgid = proc.pid
                    # Keep the leader Popen for the re-probe: it uses
                    # the same confirmation criterion as the first kill
                    # (DOT [FINDING] 2026-12-07 22:50).
                    self._kill_proc = proc
                    break
                if self._kill_done.is_set():
                    # No process to kill (or a kill already finished):
                    # report the last kill's outcome, re-probing a
                    # still-unconfirmed one — the tree may have died
                    # since (a pending SIGKILL taking effect). The
                    # re-probe uses the SAME criterion as the first
                    # kill (leader reaped AND group dead); a missing
                    # stored proc cannot confirm, so the outcome stays
                    # unconfirmed instead of upgrading on group
                    # absence alone.
                    if (
                        not self._kill_confirmed
                        and self._kill_pgid is not None
                        and self._kill_proc is not None
                        and self._tree_confirmed_dead(self._kill_proc, self._kill_pgid)
                    ):
                        self._kill_confirmed = True
                    return self._kill_confirmed
            # A kill is in flight (another thread claimed _proc): wait
            # for it outside the lock, then re-check. A new proc cannot
            # appear meanwhile — _stopped is True and spawn refuses a
            # stopped backend — but the loop is cheap and safe.
            self._kill_done.wait()
        try:
            # start_new_session=True at spawn: the leader IS the group.
            pgid = proc.pid
            try:
                if proc.poll() is None:
                    self._signal_group(pgid, signal.SIGTERM)
                    deadline = time.monotonic() + CUL_STOP_WAIT_S
                    while proc.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.05)
                # The leader may have exited while a SIGTERM-ignoring
                # child survives: the group, not the leader, decides the
                # escalation.
                if self._group_alive(pgid):
                    self._signal_group(pgid, signal.SIGKILL)
                try:
                    proc.wait(timeout=CUL_STOP_WAIT_S)
                except subprocess.TimeoutExpired:
                    pass
            except (subprocess.TimeoutExpired, OSError):
                pass
            # DOT [FINDING] P1 2026-12-07 21:21: the leader's exit
            # does not imply the group's — a SIGKILLed child takes a
            # moment to exit, and the confirmation below must not
            # report a just-killed group as alive. Wait (bounded) for
            # the group to die; a group still alive after this bound
            # is unconfirmed, not stopped.
            group_deadline = time.monotonic() + _KILL_GROUP_SETTLE_S
            while self._group_alive(pgid) and time.monotonic() < group_deadline:
                time.sleep(0.02)
            # The reader thread itself may call _kill_tree (overlong /
            # over-budget line refusal): joining the calling thread raises
            # RuntimeError, so skip it - the caller exits on its own right
            # after (the reader returns; its finally still delivers the EOF
            # sentinel to the pending _call).
            current = threading.current_thread()
            for thread in (reader, stderr_thread):
                if thread is not None and thread is not current and thread.is_alive():
                    thread.join(timeout=2.0)
            # Confirmation: the leader must be reaped AND no group
            # member alive. The bounded waits above can expire with
            # either still alive (leader in D-state past SIGKILL, or
            # a child surviving it) — that is unconfirmed, not stopped.
            # The criterion lives in _tree_confirmed_dead so the
            # repeat stop() re-probe evaluates exactly the same
            # condition (DOT [FINDING] 2026-12-07 22:50).
            confirmed = self._tree_confirmed_dead(proc, pgid)
            with self._state_lock:
                self._kill_confirmed = confirmed
            return confirmed
        finally:
            self._kill_done.set()

    def _kill_tree_via_broker(self) -> bool:
        """Generation-bound broker STOP; idempotent, confirmed only
        when the broker confirms the tree dead (same criterion as
        the local kill: leader reaped AND group gone, evaluated
        broker-side where the process lives). A repeat stop re-probes
        through the same handle_stop (already-stopped outcome)."""
        assert self._broker_client is not None
        while True:
            reconcile = False
            with self._state_lock:
                handle_id, generation = self._broker_handle_id, self._broker_generation
                self._broker_handle_id = None
                self._broker_generation = None
                self._stopped = True
                if handle_id is not None and generation is not None:
                    self._kill_broker_handle = (handle_id, generation)
                    self._kill_done.clear()
                    break
                if self._kill_done.is_set():
                    if self._broker_spawn_unknown and self._kill_broker_handle is None:
                        # A possibly-spawned CUL whose handle was
                        # never learned: claim the re-probe, then
                        # reconcile outside the lock. Only proof of
                        # death confirms; a retained handle falls
                        # through to the generation-bound stop below
                        # on the next loop pass.
                        self._broker_spawn_unknown = False
                        self._kill_done.clear()
                        reconcile = True
                    elif self._kill_confirmed or self._kill_broker_handle is None:
                        return self._kill_confirmed
                    else:
                        handle_id, generation = self._kill_broker_handle
                        self._kill_done.clear()
                        break
            if reconcile:
                try:
                    outcome = self._reconcile_unknown_cul_spawn()
                except Exception:
                    # _kill_tree never raises and never leaves
                    # _kill_done cleared for concurrent waiters: an
                    # unexpected reconcile error is unconfirmed, and
                    # the next stop() re-probes.
                    with self._state_lock:
                        self._broker_spawn_unknown = True
                        self._kill_confirmed = False
                    self._kill_done.set()
                    return False
                if outcome == "confirmed":
                    with self._state_lock:
                        self._kill_confirmed = True
                    self._kill_done.set()
                    return True
                if outcome == "unknown":
                    # The reconcile re-marked the unknown spawn;
                    # unconfirmed, honestly, and the next stop()
                    # re-probes again.
                    self._kill_done.set()
                    return False
                # Unconfirmed with a retained handle: loop to stop it
                # generation-bound through the normal path.
                self._kill_done.set()
                continue
            self._kill_done.wait()
        confirmed = False
        try:
            result = self._broker_client.request(
                BrokerCapability.HANDLE_STOP,
                {"handle_id": handle_id, "generation": generation},
                timeout_s=CUL_STOP_WAIT_S * 2 + 5.0,
            )
            confirmed = result.get("confirmed") is True
        except (BrokerUnavailable, BrokerRemoteError):
            # Broker death: CUL dies by PDEATHSIG, but the worker
            # cannot confirm the tree dead — unconfirmed, honestly.
            confirmed = False
        with self._state_lock:
            self._kill_confirmed = confirmed
        self._kill_done.set()
        return confirmed

    def _tree_confirmed_dead(self, proc: subprocess.Popen[str], pgid: int) -> bool:
        """One confirmation criterion for both STOP paths.

        DOT [FINDING] 2026-12-07 22:50: the first STOP and the repeat
        STOP must agree on what "dead" means — the leader reaped AND
        no group member alive. poll() on the Popen reaps the leader
        if it exited since the first kill, so a re-probe on the stored
        Popen evaluates the criterion fresh instead of freezing it;
        a leader never observed reaped never confirms, even when the
        group is already gone.
        """
        return proc.poll() is not None and not self._group_alive(pgid)

    @staticmethod
    def _signal_group(pgid: int, sig: int) -> None:
        """Best-effort killpg; a missing group just means nothing to kill."""
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    @staticmethod
    def _group_alive(pgid: int) -> bool:
        """True if the process group still has a live member (killpg 0).

        Checked right after the leader's exit is observed, so the pgid
        cannot have been recycled yet (the leader's PID is freed only
        once it is reaped, microseconds before this call). A zombie-only
        group reports alive — SIGKILLing it is a harmless no-op.

        A check error is not evidence the group is gone (DOT
        [FINDING] 2026-12-07 22:50, fail-closed): only
        ProcessLookupError means "gone"; an unexpected OSError is
        read as alive so it can never upgrade an unconfirmed stop
        to confirmed.
        """
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            # The group exists but is not ours — treat it as alive and
            # let the SIGKILL attempt fail the same way.
            return True
        except OSError:
            # Fail-closed: an unexpected killpg failure (e.g. EINVAL
            # on a stale pgid) is not process absence.
            return True
        return True

    def _kill_tree_if_current(self, proc: object) -> None:
        """Kill the tree only if ``proc`` is still the live backend proc.

        A stale reader thread (audit E03-T10 finding #5) must never
        kill a newer generation's process: the overlong/over-budget
        refusal belongs to the generation that produced the offending
        line. The identity check is atomic with the claim inside
        ``_kill_tree(expected=proc)`` (Gemini #312 round 5, medium) —
        the old check-then-call here left a window between the check
        and the claim. Belt and braces: a backend instance never has
        a second proc anyway — spawn refuses while ``_proc`` is set,
        and any claim marks the backend stopped, after which spawn
        refuses forever — but the atomic check no longer relies on it.
        """
        self._kill_tree(expected=proc)

    def _read_lines(self) -> None:
        """Reader thread: stdout lines -> queue; None marks EOF.

        Lines are read with a length limit (Codex #213 wave 8,
        P2 4783631597): a misbehaving CUL streaming one unbounded
        line must not grow the queue without limit. An overlong line
        kills the tree — the backend is misbehaving, so the call
        fails closed with ``desktop_unavailable`` instead of waiting
        for a reply that will never arrive in one piece.

        The TOTAL queued volume is bounded too (DOT [FINDING]
        2026-12-03 13:27): many small lines must not grow the queue
        without limit when the caller stops draining. _call releases
        the bytes of each line it consumes, so the budget bounds what
        is QUEUED, not what the backend ever sent.
        """
        # Capture the generation this thread serves: the proc AND the
        # queue it writes to, as one pair under _state_lock. A respawn
        # replaces self._lines (spawn :629); a reader that survived
        # the old generation must never deliver lines or the EOF
        # sentinel into the new queue — a new _call would read EOF
        # and kill the new process (audit E03-T10 finding #5).
        with self._state_lock:
            proc = self._proc
            lines = self._lines
        stream = proc.stdout if proc is not None else None
        try:
            if stream is not None:
                while True:
                    line = stream.readline(_MAX_REPLY_LINE_CHARS + 1)
                    if not line:
                        break
                    if len(line) == _MAX_REPLY_LINE_CHARS + 1 and not line.endswith("\n"):
                        # The line continues past the cap (readline
                        # returns at most the limit, without the
                        # newline, when the line is longer). A line
                        # that fits entirely in the limit — with or
                        # without its newline — is queued as-is.
                        self._kill_tree_if_current(proc)
                        return
                    with self._state_lock:
                        if self._proc is not proc or self._lines is not lines:
                            # A newer generation owns the queue now;
                            # this thread's lines belong to a dead proc.
                            return
                        self._lines_bytes += len(line)
                        over_budget = self._lines_bytes > _MAX_QUEUE_BYTES
                    if over_budget:
                        # Total queued volume exceeded: same fail-closed
                        # refusal as an overlong line. The queued prefix
                        # stays for the caller; the EOF sentinel follows
                        # from the finally below.
                        self._kill_tree_if_current(proc)
                        return
                    lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            # The EOF sentinel belongs to this thread's generation
            # only: after a respawn the new queue must not receive it.
            with self._state_lock:
                current = self._lines is lines
            if current:
                lines.put(None)

    def _drain_stderr(self) -> None:
        """Stderr thread: keep a bounded tail for failure diagnostics.

        Each line is read with a length limit (same class as the
        stdout overlong-line defect, DOT [FINDING] 2026-12-03 13:27):
        ``for line in stream`` would read one unbounded line whole
        and keep it as a single tail entry. An overlong line keeps its
        capped head; the rest of that physical line is discarded.
        Diagnostics only - never a refusal, never a _kill_tree call,
        so no self-join risk on this path.
        """
        # Same generation rule as _read_lines (audit E03-T10 finding
        # #6): capture the proc and the tail list this thread serves.
        # A stale thread must never append to — or trim — the tail a
        # respawn created.
        with self._state_lock:
            proc = self._proc
            tail = self._stderr_tail
        stream = proc.stderr if proc is not None else None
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
                    with self._state_lock:
                        if self._proc is not proc or self._stderr_tail is not tail:
                            # A newer generation owns the tail now.
                            return
                        self._stderr_tail.append(line)
                        self._stderr_chars += len(line)
                        while (
                            self._stderr_chars > _STDERR_TAIL_CHARS and len(self._stderr_tail) > 1
                        ):
                            self._stderr_chars -= len(self._stderr_tail.pop(0))
        except (OSError, ValueError):
            pass

    def _stderr_tail_text(self) -> str:
        with self._state_lock:
            return "".join(self._stderr_tail)[-_STDERR_TAIL_CHARS:]

    def _ensure_live(self) -> None:
        with self._state_lock:
            proc = self._proc
            stopped = self._stopped
            broker_live = self._broker_handle_id is not None
        if broker_live:
            return
        if proc is None:
            if stopped:
                raise DesktopError(
                    "run_stopped",
                    "CUL subprocess is stopped; spawn a fresh backend for a new run",
                )
            raise DesktopError(
                "desktop_unavailable",
                "CUL subprocess is not running; call spawn() first",
            )

    # -- internals: JSON-RPC --------------------------------------------

    def _timeout_for(self, token: CancelToken | None, default_s: float) -> float:
        if token is None:
            return default_s
        remaining = token.remaining_s
        if remaining == float("inf"):
            return default_s
        return max(0.0, remaining)

    def _dbus_timeout_for(self, token: CancelToken | None) -> float:
        """D-Bus call budget (Codex #213 wave 8, P2 4783631561): the
        local ``_DBUS_TIMEOUT_S`` cap, never the full remaining
        request deadline. A hung gdbus must cost at most 10 s even
        inside a 120 s control call — the request deadline still
        bounds it from below via ``min``. This helper is for the
        gdbus sites only; ``_call`` (JSON-RPC to CUL) keeps the full
        remaining budget on purpose, so do NOT fold the cap into
        ``_timeout_for`` itself."""
        return min(self._timeout_for(token, _DBUS_TIMEOUT_S), _DBUS_TIMEOUT_S)

    def _write_line_with_deadline(
        self,
        stream: IO[str],
        payload: str,
        *,
        token: CancelToken | None,
        default_timeout_s: float,
    ) -> None:
        """Write one JSON-RPC line to CUL stdin, bounded by the request deadline.

        Codex #213 wave 14, P2 4792460314 (class 3, finding B): the
        synchronous write/flush blocked forever when CUL stopped
        reading stdin and the payload exceeded the pipe buffer (the
        production trigger is non-ASCII text — json.dumps with
        ensure_ascii=True expands Cyrillic x6, so 20k chars are ~120 KB
        on the wire against a 64 KiB pipe) — the token-check loop was
        never entered, nothing killed the backend, and the next control
        call wedged forever on the tx-lock. The write runs in a helper
        thread joined on the remaining budget; on expiry the whole CUL
        tree is killed first (the reader's death unblocks the writer
        with EPIPE) and RequestTimeoutError is raised — the same error
        the read loop raises, so _call's docstring ("on cancel/timeout
        the whole CUL tree is killed first") now holds on the write
        path too. A write error from the helper (OSError/ValueError)
        is re-raised in the caller, which converts it exactly as the
        old inline write did.
        """
        timeout_s = self._timeout_for(token, default_timeout_s)
        outcome: dict[str, object] = {}

        def _writer() -> None:
            try:
                stream.write(payload)
                stream.flush()
            except BaseException as exc:  # noqa: BLE001 - captured, re-raised below
                outcome["error"] = exc

        writer = threading.Thread(target=_writer, daemon=True, name="cul-mcp-stdin-writer")
        writer.start()
        writer.join(timeout_s)
        if writer.is_alive():
            self._kill_tree()
            writer.join(timeout=_WRITE_KILL_JOIN_S)
            raise RequestTimeoutError(request_id=token.request_id if token is not None else None)
        error = outcome.get("error")
        if isinstance(error, BaseException):
            raise error

    def _call(
        self,
        method: str,
        params: Mapping[str, object] | None,
        *,
        token: CancelToken | None,
        default_timeout_s: float,
    ) -> dict[str, object]:
        """One JSON-RPC request; returns the ``result`` object.

        Thin wrapper around _call_locked: it maintains the
        in-flight counter is_call_in_flight() reads (Codex #213 wave
        15, P2 4799999757 — the daemon-timeout backstop stops a run
        only while its own backend is mid-call) and records the
        token of the call currently inside _call, so the backstop
        can link the stop to the specific cancelled request (DOT
        [FINDING] P2 2026-12-04 15:43, residual of wave 15 F4). It
        holds _call_lock for the whole call (RLock: spawn already
        relies on re-entrancy here), so the recorded token is exact.
        The counter covers the whole request including the _kill_tree
        tail.
        """
        # Hold _call_lock for the whole call: only the thread inside
        # _call_locked may record its token, so is_call_in_flight()
        # answers exactly for the call actually stuck in this
        # backend — never for a call still waiting for the lock.
        with self._call_lock:
            with self._state_lock:
                self._calls_in_flight += 1
                self._in_flight_token = token
            try:
                return self._call_locked(
                    method, params, token=token, default_timeout_s=default_timeout_s
                )
            finally:
                with self._state_lock:
                    self._calls_in_flight -= 1
                    self._in_flight_token = None

    def _call_locked(
        self,
        method: str,
        params: Mapping[str, object] | None,
        *,
        token: CancelToken | None,
        default_timeout_s: float,
    ) -> dict[str, object]:
        """One JSON-RPC request; returns the ``result`` object.

        One in-flight request at a time (the stdio stream is shared).
        On cancel/timeout the whole CUL tree is killed first and
        ``RequestTimeoutError`` raised — a timed-out call must never
        deliver input late. Never retried.
        """
        with self._call_lock:
            self._ensure_live()
            # Never send on an already-dead request: check before the
            # write, not only while waiting for the reply.
            if token is not None:
                try:
                    token.check()
                except RequestTimeoutError:
                    self._kill_tree()
                    raise
            if self._broker_client is not None:
                return self._call_via_broker(
                    method, params, token=token, default_timeout_s=default_timeout_s
                )
            with self._state_lock:
                proc = self._proc
                self._next_id += 1
                request_id = self._next_id
            if proc is None or proc.stdin is None:
                raise DesktopError("desktop_unavailable", "CUL subprocess is not running")
            message: dict[str, object] = {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
            }
            if params is not None:
                message["params"] = dict(params)
            try:
                self._write_line_with_deadline(
                    proc.stdin,
                    json.dumps(message) + "\n",
                    token=token,
                    default_timeout_s=default_timeout_s,
                )
            except RequestTimeoutError:
                raise
            except (OSError, ValueError) as exc:
                self._kill_tree()
                raise DesktopError(
                    "desktop_unavailable",
                    f"could not write to the CUL subprocess: {exc}",
                ) from exc
            timeout_s = self._timeout_for(token, default_timeout_s)
            deadline = time.monotonic() + timeout_s
            while True:
                if token is not None:
                    try:
                        token.check()
                    except RequestTimeoutError:
                        self._kill_tree()
                        raise
                if time.monotonic() >= deadline:
                    self._kill_tree()
                    raise RequestTimeoutError(
                        request_id=token.request_id if token is not None else None
                    )
                with self._state_lock:
                    proc = self._proc
                if proc is None or proc.poll() is not None:
                    rc = proc.returncode if proc is not None else None
                    self._kill_tree()
                    raise DesktopError(
                        "desktop_unavailable",
                        f"CUL subprocess exited while waiting for {method} "
                        f"(rc={rc}); stderr: {self._stderr_tail_text()[-500:]!r}",
                    )
                try:
                    line = self._lines.get(timeout=0.05)
                except queue.Empty:
                    continue
                if line is not None:
                    # Release the bytes of a consumed line: the queue
                    # budget bounds what is QUEUED, not what the
                    # backend ever sent. Clamped - tests may pre-fill
                    # the queue without counting.
                    with self._state_lock:
                        self._lines_bytes = max(0, self._lines_bytes - len(line))
                if line is None:
                    self._kill_tree()
                    raise DesktopError(
                        "desktop_unavailable",
                        f"CUL subprocess closed its stdout while waiting for {method}; "
                        f"stderr: {self._stderr_tail_text()[-500:]!r}",
                    )
                try:
                    response = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DesktopError(
                        "desktop_protocol",
                        f"CUL subprocess sent a non-JSON line: {line[:200]!r} ({exc})",
                    ) from exc
                if not isinstance(response, dict):
                    raise DesktopError(
                        "desktop_protocol",
                        f"CUL subprocess sent a non-object response: {line[:200]!r}",
                    )
                if response.get("id") != request_id:
                    continue  # server notification or stray message; skip
                error = response.get("error")
                if error is not None:
                    if isinstance(error, dict):
                        detail = error.get("message", "")
                        code = error.get("code", "")
                    else:
                        detail, code = str(error), ""
                    raise DesktopError(
                        "backend_error",
                        f"{method} failed: {detail} (code {code})",
                    )
                result = response.get("result")
                if not isinstance(result, dict):
                    raise DesktopError(
                        "desktop_protocol",
                        f"CUL subprocess returned a non-object result for {method}: {line[:200]!r}",
                    )
                return result

    def _call_via_broker(
        self,
        method: str,
        params: Mapping[str, object] | None,
        *,
        token: CancelToken | None,
        default_timeout_s: float,
    ) -> dict[str, object]:
        """One MCP frame through the broker stdio relay.

        The broker writes the frame and returns the matching-id
        response frame (notifications are skipped broker-side, as
        the local reader loop skips them). Timeout kills the tree
        first, exactly like the local path: a timed-out control
        call must never deliver input late.
        """
        assert self._broker_client is not None
        with self._state_lock:
            handle_id, generation = self._broker_handle_id, self._broker_generation
            self._next_id += 1
            request_id = self._next_id
        if handle_id is None or generation is None:
            raise DesktopError("desktop_unavailable", "CUL subprocess is not running")
        message: dict[str, object] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            message["params"] = dict(params)
        timeout_s = self._timeout_for(token, default_timeout_s)
        try:
            result = self._broker_client.request(
                BrokerCapability.CUL_STDIO,
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "payload": message,
                },
                timeout_s=max(timeout_s, 0.1),
            )
        except BrokerRequestTimeout:
            self._kill_tree()
            raise RequestTimeoutError(
                request_id=token.request_id if token is not None else None
            ) from None
        except BrokerRemoteError as exc:
            if exc.code == "broker_capacity_exceeded":
                # Admission refusal (slice 74): the frame was never
                # relayed and the CUL is healthy. Killing the tree
                # would turn transient overload into a destroyed
                # backend; refuse this call typed and keep the
                # backend usable for a retry.
                raise DesktopError(
                    "broker_capacity_exceeded",
                    f"broker capacity exceeded during {method}; "
                    "CUL backend left running, retry later",
                ) from exc
            self._kill_tree()
            raise DesktopError(
                "desktop_unavailable",
                f"CUL subprocess exited while waiting for {method}: {exc}",
            ) from exc
        except BrokerUnavailable as exc:
            self._kill_tree()
            raise DesktopError(
                "desktop_unavailable", f"broker unavailable during {method}: {exc}"
            ) from exc
        response = result.get("frame")
        if not isinstance(response, dict):
            raise DesktopError(
                "desktop_protocol",
                f"CUL subprocess sent a non-object response for {method}",
            )
        error = response.get("error")
        if error is not None:
            if isinstance(error, dict):
                detail = error.get("message", "")
                code = error.get("code", "")
            else:
                detail, code = str(error), ""
            raise DesktopError(
                "backend_error",
                f"{method} failed: {detail} (code {code})",
            )
        result_obj = response.get("result")
        if not isinstance(result_obj, dict):
            raise DesktopError(
                "desktop_protocol",
                f"CUL subprocess returned a non-object result for {method}",
            )
        return result_obj

    def _notify(
        self,
        method: str,
        params: Mapping[str, object] | None = None,
        *,
        token: CancelToken | None = None,
    ) -> None:
        """One JSON-RPC notification (no id, no reply expected).

        The write is deadline-bounded like _call's (Codex #213 wave 14,
        P2 4792460314, same class): a notification that cannot be
        written within the token's remaining budget — or the spawn
        budget when there is no token — kills the tree and raises
        RequestTimeoutError instead of blocking the spawn forever.
        """
        if self._broker_client is not None:
            with self._state_lock:
                handle_id, generation = self._broker_handle_id, self._broker_generation
            if handle_id is None or generation is None:
                raise DesktopError("desktop_unavailable", "CUL subprocess is not running")
            note: dict[str, object] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                note["params"] = dict(params)
            try:
                self._broker_client.request(
                    BrokerCapability.CUL_STDIO,
                    {
                        "handle_id": handle_id,
                        "generation": generation,
                        "payload": note,
                    },
                    timeout_s=_SPAWN_TIMEOUT_S,
                )
            except BrokerRemoteError as exc:
                if exc.code == "broker_capacity_exceeded":
                    raise DesktopError(
                        "broker_capacity_exceeded",
                        "broker capacity exceeded writing to the CUL "
                        "subprocess; backend left running, retry later",
                    ) from exc
                raise DesktopError(
                    "desktop_unavailable", f"could not write to the CUL subprocess: {exc}"
                ) from exc
            except BrokerUnavailable as exc:
                raise DesktopError(
                    "desktop_unavailable", f"could not write to the CUL subprocess: {exc}"
                ) from exc
            return
        with self._state_lock:
            proc = self._proc
        if proc is None or proc.stdin is None:
            raise DesktopError("desktop_unavailable", "CUL subprocess is not running")
        message: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = dict(params)
        try:
            self._write_line_with_deadline(
                proc.stdin,
                json.dumps(message) + "\n",
                token=token,
                default_timeout_s=_SPAWN_TIMEOUT_S,
            )
        except (OSError, ValueError) as exc:
            raise DesktopError(
                "desktop_unavailable",
                f"could not write to the CUL subprocess: {exc}",
            ) from exc

    def _call_tool(
        self, name: str, arguments: Mapping[str, object], *, token: CancelToken | None
    ) -> dict[str, object]:
        """``tools/call``; raises on transport failure or ``isError``.

        Never retried: a failed control call is reported, not replayed.
        """
        result = self._call(
            "tools/call",
            {"name": name, "arguments": dict(arguments)},
            token=token,
            default_timeout_s=_DEFAULT_TOOL_TIMEOUT_S,
        )
        if result.get("isError") is True:
            detail = ""
            for block in self._content_blocks(result):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    detail = str(block["text"])
                    break
            if _is_portal_denied(detail):
                code = "denied"
            elif _is_portal_coordinate_unmapped(detail):
                code = "coordinate_unmapped"
            else:
                code = "backend_error"
            raise DesktopError(
                code,
                f"tool {name} failed: {detail or 'isError without a message'}",
            )
        return result

    # -- internals: CallToolResult parsing -------------------------------

    @staticmethod
    def _content_blocks(result: dict[str, object]) -> list[dict[str, object]]:
        content = result.get("content")
        if not isinstance(content, list):
            return []
        return [block for block in content if isinstance(block, dict)]

    def _structured(self, result: dict[str, object]) -> dict[str, object]:
        """The output struct: ``structuredContent``, else the text block JSON.

        The ``screenshot`` tool returns no ``structuredContent`` at all;
        its metadata is a JSON caption in the text block.
        """
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return cast("dict[str, object]", structured)
        for block in self._content_blocks(result):
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                try:
                    parsed = json.loads(str(block["text"]))
                except json.JSONDecodeError as exc:
                    raise DesktopError(
                        "desktop_protocol",
                        f"tool result text block is not JSON: {str(block['text'])[:200]!r}",
                    ) from exc
                if not isinstance(parsed, dict):
                    raise DesktopError(
                        "desktop_protocol",
                        "tool result text block is not a JSON object",
                    )
                return cast("dict[str, object]", parsed)
        raise DesktopError(
            "desktop_protocol",
            "tool result has neither structuredContent nor a JSON text block",
        )

    def _image_block(self, result: dict[str, object]) -> tuple[bytes, str] | None:
        """First image content block as (raw bytes, mime type), else None.

        Image bytes travel ONLY as a base64 image block on the MCP
        surface — there is no ``data_url`` to decode.
        """
        for block in self._content_blocks(result):
            if block.get("type") != "image":
                continue
            data = block.get("data")
            if not isinstance(data, str) or not data:
                raise DesktopError(
                    "desktop_protocol",
                    "tool result image block has no base64 data",
                )
            # Codex #213 wave 8, P2 4783631597: bound the payload
            # BEFORE allocating — the encoded length first (a
            # too-long string is refused without decoding it), then
            # the decoded bytes (base64 inflates by 4/3, so the
            # encoded check alone cannot bound the allocation).
            if len(data) > _MAX_IMAGE_BASE64_CHARS:
                raise DesktopError(
                    "screenshot_failed",
                    f"tool result image block exceeds the size limit "
                    f"({len(data)} base64 chars > {_MAX_IMAGE_BASE64_CHARS})",
                )
            try:
                raw = base64.b64decode(data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise DesktopError(
                    "desktop_protocol",
                    "tool result image block is not valid base64",
                ) from exc
            if len(raw) > _MAX_IMAGE_BYTES:
                raise DesktopError(
                    "screenshot_failed",
                    f"tool result image block exceeds the size limit "
                    f"({len(raw)} bytes > {_MAX_IMAGE_BYTES})",
                )
            mime = block.get("mimeType")
            return raw, mime if isinstance(mime, str) and mime else "image/png"
        return None

    @staticmethod
    def _action_result(
        structured: dict[str, object], *, verified: bool | None = None
    ) -> dict[str, object]:
        """Normalized action result: ok, route, message, snapshot_id (+verified)."""
        message = structured.get("message")
        message_text = message if isinstance(message, str) else ""
        result: dict[str, object] = {
            "ok": bool(structured.get("ok", False)),
            "route": _route_from_message(message_text),
            "message": message_text,
            "snapshot_id": structured.get("snapshot_id"),
        }
        if verified is not None:
            result["verified"] = verified
        return result

    @staticmethod
    def _screenshot_dict(
        meta: dict[str, object], *, data: bytes, mime_type: str
    ) -> dict[str, object]:
        """Normalized screenshot dict from a caption/summary + image bytes.

        ``scale`` is CUL's ``ScreenshotCapture.scale`` verbatim (returned
        pixels per coordinate pixel, schema §4.1); the service divides by
        it. A missing scale stays None so the service's U8 check fires.
        """
        width = meta.get("width")
        height = meta.get("height")
        coord_width = meta.get("coordinate_width")
        coord_height = meta.get("coordinate_height")
        scale = meta.get("scale")
        return {
            "mime_type": mime_type,
            "source": meta.get("source", ""),
            "width": int(width) if isinstance(width, (int, float)) else 0,
            "height": int(height) if isinstance(height, (int, float)) else 0,
            "coordinate_width": (
                int(coord_width)
                if isinstance(coord_width, (int, float))
                else int(width)
                if isinstance(width, (int, float))
                else 0
            ),
            "coordinate_height": (
                int(coord_height)
                if isinstance(coord_height, (int, float))
                else int(height)
                if isinstance(height, (int, float))
                else 0
            ),
            "scale": float(scale) if isinstance(scale, (int, float)) else None,
            "data": data,
            "cropped_to_window": bool(meta.get("cropped_to_window", False)),
            "window_title": meta.get("window_title"),
            "format": meta.get("format", "png"),
        }

    # -- read-only operations --------------------------------------------

    def doctor(self, *, token: CancelToken | None = None) -> dict[str, object]:
        """Raw doctor result (``DoctorReport``) + synthesized ``readiness.ready``."""
        self._ensure_live()
        result = self._call_tool("doctor", {}, token=token)
        structured = self._structured(result)
        doctor: dict[str, object] = dict(structured)
        readiness_raw = structured.get("readiness")
        readiness: dict[str, object] = (
            dict(readiness_raw) if isinstance(readiness_raw, dict) else {}
        )
        blockers = readiness.get("blockers")
        readiness["ready"] = (
            isinstance(blockers, list)
            and not blockers
            and all(readiness.get(flag) is True for flag in _DOCTOR_READY_FLAGS)
        )
        doctor["readiness"] = readiness
        if not isinstance(doctor.get("capabilities"), dict):
            doctor["capabilities"] = {}
        return doctor

    def list_windows(self, *, token: CancelToken | None = None) -> list[WindowInfo]:
        self._ensure_live()
        result = self._call_tool("list_windows", {}, token=token)
        structured = self._structured(result)
        error = structured.get("error")
        if isinstance(error, str) and error:
            raise DesktopError("backend_error", f"list_windows failed: {error}")
        windows_raw = structured.get("windows")
        if not isinstance(windows_raw, list):
            raise DesktopError(
                "desktop_protocol",
                "list_windows returned no windows list",
            )
        windows: list[WindowInfo] = []
        for item in windows_raw:
            if not isinstance(item, dict):
                raise DesktopError(
                    "desktop_protocol",
                    f"list_windows returned a non-object window: {item!r}",
                )
            windows.append(_window_from_raw(cast("dict[str, object]", item)))
        return windows

    def focused_window(self, *, token: CancelToken | None = None) -> WindowInfo | None:
        self._ensure_live()
        result = self._call_tool("focused_window", {}, token=token)
        structured = self._structured(result)
        error = structured.get("error")
        if isinstance(error, str) and error:
            raise DesktopError("backend_error", f"focused_window failed: {error}")
        focused = structured.get("focused_window")
        if focused is None:
            return None
        if not isinstance(focused, dict):
            raise DesktopError(
                "desktop_protocol",
                f"focused_window returned a non-object window: {focused!r}",
            )
        return _window_from_raw(cast("dict[str, object]", focused))

    def _read_spill_file(
        self, path: str, token: CancelToken | None = None
    ) -> list[dict[str, object]] | None:
        """Read a CUL tree spill file (same-machine local path).

        The path comes from the pinned local backend's response, but it
        is still validated: it must be a ``.json`` file inside the CUL
        trees directory under the current ``XDG_RUNTIME_DIR`` (the only
        place the backend writes spills), and it must parse as a JSON
        array of node dicts. Anything else returns None (the caller
        falls back to get_tree_page). Size-capped: a spill is tens of
        KB; anything over _SPILL_MAX_BYTES is refused.

        Split boundary (§9.3 fix-pass): a confined worker has NO grant
        on the trees directory, so the direct read fails and the tree
        stayed truncated on owner-live. With a broker client the spill
        is read back through ``broker.cul_spill_read`` instead — only
        the basename crosses the seam, and the broker serves only a
        name it recorded from this handle's own CUL answers. Any relay
        failure returns None: the caller degrades to paging and keeps
        ``truncated=True`` honestly.
        """
        if self._broker_client is not None:
            return self._read_spill_via_broker(path, token)
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "")
        if not runtime_dir:
            return None
        trees_dir = os.path.realpath(os.path.join(runtime_dir, "computer-use-linux", "trees"))
        try:
            if not os.path.isabs(path) or not path.endswith(".json"):
                return None
            resolved = os.path.realpath(path)
            if os.path.commonpath([resolved, trees_dir]) != trees_dir:
                return None
            rel = os.path.relpath(resolved, trees_dir)
            pinned = _read_pinned_spill(trees_dir, tuple(rel.split(os.sep)))
            if pinned is None:
                return None
            data = json.loads(pinned[0].decode("utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return None
        if not isinstance(data, list):
            return None
        # Flatten: the file holds raw compact nodes (text as a dict);
        # the merge below expects the flat shape, like the inline list.
        nodes = [
            _flatten_node(cast("dict[str, object]", item))
            for item in data
            if isinstance(item, dict)
        ]
        return nodes or None

    def _read_spill_via_broker(
        self, path: str, token: CancelToken | None
    ) -> list[dict[str, object]] | None:
        """Broker relay half of _read_spill_file (see its docstring)."""
        assert self._broker_client is not None
        name = os.path.basename(path)
        if ".." in name or not SPILL_NAME_RE.match(name):
            return None
        with self._state_lock:
            handle_id, generation = self._broker_handle_id, self._broker_generation
        if handle_id is None or generation is None:
            return None
        timeout_s = 10.0
        if token is not None:
            timeout_s = max(min(timeout_s, token.remaining_s), 0.1)
        try:
            result = self._broker_client.request(
                BrokerCapability.CUL_SPILL_READ,
                {
                    "handle_id": handle_id,
                    "generation": generation,
                    "spill_name": name,
                },
                timeout_s=timeout_s,
            )
        except (BrokerUnavailable, BrokerRemoteError):
            return None
        data = result.get("nodes")
        if not isinstance(data, list):
            return None
        nodes = [
            _flatten_node(cast("dict[str, object]", item))
            for item in data
            if isinstance(item, dict)
        ]
        return nodes or None

    def _page_tree(
        self, snapshot_id: str, offset: int, token: CancelToken | None
    ) -> tuple[list[dict[str, object]], bool]:
        """Page the cached snapshot from ``offset``; returns (nodes, ended).

        ``ended`` is True when a page came back empty (the cached tree
        is exhausted). Bounded by _TREE_PAGE_MAX_PAGES /
        _TREE_PAGE_MAX_NODES, so a misbehaving backend cannot loop the
        daemon. Any page error ends paging early with ended=False
        (incomplete, honest).
        """
        nodes: list[dict[str, object]] = []
        current = offset
        for _ in range(_TREE_PAGE_MAX_PAGES):
            try:
                result = self._call_tool(
                    "get_tree_page",
                    {
                        "snapshot_id": snapshot_id,
                        "offset": current,
                        "interactive_only": False,
                    },
                    token=token,
                )
                structured = self._structured(result)
            except DesktopError:
                return nodes, False
            page_raw = structured.get("accessibility_tree")
            if page_raw is None:
                page_raw = structured.get("nodes")
            page: list[dict[str, object]] = []
            if isinstance(page_raw, list):
                for item in page_raw:
                    if isinstance(item, dict):
                        page.append(_flatten_node(cast("dict[str, object]", item)))
            if not page:
                return nodes, True
            nodes.extend(page)
            current += len(page)
            if len(nodes) >= _TREE_PAGE_MAX_NODES:
                return nodes, False
        return nodes, False

    def _fetch_full_tree(
        self,
        structured: dict[str, object],
        nodes_flat: list[dict[str, object]],
        token: CancelToken | None,
    ) -> tuple[list[dict[str, object]], bool]:
        """Complete a truncated tree: spill file first, else get_tree_page.

        Returns (nodes, complete). ``complete`` is True only when the
        returned list holds the whole compacted tree (the spill file is
        the whole tree by construction, or paging ended on an empty
        page) — it proves only the TRANSFER (all collected nodes
        arrived), never the walk: the caller ORs it with the latched
        walk flag (Codex #213 wave 12, P1 4790338019), so a successful
        fetch never clears walk incompleteness. On any failure the
        inline list is returned unchanged with complete=False — the
        caller keeps ``truncated=True`` rather than silently claiming
        completeness.
        """
        spill = structured.get("accessibility_tree_spill")
        spill_total: int | None = None
        spill_path: str | None = None
        if isinstance(spill, dict):
            total_raw = spill.get("node_count")
            if isinstance(total_raw, int) and not isinstance(total_raw, bool):
                spill_total = total_raw
            path_raw = spill.get("path")
            if isinstance(path_raw, str) and path_raw:
                spill_path = path_raw
        if spill_path is not None:
            spilled = self._read_spill_file(spill_path, token)
            if spilled is not None and len(spilled) > len(nodes_flat):
                merged = _merge_nodes_by_index(nodes_flat, spilled)
                complete = spill_total is None or len(merged) >= spill_total
                return merged, complete
        snapshot = structured.get("snapshot_id")
        if isinstance(snapshot, str) and snapshot:
            paged, ended = self._page_tree(snapshot, len(nodes_flat), token)
            if paged:
                return _merge_nodes_by_index(nodes_flat, paged), ended
            if ended:
                # Nothing past the inline head: the inline list already
                # holds the whole compacted tree.
                return nodes_flat, True
        return nodes_flat, False

    def get_app_state(
        self,
        *,
        app_id: str | None = None,
        pid: int | None = None,
        window_id: int | None = None,
        include_screenshot: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        """Normalized app state (``WindowInfo``/``TreeNode`` objects).

        CUL nests ``text``/``value`` (see the module docstring), so each
        node is flattened first and then normalized with
        ``_node_from_raw``; the window goes through ``_window_from_raw``.
        ``screenshot`` is present only when requested AND captured (an
        unfocused target reports ``screenshot_error`` and no screenshot
        — the tree still returns). Text-ish nodes are enriched with
        the true AT-SPI role enum (see ``_enrich_password_roles``):
        a node whose enum says PASSWORD_TEXT gets role "password
        text" even when the tree name does not say so. If that
        enrichment cannot be completed for a text-ish node, the call
        is refused with ``password_role_unverified`` instead of
        returning a tree whose password-ness is unknown.
        """
        self._ensure_live()
        if app_id is None and pid is None and window_id is None:
            raise DesktopError(
                "invalid_params",
                "get_app_state requires app_id, pid or window_id",
            )
        arguments: dict[str, object] = {
            "max_nodes": _GET_APP_STATE_MAX_NODES,
            "max_depth": _GET_APP_STATE_MAX_DEPTH,
            "max_tree_bytes": MAX_TREE_BYTES,
            "include_screenshot": include_screenshot,
        }
        if app_id is not None:
            arguments["app_id"] = app_id
        if pid is not None:
            arguments["pid"] = pid
        if window_id is not None:
            arguments["window_id"] = window_id
        result = self._call_tool("get_app_state", arguments, token=token)
        structured = self._structured(result)
        nodes_raw = structured.get("accessibility_tree")
        nodes_flat: list[dict[str, object]] = []
        if isinstance(nodes_raw, list):
            for item in nodes_raw:
                if isinstance(item, dict):
                    nodes_flat.append(_flatten_node(cast("dict[str, object]", item)))
        node_count_raw = structured.get("accessibility_tree_raw_count")
        raw_count = (
            int(node_count_raw)
            if isinstance(node_count_raw, int) and not isinstance(node_count_raw, bool)
            else len(nodes_flat)
        )
        # Codex #213 wave 12, P1 4790338019: the walk flag and the
        # transfer flag are different kinds of incompleteness (DOT
        # 2026-12-03 20:41). accessibility_tree_truncated says the AT-SPI
        # walk itself stopped early (a branch was dropped); a successful
        # spill/page fetch proves only that all COLLECTED nodes arrived
        # — it must never clear the walk signal. Latch the walk flag
        # before the fetch; the final flag is the OR of the two.
        walk_truncated = bool(structured.get("accessibility_tree_truncated", False))
        inline_truncated = (
            walk_truncated
            or bool(structured.get("accessibility_tree_partial", False))
            or raw_count > len(nodes_flat)
        )
        truncated = inline_truncated
        if inline_truncated:
            # The inline list is only the head of the compacted tree
            # (live 2026-12-02: 97 of 119; the textbox lives in the
            # tail, so _typed_text_confirmed could never confirm and
            # A13/A18 failed before any dialog). Fetch the full
            # compacted tree — spill file first, else get_tree_page.
            nodes_flat, complete = self._fetch_full_tree(structured, nodes_flat, token)
            truncated = walk_truncated or not complete
        _recompute_depths(nodes_flat)
        nodes: list[TreeNode] = [_node_from_raw(item) for item in nodes_flat]
        if not self._enrich_password_roles(nodes, token):
            # Fail-closed: the AT-SPI bus was unavailable, or a role
            # lookup failed, so at least one text-ish node may be a
            # password field whose enum could not be read — and the
            # service's pre-dispatch password check keys on the role
            # NAME this tree carries. An unverified tree must never
            # reach a control decision as if it were verified.
            raise DesktopError(
                "password_role_unverified",
                "AT-SPI password-role enrichment failed: a text field "
                "in this tree could not be checked for PASSWORD_TEXT, "
                "so the tree cannot be trusted for control decisions; "
                "observe the app again once the AT-SPI bus answers",
            )
        window_raw = structured.get("window_context")
        window: WindowInfo | None = (
            _window_from_raw(cast("dict[str, object]", window_raw))
            if isinstance(window_raw, dict)
            else None
        )
        node_count = len(nodes)
        snapshot_id = structured.get("snapshot_id")
        state_app_id: str | None = window.app_id if window is not None else app_id
        message = structured.get("message")
        state: dict[str, object] = {
            "snapshot_id": snapshot_id if isinstance(snapshot_id, str) else "",
            "app_id": state_app_id,
            "window": window,
            "nodes": nodes,
            "node_count": node_count,
            "truncated": truncated,
            "tree_scoped": bool(structured.get("tree_scoped", False)),
            "backend": structured.get("backend", ""),
            "message": message if isinstance(message, str) else "",
        }
        if include_screenshot:
            summary = structured.get("screenshot")
            if isinstance(summary, dict):
                image = self._image_block(result)
                if image is None:
                    raise DesktopError(
                        "screenshot_failed",
                        "get_app_state reported a screenshot but returned no image data",
                    )
                data, mime = image
                summary_mime = summary.get("mime_type")
                state["screenshot"] = self._screenshot_dict(
                    cast("dict[str, object]", summary),
                    data=data,
                    mime_type=(
                        summary_mime if isinstance(summary_mime, str) and summary_mime else mime
                    ),
                )
        return state

    # -- control operations ----------------------------------------------

    def activate_window(
        self, *, window_id: int, token: CancelToken | None = None
    ) -> dict[str, object]:
        """MCP ``activate_window``; no input is sent, so route is ``"none"``."""
        self._ensure_live()
        result = self._call_tool("activate_window", {"window_id": window_id}, token=token)
        structured = self._structured(result)
        message = structured.get("message")
        if not isinstance(message, str) or not message:
            error = structured.get("error")
            message = error if isinstance(error, str) else ""
        return {
            "ok": bool(structured.get("ok", False)),
            "route": "none",
            "message": message,
            "snapshot_id": None,
        }

    def click_element(
        self, *, element_index: int, snapshot_id: str, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Semantic AT-SPI click (the tool invokes the element's primary action)."""
        self._ensure_live()
        result = self._call_tool(
            "click",
            {"element_index": element_index, "snapshot_id": snapshot_id},
            token=token,
        )
        return self._action_result(self._structured(result))

    def set_value(
        self,
        *,
        element_index: int,
        snapshot_id: str,
        text: str,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        """Semantic AT-SPI set; ``verified`` is the exact-readback flag.

        The tool result carries ``verified`` top-level (``None`` for
        numeric Value sets and early failures, where no readback
        applies); it is passed through untouched — the service treats
        anything other than ``True`` as unverified.
        """
        self._ensure_live()
        result = self._call_tool(
            "set_value",
            {"element_index": element_index, "snapshot_id": snapshot_id, "value": text},
            token=token,
        )
        structured = self._structured(result)
        verified_raw = structured.get("verified")
        verified = verified_raw if isinstance(verified_raw, bool) else None
        return self._action_result(structured, verified=verified)

    def type_text_focused(
        self, *, text: str, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Portal (or AT-SPI fallback) text input into the focused window.

        ``delivery="focus"`` is pinned explicitly: the default would
        also be ``focus`` without an element/browser_tab target, but
        the background first-call notice path must never apply here.
        """
        self._ensure_live()
        arguments: dict[str, object] = {"text": text, "delivery": "focus"}
        if window_id is not None:
            arguments["window_id"] = window_id
        result = self._call_tool("type_text", arguments, token=token)
        return self._action_result(self._structured(result))

    def press_key(
        self, *, key: str, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Portal-chord key press (``delivery="focus"``, pinned)."""
        self._ensure_live()
        arguments: dict[str, object] = {"key": key, "delivery": "focus"}
        if window_id is not None:
            arguments["window_id"] = window_id
        result = self._call_tool("press_key", arguments, token=token)
        return self._action_result(self._structured(result))

    def click_at(
        self, *, x: int, y: int, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        """Coordinate click in ``capture`` space (screen pixels).

        ``coordinate_space="capture"`` is the coordinate space itself
        (raw screenshot capture pixels = ``coordinate_width`` /
        ``coordinate_height`` space); the enum has no ``"screen"``
        value (``server.rs:5876``: only ``capture`` and ``atspi``).
        """
        self._ensure_live()
        arguments: dict[str, object] = {
            "x": x,
            "y": y,
            "coordinate_space": "capture",
        }
        if window_id is not None:
            arguments["window_id"] = window_id
        result = self._call_tool("click", arguments, token=token)
        return self._action_result(self._structured(result))

    def screenshot(
        self,
        *,
        window_id: int | None = None,
        full_screen: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        """Window-targeted (or full-desktop) screenshot.

        The ``screenshot`` tool returns NO ``structuredContent``: the
        metadata is a JSON caption in the text block and the bytes are
        the image block. ``raise_window=false`` is passed explicitly:
        a read-only screenshot must never raise/activate the target
        window — that is a control action and belongs on the control
        path (allowlist + grant + mandatory indicator + effect
        record). A targeted screenshot of a window that is not already
        focused (or is hidden/minimized) is therefore refused with the
        typed ``window_not_focused`` error; raise it through the
        control path first (``activate_window``) and retry. CUL's
        default is ``raise_window=true`` (``server.rs``
        ``resolve_screenshot_window``), which is what used to make
        this observe-family call activate windows.
        """
        self._ensure_live()
        arguments: dict[str, object] = {"full_screen": full_screen, "raise_window": False}
        if window_id is not None:
            arguments["window_id"] = window_id
        try:
            result = self._call_tool("screenshot", arguments, token=token)
        except DesktopError as exc:
            detail = str(exc)
            if exc.code == "backend_error" and (
                "raise_window=false requires" in detail or "hidden or minimized" in detail
            ):
                raise DesktopError(
                    "window_not_focused",
                    "screenshot refused: the target window is not focused "
                    "(raise it through the control path first): " + detail,
                ) from exc
            raise
        caption = self._structured(result)
        image = self._image_block(result)
        if image is None:
            raise DesktopError(
                "screenshot_failed",
                "screenshot tool returned no image data",
            )
        data, mime = image
        return self._screenshot_dict(caption, data=data, mime_type=mime)

    # -- indicator (extension D-Bus; no MCP tool exists for it) ----------

    def _a11y_bus_address_for(self, token: CancelToken | None) -> str | None:
        """Address of the AT-SPI bus (``org.a11y.Bus.GetAddress``), cached.

        Best-effort: None on any failure when no address is cached
        (the caller — ``_enrich_password_roles`` — then reports the
        tree unverified and ``get_app_state`` refuses it, rather than
        trusting the reported role names). A failed lookup is NOT
        retried: the backend lives for one run, and a fresh run
        re-tries. A failed probe returns the cached address when a
        parallel probe already retrieved one.
        """
        with self._state_lock:
            if self._a11y_bus_address_tried:
                return self._a11y_bus_address
        if self._broker_client is not None:
            address: str | None = None
            try:
                result = self._broker_client.request(
                    BrokerCapability.GDBUS,
                    {"command": "atspi_bus_address"},
                    timeout_s=max(self._dbus_timeout_for(token), 0.1),
                )
                raw = result.get("address")
                if isinstance(raw, str) and raw.startswith("unix:"):
                    address = raw
            except (BrokerUnavailable, BrokerRemoteError):
                address = None
            with self._state_lock:
                if address is not None or self._a11y_bus_address is None:
                    self._a11y_bus_address = address
                self._a11y_bus_address_tried = True
                return self._a11y_bus_address
        # The tried flag is set only AFTER the probe finishes (audit
        # E03-T10 finding #4): setting it before the probe let a
        # second parallel caller read None and report a false
        # password_role_unverified. A concurrent caller probes again
        # instead of trusting a half-finished lookup; the probe is an
        # idempotent read, so the duplicate work is harmless. A failed
        # lookup is still never retried: the flag is set on every exit.
        # The lock is held only for the flag check/set, never across
        # the gdbus call, so stop()/spawn() stay unblocked.
        address = None
        try:
            # Read helper (Codex #213 wave 6, P2 4781425017): the AT-SPI
            # bus address is needed for password-role enrichment on
            # every get_app_state, including reads from a non-Wayland
            # session — the read env, never the gated control env.
            env = desktop_subprocess_env_for_read(self.config)
            timeout_s = self._dbus_timeout_for(token)
            completed = subprocess.run(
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
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
            )
            if completed.returncode == 0:
                try:
                    parsed = _parse_gdbus_string(completed.stdout)
                except DesktopError:
                    parsed = None
                if parsed is not None and parsed.startswith("unix:"):
                    address = parsed
        except (DesktopError, FileNotFoundError, subprocess.TimeoutExpired, OSError):
            address = None
        finally:
            with self._state_lock:
                # Gemini review on PR #312 (78ccd9f9): a failing
                # concurrent probe must never clobber an address a
                # parallel probe already retrieved — the unconditional
                # write let a late TimeoutExpired turn a good cached
                # address into None for the rest of the backend life
                # (tried=True means no retry). A failure only writes
                # when nothing is cached yet.
                if address is not None or self._a11y_bus_address is None:
                    self._a11y_bus_address = address
                self._a11y_bus_address_tried = True
                # Gemini review round 2 on PR #312 (036a6ff5): return
                # the cached value, not the local probe result — a
                # failing concurrent probe must not report None to its
                # caller when a parallel probe already cached a good
                # address (false password_role_unverified for that one
                # request). A failure with nothing cached still
                # returns None.
                address = self._a11y_bus_address
        return address

    def _atspi_role(self, address: str, object_ref: str, token: CancelToken | None) -> int | None:
        """AT-SPI role ENUM of one node, via ``Accessible.GetRole``.

        ``object_ref`` is ``"<bus>/<path>"``. None on any failure
        (bus gone, node gone, timeout): the caller treats the node as
        unverified — it must NOT keep the reported role as if the enum
        had confirmed it.
        """
        # object_ref is ":bus/path"; partition() consumes the "/",
        # so rebuild the object path with its leading slash (gdbus
        # rejects "org/..." as "not a valid object path").
        if self._broker_client is not None:
            try:
                result = self._broker_client.request(
                    BrokerCapability.GDBUS,
                    {"command": "atspi_role", "object_ref": object_ref},
                    timeout_s=max(min(self._dbus_timeout_for(token), _ATSPI_ROLE_TIMEOUT_S), 0.1),
                )
            except (BrokerUnavailable, BrokerRemoteError):
                return None
            role = result.get("role")
            return role if isinstance(role, int) and not isinstance(role, bool) else None
        bus, _, rest = object_ref.partition("/")
        if not bus or not rest:
            return None
        path = "/" + rest
        try:
            # Read helper (Codex #213 wave 6, P2 4781425017): same as
            # _a11y_bus_address_for — the read env, never the gated
            # control env.
            env = desktop_subprocess_env_for_read(self.config)
        except DesktopError:
            return None
        timeout_s = min(self._dbus_timeout_for(token), _ATSPI_ROLE_TIMEOUT_S)
        try:
            completed = subprocess.run(
                [
                    "gdbus",
                    "call",
                    "--address",
                    address,
                    "--dest",
                    bus,
                    "--object-path",
                    path,
                    "--method",
                    f"{_ATSPI_ACCESSIBLE_INTERFACE}.GetRole",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return None
        if completed.returncode != 0:
            return None
        match = re.search(r"\(uint32 (\d+),\)", completed.stdout)
        if match is None:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None

    def _enrich_password_roles(self, nodes: list[TreeNode], token: CancelToken | None) -> bool:
        """Rewrite ``role`` to "password text" where the AT-SPI enum says so.

        The tree CUL reports USUALLY names a password field already
        (GTK4's Gtk.PasswordEntry reports "password text"), but a
        toolkit may hide the password-ness in the role NAME while
        the AT-SPI role ENUM says PASSWORD_TEXT — and the service's
        pre-dispatch ``password_field`` refusal (the only layer
        stopping set_value from WRITING into a password field: CUL's
        set_value writes and only reports "unverifiable",
        atspi_tree.rs:1098) keys on the name. The enum is the ground
        truth (Atspi.Role.PASSWORD_TEXT == 40, verified live
        2026-12-02); a node whose role NAME already says "password
        text" is left alone. Only editable nodes are queried (in
        practice 1-2 per tree), so the extra gdbus calls cost
        ~10-30 ms each.

        Candidates are the nodes the SERVICE calls editable
        (``_is_editable_node``: an editable role, or the "editable"
        state) — not just the three roles this file used to check
        (Codex #213 wave 3, P1 4765426188): a node editable by role
        ("editable text" / "text field" / ...) or by state, whose enum
        was never read, could be a password field the tree hides.

        Returns True only when EVERY editable node had its enum
        positively read (password or not). Returns False when the
        enrichment could not be completed for at least one editable
        node — the AT-SPI bus address could not be obtained, a
        ``GetRole`` lookup failed, or the node carries no
        ``object_ref`` to check at all (a no-ref editable node is
        refused outright: it cannot be proven not-a-password) — and
        the caller (``get_app_state``) must then refuse the tree:
        an unknown password-role is a refusal, never permission.
        """
        candidates = [node for node in nodes if _is_editable_node(node)]
        if not candidates:
            return True
        # A no-ref editable node cannot be enum-checked at all — refuse
        # outright rather than returning True as if it were verified.
        if any(node.object_ref is None for node in candidates):
            return False
        address = self._a11y_bus_address_for(token)
        if address is None:
            return False
        for node in candidates:
            ref = node.object_ref
            if ref is None:
                continue
            # Codex #213 wave 10, P2 4786068908: the result is
            # all-or-nothing (get_app_state refuses the whole tree on
            # False), so a first unverified role ends the loop — every
            # further iteration only spawns another gdbus for a decided
            # outcome. Likewise an exhausted token spawns with timeout
            # 0.0 (subprocess.run still forks+execs) — check before
            # spawning, never after the outcome is decided. The
            # fail-closed outcome is unchanged (False either way).
            if token is not None and token.remaining_s <= 0:
                return False
            role = self._atspi_role(address, ref, token)
            if role is None:
                return False
            if role == _ATSPI_PASSWORD_ROLE:
                node.role = PASSWORD_ROLE
        return True

    def announce_indicator(self, *, tool: str, token: CancelToken | None = None) -> None:
        """Pre-dispatch pill announce (§9.3): agent + tool only.

        Broker path: closed ``indicator_announce`` gdbus enum command
        (broker validates the tool, agent from its own config, sends
        the datagram to the upstream indicator helper). Direct path:
        same datagram from here, runtime dir from the gated control
        env. Any failure is indicator_unavailable — the service
        refuses before dispatch, never runs unindicated.
        """
        if token is not None:
            token.check()
        if self._broker_client is not None:
            try:
                self._broker_client.request(
                    BrokerCapability.GDBUS,
                    {"command": "indicator_announce", "tool": tool},
                    timeout_s=max(self._dbus_timeout_for(token), 0.1),
                )
            except (BrokerUnavailable, BrokerRemoteError) as exc:
                raise DesktopError(
                    "indicator_unavailable", f"indicator announce failed: {exc}"
                ) from exc
            return
        try:
            env = desktop_subprocess_env(self.config)
        except DesktopError as exc:
            raise DesktopError(
                "indicator_unavailable", f"indicator announce failed: {exc}"
            ) from exc
        runtime_dir = env.get("XDG_RUNTIME_DIR", "")
        if not runtime_dir:
            raise DesktopError(
                "indicator_unavailable",
                "indicator announce failed: XDG_RUNTIME_DIR is not set",
            )
        send_indicator_announce(
            Path(runtime_dir),
            agent=self.config.client_name,
            tool=tool,
            # Fresh session: start the helper before the announce
            # (Codex #542 P1), sibling of the pinned CUL binary.
            helper_binary=self.config.binary.parent / INDICATOR_HELPER_BINARY_NAME,
            env=env,
        )

    def get_indicator_state(self, *, token: CancelToken | None = None) -> dict[str, object]:
        """Parsed ``GetIndicatorState`` JSON from the extension D-Bus interface.

        ``gdbus call --session --dest dev.avifenesh.ComputerUseLinux.WindowControl
        --object-path /dev/avifenesh/ComputerUseLinux/WindowControl
        --method dev.avifenesh.ComputerUseLinux.WindowControl.GetIndicatorState``
        returns ``('{"visible":..., ...}',)``; the JSON string is parsed
        out of the tuple. Any failure is ``indicator_unavailable`` (the
        service maps every exception here to that code).
        """
        if token is not None:
            try:
                token.check()
            except RequestTimeoutError:
                raise
        if self._broker_client is not None:
            try:
                result = self._broker_client.request(
                    BrokerCapability.GDBUS,
                    {"command": "indicator_state"},
                    timeout_s=max(self._dbus_timeout_for(token), 0.1),
                )
            except (BrokerUnavailable, BrokerRemoteError) as exc:
                raise DesktopError(
                    "indicator_unavailable",
                    f"GNOME Shell extension indicator is not reachable: {exc}",
                ) from exc
            state = result.get("state")
            if not isinstance(state, dict):
                raise DesktopError(
                    "indicator_unavailable",
                    "GetIndicatorState returned a non-object result",
                )
            return state
        try:
            # Control-path mechanism (pre-call check + sampler): the
            # gated env stays — the indicator gates control, and a
            # control call from a non-Wayland session is refused
            # before this is ever read (service _backend_for).
            env = desktop_subprocess_env(self.config)
        except DesktopError as exc:
            raise DesktopError(
                "indicator_unavailable",
                f"GNOME Shell extension indicator is not reachable: {exc}",
            ) from exc
        timeout_s = self._dbus_timeout_for(token)
        try:
            completed = subprocess.run(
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
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
            )
        except FileNotFoundError as exc:
            raise DesktopError(
                "indicator_unavailable",
                f"gdbus is not available: {exc}",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise DesktopError(
                "indicator_unavailable",
                f"GetIndicatorState timed out after {timeout_s:.1f}s",
            ) from exc
        except OSError as exc:
            raise DesktopError(
                "indicator_unavailable",
                f"GetIndicatorState failed: {exc}",
            ) from exc
        if completed.returncode != 0:
            raise DesktopError(
                "indicator_unavailable",
                "GetIndicatorState failed: "
                f"{completed.stderr.strip()[:300] or completed.stdout.strip()[:300]}",
            )
        try:
            inner = _parse_gdbus_string(completed.stdout)
            parsed = json.loads(inner)
        except (DesktopError, json.JSONDecodeError) as exc:
            raise DesktopError(
                "indicator_unavailable",
                f"GetIndicatorState returned unparsable output: {exc}",
            ) from exc
        if not isinstance(parsed, dict):
            raise DesktopError(
                "indicator_unavailable",
                "GetIndicatorState returned a non-object result",
            )
        return cast("dict[str, object]", parsed)


__all__ = ["CulMcpBackend"]
