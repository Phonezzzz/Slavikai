"""Hybrid DesktopBackend (E03-T10, ADR-0013 §6 + schema rev.3 §6).

Unit tests run everywhere (fake backend, no CUL, no GUI session);
daemon integration tests run a real daemon socket with the fake
backend injected; host-only tests (``A1``-``A19``) need a live CUL
subprocess in a Wayland session and are skipped unless
``SLAVIK_DESKTOP_HOST_TESTS=1`` — the input-sending ones additionally
need the owner live at the screen (``SLAVIK_DESKTOP_OWNER_LIVE=1``)
and state the exact dialog action in their docstring.

Pattern: ``tests/test_host_bridge_systemd.py`` (T09 §6) — unit tests
without a session + integration tests on a live daemon.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from core.bridge_effect_recorder import _PARAM_FIELDS, BridgeEffectRecorder
from host_bridge import client
from host_bridge import desktop as desktop_module
from host_bridge.cul_mcp import CulMcpBackend
from host_bridge.daemon import HostBridgeDaemon
from host_bridge.desktop import (
    _DOCTOR_RESERVATION_KEY,
    _GC_STARTUP_SCAN_LIMIT,
    _LIST_WINDOW_APP_ID_CHARS,
    _LIST_WINDOW_TITLE_CHARS,
    BACKEND_IDLE_TTL_S,
    CUL_PINNED_SHA256,
    DEFAULT_ELEVATION_APP_IDS,
    DESKTOP_POLICY_CONTROL,
    DESKTOP_POLICY_OBSERVE,
    DOCTOR_CACHE_TTL_S,
    DOCTOR_PROBE_TIMEOUT_S,
    MAX_LIST_WINDOWS,
    MAX_LIVE_BACKENDS,
    SCREENSHOT_TTL_S,
    DesktopConfig,
    DesktopError,
    HostDesktopService,
    TreeNode,
    WindowInfo,
    _is_password_node,
    _read_capture_windows,
    _route_from_message,
    _window_from_raw,
    _windowed_frame_refusal,
    build_desktop_service,
    desktop_policy_class,
    desktop_subprocess_env,
    send_indicator_announce,
)
from host_bridge.effect import EffectEmitter
from host_bridge.fs import CancelToken, FsError, HostFsService, Root, RootsRegistry
from host_bridge.protocol import (
    DESKTOP_CONTROL_CAPABILITIES,
    DESKTOP_OBSERVE_CAPABILITIES,
    MAX_FRAME_BYTES,
    BridgeConfigError,
    BridgeProtocolError,
    RequestTimeoutError,
    encode_success,
)

HOST_TESTS = os.environ.get("SLAVIK_DESKTOP_HOST_TESTS") == "1"
OWNER_LIVE = os.environ.get("SLAVIK_DESKTOP_OWNER_LIVE") == "1"

EDITOR_APP_ID = "org.gnome.TextEditor"
# The .deb installs com.microsoft.VSCode.desktop, so the window's
# app_id is com.microsoft.VSCode.desktop and the bare id the service
# compares against the allowlist is com.microsoft.VSCode. The old
# "code" value never matched, so every control op on a VS Code window
# was refused with not_allowlisted (probe 2026-12-02).
VSCODE_APP_ID = "com.microsoft.VSCode"


def _token(seconds: float = 30.0) -> CancelToken:
    return CancelToken(deadline=time.monotonic() + seconds, request_id="test-1")


@pytest.fixture(autouse=True)
def _fast_indicator_announce(monkeypatch: pytest.MonkeyPatch) -> None:
    # Production dwell/timeout are human-scale (0.3 s / 2 s); the
    # suite exercises hundreds of control calls, so shrink both —
    # the dedicated dwell test restores the production values.
    monkeypatch.setattr(desktop_module, "INDICATOR_ANNOUNCE_DWELL_S", 0.01)
    monkeypatch.setattr(desktop_module, "INDICATOR_ANNOUNCE_TIMEOUT_S", 0.3)


def _window(**overrides: object) -> WindowInfo:
    values: dict[str, object] = {
        "window_id": 1,
        "app_id": EDITOR_APP_ID,
        "title": "Untitled 1 — Text Editor",
        "bounds": {"x": 0, "y": 0, "width": 2560, "height": 1440},
        "client_type": "wayland",
        "backend": "atspi",
        "focused": True,
        "hidden": False,
        "pid": 1234,
        "wm_class": EDITOR_APP_ID,
    }
    values.update(overrides)
    return WindowInfo(**values)  # type: ignore[arg-type]


def _tree_nodes(*, password_focused: bool = False, visual_only: bool = False) -> list[TreeNode]:
    if visual_only:
        # E2: window + menu chrome only, no content controls.
        return [
            TreeNode(
                index=0,
                role="frame",
                name="Text Editor",
                bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            ),
            TreeNode(
                index=7,
                role="menu bar",
                bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            ),
        ]
    if password_focused:
        return [
            TreeNode(
                index=0,
                role="frame",
                name="Login",
                bounds={"x": 0, "y": 0, "width": 800, "height": 600},
                object_ref=":1.1/org/test/frame-0",
            ),
            TreeNode(
                index=5,
                role="password text",
                name="Password",
                states=("focused", "editable"),
                bounds={"x": 100, "y": 100, "width": 400, "height": 40},
                object_ref=":1.1/org/test/password-5",
            ),
        ]
    return [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello",
            caret_offset=5,
            object_ref=":1.1/org/test/text-5",
            # Fixture models a PrimaryAction-invokable node: the click
            # tests need a click-equivalent first action. A real GTK
            # text box's first action is "buffer.delete-line" (live
            # probe 2026-12-02) and would be refused with
            # no_atspi_action — see test_click_no_atspi_action_refused.
            actions=("click",),
        ),
        TreeNode(
            index=6,
            role="text",
            name="Second",
            states=("editable",),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="second",
            caret_offset=2,
            object_ref=":1.1/org/test/text-6",
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            object_ref=":1.1/org/test/menubar-7",
        ),
    ]


class FakeBackend:
    """Scripted normalized backend (stands in for CulMcpBackend).

    Records every call (method + kwargs) so tests can assert the
    service only ever observes the TARGET app (U9, gate 3) and the
    exact arguments it dispatches (U8 coordinate mapping). State
    transitions (``after_action_*``) model the desktop changing as a
    result of an action: the pre-dispatch read sees the old tree, the
    re-observation sees the new one.
    """

    def __init__(self) -> None:
        self.spawn_count = 0
        self.spawn_tokens: list[CancelToken | None] = []
        self.stopped = False
        # DOT [FINDING] P1 2026-12-07 21:21: whether the kill is
        # CONFIRMED (the tree died) or ran unconfirmed (the bounded
        # wait timed out with the tree alive). stop() returns it, like
        # CulMcpBackend.stop(). Tests flip it between calls to model
        # a tree that dies only after the first kill (a pending
        # SIGKILL taking effect), so a repeat STOP re-probes it.
        self.stop_confirmed: bool = True
        self.stop_calls: int = 0
        # Codex #213 wave 15, P2 4799999757: the daemon-timeout
        # backstop stops a run only when its own backend is mid-call.
        # Tests pin this flag to model a stuck / idle run backend.
        self.call_in_flight = False
        # DOT [FINDING] P2 2026-12-04 15:43, residual of wave 15 F4:
        # the backstop links the stop to the specific cancelled
        # request — the token of the call pinned as in flight here.
        self.call_in_flight_token: CancelToken | None = None
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.windows: list[WindowInfo] = [_window()]
        self.tree_nodes: list[TreeNode] = _tree_nodes()
        self.snapshot_id = "snap-1"
        self._snapshot_seq = 1
        self._cached_snapshot_id: str | None = None
        self.routes: dict[str, str] = {
            "click_element": "atspi",
            "set_value": "atspi",
            "click_at": "portal",
            "type_text_focused": "portal",
            "press_key": "portal",
            "activate_window": "none",
        }
        self.action_verified: bool | None = None
        self.doctor_result: dict[str, object] = {
            # CUL-faithful: a healthy real doctor always reports the
            # six can_* readiness flags (verified:
            # /tmp/cul-doctor-stage0.json). The observe/control split
            # (is_observe_available / is_control_available) reads them;
            # a doctor without them would report observe down.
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
        # Indicator state is a property (see below): a test that assigns
        # fake.indicator_state pins it explicitly (mismatch / unavailable
        # scenarios); the default models the real extension faithfully:
        # the pill is hidden until an event is emitted (the extension
        # auto-hides it 8 s after an event), and every emitting call
        # shows its own tool. Control ops, screenshot, and get_app_state
        # WITH a screenshot emit (CUL server.rs: get_app_state emits
        # only when captures); get_app_state WITHOUT a screenshot emits
        # nothing, so a pre-dispatch read leaves the previous pill in
        # place. A test that pins an explicit state overrides all of
        # this (see get_indicator_state).
        self._indicator_state: dict[str, object] | Exception = {
            "visible": False,
            "agent": "slavikai-desktop",
            "tool": "click",
            "text": "slavikai-desktop is using your computer",
            "point": None,
            "pointer": False,
            "focused_pid": 1234,
            "overview": False,
            "color": "#9b8cff",
        }
        self._indicator_state_explicit = False
        self._last_action_tool: str | None = None
        # Whether the pill is currently showing (set by an emitting
        # call; a pinned explicit state overrides it in
        # get_indicator_state).
        self._pill_visible: bool = False
        # Codex #213 wave 6, DEC-T11-F6-001: the real extension
        # auto-hides the pill 8 s after an event (extension.js), so the
        # fake hides it too, indicator_hide_after_s after the last
        # emission (default 8.0). A test that needs the pill gone
        # between two rapid same-op calls shortens it — that models
        # >8 s passing, not a different extension.
        self.indicator_hide_after_s: float = 8.0
        self._last_indicator_event_at: float | None = None
        # Codex #213 wave 6, P1 4781425030: the backend may report the
        # tree truncated (CUL spill/page fetch failed, or the service
        # caps) — get_app_state returns it so the service must refuse
        # focused input on it.
        self.tree_truncated: bool = False
        # Codex #213 wave 11, P1 4787993784: the backend may report the
        # tree unscoped to the requested window (CUL returns
        # tree_scoped=false for a whole-desktop tree) — get_app_state
        # returns it so the service must refuse control on it. The
        # default stays True: the real CUL scopes every service call
        # site, and the fake models that.
        self.tree_scoped: bool = True
        # Codex #213 wave 6, P2 4781425017: spawn() records whether the
        # read spawn path was used (for_read=True), and optionally
        # enforces the real Wayland gate (off by default: most tests
        # run without a session).
        self.spawn_read_flags: list[bool] = []
        self.enforce_wayland_gate: bool = False
        # CUL-faithful: the returned image is 1280x720, the coordinate
        # space is 2560x1440, scale is CUL's ScreenshotCapture.scale
        # (returned pixels per coordinate pixel = 0.5). Live logs:
        # full-desktop 2560x1440 -> 1920x1080 at scale 0.75; a window
        # crop is 1.0. The fake's screenshot() overrides
        # cropped_to_window per call (window-targeted + not full-screen
        # = crop), mirroring CUL.
        self.screenshot_fields: dict[str, object] = {
            "mime_type": "image/jpeg",
            "source": "xdg-desktop-portal",
            "width": 1280,
            "height": 720,
            "coordinate_width": 2560,
            "coordinate_height": 1440,
            "scale": 0.5,
            "data": b"fake-jpeg",
            "cropped_to_window": False,
            "window_title": "Untitled 1",
            "format": "jpeg",
        }
        # State transitions applied after an action call.
        self.after_action_tree: list[TreeNode] | None = None
        # Codex #213 wave 9, P1 4784432253: the post-action tree may
        # arrive truncated (spill/page read failed) — applied together
        # with after_action_tree so the re-observation sees it.
        self.after_action_truncated: bool = False
        # DOT [FINDING] 2026-12-03 19:18 (P1 follow-up): the post-action
        # tree may arrive UNSCOPED — applied together with
        # after_action_tree so the re-observation sees it.
        self.after_action_tree_scoped: bool | None = None
        self.after_action_snapshot_id: str | None = None
        self.after_action_window: WindowInfo | None = None
        # Extra fields merged into every action result (U9: a foreign
        # tree injected by the backend must be ignored by the service).
        self.action_extra: dict[str, object] = {}
        # Methods whose result omits the "route" key (U3: no route
        # means no success).
        self.omit_route: set[str] = set()
        # Block the next action call until set (cancel test): the
        # fake polls the token and raises RequestTimeoutError on cancel,
        # like the real backend killing the CUL tree.
        self.block_on: threading.Event | None = None
        # §9.3 announce: when True the helper never shows the pill
        # (broken/absent helper) — the service must refuse typed
        # before dispatch instead of running unindicated.
        self.announce_broken: bool = False

    @property
    def client_name(self) -> str:
        return "slavikai-desktop"

    def spawn(self, *, for_read: bool = False, token: CancelToken | None = None) -> None:
        # Codex #213 wave 6, P2 4781425017: the read spawn path
        # (for_read=True) bypasses the Wayland gate — AT-SPI reads need
        # neither the input path nor the portal — while the control
        # spawn stays gated. The gate is enforced only when a test opts
        # in (enforce_wayland_gate); the real CulMcpBackend enforces it
        # always via desktop_subprocess_env.
        self.spawn_count += 1
        self.spawn_read_flags.append(for_read)
        self.spawn_tokens.append(token)
        self.stopped = False
        if (
            self.enforce_wayland_gate
            and not for_read
            and os.environ.get("XDG_SESSION_TYPE") != "wayland"
        ):
            raise DesktopError(
                "desktop_unavailable",
                "desktop.control is unavailable: the daemon is not in a "
                f"Wayland session (XDG_SESSION_TYPE={os.environ.get('XDG_SESSION_TYPE')!r}); "
                "run the daemon as a service to offer desktop control",
            )

    def stop(self) -> bool:
        self.stopped = True
        self.stop_calls += 1
        return self.stop_confirmed

    def is_call_in_flight(self, token: CancelToken | None = None) -> bool:
        # Codex #213 wave 15, P2 4799999757: the real backend reports
        # its _calls_in_flight counter; the fake reports the pinned
        # flag. DOT [FINDING] P2 2026-12-04 15:43 (residual of wave
        # 15 F4): with a token, only that request's call in flight
        # counts — a backend busy with someone else's call never
        # matches. token=None keeps the old any-call answer.
        if not self.call_in_flight:
            return False
        if token is None:
            return True
        return self.call_in_flight_token is token

    @property
    def stopped_flag(self) -> bool:
        return self.stopped

    def doctor(self, *, token: CancelToken | None = None) -> dict[str, object]:
        self.calls.append(("doctor", {}))
        return dict(self.doctor_result)

    def list_windows(self, *, token: CancelToken | None = None) -> list[WindowInfo]:
        self.calls.append(("list_windows", {}))
        return list(self.windows)

    def focused_window(self, *, token: CancelToken | None = None) -> WindowInfo | None:
        self.calls.append(("focused_window", {}))
        for window in self.windows:
            if window.focused:
                return window
        return None

    def get_app_state(
        self,
        *,
        app_id: str | None = None,
        pid: int | None = None,
        window_id: int | None = None,
        include_screenshot: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        self.calls.append(("get_app_state", {"app_id": app_id, "pid": pid, "window_id": window_id}))
        window = self._resolve_window(app_id=app_id, window_id=window_id)
        # CUL-faithful: every get_app_state mints a fresh snapshot id and
        # replaces the cached one (live A2 2026-12-02) — only the latest
        # snapshot is usable for an action. With a screenshot requested
        # the call emits the indicator event (server.rs: get_app_state
        # emits only when captures); without one it emits nothing.
        self._snapshot_seq += 1
        self.snapshot_id = f"snap-{self._snapshot_seq}"
        self._cached_snapshot_id = self.snapshot_id
        if include_screenshot:
            self._emit_indicator("get_app_state")
        state: dict[str, object] = {
            "snapshot_id": self.snapshot_id,
            "app_id": window.app_id if window is not None else app_id,
            "window": window,
            "nodes": list(self.tree_nodes),
            "node_count": len(self.tree_nodes),
            "truncated": self.tree_truncated,
            "tree_scoped": self.tree_scoped,
            "backend": "atspi",
            "message": None,
        }
        if include_screenshot:
            state["screenshot"] = dict(self.screenshot_fields)
        return state

    def _resolve_window(self, *, app_id: str | None, window_id: int | None) -> WindowInfo | None:
        if window_id is not None:
            for window in self.windows:
                if window.window_id == window_id:
                    return window
            return None
        if app_id is not None:
            for window in self.windows:
                if window.app_id == app_id:
                    return window
            return None
        return self.focused_window()

    # Tool the extension pill shows for each action (Codex #213 wave 5,
    # P1 4780801570): CUL emits the action event when the action
    # executes, and the pill keeps showing that tool ~8 s after.
    _ACTION_INDICATOR_TOOLS: dict[str, str] = {
        "activate_window": "activate_window",
        "click_element": "click",
        "set_value": "set_text",
        "type_text_focused": "type_text",
        "press_key": "press_key",
        "click_at": "click",
    }

    @property
    def indicator_state(self) -> dict[str, object] | Exception:
        return self._indicator_state

    @indicator_state.setter
    def indicator_state(self, value: dict[str, object] | Exception) -> None:
        self._indicator_state = value
        self._indicator_state_explicit = True

    def _emit_indicator(self, tool: str | None) -> None:
        """Record an indicator emission (extension event): the pill
        shows this tool and stays visible indicator_hide_after_s."""
        self._last_action_tool = tool
        self._pill_visible = True
        self._last_indicator_event_at = time.monotonic()

    def _action(
        self, method: str, *, token: CancelToken | None, **kwargs: object
    ) -> dict[str, object]:
        self.calls.append((method, dict(kwargs)))
        # The pill shows the tool of the action being executed (and
        # keeps showing it ~8 s after — see indicator_hide_after_s).
        # Only used when the test did not pin an explicit
        # indicator_state (see get_indicator_state).
        self._emit_indicator(self._ACTION_INDICATOR_TOOLS.get(method))
        if self.block_on is not None:
            while not self.block_on.is_set():
                if token is not None and token.cancelled:
                    raise RequestTimeoutError(request_id=token.request_id)
                time.sleep(0.05)
        if method in ("click_element", "set_value"):
            # CUL caches only the latest snapshot: an action whose
            # snapshot_id is not the one from the most recent
            # get_app_state is refused, never executed (live A2).
            if kwargs.get("snapshot_id") != self._cached_snapshot_id:
                return {
                    "ok": False,
                    "route": self.routes[method],
                    "message": (
                        f"{method} was not sent: snapshot_id "
                        f"{kwargs.get('snapshot_id')!r} is not the cached "
                        "snapshot: a later get_app_state replaced it. "
                        "Call get_app_state and use the snapshot_id it returns."
                    ),
                    "verified": False,
                    "snapshot_id": None,
                }
        if self.after_action_tree is not None:
            self.tree_nodes = list(self.after_action_tree)
            self.tree_truncated = self.after_action_truncated
        if self.after_action_tree_scoped is not None:
            self.tree_scoped = self.after_action_tree_scoped
        if self.after_action_snapshot_id is not None:
            self.snapshot_id = self.after_action_snapshot_id
        if self.after_action_window is not None:
            self.windows = [self.after_action_window]
        result: dict[str, object] = {
            "ok": True,
            "route": self.routes[method],
            "message": f"fake {method} result",
            "verified": self.action_verified,
            "snapshot_id": None,
        }
        if method in self.omit_route:
            del result["route"]
        result.update(self.action_extra)
        return result

    def activate_window(
        self, *, window_id: int, token: CancelToken | None = None
    ) -> dict[str, object]:
        return self._action("activate_window", token=token, window_id=window_id)

    def click_element(
        self, *, element_index: int, snapshot_id: str, token: CancelToken | None = None
    ) -> dict[str, object]:
        return self._action(
            "click_element", token=token, element_index=element_index, snapshot_id=snapshot_id
        )

    def set_value(
        self, *, element_index: int, snapshot_id: str, text: str, token: CancelToken | None = None
    ) -> dict[str, object]:
        return self._action(
            "set_value",
            token=token,
            element_index=element_index,
            snapshot_id=snapshot_id,
            text=text,
        )

    def type_text_focused(
        self, *, text: str, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        return self._action("type_text_focused", token=token, text=text, window_id=window_id)

    def press_key(
        self, *, key: str, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        return self._action("press_key", token=token, key=key, window_id=window_id)

    def click_at(
        self, *, x: int, y: int, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        return self._action("click_at", token=token, x=x, y=y, window_id=window_id)

    def screenshot(
        self,
        *,
        window_id: int | None = None,
        full_screen: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        self.calls.append(("screenshot", {"window_id": window_id, "full_screen": full_screen}))
        # CUL emits the action event for a screenshot (server.rs) —
        # the pill shows "screenshot" until the next event.
        self._emit_indicator("screenshot")
        result = dict(self.screenshot_fields)
        result["cropped_to_window"] = window_id is not None and not full_screen
        return result

    def announce_indicator(self, *, tool: str, token: CancelToken | None = None) -> None:
        self.calls.append(("announce_indicator", {"tool": tool}))
        if self.announce_broken:
            return
        # The helper shows the pill: a pinned explicit state was the
        # pre-announce baseline, the announce supersedes it (the real
        # extension state then reports this agent + tool, visible).
        self._indicator_state_explicit = False
        self._emit_indicator(tool)

    def get_indicator_state(self, *, token: CancelToken | None = None) -> dict[str, object]:
        self.calls.append(("get_indicator_state", {}))
        if isinstance(self.indicator_state, Exception):
            raise self.indicator_state
        state = dict(self.indicator_state)  # type: ignore[arg-type]
        # Unless the test pinned an explicit state, the pill shows the
        # tool of the last event that emitted one (or nothing at all:
        # hidden until the first event). This is what the sampler
        # observes during the call and in its final synchronous sample,
        # and what the pre-call check sees as its baseline.
        if not self._indicator_state_explicit:
            if self._last_action_tool is not None:
                state["tool"] = self._last_action_tool
            # The extension auto-hides the pill 8 s after an event:
            # visible only within indicator_hide_after_s of the last
            # emission (agent/tool stay reported after the hide, like
            # the extension's state()).
            state["visible"] = bool(
                self._pill_visible
                and self._last_indicator_event_at is not None
                and time.monotonic() - self._last_indicator_event_at < self.indicator_hide_after_s
            )
        return state


@pytest.fixture()
def config(tmp_path: Path) -> DesktopConfig:
    return DesktopConfig(
        backend="cul-gnome",
        binary=Path("/nonexistent/computer-use-linux"),
        sha256=CUL_PINNED_SHA256,
        allowlist=(EDITOR_APP_ID, VSCODE_APP_ID),
        screenshots_dir=tmp_path / "shots",
        screenshots_root_id="work",
        allow_full_desktop_capture=False,
    )


@pytest.fixture()
def fake() -> FakeBackend:
    return FakeBackend()


@pytest.fixture()
def service(config: DesktopConfig, fake: FakeBackend, wayland: None) -> HostDesktopService:
    # Codex #213 wave 6, P2 4781425017: the service runs in a Wayland
    # session by default (as the production daemon does) — control
    # fetches refuse a non-Wayland session at the choke point
    # (_backend_for), so tests exercising control must declare the
    # session instead of silently relying on the fake bypassing the
    # gate. Tests for the non-Wayland path set XDG_SESSION_TYPE=tty
    # explicitly in the test body (monkeypatch runs after fixtures).
    return HostDesktopService(config, backend_factory=lambda: fake, effect_emitter=EffectEmitter())


@pytest.fixture()
def scoped_service(config: DesktopConfig, fake: FakeBackend, wayland: None) -> HostDesktopService:
    """Same fake backend, but with the owner-authorized full-desktop
    capture scope (gate 3). click_at needs full-screen frames (a cropped
    frame has no screen mapping and is refused), and a full-screen frame
    is full-desktop content, so it needs the scope."""
    scoped_config = DesktopConfig(
        backend=config.backend,
        binary=config.binary,
        sha256=config.sha256,
        allowlist=config.allowlist,
        screenshots_dir=config.screenshots_dir,
        screenshots_root_id=config.screenshots_root_id,
        allow_full_desktop_capture=True,
    )
    return HostDesktopService(
        scoped_config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )


@pytest.fixture()
def wayland(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")


def _call(
    service: HostDesktopService,
    capability: str,
    params: dict[str, object],
    *,
    token: CancelToken | None = None,
    principal_id: str | None = "owner",
    run_id: str | None = "run-1",
) -> dict[str, object]:
    return service.handle(
        capability,
        params,
        "test-1",
        token or _token(),
        principal_id=principal_id,
        run_id=run_id,
    )


def _call_error(
    service: HostDesktopService,
    capability: str,
    params: dict[str, object],
    *,
    principal_id: str | None = "owner",
    run_id: str | None = "run-1",
    token: CancelToken | None = None,
) -> str:
    # The shared param helpers raise FsError; the service raises
    # DesktopError — both are BridgeProtocolError with a wire code, and
    # handle() binds both to the request_id (wave 17, P2 4803510373).
    with pytest.raises(BridgeProtocolError) as excinfo:
        _call(
            service,
            capability,
            params,
            token=token,
            principal_id=principal_id,
            run_id=run_id,
        )
    return excinfo.value.code


# --- U1: config / unknown backend --------------------------------------


def test_unknown_backend_starts_no_desktop_capabilities(tmp_path: Path) -> None:
    registry = RootsRegistry(
        roots=(Root(id="work", path=(tmp_path / "work").resolve(), mode="rw"),),
        write_excluded=(),
        home=tmp_path.resolve(),
        desktop_raw={
            "backend": "nope",
            "allowlist": [EDITOR_APP_ID],
            "screenshots_dir": str(tmp_path / "work" / "shots"),
        },
    )
    (tmp_path / "work").mkdir(parents=True)
    assert build_desktop_service(registry) is None


def test_absent_desktop_section_starts_no_desktop_capabilities(tmp_path: Path) -> None:
    registry = RootsRegistry(
        roots=(Root(id="work", path=(tmp_path / "work").resolve(), mode="rw"),),
        write_excluded=(),
        home=tmp_path.resolve(),
        desktop_raw=None,
    )
    (tmp_path / "work").mkdir(parents=True)
    assert build_desktop_service(registry) is None


def test_cul_spawn_argv_has_no_listen() -> None:
    # U6: the CUL subprocess is stdio MCP only — argv [binary, "mcp"],
    # never --listen (no socket, no HTTP). The trampoline execs
    # sys.argv[1:], so running it against /bin/echo proves the effective
    # argv is exactly [binary, "mcp"].
    from host_bridge.cul_mcp import _TRAMPOLINE_SRC

    assert "--listen" not in _TRAMPOLINE_SRC
    completed = subprocess.run(
        [sys.executable, "-c", _TRAMPOLINE_SRC, "/bin/echo", "mcp"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0
    assert completed.stdout == "mcp\n"


def test_config_validation_errors(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir(parents=True)
    base: dict[str, object] = {
        "allowlist": [EDITOR_APP_ID],
        "screenshots_dir": str(work / "shots"),
    }
    for bad in (
        {**base, "allowlist": ["org.*"]},
        {**base, "allowlist": []},
        {**base, "allowlist": "not-a-list"},
        {**base, "screenshots_dir": "/etc/shots"},
        {**base, "sha256": "short"},
        {**base, "unknown_field": 1},
        {**base, "allow_full_desktop_capture": "yes"},
    ):
        with pytest.raises(BridgeConfigError):
            build_desktop_service(
                RootsRegistry(
                    roots=(Root(id="work", path=work.resolve(), mode="rw"),),
                    write_excluded=(),
                    home=tmp_path.resolve(),
                    desktop_raw=bad,
                )
            )


def test_binary_pin_mismatch_and_match(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir(parents=True)
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary")
    digest = hashlib.sha256(b"fake-cul-binary").hexdigest()
    for sha, ok in (("0" * 64, False), (digest, True)):
        registry = RootsRegistry(
            roots=(Root(id="work", path=work.resolve(), mode="rw"),),
            write_excluded=(),
            home=tmp_path.resolve(),
            desktop_raw={
                "binary": str(binary),
                "sha256": sha,
                "allowlist": [EDITOR_APP_ID],
                "screenshots_dir": str(work / "shots"),
            },
        )
        if ok:
            assert build_desktop_service(registry) is not None
        else:
            with pytest.raises(BridgeConfigError):
                build_desktop_service(registry)


# --- health / availability ----------------------------------------------


def test_health_available_in_wayland_session(service: HostDesktopService, wayland: None) -> None:
    assert service.is_available() is True
    health = service.health()
    assert health["available"] is True
    assert health["backend"] == "cul-gnome"
    assert health["version"] == "0.7.62"
    assert health["blockers"] == []
    assert health["unverified_observations"] == []


def test_health_unavailable_without_wayland_session(
    service: HostDesktopService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_SESSION_TYPE", "tty")
    assert service.is_available() is False


def test_health_unavailable_when_doctor_has_blockers(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    fake.doctor_result = {
        "readiness": {"ready": False, "blockers": ["no accessibility bus"]},
        "capabilities": {},
    }
    assert service.is_available() is False


# --- observe -------------------------------------------------------------


def test_observe_returns_tree_and_records_snapshot(service: HostDesktopService) -> None:
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert str(result["snapshot_id"]).startswith("snap-")  # fake mints per get_app_state
    assert result["app_id"] == EDITOR_APP_ID
    assert result["has_tree"] is True
    assert len(result["nodes"]) == 4  # type: ignore[arg-type]
    assert result["window"]["app_id"] == EDITOR_APP_ID  # type: ignore[index]


def test_observe_requires_a_selector(service: HostDesktopService) -> None:
    assert _call_error(service, "host.desktop.observe", {}) == "invalid_params"


def test_observe_truncates_large_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Codex #213 wave 3, P1 4765426188: real CUL nodes always carry an
    # object_ref; a ref-less editable node is refused outright.
    fake.tree_nodes = [
        TreeNode(index=i, role="text", name=f"n{i}", object_ref=f":1.1/org/test/text-{i}")
        for i in range(600)
    ]
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    # Codex #213 wave 4, P2 4780436835: the public page is bounded by
    # serialized bytes (MAX_TREE_BYTES), not just by node count — 500
    # small nodes would exceed the 64 KiB bridge frame on their own,
    # so the page cuts earlier. The cut is honest (truncated) and the
    # response fits the frame.
    assert len(result["nodes"]) < 500  # type: ignore[arg-type]
    assert result["truncated"] is True
    assert len(encode_success(result, "test-1")) - 1 <= MAX_FRAME_BYTES


def test_observe_fits_bridge_frame_with_large_document(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 4, P2 4780436835: a text node holding a large
    # document made observe exceed the 64 KiB frame, and the daemon
    # backstop replaced the successful observe with internal_error.
    # The public tree is paged/trimmed by serialized bytes, honestly
    # truncated — the node itself (index/role/bounds) is kept.
    fake.tree_nodes = [
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="x" * 100000,
            caret_offset=5,
            object_ref=":1.1/org/test/text-5",
        )
    ]
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert result["truncated"] is True
    assert len(result["nodes"]) == 1  # type: ignore[arg-type]
    assert len(encode_success(result, "test-1")) - 1 <= MAX_FRAME_BYTES


def test_observe_pages_nodes_by_serialized_bytes(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, many-nodes shape: 500 nodes with long text each
    # would exceed the frame even though every single node is small.
    fake.tree_nodes = [
        TreeNode(
            index=i,
            role="text",
            name=f"n{i}",
            text="y" * 1000,
            object_ref=f":1.1/org/test/text-{i}",
        )
        for i in range(500)
    ]
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert result["truncated"] is True
    assert len(result["nodes"]) < 500  # type: ignore[arg-type]
    assert len(encode_success(result, "test-1")) - 1 <= MAX_FRAME_BYTES


def test_observe_shortens_first_node_with_emoji_text(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 18, P2 4804371008: the FIRST node escaped the byte
    # budget — _bounded_nodes_public skipped the check while the page was
    # empty, so one node with 4096 astral emoji in text+value (~98 KiB
    # serialized) was returned whole with truncated=false, and the daemon
    # backstop replaced the observe with internal_error. The first node
    # is shortened to the budget instead: the node itself (index/role)
    # is kept, the tree is honestly truncated, and the frame fits.
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="text",
            name="x",
            text="\U0001f600" * 4096,
            value="\U0001f600" * 4096,
            object_ref=":1.1/org/test/text-0",
        )
    ]
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert result["truncated"] is True
    assert len(result["nodes"]) == 1  # type: ignore[arg-type]
    node = result["nodes"][0]  # type: ignore[index]
    assert len(str(node["text"])) < 4096
    assert len(str(node["value"])) < 4096
    assert len(encode_success(result, "test-1")) - 1 <= MAX_FRAME_BYTES


# --- get_app_state: truncated tree is completed (spill / paging) -----------
# Live 2026-12-02: the editor tree compacts to 119 nodes, 97 inline, the
# textbox in the tail. CulMcpBackend.get_app_state must return ALL nodes;
# these tests stub the MCP transport (no CUL, no GUI session).


def _truncated_app_state(
    *,
    spill_path: str | None = None,
    spill_total: int | None = None,
) -> dict[str, object]:
    """Canned CUL get_app_state response: 2 inline nodes, truncated.

    The inline head has no textbox; the tail (spill file / get_tree_page)
    carries it. Mirrors the live editor shape (97 of 119).
    """
    structured: dict[str, object] = {
        "accessibility_tree": [
            {"index": 0, "role": "application", "name": "gnome-text-editor"},
            {"index": 1, "role": "window", "name": "editor", "parent_index": 0},
        ],
        "accessibility_tree_raw_count": 297,
        "accessibility_tree_partial": True,
        "accessibility_tree_truncated": False,
        "snapshot_id": "snap-test-1",
        "window_context": {"window_id": 1, "app_id": "org.gnome.TextEditor.desktop"},
        "tree_scoped": True,
        "backend": "linux-atspi",
        "message": "truncated",
    }
    if spill_path is not None:
        structured["accessibility_tree_spill"] = {
            "bytes": 100,
            "inline_node_count": 2,
            "node_count": spill_total if spill_total is not None else 4,
            "path": spill_path,
        }
    return {"structuredContent": structured}


def _spill_nodes() -> list[dict[str, object]]:
    """Full compacted tree: the inline head + the tail incl. the textbox.

    Every node carries an object_ref (Codex #213 wave 3, P1 4765426188):
    real CUL always provides one, and the password-role enrichment
    refuses an editable node it cannot enum-check — a textbox without a
    ref would make every spill/paging test fail with
    password_role_unverified.
    """
    return [
        {
            "index": 0,
            "role": "application",
            "name": "gnome-text-editor",
            "object_ref": ":1.1/org/test/app",
        },
        {
            "index": 1,
            "role": "window",
            "name": "editor",
            "parent_index": 0,
            "object_ref": ":1.1/org/test/window",
        },
        {
            "index": 2,
            "role": "tab panel",
            "name": "panel",
            "parent_index": 1,
            "object_ref": ":1.1/org/test/panel",
        },
        {
            "index": 3,
            "role": "text box",
            "name": None,
            "states": ["editable", "focusable", "multi-line"],
            "text": {"character_count": 7, "content": "a7-pill"},
            "parent_index": 2,
            "object_ref": ":1.1/org/test/text-3",
        },
    ]


def test_get_app_state_fetches_spill_file_when_truncated(
    config: DesktopConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truncated tree + spill file -> the tail nodes (textbox) are returned."""
    from host_bridge.cul_mcp import CulMcpBackend

    trees_dir = tmp_path / "computer-use-linux" / "trees"
    trees_dir.mkdir(parents=True)
    spill = trees_dir / "tree-1.json"
    spill.write_text(json.dumps(_spill_nodes()), encoding="utf-8")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    backend = CulMcpBackend(config)
    monkeypatch.setattr(backend, "_ensure_live", lambda: None)
    # Codex #213 wave 3, P1 4765426188: the spill/paging textbox now
    # carries an object_ref, so password-role enrichment runs — stub the
    # AT-SPI bus (61 = TEXT, not a password field).
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(backend, "_atspi_role", lambda address, ref, token: 61)
    calls: list[str] = []

    def fake_call_tool(
        name: str, arguments: dict[str, object], *, token: CancelToken | None = None
    ) -> dict[str, object]:
        calls.append(name)
        assert name == "get_app_state"  # spill path wins; no paging
        return _truncated_app_state(spill_path=str(spill), spill_total=4)

    monkeypatch.setattr(backend, "_call_tool", fake_call_tool)
    state = backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    nodes = state["nodes"]
    assert isinstance(nodes, list)
    textbox = next((n for n in nodes if n.role == "text box"), None)
    assert textbox is not None
    assert textbox.text == "a7-pill"
    assert len(nodes) == 4
    assert state["truncated"] is False
    assert calls == ["get_app_state"]


def test_get_app_state_pages_tree_when_spill_unavailable(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truncated tree, no usable spill -> get_tree_page tail is returned."""
    from host_bridge.cul_mcp import CulMcpBackend

    tail = _spill_nodes()[2:]
    backend = CulMcpBackend(config)
    monkeypatch.setattr(backend, "_ensure_live", lambda: None)
    # Codex #213 wave 3, P1 4765426188: the spill/paging textbox now
    # carries an object_ref, so password-role enrichment runs — stub the
    # AT-SPI bus (61 = TEXT, not a password field).
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(backend, "_atspi_role", lambda address, ref, token: 61)
    calls: list[str] = []

    def fake_call_tool(
        name: str, arguments: dict[str, object], *, token: CancelToken | None = None
    ) -> dict[str, object]:
        calls.append(name)
        if name == "get_app_state":
            return _truncated_app_state()
        assert name == "get_tree_page"
        if arguments.get("offset") == 2:
            return {"structuredContent": {"accessibility_tree": tail}}
        return {"structuredContent": {"accessibility_tree": []}}

    monkeypatch.setattr(backend, "_call_tool", fake_call_tool)
    state = backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    nodes = state["nodes"]
    assert isinstance(nodes, list)
    textbox = next((n for n in nodes if n.role == "text box"), None)
    assert textbox is not None
    assert textbox.text == "a7-pill"
    assert len(nodes) == 4
    assert state["truncated"] is False
    assert calls == ["get_app_state", "get_tree_page", "get_tree_page"]


def test_get_app_state_keeps_truncated_when_fetch_fails(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truncated tree, paging errors -> inline only, truncated=True (honest)."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    monkeypatch.setattr(backend, "_ensure_live", lambda: None)
    # Codex #213 wave 3, P1 4765426188: the spill/paging textbox now
    # carries an object_ref, so password-role enrichment runs — stub the
    # AT-SPI bus (61 = TEXT, not a password field).
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(backend, "_atspi_role", lambda address, ref, token: 61)

    def fake_call_tool(
        name: str, arguments: dict[str, object], *, token: CancelToken | None = None
    ) -> dict[str, object]:
        if name == "get_app_state":
            return _truncated_app_state()
        raise DesktopError("backend_error", "get_tree_page failed")

    monkeypatch.setattr(backend, "_call_tool", fake_call_tool)
    state = backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    nodes = state["nodes"]
    assert isinstance(nodes, list)
    assert len(nodes) == 2
    assert state["truncated"] is True
    assert all(n.role != "text box" for n in nodes)


def test_get_app_state_spill_count_mismatch_stays_truncated(
    config: DesktopConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spill file disagrees with its node_count -> nodes kept, truncated=True."""
    from host_bridge.cul_mcp import CulMcpBackend

    trees_dir = tmp_path / "computer-use-linux" / "trees"
    trees_dir.mkdir(parents=True)
    spill = trees_dir / "tree-1.json"
    spill.write_text(json.dumps(_spill_nodes()), encoding="utf-8")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    backend = CulMcpBackend(config)
    monkeypatch.setattr(backend, "_ensure_live", lambda: None)
    # Codex #213 wave 3, P1 4765426188: the spill/paging textbox now
    # carries an object_ref, so password-role enrichment runs — stub the
    # AT-SPI bus (61 = TEXT, not a password field).
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(backend, "_atspi_role", lambda address, ref, token: 61)

    def fake_call_tool(
        name: str, arguments: dict[str, object], *, token: CancelToken | None = None
    ) -> dict[str, object]:
        assert name == "get_app_state"
        return _truncated_app_state(spill_path=str(spill), spill_total=10)

    monkeypatch.setattr(backend, "_call_tool", fake_call_tool)
    state = backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    nodes = state["nodes"]
    assert isinstance(nodes, list)
    assert next((n for n in nodes if n.role == "text box"), None) is not None
    assert len(nodes) == 4
    assert state["truncated"] is True


def test_get_app_state_refuses_spill_path_outside_trees_dir(
    config: DesktopConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spill path outside the CUL trees dir is refused (falls back to paging)."""
    from host_bridge.cul_mcp import CulMcpBackend

    outside = tmp_path / "evil.json"
    outside.write_text(json.dumps(_spill_nodes()), encoding="utf-8")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    backend = CulMcpBackend(config)
    monkeypatch.setattr(backend, "_ensure_live", lambda: None)
    # Codex #213 wave 3, P1 4765426188: the spill/paging textbox now
    # carries an object_ref, so password-role enrichment runs — stub the
    # AT-SPI bus (61 = TEXT, not a password field).
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(backend, "_atspi_role", lambda address, ref, token: 61)
    tail = _spill_nodes()[2:]
    paged = False

    def fake_call_tool(
        name: str, arguments: dict[str, object], *, token: CancelToken | None = None
    ) -> dict[str, object]:
        nonlocal paged
        if name == "get_app_state":
            return _truncated_app_state(spill_path=str(outside), spill_total=4)
        paged = True
        if arguments.get("offset") == 2:
            return {"structuredContent": {"accessibility_tree": tail}}
        return {"structuredContent": {"accessibility_tree": []}}

    monkeypatch.setattr(backend, "_call_tool", fake_call_tool)
    state = backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    assert paged is True  # the spill was refused; paging ran
    nodes = state["nodes"]
    assert isinstance(nodes, list)
    assert next((n for n in nodes if n.role == "text box"), None) is not None
    assert state["truncated"] is False


def test_list_and_focused_window(service: HostDesktopService) -> None:
    windows = _call(service, "host.desktop.list_windows", {})
    assert len(windows["windows"]) == 1  # type: ignore[arg-type]
    assert windows["windows"][0]["client_type"] == "wayland"  # type: ignore[index]
    focused = _call(service, "host.desktop.focused_window", {})
    assert focused["window"]["window_id"] == 1  # type: ignore[index]


def test_list_windows_is_bounded_by_frame(service: HostDesktopService, fake: FakeBackend) -> None:
    # Codex #213 wave 3, P2 4765426228: the unbounded window list exceeds
    # the 64 KiB bridge frame with many windows or long titles, and the
    # daemon backstop replaces the successful read with internal_error.
    # The list is a bounded page with explicit count/truncated, and long
    # strings are trimmed before serialization.
    fake.windows = [
        _window(
            window_id=i,
            app_id="\u00e0" * 200,
            title="\u00e9" * 500,
            wm_class="\u00fc" * 200,
        )
        for i in range(1, 201)
    ]
    result = _call(service, "host.desktop.list_windows", {})
    windows = result["windows"]
    assert isinstance(windows, list)
    assert result["count"] == 200
    assert result["truncated"] is True
    assert len(windows) == 32
    assert all(len(str(w["title"])) <= 128 for w in windows)  # type: ignore[index]
    assert all(len(str(w["app_id"])) <= 64 for w in windows)  # type: ignore[index]
    assert all(len(str(w["wm_class"])) <= 64 for w in windows)  # type: ignore[index]
    # The serialized response fits the bridge frame even at the cap with
    # maximally-escaped (non-ASCII) strings.
    from host_bridge.effect import EffectEmitter

    assert EffectEmitter.frame_fits(result, "test-1")


def test_list_windows_bounds_emoji_page_by_bytes(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 18, P2 4804371008 (sweep): the count cap + char
    # trims did not bound the list_windows page in BYTES — 32 windows
    # with 128-emoji titles AND 64-emoji app_id/wm_class serialize to
    # ~105 KiB, past the 64 KiB frame, and the daemon backstop replaced
    # the list with internal_error. (Title-only emoji is NOT enough to
    # overflow: 32 x 128-emoji titles is ~57 KiB and fits the budget,
    # so it is honestly kept whole.) The page is additionally bounded
    # by serialized bytes (like the tree page): it cuts early, honestly
    # truncated, and fits the frame.
    fake.windows = [
        _window(
            window_id=i,
            app_id="\U0001f600" * 64,
            title="\U0001f600" * 128,
            wm_class="\U0001f600" * 64,
        )
        for i in range(1, 33)
    ]
    result = _call(service, "host.desktop.list_windows", {})
    windows = result["windows"]
    assert isinstance(windows, list)
    assert result["count"] == 32
    assert result["truncated"] is True
    assert 0 < len(windows) < 32  # type: ignore[arg-type]
    assert all(len(str(w["title"])) <= 128 for w in windows)  # type: ignore[index]
    from host_bridge.effect import EffectEmitter

    assert EffectEmitter.frame_fits(result, "test-1")


# --- screenshot ------------------------------------------------------------


def test_screenshot_writes_file_and_returns_meta(
    service: HostDesktopService, config: DesktopConfig
) -> None:
    result = _call(service, "host.desktop.screenshot", {"window_id": 1})
    meta = result["screenshot"]  # type: ignore[index]
    assert meta["root_id"] == "work"
    assert meta["path"].startswith("desktop-screenshots/")
    assert meta["scale"] == 0.5
    assert meta["target_window_id"] == 1
    assert meta["sha256"] == hashlib.sha256(b"fake-jpeg").hexdigest()
    assert result["cropped_to_window"] is True
    assert result["source"] == "xdg-desktop-portal"
    path = config.screenshots_dir / meta["path"]
    assert path.read_bytes() == b"fake-jpeg"


def test_screenshot_refuses_when_window_moves_during_capture(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 4, P1 4780436809: capture_bounds was read from
    # list_windows() AFTER backend.screenshot(), so a window that moved
    # between the capture and the bounds read was stored with its NEW
    # geometry against OLD pixels — click_at then trusted the frame.
    # Bounds are read on BOTH sides of the capture; a mismatch refuses
    # the frame (fail-closed, take a fresh screenshot).
    orig_list_windows = FakeBackend.list_windows
    calls = {"n": 0}

    def moving_list_windows(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> list[WindowInfo]:
        calls["n"] += 1
        windows = orig_list_windows(self, token=token)
        if calls["n"] >= 2:
            # The window moved between the pre-capture and post-capture reads.
            windows = [
                _window(bounds={"x": 10, "y": 0, "width": 2560, "height": 1440}) for _ in windows
            ]
        return windows

    monkeypatch.setattr(FakeBackend, "list_windows", moving_list_windows)
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "stale_screenshot"


def test_windowed_screenshot_refuses_unrelated_window_move(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] 2026-12-03 23:37 (P1, on 9818fb8): the wave-13
    # scoping of the moved refusal rested on a false premise — "the
    # pixels show the target window alone". A portal crop is a rectangle
    # cut from a full-screen capture (pinned CUL v0.7.62,
    # server.rs:1452-1543: capture the screen through the portal, then
    # crop_png() the raw bytes), so another window's pixels may be
    # inside the target's rectangle. Until pixel isolation is proven
    # independently, ANY window moving mid-capture refuses the frame
    # again (pre-wave-13 behaviour). Honest scope: this restores the
    # movement refusal only — a STATIC overlap (an overlapping window
    # that does not move during the capture) is still NOT detected by
    # this check; checking the overlap itself (ADR-0013 gate 3) remains
    # separate work, not done here.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 100, "y": 100, "width": 800, "height": 600},
            focused=False,
            pid=2345,
        ),
    ]
    orig_list_windows = FakeBackend.list_windows
    calls = {"n": 0}

    def moving_list_windows(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> list[WindowInfo]:
        calls["n"] += 1
        windows = orig_list_windows(self, token=token)
        if calls["n"] >= 2:
            # Window 2 moved between the pre- and post-capture reads;
            # window 1 (the target) did not.
            windows = [
                w
                if w.window_id == 1
                else _window(
                    window_id=2,
                    app_id="org.gnome.Calculator",
                    title="Calculator",
                    bounds={"x": 200, "y": 100, "width": 800, "height": 600},
                    focused=False,
                    pid=2345,
                )
                for w in windows
            ]
        return windows

    monkeypatch.setattr(FakeBackend, "list_windows", moving_list_windows)
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "stale_screenshot"


def test_full_desktop_screenshot_still_refuses_any_window_move(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding, regression guard: a full-desktop frame is NOT
    # cropped to any window, so ANY window moving mid-capture still
    # refuses it — the scoping applies only to cropped frames.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 100, "y": 100, "width": 800, "height": 600},
            focused=False,
            pid=2345,
        ),
    ]
    orig_list_windows = FakeBackend.list_windows
    calls = {"n": 0}

    def moving_list_windows(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> list[WindowInfo]:
        calls["n"] += 1
        windows = orig_list_windows(self, token=token)
        if calls["n"] >= 2:
            windows = [
                w
                if w.window_id == 1
                else _window(
                    window_id=2,
                    app_id="org.gnome.Calculator",
                    title="Calculator",
                    bounds={"x": 200, "y": 100, "width": 800, "height": 600},
                    focused=False,
                    pid=2345,
                )
                for w in windows
            ]
        return windows

    monkeypatch.setattr(FakeBackend, "list_windows", moving_list_windows)
    assert (
        _call_error(scoped_service, "host.desktop.screenshot", {"full_screen": True})
        == "stale_screenshot"
    )


def test_windowed_screenshot_still_refuses_when_target_moves(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding, regression guard: scoping the refusal to the
    # target window does not weaken it — when the TARGET moves, the
    # cropped frame is still refused. (The wave-4 test covers the
    # single-window case; this one pins the choice of window with a
    # second window present and still.)
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 100, "y": 100, "width": 800, "height": 600},
            focused=False,
            pid=2345,
        ),
    ]
    orig_list_windows = FakeBackend.list_windows
    calls = {"n": 0}

    def moving_list_windows(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> list[WindowInfo]:
        calls["n"] += 1
        windows = orig_list_windows(self, token=token)
        if calls["n"] >= 2:
            # Window 1 (the target) moved; window 2 stayed put.
            windows = [
                _window(bounds={"x": 10, "y": 0, "width": 2560, "height": 1440})
                if w.window_id == 1
                else w
                for w in windows
            ]
        return windows

    monkeypatch.setattr(FakeBackend, "list_windows", moving_list_windows)
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "stale_screenshot"


def test_screenshot_file_and_dir_are_private(
    service: HostDesktopService, config: DesktopConfig
) -> None:
    # Codex #213 wave 3, P2 4765426218: with umask 022 Path.write_bytes()
    # left the screenshot 0644 and its directory 0755 — readable by any
    # local user on a multi-user host. The directory and the file are
    # 0700/0600 regardless of the daemon's umask.
    old_umask = os.umask(0o022)
    try:
        result = _call(service, "host.desktop.screenshot", {"window_id": 1})
    finally:
        os.umask(old_umask)
    meta = result["screenshot"]  # type: ignore[index]
    path = config.screenshots_dir / meta["path"]
    assert path.exists()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_screenshot_refuses_to_replace_existing_file(
    service: HostDesktopService, config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 3, P2 4765426218: a screenshot write must never
    # silently replace a pre-existing file (the replacement window).
    # Two screenshots with the same id collide on the same path.
    fixed = uuid.UUID(int=1234)
    monkeypatch.setattr(uuid, "uuid4", lambda: fixed)
    _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "screenshot_failed"


def test_build_desktop_service_creates_private_screenshots_dir(tmp_path: Path) -> None:
    # Codex #213 wave 3, P2 4765426218 (sweep): the screenshots dir the
    # daemon creates at startup is 0700, not 0755 under umask 022.
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul")
    sha = hashlib.sha256(b"fake-cul").hexdigest()
    shots = tmp_path / "work" / "shots"
    registry = _desktop_registry(
        tmp_path, desktop_raw=_desktop_raw(tmp_path, screenshots_dir=shots, sha256=sha)
    )
    old_umask = os.umask(0o022)
    try:
        service = build_desktop_service(registry)
    finally:
        os.umask(old_umask)
    assert service is not None
    assert stat.S_IMODE(shots.stat().st_mode) == 0o700


def test_screenshot_full_desktop_requires_explicit_scope(
    service: HostDesktopService, config: DesktopConfig, fake: FakeBackend
) -> None:
    assert (
        _call_error(service, "host.desktop.screenshot", {"full_desktop": True})
        == "full_desktop_not_authorized"
    )
    assert (
        _call_error(service, "host.desktop.screenshot", {"window_id": 1, "full_desktop": True})
        == "full_desktop_not_authorized"
    )
    # With the owner-authorized config scope + the explicit per-call
    # flag, full-desktop capture is allowed (gate 3).
    scoped = HostDesktopService(
        DesktopConfig(
            backend="cul-gnome",
            binary=config.binary,
            sha256=config.sha256,
            allowlist=config.allowlist,
            screenshots_dir=config.screenshots_dir,
            screenshots_root_id=config.screenshots_root_id,
            allow_full_desktop_capture=True,
        ),
        backend_factory=lambda: fake,
        effect_emitter=EffectEmitter(),
    )
    result = _call(scoped, "host.desktop.screenshot", {"full_desktop": True})
    assert result["screenshot"]["target_window_id"] is None  # type: ignore[index]
    assert result["cropped_to_window"] is False


def test_screenshot_without_scale_is_an_error(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    fake.screenshot_fields = {k: v for k, v in fake.screenshot_fields.items() if k != "scale"}
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "screenshot_failed"


# --- click (semantic) ------------------------------------------------------


def test_click_semantic_verified_and_effect_is_metadata_only(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    # The click must have a real observable effect to confirm: it moves
    # the caret to the start of the text (Codex #213 wave 1, P2 4764730594
    # — focus that was already there before the call proves nothing).
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert result["ok"] is True
    assert result["verified"] is True
    assert result["route"] == "atspi"
    effect = result["effect"]
    assert effect["kind"] == "desktop.action"
    assert effect["window_id"] == 1
    assert effect["element_index"] == 5
    dumped = json.dumps(effect, ensure_ascii=False)
    assert "hello" not in dumped  # tree text never enters the effect
    assert "Text Editor" not in dumped  # window title never enters it
    # U9: the service never used a tree from an action result — every
    # get_app_state call was for the target app (gate 3: no observation
    # of non-target apps).
    assert all(
        entry[1].get("app_id") in (EDITOR_APP_ID, None)
        for entry in fake.calls
        if entry[0] == "get_app_state"
    )


def test_click_ignores_foreign_tree_in_action_result(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    fake.action_extra = {
        "tree": [{"index": 0, "role": "frame", "name": "Other App"}],
        "snapshot_id": "snap-other",
    }
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    # The click must have a real observable effect to confirm: it moves
    # the caret to the start of the text (Codex #213 wave 1, P2 4764730594
    # — focus that was already there before the call proves nothing).
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert result["verified"] is True
    # The re-observation read the TARGET app, not the injected tree.
    assert any(
        entry[0] == "get_app_state" and entry[1].get("app_id") == EDITOR_APP_ID
        for entry in fake.calls
    )


def test_click_route_rejection(service: HostDesktopService, fake: FakeBackend) -> None:
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.routes["click_element"] = "xdotool"
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "route_not_atspi"
    )
    # A route rejection stops its run (Codex #213 wave 1, P1 4764730586),
    # so the second rejection needs its own run (same run would fail
    # as run_stopped before reaching the route assertion). The first
    # click's pill is still showing "click" — the second click's
    # pre-call quiesce (DEC-T11-F6-001) waits for it to hide; shorten
    # the fake's auto-hide to model >8 s passing between the calls.
    fake.routes["click_element"] = "atspi"
    fake.omit_route.add("click_element")
    fake.indicator_hide_after_s = 0.5
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
            run_id="run-2",
        )
        == "route_not_atspi"
    )


def test_click_stale_snapshot(service: HostDesktopService) -> None:
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": "nope", "element_index": 5},
        )
        == "stale_snapshot"
    )
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 999},
        )
        == "stale_snapshot"
    )


def test_click_no_atspi_action_refused(service: HostDesktopService, fake: FakeBackend) -> None:
    # A2 fallthrough (live 2026-12-02): CUL invokes the primary AT-SPI
    # action only when the element's FIRST action is click/press/toggle
    # (server.rs:10482/10496); anything else — or no action at all —
    # falls through to a pointer click at the element's center. click()
    # is AT-SPI-only, so the service refuses pre-dispatch instead of
    # reaching CUL. A real GTK text box's first action is
    # "buffer.delete-line" (live probe 2026-12-02).
    for actions in (("buffer.delete-line", "clipboard.copy"), ()):
        fake.tree_nodes = _tree_nodes()
        fake.tree_nodes[1].actions = actions
        observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
        assert (
            _call_error(
                service,
                "host.desktop.click",
                {"snapshot_id": observed["snapshot_id"], "element_index": 5},
            )
            == "no_atspi_action"
        )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_click_identity_mismatch_is_stale_snapshot(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # A2 tree float (live 2026-12-02: 17 vs 9 tab panels): the same
    # index can name a different element in the fresh tree. The service
    # binds by object_ref (stable across snapshots, probe 2026-12-02:
    # 85/85 refs common) and refuses the shift before dispatch.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.tree_nodes[1].object_ref = ":1.1/org/test/someone-else-9"
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "stale_snapshot"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_click_identity_match_ignores_name_change(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Identity is the object_ref, not the name: the node renamed
    # between observe and dispatch still dispatches.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.tree_nodes[1].name = "Text (renamed)"
    # The click must have a real observable effect to confirm: it moves
    # the caret to the start of the text (Codex #213 wave 1, P2 4764730594
    # — focus that was already there before the call proves nothing).
    # Built from the renamed tree (replace() copies, so the pre-call
    # tree keeps caret 4 and the rename rides into the re-observation).
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in fake.tree_nodes
    ]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert result["verified"] is True
    assert result["route"] == "atspi"


def test_set_text_identity_mismatch_is_stale_snapshot(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same identity binding as click(): a shifted tree refuses before
    # set_value is ever called.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.tree_nodes[1].object_ref = ":1.1/org/test/someone-else-9"
    assert (
        _call_error(
            service,
            "host.desktop.set_text",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
        )
        == "stale_snapshot"
    )
    assert not any(entry[0] == "set_value" for entry in fake.calls)


def test_click_password_field_is_hard_deny(service: HostDesktopService, fake: FakeBackend) -> None:
    fake.tree_nodes = _tree_nodes(password_focused=True)
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "password_field"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_click_on_x11_window_is_allowed_via_atspi(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Gate 1: semantic AT-SPI clicks need no portal route, so X11
    # windows are allowed for click/set_text (unlike click_at).
    fake.windows = [_window(client_type="x11")]
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    # The click must have a real observable effect to confirm: it moves
    # the caret to the start of the text (Codex #213 wave 1, P2 4764730594
    # — focus that was already there before the call proves nothing).
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert result["verified"] is True
    assert result["route"] == "atspi"


def test_indicator_unavailable_blocks_control(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    fake.indicator_state = RuntimeError("no such D-Bus name")
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "indicator_unavailable"
    )


# --- click_at (visual) -----------------------------------------------------


def _screenshot(
    scoped_service: HostDesktopService, *, full_screen: bool = False
) -> dict[str, object]:
    # click_at needs a full-screen frame: a window-cropped screenshot's
    # pixels are window-relative and CUL reports no crop origin, so the
    # service refuses cropped frames for coordinate clicks.
    params: dict[str, object] = {"window_id": 1}
    if full_screen:
        params["full_screen"] = True
    result = _call(scoped_service, "host.desktop.screenshot", params)
    return result["screenshot"]  # type: ignore[no-any-return]


def test_click_at_coordinate_mapping_scales(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # U8: screenshot image 1280x720, coordinate space 2560x1440,
    # scale 0.5 (CUL: returned per coordinate pixel) — screenshot
    # pixel (640,360) maps to screen pixel (1280,720).
    # DOT [FINDING] 2026-12-03 15:29: the post-tree nodes carry no
    # object_ref, so the click's effect cannot be confirmed — the
    # positional index is not identity. The coordinate mapping is
    # checked separately from effect confirmation: the backend must
    # still receive the scaled screen coordinates, but the effect
    # stays unverified. (The effect-shape assertions moved to
    # test_click_at_verified_when_focus_moves_to_different_element,
    # where confirmation carries refs.)
    meta = _screenshot(scoped_service, full_screen=True)
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello",
            caret_offset=4,
        ),
        TreeNode(
            index=6,
            role="text",
            name="Second",
            states=("editable",),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="second",
            caret_offset=2,
        ),
        TreeNode(index=7, role="menu bar", bounds={"x": 0, "y": 0, "width": 2560, "height": 30}),
    ]
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert result["route"] == "portal"
    click_calls = [entry for entry in fake.calls if entry[0] == "click_at"]
    assert click_calls[-1][1] == {"x": 1280, "y": 720, "window_id": 1}


def test_click_at_d4_point_maps_like_the_experiment(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # A18 (unit half): the D4 experiment point (931,515) screen came
    # from screenshot pixels at scale 0.5 — (465,257) here.
    meta = _screenshot(scoped_service, full_screen=True)
    # The click must have a real observable effect to confirm (Codex
    # #213 wave 1, P2 4764730594): the caret moves into the text.
    # Without it the re-observation polls to the token deadline (30 s).
    fake.after_action_tree = [
        replace(node, caret_offset=2) if node.index == 5 else node for node in _tree_nodes()
    ]
    _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 465, "y": 257},
    )
    click_calls = [entry for entry in fake.calls if entry[0] == "click_at"]
    assert click_calls[-1][1]["x"] == 930
    assert click_calls[-1][1]["y"] == 514


def test_click_at_out_of_bounds_refused_before_dispatch(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 2000, "y": 10},
        )
        == "out_of_bounds"
    )
    # The window moved after the screenshot: the geometry binding
    # (Codex #213 wave 1, P1 4764730588) refuses with the more precise
    # stale_screenshot — the fresh bounds no longer equal the bounds
    # captured at screenshot time — before any point check runs.
    # (The point would also be outside the moved bounds; the bounds
    # mismatch is diagnosed first because it is the cause.)
    fake.windows = [_window(bounds={"x": 1000, "y": 1000, "width": 500, "height": 500})]
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
        )
        == "stale_screenshot"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_requires_a_fresh_screenshot_of_the_target_window(
    scoped_service: HostDesktopService,
) -> None:
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": "nope", "x": 10, "y": 10},
        )
        == "stale_screenshot"
    )
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 2, "screenshot_id": meta["screenshot_id"], "x": 10, "y": 10},
        )
        == "stale_screenshot"
    )
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "x": 10, "y": 10},
        )
        == "invalid_params"
    )


def test_click_at_x11_and_unknown_windows_refused(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Gate 1: env pins alone do not prove portal-only for X11 windows.
    meta = _screenshot(scoped_service, full_screen=True)
    for client_type in ("x11", "unknown"):
        fake.windows = [_window(client_type=client_type)]
        assert (
            _call_error(
                scoped_service,
                "host.desktop.click_at",
                {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 10, "y": 10},
            )
            == "route_not_guaranteed"
        )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_visual_only_is_unverified_without_effect(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # A14 (unit half): no tree — the click is delivered via the portal
    # (route asserted) but the daemon cannot confirm its effect from
    # pixels, so the result is honestly UNVERIFIED with no effect and
    # a fresh post-click screenshot for the caller to compare.
    # E03-T10 slice C2 (PD-002): the click proceeds only with the
    # caller assertion (allow_unverified_password_status=true) —
    # the password status of the point is unverifiable without a
    # tree. The assertion is not a scoped authorization.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert result["route"] == "portal"
    assert "effect" not in result
    assert result["post_screenshot"] is not None


def test_click_at_visual_only_post_screenshot_failure_is_unverified(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 4, P2 4780436813: the visual-only click_at takes a
    # post-click screenshot AFTER the portal click was sent; when the
    # click closed the window / moved focus, that screenshot raises
    # window_not_focused — and the whole call failed, journaling a
    # delivered click as no_effect. The failure must not mask the click:
    # the answer stays unverified, with no post screenshot.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    orig_screenshot = FakeBackend.screenshot
    calls = {"n": 0}

    def failing_post_screenshot(self: FakeBackend, **kwargs: object) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise DesktopError("window_not_focused", "window lost focus after the click")
        return orig_screenshot(self, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(FakeBackend, "screenshot", failing_post_screenshot)
    meta = _screenshot(scoped_service, full_screen=True)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert result["route"] == "portal"
    assert result["post_screenshot"] is None
    assert "effect" not in result


def test_click_at_into_password_field_refused(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    fake.tree_nodes = _tree_nodes(password_focused=True)
    meta = _screenshot(scoped_service, full_screen=True)
    # The password node covers (100..500, 100..140) screen; screenshot
    # (150,60) at scale 0.5 maps to screen (300,120) — inside it.
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 150, "y": 60},
        )
        == "password_field"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_portal_deny_is_reported_as_denied(service: HostDesktopService, fake: FakeBackend) -> None:
    """A control call the owner refused at the Remote Desktop prompt
    (ok=false + "RemoteDesktop Start denied or cancelled") is reported
    as the typed code "denied" (ADR-A13 / schema §4.10 п.5), not as a
    generic backend_error — the run stops with a clear reason. The
    fake backend returns the Deny the way CUL does (ok=false result);
    the isError path is covered by the live A17 test."""
    fake.action_extra = {
        "ok": False,
        "message": (
            "Input was not sent because the remote desktop portal could "
            "not start; input was not replayed through ydotool: "
            "RemoteDesktop Start denied or cancelled with response code 1"
        ),
    }
    _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
        )
        == "denied"
    )


# --- live-probe regressions (2026-12-02) ----------------------------------


def test_click_at_cropped_screenshot_refused(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # A window-cropped screenshot's pixels are window-relative and CUL
    # reports no crop origin (server.rs:1342), so the service refuses
    # instead of mis-delivering (a maximized window at the screen origin
    # would pass the bounds check with the wrong point).
    meta = _screenshot(service)
    assert meta["cropped_to_window"] is True
    assert (
        _call_error(
            service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
        )
        == "cropped_screenshot"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_full_screen_frame_requires_scope(
    service: HostDesktopService,
) -> None:
    # A window-targeted FULL-SCREEN frame is full-desktop content, so it
    # needs the gate-3 scope exactly like full_desktop (otherwise the
    # scope would be trivially bypassable by passing a window_id).
    assert (
        _call_error(
            service,
            "host.desktop.screenshot",
            {"window_id": 1, "full_screen": True},
        )
        == "full_desktop_not_authorized"
    )
    assert (
        _call_error(
            service,
            "host.desktop.screenshot",
            {"window_id": 1, "full_desktop": True, "full_screen": True},
        )
        == "invalid_params"
    )


def test_click_at_point_beyond_image_but_within_coordinate_space_refused(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # The screenshot bounds check is against the IMAGE dims (1280x720),
    # not the coordinate space (2560x1440): x=1500 is inside the
    # coordinate space but beyond the image, so it is refused before
    # dispatch (the old check against coordinate_width let it through
    # to the window-bounds check).
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 1500, "y": 10},
        )
        == "out_of_bounds"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_tree_node_bounds_translated_to_screen_frame(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # CUL reports tree node bounds WINDOW-RELATIVE (live probe: Text
    # Editor window node (0,0,792,587) vs WindowInfo (884,407,792,587)).
    # The service translates them to the screen frame, so the password
    # check at a screen point finds the node. Without the translation
    # the password node would sit at (100,100) and the click at screen
    # (1100,520) would miss it and be dispatched into a password field.
    fake.windows = [_window(bounds={"x": 884, "y": 407, "width": 792, "height": 587})]
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="window",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 792, "height": 587},
        ),
        TreeNode(
            index=5,
            role="password text",
            name="Password",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 400, "height": 40},
        ),
    ]
    meta = _screenshot(scoped_service, full_screen=True)
    # Screen (1100,520) is inside the translated password node
    # (984,507,400,40); image pixels are (550,260) at scale 0.5.
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 550, "y": 260},
        )
        == "password_field"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_allowlist_accepts_desktop_suffixed_app_id(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Windows report "org.gnome.TextEditor.desktop" (live probe) while
    # the config allowlist names the bare id (schema §9a). The check
    # normalizes the suffix; the verbatim id still goes to the backend
    # (get_app_state needs the suffixed form).
    fake.windows = [_window(app_id="org.gnome.TextEditor.desktop")]
    observed = _call(service, "host.desktop.observe", {"app_id": "org.gnome.TextEditor.desktop"})
    # The click must have a real observable effect to confirm: it moves
    # the caret to the start of the text (Codex #213 wave 1, P2 4764730594
    # — focus that was already there before the call proves nothing).
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert result["verified"] is True
    assert any(
        entry[0] == "get_app_state" and entry[1].get("app_id") == "org.gnome.TextEditor.desktop"
        for entry in fake.calls
    )


def test_elevation_deny_matches_desktop_suffixed_app_id(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same suffix normalization for the elevation hard deny (A19): an
    # elevation window reporting "org.gnome.Shell.desktop" must still
    # be refused, not silently allowed through.
    fake.windows = [_window(app_id="org.gnome.Shell.desktop")]
    observed = _call(service, "host.desktop.observe", {"app_id": "org.gnome.Shell.desktop"})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "elevation_denied"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_set_text_text_box_role_is_editable(service: HostDesktopService, fake: FakeBackend) -> None:
    # Live probe: the GNOME Text Editor editable node is role
    # "text box" (states include "editable") — the old role set missed
    # it, so set_text/type_text into the editor were refused.
    fake.action_verified = True
    # DOT [FINDING] 2026-12-03 19:51 (P1): the post-action tree must
    # carry refs — _text_matches is ref-only now, so a ref-less
    # post-tree can never confirm. CUL always provides refs; the
    # fixture models that.
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="text box",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="new text",
            caret_offset=8,
            object_ref=":1.1/org/test/text-5",
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            object_ref=":1.1/org/test/menubar-7",
        ),
    ]
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.set_text",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
    )
    assert result["verified"] is True


# --- set_text / type_text_focused / press_key ------------------------------


def test_set_text_verified_and_text_never_in_effect(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    fake.action_verified = True
    # DOT [FINDING] 2026-12-03 19:51 (P1): the post-action tree must
    # carry refs — _text_matches is ref-only now, so a ref-less
    # post-tree can never confirm. CUL always provides refs; the
    # fixture models that.
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="new text",
            caret_offset=8,
            object_ref=":1.1/org/test/text-5",
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            object_ref=":1.1/org/test/menubar-7",
        ),
    ]
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.set_text",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
    )
    assert result["verified"] is True
    assert result["route"] == "atspi"
    assert result["effect"]["kind"] == "desktop.type"  # type: ignore[index]
    assert "new text" not in json.dumps(result["effect"])


def test_set_text_unverified_when_cul_not_verified(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    fake.action_verified = False
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    # Short token: the re-observation budget is min(90 s, remaining),
    # so a 3 s token bounds the UNVERIFIED wait.
    result = _call(
        service,
        "host.desktop.set_text",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert "effect" not in result


def test_set_text_unverified_when_other_node_at_index_holds_text(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 19:51 (P1): _text_matches resolved the
    # postcondition by element_index alone — the text of a DIFFERENT
    # node sitting at the index confirmed the effect on the original
    # node. The original node (ref :1.1/org/test/text-5) still holds
    # "hello" at its new index 9; the node now at index 5 already
    # holds "new text". Only the original node's text may confirm.
    fake.action_verified = True
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=9,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello",
            caret_offset=5,
            object_ref=":1.1/org/test/text-5",
        ),
        TreeNode(
            index=5,
            role="text",
            name="Other",
            states=("editable",),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="new text",
            caret_offset=8,
            object_ref=":1.1/org/test/other-5",
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            object_ref=":1.1/org/test/menubar-7",
        ),
    ]
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.set_text",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_set_text_verified_when_original_node_moved_index(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 19:51 (P1): the postcondition binds to
    # the original object_ref, not the index — the original node moved
    # to index 9 and holds the new text, while a different node now
    # sits at index 5 and still holds the old text. The effect on the
    # ORIGINAL node confirms.
    fake.action_verified = True
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=9,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="new text",
            caret_offset=8,
            object_ref=":1.1/org/test/text-5",
        ),
        TreeNode(
            index=5,
            role="text",
            name="Other",
            states=("editable",),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="hello",
            caret_offset=2,
            object_ref=":1.1/org/test/other-5",
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            object_ref=":1.1/org/test/menubar-7",
        ),
    ]
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.set_text",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
    )
    assert result["verified"] is True
    assert result["route"] == "atspi"


def test_set_text_unverified_when_post_tree_has_no_refs(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 19:51 (P1): with no stable ref in the
    # post-action tree there is no binding to the original node — the
    # index alone never certifies it, so the result stays UNVERIFIED
    # (same shape as _typed_text_confirmed's ref-only rule, DOT 19:18).
    # This tree is DELIBERATELY ref-less: a backend that reports no
    # refs (CUL always provides one) can never confirm set_text.
    fake.action_verified = True
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="new text",
            caret_offset=8,
        ),
        TreeNode(index=7, role="menu bar", bounds={"x": 0, "y": 0, "width": 2560, "height": 30}),
    ]
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.set_text",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_type_text_focused_verified(service: HostDesktopService, fake: FakeBackend) -> None:
    # DOT [FINDING] 2026-12-03 19:18 (P1 follow-up): the
    # post-action tree must carry refs — _typed_text_confirmed is
    # ref-only now, so a ref-less post-tree can never confirm. CUL
    # always provides refs; the fixture models that.
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello world",
            caret_offset=11,
            object_ref=":1.1/org/test/text-5",
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            object_ref=":1.1/org/test/menubar-7",
        ),
    ]
    result = _call(service, "host.desktop.type_text_focused", {"window_id": 1, "text": " world"})
    assert result["verified"] is True
    assert result["route"] == "portal"
    assert result["effect"]["kind"] == "desktop.type"  # type: ignore[index]
    assert "world" not in json.dumps(result["effect"])


def _long_app_id_service(
    config: DesktopConfig, fake: FakeBackend, app_id: str
) -> HostDesktopService:
    """Service whose allowlist is exactly one (long) app_id."""
    return HostDesktopService(
        DesktopConfig(
            backend="cul-gnome",
            binary=config.binary,
            sha256=config.sha256,
            allowlist=(app_id,),
            screenshots_dir=config.screenshots_dir,
            screenshots_root_id=config.screenshots_root_id,
            allow_full_desktop_capture=False,
        ),
        backend_factory=lambda: fake,
        effect_emitter=EffectEmitter(),
    )


def test_effect_projection_budgets_full_answer(
    config: DesktopConfig, fake: FakeBackend, wayland: None
) -> None:
    # Codex #213 wave 3, P1 4765426222: the projection alone fits the
    # frame, but the full answer repeats app_id/window_id and adds
    # route/verified — so a long app_id overflows the frame AFTER the
    # input was sent. The pre-dispatch check must budget the worst-case
    # full answer, and the call must be refused before dispatch.
    long_app_id = "a" * 40000
    service = _long_app_id_service(config, fake, long_app_id)
    fake.windows = [_window(app_id=long_app_id)]
    assert (
        _call_error(service, "host.desktop.type_text_focused", {"window_id": 1, "text": "x"})
        == "effect_build_failed"
    )
    # No input was sent: the backend action was never called.
    assert not any(call[0] == "type_text_focused" for call in fake.calls)


def test_effect_projection_allows_moderate_app_id(
    config: DesktopConfig, fake: FakeBackend, wayland: None
) -> None:
    # Same shape with a 1000-char app_id: projection + full answer both
    # fit, so the call proceeds (unverified — the fake does not apply
    # the text) and the input IS sent. The fix must not over-refuse.
    app_id = "a" * 1000
    service = _long_app_id_service(config, fake, app_id)
    fake.windows = [_window(app_id=app_id)]
    result = _call(service, "host.desktop.type_text_focused", {"window_id": 1, "text": "x"})
    assert result["verified"] is False
    assert any(call[0] == "type_text_focused" for call in fake.calls)


def test_type_text_route_xdotool_rejected(service: HostDesktopService, fake: FakeBackend) -> None:
    fake.routes["type_text_focused"] = "xdotool"
    assert (
        _call_error(service, "host.desktop.type_text_focused", {"window_id": 1, "text": "x"})
        == "route_not_portal"
    )


def test_type_text_requires_tree_and_refuses_password(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    fake.tree_nodes = _tree_nodes(visual_only=True)
    assert (
        _call_error(service, "host.desktop.type_text_focused", {"window_id": 1, "text": "x"})
        == "type_text_requires_tree"
    )
    fake.tree_nodes = _tree_nodes(password_focused=True)
    assert (
        _call_error(service, "host.desktop.type_text_focused", {"window_id": 1, "text": "x"})
        == "password_field"
    )
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def _tree_without_focus() -> list[TreeNode]:
    return [
        replace(node, states=tuple(s for s in node.states if s != "focused"))
        for node in _tree_nodes()
    ]


def _tree_with_ambiguous_focus() -> list[TreeNode]:
    return [
        replace(node, states=node.states + ("focused",)) if node.index == 0 else node
        for node in _tree_nodes()
    ]


def test_type_text_focused_refuses_without_unique_focused_node(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 4, P1 4780436819: with no focused node the password /
    # editable checks were skipped (_is_password_node(None) is False, the
    # editable check is guarded by `focused is not None`) and the text
    # went to whatever the OS had focused — possibly a password field.
    # Input needs exactly one known focused editable node.
    fake.tree_nodes = _tree_without_focus()
    assert (
        _call_error(service, "host.desktop.type_text_focused", {"window_id": 1, "text": "x"})
        == "no_focused_element"
    )
    fake.tree_nodes = _tree_with_ambiguous_focus()
    assert (
        _call_error(service, "host.desktop.type_text_focused", {"window_id": 1, "text": "x"})
        == "ambiguous_focus"
    )
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_press_key_allowlist_and_verification(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1): the post-action tree must
    # carry object_refs (CUL always provides them) — a ref-less post
    # tree can no longer confirm anything, not even via disappearance.
    # Left moves the caret (5 -> 4) on the SAME node, so the key
    # confirms via the matched ref + changed signature.
    fake.after_action_tree = [
        replace(node, caret_offset=4) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(service, "host.desktop.press_key", {"window_id": 1, "key": "Left"})
    assert result["verified"] is True
    assert result["route"] == "portal"
    assert result["effect"]["kind"] == "desktop.key"  # type: ignore[index]
    assert result["effect"]["key"] == "Left"  # type: ignore[index]


def test_press_key_rejects_character_and_system_keys(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Gate 6: no character keys exist in the allowlist, so char-by-char
    # typing via press_key is structurally impossible.
    for key in ("a", "Super", "Ctrl+C", "F5", "ArrowLeft"):
        assert (
            _call_error(service, "host.desktop.press_key", {"window_id": 1, "key": key})
            == "key_not_allowed"
        )
    assert not any(entry[0] == "press_key" for entry in fake.calls)


def test_press_key_requires_tree_and_refuses_password(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    fake.tree_nodes = _tree_nodes(visual_only=True)
    assert (
        _call_error(service, "host.desktop.press_key", {"window_id": 1, "key": "Left"})
        == "press_key_requires_tree"
    )
    fake.tree_nodes = _tree_nodes(password_focused=True)
    assert (
        _call_error(service, "host.desktop.press_key", {"window_id": 1, "key": "Left"})
        == "password_field"
    )
    assert not any(entry[0] == "press_key" for entry in fake.calls)


def test_press_key_refuses_without_unique_focused_node(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same class as type_text_focused (sweep): press_key had the identical
    # pattern — _is_password_node(None) is False, dispatch without a
    # verified target.
    fake.tree_nodes = _tree_without_focus()
    assert (
        _call_error(service, "host.desktop.press_key", {"window_id": 1, "key": "Left"})
        == "no_focused_element"
    )
    fake.tree_nodes = _tree_with_ambiguous_focus()
    assert (
        _call_error(service, "host.desktop.press_key", {"window_id": 1, "key": "Left"})
        == "ambiguous_focus"
    )
    assert not any(entry[0] == "press_key" for entry in fake.calls)


def test_press_key_unverified_when_nothing_changes(
    service: HostDesktopService,
) -> None:
    # K1 lesson: a navigation key on an unchanged tree (arrows on an
    # empty box) has no observable effect — UNVERIFIED, never success.
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Left"},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_press_key_delete_confirms_ref_bound_text_change(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 13, P2 4791390053: Delete's only observable
    # effect in an editable field is the text change — hello -> helo
    # at caret=2 — and the node signature (role/bounds/states/caret)
    # is blind to it, so the call stayed unverified and polled the
    # tree up to the request deadline holding the tx lock. The
    # confirmation is a ref-bound text postcondition in the confirmer
    # only: the pre-text is held in memory for the comparison and
    # never reaches the effect journal.
    fake.tree_nodes = [
        replace(node, text="hello", caret_offset=2) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    fake.after_action_tree = [
        replace(node, text="helo", caret_offset=2) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Delete"},
        token=_token(5.0),
    )
    assert result["verified"] is True
    assert result["route"] == "portal"
    assert result["indicator_observed"] is True
    assert result["effect"]["kind"] == "desktop.key"  # type: ignore[index]
    assert result["effect"]["key"] == "Delete"  # type: ignore[index]
    # No field contents anywhere in the answer: the text
    # postcondition lives in the confirmer only.
    assert "hello" not in json.dumps(result) and "helo" not in json.dumps(result)


def test_press_key_delete_unverified_at_end_of_text(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, edge case: Delete at end-of-text changes nothing
    # (caret 5 is the end of "hello") — the text postcondition has no
    # change to confirm, so the result stays unverified, never a false
    # success.
    fake.after_action_tree = list(_tree_nodes())
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Delete"},
        token=_token(2.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_press_key_delete_unverified_without_pre_text(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, edge case: the focused node reports neither text
    # nor value before the key, so there is no baseline to compare
    # against — a text appearing afterwards (on whatever node) must
    # not confirm the Delete.
    fake.tree_nodes = [
        replace(node, text=None, value=None) if node.index == 5 else node for node in _tree_nodes()
    ]
    fake.after_action_tree = [
        replace(node, text="hello", caret_offset=5) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Delete"},
        token=_token(2.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_press_key_delete_unverified_when_other_node_text_changes(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, edge case: the text change must be bound to the
    # ORIGINAL focused node by object_ref — a change on a different
    # node (index 6, "second" -> "seconx") while the focused node is
    # untouched confirms nothing.
    fake.tree_nodes = [
        replace(node, text="hello", caret_offset=2) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    fake.after_action_tree = [
        replace(node, text="seconx") if node.index == 6 else node for node in fake.tree_nodes
    ]
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Delete"},
        token=_token(2.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_press_key_backspace_still_confirms_on_signature(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, regression guard: Backspace is NOT in the
    # text-postcondition shape — it moves the caret, so it keeps
    # confirming exactly as today, on the matched ref + changed
    # signature (caret 5 -> 4, text untouched in the model).
    fake.after_action_tree = [
        replace(node, caret_offset=4) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Backspace"},
        token=_token(5.0),
    )
    assert result["verified"] is True
    assert result["effect"]["key"] == "Backspace"  # type: ignore[index]


def test_focus_addressed_ops_serialize_per_run(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 7, P1 4782114055: two concurrent connections for
    # one run must not interleave the check -> dispatch interval of the
    # focus-addressed ops. press_key(Tab) moves focus to a password
    # field; a type_text_focused that passed its pre-dispatch check on
    # the normal field must not dispatch after that — its check has to
    # run after the Tab completes, and then it refuses password_field.
    # DOT [FINDING] 2026-12-03 20:41 (P1): disappearance no longer
    # confirms, so the Tab cannot rely on the focused text node being
    # gone — it confirms here because focus moved off it (its
    # signature changed) while a password field took focus, so the
    # type call still refuses password_field.
    fake.after_action_tree = [
        replace(node, states=("editable",)) if node.index == 5 else node for node in _tree_nodes()
    ] + [
        TreeNode(
            index=8,
            role="password text",
            name="Password",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 400, "height": 40},
            object_ref=":1.1/org/test/password-8",
        )
    ]
    fake.block_on = threading.Event()
    outcomes: dict[str, object] = {}

    def run_tab() -> None:
        try:
            outcomes["tab"] = _call(
                service,
                "host.desktop.press_key",
                {"window_id": 1, "key": "Tab"},
                token=_token(seconds=15.0),
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["tab_error"] = exc

    def run_type() -> None:
        try:
            outcomes["type"] = _call(
                service,
                "host.desktop.type_text_focused",
                {"window_id": 1, "text": "should-not-type"},
                token=_token(seconds=15.0),
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["type_error"] = exc

    tab_thread = threading.Thread(target=run_tab, daemon=True)
    tab_thread.start()
    deadline = time.monotonic() + 5.0
    while not any(entry[0] == "press_key" for entry in fake.calls):
        assert time.monotonic() < deadline, "press_key never reached dispatch"
        time.sleep(0.05)
    # The Tab is in flight (blocked in dispatch). Start the type call:
    # without per-run serialization it runs its pre-dispatch check NOW,
    # while the Tab is still in flight — and then dispatches into the
    # password field once the Tab lands.
    type_thread = threading.Thread(target=run_type, daemon=True)
    type_thread.start()
    time.sleep(0.5)
    pre_dispatch_reads = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    assert pre_dispatch_reads == 1, (
        "type_text_focused ran its pre-dispatch check while the Tab "
        f"transaction was in flight ({pre_dispatch_reads} get_app_state calls)"
    )
    fake.block_on.set()
    tab_thread.join(timeout=20.0)
    type_thread.join(timeout=20.0)
    assert not tab_thread.is_alive()
    assert not type_thread.is_alive()
    tab_result = outcomes.get("tab")
    assert isinstance(tab_result, dict)
    assert tab_result["verified"] is True
    type_error = outcomes.get("type_error")
    assert isinstance(type_error, BridgeProtocolError)
    assert type_error.code == "password_field"
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_click_serializes_with_type_text_focused_per_run(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT remainder of Codex #213 wave 7, P1 4782114055 (DOT finding
    # 2026-12-03 11:50:46): wave 7 serialized only type_text_focused +
    # press_key. A semantic click in flight can move focus to a password
    # field just the same — a type_text_focused that passed its
    # pre-dispatch check on the normal field must not dispatch after
    # that. One serialization rule must cover ALL control branches of
    # one run, whichever runs first.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    snapshot_id = observed["snapshot_id"]
    # DOT [FINDING] 2026-12-03 20:41 (P1): disappearance no longer
    # confirms, so the click cannot rely on the target being gone —
    # it confirms here because the click moved focus off the target
    # (its signature changed) while a password field took focus, so
    # the type call still refuses password_field.
    fake.after_action_tree = [
        replace(node, states=("editable",)) if node.index == 5 else node for node in _tree_nodes()
    ] + [
        TreeNode(
            index=8,
            role="password text",
            name="Password",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 400, "height": 40},
            object_ref=":1.1/org/test/password-8",
        )
    ]
    fake.block_on = threading.Event()
    outcomes: dict[str, object] = {}

    def run_click() -> None:
        try:
            outcomes["click"] = _call(
                service,
                "host.desktop.click",
                {"snapshot_id": snapshot_id, "element_index": 5},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["click_error"] = exc

    def run_type() -> None:
        try:
            outcomes["type"] = _call(
                service,
                "host.desktop.type_text_focused",
                {"window_id": 1, "text": "should-not-type"},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["type_error"] = exc

    click_thread = threading.Thread(target=run_click, daemon=True)
    click_thread.start()
    deadline = time.monotonic() + 5.0
    while not any(entry[0] == "click_element" for entry in fake.calls):
        assert time.monotonic() < deadline, "click never reached dispatch"
        time.sleep(0.05)
    reads_before = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    # The click is in flight (blocked in dispatch). Start the type call:
    # without one serialization rule for all branches it runs its
    # pre-dispatch check NOW, while the click is still in flight — and
    # then dispatches into the password field once the click lands.
    type_thread = threading.Thread(target=run_type, daemon=True)
    type_thread.start()
    time.sleep(0.5)
    pre_dispatch_reads = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    assert pre_dispatch_reads == reads_before, (
        "type_text_focused ran its pre-dispatch check while the click "
        f"transaction was in flight ({pre_dispatch_reads} get_app_state calls, "
        f"expected {reads_before})"
    )
    fake.block_on.set()
    click_thread.join(timeout=20.0)
    type_thread.join(timeout=20.0)
    assert not click_thread.is_alive()
    assert not type_thread.is_alive()
    click_result = outcomes.get("click")
    assert isinstance(click_result, dict)
    assert click_result["verified"] is True
    type_error = outcomes.get("type_error")
    assert isinstance(type_error, BridgeProtocolError)
    assert type_error.code == "password_field"
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_activate_window_serializes_with_type_text_focused_per_run(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same class as the click remainder (DOT finding 2026-12-03
    # 11:50:46): activate_window changes the focused window by
    # definition, so it must serialize against type_text_focused of the
    # same run — otherwise the type call's pre-dispatch check reads the
    # old window's tree and dispatches after the focus moved.
    fake.after_action_tree = _tree_nodes(password_focused=True)
    fake.block_on = threading.Event()
    outcomes: dict[str, object] = {}

    def run_activate() -> None:
        try:
            outcomes["activate"] = _call(
                service,
                "host.desktop.activate_window",
                {"window_id": 1},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["activate_error"] = exc

    def run_type() -> None:
        try:
            outcomes["type"] = _call(
                service,
                "host.desktop.type_text_focused",
                {"window_id": 1, "text": "should-not-type"},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["type_error"] = exc

    activate_thread = threading.Thread(target=run_activate, daemon=True)
    activate_thread.start()
    deadline = time.monotonic() + 5.0
    while not any(entry[0] == "activate_window" for entry in fake.calls):
        assert time.monotonic() < deadline, "activate_window never reached dispatch"
        time.sleep(0.05)
    reads_before = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    type_thread = threading.Thread(target=run_type, daemon=True)
    type_thread.start()
    time.sleep(0.5)
    pre_dispatch_reads = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    assert pre_dispatch_reads == reads_before, (
        "type_text_focused ran its pre-dispatch check while the "
        "activate_window transaction was in flight "
        f"({pre_dispatch_reads} get_app_state calls, expected {reads_before})"
    )
    fake.block_on.set()
    activate_thread.join(timeout=20.0)
    type_thread.join(timeout=20.0)
    assert not activate_thread.is_alive()
    assert not type_thread.is_alive()
    activate_result = outcomes.get("activate")
    assert isinstance(activate_result, dict)
    assert activate_result["verified"] is True
    type_error = outcomes.get("type_error")
    assert isinstance(type_error, BridgeProtocolError)
    assert type_error.code == "password_field"
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_set_text_serializes_with_type_text_focused_per_run(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same class (DOT finding 2026-12-03 11:50:46): set_text writes
    # through AT-SPI at its target element, which can take focus — it
    # must serialize against type_text_focused of the same run, or the
    # type call's focused-node check goes stale the same way.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    snapshot_id = observed["snapshot_id"]
    fake.after_action_tree = _tree_nodes(password_focused=True)
    fake.block_on = threading.Event()
    outcomes: dict[str, object] = {}

    def run_set_text() -> None:
        try:
            outcomes["set_text"] = _call(
                service,
                "host.desktop.set_text",
                {"snapshot_id": snapshot_id, "element_index": 5, "text": "new"},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["set_text_error"] = exc

    def run_type() -> None:
        try:
            outcomes["type"] = _call(
                service,
                "host.desktop.type_text_focused",
                {"window_id": 1, "text": "should-not-type"},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["type_error"] = exc

    set_text_thread = threading.Thread(target=run_set_text, daemon=True)
    set_text_thread.start()
    deadline = time.monotonic() + 5.0
    while not any(entry[0] == "set_value" for entry in fake.calls):
        assert time.monotonic() < deadline, "set_text never reached dispatch"
        time.sleep(0.05)
    reads_before = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    type_thread = threading.Thread(target=run_type, daemon=True)
    type_thread.start()
    time.sleep(0.5)
    pre_dispatch_reads = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    assert pre_dispatch_reads == reads_before, (
        "type_text_focused ran its pre-dispatch check while the set_text "
        f"transaction was in flight ({pre_dispatch_reads} get_app_state calls, "
        f"expected {reads_before})"
    )
    fake.block_on.set()
    set_text_thread.join(timeout=20.0)
    type_thread.join(timeout=20.0)
    assert not set_text_thread.is_alive()
    assert not type_thread.is_alive()
    # set_text itself completes (unverified: the post-action tree is the
    # password tree, so its text expectation cannot match) — the point
    # is the type call never dispatched while it was in flight.
    assert isinstance(outcomes.get("set_text"), dict)
    type_error = outcomes.get("type_error")
    assert isinstance(type_error, BridgeProtocolError)
    assert type_error.code == "password_field"
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_click_at_serializes_with_type_text_focused_per_run(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same class (DOT finding 2026-12-03 11:50:46): a coordinate click
    # in flight can land on — and focus — a password field, so it must
    # serialize against type_text_focused of the same run.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.after_action_tree = _tree_nodes(password_focused=True)
    fake.block_on = threading.Event()
    outcomes: dict[str, object] = {}

    def run_click_at() -> None:
        try:
            outcomes["click_at"] = _call(
                scoped_service,
                "host.desktop.click_at",
                {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["click_at_error"] = exc

    def run_type() -> None:
        try:
            outcomes["type"] = _call(
                scoped_service,
                "host.desktop.type_text_focused",
                {"window_id": 1, "text": "should-not-type"},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["type_error"] = exc

    click_at_thread = threading.Thread(target=run_click_at, daemon=True)
    click_at_thread.start()
    deadline = time.monotonic() + 5.0
    while not any(entry[0] == "click_at" for entry in fake.calls):
        assert time.monotonic() < deadline, "click_at never reached dispatch"
        time.sleep(0.05)
    reads_before = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    type_thread = threading.Thread(target=run_type, daemon=True)
    type_thread.start()
    time.sleep(0.5)
    pre_dispatch_reads = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    assert pre_dispatch_reads == reads_before, (
        "type_text_focused ran its pre-dispatch check while the click_at "
        f"transaction was in flight ({pre_dispatch_reads} get_app_state calls, "
        f"expected {reads_before})"
    )
    fake.block_on.set()
    click_at_thread.join(timeout=20.0)
    type_thread.join(timeout=20.0)
    assert not click_at_thread.is_alive()
    assert not type_thread.is_alive()
    # click_at itself completes (unverified: the post-action tree is the
    # password tree, so nothing under the point confirms it) — the point
    # is the type call never dispatched while it was in flight.
    assert isinstance(outcomes.get("click_at"), dict)
    type_error = outcomes.get("type_error")
    assert isinstance(type_error, BridgeProtocolError)
    assert type_error.code == "password_field"
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_control_serialization_is_per_run_not_global(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Guard against the over-correction: the transaction lock is per
    # (principal, run) — a control call of a DIFFERENT run must not
    # wait for an in-flight transaction of this run. Two runs proceed
    # independently; only the same run serializes.
    # The two runs use DIFFERENT ops (press_key vs activate_window):
    # two concurrent calls of the SAME op would trip the F6 stale
    # same-op pill quiesce in _check_indicator (the in-flight call's
    # pill shows this op's tool), which is unrelated to serialization
    # and would mask the independence being tested. Both ops dispatch
    # on window_id only — a click would carry a snapshot_id, and the
    # fake refuses a click whose snapshot a later get_app_state
    # replaced, which is a fake strictness, not a serialization
    # failure. The press_key confirms at once because focus moved
    # off its target (its signature changed — DOT [FINDING] 2026-12-03
    # 20:41: disappearance no longer confirms); activate_window
    # re-observes with check=True, so it confirms at once too.
    fake.after_action_tree = [
        replace(node, states=("editable",)) if node.index == 5 else node for node in _tree_nodes()
    ]
    fake.block_on = threading.Event()
    outcomes: dict[str, object] = {}

    def run_first() -> None:
        try:
            outcomes["run-1"] = _call(
                service,
                "host.desktop.press_key",
                {"window_id": 1, "key": "Left"},
                run_id="run-1",
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["run-1_error"] = exc

    def run_second() -> None:
        try:
            outcomes["run-2"] = _call(
                service,
                "host.desktop.activate_window",
                {"window_id": 1},
                run_id="run-2",
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["run-2_error"] = exc

    first_thread = threading.Thread(target=run_first, daemon=True)
    first_thread.start()
    deadline = time.monotonic() + 5.0
    while not any(entry[0] == "press_key" for entry in fake.calls):
        assert time.monotonic() < deadline, "first press_key never reached dispatch"
        time.sleep(0.05)
    reads_before = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    # Wait past one 0.5 s sampler poll before starting the second run:
    # the fake holds a single indicator slot, and the second op's pill
    # would overwrite the first op's — the first call's sampler must
    # observe its own pill first, or the first call ends unverified
    # (a fake artifact, not a serialization failure).
    time.sleep(0.75)
    second_thread = threading.Thread(target=run_second, daemon=True)
    second_thread.start()
    time.sleep(0.5)
    # The second run's pre-dispatch check must have run while the first
    # run's transaction was still in flight — and it must have reached
    # its own dispatch.
    pre_dispatch_reads = sum(1 for entry in fake.calls if entry[0] == "get_app_state")
    assert pre_dispatch_reads == reads_before + 1, (
        "a different run waited on this run's transaction lock "
        f"({pre_dispatch_reads} get_app_state calls, expected {reads_before + 1})"
    )
    assert any(entry[0] == "activate_window" for entry in fake.calls), (
        "the second run never reached dispatch"
    )
    fake.block_on.set()
    first_thread.join(timeout=20.0)
    second_thread.join(timeout=20.0)
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    first_result = outcomes.get("run-1")
    assert isinstance(first_result, dict)
    assert first_result["verified"] is True
    second_result = outcomes.get("run-2")
    assert isinstance(second_result, dict)
    assert second_result["verified"] is True


def test_stop_not_blocked_by_in_flight_control_transaction(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 7, P1 4782114055, lock scope vs STOP: the per-run
    # transaction lock serializes control calls, but STOP must never
    # wait on it — _mark_run_stopped takes only self._lock, never the
    # transaction lock, so a run can always be stopped mid-transaction.
    fake.after_action_tree = [
        replace(node, text="helloXYZ", caret_offset=8) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    fake.block_on = threading.Event()
    outcomes: dict[str, object] = {}

    def run_type() -> None:
        try:
            outcomes["type"] = _call(
                service,
                "host.desktop.type_text_focused",
                {"window_id": 1, "text": "XYZ"},
                token=_token(seconds=15.0),
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["type_error"] = exc

    thread = threading.Thread(target=run_type, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while not any(entry[0] == "type_text_focused" for entry in fake.calls):
        assert time.monotonic() < deadline, "type_text_focused never reached dispatch"
        time.sleep(0.05)
    # The call holds the run's transaction lock (blocked in dispatch).
    # Stopping the run must return promptly, not wait for the lock.
    stopped: dict[str, object] = {}

    def run_stop() -> None:
        service._mark_run_stopped("owner", "run-1")
        stopped["done"] = True

    stop_thread = threading.Thread(target=run_stop, daemon=True)
    stop_thread.start()
    stop_thread.join(timeout=5.0)
    assert not stop_thread.is_alive(), "STOP blocked on the in-flight control transaction"
    assert stopped.get("done") is True
    fake.block_on.set()
    thread.join(timeout=20.0)
    assert not thread.is_alive()
    # The in-flight call completes (its input was already sent); the
    # NEXT call for the stopped run is refused.
    assert (
        _call_error(service, "host.desktop.press_key", {"window_id": 1, "key": "Left"})
        == "run_stopped"
    )


def test_run_tx_locks_released_after_control_completes(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 8, P2 4783631569: the per-(principal, run) lock
    # was never removed — every run left its lock behind forever. A
    # completed transaction (and a refused one, whose entry was created
    # before validation) must release its entry: the map holds only
    # locks of live transactions, never finished runs.
    # DOT [FINDING] 2026-12-03 20:41 (P1): disappearance no longer
    # confirms, so the key confirms here because focus moved off the
    # target (its signature changed), not because it vanished.
    fake.after_action_tree = [
        replace(node, states=("editable",)) if node.index == 5 else node for node in _tree_nodes()
    ]
    fake.indicator_hide_after_s = 0.1
    for run_id in ("run-1", "run-2", "run-3"):
        result = _call(
            service,
            "host.desktop.press_key",
            {"window_id": 1, "key": "Left"},
            run_id=run_id,
        )
        assert isinstance(result, dict)
        assert result["verified"] is True
        assert service._run_tx_locks == {}, f"lock leaked for {run_id}"
        # The action moved focus off the field; restore the
        # normal tree so the next run's pre-dispatch check sees a
        # focused field.
        fake.tree_nodes = _tree_nodes()
    # A refused request (key outside the Q-KEYS allowlist) creates its
    # entry before validation — it must still be released.
    assert (
        _call_error(
            service,
            "host.desktop.press_key",
            {"window_id": 1, "key": "F99"},
            run_id="run-4",
        )
        == "key_not_allowed"
    )
    assert service._run_tx_locks == {}


def test_run_tx_lock_fetches_share_one_lock_until_last_release(
    service: HostDesktopService,
) -> None:
    # Two fetchers of the same run must get the SAME lock object, and
    # the entry must survive until the LAST holder releases it — a
    # naive delete-after-release would hand a second lock to the
    # waiter and silently break the wave-7 Option-A serialization.
    guard_a = service._run_tx_lock("owner", "run-1")
    guard_b = service._run_tx_lock("owner", "run-1")
    assert guard_a._entry is guard_b._entry
    assert len(service._run_tx_locks) == 1
    with guard_a:
        # guard_b still references the entry: no deletion mid-flight.
        assert len(service._run_tx_locks) == 1
    assert len(service._run_tx_locks) == 1
    with guard_b:
        pass
    assert service._run_tx_locks == {}


def test_concurrent_fetchers_share_one_tx_lock(service: HostDesktopService) -> None:
    # While one thread holds the run's transaction, a concurrent
    # fetcher for the SAME run must receive the same lock (and block
    # on it) — never a second lock for the same run.
    entered = threading.Event()
    release = threading.Event()
    seen: dict[str, object] = {}

    def holder() -> None:
        with service._run_tx_lock("owner", "run-1") as lock:
            seen["held"] = lock
            entered.set()
            # Longer than the main thread's join below: the holder
            # must still be waiting when the main thread checks that
            # the fetcher is blocked (both timeouts racing at 5 s
            # made this test flaky).
            assert release.wait(timeout=10.0)

    def fetcher() -> None:
        assert entered.wait(timeout=5.0)
        guard = service._run_tx_lock("owner", "run-1")
        with guard as lock:
            seen["fetched"] = lock

    holder_thread = threading.Thread(target=holder, daemon=True)
    holder_thread.start()
    fetcher_thread = threading.Thread(target=fetcher, daemon=True)
    fetcher_thread.start()
    fetcher_thread.join(timeout=2.0)
    # The fetcher is blocked on the held lock, not finished.
    assert fetcher_thread.is_alive()
    assert seen["held"] is not None
    release.set()
    holder_thread.join(timeout=10.0)
    fetcher_thread.join(timeout=10.0)
    assert not holder_thread.is_alive()
    assert not fetcher_thread.is_alive()
    assert seen["held"] is seen["fetched"]
    assert service._run_tx_locks == {}


# --- STOP / cancel / window change (U7, U10) -------------------------------


def test_stop_run_kills_backend_and_blocks_further_input(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    _call(service, "host.desktop.list_windows", {})
    assert fake.spawn_count >= 1
    stopped = service.stop_run("owner", "run-1")
    assert stopped == {"run_id": "run-1", "desktop": {"stopped": True, "unconfirmed": False}}
    assert fake.stopped is True
    assert service.stop_run("owner", "run-1") is None
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )


def test_shutdown_kills_all_backends(service: HostDesktopService, fake: FakeBackend) -> None:
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    _call(service, "host.desktop.list_windows", {}, run_id="run-2")
    service.shutdown()
    assert fake.stopped is True


def _blocking_stop(
    monkeypatch: pytest.MonkeyPatch,
    *,
    started: threading.Event,
    release: threading.Event,
    calls: list[None],
    timeout: float = 10.0,
) -> None:
    """Patch FakeBackend.stop to block until `release` (or `timeout`).

    Models a slow CUL kill (SIGTERM wait + SIGKILL). The timeout keeps
    a red test failing instead of hanging: before the fix, a repeat
    STOP returned None at once (and shutdown() returned at once);
    after the fix both join the in-flight kill.
    """
    orig_stop = FakeBackend.stop

    def blocking_stop(self: FakeBackend) -> bool:
        calls.append(None)
        started.set()
        assert release.wait(timeout=timeout)
        return orig_stop(self)

    monkeypatch.setattr(FakeBackend, "stop", blocking_stop)


def test_repeat_stop_run_joins_inflight_stop(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Greptile #213 (STOP/shutdown race): stop_run() popped the
    # backend before backend.stop() returned, so a repeat STOP saw
    # None and reported success while CUL was still alive. The repeat
    # STOP must join the in-flight kill and report stopped only after
    # it finishes — and must not kill twice.
    _call(service, "host.desktop.list_windows", {})
    started = threading.Event()
    release = threading.Event()
    calls: list[None] = []
    _blocking_stop(monkeypatch, started=started, release=release, calls=calls)
    first: list[dict[str, object] | None] = []
    second: list[dict[str, object] | None] = []
    t1 = threading.Thread(target=lambda: first.append(service.stop_run("owner", "run-1")))
    t1.start()
    assert started.wait(timeout=5.0)
    t2 = threading.Thread(target=lambda: second.append(service.stop_run("owner", "run-1")))
    t2.start()
    try:
        t2.join(timeout=1.0)
        assert not second, "repeat STOP answered while the first kill was still running"
    finally:
        # Always release: on unfixed code the assert above fails and
        # the first STOP would otherwise sit blocked for the full
        # 10s stop timeout with no one left to release it.
        release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert first == [{"run_id": "run-1", "desktop": {"stopped": True, "unconfirmed": False}}]
    assert second == [{"run_id": "run-1", "desktop": {"stopped": True, "unconfirmed": False}}]
    assert len(calls) == 1
    assert fake.stopped is True


def test_shutdown_waits_for_inflight_stop(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Greptile #213 (STOP/shutdown race): shutdown() collected only
    # _backends, so a backend popped by stop_run() but not yet stopped
    # was missed and the daemon could exit with CUL still alive.
    # shutdown() must wait for the in-flight kill.
    _call(service, "host.desktop.list_windows", {})
    started = threading.Event()
    release = threading.Event()
    calls: list[None] = []
    _blocking_stop(monkeypatch, started=started, release=release, calls=calls)
    t1 = threading.Thread(target=lambda: service.stop_run("owner", "run-1"))
    t1.start()
    assert started.wait(timeout=5.0)
    shutdown_done = threading.Event()
    t2 = threading.Thread(target=lambda: (service.shutdown(), shutdown_done.set()))
    t2.start()
    try:
        t2.join(timeout=1.0)
        assert not shutdown_done.is_set(), "shutdown returned while a STOP kill was still running"
    finally:
        # Same as the repeat-STOP test: always release, so a failing
        # assertion does not strand the first STOP for 10s.
        release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert shutdown_done.is_set()
    assert fake.stopped is True


# --- Codex #213 wave 3, A6: spawn/doctor must not hold the lock -----------


def _blocking_spawn(
    monkeypatch: pytest.MonkeyPatch,
    *,
    started: threading.Event,
    release: threading.Event,
    timeout: float = 5.0,
) -> None:
    """Patch FakeBackend.spawn to block until `release` (or `timeout`).

    Models a slow CUL spawn (up to 30 s). The timeout keeps a red test
    failing instead of hanging: before the fix, stop_run blocks on the
    lock until the spawn finishes (~timeout); after the fix it returns
    immediately.
    """
    orig_spawn = FakeBackend.spawn

    def blocking_spawn(
        self: FakeBackend, *, for_read: bool = False, token: CancelToken | None = None
    ) -> None:
        started.set()
        release.wait(timeout=timeout)
        orig_spawn(self, for_read=for_read, token=token)

    monkeypatch.setattr(FakeBackend, "spawn", blocking_spawn)


def _gate_first_stop_one(
    service: HostDesktopService, *, reached: threading.Event, release: threading.Event
) -> None:
    """Pause the first _stop_one call before it registers its backend.

    Models a scheduler pause in the pending->stopping handoff window
    (DOT P1 2026-12-13, #358): _backend_for has released the lock
    after settling the pending spawn, but the finally _stop_one has
    not yet registered the unpublished backend as stopping. Later
    _stop_one calls (a concurrent stop_run re-probing) pass through.
    """
    orig_stop_one = service._stop_one
    calls = 0
    calls_lock = threading.Lock()

    def gated_stop_one(run_key: tuple[str | None, str | None], backend: FakeBackend) -> bool:
        nonlocal calls
        with calls_lock:
            calls += 1
            first = calls == 1
        if first:
            reached.set()
            release.wait(timeout=10.0)
        return orig_stop_one(run_key, backend)

    service._stop_one = gated_stop_one  # type: ignore[method-assign]


def _blocking_first_stop(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_target: Callable[[FakeBackend], bool],
    started: threading.Event,
    release: threading.Event,
) -> None:
    """The target backend's first stop() blocks until released.

    The return value is the fake's stop_confirmed (tests set it
    False: the kill ran but death is unconfirmed).
    """
    orig_stop = FakeBackend.stop
    calls = 0
    calls_lock = threading.Lock()

    def blocking_stop(self: FakeBackend) -> bool:
        nonlocal calls
        if is_target(self):
            with calls_lock:
                calls += 1
                first = calls == 1
            if first:
                started.set()
                release.wait(timeout=10.0)
        return orig_stop(self)

    monkeypatch.setattr(FakeBackend, "stop", blocking_stop)


def test_stop_run_unconfirmed_kill_does_not_claim_stopped(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21: a normal return of stop()
    # is not proof the tree died — the bounded kill can time out with
    # the tree alive. stop_run must not report stopped: True for an
    # unconfirmed kill, while the stopped-run mark (blocking new
    # commands) still lands. On unfixed code this fails: stop_run
    # returned {"stopped": True, "unconfirmed": False} for any normally-returning stop().
    _call(service, "host.desktop.list_windows", {})
    assert fake.spawn_count >= 1
    fake.stop_confirmed = False
    stopped = service.stop_run("owner", "run-1")
    assert stopped == {"run_id": "run-1", "desktop": {"stopped": False, "unconfirmed": True}}
    assert fake.stop_calls == 1
    assert fake.stopped is True
    # The mark still blocks new commands: a control call is refused.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )


def test_repeat_stop_run_reprobes_unconfirmed_kill(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21: an unconfirmed kill keeps
    # its entry so a repeat STOP can re-probe it — the tree may have
    # died since (a pending SIGKILL taking effect). The repeat STOP
    # reports stopped: True only when the re-probe confirms, and it
    # calls stop() again (it does not just re-read a cached flag).
    # On unfixed code the repeat STOP returned None (no backend, no
    # entry) and the daemon answered the vacuous stopped: True.
    _call(service, "host.desktop.list_windows", {})
    fake.stop_confirmed = False
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": False, "unconfirmed": True},
    }
    assert fake.stop_calls == 1
    # The tree dies between the two STOPs; the repeat re-probes.
    fake.stop_confirmed = True
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": True, "unconfirmed": False},
    }
    assert fake.stop_calls == 2
    # A further STOP finds no backend and no unconfirmed entry: the
    # vacuous answer (the run is stopped, nothing left to kill).
    assert service.stop_run("owner", "run-1") is None


def test_shutdown_reprobes_unconfirmed_stop(service: HostDesktopService, fake: FakeBackend) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21 (safe cleanup): an
    # unconfirmed kill must stay reachable for shutdown() — the
    # backend is not dropped from every registry while its tree may
    # still be alive. shutdown() re-probes it; here the tree has
    # died by then, so the re-probe confirms. On unfixed code
    # shutdown() never called stop() again (stop_calls stayed 1).
    _call(service, "host.desktop.list_windows", {})
    fake.stop_confirmed = False
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": False, "unconfirmed": True},
    }
    assert fake.stop_calls == 1
    fake.stop_confirmed = True
    service.shutdown()
    assert fake.stop_calls == 2
    assert fake.stopped is True


def test_unconfirmed_stop_entry_retained_past_expired_mark(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # STOP/TTL slice S (DOT P1 2026-12-13, TD variant B): REWRITTEN
    # from test_unconfirmed_stop_entry_pruned_with_expired_mark, which
    # encoded the defect — the unconfirmed entry was pruned with the
    # expired mark, after which a repeat STOP answered the vacuous
    # stopped: true and the run could spawn again. Expiry is
    # retention, not proof of death: the entry and the mark survive
    # it, a repeat STOP re-probes and stays unconfirmed, and new
    # control input stays refused.
    _call(service, "host.desktop.list_windows", {})
    fake.stop_confirmed = False
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": False, "unconfirmed": True},
    }
    run_key = ("owner", "run-1")
    assert run_key in service._stopping_backends
    # Age the mark past its expiry, then trigger a prune with a STOP
    # for another run (stop_run prunes first, under the lock).
    service._stopped_runs[run_key] = time.monotonic() - 1.0
    assert service.stop_run("owner", "run-2") is None
    assert run_key in service._stopping_backends
    assert run_key in service._stopped_runs
    # The ban on new actions for the same run survives expiry.
    with pytest.raises(DesktopError) as excinfo:
        service._backend_for("owner", "run-1", for_control=True)
    assert excinfo.value.code == "run_stopped"
    # A repeat STOP after expiry re-probes; still unconfirmed, never
    # the vacuous stopped: true.
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": False, "unconfirmed": True},
    }
    # Once the tree dies, the repeat STOP confirms and unregisters;
    # the mark is refreshed by a full retention TTL from the
    # confirmation, so confirmation past the original expiry does
    # not instantly re-admit the stopped run.
    fake.stop_confirmed = True
    service._stopped_runs[run_key] = time.monotonic() - 1.0
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": True, "unconfirmed": False},
    }
    assert run_key not in service._stopping_backends
    assert service._stopped_runs[run_key] > time.monotonic() + 590.0


def _distinct_service(
    config: DesktopConfig,
) -> tuple[HostDesktopService, list[FakeBackend]]:
    created: list[FakeBackend] = []

    def factory() -> FakeBackend:
        backend = FakeBackend()
        created.append(backend)
        return backend

    service = HostDesktopService(config, backend_factory=factory, effect_emitter=EffectEmitter())
    return service, created


def test_retained_unconfirmed_stops_bound_capacity_fail_closed(
    config: DesktopConfig, wayland: None
) -> None:
    # Slice S bounded capacity: retained unconfirmed kills hold their
    # MAX_LIVE_BACKENDS slots. At the cap, a new spawn is refused
    # fail-closed (too_many_backends) instead of evicting a live
    # risk; confirming one retained kill frees exactly one slot.
    service, created = _distinct_service(config)
    for i in range(MAX_LIVE_BACKENDS):
        _call(service, "host.desktop.list_windows", {}, run_id=f"run-{i}")
    for backend in created:
        backend.stop_confirmed = False
    for i in range(MAX_LIVE_BACKENDS):
        stopped = service.stop_run("owner", f"run-{i}")
        assert stopped is not None
        assert stopped["desktop"] == {"stopped": False, "unconfirmed": True}
    assert service._unconfirmed_stop_count() == MAX_LIVE_BACKENDS
    assert (
        _call_error(service, "host.desktop.list_windows", {}, run_id="run-new")
        == "too_many_backends"
    )
    # Age every mark past expiry: retention must not free a slot.
    for i in range(MAX_LIVE_BACKENDS):
        service._stopped_runs[("owner", f"run-{i}")] = time.monotonic() - 1.0
    assert (
        _call_error(service, "host.desktop.list_windows", {}, run_id="run-new")
        == "too_many_backends"
    )
    created[0].stop_confirmed = True
    assert service.stop_run("owner", "run-0") == {
        "run_id": "run-0",
        "desktop": {"stopped": True, "unconfirmed": False},
    }
    _call(service, "host.desktop.list_windows", {}, run_id="run-new")
    assert ("owner", "run-new") in service._backends


def test_lru_eviction_unconfirmed_kill_retained_and_refuses_spawn(
    config: DesktopConfig, wayland: None
) -> None:
    # Slice S: LRU eviction is not proof of death. When the evicted
    # backend's kill is unconfirmed, it is retained, keeps its cap
    # slot, and the spawn that eviction would have funded is refused
    # fail-closed; the evicted run itself refuses new control input
    # typed (desktop_stop_unconfirmed) until the tree confirms dead.
    service, created = _distinct_service(config)
    for i in range(MAX_LIVE_BACKENDS):
        _call(service, "host.desktop.list_windows", {}, run_id=f"run-{i}")
    now = time.monotonic()
    for i in range(MAX_LIVE_BACKENDS):
        service._backend_last_used[("owner", f"run-{i}")] = now - (
            BACKEND_IDLE_TTL_S - i * 10 - 100
        )
    created[0].stop_confirmed = False
    assert (
        _call_error(service, "host.desktop.list_windows", {}, run_id="run-16")
        == "too_many_backends"
    )
    assert ("owner", "run-0") in service._stopping_backends
    assert ("owner", "run-16") not in service._backends
    with pytest.raises(DesktopError) as excinfo:
        service._backend_for("owner", "run-0", for_control=True)
    assert excinfo.value.code == "desktop_stop_unconfirmed"
    # The tree dies: the next control fetch re-probes, confirms, and
    # spawns fresh.
    created[0].stop_confirmed = True
    backend = service._backend_for("owner", "run-0", for_control=True)
    assert backend is created[-1]
    assert ("owner", "run-0") not in service._stopping_backends


def test_stop_run_scoped_to_principal(config: DesktopConfig, wayland: None) -> None:
    # Slice S: STOP is scoped (principal_id, run_id) — another
    # principal's STOP neither kills nor unblocks the owner's run,
    # and the owner's unconfirmed kill stays retained under the
    # owner's key only.
    service, created = _distinct_service(config)
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    created[0].stop_confirmed = False
    # Foreign principal: no backend under that key, mark lands there.
    assert service.stop_run("mallory", "run-1") is None
    assert created[0].stop_calls == 0
    assert ("owner", "run-1") in service._backends
    # Owner STOP: unconfirmed, retained under the owner key.
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": False, "unconfirmed": True},
    }
    # Foreign repeat STOP does not re-probe or confirm the owner's kill.
    created[0].stop_confirmed = True
    assert service.stop_run("mallory", "run-1") is None
    assert ("owner", "run-1") in service._stopping_backends
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": True, "unconfirmed": False},
    }


def test_mark_run_stopped_unconfirmed_kill_retained(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Slice S sweep: the internal _mark_run_stopped path (unverified
    # window change) discarded the kill outcome — the same
    # vacuous-stopped class as the TTL prune. An unconfirmed internal
    # kill is retained and a repeat STOP re-probes it.
    _call(service, "host.desktop.list_windows", {})
    fake.stop_confirmed = False
    service._mark_run_stopped("owner", "run-1")
    assert ("owner", "run-1") in service._stopping_backends
    service._stopped_runs[("owner", "run-1")] = time.monotonic() - 1.0
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": False, "unconfirmed": True},
    }
    fake.stop_confirmed = True
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": True, "unconfirmed": False},
    }


def test_backend_spawn_does_not_block_stop_run(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Codex #213 wave 3, P1 4765426205: _backend_for held self._lock
    # during backend.spawn() (up to 30 s), so stop_run could not get the
    # lock and the 5 s host.process.stop timed out. Spawn runs outside
    # the lock; stop_run completes while a spawn is in flight, and a run
    # stopped mid-spawn never gets the fresh backend.
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    started = threading.Event()
    release = threading.Event()
    _blocking_spawn(monkeypatch, started=started, release=release)
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["backend"] = service._backend_for("owner", "run-9", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert started.wait(timeout=10.0)
    started_t = time.monotonic()
    stopped = service.stop_run("owner", "run-9")
    elapsed = time.monotonic() - started_t
    assert elapsed < 2.0
    # DOT P1 2026-12-13 (#358): a pending spawn is an unconfirmed
    # settlement — STOP must not answer None (the daemon reads None
    # as stopped: true) while the launch has not settled.
    assert stopped == {
        "run_id": "run-9",
        "desktop": {"stopped": False, "unconfirmed": True},
    }
    release.set()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    # The run was stopped while the spawn ran: the fresh backend is
    # stopped, not published, and the caller is refused.
    error = outcome.get("error")
    assert isinstance(error, DesktopError)
    assert error.code == "run_stopped"
    assert fake.stopped is True
    assert fake.spawn_count == 1
    # The spawn settled and its backend was stopped confirmed: a
    # repeat STOP now finds nothing alive or launching.
    assert service.stop_run("owner", "run-9") is None


def test_pending_handoff_run_stopped_stop_run_not_none(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # DOT P1 2026-12-13 (#358): Phase 3 settled the pending spawn
    # under the lock but registered the unpublished backend as
    # stopping only later, in the finally _stop_one. A stop_run
    # landing in that window saw pending=0 and no entry and answered
    # None (read by the daemon as stopped: true) while the spawned
    # tree's kill was still unconfirmed. The handoff must be atomic:
    # pending is settled in the same lock hold that registers the
    # backend as stopping (or publishes it).
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    fake.stop_confirmed = False
    spawn_started = threading.Event()
    spawn_release = threading.Event()
    gap_reached = threading.Event()
    gap_release = threading.Event()
    stop_started = threading.Event()
    stop_release = threading.Event()
    _blocking_spawn(monkeypatch, started=spawn_started, release=spawn_release, timeout=10.0)
    _gate_first_stop_one(service, reached=gap_reached, release=gap_release)
    _blocking_first_stop(
        monkeypatch,
        is_target=lambda backend: backend is fake,
        started=stop_started,
        release=stop_release,
    )
    outcome: dict[str, object] = {}
    stop_outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["backend"] = service._backend_for("owner", "run-9", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    def run_stop() -> None:
        stop_outcome["result"] = service.stop_run("owner", "run-9")

    fetch_thread = threading.Thread(target=run, daemon=True)
    stop_thread = threading.Thread(target=run_stop, daemon=True)
    try:
        fetch_thread.start()
        assert spawn_started.wait(timeout=10.0)
        # STOP lands mid-spawn: pending spawn, unconfirmed settlement.
        assert service.stop_run("owner", "run-9") == {
            "run_id": "run-9",
            "desktop": {"stopped": False, "unconfirmed": True},
        }
        spawn_release.set()
        # The fetch refused the fresh backend (run_stopped) and is
        # paused in the handoff window before its finally stop.
        assert gap_reached.wait(timeout=10.0)
        stop_thread.start()
        deadline = time.monotonic() + 2.0
        while stop_thread.is_alive() and not stop_started.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert stop_started.is_set(), (
            "concurrent stop_run returned "
            f"{stop_outcome.get('result')!r} while the unpublished "
            "backend's kill was unconfirmed"
        )
        assert stop_thread.is_alive()
        stop_release.set()
        stop_thread.join(timeout=10.0)
        assert not stop_thread.is_alive()
        assert stop_outcome["result"] == {
            "run_id": "run-9",
            "desktop": {"stopped": False, "unconfirmed": True},
        }
        gap_release.set()
        fetch_thread.join(timeout=10.0)
        assert not fetch_thread.is_alive()
        error = outcome.get("error")
        assert isinstance(error, DesktopError)
        assert error.code == "run_stopped"
        # The unconfirmed tree stays retained for a repeat STOP.
        entry = service._stopping_backends.get(("owner", "run-9"))
        assert entry is not None and fake in entry.backends
        assert ("owner", "run-9") not in service._pending_spawns
    finally:
        spawn_release.set()
        stop_release.set()
        gap_release.set()
        fetch_thread.join(timeout=10.0)
        stop_thread.join(timeout=10.0)


def test_pending_handoff_duplicate_stop_run_not_stopped(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # DOT P1 2026-12-13 (#358), duplicate path: the losing spawn
    # settled its pending count in Phase 3 but registered as
    # stopping only in the finally _stop_one, so a stop_run in that
    # window confirmed the winner and answered stopped: true while
    # the loser's tree was still possibly alive.
    created: list[FakeBackend] = []
    spawn_started = [threading.Event(), threading.Event()]
    spawn_release = [threading.Event(), threading.Event()]
    gap_reached = threading.Event()
    gap_release = threading.Event()
    stop_started = threading.Event()
    stop_release = threading.Event()
    orig_spawn = FakeBackend.spawn

    def blocking_spawn(
        self: FakeBackend, *, for_read: bool = False, token: CancelToken | None = None
    ) -> None:
        index = created.index(self)
        spawn_started[index].set()
        spawn_release[index].wait(timeout=10.0)
        orig_spawn(self, for_read=for_read, token=token)

    monkeypatch.setattr(FakeBackend, "spawn", blocking_spawn)

    def factory() -> FakeBackend:
        backend = FakeBackend()
        created.append(backend)
        return backend

    service = HostDesktopService(config, backend_factory=factory, effect_emitter=EffectEmitter())
    _gate_first_stop_one(service, reached=gap_reached, release=gap_release)
    _blocking_first_stop(
        monkeypatch,
        is_target=lambda backend: len(created) > 1 and backend is created[1],
        started=stop_started,
        release=stop_release,
    )
    outcomes: list[dict[str, object]] = [{}, {}]
    stop_outcome: dict[str, object] = {}

    def run(i: int) -> None:
        try:
            outcomes[i]["backend"] = service._backend_for("owner", "run-9", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes[i]["error"] = exc

    def run_stop() -> None:
        stop_outcome["result"] = service.stop_run("owner", "run-9")

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(2)]
    stop_thread = threading.Thread(target=run_stop, daemon=True)
    try:
        threads[0].start()
        assert spawn_started[0].wait(timeout=10.0)
        threads[1].start()
        assert spawn_started[1].wait(timeout=10.0)
        winner, loser = created[0], created[1]
        loser.stop_confirmed = False
        # The first spawn publishes; the second loses the race.
        spawn_release[0].set()
        threads[0].join(timeout=10.0)
        assert not threads[0].is_alive()
        assert outcomes[0].get("backend") is winner
        spawn_release[1].set()
        # The loser returned the winner and is paused in the handoff
        # window before its finally stop.
        assert gap_reached.wait(timeout=10.0)
        stop_thread.start()
        deadline = time.monotonic() + 2.0
        while stop_thread.is_alive() and not stop_started.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert stop_started.is_set(), (
            "concurrent stop_run returned "
            f"{stop_outcome.get('result')!r} while the duplicate "
            "backend's kill was unconfirmed"
        )
        assert stop_thread.is_alive()
        stop_release.set()
        stop_thread.join(timeout=10.0)
        assert not stop_thread.is_alive()
        assert stop_outcome["result"] == {
            "run_id": "run-9",
            "desktop": {"stopped": False, "unconfirmed": True},
        }
        gap_release.set()
        threads[1].join(timeout=10.0)
        assert not threads[1].is_alive()
        assert outcomes[1].get("backend") is winner
        # Winner confirmed and dropped; loser retained unconfirmed.
        entry = service._stopping_backends.get(("owner", "run-9"))
        assert entry is not None and entry.backends == [loser]
        assert ("owner", "run-9") not in service._pending_spawns
    finally:
        for event in spawn_release:
            event.set()
        stop_release.set()
        gap_release.set()
        for thread in threads:
            thread.join(timeout=10.0)
        stop_thread.join(timeout=10.0)


def test_pending_handoff_spawn_exception_stop_run_not_none(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # DOT P1 2026-12-13 (#358), spawn-exception path: the pending
    # count was settled in the except handler but the partially
    # started backend registered as stopping only in the finally
    # _stop_one — the same None window as the Phase 3 paths.
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    fake.stop_confirmed = False
    gap_reached = threading.Event()
    gap_release = threading.Event()
    stop_started = threading.Event()
    stop_release = threading.Event()

    def failing_spawn(
        self: FakeBackend, *, for_read: bool = False, token: CancelToken | None = None
    ) -> None:
        raise DesktopError("desktop_unavailable", "spawn blew up mid-start")

    monkeypatch.setattr(FakeBackend, "spawn", failing_spawn)
    _gate_first_stop_one(service, reached=gap_reached, release=gap_release)
    _blocking_first_stop(
        monkeypatch,
        is_target=lambda backend: backend is fake,
        started=stop_started,
        release=stop_release,
    )
    outcome: dict[str, object] = {}
    stop_outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["backend"] = service._backend_for("owner", "run-9", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    def run_stop() -> None:
        stop_outcome["result"] = service.stop_run("owner", "run-9")

    fetch_thread = threading.Thread(target=run, daemon=True)
    stop_thread = threading.Thread(target=run_stop, daemon=True)
    try:
        fetch_thread.start()
        assert gap_reached.wait(timeout=10.0)
        stop_thread.start()
        deadline = time.monotonic() + 2.0
        while stop_thread.is_alive() and not stop_started.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert stop_started.is_set(), (
            "concurrent stop_run returned "
            f"{stop_outcome.get('result')!r} while the partially "
            "started backend's kill was unconfirmed"
        )
        stop_release.set()
        stop_thread.join(timeout=10.0)
        assert not stop_thread.is_alive()
        assert stop_outcome["result"] == {
            "run_id": "run-9",
            "desktop": {"stopped": False, "unconfirmed": True},
        }
        gap_release.set()
        fetch_thread.join(timeout=10.0)
        assert not fetch_thread.is_alive()
        error = outcome.get("error")
        assert isinstance(error, DesktopError)
        assert error.code == "desktop_unavailable"
        entry = service._stopping_backends.get(("owner", "run-9"))
        assert entry is not None and fake in entry.backends
        assert ("owner", "run-9") not in service._pending_spawns
    finally:
        stop_release.set()
        gap_release.set()
        fetch_thread.join(timeout=10.0)
        stop_thread.join(timeout=10.0)


def test_backend_factory_raise_settles_pending(config: DesktopConfig, wayland: None) -> None:
    # DOT P1 2026-12-13 (#358), same class: a factory raise left
    # the pending-spawn count in place forever — stop_run stayed
    # unconfirmed and the cap slot leaked. No backend exists, so
    # settling the pending count is the whole cleanup.
    def failing_factory() -> FakeBackend:
        raise RuntimeError("factory blew up")

    service = HostDesktopService(
        config, backend_factory=failing_factory, effect_emitter=EffectEmitter()
    )
    with pytest.raises(RuntimeError, match="factory blew up"):
        service._backend_for("owner", "run-9", for_control=True)
    assert ("owner", "run-9") not in service._pending_spawns
    assert service.stop_run("owner", "run-9") is None


def test_doctor_spawn_raise_stops_partial_backend(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT P1 2026-12-13 (#358), doctor leg of the same class: a
    # spawn() raise skipped _stop_one entirely, orphaning the
    # partially started tree while the cap reservation was
    # released at the end of the probe.
    fake.stop_confirmed = False

    def failing_spawn(
        self: FakeBackend, *, for_read: bool = False, token: CancelToken | None = None
    ) -> None:
        raise DesktopError("desktop_unavailable", "spawn blew up mid-start")

    monkeypatch.setattr(FakeBackend, "spawn", failing_spawn)
    available, doctor = service._doctor_cached(force=True)
    assert available is False
    assert "error" in doctor
    assert fake.stop_calls == 1
    entry = service._stopping_backends.get(_DOCTOR_RESERVATION_KEY)
    assert entry is not None and fake in entry.backends
    assert _DOCTOR_RESERVATION_KEY not in service._pending_spawns


def test_repeat_stop_joining_inflight_stop_with_pending_spawn_not_stopped(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # Review 6318485458 P2 (#358): the join branch of stop_run
    # answered stopped: True when the in-flight STOP confirmed and
    # unregistered the entry during done.wait() — without checking
    # _pending_spawns. A read spawn of the same run reserved in that
    # window can still publish a live backend after the STOP, so the
    # joined answer must be unconfirmed while the spawn is pending.
    # On unfixed code the second STOP answers stopped: True.
    service, created = _distinct_service(config)
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    first_backend = created[0]
    stop_started = threading.Event()
    stop_release = threading.Event()
    _blocking_first_stop(
        monkeypatch,
        is_target=lambda backend: backend is first_backend,
        started=stop_started,
        release=stop_release,
    )
    spawn_started = threading.Event()
    spawn_release = threading.Event()
    orig_spawn = FakeBackend.spawn

    def blocking_spawn(
        self: FakeBackend, *, for_read: bool = False, token: CancelToken | None = None
    ) -> None:
        if len(created) > 1 and self is created[1]:
            spawn_started.set()
            spawn_release.wait(timeout=10.0)
        orig_spawn(self, for_read=for_read, token=token)

    monkeypatch.setattr(FakeBackend, "spawn", blocking_spawn)
    first: list[dict[str, object] | None] = []
    second: list[dict[str, object] | None] = []
    fetch_outcome: dict[str, object] = {}
    t1 = threading.Thread(target=lambda: first.append(service.stop_run("owner", "run-1")))
    t2 = threading.Thread(target=lambda: second.append(service.stop_run("owner", "run-1")))

    def fetch_read() -> None:
        try:
            fetch_outcome["backend"] = service._backend_for("owner", "run-1", for_control=False)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            fetch_outcome["error"] = exc

    fetch_thread = threading.Thread(target=fetch_read, daemon=True)
    try:
        t1.start()
        assert stop_started.wait(timeout=10.0)
        # A read spawn of the same run reserves while the first STOP
        # is in flight (reads stay allowed on a stopped run).
        fetch_thread.start()
        assert spawn_started.wait(timeout=10.0)
        assert service._pending_spawns.get(("owner", "run-1"), 0) == 1
        # The repeat STOP joins the in-flight kill: signal when it
        # reaches entry.done.wait() so the release below is ordered.
        entry = service._stopping_backends[("owner", "run-1")]
        join_reached = threading.Event()
        orig_wait = entry.done.wait

        def signalling_wait(timeout: float | None = None) -> bool:
            join_reached.set()
            return orig_wait(timeout)

        entry.done.wait = signalling_wait  # type: ignore[method-assign]
        t2.start()
        assert join_reached.wait(timeout=10.0)
        # The first STOP confirms and unregisters the entry while the
        # read spawn is still pending.
        stop_release.set()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        assert not t1.is_alive() and not t2.is_alive()
        # The first STOP also answers unconfirmed: the read spawn
        # reserved while its kill ran, so its settlement is open.
        assert first == [{"run_id": "run-1", "desktop": {"stopped": False, "unconfirmed": True}}]
        assert second == [
            {"run_id": "run-1", "desktop": {"stopped": False, "unconfirmed": True}}
        ], "joined STOP claimed stopped while a read spawn was still pending"
        # The pending spawn settles and publishes a live read backend;
        # a further STOP stops it and only then confirms.
        spawn_release.set()
        fetch_thread.join(timeout=10.0)
        assert not fetch_thread.is_alive()
        assert fetch_outcome.get("backend") is created[1]
        assert service.stop_run("owner", "run-1") == {
            "run_id": "run-1",
            "desktop": {"stopped": True, "unconfirmed": False},
        }
    finally:
        stop_release.set()
        spawn_release.set()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        fetch_thread.join(timeout=10.0)


def test_stop_run_spawn_publishing_during_kill_not_stopped(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # Same P2 class, main path: the pending-spawn snapshot is taken
    # at STOP entry, so a read spawn reserved AND published while
    # the kill runs was invisible to the final verdict — stop_run
    # answered stopped: True with a live backend in _backends. The
    # verdict must re-check pending spawns and live backends under
    # the lock at decision time.
    service, created = _distinct_service(config)
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    first_backend = created[0]
    stop_started = threading.Event()
    stop_release = threading.Event()
    _blocking_first_stop(
        monkeypatch,
        is_target=lambda backend: backend is first_backend,
        started=stop_started,
        release=stop_release,
    )
    first: list[dict[str, object] | None] = []
    t1 = threading.Thread(target=lambda: first.append(service.stop_run("owner", "run-1")))
    try:
        t1.start()
        assert stop_started.wait(timeout=10.0)
        # The read spawn reserves and publishes while the kill runs.
        read_backend = service._backend_for("owner", "run-1", for_control=False)
        assert read_backend is created[1]
        stop_release.set()
        t1.join(timeout=10.0)
        assert not t1.is_alive()
        assert first == [{"run_id": "run-1", "desktop": {"stopped": False, "unconfirmed": True}}], (
            "STOP claimed stopped while a read backend published during the kill"
        )
        assert service.stop_run("owner", "run-1") == {
            "run_id": "run-1",
            "desktop": {"stopped": True, "unconfirmed": False},
        }
    finally:
        stop_release.set()
        t1.join(timeout=10.0)


def test_stop_run_with_live_backend_joins_inflight_retained_stop(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # Review 6318485458 P3-1 (#358): with a live backend present,
    # stop_run's targets included a retained backend whose stop()
    # was already in flight, so two threads called stop() on the
    # same object concurrently. _stop_one must join the in-flight
    # stop of the same backend (and re-probe sequentially if it
    # finished unconfirmed), never overlap it.
    service, created = _distinct_service(config)
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    retained = created[0]
    retained.stop_confirmed = False
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": False, "unconfirmed": True},
    }
    # A read backend publishes beside the retained unconfirmed kill.
    live = service._backend_for("owner", "run-1", for_control=False)
    assert live is created[1]
    concurrency = {"current": 0, "peak": 0}
    concurrency_lock = threading.Lock()
    reprobe_started = threading.Event()
    reprobe_release = threading.Event()
    orig_stop = FakeBackend.stop

    def tracking_stop(self: FakeBackend) -> bool:
        if self is retained:
            with concurrency_lock:
                concurrency["current"] += 1
                concurrency["peak"] = max(concurrency["peak"], concurrency["current"])
            reprobe_started.set()
            reprobe_release.wait(timeout=10.0)
            with concurrency_lock:
                concurrency["current"] -= 1
        return orig_stop(self)

    monkeypatch.setattr(FakeBackend, "stop", tracking_stop)
    # Thread A re-probes the retained backend (blocks inside stop()).
    reprobe_result: list[bool] = []
    ta = threading.Thread(
        target=lambda: reprobe_result.append(service._stop_one(("owner", "run-1"), retained))
    )
    stop_result: list[dict[str, object] | None] = []
    tb = threading.Thread(target=lambda: stop_result.append(service.stop_run("owner", "run-1")))
    try:
        ta.start()
        assert reprobe_started.wait(timeout=10.0)
        # STOP pops the live backend; its targets include the
        # retained backend whose stop() is in flight.
        tb.start()
        tb.join(timeout=1.0)
        assert not stop_result, "STOP answered while the retained stop was in flight"
        assert concurrency["peak"] == 1, "two threads called stop() on the same backend"
        # The retained tree dies: the in-flight re-probe confirms,
        # the joined STOP then confirms the live backend too.
        retained.stop_confirmed = True
        reprobe_release.set()
        ta.join(timeout=10.0)
        tb.join(timeout=10.0)
        assert not ta.is_alive() and not tb.is_alive()
        assert reprobe_result == [True]
        assert stop_result == [
            {"run_id": "run-1", "desktop": {"stopped": True, "unconfirmed": False}}
        ]
        assert concurrency["peak"] == 1
    finally:
        reprobe_release.set()
        ta.join(timeout=10.0)
        tb.join(timeout=10.0)


def test_stop_one_confirmed_backend_not_reregistered(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # Review 6318485458 P3-2 (#358): _stop_one registered the
    # backend before stop(), so a stale caller whose backend a
    # parallel _stop_one had already confirmed and unregistered
    # re-registered the dead backend; if the repeat stop() raised,
    # the dead backend stayed retained forever. A confirmed backend
    # must not be re-registered or re-stopped.
    service, created = _distinct_service(config)
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    backend = created[0]
    assert service.stop_run("owner", "run-1") == {
        "run_id": "run-1",
        "desktop": {"stopped": True, "unconfirmed": False},
    }
    assert backend.stop_calls == 1

    def raising_stop(self: FakeBackend) -> bool:
        raise RuntimeError("stop blew up on a dead backend")

    monkeypatch.setattr(FakeBackend, "stop", raising_stop)
    # The stale caller still holds the confirmed backend.
    assert service._stop_one(("owner", "run-1"), backend) is True
    assert ("owner", "run-1") not in service._stopping_backends


def test_doctor_cached_fresh_cache_does_not_reprobe_transient_stop(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Review 6318485458 P3-3 (#358): _doctor_cached re-probed
    # retained transient stops BEFORE the fresh-cache fast path, so
    # every cached health answer could pay a full kill (~8 s). The
    # re-probe exists to free a cap slot before admission refuses;
    # with a fresh cache (and below the cap) it must not run.
    fake.stop_confirmed = False
    service._doctor_cached(force=True)
    entry = service._stopping_backends.get(_DOCTOR_RESERVATION_KEY)
    assert entry is not None and fake in entry.backends
    assert fake.stop_calls == 1
    # The tree has died since; a fresh-cache answer must still not
    # pay the re-probe.
    fake.stop_confirmed = True
    service._doctor_cached(force=False)
    assert fake.stop_calls == 1, "fresh-cache doctor answer re-probed a retained stop"
    assert _DOCTOR_RESERVATION_KEY in service._stopping_backends
    # Below the cap the re-probe is not needed for admission either.
    service._reprobe_transient_stops()
    assert fake.stop_calls == 1
    # At the cap it runs and frees the slot.
    service._pending_spawns[("cap", "filler")] = MAX_LIVE_BACKENDS
    try:
        service._reprobe_transient_stops()
    finally:
        service._pending_spawns.pop(("cap", "filler"), None)
    assert fake.stop_calls == 2
    assert _DOCTOR_RESERVATION_KEY not in service._stopping_backends


def test_doctor_leg_raise_stops_backend_exactly_once(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Guard for the doctor spawn-raise fix: a doctor() raise already
    # stops the backend in the leg's finally — the except path must
    # not stop it a second time.
    fake.stop_confirmed = False

    def failing_doctor(self: FakeBackend, *, token: CancelToken | None = None) -> dict[str, object]:
        raise RuntimeError("doctor blew up")

    monkeypatch.setattr(FakeBackend, "doctor", failing_doctor)
    available, doctor = service._doctor_cached(force=True)
    assert available is False
    assert "error" in doctor
    assert fake.stop_calls == 1
    entry = service._stopping_backends.get(_DOCTOR_RESERVATION_KEY)
    assert entry is not None and fake in entry.backends


def test_concurrent_same_run_spawn_publishes_one_backend(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # Codex #213 wave 3, P1 4765426205: two concurrent spawns for the same
    # run publish exactly one backend; the duplicate is stopped.
    created: list[FakeBackend] = []
    entered = threading.Event()
    entered_lock = threading.Lock()
    entered_count = 0
    release = threading.Event()
    orig_spawn = FakeBackend.spawn

    def blocking_spawn(
        self: FakeBackend, *, for_read: bool = False, token: CancelToken | None = None
    ) -> None:
        nonlocal entered_count
        with entered_lock:
            entered_count += 1
            if entered_count == 2:
                entered.set()
        assert release.wait(timeout=10.0)
        orig_spawn(self, for_read=for_read, token=token)

    monkeypatch.setattr(FakeBackend, "spawn", blocking_spawn)

    def factory() -> FakeBackend:
        backend = FakeBackend()
        created.append(backend)
        return backend

    service = HostDesktopService(config, backend_factory=factory, effect_emitter=EffectEmitter())
    outcomes: list[dict[str, object]] = [{}, {}]

    def run(i: int) -> None:
        try:
            outcomes[i]["backend"] = service._backend_for("owner", "run-9", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes[i]["error"] = exc

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(2)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=10.0)
    assert len(created) == 2
    release.set()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert "error" not in outcomes[0] and "error" not in outcomes[1]
    assert outcomes[0].get("backend") is outcomes[1].get("backend")
    winner = outcomes[0]["backend"]
    assert isinstance(winner, FakeBackend)
    loser = created[0] if created[1] is winner else created[1]
    assert loser.stopped is True
    assert winner.stopped is False


def test_doctor_does_not_block_stop_run(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Codex #213 wave 3, P1 4765426205: _doctor_cached held self._lock
    # during spawn+doctor (up to 300 s), so stop_run could not get the
    # lock. Doctor runs outside the lock; stop_run completes while a
    # probe is in flight.
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    started = threading.Event()
    release = threading.Event()
    orig_doctor = FakeBackend.doctor

    def blocking_doctor(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> dict[str, object]:
        started.set()
        release.wait(timeout=5.0)
        return orig_doctor(self, token=token)

    monkeypatch.setattr(FakeBackend, "doctor", blocking_doctor)
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["available"] = service.is_available()
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert started.wait(timeout=10.0)
    started_t = time.monotonic()
    stopped = service.stop_run("owner", "run-9")
    elapsed = time.monotonic() - started_t
    assert elapsed < 2.0
    assert stopped is None
    release.set()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert outcome.get("available") is True


def test_doctor_coalesces_concurrent_probes(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # Codex #213 wave 5, P1 4780801546: two concurrent doctors share ONE
    # in-flight probe — the second waits for the first's result instead
    # of spawning its own transient backend (unbounded processes on
    # repeated health()). This replaces the wave-3 first-finisher-wins
    # semantics: there is no race anymore, the single prober's result
    # is the shared one.
    a_started = threading.Event()
    a_release = threading.Event()
    call_count = 0
    count_lock = threading.Lock()

    class SlowDoctorBackend(FakeBackend):
        def doctor(self, *, token: CancelToken | None = None) -> dict[str, object]:
            a_started.set()
            a_release.wait(timeout=10.0)
            return super().doctor(token=token)

    def factory() -> FakeBackend:
        nonlocal call_count
        with count_lock:
            call_count += 1
            n = call_count
        if n == 1:
            backend: FakeBackend = SlowDoctorBackend()
            # A reports observe down (can_query_windows False).
            result = dict(backend.doctor_result)
            readiness = dict(result["readiness"])  # type: ignore[index]
            readiness["can_query_windows"] = False
            result["readiness"] = readiness
            backend.doctor_result = result
            return backend
        return FakeBackend()

    service = HostDesktopService(config, backend_factory=factory, effect_emitter=EffectEmitter())
    outcomes: list[dict[str, object]] = [{}, {}]

    def run(i: int) -> None:
        try:
            outcomes[i]["available"] = service.is_available()
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes[i]["error"] = exc

    t1 = threading.Thread(target=run, args=(0,), daemon=True)
    t1.start()
    assert a_started.wait(timeout=10.0)
    t2 = threading.Thread(target=run, args=(1,), daemon=True)
    t2.start()
    # B waits for A's probe: it does NOT finish while A is blocked, and
    # no second backend is spawned (the coalescing proof).
    t2.join(timeout=2.0)
    assert t2.is_alive()
    assert call_count == 1
    a_release.set()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not t1.is_alive() and not t2.is_alive()
    # Both callers share A's result (observe down); only one probe ran.
    assert call_count == 1
    assert outcomes[0] == outcomes[1]
    assert service.is_observe_available() is False


def test_doctor_probe_budget_bounded_by_request_deadline(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Codex #213 wave 8, P2 4783631590: the probe took up to 30 s in
    # spawn() and then a FRESH 60 s token for doctor() — up to 90 s of
    # probe work against a 30 s observe deadline. The doctor token
    # must be capped by the request token's remaining time, and the
    # spawn must receive the request token (its handshake is the other
    # leg of the budget).
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    seen_doctor_tokens: list[CancelToken | None] = []
    orig_doctor = FakeBackend.doctor

    def capturing_doctor(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> dict[str, object]:
        seen_doctor_tokens.append(token)
        tok = token
        return orig_doctor(self, token=tok)

    monkeypatch.setattr(FakeBackend, "doctor", capturing_doctor)
    token = CancelToken(deadline=time.monotonic() + 5.0, request_id="req-health")
    result = service.health(token=token)
    assert result["available"] is True
    assert len(seen_doctor_tokens) == 1
    doctor_token = seen_doctor_tokens[0]
    assert doctor_token is not None
    assert doctor_token is not token
    assert 0.0 < doctor_token.remaining_s <= 5.0
    # The spawn handshake is the other leg: it gets the request token.
    assert fake.spawn_tokens == [token]


def test_doctor_waiter_bounded_by_request_deadline(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Same finding, waiter path: a caller that finds a probe already
    # running waited the fixed 60 s for the shared result. It must
    # wait at most the remaining request deadline.
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    started = threading.Event()
    orig_doctor = FakeBackend.doctor

    def blocking_doctor(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> dict[str, object]:
        started.set()
        # A hung backend that never answers: poll the token like the
        # real backend does (its _call kills the tree on expiry) and
        # raise when it fires; never return on its own.
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if token is not None and token.cancelled:
                raise RequestTimeoutError(request_id=token.request_id)
            time.sleep(0.05)
        tok = token
        return orig_doctor(self, token=tok)

    monkeypatch.setattr(FakeBackend, "doctor", blocking_doctor)
    token = CancelToken(deadline=time.monotonic() + 2.0, request_id="req-health")
    outcomes: list[dict[str, object]] = [{}, {}]

    def run(i: int) -> None:
        try:
            outcomes[i]["result"] = service.health(token=token)  # type: ignore[assignment]
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes[i]["error"] = exc

    t1 = threading.Thread(target=run, args=(0,), daemon=True)
    t1.start()
    assert started.wait(timeout=10.0)
    t2 = threading.Thread(target=run, args=(1,), daemon=True)
    t2.start()
    started_t = time.monotonic()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    elapsed = time.monotonic() - started_t
    assert not t1.is_alive() and not t2.is_alive()
    # Both callers are back within the request budget, not after the
    # old 60 s waiter timeout (the hung probe outlives them both).
    assert elapsed < 10.0, f"doctor probe outlived the request deadline ({elapsed:.1f}s)"
    assert outcomes[0]["result"]["available"] is False  # type: ignore[index]
    assert outcomes[1]["result"]["available"] is False  # type: ignore[index]


def test_doctor_token_defaults_to_probe_timeout_without_request_token(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # No request token (daemon-start probe): the probe keeps its own
    # 60 s doctor budget — the cap only applies when a request
    # deadline exists to cap against.
    seen: list[CancelToken | None] = []
    orig_doctor = FakeBackend.doctor

    def capturing_doctor(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> dict[str, object]:
        seen.append(token)
        tok = token
        return orig_doctor(self, token=tok)

    monkeypatch.setattr(FakeBackend, "doctor", capturing_doctor)
    result = service.health()
    assert result["available"] is True
    assert len(seen) == 1
    doctor_token = seen[0]
    assert doctor_token is not None
    assert doctor_token.remaining_s == pytest.approx(60.0, abs=1.0)


def test_run_backend_spawn_receives_request_token(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Codex #213 wave 13, P2 4791390036: the run's own backend spawn
    # got token=None — a fresh 30 s wait beside the request deadline —
    # even though the request token was in scope at every _backend_for
    # call site. If the availability check or the tx-lock wait already
    # consumed most of the deadline, the daemon answered
    # request_timeout while the worker and CUL kept handshaking,
    # holding a backend slot.
    token = _token(30.0)
    result = _call(service, "host.desktop.list_windows", {}, token=token)
    assert result["count"] == 1
    assert fake.spawn_tokens == [token]


def test_control_backend_spawn_receives_request_token(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Same finding, control path: the first control access of a run
    # spawns through _backend_for(for_control=True) — it must carry
    # the request token too, not a fresh one.
    fake.after_action_tree = [
        replace(node, caret_offset=4) if node.index == 5 else node for node in _tree_nodes()
    ]
    token = _token(30.0)
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Left"},
        token=token,
    )
    assert result["verified"] is True
    assert fake.spawn_tokens == [token]


def test_recovery_spawn_receives_its_own_token(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Same finding, sweep: the recovery spawn in _best_effort_observe
    # has its own fresh 10 s token in scope and did not pass it
    # either — same class as the run's spawn.
    service._record_cancelled_call(
        "host.desktop.click_at",
        {"window_id": 1, "app_id": EDITOR_APP_ID},
        "owner",
        "run-1",
    )
    assert len(fake.spawn_tokens) == 1
    token = fake.spawn_tokens[0]
    assert token is not None
    assert 0.0 < token.remaining_s <= 10.0


def test_recovery_observation_refuses_past_cap(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Codex #213 wave 15, P2 4799999732: recovery backends were not
    # counted by the admission cap — 17 concurrent cancelled calls
    # spawned 17 live recovery CULs at MAX_LIVE_BACKENDS=16. The
    # recovery spawn reserves a cap slot BEFORE the factory call; on
    # exhaustion the observation returns a metadata error and starts
    # no process.
    for i in range(MAX_LIVE_BACKENDS):
        service._backends[("owner", f"run-{i}")] = FakeBackend()
    calls = 0
    factory = service._backend_factory

    def counting_factory() -> FakeBackend:
        nonlocal calls
        calls += 1
        return factory()

    service._backend_factory = counting_factory  # type: ignore[assignment]
    observed = service._best_effort_observe(app_id=EDITOR_APP_ID, window_id=1)
    assert "too_many_backends" in str(observed.get("error", ""))
    assert calls == 0
    assert not service._recovery_backends
    assert sum(service._pending_spawns.values()) == 0


def test_recovery_observation_releases_cap_slot(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Same finding: the slot is held only for the observation's
    # lifetime — after the backend is stopped it is released, so the
    # next cancelled call can observe again (no leak).
    for i in range(MAX_LIVE_BACKENDS - 1):
        service._backends[("owner", f"run-{i}")] = FakeBackend()
    first = service._best_effort_observe(app_id=EDITOR_APP_ID, window_id=1)
    assert "error" not in first
    assert first["window_id"] == 1
    assert sum(service._pending_spawns.values()) == 0
    assert not service._recovery_backends
    second = service._best_effort_observe(app_id=EDITOR_APP_ID, window_id=1)
    assert "error" not in second
    assert sum(service._pending_spawns.values()) == 0


def test_concurrent_recovery_observations_share_one_cap_slot(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Same finding, concurrency: 15 live backends leave ONE cap slot;
    # two concurrent cancelled calls may start at most ONE recovery
    # backend — the second gets the metadata error instead of a second
    # process. Either thread may win the slot; the counts are what
    # matter.
    for i in range(MAX_LIVE_BACKENDS - 1):
        service._backends[("owner", f"run-{i}")] = FakeBackend()
    spawned: list[FakeBackend] = []
    spawn_lock = threading.Lock()

    class SlowFake(FakeBackend):
        def spawn(self, *args: object, **kwargs: object) -> None:
            with spawn_lock:
                spawned.append(self)
            # Hold the slot while the observation runs: a second
            # caller must see the reservation, not a free slot.
            time.sleep(1.0)
            super().spawn(*args, **kwargs)  # type: ignore[arg-type]

    service._backend_factory = SlowFake  # type: ignore[assignment]
    results: list[dict[str, object]] = []

    def observe() -> None:
        results.append(service._best_effort_observe(app_id=EDITOR_APP_ID, window_id=1))

    threads = [threading.Thread(target=observe, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15.0)
    assert not any(thread.is_alive() for thread in threads)
    assert len(spawned) == 1
    assert len(results) == 2
    errors = [result for result in results if "error" in result]
    assert len(errors) == 1
    assert "too_many_backends" in str(errors[0]["error"])
    assert sum(service._pending_spawns.values()) == 0
    assert not service._recovery_backends


def test_stop_run_if_backend_stuck_only_when_backend_mid_call(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Codex #213 wave 15, P2 4799999757: the daemon-timeout backstop
    # stops a run only when the timed-out work was executing on that
    # run's own backend (mid-call, including the _kill_tree tail). A
    # run whose backend is idle — e.g. the worker is stuck in the
    # doctor/availability probe — is left alone.
    service._backends[("owner", "run-1")] = fake
    assert service.stop_run_if_backend_stuck("owner", "run-1") is False
    assert not fake.stopped
    assert ("owner", "run-1") not in service._stopped_runs
    assert service.stop_run_if_backend_stuck("owner", "run-unknown") is False
    fake.call_in_flight = True
    assert service.stop_run_if_backend_stuck("owner", "run-1") is True
    assert fake.stopped
    assert ("owner", "run-1") in service._stopped_runs


def test_stop_run_if_backend_stuck_only_for_the_timed_out_call(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # DOT [FINDING] P2 2026-12-04 15:43, residual of wave 15 F4: the
    # backstop checked only whether the run's backend was busy — an
    # availability-probe overrun (or a lock wait) could stop the run
    # because of someone else's active call. The criterion is the
    # link to the specific cancelled request: only the timed-out
    # call's token still in flight on the run's own backend stops
    # the run.
    service._backends[("owner", "run-1")] = fake
    timed_out = _token()
    other = _token()
    fake.call_in_flight = True
    fake.call_in_flight_token = other
    assert service.stop_run_if_backend_stuck("owner", "run-1", timed_out) is False
    assert not fake.stopped
    assert ("owner", "run-1") not in service._stopped_runs
    fake.call_in_flight_token = timed_out
    assert service.stop_run_if_backend_stuck("owner", "run-1", timed_out) is True
    assert fake.stopped
    assert ("owner", "run-1") in service._stopped_runs


def test_cancelled_call_records_unverified_observation(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # U7 (rev.2): the call is cancelled mid-flight — its input may
    # already have been sent. The daemon answers request_timeout, but
    # the best-effort observation is recorded and exposed via health().
    meta = _screenshot(scoped_service, full_screen=True)
    fake.block_on = threading.Event()
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["result"] = _call(
                scoped_service,
                "host.desktop.click_at",
                {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 10, "y": 10},
                token=_token(seconds=2.0),
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=15.0)
    assert not thread.is_alive()
    assert isinstance(outcome.get("error"), RequestTimeoutError)
    # Codex #213 wave 6, P1 4781425024: health() returns only the
    # CALLER's records — the cancelled call ran as principal "owner".
    health = scoped_service.health(principal_id="owner")
    observations = health["unverified_observations"]
    assert len(observations) == 1  # type: ignore[arg-type]
    entry = observations[0]  # type: ignore[index]
    assert entry["op"] == "host.desktop.click_at"
    assert entry["run_id"] == "run-1"
    assert entry["observed"]["window_id"] == 1  # type: ignore[index]
    assert entry["observed"]["focused"] is True  # type: ignore[index]
    # The run is stopped: no further input for it.
    observed = _call(scoped_service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )


def test_cancelled_call_without_window_stops_run(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Codex #213 wave 3, P1 4765426182: a timeout on type_text_focused /
    # press_key with an omitted window_id returned before _mark_run_stopped,
    # so the run stayed active and kept accepting control calls even though
    # input may already have been sent. The stop is unconditional now; only
    # the best-effort re-observation depends on a known window.
    fake.block_on = threading.Event()
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["result"] = _call(
                service,
                "host.desktop.type_text_focused",
                {"text": "a2-no-window"},
                token=_token(2.0),
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=15.0)
    assert not thread.is_alive()
    assert isinstance(outcome.get("error"), RequestTimeoutError)
    # The run is stopped even though no window was known: no further input.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )
    # No observation was recorded: there was no window to observe.
    health = service.health()
    assert health["unverified_observations"] == []


def test_window_change_after_action_stops_run(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # U10: an unexpected dialog (the focused window changed) → STOP +
    # unverified + the run is stopped.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.after_action_window = _window(
        window_id=99,
        app_id="org.gnome.Shell",
        title="Authentication",
        bounds={"x": 500, "y": 400, "width": 800, "height": 600},
    )
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
        )
        == "unverified"
    )
    observed = _call(scoped_service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )


def test_expected_dialog_wait_does_not_stop_run(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # U10: an expected consent dialog → the run WAITS for the owner's
    # decision (the call blocks), it is not stopped; after the grant
    # the call confirms and the run continues.
    meta = _screenshot(scoped_service, full_screen=True)
    # The click must have a real observable effect to confirm: it moves
    # the caret to the start of the text (Codex #213 wave 1, P2 4764730594
    # — focus that was already there before the call proves nothing).
    # The click at the textbox top-left moves the caret to 0.
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    fake.block_on = threading.Event()
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["result"] = _call(
                scoped_service,
                "host.desktop.click_at",
                {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
                token=_token(seconds=30.0),
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive()  # still waiting for the grant
    assert "error" not in outcome
    fake.block_on.set()  # the owner pressed Share
    thread.join(timeout=15.0)
    assert not thread.is_alive()
    assert "error" not in outcome
    result = outcome["result"]
    assert result["verified"] is True  # type: ignore[index]
    # The run continues: a further control call is accepted. The
    # first click_at's pill is still showing "click" — the follow-up
    # click's pre-call quiesce (DEC-T11-F6-001) waits for it to hide;
    # shorten the fake's auto-hide to model >8 s passing between the
    # calls (the first call's own verification already ran while the
    # pill was up, so this does not weaken it).
    observed = _call(scoped_service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.indicator_hide_after_s = 0.5
    # The follow-up click moves the caret again (0 -> 2); the post
    # click_at tree already has caret 0, so a new post-action tree
    # is needed for a real observable change.
    fake.after_action_tree = [
        replace(node, caret_offset=2) if node.index == 5 else node for node in fake.tree_nodes
    ]
    follow_up = _call(
        scoped_service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert follow_up["verified"] is True


# --- route parsing / env pins / policy (U3, U6, U5) ------------------------


def test_route_message_parsing_pins_v0762_strings() -> None:
    # U3: the exact CUL v0.7.62 strings; a version change without
    # re-verifying them must fail this test.
    assert _route_from_message("Action sent through the remote desktop portal.") == "portal"
    assert (
        _route_from_message(
            "Action sent through xdotool (X11 XTEST). WARNING: this bypasses "
            "the portal consent dialog."
        )
        == "xdotool"
    )
    assert _route_from_message("Action sent through the uinput absolute pointer.") == "uinput"
    assert _route_from_message("Clicked element via AT-SPI.") == "atspi"
    assert _route_from_message("Action sent through wtype.") == "wtype"
    assert _route_from_message("") == "unknown"
    assert _route_from_message(None) == "unknown"
    assert _route_from_message("something entirely different") == "unknown"


def test_flatten_node_keeps_actions() -> None:
    # _flatten_node keeps the action NAMES (compact form: plain
    # strings; full form: objects with a "name" field). The service
    # needs the FIRST action for the no_atspi_action gate (live A2
    # 2026-12-02).
    from host_bridge.cul_mcp import _flatten_node

    flat = _flatten_node({"index": 3, "role": "button", "actions": ["click"]})
    assert flat["actions"] == ["click"]
    flat = _flatten_node(
        {"index": 3, "role": "button", "actions": [{"name": "press"}, {"name": "menu.popup"}]}
    )
    assert flat["actions"] == ["press", "menu.popup"]
    flat = _flatten_node({"index": 3, "role": "text"})
    assert flat["actions"] == []


def test_tree_node_public_includes_actions() -> None:
    node = TreeNode(index=3, role="button", name="New Tab", actions=("click",))
    assert node.to_public()["actions"] == ["click"]


def test_tree_node_public_trims_long_strings() -> None:
    # Codex #213 wave 4, P2 4780436835: to_public published name/text/
    # value verbatim — a single text node with a large document blew
    # the 64 KiB bridge frame. The public form is bounded by construction.
    node = TreeNode(index=5, role="text", name="n" * 1000, text="x" * 100000, value="v" * 10000)
    public = node.to_public()
    assert len(public["name"]) <= 256  # type: ignore[arg-type]
    assert len(public["text"]) <= 4096  # type: ignore[arg-type]
    assert len(public["value"]) <= 4096  # type: ignore[arg-type]
    assert public["role"] == "text"
    assert public["index"] == 5


def test_is_password_node_matches_name_variants() -> None:
    # CUL's confirmed list (server.rs:20634) is "password text" /
    # "PasswordText" / "PASSWORD TEXT" / "password entry"; the
    # service matches any role name containing "password".
    for role in ("password text", "password entry", "PasswordText", "PASSWORD TEXT"):
        assert _is_password_node(TreeNode(index=0, role=role)) is True
    for role in ("text box", "text", "entry", ""):
        assert _is_password_node(TreeNode(index=0, role=role)) is False
    assert _is_password_node(None) is False


def _password_enrichment_nodes() -> list[TreeNode]:
    return [
        TreeNode(index=0, role="text box", name="Password", object_ref=":1.1/org/test/pw"),
        TreeNode(index=1, role="text box", name="Plain", object_ref=":1.1/org/test/plain"),
        TreeNode(index=2, role="button", name="OK", object_ref=":1.1/org/test/ok"),
    ]


def test_enrich_password_roles_rewrites_enum_40(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A19, unit level: the backend rewrites the role of a node whose
    # tree role NAME is "text box" but whose AT-SPI enum says
    # PASSWORD_TEXT (40) to "password text". The plain entry (enum
    # 61, TEXT) and the button are left alone.
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(
        backend,
        "_atspi_role",
        lambda address, ref, token: 40 if ref.endswith("/pw") else 61,
    )
    nodes = _password_enrichment_nodes()
    backend._enrich_password_roles(nodes, None)
    assert nodes[0].role == "password text"
    assert _is_password_node(nodes[0]) is True
    assert nodes[1].role == "text box"
    assert _is_password_node(nodes[1]) is False
    assert nodes[2].role == "button"


def test_enrich_password_roles_skips_without_a11y_bus(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No a11y bus address -> no role lookups at all, roles unchanged.
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    monkeypatch.setattr(backend, "_a11y_bus_address_for", lambda token: None)

    def _boom(address: str, ref: str, token: object) -> int:
        raise AssertionError("_atspi_role must not be called without a bus address")

    monkeypatch.setattr(backend, "_atspi_role", _boom)
    nodes = _password_enrichment_nodes()
    backend._enrich_password_roles(nodes, None)
    assert [node.role for node in nodes] == ["text box", "text box", "button"]


def test_atspi_role_passes_leading_slash_path(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression for the A19 live failure 2026-12-02: object_ref is
    # ":bus/path" and partition("/") eats the slash; gdbus then
    # fails with "not a valid object path" and _atspi_role returns
    # None, so the enrichment silently skips every node.
    from host_bridge.cul_mcp import CulMcpBackend

    # _atspi_role calls desktop_subprocess_env, which refuses unless
    # the process is in a Wayland session; the fake gdbus below never
    # uses the env, so set the session type only.
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    backend = CulMcpBackend(config)
    seen: dict[str, object] = {}

    class _Completed:
        returncode = 0
        stdout = "(uint32 40,)"
        stderr = ""

    def _fake_run(argv: list[str], **kwargs: object) -> _Completed:
        seen["argv"] = argv
        return _Completed()

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.run", _fake_run)
    role = backend._atspi_role("unix:path=/run/user/1000/at-spi/bus;", ":1.1/org/test/pw", None)
    assert role == 40
    argv = seen["argv"]  # type: ignore[assignment]
    assert argv[argv.index("--object-path") + 1] == "/org/test/pw"
    assert argv[argv.index("--dest") + 1] == ":1.1"


def test_enrich_password_roles_ignores_failed_role_lookup(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A failed GetRole (bus gone, node gone) leaves the reported
    # role as-is — enrichment is best-effort, never an error.
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(backend, "_atspi_role", lambda address, ref, token: None)
    nodes = _password_enrichment_nodes()
    backend._enrich_password_roles(nodes, None)
    assert [node.role for node in nodes] == ["text box", "text box", "button"]


def test_subprocess_env_pins_and_forbidden_vars(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("COMPUTER_USE_LINUX_ENABLE_SHELL", "1")
    monkeypatch.setenv("COMPUTER_USE_LINUX_PERSIST_REMOTE_DESKTOP", "1")
    env = desktop_subprocess_env(config)
    assert env["XDG_SESSION_TYPE"] == "wayland"
    assert env["COMPUTER_USE_LINUX_FORCE_PORTAL_KEYBOARD"] == "1"
    assert env["COMPUTER_USE_LINUX_FORCE_PORTAL_POINTER"] == "1"
    assert env["CU_DISABLE_ABS_POINTER"] == "1"
    assert env["COMPUTER_USE_LINUX_SCREENSHOT_BACKEND"] == "portal"
    for forbidden in (
        "COMPUTER_USE_LINUX_ENABLE_SHELL",
        "COMPUTER_USE_LINUX_ENABLE_REPL",
        "COMPUTER_USE_LINUX_PERSIST_REMOTE_DESKTOP",
        "COMPUTER_USE_LINUX_FORCE_XDOTOOL_KEYBOARD",
        "COMPUTER_USE_LINUX_FORCE_YDOTOOL_KEYBOARD",
        "COMPUTER_USE_LINUX_FORCE_YDOTOOL_POINTER",
        "COMPUTER_USE_LINUX_MCP_TOKEN",
        "COMPUTER_USE_LINUX_MCP_TOKEN_FILE",
    ):
        assert forbidden not in env


def test_subprocess_env_refuses_non_wayland_session(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_SESSION_TYPE", "tty")
    with pytest.raises(DesktopError) as excinfo:
        desktop_subprocess_env(config)
    assert excinfo.value.code == "desktop_unavailable"


def test_policy_mapping_observe_vs_control() -> None:
    # U5: the ToolGateway's two policy capabilities (§4.4).
    for capability in DESKTOP_OBSERVE_CAPABILITIES:
        assert desktop_policy_class(capability) == DESKTOP_POLICY_OBSERVE
    for capability in DESKTOP_CONTROL_CAPABILITIES:
        assert desktop_policy_class(capability) == DESKTOP_POLICY_CONTROL
    assert desktop_policy_class("host.desktop.health") == "sensitive_read"
    assert desktop_policy_class("host.desktop.click_at") == "ui_interaction"
    with pytest.raises(DesktopError):
        desktop_policy_class("host.desktop.nope")


# --- recorder: params projection + classification (U4) ---------------------


@pytest.fixture()
def recorder(tmp_path: Path) -> BridgeEffectRecorder:
    from core.bridge_effect_store import BridgeEffectStore

    return BridgeEffectRecorder(BridgeEffectStore(tmp_path / "effects.db"))


def test_recorder_projection_is_metadata_only(recorder: BridgeEffectRecorder) -> None:
    # Q-READ-AUDIT: typed/set text never reaches the journal.
    projected = recorder._project_params(
        "host.desktop.set_text",
        {"snapshot_id": "snap-1", "element_index": 5, "text": "secret-password"},
    )
    assert projected == {"snapshot_id": "snap-1", "element_index": 5}
    projected = recorder._project_params(
        "host.desktop.type_text_focused", {"window_id": 1, "text": "secret"}
    )
    assert projected == {"window_id": 1}
    projected = recorder._project_params(
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": "shot-1", "x": 640, "y": 360},
    )
    assert projected == {"window_id": 1, "screenshot_id": "shot-1", "x": 640, "y": 360}
    assert _PARAM_FIELDS["host.desktop.press_key"] == ("window_id", "key")


def test_recorder_classifies_desktop_results(recorder: BridgeEffectRecorder) -> None:
    # Observe-family: read-only by construction → no_effect.
    outcome, _ = recorder._classify_success_without_effect(
        "host.desktop.observe", {"snapshot_id": "snap-1", "nodes": []}
    )
    assert outcome == "no_effect"
    # Control verified=False (unverified, no effect) → unknown, reason
    # "unverified" — the input may have been sent, never assumed.
    outcome, reason = recorder._classify_success_without_effect(
        "host.desktop.click_at",
        {"ok": True, "verified": False, "verification": "unverified"},
    )
    assert outcome == "unknown"
    assert reason == "unverified"
    # Control verified=True without an effect → missing block.
    outcome, reason = recorder._classify_success_without_effect(
        "host.desktop.click_at", {"ok": True, "verified": True}
    )
    assert outcome == "unknown"
    assert reason == "missing_effect_block"


def test_recorder_effect_subjects_for_desktop() -> None:
    subjects = BridgeEffectRecorder._effect_subjects(
        {"effect": {"kind": "desktop.click", "window_id": 1, "x": 640, "y": 360}}
    )
    assert subjects == {"window:1"}


# --- daemon integration ------------------------------------------------------


@pytest.fixture()
def daemon_registry(tmp_path: Path) -> RootsRegistry:
    work = tmp_path / "work"
    (work / "docs").mkdir(parents=True)
    return RootsRegistry(
        roots=(Root(id="work", path=work.resolve(), mode="rw"),),
        write_excluded=(),
        home=tmp_path.resolve(),
    )


@pytest.fixture()
def daemon_bridge(
    tmp_path: Path,
    daemon_registry: RootsRegistry,
    fake: FakeBackend,
    config: DesktopConfig,
    wayland: None,
) -> Iterator[Path]:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    fs_service = HostFsService(daemon_registry, trash_root=tmp_path / "Trash")
    desktop_service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    daemon = HostBridgeDaemon(socket_path, fs_service=fs_service, desktop_service=desktop_service)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        yield socket_path
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def _daemon_call(
    socket_path: Path, capability: str, *, run_id: str | None = None, **params: object
) -> dict[str, object]:
    return client.call(socket_path, capability, params=params, run_id=run_id)


def _daemon_error(socket_path: Path, capability: str, **params: object) -> str:
    with pytest.raises(client.BridgeClientError) as excinfo:
        client.call(socket_path, capability, params=params)
    return excinfo.value.code


def test_daemon_observe_returns_emoji_tree_not_internal_error(
    daemon_bridge: Path, fake: FakeBackend
) -> None:
    # Codex #213 wave 18, P2 4804371008 (client level): the first tree
    # node escaped the byte budget, so the daemon backstop replaced the
    # whole observe with internal_error ("response exceeds the frame
    # limit"). The node is shortened to the budget and the client gets
    # the tree, honestly truncated.
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="text",
            name="x",
            text="\U0001f600" * 4096,
            value="\U0001f600" * 4096,
            object_ref=":1.1/org/test/text-0",
        )
    ]
    result = _daemon_call(daemon_bridge, "host.desktop.observe", app_id=EDITOR_APP_ID)
    assert result["truncated"] is True
    assert len(result["nodes"]) == 1  # type: ignore[arg-type]
    assert len(str(result["nodes"][0]["text"])) < 4096  # type: ignore[index]


def test_daemon_hides_desktop_when_unconfigured(
    tmp_path: Path, daemon_registry: RootsRegistry
) -> None:
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    fs_service = HostFsService(daemon_registry, trash_root=tmp_path / "Trash")
    daemon = HostBridgeDaemon(socket_path, fs_service=fs_service, desktop_service=None)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        caps = _daemon_call(socket_path, "bridge.capabilities")
        assert not any(str(c).startswith("host.desktop.") for c in caps["capabilities"])  # type: ignore[union-attr]
        assert _daemon_error(socket_path, "host.desktop.health") == "unknown_capability"
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_daemon_desktop_health_and_capabilities_via_socket(
    daemon_bridge: Path,
) -> None:
    # DOT P2 (#369 family): the listing reports the LAST doctor result
    # and never probes, so readiness must be established by a probe-
    # refreshing call first (here health). The families then show as
    # before.
    health = _daemon_call(daemon_bridge, "host.desktop.health")
    assert health["available"] is True
    caps = _daemon_call(daemon_bridge, "bridge.capabilities")
    assert "host.desktop.health" in caps["capabilities"]  # type: ignore[operator]
    assert "host.desktop.click_at" in caps["capabilities"]  # type: ignore[operator]


def test_daemon_surfaces_shared_validator_error_as_invalid_params(
    daemon_bridge: Path,
) -> None:
    # Codex #213 wave 17, P2 4803510373, client leg through the real
    # daemon hop: the typed invalid_params must surface instead of
    # being masked as malformed_response.
    with pytest.raises(client.BridgeClientError) as excinfo:
        client.call(
            daemon_bridge,
            "host.desktop.press_key",
            principal_id="owner",
            run_id="run-1",
            params={"key": 123},
        )
    assert excinfo.value.code == "invalid_params"


def test_daemon_desktop_unavailable_when_doctor_fails(
    tmp_path: Path,
    daemon_registry: RootsRegistry,
    fake: FakeBackend,
    config: DesktopConfig,
    wayland: None,
) -> None:
    fake.doctor_result = {
        "readiness": {"ready": False, "blockers": ["no CUL binary"]},
        "capabilities": {},
    }
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    fs_service = HostFsService(daemon_registry, trash_root=tmp_path / "Trash")
    desktop_service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    daemon = HostBridgeDaemon(socket_path, fs_service=fs_service, desktop_service=desktop_service)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        caps = _daemon_call(socket_path, "bridge.capabilities")
        # DOT P2 #368: only the registry diagnostic survives a failed
        # doctor — it is a pure read and needs no readiness.
        assert [
            str(c)
            for c in caps["capabilities"]  # type: ignore[union-attr]
            if str(c).startswith("host.desktop.")
        ] == ["host.desktop.stop_state"]
        # Gemini #213 (daemon.py:980): health is the diagnostic that
        # reports the doctor blocker, so it answers even when the
        # doctor fails — with the blocker named — instead of being
        # refused with desktop_unavailable.
        health = _daemon_call(socket_path, "host.desktop.health")
        assert health["available"] is False
        assert health["blockers"] == ["no CUL binary"]
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_daemon_process_stop_also_stops_desktop(daemon_bridge: Path, fake: FakeBackend) -> None:
    # host.process.stop with no process profiles returns the desktop
    # stop result when the run has a live CUL backend (§4.4). The
    # desktop stop is accounted: the answer carries the process.stop
    # effect (Codex #213 fix-pass: the bare desktop-stop answer left
    # the recorder storing a real mutation as "unknown").
    _daemon_call(daemon_bridge, "host.desktop.list_windows", run_id="run-9")
    assert fake.spawn_count >= 1
    # Codex #213 wave 3, A1 (P1 4765426173): params.run_id is the single
    # validated stop target — the envelope run_id alone is not enough.
    stopped = client.call(
        daemon_bridge, "host.process.stop", run_id="run-9", params={"run_id": "run-9"}
    )
    assert stopped["run_id"] == "run-9"
    assert stopped["desktop"] == {"stopped": True, "unconfirmed": False}
    effect = stopped["effect"]
    assert isinstance(effect, dict)
    assert effect["kind"] == "process.stop"
    assert effect["run_id"] == "run-9"
    assert effect["processes"] == []
    assert effect["all_final"] is True
    assert effect.get("desktop_stopped") is True
    assert fake.stopped is True


# --- Codex #213 fix-pass regressions (groups 1-5) ---------------------------


def _desktop_raw(
    tmp_path: Path,
    *,
    screenshots_dir: Path,
    sha256: str = "0" * 64,
    elevation: list[str] | None = None,
) -> dict[str, object]:
    raw: dict[str, object] = {
        "backend": "cul-gnome",
        "binary": str(tmp_path / "cul"),
        "sha256": sha256,
        "allowlist": [EDITOR_APP_ID],
        "screenshots_dir": str(screenshots_dir),
    }
    if elevation is not None:
        raw["elevation_app_ids"] = elevation
    return raw


def _desktop_registry(
    tmp_path: Path,
    *,
    mode: str = "rw",
    write_excluded: tuple[Path, ...] = (),
    desktop_raw: dict[str, object] | None = None,
) -> RootsRegistry:
    work = tmp_path / "work"
    (work / "docs").mkdir(parents=True, exist_ok=True)
    return RootsRegistry(
        roots=(Root(id="work", path=work.resolve(), mode=mode),),  # type: ignore[arg-type]
        write_excluded=write_excluded,
        home=tmp_path.resolve(),
        desktop_raw=desktop_raw,
    )


def test_elevation_user_list_augments_defaults(tmp_path: Path) -> None:
    # P1 4764730606: a user elevation_app_ids list AUGMENTS the deny
    # defaults — it must never be able to open elevation windows.
    registry = _desktop_registry(tmp_path)
    work = tmp_path / "work"
    config = DesktopConfig.from_raw(
        _desktop_raw(tmp_path, screenshots_dir=work / "shots", elevation=[]),
        home=tmp_path,
        registry=registry,
    )
    assert config is not None
    assert set(DEFAULT_ELEVATION_APP_IDS) <= set(config.elevation_app_ids)
    config2 = DesktopConfig.from_raw(
        _desktop_raw(
            tmp_path,
            screenshots_dir=work / "shots",
            elevation=["org.example.Elev", "org.gnome.Shell"],
        ),
        home=tmp_path,
        registry=registry,
    )
    assert config2 is not None
    assert "org.example.Elev" in config2.elevation_app_ids
    assert config2.elevation_app_ids.count("org.gnome.Shell") == 1


def test_screenshots_dir_in_readonly_root_refused(tmp_path: Path) -> None:
    # P2 4764781987: screenshots must land in a writable root.
    registry = _desktop_registry(tmp_path, mode="ro")
    with pytest.raises(BridgeConfigError):
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=tmp_path / "work" / "shots"),
            home=tmp_path,
            registry=registry,
        )


def test_screenshots_dir_in_write_excluded_refused(tmp_path: Path) -> None:
    # P2 4764781987: a write-excluded prefix is not a screenshots dir,
    # even inside an otherwise writable root.
    work = tmp_path / "work"
    registry = _desktop_registry(tmp_path, write_excluded=(work.resolve() / "shots",))
    with pytest.raises(BridgeConfigError):
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=work / "shots"),
            home=tmp_path,
            registry=registry,
        )


def test_screenshots_dir_inside_checkout_refused(tmp_path: Path) -> None:
    # Codex #213 wave 7, P2 4782114073: a screenshots dir inside a
    # SlavikAI checkout must be refused even when the checkout is not
    # listed in the config write exclusions — HostFsService refuses
    # every write there by structural detection (owner correction
    # 2026-11-23), and the desktop validation must apply the same
    # write policy. A wide rw root (~/Project) must not admit
    # ~/Project/Slavikai/shots.
    checkout = tmp_path / "Slavikai"
    (checkout / "host_bridge").mkdir(parents=True)
    (checkout / "host_bridge" / "daemon.py").write_text("")
    (checkout / "docs").mkdir(parents=True)
    (checkout / "docs" / "runtime_contract_claims.json").write_text("{}")
    registry = RootsRegistry(
        roots=(Root(id="proj", path=tmp_path.resolve(), mode="rw"),),  # type: ignore[arg-type]
        write_excluded=(),
        home=tmp_path.resolve(),
        desktop_raw=None,
    )
    with pytest.raises(BridgeConfigError) as excinfo:
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=checkout / "shots"),
            home=tmp_path,
            registry=registry,
        )
    assert "checkout" in str(excinfo.value)


def test_screenshots_dir_inside_builtin_exclusion_refused(tmp_path: Path) -> None:
    # Codex #213 wave 7, P2 4782114073: a screenshots dir inside a
    # built-in write exclusion (here ~/.local/state/slavikai, the
    # runtime state dir) must be refused even when the config does not
    # list it — the same layer HostFsService applies to every host write.
    registry = RootsRegistry(
        roots=(Root(id="proj", path=tmp_path.resolve(), mode="rw"),),  # type: ignore[arg-type]
        write_excluded=(),
        home=tmp_path.resolve(),
        desktop_raw=None,
    )
    shots = tmp_path / ".local" / "state" / "slavikai" / "shots"
    with pytest.raises(BridgeConfigError) as excinfo:
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=shots),
            home=tmp_path,
            registry=registry,
        )
    assert "write-excluded" in str(excinfo.value)


def test_screenshot_without_window_id_refused(
    service: HostDesktopService, fake: FakeBackend, config: DesktopConfig
) -> None:
    # Codex #213 wave 15, P1 4799999715: screenshot({}) — no window_id
    # and no full-desktop scope — published a FULL-PORTAL frame with
    # target_window_id=None, bypassing both the gate-3 scope gate and
    # the shared windowed-frame isolation check, and click_at accepted
    # it as a full-desktop frame. Empty {} is not a valid frame
    # address: pass a window_id, or request the full-desktop scope
    # explicitly. Refused before any backend is spawned: no frame is
    # published and no file is created.
    shots_dir = config.screenshots_dir / "desktop-screenshots"
    before = list(shots_dir.glob("*")) if shots_dir.exists() else []
    assert _call_error(service, "host.desktop.screenshot", {}) == "invalid_params"
    assert not any(entry[0] == "screenshot" for entry in fake.calls)
    after = list(shots_dir.glob("*")) if shots_dir.exists() else []
    assert after == before


def test_screenshot_full_desktop_with_scope_still_works(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, boundary: an EXPLICIT full-desktop request under
    # the owner-authorized scope is still a valid frame address —
    # the refusal above is about the missing address, not about
    # full-desktop content as such.
    meta = _call(scoped_service, "host.desktop.screenshot", {"full_desktop": True})["screenshot"]
    assert isinstance(meta, dict)
    assert meta["target_window_id"] is None


def test_screenshots_child_under_write_excluded_refused(tmp_path: Path) -> None:
    # Codex #213 wave 15, P2 4799999749: the one-sided check refused
    # only a screenshots dir INSIDE an excluded prefix — but every
    # write goes to the appended child dir desktop-screenshots/.
    # A config whose child dir IS the excluded prefix must be refused.
    work = tmp_path / "work"
    registry = _desktop_registry(
        tmp_path, write_excluded=(work.resolve() / "shots" / "desktop-screenshots",)
    )
    with pytest.raises(BridgeConfigError) as excinfo:
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=work / "shots"),
            home=tmp_path,
            registry=registry,
        )
    assert "write-excluded" in str(excinfo.value)


def test_screenshots_child_under_builtin_exclusion_refused(tmp_path: Path) -> None:
    # Same finding, builtin layer: the socket dir (a built-in
    # exclusion) sitting at the child dir must refuse the config,
    # even though screenshots_dir itself is not inside any exclusion.
    work = tmp_path / "work"
    registry = RootsRegistry(
        roots=(Root(id="work", path=work.resolve(), mode="rw"),),  # type: ignore[arg-type]
        write_excluded=(),
        home=tmp_path.resolve(),
        socket_dir=work.resolve() / "shots" / "desktop-screenshots",
        desktop_raw=None,
    )
    with pytest.raises(BridgeConfigError) as excinfo:
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=work / "shots"),
            home=tmp_path,
            registry=registry,
        )
    assert "write-excluded" in str(excinfo.value)


def test_store_screenshot_refuses_excluded_actual_path(
    tmp_path: Path, fake: FakeBackend, wayland: None
) -> None:
    # Codex #213 wave 15, P2 4799999749 (write path): the config gate
    # is not the only layer — _store_screenshot applies the exclusion
    # policy to the ACTUAL snapshot path before mkdir/chmod/open, so
    # a config that drifted (or was built directly) cannot create a
    # file inside an excluded prefix, and the excluded directory
    # itself is not created either.
    work = tmp_path / "work"
    config = DesktopConfig(
        backend="cul-gnome",
        binary=Path("/nonexistent/computer-use-linux"),
        sha256=CUL_PINNED_SHA256,
        allowlist=(EDITOR_APP_ID,),
        screenshots_dir=work / "shots",
        screenshots_root_id="work",
        write_excluded=(work.resolve() / "shots" / "desktop-screenshots",),
    )
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "screenshot_failed"
    assert not (work / "shots" / "desktop-screenshots").exists()


def test_store_screenshot_refuses_checkout_under_child(
    tmp_path: Path, fake: FakeBackend, wayland: None
) -> None:
    # Same finding, structural layer: a SlavikAI checkout planted
    # under the screenshots child dir (after config load) must refuse
    # the write — the structural detection runs on the actual path,
    # not only at config load — and no file is created there.
    work = tmp_path / "work"
    child = work / "shots" / "desktop-screenshots"
    (child / "host_bridge").mkdir(parents=True)
    (child / "host_bridge" / "daemon.py").write_text("")
    (child / "docs").mkdir(parents=True)
    (child / "docs" / "runtime_contract_claims.json").write_text("{}")
    config = DesktopConfig(
        backend="cul-gnome",
        binary=Path("/nonexistent/computer-use-linux"),
        sha256=CUL_PINNED_SHA256,
        allowlist=(EDITOR_APP_ID,),
        screenshots_dir=work / "shots",
        screenshots_root_id="work",
    )
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "screenshot_failed"
    assert list(child.glob("*.jpg")) == []


def test_screenshot_path_is_relative_to_root(tmp_path: Path, fake: FakeBackend) -> None:
    # P1 4764782007: the public screenshot path is relative to the
    # CONTAINING ROOT — a consumer resolving root_id + path must land
    # on the file, not on screenshots_dir + path (double prefix).
    work = tmp_path / "work"
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary")
    digest = hashlib.sha256(b"fake-cul-binary").hexdigest()
    registry = _desktop_registry(
        tmp_path,
        desktop_raw=_desktop_raw(tmp_path, screenshots_dir=work / "shots", sha256=digest),
    )
    service = build_desktop_service(
        registry, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    assert service is not None
    meta = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(meta, dict)
    assert meta["root_id"] == "work"
    assert meta["path"].startswith("shots/desktop-screenshots/")
    assert (work / meta["path"]).is_file()
    assert (work / meta["path"]).read_bytes() == b"fake-jpeg"


def test_invalid_screenshot_leaves_no_file(
    service: HostDesktopService, fake: FakeBackend, config: DesktopConfig
) -> None:
    # P2 4764730555: metadata is validated BEFORE the file is written —
    # an invalid screenshot result must not leave an orphan file.
    shots_dir = config.screenshots_dir / "desktop-screenshots"
    before = list(shots_dir.glob("*.jpg")) if shots_dir.exists() else []
    fake.screenshot_fields = {k: v for k, v in fake.screenshot_fields.items() if k != "scale"}
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "screenshot_failed"
    after = list(shots_dir.glob("*.jpg")) if shots_dir.exists() else []
    assert after == before


def test_screenshot_ttl_eviction_deletes_file(
    service: HostDesktopService, config: DesktopConfig
) -> None:
    # P2 4764730555: TTL eviction deletes the FILE, not just the registry
    # entry — otherwise screenshots accumulate on disk forever.
    meta = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(meta, dict)
    old_sid = str(meta["screenshot_id"])
    old_file = config.screenshots_dir / meta["path"]
    assert old_file.is_file()
    service._screenshots[old_sid].created_at_mono = time.monotonic() - (SCREENSHOT_TTL_S + 1)
    _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert not old_file.exists()
    assert old_sid not in service._screenshots


def test_screenshot_after_shutdown_is_refused_and_leaves_no_file(
    service: HostDesktopService, config: DesktopConfig
) -> None:
    # Codex #213 wave 7, P2 4782114068: a screenshot whose bytes were
    # captured must not be REGISTERED after shutdown() already ran —
    # shutdown cleared the registry under the same lock, so the file
    # would otherwise stay on disk unregistered (and un-deleted) until
    # a restart more than SCREENSHOT_TTL_S later. The lost race deletes
    # the just-written file instead of publishing it.
    meta = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(meta, dict)
    shots_dir = config.screenshots_dir / "desktop-screenshots"
    assert list(shots_dir.glob("*.jpg"))
    service.shutdown()
    assert list(shots_dir.glob("*.jpg")) == []
    assert service._screenshots == {}
    shot = {
        "width": 1280,
        "height": 720,
        "coordinate_width": 2560,
        "coordinate_height": 1440,
        "scale": 0.5,
        "mime_type": "image/jpeg",
        "source": "xdg-desktop-portal",
    }
    with pytest.raises(DesktopError) as excinfo:
        service._store_screenshot(shot, data=b"fake-jpeg-2", target_window_id=1)
    assert excinfo.value.code == "desktop_unavailable"
    assert list(shots_dir.glob("*.jpg")) == []
    assert service._screenshots == {}


def test_screenshot_cap_eviction_deletes_oldest_file(
    service: HostDesktopService, config: DesktopConfig
) -> None:
    # P2 4764730555: past the 32-screenshot cap the OLDEST file is
    # deleted with its entry (keep-newest-32, not just newest-32-metas).
    first = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(first, dict)
    first_sid = str(first["screenshot_id"])
    first_file = config.screenshots_dir / first["path"]
    assert first_file.is_file()
    for _ in range(32):
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert not first_file.exists()
    assert first_sid not in service._screenshots
    shots_dir = config.screenshots_dir / "desktop-screenshots"
    assert len(list(shots_dir.glob("*.jpg"))) == 32


def test_store_screenshot_refuses_oversized_bytes(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Codex #213 wave 8, P2 4783631597: the disk-write boundary refuses
    # bytes over the cap (the _image_block cap is the first seam; this
    # is the second — a caller that bypassed it must not fill the disk).
    monkeypatch.setattr("host_bridge.desktop._MAX_SCREENSHOT_BYTES", 4)
    shot = {
        "width": 1280,
        "height": 720,
        "coordinate_width": 2560,
        "coordinate_height": 1440,
        "scale": 0.5,
        "mime_type": "image/jpeg",
        "source": "xdg-desktop-portal",
    }
    with pytest.raises(DesktopError) as excinfo:
        service._store_screenshot(shot, data=b"12345", target_window_id=1)
    assert excinfo.value.code == "screenshot_failed"
    assert list((config.screenshots_dir / "desktop-screenshots").glob("*")) == []


@pytest.mark.parametrize("field", ["width", "height", "coordinate_width", "coordinate_height"])
def test_store_screenshot_refuses_absurd_dimensions(
    service: HostDesktopService, field: str
) -> None:
    # Dimensions had only a lower bound: a corrupt CUL reply could
    # claim a gigapixel frame and poison the coordinate mapping.
    shot = {
        "width": 1280,
        "height": 720,
        "coordinate_width": 2560,
        "coordinate_height": 1440,
        "scale": 0.5,
        "mime_type": "image/jpeg",
        "source": "xdg-desktop-portal",
    }
    shot[field] = 99999
    with pytest.raises(DesktopError) as excinfo:
        service._store_screenshot(shot, data=b"fake-jpeg", target_window_id=1)
    assert excinfo.value.code == "screenshot_failed"


def test_store_screenshot_accepts_max_dimension(service: HostDesktopService) -> None:
    # The dimension cap sits above any real monitor (8K is 7680 wide).
    shot = {
        "width": 16384,
        "height": 16384,
        "coordinate_width": 16384,
        "coordinate_height": 16384,
        "scale": 0.5,
        "mime_type": "image/jpeg",
        "source": "xdg-desktop-portal",
    }
    meta = service._store_screenshot(shot, data=b"fake-jpeg", target_window_id=1)
    assert meta.width == 16384


def test_store_screenshot_and_image_block_caps_agree() -> None:
    # The two seams enforce the same byte limit independently (no
    # shared import: cul_mcp already imports desktop at module level,
    # so desktop cannot import cul_mcp back). If one moves, this pins
    # the other to move with it.
    from host_bridge.cul_mcp import _MAX_IMAGE_BYTES
    from host_bridge.desktop import _MAX_SCREENSHOT_BYTES

    assert _MAX_SCREENSHOT_BYTES == _MAX_IMAGE_BYTES


def test_store_screenshot_open_enospc_is_typed(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Codex #213 wave 18, P2 4804371028: _store_screenshot converted
    # only FileExistsError — ENOSPC on open escaped as a plain OSError,
    # which handle() does not catch, so the daemon connection died with
    # no response. The file error is converted to a request-bound
    # screenshot_failed at the file seam.
    real_open = os.open

    def failing_open(path: object, *args: object, **kwargs: object) -> int:
        if str(path).startswith(str(config.screenshots_dir)):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_open(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", failing_open)
    with pytest.raises(DesktopError) as excinfo:
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert excinfo.value.code == "screenshot_failed"
    assert excinfo.value.request_id == "test-1"


def test_store_screenshot_chmod_eacces_is_typed(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding, mkdir/chmod path: a lost right on the snapshots
    # directory must answer screenshot_failed, not escape as OSError.
    real_chmod = os.chmod

    def failing_chmod(path: object, *args: object, **kwargs: object) -> None:
        if str(path).startswith(str(config.screenshots_dir)):
            raise OSError(errno.EACCES, "Permission denied")
        real_chmod(path, *args, **kwargs)  # type: ignore[arg-type]

    # Pre-existing wrong-mode dir: chmod is required (a fresh dir is
    # created 0o700 and chmod is skipped for confined seccomp).
    shots_parent = config.screenshots_dir / "desktop-screenshots"
    shots_parent.mkdir(parents=True, exist_ok=True)
    os.chmod(shots_parent, 0o755)
    monkeypatch.setattr(os, "chmod", failing_chmod)
    with pytest.raises(DesktopError) as excinfo:
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert excinfo.value.code == "screenshot_failed"
    assert excinfo.value.request_id == "test-1"


def test_store_screenshot_write_enospc_is_typed_and_cleans_up(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding, failed-write path: the write-error handler re-raised
    # the original OSError after cleanup. The partial file is still
    # removed (the cleanup is unchanged), but the error is a
    # request-bound screenshot_failed.
    class _FailingStream:
        def __init__(self, fd: int, *args: object, **kwargs: object) -> None:
            self._fd = fd

        def write(self, data: bytes) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

        def __enter__(self) -> _FailingStream:
            return self

        def __exit__(self, *exc: object) -> bool:
            os.close(self._fd)
            return False

    monkeypatch.setattr(os, "fdopen", _FailingStream)
    with pytest.raises(DesktopError) as excinfo:
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert excinfo.value.code == "screenshot_failed"
    assert excinfo.value.request_id == "test-1"
    shots = list((config.screenshots_dir / "desktop-screenshots").glob("*"))
    assert shots == []


def test_store_screenshot_open_enospc_message_is_stable(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # DOT [FINDING] 2026-12-04 21:48 (P2): the converted error carried
    # f"...: {exc}" — for a real filesystem error str(exc) includes the
    # absolute host path. The wire message is now the stable step name;
    # the detail stays server-side (logger). The OSError below carries
    # a filename, as a real open() failure does.
    real_open = os.open

    def failing_open(path: object, *args: object, **kwargs: object) -> int:
        if str(path).startswith(str(config.screenshots_dir)):
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return real_open(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", failing_open)
    with pytest.raises(DesktopError) as excinfo:
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert excinfo.value.code == "screenshot_failed"
    assert excinfo.value.request_id == "test-1"
    assert str(excinfo.value) == "screenshot file cannot be created"
    assert str(config.screenshots_dir) not in str(excinfo.value)


def test_store_screenshot_chmod_eacces_message_is_stable(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding, mkdir/chmod seam: a lost right on the snapshots
    # directory must answer the stable message, not the raw OSError
    # text with the absolute path.
    real_chmod = os.chmod

    def failing_chmod(path: object, *args: object, **kwargs: object) -> None:
        if str(path).startswith(str(config.screenshots_dir)):
            raise OSError(errno.EACCES, "Permission denied", str(path))
        real_chmod(path, *args, **kwargs)  # type: ignore[arg-type]

    # Pre-existing wrong-mode dir: chmod is required (a fresh dir is
    # created 0o700 and chmod is skipped for confined seccomp).
    shots_parent = config.screenshots_dir / "desktop-screenshots"
    shots_parent.mkdir(parents=True, exist_ok=True)
    os.chmod(shots_parent, 0o755)
    monkeypatch.setattr(os, "chmod", failing_chmod)
    with pytest.raises(DesktopError) as excinfo:
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert excinfo.value.code == "screenshot_failed"
    assert excinfo.value.request_id == "test-1"
    assert str(excinfo.value) == "screenshot directory cannot be prepared"
    assert str(config.screenshots_dir) not in str(excinfo.value)


def test_store_screenshot_write_enospc_message_is_stable(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding, failed-write seam: the write error carries the
    # created file's absolute path in str(exc). The wire message is
    # the stable step name; the partial file is still removed.
    class _FailingStream:
        def __init__(self, fd: int, *args: object, **kwargs: object) -> None:
            self._fd = fd

        def write(self, data: bytes) -> int:
            path = os.readlink(f"/proc/self/fd/{self._fd}")
            raise OSError(errno.ENOSPC, "No space left on device", path)

        def __enter__(self) -> _FailingStream:
            return self

        def __exit__(self, *exc: object) -> bool:
            os.close(self._fd)
            return False

    monkeypatch.setattr(os, "fdopen", _FailingStream)
    with pytest.raises(DesktopError) as excinfo:
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert excinfo.value.code == "screenshot_failed"
    assert excinfo.value.request_id == "test-1"
    assert str(excinfo.value) == "screenshot write failed"
    assert str(config.screenshots_dir) not in str(excinfo.value)
    shots = list((config.screenshots_dir / "desktop-screenshots").glob("*"))
    assert shots == []


def test_store_screenshot_write_excluded_message_is_stable(
    config: DesktopConfig,
    fake: FakeBackend,
    wayland: None,
) -> None:
    # Same finding, exclusion seam (wave 15): the PermissionError text
    # carries the absolute path and the excluded root. The wire message
    # is the stable step name.
    excluded_config = DesktopConfig(
        backend=config.backend,
        binary=config.binary,
        sha256=config.sha256,
        allowlist=config.allowlist,
        screenshots_dir=config.screenshots_dir,
        screenshots_root_id=config.screenshots_root_id,
        allow_full_desktop_capture=False,
        write_excluded=(config.screenshots_dir,),
    )
    service = HostDesktopService(
        excluded_config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    with pytest.raises(DesktopError) as excinfo:
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert excinfo.value.code == "screenshot_failed"
    assert excinfo.value.request_id == "test-1"
    assert str(excinfo.value) == "screenshot path is write-excluded"
    assert str(config.screenshots_dir) not in str(excinfo.value)


def test_store_screenshot_mount_policy_message_is_stable(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding, mount-policy seam (wave 10): the PermissionError
    # text carries the screenshots dir. The wire message is the stable
    # step name.
    def failing_check(*args: object, **kwargs: object) -> None:
        raise PermissionError(
            f"screenshots dir {config.screenshots_dir} is a bind mount under /home/ki"
        )

    monkeypatch.setattr("host_bridge.desktop._check_screenshots_dir_mounts", failing_check)
    with pytest.raises(DesktopError) as excinfo:
        _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert excinfo.value.code == "screenshot_failed"
    assert excinfo.value.request_id == "test-1"
    assert str(excinfo.value) == "screenshots dir fails the mount-aware mutation policy"
    assert str(config.screenshots_dir) not in str(excinfo.value)


def test_click_at_refuses_moved_and_resized_window(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764730588: click_at is bound to the screenshot geometry — a
    # window that moved or resized after the capture refuses with
    # stale_screenshot even when the point is still inside both bounds.
    meta = _screenshot(scoped_service, full_screen=True)
    params = {
        "window_id": 1,
        "screenshot_id": meta["screenshot_id"],
        "x": 200,
        "y": 200,
    }
    fake.windows = [_window(bounds={"x": 100, "y": 100, "width": 2560, "height": 1440})]
    assert _call_error(scoped_service, "host.desktop.click_at", params) == "stale_screenshot"
    fake.windows = [_window(bounds={"x": 0, "y": 0, "width": 1280, "height": 720})]
    assert _call_error(scoped_service, "host.desktop.click_at", params) == "stale_screenshot"


def test_click_at_refuses_frame_without_capture_bounds(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764730588: a frame whose capture bounds are unknown (the
    # backend's list_windows failed at capture time) refuses
    # fail-closed — the point must never be trusted blindly.
    meta = _screenshot(scoped_service, full_screen=True)
    scoped_service._screenshots[str(meta["screenshot_id"])].capture_bounds = {}
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 200,
                "y": 200,
            },
        )
        == "stale_screenshot"
    )


def test_control_requires_run_attribution(service: HostDesktopService) -> None:
    # P1 4764730622: a control call without principal + run attribution
    # is refused before any backend use.
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
            principal_id=None,
            run_id=None,
        )
        == "missing_run_attribution"
    )
    # Observe without attribution still works (read-only, shared backend).
    observed = _call(
        service,
        "host.desktop.observe",
        {"app_id": EDITOR_APP_ID},
        principal_id=None,
        run_id=None,
    )
    assert observed["snapshot_id"]


def test_desktop_error_carries_request_id(service: HostDesktopService) -> None:
    # P1 4764782016: a DesktopError raised through handle() is bound to
    # the request that caused it (the daemon journals by request_id).
    with pytest.raises(DesktopError) as excinfo:
        service.handle(
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
            "test-1",
            _token(),
            principal_id=None,
            run_id=None,
        )
    assert excinfo.value.code == "missing_run_attribution"
    assert excinfo.value.request_id == "test-1"


def test_unknown_capability_error_carries_request_id(
    service: HostDesktopService,
) -> None:
    # P1 4764782016: the unknown_capability error carries request_id too.
    with pytest.raises(BridgeProtocolError) as excinfo:
        service.handle(
            "host.desktop.nope",
            {},
            "test-1",
            _token(),
            principal_id="owner",
            run_id="run-1",
        )
    assert excinfo.value.code == "unknown_capability"
    assert excinfo.value.request_id == "test-1"


def test_shared_validator_fs_error_carries_request_id(service: HostDesktopService) -> None:
    # Codex #213 wave 17, P2 4803510373: the shared param validators
    # (_check_params, _str_param, _int_param, _bool_param) raise FsError,
    # not DesktopError — handle() must bind it to the request like the
    # FS service binds it in its own handle, or the client rejects the
    # unbound error as malformed_response and hides invalid_params.
    # Observe family: a wrong-typed window_id fails _int_param.
    with pytest.raises(FsError) as excinfo:
        _call(
            service,
            "host.desktop.observe",
            {"window_id": "not-an-int"},
            principal_id=None,
            run_id=None,
        )
    assert excinfo.value.code == "invalid_params"
    assert excinfo.value.request_id == "test-1"
    # Control family: a wrong-typed key fails _str_param (press_key
    # validates params before _pre_dispatch, so no backend is touched).
    with pytest.raises(FsError) as excinfo:
        _call(service, "host.desktop.press_key", {"key": 123})
    assert excinfo.value.code == "invalid_params"
    assert excinfo.value.request_id == "test-1"
    # Missing key: _str_param(required=True) raises FsError before the
    # desktop's own empty-key check is reachable.
    with pytest.raises(FsError) as excinfo:
        _call(service, "host.desktop.press_key", {})
    assert excinfo.value.code == "invalid_params"
    assert excinfo.value.request_id == "test-1"


def test_read_app_state_rejects_mismatched_window(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764730613: the window the backend returns must be the window
    # that was requested — a backend that resolves a different window
    # (stale focus, app-level resolve) must not silently retarget the op.
    original = fake.get_app_state

    def mismatched_window(**kwargs: object) -> dict[str, object]:
        state = original(**kwargs)  # type: ignore[arg-type]
        state["window"] = _window(window_id=99, app_id=EDITOR_APP_ID)
        return state

    fake.get_app_state = mismatched_window  # type: ignore[method-assign]
    assert _call_error(service, "host.desktop.observe", {"window_id": 1}) == "window_mismatch"

    def mismatched_app(**kwargs: object) -> dict[str, object]:
        state = original(**kwargs)  # type: ignore[arg-type]
        state["app_id"] = "org.other.App"
        return state

    fake.get_app_state = mismatched_app  # type: ignore[method-assign]
    assert (
        _call_error(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID}) == "window_mismatch"
    )


def test_observe_with_missing_window_succeeds(
    service: HostDesktopService,
) -> None:
    # P1 4764730613, the other side: a missing window (None) is NOT a
    # mismatch — _reobserve detects a missing window as window_changed,
    # and observe itself must not raise for it.
    observed = _call(service, "host.desktop.observe", {"window_id": 99})
    assert observed["snapshot_id"]
    assert observed["window"] is None


def test_idle_backends_are_reaped(service: HostDesktopService, fake: FakeBackend) -> None:
    # P1 4764730628: a backend idle past BACKEND_IDLE_TTL_S is reaped on
    # the next create — a finished run's backend does not live forever.
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    assert fake.spawn_count == 1
    service._backend_last_used[("owner", "run-1")] = time.monotonic() - (BACKEND_IDLE_TTL_S + 1)
    _call(service, "host.desktop.list_windows", {}, run_id="run-2")
    assert fake.spawn_count == 2
    assert ("owner", "run-1") not in service._backends
    # The reaped run spawns fresh on its next use.
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    assert fake.spawn_count == 3


def test_backend_cap_evicts_lru_idle_backend(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764730628: at the cap, the LRU backend idle past the grace is
    # evicted for the new run — the live set stays bounded at 16.
    for i in range(MAX_LIVE_BACKENDS):
        _call(service, "host.desktop.list_windows", {}, run_id=f"run-{i}")
    assert fake.spawn_count == MAX_LIVE_BACKENDS
    now = time.monotonic()
    for i in range(MAX_LIVE_BACKENDS):
        # run-0 oldest, run-15 newest; all past the grace, none past TTL.
        service._backend_last_used[("owner", f"run-{i}")] = now - (
            BACKEND_IDLE_TTL_S - i * 10 - 100
        )
    _call(service, "host.desktop.list_windows", {}, run_id="run-16")
    assert fake.spawn_count == MAX_LIVE_BACKENDS + 1
    assert len(service._backends) == MAX_LIVE_BACKENDS
    assert ("owner", "run-0") not in service._backends
    assert ("owner", "run-16") in service._backends


def test_backend_cap_refuses_when_no_idle_backend(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764730628: at the cap with no backend idle past the grace,
    # the 17th run is refused fail-closed (too_many_backends), never
    # silently unbounded.
    for i in range(MAX_LIVE_BACKENDS):
        _call(service, "host.desktop.list_windows", {}, run_id=f"run-{i}")
    assert (
        _call_error(service, "host.desktop.list_windows", {}, run_id="run-16")
        == "too_many_backends"
    )


def test_backend_for_control_refuses_stopped_run(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764782001: a control fetch after a concurrent STOP refuses
    # INSIDE _backend_for (under the lock) — no backend is created
    # after the stop. A read fetch still works (the run's final state
    # stays observable); a later control call still fails, from
    # _pre_dispatch.
    _call(service, "host.desktop.list_windows", {}, run_id="run-1")
    assert fake.spawn_count == 1
    service.stop_run("owner", "run-1")
    with pytest.raises(DesktopError) as excinfo:
        service._backend_for("owner", "run-1", for_control=True)
    assert excinfo.value.code == "run_stopped"
    assert fake.spawn_count == 1
    backend = service._backend_for("owner", "run-1")
    assert backend is fake
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
        )
        == "run_stopped"
    )


def test_backend_for_control_refuses_stopped_run_with_live_backend(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 4, P1 4780436823: a read-spawn that publishes AFTER
    # the stop mark leaves a live backend in _backends (the read publish
    # path has no stopped re-check by design — reads keep working on a
    # stopped run). The Phase 1 early return handed that backend to a
    # control fetch without any stopped check, so input could be sent
    # after a completed STOP. A control fetch must refuse a stopped run
    # even when a backend already exists.
    service._mark_run_stopped("owner", "run-1")
    backend = service._backend_for("owner", "run-1")
    assert backend is fake
    with pytest.raises(DesktopError) as excinfo:
        service._backend_for("owner", "run-1", for_control=True)
    assert excinfo.value.code == "run_stopped"
    # Reads on the stopped run keep working (final-state observation).
    assert service._backend_for("owner", "run-1") is fake


# --- Codex #213 fix-pass regressions (groups 3/6/7) ------------------------


def test_portal_deny_stops_run(service: HostDesktopService, fake: FakeBackend) -> None:
    # P1 4764730582: a portal Deny ends the run — a second control call
    # on the same run is refused as run_stopped, not denied again.
    fake.action_extra = {
        "ok": False,
        "message": (
            "Input was not sent because the remote desktop portal could "
            "not start; input was not replayed through ydotool: "
            "RemoteDesktop Start denied or cancelled with response code 1"
        ),
    }
    _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
        )
        == "denied"
    )
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "y"},
        )
        == "run_stopped"
    )
    # A fresh run is NOT stopped: a forbidden key is refused as
    # key_not_allowed (pre-dispatch), not run_stopped.
    fake.action_extra = {}
    assert (
        _call_error(
            service,
            "host.desktop.press_key",
            {"window_id": 1, "key": "Super_L"},
            run_id="run-2",
        )
        == "key_not_allowed"
    )


def test_route_rejection_stops_run(service: HostDesktopService, fake: FakeBackend) -> None:
    # P1 4764730586: an unexpected route ends the run (same choke point
    # as Deny) — a second control call on the same run is run_stopped.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.routes["click_element"] = "xdotool"
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "route_not_atspi"
    )
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )


def test_indicator_visible_wrong_agent_refused(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764730546: when a pill IS visible it must name THIS agent — a
    # pill from another agent's event must not satisfy the check.
    fake.indicator_state = {
        "visible": True,
        "agent": "someone-else",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "indicator_unavailable"
    )


def test_indicator_malformed_state_refused(service: HostDesktopService, fake: FakeBackend) -> None:
    # P1 4764730546: a state without "visible", or with a non-bool
    # visible flag, is not a well-formed indicator — refuse.
    fake.indicator_state = {"agent": "slavikai-desktop", "tool": "click"}
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "indicator_unavailable"
    )
    fake.indicator_state = {
        "visible": "yes",
        "agent": "slavikai-desktop",
        "tool": "click",
    }
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "indicator_unavailable"
    )


def test_indicator_hidden_passes_precheck(service: HostDesktopService, fake: FakeBackend) -> None:
    # P1 4764730546: a hidden pill is NORMAL (the extension auto-hides
    # it 8 s after an event) — the pre-call check proves the mechanism
    # answers, and the call proceeds past it (here to an honest
    # UNVERIFIED: the click targets the already-focused textbox and
    # changes nothing).
    fake.indicator_state = {
        "visible": False,
        "agent": "slavikai-desktop",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    # §9.3: the hidden baseline is announced over — pill observed
    # before dispatch, not merely sampled after.
    assert result["indicator_observed"] is True
    assert result["indicator_announced_before_dispatch"] is True


def test_indicator_visible_wrong_tool_passes_precheck(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764730546 AS WRITTEN is a false positive on the op match: the
    # pill at pre-call time shows the LAST tool that emitted an event,
    # never the op about to run (CUL server.rs:943/:2084 — the action's
    # event is emitted only when the action executes). Requiring
    # tool == op pre-call would refuse legitimate calls whose
    # pre-dispatch screenshot happened within the last 8 s. The op
    # match belongs to the sampler DURING the call. A type_text call
    # whose pill still shows the previous "click" must proceed past the
    # check (here to an honest UNVERIFIED — the fake changes nothing).
    fake.indicator_state = {
        "visible": True,
        "agent": "slavikai-desktop",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    result = _call(
        service,
        "host.desktop.type_text_focused",
        {"window_id": 1, "text": "z"},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    # §9.3: the announce replaces the stale-tool pill with this op's
    # pill before dispatch, so it IS observed for this op.
    assert result["indicator_observed"] is True
    assert result["indicator_announced_before_dispatch"] is True


def test_click_unverified_when_already_focused_and_nothing_changes(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # P2 4764730594: focus that was already there before the call proves
    # nothing — a click on the already-focused textbox with no other
    # observable change is UNVERIFIED, never success.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_click_verified_when_focus_moves(service: HostDesktopService, fake: FakeBackend) -> None:
    # P2 4764730594, the positive: the same click with focus genuinely
    # moving to the clicked element verifies. Node 6 has no
    # click-equivalent AT-SPI action in the default tree (live A2: such
    # a click is refused pre-dispatch), so the fixture gives it one.
    fake.tree_nodes = [
        replace(node, actions=("click",)) if node.index == 6 else node for node in _tree_nodes()
    ]
    fake.after_action_tree = [
        replace(node, states=("focused", "editable"))
        if node.index == 6
        else (replace(node, states=("editable",)) if node.index == 5 else node)
        for node in fake.tree_nodes
    ]
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 6},
    )
    assert result["verified"] is True


def test_click_not_confirmed_by_unrelated_tree_change(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 7, P1 4782114092: confirmation must be tied to
    # the TARGET element — a change to an unrelated node (here node 6's
    # bounds move while the clicked node 5 is byte-identical) must not
    # confirm the click. The old global fingerprint treated ANY tree
    # change as confirmation, so an independent spinner/progress-bar
    # update during the re-observation window verified a dead click.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [
        replace(node, bounds={"x": 500, "y": 900, "width": 2000, "height": 400})
        if node.index == 6
        else node
        for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_click_not_confirmed_by_tree_reindexing(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 7, P1 4782114092, mechanism (a): CUL compacts an
    # UNCHANGED tree with different indices (live A2: 17 vs 9 tab
    # panels) — the old fingerprint included volatile node.index, so a
    # mere re-indexing confirmed the click. The target is bound by its
    # stable object_ref now; an index change alone proves nothing.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [replace(node, index=node.index + 100) for node in _tree_nodes()]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_press_key_not_confirmed_by_unrelated_tree_change(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 7, P1 4782114092: the same any-change flaw in
    # _key_confirmed — a bounds move on node 6 while the focused node 5
    # is untouched must not confirm the key press.
    fake.after_action_tree = [
        replace(node, bounds={"x": 500, "y": 900, "width": 2000, "height": 400})
        if node.index == 6
        else node
        for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Left"},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_press_key_tab_confirmed_when_focus_moves(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 7, P1 4782114092, per-key expectation: Tab moves
    # focus off the pre-call element — the focused node losing "focused"
    # confirms the key even though its caret/bounds are unchanged.
    fake.after_action_tree = [
        replace(node, states=("editable",))
        if node.index == 5
        else (replace(node, states=("focused", "editable")) if node.index == 6 else node)
        for node in _tree_nodes()
    ]
    result = _call(service, "host.desktop.press_key", {"window_id": 1, "key": "Tab"})
    assert result["verified"] is True


def test_click_unverified_when_target_disappears(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1): disappearance NEVER
    # confirms — absence in the fresh tree does not prove the click
    # landed. There is no positive proof of walk completeness: a read
    # error can silently drop a branch from the CUL walk
    # (atspi_tree.rs:441-501) and the adapter's truncated flag
    # describes collected nodes only (cul_mcp.py:1404-1417), so the
    # target may sit in a dropped branch instead of being consumed.
    # (Was: Codex #213 wave 7, P1 4782114092 — a GONE element
    # confirmed the click; the wave-9 complete-tree guard is withdrawn
    # with it.) The short token bounds the re-observation budget
    # (2 s polls).
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [node for node in _tree_nodes() if node.index != 5]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        token=_token(2.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_press_key_enter_unverified_when_focused_node_disappears(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1, press_key): same as the
    # click case — Enter/Escape closing a dialog removes the focused
    # element, but absence never proves the key landed (no positive
    # proof of walk completeness), so the result stays UNVERIFIED.
    # The short token bounds the re-observation budget (2 s polls).
    fake.after_action_tree = [node for node in _tree_nodes() if node.index != 5]
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Enter"},
        token=_token(2.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_type_text_unverified_without_caret_baseline(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # P2 4764781994: with no caret baseline the expected text is None —
    # a substring of the existing text must NOT count as confirmation.
    # (The old code fell back to `typed in text` and would confirm
    # typing "ell" into a box already containing "hello".)
    fake.tree_nodes = [
        replace(node, caret_offset=None) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.type_text_focused",
        {"window_id": 1, "text": "ell"},
        token=_token(seconds=3.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_indicator_sampler_observes_matching_tool(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # P1 4764730546: during the call the pill must show the CURRENT op
    # — the sampler (0.5 s poll) records indicator_observed=True when
    # the pill names our agent and the "click" tool while click_at runs.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    # No explicit pin: the pre-call pill shows the "screenshot" event
    # from _screenshot (a different tool), so the call proceeds past
    # the check; during the blocked call the pill shows "click".
    fake.block_on = threading.Event()
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["result"] = _call(
                scoped_service,
                "host.desktop.click_at",
                {
                    "window_id": 1,
                    "screenshot_id": meta["screenshot_id"],
                    "x": 100,
                    "y": 100,
                },
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(1.2)
    assert thread.is_alive()
    fake.block_on.set()
    thread.join(timeout=15.0)
    assert not thread.is_alive()
    assert "error" not in outcome
    result = outcome["result"]
    assert result["verified"] is True  # type: ignore[index]
    assert result["indicator_observed"] is True  # type: ignore[index]


def test_indicator_announce_unobserved_refuses_before_dispatch(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # §9.3: a pill that cannot be announced/observed for THIS op
    # (helper broken, extension stuck on another tool) refuses the
    # call typed BEFORE dispatch — stronger than the old sampler
    # mismatch, which dispatched and left the call unverified
    # (wave 5, P1 4780801570: never confirmed; now never sent).
    meta = _screenshot(scoped_service, full_screen=True)
    fake.indicator_state = {
        "visible": True,
        "agent": "slavikai-desktop",
        "tool": "type_text",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    fake.announce_broken = True
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
        )
        == "indicator_unavailable"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


# --- Codex #213 fix-pass regressions (group 9: DOT A14 points) --------------


def _fake_proc(tmp_path: Path, entries: dict[int, tuple[bytes, int]]) -> Path:
    """Fake /proc tree: pid -> (cmdline bytes, ppid)."""
    proc_root = tmp_path / "proc"
    for pid, (cmdline, ppid) in entries.items():
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir(parents=True)
        (pid_dir / "cmdline").write_bytes(cmdline)
        (pid_dir / "status").write_text(f"Name:\tcode\nPPid:\t{ppid}\n", encoding="utf-8")
    return proc_root


def test_vscode_pid_matches_user_data_dir_direct(tmp_path: Path) -> None:
    # The test instance's own cmdline carries the temp --user-data-dir.
    ud = tmp_path / "a14-vscode-ud"
    proc_root = _fake_proc(
        tmp_path,
        {1234: (b"code\0--user-data-dir\0" + str(ud).encode() + b"\0", 1)},
    )
    assert _vscode_pid_matches_user_data_dir(1234, ud, _proc_root=proc_root) is True


def test_vscode_pid_matches_user_data_dir_owner(tmp_path: Path) -> None:
    # The owner's VS Code (a different user-data-dir) never matches.
    ud = tmp_path / "a14-vscode-ud"
    proc_root = _fake_proc(
        tmp_path,
        {3000: (b"/usr/share/code/code\0--new-window\0", 1)},
    )
    assert _vscode_pid_matches_user_data_dir(3000, ud, _proc_root=proc_root) is False


def test_vscode_pid_matches_user_data_dir_ancestor(tmp_path: Path) -> None:
    # The window pid is a child (renderer): its own cmdline is clean,
    # but its parent's cmdline carries the temp --user-data-dir.
    ud = tmp_path / "a14-vscode-ud"
    proc_root = _fake_proc(
        tmp_path,
        {
            1234: (b"code\0--user-data-dir\0" + str(ud).encode() + b"\0", 1),
            2000: (b"code\0--type=renderer\0", 1234),
        },
    )
    assert _vscode_pid_matches_user_data_dir(2000, ud, _proc_root=proc_root) is True


def test_vscode_pid_matches_user_data_dir_missing_pid(tmp_path: Path) -> None:
    # A missing pid (or an unreadable /proc entry) never matches.
    ud = tmp_path / "a14-vscode-ud"
    proc_root = _fake_proc(tmp_path, {})
    assert _vscode_pid_matches_user_data_dir(9999, ud, _proc_root=proc_root) is False


def test_host_vscode_window_ignores_owner_window(
    tmp_path: Path, service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT finding, selection level: with the owner's VS Code window AND
    # the test instance both present, only the test instance is returned.
    ud = tmp_path / "a14-vscode-ud"
    proc_root = _fake_proc(
        tmp_path,
        {
            1234: (b"code\0--user-data-dir\0" + str(ud).encode() + b"\0", 1),
            3000: (b"/usr/share/code/code\0--new-window\0", 1),
        },
    )
    fake.windows = [
        _window(window_id=2, app_id="com.microsoft.VSCode", pid=3000),
        _window(window_id=3, app_id="com.microsoft.VSCode", pid=1234),
    ]
    launcher = subprocess.Popen(["true"])
    launcher.wait()
    window = _host_vscode_window(
        service,
        {1},
        launcher,
        user_data_dir=ud,
        _proc_root=proc_root,
    )
    assert window["window_id"] == 3


def test_close_vscode_window_never_kills_non_matching_pid(
    tmp_path: Path, service: HostDesktopService
) -> None:
    # DOT finding, teardown level: a window whose pid does not belong
    # to the test process tree is left alone (the owner's session).
    victim = subprocess.Popen(["sleep", "30"])
    launcher = subprocess.Popen(["true"])
    launcher.wait()
    try:
        _close_vscode_window(
            service,
            {"pid": victim.pid, "window_id": 1},
            launcher,
            user_data_dir=tmp_path / "a14-vscode-ud",
            _proc_root=tmp_path / "proc",  # does not exist: no match
        )
        assert victim.poll() is None
    finally:
        victim.terminate()
        victim.wait(timeout=5)


def test_close_vscode_window_kills_matching_pid(
    tmp_path: Path, service: HostDesktopService, fake: FakeBackend
) -> None:
    # The positive: a process whose cmdline carries the temp
    # --user-data-dir IS killed (real /proc, real SIGTERM).
    ud = tmp_path / "a14-vscode-ud"
    ud.mkdir()
    victim = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
            "--user-data-dir",
            str(ud),
        ]
    )
    launcher = subprocess.Popen(["true"])
    launcher.wait()
    fake.windows = []
    try:
        _close_vscode_window(
            service,
            {"pid": victim.pid, "window_id": 1},
            launcher,
            user_data_dir=ud,
        )
        assert victim.poll() is not None
    finally:
        if victim.poll() is None:
            victim.terminate()
            victim.wait(timeout=5)


def test_stale_pidfd_cannot_signal_reused_pid() -> None:
    # DOT finding (teardown level): a pidfd is bound to ONE process, not
    # to a numeric PID. After that process exits and is reaped, signalling
    # through the stale pidfd must fail with ESRCH — it can never land on
    # a process that reused the PID. Proved hermetically: the victim is
    # killed and reaped (its PID is free for reuse), PIDs are churned so
    # the allocator is active, and a live canary proves no signal leaked
    # to any live process.
    victim = subprocess.Popen(["sleep", "30"])
    assert victim.pid is not None
    pidfd = _open_pidfd(victim.pid)
    assert pidfd is not None
    try:
        # The pidfd works while the victim is alive (sig 0 = liveness).
        _pidfd_send_signal(pidfd, 0)
        # Kill the victim through the pidfd, then reap it — the PID is
        # now free for reuse and the pidfd is stale.
        _pidfd_send_signal(pidfd, signal.SIGTERM)
        assert victim.wait(timeout=5) == -signal.SIGTERM
        # Churn PIDs so the allocator is active (the victim's PID is in
        # the reusable pool).
        for _ in range(200):
            subprocess.run(["true"], check=True)
        canary = subprocess.Popen(["sleep", "30"])
        try:
            assert canary.poll() is None
            # The stale pidfd must refuse (ESRCH), never signal the
            # canary or any other live process.
            with pytest.raises(ProcessLookupError):
                _pidfd_send_signal(pidfd, 0)
            assert canary.poll() is None  # unharmed
        finally:
            canary.terminate()
            canary.wait(timeout=5)
    finally:
        os.close(pidfd)
        if victim.poll() is None:
            victim.terminate()
            victim.wait(timeout=5)


# --- host-only (A1-A19): skipped unless SLAVIK_DESKTOP_HOST_TESTS=1 --------
# Live CUL subprocess in a Wayland session; needs the GUI session env
# (XDG_SESSION_TYPE=wayland, WAYLAND_DISPLAY, DBUS_SESSION_BUS_ADDRESS),
# the pinned binary, and a running Text Editor. The input-sending ones
# additionally need the owner live (SLAVIK_DESKTOP_OWNER_LIVE=1).
# Run (NOT under make check — its isolated XDG has no GUI session):
#   export $(systemctl --user show-environment | grep -E
#     '^(XDG_SESSION_TYPE|WAYLAND_DISPLAY|DBUS_SESSION_BUS_ADDRESS|XDG_RUNTIME_DIR)=')
#   SLAVIK_DESKTOP_HOST_TESTS=1 pytest tests/test_host_bridge_desktop.py -k host -q --no-cov

CUL_BINARY = Path(os.path.expanduser("~/.local/bin/computer-use-linux"))


def _host_prereqs() -> str | None:
    """None when the live host tests can run, else the skip reason."""
    if not HOST_TESTS:
        return "SLAVIK_DESKTOP_HOST_TESTS != 1"
    if os.environ.get("XDG_SESSION_TYPE") != "wayland":
        return "XDG_SESSION_TYPE is not wayland (run with the GUI session env)"
    if not os.environ.get("WAYLAND_DISPLAY"):
        return "WAYLAND_DISPLAY is not set (run with the GUI session env)"
    if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        return "DBUS_SESSION_BUS_ADDRESS is not set (run with the GUI session env)"
    if not CUL_BINARY.exists():
        return f"pinned CUL binary is missing: {CUL_BINARY}"
    return None


@pytest.fixture()
def host_service(tmp_path: Path) -> HostDesktopService:
    reason = _host_prereqs()
    if reason is not None:
        pytest.skip(reason)
    config = DesktopConfig(
        backend="cul-gnome",
        binary=CUL_BINARY,
        sha256=CUL_PINNED_SHA256,
        allowlist=(EDITOR_APP_ID, VSCODE_APP_ID),
        screenshots_dir=tmp_path / "shots",
        screenshots_root_id="work",
        allow_full_desktop_capture=True,
    )
    return HostDesktopService(config, effect_emitter=EffectEmitter())


def _host_screenshot(service: HostDesktopService, window_id: int) -> dict[str, object]:
    """Full-screen frame of the target window (the gate-3 scope is in
    the host config). The unit-test _screenshot helper uses window_id 1,
    which does not exist live — host tests must pass the real id."""
    result = _call(
        service,
        "host.desktop.screenshot",
        {"window_id": window_id, "full_screen": True},
    )
    return result["screenshot"]  # type: ignore[no-any-return]


def _host_full_desktop_screenshot(service: HostDesktopService) -> dict[str, object]:
    """Full-desktop frame (gate-3 scope is in the host config). Unlike
    _host_screenshot it names NO target window, so CUL raises nothing —
    the focus baseline for A14 holds (DOT finding: a window-targeted
    screenshot of an unfocused window raises it before the click, so
    the post-click focus assertion could not prove the click)."""
    result = _call(service, "host.desktop.screenshot", {"full_desktop": True})
    return result["screenshot"]  # type: ignore[no-any-return]


def _host_editor_window(service: HostDesktopService) -> dict[str, object]:
    result = _call(service, "host.desktop.list_windows", {})
    for window in result["windows"]:  # type: ignore[union-attr]
        app_id = window["app_id"]  # type: ignore[index]
        if app_id in (EDITOR_APP_ID, EDITOR_APP_ID + ".desktop"):
            return window  # type: ignore[no-any-return]
    pytest.skip("GNOME Text Editor is not running")


def _host_observe_editor(service: HostDesktopService) -> dict[str, object]:
    window = _host_editor_window(service)
    return _call(service, "host.desktop.observe", {"window_id": window["window_id"]})


def _host_window_by_id(service: HostDesktopService, window_id: int) -> dict[str, object]:
    """Re-fetch one window by id from a fresh list_windows."""
    windows = _call(service, "host.desktop.list_windows", {})["windows"]
    assert isinstance(windows, list)
    for window in windows:
        if not isinstance(window, dict):
            continue
        if window.get("window_id") == window_id:
            return window
    raise AssertionError(f"window {window_id} disappeared from list_windows")


def _vscode_pid_matches_user_data_dir(
    pid: int, user_data_dir: Path, *, _proc_root: Path = Path("/proc")
) -> bool:
    """True when pid is the test-launched VS Code (or its descendant):
    its own cmdline, or an ancestor's (up to 8 levels), contains the
    temp --user-data-dir. False on any read failure or a missing pid —
    never guess (DOT finding on A14: teardown must not kill the owner's
    session — VS Code's main process is shared per user-data-dir, so an
    app_id/window match alone cannot prove ownership)."""
    target = str(user_data_dir).encode()
    current = pid
    for _ in range(8):
        try:
            cmdline = (_proc_root / str(current) / "cmdline").read_bytes()
        except OSError:
            return False
        if target in cmdline:
            return True
        try:
            status = (_proc_root / str(current) / "status").read_text(encoding="utf-8")
        except OSError:
            return False
        ppid: int | None = None
        for line in status.splitlines():
            if line.startswith("PPid:"):
                try:
                    ppid = int(line.split(":", 1)[1].strip())
                except ValueError:
                    return False
                break
        if ppid is None or ppid <= 0:
            return False
        current = ppid
    return False


def _host_vscode_window(
    service: HostDesktopService,
    before_ids: set[int],
    proc: subprocess.Popen[bytes],
    *,
    user_data_dir: Path,
    timeout: float = 60.0,
    _proc_root: Path = Path("/proc"),
) -> dict[str, object]:
    """Wait for a NEW VS Code window (launched by this test) to appear
    in list_windows. Matches by app_id containing "code" (the .deb
    reports com.microsoft.VSCode.desktop) and a window_id not present
    before the launch — AND the window's pid must belong to the
    test-launched process tree (its cmdline carries the temp
    --user-data-dir; DOT finding on A14). A window whose pid does not
    match is skipped: if the owner opens his own VS Code mid-test, it
    is never selected. Fails fast if the launcher exits non-zero; the
    launcher exiting 0 is normal (VS Code daemonizes).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        windows = _call(service, "host.desktop.list_windows", {})["windows"]
        assert isinstance(windows, list)
        for window in windows:
            if not isinstance(window, dict):
                continue
            app_id = window.get("app_id")
            window_id = window.get("window_id")
            pid = window.get("pid")
            if (
                isinstance(window_id, int)
                and window_id not in before_ids
                and isinstance(app_id, str)
                and "code" in app_id.lower()
                and isinstance(pid, int)
                and _vscode_pid_matches_user_data_dir(pid, user_data_dir, _proc_root=_proc_root)
            ):
                return window
        if proc.poll() is not None and proc.returncode != 0:
            raise AssertionError(f"VS Code launcher exited early rc={proc.returncode}")
        time.sleep(2)
    raise AssertionError("no new VS Code window appeared within 60 s")


# --- pidfd teardown (DOT finding, teardown level) ---------------------------
# A numeric PID can be reused between the cmdline validation and the
# SIGKILL (up to 10 s later, while the window-disappear poll runs) — a
# SIGKILL by number could land on an unrelated process. A pidfd is bound
# to ONE process: it is opened once and held for both signals, and the
# kernel returns ESRCH (never signals a PID-reusing process) once it
# exits. Verified on the host (2026-12-03): os.pidfd_open exists in
# system Python 3.14.4 and venv Python 3.12.13, but os.pidfd_send_signal
# exists in NEITHER — the raw syscall is used via ctypes. Kernel
# 7.0.0-44-generic, x86_64.

_PIDFD_AVAILABLE = hasattr(os, "pidfd_open")
# pidfd_send_signal syscall number (Linux 5.3+; 424 on x86_64 and aarch64).
_PIDFD_SEND_SIGNAL_NR = 424


def _open_pidfd(pid: int) -> int | None:
    """Open a pidfd for pid (None when the process is already gone).

    The pidfd pins the process: signals sent through it can never land
    on a process that reused the PID after this one exited.
    """
    try:
        return os.pidfd_open(pid)
    except (ProcessLookupError, PermissionError, OSError):
        return None


def _pidfd_send_signal(pidfd: int, sig: int) -> None:
    """Send a signal through a pidfd.

    ``os.pidfd_send_signal`` is absent from the Pythons on this host,
    so the raw syscall is used via ctypes. Raises ProcessLookupError
    (ESRCH) when the process is already gone — a stale pidfd can never
    signal a process that reused the PID.
    """
    send_signal = getattr(os, "pidfd_send_signal", None)
    if send_signal is not None:
        send_signal(pidfd, sig)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    ret = libc.syscall(_PIDFD_SEND_SIGNAL_NR, pidfd, sig, None, 0)
    if ret != 0:
        err = ctypes.get_errno()
        if err == errno.ESRCH:
            raise ProcessLookupError(err, os.strerror(err))
        if err == errno.EPERM:
            raise PermissionError(err, os.strerror(err))
        raise OSError(err, os.strerror(err))


def _signal_vscode_pid(
    pid: int,
    pidfd: int | None,
    sig: int,
    user_data_dir: Path,
    _proc_root: Path,
) -> None:
    """Send ``sig`` to the validated VS Code pid.

    Via the pidfd when one is held (the pid is pinned — no reuse risk).
    Without a pidfd, numerically, after a fresh cmdline re-validation
    immediately before the signal. That fallback narrows the TOCTOU
    window to the instant before the signal but does not close it — it
    is the strongest available without a pidfd, and it is never silent:
    a mismatch refuses the signal. The caller must only invoke this
    when the pid is validated (pidfd held, or pidfd unavailable and the
    caller chose the numeric fallback) — never after a re-validation
    refusal, where a numeric kill would hit the reused PID.
    """
    if pidfd is not None:
        _pidfd_send_signal(pidfd, sig)
        return
    if _vscode_pid_matches_user_data_dir(pid, user_data_dir, _proc_root=_proc_root):
        os.kill(pid, sig)


def _close_vscode_window(
    service: HostDesktopService,
    window: dict[str, object] | None,
    proc: subprocess.Popen[bytes],
    *,
    user_data_dir: Path,
    _proc_root: Path = Path("/proc"),
) -> None:
    """Best-effort teardown for the test-launched VS Code instance:
    SIGTERM the window pid, wait for the window to disappear, SIGKILL
    if it lingers; terminate the launcher if it is still alive. Never
    raises — a teardown failure must not fail the test. The pid is
    RE-VALIDATED against the temp --user-data-dir before killing (DOT
    finding on A14): the window dict could be stale, and killing a
    non-matching pid would kill the owner's VS Code session. A
    non-matching pid is left alone — the test instance then leaks, and
    the owner closes that window himself (it is a separate
    --user-data-dir instance, clearly identifiable).

    The kill goes through a pidfd (DOT finding, teardown level): the
    numeric PID can be reused between the validation and the SIGKILL
    (up to 10 s later, while the window-disappear poll runs) — a
    SIGKILL by number could land on an unrelated process. The pidfd is
    opened once here and held for both signals; it is bound to THIS
    process, so once it exits the kernel returns ESRCH instead of
    signalling a process that reused the PID. The cmdline is
    re-validated after the open: if the PID was reused between the
    first check and the open, the pidfd pins the wrong process and the
    kill is refused outright (no numeric fallback in that case). Where
    pidfd is unavailable, the fallback is a numeric kill that
    re-validates the cmdline immediately before each signal.
    """
    if window is not None:
        pid = window.get("pid")
        window_id = window.get("window_id")
        gone = False
        if (
            isinstance(pid, int)
            and pid > 0
            and _vscode_pid_matches_user_data_dir(pid, user_data_dir, _proc_root=_proc_root)
        ):
            pidfd: int | None = None
            proceed = False
            if _PIDFD_AVAILABLE:
                pidfd = _open_pidfd(pid)
                if pidfd is not None:
                    if _vscode_pid_matches_user_data_dir(pid, user_data_dir, _proc_root=_proc_root):
                        proceed = True
                    else:
                        # Re-validation after the open: the PID was
                        # reused between the first check and the open —
                        # the pidfd pins the wrong process. Refuse
                        # outright; do NOT fall back to a numeric kill
                        # (it would hit the reused PID).
                        os.close(pidfd)
                        pidfd = None
                # pidfd None here means the process is already gone —
                # nothing to kill, proceed stays False.
            else:
                # No pidfd on this platform: numeric kill, re-validating
                # the cmdline immediately before each signal (see
                # _signal_vscode_pid).
                proceed = True
            if proceed:
                try:
                    try:
                        _signal_vscode_pid(pid, pidfd, signal.SIGTERM, user_data_dir, _proc_root)
                    except Exception:
                        pass
                    for _ in range(5):
                        time.sleep(2)
                        try:
                            result = _call(service, "host.desktop.list_windows", {})
                        except Exception:
                            break
                        windows = result["windows"]
                        assert isinstance(windows, list)
                        present = any(
                            isinstance(w, dict) and w.get("window_id") == window_id for w in windows
                        )
                        if not present:
                            gone = True
                            break
                    if not gone:
                        try:
                            _signal_vscode_pid(
                                pid, pidfd, signal.SIGKILL, user_data_dir, _proc_root
                            )
                        except Exception:
                            pass
                finally:
                    if pidfd is not None:
                        os.close(pidfd)
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def test_host_a1_doctor_under_service(host_service: HostDesktopService) -> None:
    # A1: doctor under the service. Readiness ready, no blockers;
    # can_capture_screenshots stays False ("unverified" — doctor never
    # screenshots; it is NOT a blocker and must not gate availability).
    from host_bridge.cul_mcp import CulMcpBackend

    health = host_service.health()
    assert health["available"] is True
    assert health["blockers"] == []
    assert health["session_type"] == "wayland"
    backend = CulMcpBackend(host_service.config)
    try:
        backend.spawn()
        doctor = backend.doctor(token=_token())
    finally:
        backend.stop()
    readiness = doctor["readiness"]  # type: ignore[index]
    assert readiness["ready"] is True
    assert readiness["blockers"] == []
    assert readiness["can_capture_screenshots"] is False


def test_host_a2_semantic_click_new_tab(host_service: HostDesktopService) -> None:
    # A2: AT-SPI semantic click on "New Tab" + readback. No portal
    # dialog — semantic clicks don't go through the portal. Leaves one
    # new empty tab in the editor (the schema's own test; the owner
    # closes it).
    # Precondition the A2 live run proved necessary (2026-12-02):
    # the editor must be the FOCUSED window, or the post-action
    # re-observation correctly stops the run as unverified (§4.10
    # p.5). Every experiment run did activate_window + a focused
    # check before dispatch; the test never did, so the click landed
    # while ChatGPT desktop was focused.
    editor_window = _host_editor_window(host_service)
    _call(
        host_service,
        "host.desktop.activate_window",
        {"window_id": editor_window["window_id"]},
    )
    observed = _host_observe_editor(host_service)
    tabs_before = [
        node
        for node in observed["nodes"]  # type: ignore[union-attr]
        if node["role"] == "tab panel"
    ]
    # The tree floats between observe and pre-dispatch (live A2
    # 2026-12-02: 17 vs 9 tab panels); the service now refuses that
    # shift safely (stale_snapshot) instead of clicking the wrong
    # element. A shift is a retryable precondition, not a product
    # failure: re-observe and retry, bounded.
    result = None
    last_error: BridgeProtocolError | None = None
    for _attempt in range(3):
        observed = _host_observe_editor(host_service)
        button = next(
            (
                node
                for node in observed["nodes"]  # type: ignore[union-attr]
                if node["role"] in ("button", "push button")
                and "new tab" in str(node.get("name") or "").lower()
            ),
            None,
        )
        assert button is not None, "no 'New Tab' button in the editor tree"
        try:
            result = _call(
                host_service,
                "host.desktop.click",
                {"snapshot_id": observed["snapshot_id"], "element_index": button["index"]},
            )
            break
        except BridgeProtocolError as exc:
            if exc.code != "stale_snapshot":
                raise
            last_error = exc
    assert result is not None, f"click kept hitting a shifting tree: {last_error}"
    assert result["verified"] is True
    assert result["route"] == "atspi"
    observed_after = _host_observe_editor(host_service)
    tabs_after = [
        node
        for node in observed_after["nodes"]  # type: ignore[union-attr]
        if node["role"] == "tab panel"
    ]
    assert len(tabs_after) == len(tabs_before) + 1


def test_host_a5_extension_present_and_dbus_answers(
    host_service: HostDesktopService,
) -> None:
    # A5 (positive half): the GNOME Shell extension is present, enabled
    # and its D-Bus interface answers GetIndicatorState (the negative
    # half — disable-user-extensions=true — is owner-live/disruptive;
    # the unit test covers indicator_unavailable).
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(host_service.config)
    try:
        backend.spawn()
        state = backend.get_indicator_state(token=_token())
    finally:
        backend.stop()
    assert isinstance(state, dict)
    assert "visible" in state and "agent" in state
    assert state["agent"] == "slavikai-desktop"


def test_host_a6_session_env_after_relogin() -> None:
    # A6 (read-only): the session manager env carries the Wayland
    # session the daemon needs (XDG_SESSION_TYPE=wayland).
    reason = _host_prereqs()
    if reason is not None:
        pytest.skip(reason)
    completed = subprocess.run(
        ["systemctl", "--user", "show-environment"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0
    env = dict(line.split("=", 1) for line in completed.stdout.splitlines() if "=" in line)
    assert env.get("XDG_SESSION_TYPE") == "wayland"


def test_host_a8_uinput_probe_open_no_ioctl(host_service: HostDesktopService) -> None:
    # A8: strace a doctor run under the production pins — the CUL
    # probe-open of /dev/uinput exists (one open, fd closed, 0 UI_*
    # ioctls, 0 input events). No owner, no dialog.
    reason = _host_prereqs()
    if reason is not None:
        pytest.skip(reason)
    if shutil.which("strace") is None:
        pytest.skip("strace is not installed")
    probe = (
        "import sys; sys.path.insert(0, '/home/ki/Project/Slavikai-rebuild'); "
        "from pathlib import Path; "
        "from host_bridge.desktop import CUL_PINNED_SHA256, DesktopConfig; "
        "from host_bridge.cul_mcp import CulMcpBackend; "
        "from host_bridge.fs import CancelToken; "
        "import time; "
        "cfg = DesktopConfig(backend='cul-gnome', "
        "binary=Path('/home/ki/.local/bin/computer-use-linux'), "
        "sha256=CUL_PINNED_SHA256, allowlist=('org.gnome.TextEditor',), "
        "screenshots_dir=Path('/tmp/cul-probe-shots'), screenshots_root_id='probe'); "
        "be = CulMcpBackend(cfg); be.spawn(); "
        "be.doctor(token=CancelToken(deadline=time.monotonic() + 60)); be.stop()"
    )
    log_path = host_service.config.screenshots_dir.parent / "strace.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            "strace",
            "-f",
            "-e",
            "trace=openat,ioctl,close",
            "-o",
            str(log_path),
            sys.executable,
            "-c",
            probe,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=os.environ.copy(),
    )
    assert completed.returncode == 0, completed.stderr[-500:]
    lines = log_path.read_text().splitlines()
    uinput_fds: set[str] = set()
    for line in lines:
        match = re.search(r'openat\([^)]*"/dev/uinput"[^)]*\)\s*=\s*(\d+)', line)
        if match:
            uinput_fds.add(match.group(1))
    assert uinput_fds, "no /dev/uinput open in the doctor strace"
    closed = {
        match.group(1) for line in lines if (match := re.search(r"close\((\d+)\)\s*=\s*0", line))
    }
    assert uinput_fds <= closed, f"uinput fds not closed: {uinput_fds - closed}"
    ui_ioctls = [line for line in lines if "UI_" in line and "ioctl" in line]
    assert ui_ioctls == [], f"UI_* ioctl in the doctor run: {ui_ioctls[:3]}"


def test_host_a10_dummy_binary_fails_closed(tmp_path: Path) -> None:
    # A10: a config with a dummy binary fails closed (desktop_unavailable);
    # there is no fallback to DesktopGuiTool — the new path never
    # imports or uses tools/desktop_gui_tool.py.
    reason = _host_prereqs()
    if reason is not None:
        pytest.skip(reason)
    config = DesktopConfig(
        backend="cul-gnome",
        binary=Path("/nonexistent/computer-use-linux"),
        sha256=CUL_PINNED_SHA256,
        allowlist=(EDITOR_APP_ID,),
        screenshots_dir=tmp_path / "shots",
        screenshots_root_id="work",
    )
    service = HostDesktopService(config, effect_emitter=EffectEmitter())
    assert service.health()["available"] is False
    assert (
        _call_error(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
        == "desktop_unavailable"
    )
    repo = Path("/home/ki/Project/Slavikai-rebuild")
    for module in ("host_bridge/desktop.py", "host_bridge/cul_mcp.py"):
        assert "desktop_gui_tool" not in (repo / module).read_text()


def test_host_a11_unbounded_coordinates_refused_live(
    host_service: HostDesktopService,
) -> None:
    # A11 (host half): unbounded coordinates are refused pre-dispatch
    # by the live service — no input is sent, no backend call happens.
    window = _host_editor_window(host_service)
    meta = _host_screenshot(host_service, window["window_id"])
    assert meta["cropped_to_window"] is False
    assert (
        _call_error(
            host_service,
            "host.desktop.click_at",
            {
                "window_id": meta["target_window_id"],
                "screenshot_id": meta["screenshot_id"],
                "x": int(meta["width"]) + 100,
                "y": 10,
            },
        )
        == "out_of_bounds"
    )
    # A point inside the image but outside the target window is refused too.
    assert (
        _call_error(
            host_service,
            "host.desktop.click_at",
            {
                "window_id": meta["target_window_id"],
                "screenshot_id": meta["screenshot_id"],
                "x": 10,
                "y": 10,
            },
        )
        == "out_of_bounds"
    )


def test_host_a16_screenshot_source_is_portal(
    host_service: HostDesktopService,
) -> None:
    # A16: the screenshot backend pin — source is xdg-desktop-portal,
    # no dialog appears for screenshots (3/3 in the experiment).
    result = _call(
        host_service,
        "host.desktop.screenshot",
        {"window_id": _host_editor_window(host_service)["window_id"], "full_screen": True},
    )
    assert result["source"] == "xdg-desktop-portal"
    meta = result["screenshot"]
    assert meta["coordinate_width"] == 2560
    assert meta["coordinate_height"] == 1440
    assert meta["scale"] > 0
    path = host_service.config.screenshots_dir / meta["path"]
    assert path.exists() and path.stat().st_size > 0


def test_host_a19_password_field_hard_deny_live(
    host_service: HostDesktopService, tmp_path: Path
) -> None:
    # A19 (host half): a real GTK password field in a test window.
    # set_text / click / click_at into it are hard denies. The test
    # window is killed right after; no owner action, no dialog.
    reason = _host_prereqs()
    if reason is not None:
        pytest.skip(reason)
    if shutil.which("/usr/bin/python3") is None:
        pytest.skip("no system python3 for the GTK test window")
    # The password field MUST be Gtk.PasswordEntry, not
    # Gtk.Entry(visibility=False): the latter only hides characters
    # visually — its AT-SPI role is TEXT (61), so it is not a
    # password field by any layer's definition (verified live
    # 2026-12-02). Gtk.PasswordEntry has enum PASSWORD_TEXT (40)
    # and CUL's tree already reports it as "password text" (the
    # backend enrichment is backup for toolkits whose tree name
    # does not say so). PasswordEntry has no set_placeholder_text.
    # Attribution: GNOME Shell cannot attribute a test window to
    # org.example.slavikai-pwtest without an installed .desktop
    # file (it appears as "window:N"), and the service CORRECTLY
    # refuses unattributed windows (not_allowlisted) before the
    # password check — that refusal must not be weakened for a
    # test, and a .desktop file must not be installed into the
    # owner's real applications dir from a test. So the fixture
    # borrows org.gnome.TextEditor's application_id (NON_UNIQUE
    # second instance; the real editor keeps running untouched)
    # solely so the shell attributes the window and the allowlist
    # passes. The password field itself is a real Gtk.PasswordEntry;
    # the product code and the allowlist are untouched. The poll
    # below matches by the unique window title, not the app_id
    # (many real Text Editor windows exist).
    app_path = tmp_path / "pwtest.py"
    app_path.write_text(
        "import gi, sys\n"
        'gi.require_version("Gtk", "4.0")\n'
        "from gi.repository import Gio, Gtk\n"
        "class App(Gtk.Application):\n"
        "    def __init__(self):\n"
        "        # NON_UNIQUE: a second instance alongside the real\n"
        "        # editor (the D-Bus name is already owned); the\n"
        "        # window still carries application_id\n"
        "        # org.gnome.TextEditor, so GNOME Shell attributes\n"
        "        # it to Text Editor (see the comment above app_path).\n"
        "        super().__init__(\n"
        '            application_id="org.gnome.TextEditor",\n'
        "            flags=Gio.ApplicationFlags.NON_UNIQUE,\n"
        "        )\n"
        "    def do_activate(self):\n"
        '        win = Gtk.ApplicationWindow(application=self, title="slavikai-pwtest")\n'
        "        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)\n"
        "        pw = Gtk.PasswordEntry()\n"
        "        box.append(pw)\n"
        "        plain = Gtk.Entry()\n"
        '        plain.set_placeholder_text("Plain")\n'
        "        box.append(plain)\n"
        "        win.set_child(box)\n"
        "        win.set_default_size(300, 120)\n"
        "        win.present()\n"
        "sys.exit(App().run(sys.argv))\n"
    )
    config = DesktopConfig(
        backend="cul-gnome",
        binary=CUL_BINARY,
        sha256=CUL_PINNED_SHA256,
        # Only EDITOR_APP_ID: the test window is attributed as Text
        # Editor (see the fixture comment); the product allowlist
        # gains no test-only entry.
        allowlist=(EDITOR_APP_ID,),
        screenshots_dir=tmp_path / "shots",
        screenshots_root_id="work",
        allow_full_desktop_capture=True,
    )
    service = HostDesktopService(config, effect_emitter=EffectEmitter())
    err_path = tmp_path / "pwtest-stderr.log"
    err_file = err_path.open("wb")
    proc = subprocess.Popen(
        ["/usr/bin/python3", str(app_path)],
        stdout=subprocess.DEVNULL,
        stderr=err_file,
        env=os.environ.copy(),
    )
    try:
        window = None
        last_seen: list[str] = []
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            result = _call(service, "host.desktop.list_windows", {})
            last_seen = [
                f"{candidate.get('app_id')}:{candidate.get('title')}"
                for candidate in result["windows"]  # type: ignore[union-attr]
            ]
            for candidate in result["windows"]:  # type: ignore[union-attr]
                # Match by the unique window title: the test window
                # borrows org.gnome.TextEditor's application_id (see
                # the fixture comment), so its app_id is shared with
                # the owner's real editor windows and cannot
                # distinguish it. (Before the masquerade, GNOME
                # Shell reported it as "window:102" — unattributed.)
                if str(candidate.get("title")) == "slavikai-pwtest":
                    window = candidate
                    break
            if window is not None:
                break
            time.sleep(0.5)
        err_file.flush()
        assert window is not None, (
            "GTK test window did not appear; visible windows "
            f"(app_id:title): {sorted(set(last_seen))}; GTK stderr: {err_path}"
        )
        observed = _call(service, "host.desktop.observe", {"window_id": window["window_id"]})
        password = next(
            (
                node
                for node in observed["nodes"]  # type: ignore[union-attr]
                if node["role"] == "password text"
            ),
            None,
        )
        # The fixture's Gtk.PasswordEntry reports "password text" in
        # CUL's tree natively (enum PASSWORD_TEXT == 40, verified
        # live 2026-12-02); the backend enrichment is backup for
        # toolkits whose tree name does not say so.
        assert password is not None, "no password node in the test window tree"
        assert (
            _call_error(
                service,
                "host.desktop.set_text",
                {
                    "snapshot_id": observed["snapshot_id"],
                    "element_index": password["index"],
                    "text": "secret",
                },
            )
            == "password_field"
        )
        assert (
            _call_error(
                service,
                "host.desktop.click",
                {
                    "snapshot_id": observed["snapshot_id"],
                    "element_index": password["index"],
                },
            )
            == "password_field"
        )
        meta = _host_screenshot(service, window["window_id"])
        bounds = password["bounds"]
        screen_x = bounds["x"] + bounds["width"] // 2
        screen_y = bounds["y"] + bounds["height"] // 2
        image_x = round(screen_x * float(meta["scale"]))
        image_y = round(screen_y * float(meta["scale"]))
        assert (
            _call_error(
                service,
                "host.desktop.click_at",
                {
                    "window_id": window["window_id"],
                    "screenshot_id": meta["screenshot_id"],
                    "x": image_x,
                    "y": image_y,
                },
            )
            == "password_field"
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        err_file.close()


# --- owner-live A-tests (gated on SLAVIK_DESKTOP_OWNER_LIVE=1) ------------
# NOT run by this agent. The coordinator runs them with the owner at the
# screen; each test's docstring states the EXACT dialog action to announce
# in advance (standing rule 2026-12-02 ~02:25: say Share or Cancel,
# toggle ON/OFF, BEFORE the run — never ask mid-run).


def _owner_live_reason() -> str | None:
    reason = _host_prereqs()
    if reason is not None:
        return reason
    if not OWNER_LIVE:
        return "SLAVIK_DESKTOP_OWNER_LIVE != 1 (owner must be at the screen)"
    return None


def test_host_a3_portal_route_from_service(
    host_service: HostDesktopService,
) -> None:
    # A3: type_text from the service goes through the portal.
    # DIALOG: Share + toggle ON (the keyboard prompt has no screen
    # picker — press Share when the "Remote Desktop" dialog appears).
    # Types a marker into the focused editor tab; asserts
    # route == portal + the marker reads back.
    reason = _owner_live_reason()
    if reason is not None:
        pytest.skip(reason)
    marker = "a3-service-marker"
    result = _call(
        host_service,
        "host.desktop.type_text_focused",
        {"window_id": _host_editor_window(host_service)["window_id"], "text": marker},
    )
    assert result["route"] == "portal"
    assert result["verified"] is True
    assert result["ok"] is True


def test_host_a7_pill_sampled_during_control_call(
    host_service: HostDesktopService,
) -> None:
    # A7: the GNOME Shell extension pill is visible during a control
    # call (per-call indicator, §4.7 — mandatory). DIALOG: Share +
    # toggle ON on the type_text prompt. Asserts the service sampled
    # the pill (agent slavikai-desktop) at least once mid-call.
    reason = _owner_live_reason()
    if reason is not None:
        pytest.skip(reason)
    result = _call(
        host_service,
        "host.desktop.type_text_focused",
        {"window_id": _host_editor_window(host_service)["window_id"], "text": "a7-pill"},
    )
    assert result["route"] == "portal"
    assert result["indicator_observed"] is True


def test_host_a13_screenshot_bound_click_via_portal(
    host_service: HostDesktopService,
) -> None:
    # A13: screenshot-bound coordinate click via the portal (D4 flow
    # through the service). DIALOG: Share + toggle ON (pointer dialog
    # WITH the screen picker — pick the Samsung monitor). Clicks the
    # middle of the editor text area; asserts route == portal and the
    # re-observation confirms focus/caret.
    reason = _owner_live_reason()
    if reason is not None:
        pytest.skip(reason)
    window = _host_editor_window(host_service)
    observed = _host_observe_editor(host_service)
    textbox = next(
        (
            node
            for node in observed["nodes"]  # type: ignore[union-attr]
            if node["role"] == "text box"
        ),
        None,
    )
    assert textbox is not None
    meta = _host_screenshot(host_service, window["window_id"])
    bounds = textbox["bounds"]
    screen_x = bounds["x"] + bounds["width"] // 2
    screen_y = bounds["y"] + bounds["height"] // 2
    image_x = round(screen_x * float(meta["scale"]))
    image_y = round(screen_y * float(meta["scale"]))
    result = _call(
        host_service,
        "host.desktop.click_at",
        {
            "window_id": window["window_id"],
            "screenshot_id": meta["screenshot_id"],
            "x": image_x,
            "y": image_y,
        },
    )
    assert result["route"] == "portal"
    assert result["ok"] is True


def test_host_a15_allowed_keys_and_system_keys_refused(
    host_service: HostDesktopService,
) -> None:
    # A15: all 13 Q-KEYS allowlist keys go through one portal session
    # (one Share + toggle ON for the first key; the rest reuse the
    # session — no new prompt). DIALOG (first key only): Share + toggle
    # ON. Then Super / Ctrl+C are refused pre-dispatch (no dialog).
    # NOTE: Enter/Backspace/Delete mutate the editor text; the test
    # types into the focused tab on purpose (approved test).
    reason = _owner_live_reason()
    if reason is not None:
        pytest.skip(reason)
    window = _host_editor_window(host_service)
    for key in (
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
    ):
        result = _call(
            host_service,
            "host.desktop.press_key",
            {"window_id": window["window_id"], "key": key},
        )
        assert result["route"] == "portal", key
        assert result["ok"] is True, key
    for key in ("Super_L", "Control_L"):
        assert (
            _call_error(
                host_service,
                "host.desktop.press_key",
                {"window_id": window["window_id"], "key": key},
            )
            == "key_not_allowed"
        )


def test_host_a17_consent_deny_runs(host_service: HostDesktopService) -> None:
    # A17: Deny runs mirroring S3a/S3b/S3c. DIALOG (each run): screenshot
    # the dialog first, then IMMEDIATELY Cancel; toggle stays OFF
    # (default — do NOT turn it ON). Each call must end as a typed
    # Deny error and send nothing. Each Deny is its own run: a Deny
    # stops its run (Codex #213 wave 1, P1 4764730582), so the second
    # Deny cannot reuse the first run (it would fail as run_stopped).
    reason = _owner_live_reason()
    if reason is not None:
        pytest.skip(reason)
    window = _host_editor_window(host_service)
    result = _call(
        host_service,
        "host.desktop.screenshot",
        {"window_id": window["window_id"], "full_screen": True},
    )
    assert result["source"] == "xdg-desktop-portal"
    assert (
        _call_error(
            host_service,
            "host.desktop.type_text_focused",
            {"window_id": window["window_id"], "text": "a17-deny"},
            run_id="run-a17-type",
        )
        == "denied"
    )
    assert (
        _call_error(
            host_service,
            "host.desktop.press_key",
            {"window_id": window["window_id"], "key": "Escape"},
            run_id="run-a17-key",
        )
        == "denied"
    )


def test_host_a18_coordinate_mapping_live(host_service: HostDesktopService) -> None:
    # A18 (live half): screenshot pixels -> screen coordinates -> target
    # window, verified by the caret (D4: caret 10->4 at (931,515)).
    # DIALOG: Share + toggle ON (pointer dialog WITH the screen picker).
    # Clicks the middle of the editor text area; asserts route ==
    # portal and the caret moved (re-observation).
    reason = _owner_live_reason()
    if reason is not None:
        pytest.skip(reason)
    window = _host_editor_window(host_service)
    # Move the caret away from the click's target first: the click at
    # 1/4,1/4 lands below the single text line and maps to end-of-text
    # (caret 43); if the caret is already there it does not move and
    # the caret-moved assertion is vacuous. One Left puts it at 42.
    # DIALOG (keyboard, no picker): Share + toggle ON.
    _call(
        host_service,
        "host.desktop.press_key",
        {"window_id": window["window_id"], "key": "Left"},
    )
    observed = _host_observe_editor(host_service)
    textbox = next(
        (
            node
            for node in observed["nodes"]  # type: ignore[union-attr]
            if node["role"] == "text box"
        ),
        None,
    )
    assert textbox is not None
    caret_before = textbox.get("caret_offset")
    meta = _host_screenshot(host_service, window["window_id"])
    bounds = textbox["bounds"]
    screen_x = bounds["x"] + bounds["width"] // 4
    screen_y = bounds["y"] + bounds["height"] // 4
    image_x = round(screen_x * float(meta["scale"]))
    image_y = round(screen_y * float(meta["scale"]))
    # Longer token than the 30 s default: the click_at includes a human
    # portal-dialog wait (Share) AND a post-click re-observation. A
    # timeout inside the re-observation kills the CUL backend (cul_mcp
    # _call kills the tree on timeout), which breaks the test's own
    # post-click observe with "run_stopped".
    result = _call(
        host_service,
        "host.desktop.click_at",
        {
            "window_id": window["window_id"],
            "screenshot_id": meta["screenshot_id"],
            "x": image_x,
            "y": image_y,
        },
        token=_token(seconds=120.0),
    )
    assert result["route"] == "portal"
    observed_after = _host_observe_editor(host_service)
    textbox_after = next(
        (
            node
            for node in observed_after["nodes"]  # type: ignore[union-attr]
            if node["role"] == "text box"
        ),
        None,
    )
    assert textbox_after is not None
    assert textbox_after.get("caret_offset") != caret_before


def test_host_a9_stop_live_owner_only() -> None:
    # A9 (STUB — needs two-party choreography, not a single test): leave
    # a type_text portal dialog open, press NOTHING, while the
    # coordinator runs host.process.stop for the run; assert the call is
    # cancelled and nothing further is sent, and a fresh CUL process
    # serves the next run. DIALOG: leave open, press NOTHING.
    pytest.skip("A9 needs the coordinator + owner live; see the docstring")


def test_host_a14_electron_click_owner_only(
    host_service: HostDesktopService, tmp_path: Path
) -> None:
    # A14: a SUCCESSFUL coordinate click in Electron WITHOUT an
    # accessibility tree (VS Code 1.148.0 launched with
    # --disable-renderer-accessibility, native Wayland via
    # --ozone-platform=wayland, temp --user-data-dir), not only a
    # correct Deny. DIALOG: Share + toggle ON (pointer dialog WITH
    # the screen picker — pick the Samsung monitor). The click is
    # confirmed by the focus moving into the VS Code window (the click
    # lands in the target window) + route == portal; the service's
    # `verified` flag is reported, not asserted — the 2-node chrome
    # tree (application + frame) leaves has_tree True, so the service
    # confirms via the frame node only when it reports focused, and
    # the test's own focus assertion is the independent confirmation.
    # The frame is FULL-DESKTOP (DOT finding): a window-targeted
    # screenshot raises the unfocused target before the click, so the
    # post-click focus assertion could not prove the click — with a
    # full-desktop frame the focus baseline holds (asserted mid-test:
    # focus is still on the editor after the screenshot). The file
    # holds 5 numbered lines so the owner can record live WHICH line
    # the caret lands on (the click-specific observable — the service
    # cannot read the caret without a tree); the test itself cannot
    # assert the caret line.
    # The owner also confirms live (the window takes focus on screen).
    reason = _owner_live_reason()
    if reason is not None:
        pytest.skip(reason)
    code = shutil.which("code") or "/usr/bin/code"
    if not Path(code).exists():
        pytest.skip(f"VS Code binary is missing: {code}")
    user_data_dir = tmp_path / "a14-vscode-ud"
    test_file = tmp_path / "a14-vscode-test.txt"
    test_file.write_text(
        "a14-line-1\na14-line-2\na14-line-3\na14-line-4\na14-line-5\n",
        encoding="utf-8",
    )
    windows_before = _call(host_service, "host.desktop.list_windows", {})["windows"]
    assert isinstance(windows_before, list)
    before_ids: set[int] = set()
    for w in windows_before:
        if not isinstance(w, dict):
            continue
        wid = w.get("window_id")
        if isinstance(wid, int):
            before_ids.add(wid)
    with open(tmp_path / "a14-vscode.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [
                code,
                "--user-data-dir",
                str(user_data_dir),
                "--disable-renderer-accessibility",
                "--ozone-platform=wayland",
                "--new-window",
                str(test_file),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        window = None
        try:
            window = _host_vscode_window(
                host_service, before_ids, proc, user_data_dir=user_data_dir
            )
            window_id = window["window_id"]
            assert isinstance(window_id, int)
            client_type = window["client_type"]
            assert isinstance(client_type, str)
            # Native Wayland Electron (gate 1): the portal route is only
            # guaranteed for wayland windows. If the flag did not take
            # effect, the test fails (a real setup failure, not a skip).
            assert client_type == "wayland", (
                f"VS Code window is client_type={client_type!r}, "
                "expected 'wayland' (--ozone-platform=wayland did not take effect)"
            )
            # No accessibility tree: no text box, no editable element, no
            # caret anywhere (E2: 2 chrome nodes). has_tree is NOT
            # asserted — the root 'application' node is not in
            # CHROME_ROLES, so the service reports has_tree True for the
            # chrome-only tree.
            observed = _call(host_service, "host.desktop.observe", {"window_id": window_id})
            nodes = observed["nodes"]
            assert isinstance(nodes, list)
            assert not any(
                isinstance(node, dict) and node.get("role") == "text box" for node in nodes
            ), "VS Code has a text box node (accessibility is on?)"
            assert not any(
                isinstance(node, dict) and "editable" in (node.get("states") or [])
                for node in nodes
            ), "VS Code has an editable node (accessibility is on?)"
            assert not any(
                isinstance(node, dict) and node.get("caret_offset") is not None for node in nodes
            ), "VS Code has a caret node (accessibility is on?)"
            # Move focus away first (A2's activate_window, no dialog), so
            # the post-click focus assertion is non-vacuous.
            editor_window = _host_editor_window(host_service)
            editor_id = editor_window["window_id"]
            assert isinstance(editor_id, int)
            _call(
                host_service,
                "host.desktop.activate_window",
                {"window_id": editor_id},
            )
            focused_before = _call(host_service, "host.desktop.focused_window", {})["window"]
            assert isinstance(focused_before, dict), "no focused window before the click"
            assert focused_before["window_id"] == editor_id, (
                "editor did not take focus before the click"
            )
            # Fresh FULL-DESKTOP screenshot + fresh bounds, then click
            # the window centre. Full-desktop names no target window, so
            # it raises nothing — focus must still be on the editor
            # afterwards, or the post-click focus assertion is vacuous
            # (DOT finding on A14).
            meta = _host_full_desktop_screenshot(host_service)
            focused_mid = _call(host_service, "host.desktop.focused_window", {})["window"]
            assert isinstance(focused_mid, dict), "no focused window after the screenshot"
            assert focused_mid["window_id"] == editor_id, (
                "the screenshot moved focus off the editor — "
                "the post-click focus assertion would prove nothing"
            )
            fresh = _host_window_by_id(host_service, window_id)
            bounds = fresh["bounds"]
            assert isinstance(bounds, dict), "VS Code window has no bounds"
            screen_x = bounds["x"] + bounds["width"] // 2
            screen_y = bounds["y"] + bounds["height"] // 2
            scale = meta["scale"]
            assert isinstance(scale, (int, float))
            image_x = round(screen_x * scale)
            image_y = round(screen_y * scale)
            # Longer token than the 30 s default: the click_at includes a
            # human portal-dialog wait (Share) AND a post-click
            # re-observation (A18's token note).
            result = _call(
                host_service,
                "host.desktop.click_at",
                {
                    "window_id": window_id,
                    "screenshot_id": meta["screenshot_id"],
                    "x": image_x,
                    "y": image_y,
                },
                token=_token(120.0),
            )
            assert result["route"] == "portal"
            assert result["ok"] is True
            # The click landed in the target window: focus moved into it.
            focused_after = _call(host_service, "host.desktop.focused_window", {})["window"]
            assert isinstance(focused_after, dict), "no focused window after the click"
            assert focused_after["window_id"] == window_id, (
                f"focus did not move into VS Code after the click: {focused_after['window_id']}"
            )
        finally:
            _close_vscode_window(host_service, window, proc, user_data_dir=user_data_dir)
            shutil.rmtree(user_data_dir, ignore_errors=True)


# --- Codex #213 fix-pass wave 5 (2026-12-03) --------------------------------


def test_focused_window_is_bounded_by_frame(service: HostDesktopService, fake: FakeBackend) -> None:
    # Codex #213 wave 5, P2 4780801533: focused_window returned the window
    # verbatim, so one very long title overflowed the 64 KiB bridge frame
    # (backstop -> internal_error). The single-window answer is bounded
    # like list_windows.
    fake.windows = [
        _window(
            window_id=1,
            app_id="à" * 20000,
            title="é" * 20000,
            wm_class="ü" * 20000,
            focused=True,
        )
    ]
    result = _call(service, "host.desktop.focused_window", {})
    window = result["window"]
    assert isinstance(window, dict)
    assert len(str(window["title"])) <= 128
    assert len(str(window["app_id"])) <= 64
    assert len(str(window["wm_class"])) <= 64
    from host_bridge.effect import EffectEmitter

    assert EffectEmitter.frame_fits(result, "test-1")


def test_observe_window_is_bounded_by_frame(service: HostDesktopService, fake: FakeBackend) -> None:
    # Codex #213 wave 5, P2 4780801533: observe's window record had the
    # same unbounded-title hole as focused_window.
    # The window must be findable by observe (app_id is the lookup key),
    # so only the title / wm_class are over-long here; the app_id bound
    # is covered by the focused_window test above.
    fake.windows = [
        _window(
            window_id=1,
            app_id=EDITOR_APP_ID,
            title="é" * 20000,
            wm_class="ü" * 20000,
            focused=True,
        )
    ]
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    window = result["window"]
    assert isinstance(window, dict)
    assert len(str(window["title"])) <= 128
    assert len(str(window["app_id"])) <= 64
    assert len(str(window["wm_class"])) <= 64
    from host_bridge.effect import EffectEmitter

    assert EffectEmitter.frame_fits(result, "test-1")


def test_backend_spawn_does_not_publish_after_shutdown(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Codex #213 wave 5, P1 4780801540: a spawn in Phase 2 during shutdown
    # published after it, handing a live backend to a caller after the
    # service was closed. The closed flag refuses the publish (and the
    # finally stops the spawned backend).
    # DOT [FINDING] 2026-12-03 16:51 (P2): shutdown() now WAITS for the
    # reserved spawn to settle, so it must run in a thread here — a
    # direct call would stall until the spawn is released (48 s bound).
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    started = threading.Event()
    release = threading.Event()
    _blocking_spawn(monkeypatch, started=started, release=release)
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["backend"] = service._backend_for("owner", "run-9", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert started.wait(timeout=10.0)
    shutdown_thread, shutdown_done = _shutdown_in_thread(service)
    time.sleep(0.5)
    try:
        assert not shutdown_done.is_set(), "shutdown() returned while a spawn was still in flight"
    finally:
        release.set()
    assert shutdown_done.wait(timeout=10.0)
    shutdown_thread.join(timeout=10.0)
    assert not shutdown_thread.is_alive()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    error = outcome.get("error")
    assert isinstance(error, DesktopError)
    assert error.code == "desktop_unavailable"
    # The spawned backend was stopped, never published.
    assert fake.stopped is True
    assert fake.spawn_count == 1
    # A later fetch is refused too (Phase 1 closed check).
    with pytest.raises(DesktopError) as excinfo:
        service._backend_for("owner", "run-10", for_control=True)
    assert excinfo.value.code == "desktop_unavailable"


def test_doctor_probe_is_bounded_by_token(config: DesktopConfig, wayland: None) -> None:
    # Codex #213 wave 5, P1 4780801546: the probe ran with token=None, so
    # a hung doctor could block for the 300 s tool default. The probe's
    # doctor() call gets a bounded token.
    captured: dict[str, object] = {}

    class TokenCapturingBackend(FakeBackend):
        def doctor(self, *, token: CancelToken | None = None) -> dict[str, object]:
            captured["token"] = token
            return super().doctor(token=token)

    backend = TokenCapturingBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    assert service.probe() is True
    token = captured.get("token")
    assert isinstance(token, CancelToken)
    assert token.remaining_s != float("inf")
    assert token.remaining_s <= DOCTOR_PROBE_TIMEOUT_S


def test_doctor_probe_counts_against_live_backend_cap(config: DesktopConfig, wayland: None) -> None:
    # Codex #213 wave 5, P1 4780801546: transient doctor backends ran
    # outside _backend_for, so they never counted against
    # MAX_LIVE_BACKENDS. A probe at a full cap spawns nothing.
    created: list[FakeBackend] = []

    def factory() -> FakeBackend:
        backend = FakeBackend()
        created.append(backend)
        return backend

    service = HostDesktopService(config, backend_factory=factory, effect_emitter=EffectEmitter())
    for i in range(MAX_LIVE_BACKENDS):
        service._backend_for("owner", f"run-{i}", for_control=False)
    assert len(created) == MAX_LIVE_BACKENDS
    before = len(created)
    available, doctor = service._doctor_cached(force=True)
    assert len(created) == before
    assert available is False
    assert "too_many_backends" in str(doctor.get("error", ""))


def test_shutdown_deletes_registered_screenshots(
    service: HostDesktopService, config: DesktopConfig
) -> None:
    # Codex #213 wave 5, P2 4780801560: shutdown() left the registered
    # screenshot files on disk; restarts accumulated sensitive frames.
    result = _call(service, "host.desktop.screenshot", {"window_id": 1})
    meta = result["screenshot"]
    assert isinstance(meta, dict)
    path = config.screenshots_dir / str(meta["path"])
    assert path.exists()
    service.shutdown()
    assert not path.exists()
    assert service._screenshots == {}


def test_startup_gc_keeps_unregistered_files_without_trusted_record(
    config: DesktopConfig,
) -> None:
    # Codex #213 wave 5, P2 4780801560: a crashed daemon never runs
    # shutdown, so its screenshots survive.
    # DOT [FINDING] 2026-12-03 17:49 (P1, same P1 as 17:22): the GC
    # no longer deletes previous-run files — the 17:22 identity
    # conjunction (uuid name, mode 0600, valid JPEG magic, same
    # device, stale) only describes a file, it does not prove
    # SlavikAI created it, and no trusted creation record exists for
    # unregistered files. Both files here are planted exactly as
    # _store_screenshot writes them — the stale one included — and
    # both must survive; only registered files are cleaned, at TTL
    # eviction and shutdown.
    subdir = config.screenshots_dir / "desktop-screenshots"
    subdir.mkdir(parents=True, exist_ok=True)
    stale = _plant_service_screenshot(subdir, suffix=".jpg", stale=True)
    fresh = _plant_service_screenshot(subdir, suffix=".jpg", stale=False)
    HostDesktopService(
        config, backend_factory=lambda: FakeBackend(), effect_emitter=EffectEmitter()
    )
    assert stale.exists(), "stale unregistered file must not be deleted"
    assert fresh.exists()


def test_activate_window_unobserved_pill_is_unverified(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 5, P1 4780801570: activate_window bypassed the
    # sampler (only _check_indicator). A pill that never shows this op
    # leaves the call unverified.
    fake.indicator_state = {
        "visible": False,
        "agent": "slavikai-desktop",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    fake.announce_broken = True
    # §9.3 announce gate: unobserved pill refuses before dispatch.
    assert (
        _call_error(service, "host.desktop.activate_window", {"window_id": 1})
        == "indicator_unavailable"
    )
    assert not any(entry[0] == "activate_window" for entry in fake.calls)


def test_activate_window_observed_pill_is_verified(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # The pill shows the activate_window op during the call. No
    # explicit pin: the pre-call pill is hidden (no event yet), so the
    # call proceeds; the action emits the pill, which the sampler sees.
    result = _call(service, "host.desktop.activate_window", {"window_id": 1})
    assert result["verified"] is True
    assert result["indicator_observed"] is True


def test_click_unobserved_pill_is_unverified(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 5, P1 4780801570: semantic click bypassed the
    # sampler. A pill that never shows this op leaves the call
    # unverified even when re-observation confirms the click.
    fake.indicator_state = {
        "visible": False,
        "agent": "slavikai-desktop",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    fake.announce_broken = True
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "indicator_unavailable"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_set_text_unobserved_pill_is_unverified(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 5, P1 4780801570: set_text bypassed the sampler.
    # A pill that never shows this op leaves the call unverified even
    # when re-observation confirms the new text.
    fake.indicator_state = {
        "visible": False,
        "agent": "slavikai-desktop",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    fake.announce_broken = True
    fake.action_verified = True
    # DOT [FINDING] 2026-12-03 19:51 (P1): the post-action tree must
    # carry refs — _text_matches is ref-only now, so a ref-less
    # post-tree can never confirm. CUL always provides refs; the
    # fixture models that.
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="new text",
            caret_offset=8,
            object_ref=":1.1/org/test/text-5",
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            object_ref=":1.1/org/test/menubar-7",
        ),
    ]
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.set_text",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
        )
        == "indicator_unavailable"
    )
    assert not any(entry[0] == "set_value" for entry in fake.calls)


def test_click_at_refuses_frame_with_single_measurement_bounds(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT residual PD-005 (Codex #213 wave 5): a frame whose geometry was
    # measured only ONCE (here the post-capture read failed) is viewable
    # but must not be clicked — its pixels and its bounds may come from
    # different window positions.
    orig_list_windows = FakeBackend.list_windows
    calls = {"n": 0}

    def flaky_list_windows(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> list[WindowInfo]:
        calls["n"] += 1
        if calls["n"] == 2:
            # Only the post-capture read fails: later reads (e.g. the
            # click_at _pre_dispatch window resolve) must succeed.
            raise RuntimeError("list_windows failed")
        return orig_list_windows(self, token=token)

    monkeypatch.setattr(FakeBackend, "list_windows", flaky_list_windows)
    meta = _screenshot(scoped_service, full_screen=True)
    assert meta["screenshot_id"]
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 200,
                "y": 200,
            },
        )
        == "stale_screenshot"
    )


def test_click_at_refuses_frame_with_post_only_bounds(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT residual PD-005 (Codex #213 wave 5): the same single-measurement
    # refusal when only the POST-capture read survived (the pre-capture
    # read failed).
    orig_list_windows = FakeBackend.list_windows
    calls = {"n": 0}

    def flaky_list_windows(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> list[WindowInfo]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("list_windows failed")
        return orig_list_windows(self, token=token)

    monkeypatch.setattr(FakeBackend, "list_windows", flaky_list_windows)
    meta = _screenshot(scoped_service, full_screen=True)
    assert meta["screenshot_id"]
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 200,
                "y": 200,
            },
        )
        == "stale_screenshot"
    )


# --- Codex #213 wave 6 fix-pass ------------------------------------------


def test_observe_available_without_wayland_session(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 6, P2 4781425017: the doctor/read probe spawned
    # through desktop_subprocess_env, which refuses any
    # XDG_SESSION_TYPE != "wayland", so is_observe_available() was
    # False from SSH even though its contract claims a daemon run from
    # SSH can still observe. Verified live 2026-12-03 (probe /tmp/
    # probe_f2.py, as user ki, XDG_SESSION_TYPE unset, then also
    # without WAYLAND_DISPLAY): the pinned CUL server spawns, the
    # doctor reports all six readiness flags True with no blockers,
    # list_windows returns the session's windows, and get_app_state
    # returns the AT-SPI tree — AT-SPI reads need only the session
    # bus. The read spawn path is separate; the control gate does not
    # move (see test_control_still_refused_without_wayland_session).
    fake.enforce_wayland_gate = True
    monkeypatch.setenv("XDG_SESSION_TYPE", "tty")
    assert service.is_observe_available() is True
    assert service.is_available() is False
    health = service.health()
    assert health["observe_available"] is True
    assert health["available"] is False
    # The probe itself used the read spawn path.
    assert fake.spawn_read_flags and all(fake.spawn_read_flags)
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert result["has_tree"] is True


def test_control_still_refused_without_wayland_session(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 6, P2 4781425017: the Wayland refusal for
    # control/input NEVER moves — only the read spawn path is separate.
    # A control call from a non-Wayland session is refused with
    # desktop_unavailable before any dispatch, even though the
    # pre-dispatch read now succeeds.
    fake.enforce_wayland_gate = True
    monkeypatch.setenv("XDG_SESSION_TYPE", "tty")
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
        )
        == "desktop_unavailable"
    )
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_read_spawn_env_allows_non_wayland_session(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 6, P2 4781425017: the read env builder carries
    # the same allowlist inheritance + pins + forbidden removals as
    # the control builder, minus only the Wayland refusal.
    from host_bridge.desktop import desktop_subprocess_env_for_read

    monkeypatch.setenv("XDG_SESSION_TYPE", "tty")
    env = desktop_subprocess_env_for_read(config)
    assert env["COMPUTER_USE_LINUX_FORCE_PORTAL_KEYBOARD"] == "1"
    assert env["COMPUTER_USE_LINUX_FORCE_PORTAL_POINTER"] == "1"
    assert env["CU_DISABLE_ABS_POINTER"] == "1"
    assert "COMPUTER_USE_LINUX_FORCE_XDOTOOL_KEYBOARD" not in env
    with pytest.raises(DesktopError) as excinfo:
        desktop_subprocess_env(config)
    assert excinfo.value.code == "desktop_unavailable"


def test_doctor_probe_uses_read_spawn(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 6, P2 4781425017: the doctor probe is a read — it
    # spawns through the read path, so a healthy doctor is visible
    # from a non-Wayland session instead of caching a spawn error.
    fake.enforce_wayland_gate = True
    monkeypatch.setenv("XDG_SESSION_TYPE", "tty")
    assert service.is_observe_available() is True
    assert fake.spawn_read_flags == [True]


def test_health_returns_only_calling_principal_observations(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Codex #213 wave 6, P1 4781425024: health() returned the whole
    # _unverified_observations list to any principal, so one principal
    # could read another run's metadata (principal_id + run_id +
    # app_id + window_id). Records are per-principal now. There is NO
    # all-records view: principal_id is self-declared attribution
    # (ADR-0013 §4 — the bridge never authorizes from request JSON),
    # so no principal can claim another's records by naming "owner";
    # the coordinator reads health() under the same principal_id it
    # attributes its runs to. Health without a principal shows none.
    outcome: dict[str, object] = {}

    def run(principal_id: str, run_id: str) -> None:
        try:
            outcome["result"] = _call(
                scoped_service,
                "host.desktop.click_at",
                {
                    "window_id": 1,
                    "screenshot_id": meta["screenshot_id"],
                    "x": 10,
                    "y": 10,
                },
                token=_token(seconds=2.0),
                principal_id=principal_id,
                run_id=run_id,
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    meta = _screenshot(scoped_service, full_screen=True)
    for principal_id, run_id in (("owner", "run-1"), ("member", "run-2")):
        fake.block_on = threading.Event()
        outcome.clear()
        thread = threading.Thread(target=run, args=(principal_id, run_id), daemon=True)
        thread.start()
        thread.join(timeout=15.0)
        assert not thread.is_alive()
        assert isinstance(outcome.get("error"), RequestTimeoutError)

    owner_obs = scoped_service.health(principal_id="owner")["unverified_observations"]
    member_obs = scoped_service.health(principal_id="member")["unverified_observations"]
    anon_obs = scoped_service.health()["unverified_observations"]
    assert len(owner_obs) == 1  # type: ignore[arg-type]
    assert owner_obs[0]["principal_id"] == "owner"  # type: ignore[index]
    assert owner_obs[0]["run_id"] == "run-1"  # type: ignore[index]
    assert len(member_obs) == 1  # type: ignore[arg-type]
    assert member_obs[0]["principal_id"] == "member"  # type: ignore[index]
    assert member_obs[0]["run_id"] == "run-2"  # type: ignore[index]
    assert anon_obs == []


def test_type_text_focused_refuses_truncated_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 6, P1 4781425030: pre_state["truncated"] was set
    # exactly on incomplete trees but never checked before dispatch —
    # a focused password node in the dropped tail was invisible and
    # input went to real OS focus. A truncated tree is refused before
    # dispatch now (typed error, no dispatch).
    fake.tree_truncated = True
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
        )
        == "truncated_tree"
    )
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_press_key_refuses_truncated_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Codex #213 wave 6, P1 4781425030: same class as
    # type_text_focused — press_key dispatches on the unique focused
    # node of the same possibly-truncated tree.
    fake.tree_truncated = True
    assert (
        _call_error(
            service,
            "host.desktop.press_key",
            {"window_id": 1, "key": "Enter"},
        )
        == "truncated_tree"
    )
    assert not any(entry[0] == "press_key" for entry in fake.calls)


def test_click_at_refuses_truncated_tree(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 6, P1 4781425030 (sweep): click_at's point-check
    # reads the same possibly-truncated tree — a password node in the
    # dropped tail is invisible to _node_at_point, so the class is
    # closed in all three places, not just focused input.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.tree_truncated = True
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 100,
                "y": 100,
            },
        )
        == "truncated_tree"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_visual_only_without_pd002_scope_refused(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # E03-T10 slice C2 (PD-002): with NO tree the password status of
    # the point is unverifiable — the visual-only click no longer
    # proceeds silently (the old F1/PD-002 boundary). By default it
    # is refused with a typed error before any dispatch; the backend
    # sees no click_at call. The allow_unverified_password_status
    # parameter is a caller assertion, not a scoped authorization —
    # no trusted grant seam exists and no production caller sets it.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    fake.tree_truncated = True
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
        )
        == "password_status_unverified"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_visual_only_scope_param_must_be_bool(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # The caller assertion is a strict boolean: a non-bool value is
    # rejected as invalid params, never coerced.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 100,
                "y": 100,
                "allow_unverified_password_status": "yes",
            },
        )
        == "invalid_params"
    )


def test_click_at_visual_only_assertion_does_not_bypass_overlap(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Negative control for the exact exclusion scope of
    # allow_unverified_password_status: the caller assertion bypasses
    # ONLY the password-status refusal. An overlapping window covering
    # the point still refuses the click before dispatch.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    # Screenshot (100,100) at scale 0.5 maps to screen (200,200); the
    # added window covers that point on the same workspace.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 100, "y": 100, "width": 500, "height": 400},
            focused=False,
            pid=2345,
        ),
    ]
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 100,
                "y": 100,
                "allow_unverified_password_status": True,
            },
        )
        == "overlapping_window"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_visual_only_assertion_does_not_bypass_elevation(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Negative control: the caller assertion does not bypass the
    # elevation hard deny in _pre_dispatch (PD-002 keeps known
    # password/elevation targets hard-deny).
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    fake.windows = [_window(app_id="org.gnome.Shell")]
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 100,
                "y": 100,
                "allow_unverified_password_status": True,
            },
        )
        == "elevation_denied"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_visual_only_assertion_does_not_bypass_geometry(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Negative control: the caller assertion does not bypass the
    # target/geometry binding — a window that moved after the
    # screenshot still refuses the click as stale.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    fake.windows = [_window(bounds={"x": 10, "y": 0, "width": 2560, "height": 1440})]
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 100,
                "y": 100,
                "allow_unverified_password_status": True,
            },
        )
        == "stale_screenshot"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_assertion_ignored_with_tree_password_hard_deny(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Negative control: with a tree the password check runs on the
    # point node and the caller assertion is ignored — a known
    # password field stays hard-deny even with the flag set.
    fake.tree_nodes = _tree_nodes(password_focused=True)
    meta = _screenshot(scoped_service, full_screen=True)
    # The password node covers (100..500, 100..140) screen; screenshot
    # (150,60) at scale 0.5 maps to screen (300,120) — inside it.
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 150,
                "y": 60,
                "allow_unverified_password_status": True,
            },
        )
        == "password_field"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_visual_only_post_click_store_failure_stays_unverified(
    scoped_service: HostDesktopService,
    fake: FakeBackend,
    wayland: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # DOT [OBLIGATION] 2026-12-04 21:12, point 2 (wave 18 P2 4804371028):
    # _store_screenshot is shared by screenshot/observe/post-click. A
    # save error AFTER a sent click must NOT turn it into no_effect:
    # the frame is not published, the click outcome stays UNCONFIRMED.
    # The post-click store is best-effort evidence (wave 4, P2
    # 4780436813 did the same for the capture): the answer stays
    # unverified with no post screenshot, and the click stays
    # dispatched. The store is provably attempted (ENOSPC seen after
    # the click), not skipped — the test fails if the store is never
    # reached.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    fake.tree_truncated = True
    meta = _screenshot(scoped_service, full_screen=True)
    real_open = os.open
    attempted: list[str] = []

    def failing_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        # Fail only after the click was dispatched: the initial
        # screenshot above must succeed; the post-click store must see
        # ENOSPC.
        if any(entry[0] == "click_at" for entry in fake.calls):
            attempted.append(str(path))
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", failing_open)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 100,
            "y": 100,
            "allow_unverified_password_status": True,
        },
    )
    assert attempted  # the post-click store was attempted and saw ENOSPC
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert result["post_screenshot"] is None
    assert "effect" not in result
    assert any(entry[0] == "click_at" for entry in fake.calls)  # the click WAS sent


def test_observe_screenshot_is_viewable_but_not_clickable(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT residual PD-005 (Codex #213 wave 6): _read_app_state marked
    # the observe snapshot's bounds two-sided from a SINGLE
    # get_app_state RPC, but in pinned CUL the window is determined
    # before a separate frame capture — one RPC does not confirm the
    # bounds relate to the frame's pixels. The frame stays viewable;
    # only the click is blocked (take a dedicated screenshot for
    # clicking — it reads bounds on both sides of the capture).
    observed = _call(
        service,
        "host.desktop.observe",
        {"app_id": EDITOR_APP_ID, "include_screenshot": True},
    )
    screenshot = observed["screenshot"]
    assert isinstance(screenshot, dict)
    assert screenshot["screenshot_id"]
    assert (
        _call_error(
            service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": screenshot["screenshot_id"],
                "x": 100,
                "y": 100,
            },
        )
        == "stale_screenshot"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_observe_screenshot_refuses_static_overlap(
    service: HostDesktopService, fake: FakeBackend, tmp_path: Path
) -> None:
    # Codex #213 wave 16, P1 4801378240: the observe frame is a windowed
    # portal crop like screenshot() — a STATIC overlap leaves foreign
    # pixels in it, and the view-only/unclickable property does not
    # prevent the disclosure (the file exists, its path is returned).
    # The frame is stored only when the shared criterion in
    # _windowed_frame_refusal confirms it on both sides.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 200, "y": 200, "width": 500, "height": 400},
            focused=False,
            pid=2345,
        ),
    ]
    observed = _call(
        service,
        "host.desktop.observe",
        {"window_id": 1, "include_screenshot": True},
    )
    # Only the frame is withheld: the tree still returns, but the
    # answer carries no screenshot path and no file is created.
    assert observed["screenshot"] is None
    assert observed["snapshot_id"]
    assert observed["nodes"]
    shots_dir = tmp_path / "shots"
    assert not shots_dir.exists() or not list(shots_dir.iterdir())
    # The two-sided read happened: list_windows on both sides of the
    # get_app_state RPC, so the refusal could be evaluated at all.
    assert [entry[0] for entry in fake.calls].count("list_windows") == 2
    assert any(entry[0] == "get_app_state" for entry in fake.calls)


def test_observe_screenshot_refusal_is_load_bearing(
    service: HostDesktopService,
    fake: FakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Negative control for test_observe_screenshot_refuses_static_overlap
    # (E03-T10 slice O): the refusal test must pass BECAUSE of the shared
    # two-sided criterion in _windowed_frame_refusal, not for an incidental
    # reason. With the refusal disabled the same overlapping fixture
    # publishes the frame — so the refusal test would fail if the
    # mechanism were removed.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 200, "y": 200, "width": 500, "height": 400},
            focused=False,
            pid=2345,
        ),
    ]
    monkeypatch.setattr("host_bridge.desktop._windowed_frame_refusal", lambda *args, **kwargs: None)
    observed = _call(
        service,
        "host.desktop.observe",
        {"window_id": 1, "include_screenshot": True},
    )
    assert observed["screenshot"] is not None
    assert observed["screenshot"]["screenshot_id"]
    # Pin the actual artifact, not just "some entry appeared" (Gemini
    # review on PR #314): the published frame must be the .jpg under
    # desktop-screenshots/ named by the returned meta, with its bytes
    # on disk.
    shot_path = tmp_path / "shots" / str(observed["screenshot"]["path"])
    assert str(observed["screenshot"]["path"]).startswith("desktop-screenshots/")
    assert shot_path.suffix == ".jpg"
    assert shot_path.is_file() and shot_path.read_bytes() == b"fake-jpeg"


def test_observe_emits_no_control_effect(service: HostDesktopService, fake: FakeBackend) -> None:
    # Slice O invariant: observe is a read-only surface — it must never
    # dispatch a control operation on the backend (and it records no
    # effect: BridgeEffectRecorder publishes effects for control kinds
    # only, audit section 4.5).
    _call(
        service,
        "host.desktop.observe",
        {"window_id": 1, "include_screenshot": True},
    )
    # Pin the read side first (Gemini review on PR #314): without this
    # the assertion below is vacuous — a call that never reached the
    # backend would also emit no control calls. Same pattern as
    # test_observe_screenshot_refuses_static_overlap.
    assert any(entry[0] == "get_app_state" for entry in fake.calls)
    control_calls = {
        "activate_window",
        "click_at",
        "click_element",
        "press_key",
        "set_value",
        "type_text_focused",
    }
    assert not any(entry[0] in control_calls for entry in fake.calls)


def test_observe_screenshot_publishes_disjoint_windows(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, negative: windows that do not intersect are not an
    # overlap — the frame publishes.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 3000, "y": 0, "width": 800, "height": 600},
            focused=False,
            pid=2345,
        ),
    ]
    observed = _call(
        service,
        "host.desktop.observe",
        {"window_id": 1, "include_screenshot": True},
    )
    assert observed["screenshot"]["screenshot_id"]


def test_observe_screenshot_publishes_hidden_overlap(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # A hidden window cannot cover the target's pixels — it is excluded
    # from the overlap check.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 200, "y": 200, "width": 500, "height": 400},
            focused=False,
            hidden=True,
            pid=2345,
        ),
    ]
    observed = _call(
        service,
        "host.desktop.observe",
        {"window_id": 1, "include_screenshot": True},
    )
    assert observed["screenshot"]["screenshot_id"]


def test_observe_screenshot_refuses_when_no_target_window(
    service: HostDesktopService, fake: FakeBackend, tmp_path: Path
) -> None:
    # Same finding, fail-closed: a frame with no known target cannot be
    # bound to a window — an untargeted frame is a full-portal capture
    # (wave 15, P1 4799999715), not a windowed one. Only the frame is
    # withheld; the tree still returns.
    fake.windows = []
    observed = _call(
        service,
        "host.desktop.observe",
        {"app_id": EDITOR_APP_ID, "include_screenshot": True},
    )
    assert observed["screenshot"] is None
    assert observed["snapshot_id"]
    assert observed["nodes"]
    shots_dir = tmp_path / "shots"
    assert not shots_dir.exists() or not list(shots_dir.iterdir())


def test_observe_without_screenshot_reads_no_window_list(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # The two-sided read exists only for an explicit screenshot
    # request: a plain observe (and _pre_dispatch/_reobserve, which
    # call _read_app_state without include_screenshot) must not gain
    # extra RPCs.
    observed = _call(service, "host.desktop.observe", {"window_id": 1})
    assert observed["snapshot_id"]
    assert "list_windows" not in [entry[0] for entry in fake.calls]


def test_indicator_stale_same_op_pill_refused_before_dispatch(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # DEC-T11-F6-001 variant A: an old pill of the same agent and
    # operation is NOT proof of a fresh pill for THIS call. The
    # extension state carries no event id or timestamp (only agent +
    # tool — extension.js state()), so a visible pill naming our agent
    # and this op may be the previous call's. When it never hides
    # within the quiesce bound, the call is refused before dispatch.
    monkeypatch.setattr("host_bridge.desktop.INDICATOR_QUIESCE_TIMEOUT_S", 0.5)
    monkeypatch.setattr("host_bridge.desktop.INDICATOR_QUIESCE_POLL_S", 0.05)
    fake.indicator_state = {
        "visible": True,
        "agent": "slavikai-desktop",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "indicator_unavailable"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_indicator_stale_same_op_pill_hides_then_proceeds(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # DEC-T11-F6-001 variant A: the same stale pill, but it hides
    # before the quiesce bound — the call proceeds, and only AFTER the
    # hide (no dispatch on the stale pill). The 0.25 s check proves the
    # call waited instead of dispatching immediately.
    monkeypatch.setattr("host_bridge.desktop.INDICATOR_QUIESCE_TIMEOUT_S", 5.0)
    monkeypatch.setattr("host_bridge.desktop.INDICATOR_QUIESCE_POLL_S", 0.05)
    fake.indicator_state = {
        "visible": True,
        "agent": "slavikai-desktop",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["result"] = _call(
                service,
                "host.desktop.click",
                {"snapshot_id": observed["snapshot_id"], "element_index": 5},
                token=_token(seconds=3.0),
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.25)
    assert not any(entry[0] == "click_element" for entry in fake.calls)
    fake.indicator_state = {
        "visible": False,
        "agent": "slavikai-desktop",
        "tool": "click",
        "text": "x",
        "point": None,
        "pointer": False,
    }
    thread.join(timeout=15.0)
    assert not thread.is_alive()
    assert "error" not in outcome
    assert any(entry[0] == "click_element" for entry in fake.calls)


# --- Codex #213 wave 9 ---------------------------------------------------


def _state_with_nodes(nodes: list[TreeNode], *, truncated: bool) -> dict[str, object]:
    return {"nodes": nodes, "truncated": truncated}


def test_click_unverified_when_target_absent() -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1): absence NEVER confirms —
    # not on a complete tree either. The wave-9 rule (Codex #213 wave 9,
    # P1 4784432253: absence confirms only in a COMPLETE tree) is
    # withdrawn: truncated describes collected nodes only, and a read
    # error can silently drop a whole branch from the CUL walk
    # (atspi_tree.rs:441-501), so the target may sit in a dropped
    # branch instead of being consumed — on a truncated tree AND on a
    # complete one.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [node for node in _tree_nodes() if node.index != 5]
    assert (
        HostDesktopService._click_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )
    assert (
        HostDesktopService._click_confirmed(
            _state_with_nodes(nodes, truncated=True),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )


def test_click_confirmed_when_target_present_and_changed_on_truncated_tree() -> None:
    # Codex #213 wave 9, P1 4784432253: the guard is on the ABSENCE
    # branch only — a target that IS present in the truncated list
    # still has a comparable signature, so its change still confirms.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    changed = [
        replace(node, states=("editable",)) if node.index == 5 else node for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._click_confirmed(
            _state_with_nodes(changed, truncated=True),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is True
    )
    unchanged = _state_with_nodes(_tree_nodes(), truncated=True)
    assert (
        HostDesktopService._click_confirmed(unchanged, ":1.1/org/test/text-5", pre_signature)
        is False
    )


def test_key_unverified_when_focused_node_absent() -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1, press_key): same as the
    # click case — the focused element being gone never confirms the
    # key, on a complete tree or a truncated one (the wave-9 rule is
    # withdrawn; see test_click_unverified_when_target_absent).
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [node for node in _tree_nodes() if node.index != 5]
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(nodes, truncated=True),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )


def test_click_unverified_when_target_ref_unknown() -> None:
    # DOT [FINDING] 2026-12-03 19:51 (P1 follow-up): unknown identity
    # is not proven disappearance. With no identity anchor the index
    # can certify neither presence (a changed signature at the index
    # may belong to another node) nor absence (the target may have
    # been re-indexed, not consumed).
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    # (i) the target is absent from the post tree entirely: the old
    # code read the missing target as disappearance and confirmed on
    # a complete tree.
    nodes = [node for node in _tree_nodes() if node.index != 5]
    assert (
        HostDesktopService._click_confirmed(
            _state_with_nodes(nodes, truncated=False),
            None,
            pre_signature,
        )
        is False
    )
    # (ii) the node at the index is ref-less with a changed signature:
    # the old code returned it as the target and confirmed from a
    # possibly-different node's change.
    changed = [
        replace(node, states=("editable",), object_ref=None) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._click_confirmed(
            _state_with_nodes(changed, truncated=False),
            None,
            pre_signature,
        )
        is False
    )


def test_key_unverified_when_focused_ref_unknown() -> None:
    # DOT [FINDING] 2026-12-03 19:51 (P1 follow-up): same unknown
    # identity rule for press_key — no anchor, no confirmation and
    # no proven disappearance.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [node for node in _tree_nodes() if node.index != 5]
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(nodes, truncated=False),
            None,
            pre_signature,
        )
        is False
    )
    changed = [
        replace(node, states=("editable",), object_ref=None) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(changed, truncated=False),
            None,
            pre_signature,
        )
        is False
    )


def test_click_unverified_when_target_gone_despite_ref_less_node_at_index() -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1): case (a) of the 19:51
    # follow-up, re-decided — the target ref is known and NO node in
    # the complete post tree carries it, but that no longer confirms:
    # the target may sit in a branch the CUL walk silently dropped
    # (atspi_tree.rs:441-501), not be consumed. (The 20:21 note still
    # stands: a ref-less node cannot occur from pinned CUL v0.7.62 —
    # every node it returns carries a non-empty object_ref — but that
    # guarantee covers issued nodes only, not walk completeness, so it
    # cannot rescue disappearance here.)
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [
        replace(node, states=("editable",), object_ref=None) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._click_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )


def test_click_unverified_when_different_ref_at_index() -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1): the wave-7 rule's
    # confirmation outcome is WITHDRAWN. A node at the index whose ref
    # names a DIFFERENT element proves the node at the index is not
    # the target — but not that the target is gone: it may sit in a
    # branch the CUL walk silently dropped (atspi_tree.rs:441-501).
    # (Was: wave 7, P1 4782114092 — different ref at the index meant
    # gone, and disappearance confirmed.)
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [
        replace(node, object_ref=":1.1/org/test/other-5", states=("editable",))
        if node.index == 5
        else node
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._click_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )


def test_key_unverified_when_different_ref_at_index() -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1, press_key): same as the
    # click case — a different ref at the focused element's old index
    # proves that node is not the focused element, not that the
    # focused element is gone.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [
        replace(node, object_ref=":1.1/org/test/other-5", states=("editable",))
        if node.index == 5
        else node
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )


def test_key_confirmed_when_delete_changes_text_only() -> None:
    # Codex #213 wave 13, P2 4791390053 (unit): Delete's only
    # observable effect is the text change (hello -> helo, caret
    # unmoved) — the signature is identical, so only the ref-bound
    # text postcondition confirms it.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [replace(node, text="helo") if node.index == 5 else node for node in _tree_nodes()]
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
            key="Delete",
            pre_text="hello",
        )
        is True
    )


def test_key_unverified_when_delete_changes_nothing() -> None:
    # Same finding (unit): Delete at end-of-text — the text is
    # unchanged, the signature is unchanged — nothing confirms.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(_tree_nodes(), truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
            key="Delete",
            pre_text="hello",
        )
        is False
    )


def test_key_unverified_when_delete_has_no_pre_text() -> None:
    # Same finding (unit): no pre-text baseline — a text appearing
    # afterwards must not confirm the Delete.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(_tree_nodes(), truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
            key="Delete",
            pre_text=None,
        )
        is False
    )


def test_key_unverified_when_delete_changes_other_node_text() -> None:
    # Same finding (unit): the text change is on a DIFFERENT node
    # (index 6) — the focused node's text is unchanged, so the Delete
    # does not confirm.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [replace(node, text="seconx") if node.index == 6 else node for node in _tree_nodes()]
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
            key="Delete",
            pre_text="hello",
        )
        is False
    )


def test_key_text_postcondition_applies_only_to_delete() -> None:
    # Same finding (unit): the text postcondition is Delete-only.
    # Backspace with an unchanged signature and a changed text must
    # NOT confirm through the text path — Backspace moves the caret,
    # and only the signature confirms it.
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [replace(node, text="hell") if node.index == 5 else node for node in _tree_nodes()]
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
            key="Backspace",
            pre_text="hello",
        )
        is False
    )


def test_click_unverified_when_target_absent_from_complete_all_ref_tree() -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1): the 20:21 control,
    # re-decided — the target is absent by ref, the index slot is
    # empty, and EVERY node in the complete post tree carries a ref,
    # and it STILL does not confirm: the pin guarantee covers issued
    # nodes only, not walk completeness — the target may sit in a
    # branch the walk silently dropped (atspi_tree.rs:441-501).
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [node for node in _tree_nodes() if node.index != 5]
    assert all(node.object_ref is not None for node in nodes)
    assert (
        HostDesktopService._click_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )


def test_key_unverified_when_focused_node_absent_from_complete_all_ref_tree() -> None:
    # DOT [FINDING] 2026-12-03 20:41 (P1, press_key): same as the
    # click control — the focused node absent by ref from a complete
    # all-ref tree still does not confirm the key (no positive proof
    # of walk completeness).
    target = next(node for node in _tree_nodes() if node.index == 5)
    pre_signature = HostDesktopService._node_signature(target)
    nodes = [node for node in _tree_nodes() if node.index != 5]
    assert all(node.object_ref is not None for node in nodes)
    assert (
        HostDesktopService._key_confirmed(
            _state_with_nodes(nodes, truncated=False),
            ":1.1/org/test/text-5",
            pre_signature,
        )
        is False
    )


def test_click_unverified_when_post_action_tree_truncated(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 9, P1 4784432253 (end-to-end): the post-action
    # tree arrives truncated with the target in the dropped tail — the
    # click must stay UNVERIFIED instead of confirming from the absence.
    # The short token bounds the re-observation budget (2 s polls).
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [node for node in _tree_nodes() if node.index != 5]
    fake.after_action_truncated = True
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        token=_token(4.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_press_key_unverified_when_post_action_tree_truncated(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 9, P1 4784432253 (end-to-end, press_key): Enter
    # on a dialog whose element is gone from a TRUNCATED post tree
    # must not confirm from the absence.
    fake.after_action_tree = [node for node in _tree_nodes() if node.index != 5]
    fake.after_action_truncated = True
    result = _call(
        service,
        "host.desktop.press_key",
        {"window_id": 1, "key": "Enter"},
        token=_token(4.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_click_at_unverified_when_same_element_reindexed() -> None:
    # Codex #213 wave 9, P1 4784432260: the element under the point is
    # the SAME element (same object_ref) with a shifted index — an
    # ignored click must not confirm from the re-indexing.
    nodes = [replace(node, index=9) if node.index == 5 else node for node in _tree_nodes()]
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(nodes, truncated=False),
            1280,
            720,
            5,
            ":1.1/org/test/text-5",
            pre_point_ref=":1.1/org/test/text-5",
        )
        is False
    )


def test_click_at_confirmed_when_focus_moves_to_different_element() -> None:
    # Codex #213 wave 9, P1 4784432260: a real focus change (a different
    # object_ref under the point) still confirms.
    popup = TreeNode(
        index=9,
        role="dialog",
        name="Popup",
        states=("focused", "editable"),
        bounds={"x": 1200, "y": 700, "width": 200, "height": 60},
        object_ref=":1.1/org/test/popup-9",
    )
    nodes = [popup, *_tree_nodes()]
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(nodes, truncated=False),
            1280,
            720,
            5,
            ":1.1/org/test/text-5",
            pre_point_ref=":1.1/org/test/text-5",
        )
        is True
    )


def test_click_at_confirmed_when_nothing_was_focused_before() -> None:
    # Codex #213 wave 9, P1 4784432260: with nothing focused pre-call,
    # the SAME node under the point becoming focused confirms it.
    # (pre_focused_ref None means "no previous focus", not "same element".)
    # DOT [FINDING] 2026-12-03 15:02: pre_point_ref is the ref of the
    # point's element observed unfocused pre-call, so "nothing focused"
    # is proven for THIS node, not just unobserved.
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(_tree_nodes(), truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=":1.1/org/test/text-5",
        )
        is True
    )


def test_click_at_unverified_when_focus_unknown_before() -> None:
    # DOT [FINDING] 2026-12-03 14:37/15:02: two Nones can also mean the
    # pre-dispatch read saw no tree data at the point at all (the
    # element, or the tree, only became available after the call) —
    # then an already-focused node in the post-tree is AX data
    # appearing alone, not proof of a change: unverified
    # (pre_point_ref None: no point node was observed pre-call).
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(_tree_nodes(), truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=None,
        )
        is False
    )


def test_click_at_confirmed_by_caret_when_focus_unknown_before() -> None:
    # DOT [FINDING] 2026-12-03 14:37/15:02 (pin): when focus is unknown
    # pre-call, the focus branch must not confirm — but a moved caret
    # on the SAME node (pre_point_ref is its ref) is independent value
    # evidence and still confirms.
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(_tree_nodes(), truncated=False),
            1280,
            720,
            4,
            None,
            pre_point_ref=":1.1/org/test/text-5",
        )
        is True
    )


def test_click_at_unverified_without_refs() -> None:
    # DOT [FINDING] 2026-12-03 15:29: a backend that reports no refs
    # cannot confirm by index — indexes float between snapshots, so
    # the index is not identity. Ref-less click_at confirmation is
    # unverified, whether the index moved or stayed.
    reindexed = [
        replace(node, index=9, object_ref=None)
        if node.index == 5
        else replace(node, object_ref=None)
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(reindexed, truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=None,
        )
        is False
    )
    same_index = [replace(node, object_ref=None) for node in _tree_nodes()]
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(same_index, truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=None,
        )
        is False
    )


def test_click_at_unverified_when_caret_moves_but_no_refs() -> None:
    # DOT [FINDING] 2026-12-03 15:29: a moved caret on a ref-less node
    # proves nothing — without a stable identity the pre- and post-call
    # nodes at the same coordinates may be different elements. The
    # index fallback (pre_point_index) is not identity: same index,
    # moved caret, still unverified.
    nodes = [
        replace(node, object_ref=None, caret_offset=4)
        if node.index == 5
        else replace(node, object_ref=None)
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(nodes, truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=None,
        )
        is False
    )


def test_click_at_unverified_when_focus_appears_but_no_refs() -> None:
    # DOT [FINDING] 2026-12-03 15:29: the both-Nones focus branch must
    # not confirm through the index fallback either. Nothing was
    # focused pre-call (both Nones) and the post node is focused at
    # the same index — but with no refs on either side the pre- and
    # post-call nodes may be different elements: unverified.
    nodes = [replace(node, object_ref=None) for node in _tree_nodes()]
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(nodes, truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=None,
        )
        is False
    )


def test_click_at_unverified_when_focused_element_reindexed(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 9, P1 4784432260 (end-to-end): an ignored click
    # over the already-focused element must not confirm just because
    # CUL re-indexed the tree between the pre- and post-reads.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.after_action_tree = [
        replace(node, index=9) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
        token=_token(4.0),
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_click_at_verified_when_focus_moves_to_different_element(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 9, P1 4784432260 (end-to-end): a click that really
    # moves focus to a different element (different object_ref under
    # the point) still confirms.
    meta = _screenshot(scoped_service, full_screen=True)
    popup = TreeNode(
        index=9,
        role="dialog",
        name="Popup",
        states=("focused", "editable"),
        bounds={"x": 1200, "y": 700, "width": 200, "height": 60},
        object_ref=":1.1/org/test/popup-9",
    )
    fake.after_action_tree = [popup, *_tree_nodes()]
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
        token=_token(4.0),
    )
    assert result["verified"] is True
    # Effect shape (moved from test_click_at_coordinate_mapping_scales,
    # DOT [FINDING] 2026-12-03 15:29): the effect carries the
    # screenshot coords + scale, never the bytes — asserted here, where
    # confirmation carries refs.
    effect = result["effect"]
    assert effect["kind"] == "desktop.click"
    assert effect["screenshot_id"] == meta["screenshot_id"]
    assert effect["scale"] == 0.5
    assert effect["x"] == 640 and effect["y"] == 360
    assert "fake-jpeg" not in json.dumps(effect)


def test_click_at_unverified_when_point_element_absent_before(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 14:37 (end-to-end): the pre-tree has
    # content (has_tree) but no node covers the point and nothing is
    # focused — the element under the point only becomes available
    # after the call, already focused. That is AX data appearing
    # alone, not proof the click moved focus: unverified.
    meta = _screenshot(scoped_service, full_screen=True)
    second = next(node for node in _tree_nodes() if node.index == 6)
    fake.tree_nodes = [second]
    fake.after_action_tree = _tree_nodes()
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_click_at_verified_when_point_element_observed_unfocused_before(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 14:37 (guard): when the pre-tree DID
    # observe the element under the point (unfocused) and nothing was
    # focused, a focused node there after the click still confirms —
    # the fix must not over-narrow to "never confirm from no focus".
    meta = _screenshot(scoped_service, full_screen=True)
    fake.tree_nodes = [
        replace(node, states=("editable",)) if node.index == 5 else node for node in _tree_nodes()
    ]
    fake.after_action_tree = _tree_nodes()
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
    )
    assert result["verified"] is True


def _parent_point_tree() -> list[TreeNode]:
    # DOT [FINDING] 2026-12-03 15:02: pre-tree where the deepest node
    # under the point is a PARENT (a document) — the child text node
    # is not in the tree yet. The document's presence proves nothing
    # about the child's prior focus.
    frame = next(node for node in _tree_nodes() if node.index == 0)
    second = next(node for node in _tree_nodes() if node.index == 6)
    parent = TreeNode(
        index=8,
        role="document",
        name="Doc",
        states=("editable",),
        bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
        text="doc",
        caret_offset=5,
        object_ref=":1.1/org/test/doc-8",
        actions=("click",),
    )
    return [frame, parent, second]


def test_click_at_unverified_when_parent_observed_but_child_focused_after() -> None:
    # DOT [FINDING] 2026-12-03 15:02: the pre-call node under the
    # point is a PARENT (frame ref), the post-call node is the CHILD
    # (text-5 ref) — different elements at the same coordinates. The
    # parent's presence proves nothing about the child's prior focus:
    # an already-focused child must not confirm.
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(_tree_nodes(), truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=":1.1/org/test/frame-0",
        )
        is False
    )


def test_click_at_unverified_when_caret_belongs_to_different_node() -> None:
    # DOT [FINDING] 2026-12-03 15:02: the caret branch compares
    # offsets of the SAME node only. Here pre_caret (5) is the
    # parent's caret and the post offset (7) is the child's — a
    # difference across different nodes proves no change.
    nodes = [
        replace(node, states=("editable",), caret_offset=7) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(nodes, truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=":1.1/org/test/frame-0",
        )
        is False
    )


def test_click_at_confirmed_by_caret_for_same_node_when_focus_unknown_before() -> None:
    # DOT [FINDING] 2026-12-03 15:02 (pin): when focus is unknown
    # pre-call, the caret still confirms — but only for the SAME node
    # the caret was recorded from. Same ref, moved caret → confirmed.
    nodes = [
        replace(node, states=("editable",), caret_offset=7) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    assert (
        HostDesktopService._click_at_confirmed(
            _state_with_nodes(nodes, truncated=False),
            1280,
            720,
            5,
            None,
            pre_point_ref=":1.1/org/test/text-5",
        )
        is True
    )


def test_click_at_unverified_when_parent_observed_but_child_focused_after_e2e(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 15:02 (end-to-end): the pre-tree has
    # content (has_tree) and a node covers the point — but it is the
    # PARENT document, not the child text node, which only appears
    # (already focused) after the call. The parent's presence proves
    # nothing about the child's prior focus: unverified.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.tree_nodes = _parent_point_tree()
    fake.after_action_tree = _tree_nodes()
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_click_at_unverified_when_caret_belongs_to_different_node_e2e(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 15:02 (end-to-end): pre_caret is the
    # parent document's caret (5); the post offset (7) belongs to the
    # child text node. Offsets of different nodes prove no change.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.tree_nodes = _parent_point_tree()
    fake.after_action_tree = [
        replace(node, states=("editable",), caret_offset=7) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"


def test_click_at_verified_by_caret_for_same_node_e2e(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 15:02 (guard, end-to-end): when the
    # pre-tree observed the SAME text node (unfocused, caret 5) and
    # the caret moved to 7 after the click, the caret still confirms
    # — the fix must not over-narrow to "never confirm from caret".
    meta = _screenshot(scoped_service, full_screen=True)
    fake.tree_nodes = [
        replace(node, states=("editable",)) if node.index == 5 else node for node in _tree_nodes()
    ]
    fake.after_action_tree = [
        replace(node, states=("editable",), caret_offset=7) if node.index == 5 else node
        for node in _tree_nodes()
    ]
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
    )
    assert result["verified"] is True


def _huge_allowlist_service(tmp_path: Path, entries: list[str]) -> HostDesktopService:
    config = DesktopConfig(
        backend="cul-gnome",
        binary=Path("/nonexistent/computer-use-linux"),
        sha256=CUL_PINNED_SHA256,
        allowlist=tuple(entries),
        screenshots_dir=tmp_path / "shots",
        screenshots_root_id="work",
        allow_full_desktop_capture=False,
    )
    return HostDesktopService(
        config, backend_factory=lambda: FakeBackend(), effect_emitter=EffectEmitter()
    )


def test_health_bounds_huge_allowlist(tmp_path: Path, wayland: None) -> None:
    # Codex #213 wave 9, P2 4784432224: a 5000-entry allowlist must not
    # turn a healthy health into internal_error via the 64 KiB frame
    # backstop — the response carries a bounded page + total + flag.
    entries = [f"com.example.app-{i}" for i in range(5000)]
    service = _huge_allowlist_service(tmp_path, entries)
    health = service.health()
    assert health["available"] is True
    assert len(health["allowlist"]) == MAX_LIST_WINDOWS  # type: ignore[arg-type]
    assert health["allowlist_count"] == 5000
    assert health["allowlist_truncated"] is True
    payload = encode_success(health, "test-1")
    assert len(payload) - 1 <= MAX_FRAME_BYTES


def test_health_trims_one_huge_allowlist_entry(tmp_path: Path, wayland: None) -> None:
    # Codex #213 wave 9, P2 4784432224: one multi-KiB entry is trimmed
    # to the per-entry cap (present, not dropped — nothing is lost
    # without the truncated flag saying so).
    service = _huge_allowlist_service(tmp_path, ["com.example." + "x" * 100000])
    health = service.health()
    assert health["available"] is True
    assert health["allowlist_count"] == 1
    assert health["allowlist_truncated"] is False
    assert len(health["allowlist"][0]) == _LIST_WINDOW_APP_ID_CHARS  # type: ignore[index]
    payload = encode_success(health, "test-1")
    assert len(payload) - 1 <= MAX_FRAME_BYTES


def test_health_allowlist_unchanged_for_normal_config(
    service: HostDesktopService, wayland: None
) -> None:
    # Codex #213 wave 9, P2 4784432224: a normal allowlist is returned
    # whole, with its count and an explicit not-truncated flag.
    health = service.health()
    assert health["allowlist"] == [EDITOR_APP_ID, VSCODE_APP_ID]
    assert health["allowlist_count"] == 2
    assert health["allowlist_truncated"] is False


def test_health_bounds_huge_blockers(config: DesktopConfig, wayland: None) -> None:
    # Codex #213 wave 9, P2 4784432224 (sweep): the CUL-supplied
    # blockers list in the same response is bounded the same way.
    backend = FakeBackend()
    backend.doctor_result = {
        "readiness": {"ready": False, "blockers": ["b" * 5000 for _ in range(100)]},
        "capabilities": {},
    }
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    health = service.health()
    assert health["available"] is False
    assert len(health["blockers"]) == MAX_LIST_WINDOWS  # type: ignore[arg-type]
    blockers = health["blockers"]
    assert isinstance(blockers, list)
    assert all(
        isinstance(entry, str) and len(entry) <= _LIST_WINDOW_TITLE_CHARS for entry in blockers
    )
    assert health["blockers_count"] == 100
    assert health["blockers_truncated"] is True
    payload = encode_success(health, "test-1")
    assert len(payload) - 1 <= MAX_FRAME_BYTES


def test_not_allowlisted_error_trims_huge_allowlist(tmp_path: Path, wayland: None) -> None:
    # Codex #213 wave 9, P2 4784432224 (sweep): the allowlist embedded
    # in _check_allowlist's error message is bounded too — error
    # frames are safe by construction, but a huge allowlist in an
    # error string is still unbounded output.
    entries = [f"com.example.app-{i}" for i in range(5000)]
    service = _huge_allowlist_service(tmp_path, entries)
    with pytest.raises(DesktopError) as excinfo:
        service._check_allowlist("com.evil.App")
    assert excinfo.value.code == "not_allowlisted"
    assert len(str(excinfo.value)) < 4096
    assert "com.example.app-4999" not in str(excinfo.value)


def test_startup_gc_streams_scandir_without_iterdir(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] 2026-12-03 14:37: the wave-9 scan bound counted
    # iterations of the outer loop, but Path.iterdir() in CPython 3.14.4
    # first collects the whole scandir into a list — so the bound never
    # bounded the memory. The GC must read through the streaming
    # os.scandir(), and the test counts the records READ from the
    # directory (not the loop iterations): exactly the 1024-entry scan
    # cap from a 5000-file directory, with Path.iterdir never touched.
    subdir = config.screenshots_dir / "desktop-screenshots"
    subdir.mkdir(parents=True, exist_ok=True)
    for i in range(5000):
        (subdir / f"fresh-{i}.png").write_bytes(b"new")

    def no_iterdir(self: Path) -> object:
        raise AssertionError("startup GC must use os.scandir, not Path.iterdir")

    monkeypatch.setattr(Path, "iterdir", no_iterdir)
    orig_scandir = os.scandir
    seen: list[str] = []

    class CountingScandir:
        """os.scandir wrapper recording every entry read from a directory."""

        def __init__(self, path: str | os.PathLike[str]) -> None:
            self._it = orig_scandir(path)
            self._path = path

        def __enter__(self) -> CountingScandir:
            return self

        def __exit__(self, *exc: object) -> None:
            self._it.close()

        def __iter__(self) -> CountingScandir:
            return self

        def __next__(self) -> os.DirEntry[str]:
            entry = next(self._it)
            try:
                same = os.fspath(self._path) == os.fspath(subdir)
            except TypeError:
                same = False
            if same:
                seen.append(entry.name)
            return entry

        def close(self) -> None:
            self._it.close()

    monkeypatch.setattr(os, "scandir", CountingScandir)
    HostDesktopService(
        config, backend_factory=lambda: FakeBackend(), effect_emitter=EffectEmitter()
    )
    assert len(seen) == _GC_STARTUP_SCAN_LIMIT


def test_startup_gc_keeps_all_unregistered_files_with_huge_directory(
    config: DesktopConfig,
) -> None:
    # Codex #213 wave 9, P2 4784432239 (guard): the bounded streaming
    # scan survives — but the 256-deletion cap is gone with the
    # deletion itself.
    # DOT [FINDING] 2026-12-03 17:49 (P1, same P1 as 17:22): the GC
    # deletes no previous-run file without a trusted creation record,
    # so all 5000 stale service-shaped files must remain — the scan
    # only counts them (see test_startup_gc_streams_scandir_without_iterdir
    # for the 1024-record read bound).
    subdir = config.screenshots_dir / "desktop-screenshots"
    subdir.mkdir(parents=True, exist_ok=True)
    for _ in range(5000):
        _plant_service_screenshot(subdir, suffix=".jpg", stale=True)
    HostDesktopService(
        config, backend_factory=lambda: FakeBackend(), effect_emitter=EffectEmitter()
    )
    assert len(list(subdir.glob("*.jpg"))) == 5000


def test_observe_serializes_with_click_snapshot(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 9, P2 4784432272: a concurrent observe of the same
    # run must not stale the click's pre-dispatch snapshot — the
    # observe waits for the control transaction instead of replacing
    # CUL's cached snapshot mid-transaction.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    # DOT [FINDING] 2026-12-03 20:41 (P1): disappearance no longer
    # confirms, so this test's click cannot rely on the target being
    # gone — it confirms here via the target's signature change
    # instead. (This test is about observe serialization behind the
    # control transaction, not about disappearance.)
    fake.after_action_tree = [
        replace(node, states=("editable",)) if node.index == 5 else node for node in _tree_nodes()
    ]
    fake.block_on = threading.Event()
    outcomes: dict[str, object] = {}

    def run_click() -> None:
        try:
            outcomes["click"] = _call(
                service,
                "host.desktop.click",
                {"snapshot_id": observed["snapshot_id"], "element_index": 5},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["click_error"] = exc

    click_thread = threading.Thread(target=run_click, daemon=True)
    click_thread.start()
    deadline = time.monotonic() + 5.0
    while not any(entry[0] == "click_element" for entry in fake.calls):
        assert time.monotonic() < deadline, "click never reached dispatch"
        time.sleep(0.05)
    observe_done = threading.Event()

    def run_observe() -> None:
        try:
            outcomes["observe"] = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes["observe_error"] = exc
        finally:
            observe_done.set()

    observe_thread = threading.Thread(target=run_observe, daemon=True)
    observe_thread.start()
    time.sleep(0.5)
    # On the fixed code the observe is still waiting on the run lock
    # (the click holds it); on the old code it already ran and staled
    # the snapshot the click is about to dispatch with.
    assert not observe_done.is_set()
    fake.block_on.set()
    click_thread.join(timeout=20.0)
    observe_thread.join(timeout=20.0)
    assert not click_thread.is_alive()
    assert not observe_thread.is_alive()
    assert isinstance(outcomes.get("click"), dict)
    assert outcomes["click"]["verified"] is True  # type: ignore[index]
    assert isinstance(outcomes.get("observe"), dict)


def test_observe_after_stop_still_returns_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 9, P2 4784432272 (guard): the tx lock must not
    # break the promise that read paths keep working on a stopped run
    # (the coordinator reads final state through them).
    service.stop_run("owner", "run-1")
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert result["has_tree"] is True


def test_observe_times_out_behind_abandoned_control_lock(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 9, P2 4784432272 (trap): a control worker
    # abandoned at its request deadline holds the tx lock — an observe
    # must fail as request_timeout within its own deadline instead of
    # wedging behind it forever.
    guard = service._run_tx_lock("owner", "run-1")
    guard.__enter__()
    try:
        started = time.monotonic()
        with pytest.raises(DesktopError) as excinfo:
            _call(
                service,
                "host.desktop.observe",
                {"app_id": EDITOR_APP_ID},
                token=_token(2.0),
            )
        elapsed = time.monotonic() - started
        assert excinfo.value.code == "request_timeout"
        assert 1.5 <= elapsed < 5.0
    finally:
        guard.__exit__(None, None, None)
    assert service._run_tx_locks == {}


def test_health_after_shutdown_spawns_no_backend(config: DesktopConfig, wayland: None) -> None:
    # Codex #213 wave 9, P2 4784432284 (b): _doctor_cached has no
    # _closed check — a health() after shutdown() spawns a brand-new
    # CUL subprocess nothing tracks.
    created: list[FakeBackend] = []

    def factory() -> FakeBackend:
        backend = FakeBackend()
        created.append(backend)
        return backend

    service = HostDesktopService(config, backend_factory=factory, effect_emitter=EffectEmitter())
    service.shutdown()
    assert created == []
    health = service.health()
    assert health["available"] is False
    assert created == []


def test_health_after_shutdown_returns_stale_cache_without_spawning(
    config: DesktopConfig, wayland: None
) -> None:
    # Codex #213 wave 9, P2 4784432284 (b): with a cached probe result,
    # health() after shutdown returns the best available state (the
    # stale cache) — still without spawning.
    created: list[FakeBackend] = []

    def factory() -> FakeBackend:
        backend = FakeBackend()
        created.append(backend)
        return backend

    service = HostDesktopService(config, backend_factory=factory, effect_emitter=EffectEmitter())
    assert service.probe() is True
    assert len(created) == 1
    service.shutdown()
    health = service.health()
    assert health["available"] is True
    assert len(created) == 1


class _BlockingSpawnBackend(FakeBackend):
    """Fake backend whose spawn blocks until stopped or released.

    Models a probe whose spawn is in flight when shutdown lands
    (Codex #213 wave 9, P2 4784432284): stop() during the blocked
    spawn must unblock it without starting a process.
    """

    def __init__(self) -> None:
        super().__init__()
        self.spawn_started = threading.Event()
        self.spawn_release = threading.Event()

    def spawn(self, *, for_read: bool = False, token: CancelToken | None = None) -> None:
        self.spawn_started.set()
        while True:
            # DOT [FINDING] 2026-12-03 16:51 (P2): the stopped check
            # comes FIRST — stop() during the blocked spawn must
            # unblock it without starting a process. (Previously the
            # release check came first — and stop() below sets BOTH
            # flags — so a thread waking after stop() took the release
            # path and forked. The doctor-probe test's spawn_count == 0
            # assertion passed only on GIL timing: old shutdown()
            # returned at once, so the main thread usually asserted
            # before the spawn thread woke. With shutdown() now
            # WAITING for the spawn to settle, the fork would complete
            # before shutdown() returns and the assertion would fail
            # deterministically — so the check order is load-bearing.)
            if self.stopped:
                return
            if self.spawn_release.is_set():
                break
            time.sleep(0.02)
        super().spawn(for_read=for_read)

    def stop(self) -> bool:
        confirmed = super().stop()
        self.spawn_release.set()
        return confirmed


def test_shutdown_stops_inflight_doctor_probe(config: DesktopConfig, wayland: None) -> None:
    # Codex #213 wave 9, P2 4784432284 (a): shutdown() returns while
    # the probe's transient backend is still alive (up to 90 s), and
    # the daemon process exiting then orphans it.
    backend = _BlockingSpawnBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    outcome: dict[str, object] = {}

    def run_probe() -> None:
        try:
            outcome["available"] = service.probe()
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run_probe, daemon=True)
    thread.start()
    assert backend.spawn_started.wait(timeout=10.0)
    service.shutdown()
    assert backend.stopped is True
    assert backend.spawn_count == 0
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert outcome.get("available") is False


def test_doctor_waiter_wakes_on_shutdown(config: DesktopConfig, wayland: None) -> None:
    # Codex #213 wave 9, P2 4784432284: a waiter on an in-flight probe
    # must wake with the best available state when shutdown lands,
    # not block to the probe's deadline.
    backend = _BlockingSpawnBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    probe_outcome: dict[str, object] = {}

    def run_probe() -> None:
        try:
            probe_outcome["available"] = service.probe()
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            probe_outcome["error"] = exc

    probe_thread = threading.Thread(target=run_probe, daemon=True)
    probe_thread.start()
    assert backend.spawn_started.wait(timeout=10.0)
    waiter_outcome: dict[str, object] = {}

    def run_waiter() -> None:
        try:
            waiter_outcome["health"] = service.health()
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            waiter_outcome["error"] = exc

    waiter = threading.Thread(target=run_waiter, daemon=True)
    waiter.start()
    time.sleep(0.5)
    started = time.monotonic()
    service.shutdown()
    waiter.join(timeout=10.0)
    elapsed = time.monotonic() - started
    assert not waiter.is_alive()
    assert elapsed < 2.0
    health = waiter_outcome.get("health")
    assert isinstance(health, dict)
    assert health["available"] is False
    probe_thread.join(timeout=10.0)
    assert not probe_thread.is_alive()
    assert probe_outcome.get("available") is False


# --- Codex #213 fix-pass wave 10 (red first; fixes land after) ------------


def test_stopped_run_refuses_control_while_read_backend_alive_after_mark_expiry(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Codex #213 wave 10, P1 4786068858: the stop-mark expired
    # unconditionally after 600 s even while a read-created backend for
    # the run still existed, so a later control call dispatched input
    # for a stopped run. The mark must live while a run-bound backend
    # (or pending spawn) exists — the process-service rule.
    monkeypatch.setattr("host_bridge.desktop.STOPPED_RUN_MARK_TTL_S", 0.0)
    _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    service.stop_run("owner", "run-1")
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )
    assert not [call for call in fake.calls if call[0] == "click_element"]


def test_stopped_run_refuses_control_after_backend_reaped_by_another_run(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Same finding, second variant: the backend is reaped as idle by
    # ANOTHER run's fetch, so no run-bound resource remains at control
    # time — the mark must still refuse for a full TTL after the last
    # resource disappeared (mirror of the process service: the mark
    # lives until TTL after the last record is gone).
    monkeypatch.setattr("host_bridge.desktop.STOPPED_RUN_MARK_TTL_S", 5.0)
    monkeypatch.setattr("host_bridge.desktop.BACKEND_IDLE_TTL_S", 2.0)
    _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    service.stop_run("owner", "run-1")
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    time.sleep(2.5)
    # Another run's fetch reaps run-1's idle backend (no backend for
    # run-2, so the no-backend branch runs the reap).
    _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID}, run_id="run-2")
    time.sleep(2.6)
    # Original mark expiry (stop + 5 s) has passed; the reap refreshed
    # it, so the control call must still refuse instead of spawning a
    # fresh backend for the stopped run.
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )
    assert not [call for call in fake.calls if call[0] == "click_element"]


def test_screenshots_dir_on_nested_mount_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 10, P2 4786068872: screenshots_dir was validated
    # by path prefixes only — a nested mount under it (here at the
    # desktop-screenshots subdir) passed config, although an ordinary
    # host write would refuse it. The directory must go through the
    # same mount-aware mutation policy (DesktopPathSecurity, mutation +
    # includes_descendants).
    work = tmp_path / "work"
    shots = (work / "shots").resolve()
    registry = _desktop_registry(tmp_path)
    bindings = [(shots / "desktop-screenshots", Path("/tmp/other"))]
    monkeypatch.setattr("core.desktop_security.read_mount_bindings", lambda: bindings)
    monkeypatch.setattr("host_bridge.desktop.read_mount_bindings", lambda: bindings, raising=False)
    with pytest.raises(BridgeConfigError):
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=work / "shots"),
            home=tmp_path,
            registry=registry,
        )


def test_screenshots_dir_bind_mount_from_deny_source_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding: a bind-mount whose SOURCE is a deny area (here
    # /root) must refuse even though the mount point itself sits inside
    # an allowed rw root — writes would land on the deny source.
    work = tmp_path / "work"
    shots = (work / "shots").resolve()
    registry = _desktop_registry(tmp_path)
    bindings = [(shots, Path("/root/secret"))]
    monkeypatch.setattr("core.desktop_security.read_mount_bindings", lambda: bindings)
    monkeypatch.setattr("host_bridge.desktop.read_mount_bindings", lambda: bindings, raising=False)
    with pytest.raises(BridgeConfigError) as excinfo:
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=work / "shots"),
            home=tmp_path,
            registry=registry,
        )
    assert "mount" in str(excinfo.value).lower()


def test_screenshots_dir_bind_mount_from_checkout_source_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding: a bind-mount whose source is inside a SlavikAI
    # checkout must refuse — the ancestor-walk checkout check cannot
    # see a mount source, so the source itself is checked.
    work = tmp_path / "work"
    shots = (work / "shots").resolve()
    checkout = tmp_path / "Slavikai"
    (checkout / "host_bridge").mkdir(parents=True)
    (checkout / "host_bridge" / "daemon.py").write_text("")
    (checkout / "docs").mkdir(parents=True)
    (checkout / "docs" / "runtime_contract_claims.json").write_text("{}")
    registry = _desktop_registry(tmp_path)
    bindings = [(shots, checkout / "secret")]
    monkeypatch.setattr("core.desktop_security.read_mount_bindings", lambda: bindings)
    monkeypatch.setattr("host_bridge.desktop.read_mount_bindings", lambda: bindings, raising=False)
    with pytest.raises(BridgeConfigError) as excinfo:
        DesktopConfig.from_raw(
            _desktop_raw(tmp_path, screenshots_dir=work / "shots"),
            home=tmp_path,
            registry=registry,
        )
    assert "checkout" in str(excinfo.value).lower()


def test_store_screenshot_refuses_mount_appearing_after_start(
    service: HostDesktopService,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Same finding, write path: a mount appearing AFTER daemon start
    # (config was clean) must still refuse the write — the mount
    # topology is re-validated on every screenshot store, not only at
    # config load. Here the screenshots subdir itself becomes a bind
    # mount from a deny source.
    shots = service.config.screenshots_dir.resolve()
    bindings = [(shots / "desktop-screenshots", Path("/root/secret"))]
    monkeypatch.setattr("core.desktop_security.read_mount_bindings", lambda: bindings)
    monkeypatch.setattr("host_bridge.desktop.read_mount_bindings", lambda: bindings, raising=False)
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "screenshot_failed"
    assert not list((shots / "desktop-screenshots").glob("*.jpg"))


def test_cancelled_call_after_shutdown_spawns_no_backend(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Codex #213 wave 10, P2 4786068880: the recovery backend spawned by
    # _best_effort_observe had no _closed check — a cancelled call
    # recorded after shutdown() spawned a CUL process nothing tracked.
    # After close the observation must be recorded as an error, with no
    # spawn at all.
    service.shutdown()
    assert fake.spawn_count == 0
    service._record_cancelled_call(
        "host.desktop.click_at",
        {"window_id": 1, "app_id": EDITOR_APP_ID},
        "owner",
        "run-1",
    )
    assert fake.spawn_count == 0
    health = service.health(principal_id="owner")
    observations = health["unverified_observations"]
    assert len(observations) == 1  # type: ignore[arg-type]
    observed = observations[0]["observed"]  # type: ignore[index]
    assert observed["error"]  # type: ignore[index]


def test_recovery_backend_stopped_by_shutdown_racing_observation(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, wayland: None
) -> None:
    # Same finding, race half: a recovery backend mid-observation when
    # shutdown() lands must be stopped BY shutdown() — the service must
    # not return from shutdown() while a CUL process it spawned is
    # still alive. The transient backend is registered under the lock
    # (like _doctor_backend) so shutdown() can see it.
    created: list[FakeBackend] = []

    def factory() -> FakeBackend:
        backend = FakeBackend()
        created.append(backend)
        return backend

    svc = HostDesktopService(config, backend_factory=factory, effect_emitter=EffectEmitter())
    orig_get_app_state = FakeBackend.get_app_state
    started = threading.Event()
    release = threading.Event()

    def slow_get_app_state(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        started.set()
        assert release.wait(timeout=10.0), "recovery get_app_state was never released"
        return orig_get_app_state(self, *args, **kwargs)

    monkeypatch.setattr(FakeBackend, "get_app_state", slow_get_app_state)
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            svc._record_cancelled_call(
                "host.desktop.click_at",
                {"window_id": 1, "app_id": EDITOR_APP_ID},
                "owner",
                "run-1",
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert started.wait(timeout=10.0), "recovery observation never started"
    svc.shutdown()
    # shutdown() itself stopped the in-flight recovery backend — not
    # just the finally in _best_effort_observe (which runs only after
    # release, below).
    assert len(created) == 1
    assert created[0].stopped is True
    release.set()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert "error" not in outcome


def test_click_at_refuses_frame_expiring_during_pre_dispatch(
    scoped_service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Codex #213 wave 10, P2 4786068901: the screenshot TTL was checked
    # exactly once, before _pre_dispatch — indicator quiescence alone
    # can take up to 10 s, so dispatch could happen past TTL. The TTL
    # is re-checked immediately before backend.click_at.
    monkeypatch.setattr("host_bridge.desktop.SCREENSHOT_TTL_S", 1.0)
    meta = _screenshot(scoped_service, full_screen=True)
    sid = str(meta["screenshot_id"])
    scoped_service._screenshots[sid].created_at_mono = time.monotonic() - 0.8
    orig_get_app_state = fake.get_app_state

    def slow_get_app_state(*args, **kwargs):  # type: ignore[no-untyped-def]
        time.sleep(0.5)
        return orig_get_app_state(*args, **kwargs)

    monkeypatch.setattr(fake, "get_app_state", slow_get_app_state)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": sid, "x": 10, "y": 10},
        )
        == "stale_screenshot"
    )
    assert not [call for call in fake.calls if call[0] == "click_at"]


def test_click_at_refuses_frame_evicted_by_parallel_screenshot(
    scoped_service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Same finding, parallel-delete half: a parallel screenshot() can
    # evict the in-flight frame from the registry (32-cap) while
    # click_at holds only the stale meta. The dispatch-time re-check
    # must see the id is gone and refuse instead of clicking on a
    # deleted frame.
    meta = _screenshot(scoped_service, full_screen=True)
    sid = str(meta["screenshot_id"])
    orig_get_app_state = fake.get_app_state
    fired: list[bool] = []

    def evicting_get_app_state(*args, **kwargs):  # type: ignore[no-untyped-def]
        if not fired:
            fired.append(True)
            for _ in range(32):
                _screenshot(scoped_service, full_screen=True)
        return orig_get_app_state(*args, **kwargs)

    monkeypatch.setattr(fake, "get_app_state", evicting_get_app_state)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": sid, "x": 10, "y": 10},
        )
        == "stale_screenshot"
    )
    assert not [call for call in fake.calls if call[0] == "click_at"]


# --- DOT [FINDING] 2026-12-03 16:51, wave-10 residuals (red first) ----------


class _UncancellableSpawnBackend(FakeBackend):
    """Fake backend whose spawn forks, then blocks in the handshake.

    Models the real CUL spawn already past the pre-fork check (DOT
    [FINDING] 2026-12-03 16:51, P2 shutdown recovery; 17:22, P2): once
    spawn() is called and the fork happened, a concurrent stop() does
    NOT cancel the fork — it only kills the process (the real
    backend's pre-fork refusal applies to a backend stopped BEFORE
    spawn() is called, not to one already forking). Unlike
    _BlockingSpawnBackend (whose poll loop models a pre-fork
    cancellation), this backend proves shutdown() WAITS for an
    in-flight spawn to settle instead of returning while a process is
    about to start.
    """

    def __init__(self) -> None:
        super().__init__()
        self.spawn_started = threading.Event()
        self.spawn_release = threading.Event()

    def spawn(self, *, for_read: bool = False, token: CancelToken | None = None) -> None:
        # Fork FIRST, then block in the handshake: the process exists
        # (spawn_count == 1) before the block, so a stop() during the
        # block kills it but cannot un-fork it — the spawn settles
        # only when the test releases it. (Previously the spawn
        # blocked first and forked after release, which modelled a
        # pre-fork stop cancelling the fork — the opposite of the
        # 17:22 semantics, where the refusal happens only before the
        # fork.)
        super().spawn(for_read=for_read, token=token)
        self.spawn_started.set()
        assert self.spawn_release.wait(timeout=30.0), "spawn was never released"

    def stop(self) -> bool:
        # Deliberately does NOT release the spawn: a stop racing the
        # spawn must not cancel the fork, only kill the process once
        # it exists (real CulMcpBackend semantics).
        return super().stop()


def _shutdown_in_thread(
    service: HostDesktopService,
) -> tuple[threading.Thread, threading.Event]:
    """Run service.shutdown() in a thread; return (thread, done event)."""
    done = threading.Event()

    def run() -> None:
        service.shutdown()
        done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, done


def _mount_bindings_for(monkeypatch: pytest.MonkeyPatch, shots: Path) -> None:
    """Make the screenshots subdir a bind mount from a deny source.

    Same shape as the wave-10 mount tests: the topology changes AFTER
    daemon start (the config was clean), so only a per-operation
    re-validation can see it.
    """
    bindings = [(shots / "desktop-screenshots", Path("/root/secret"))]
    monkeypatch.setattr("core.desktop_security.read_mount_bindings", lambda: bindings)
    monkeypatch.setattr("host_bridge.desktop.read_mount_bindings", lambda: bindings, raising=False)


def test_cleanup_skips_delete_when_mount_topology_changes(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # DOT [FINDING] 2026-12-03 16:51 (P1, file-mutation boundary):
    # cleanup deleted by string nesting only — after a mount-topology
    # change the same path may name a file on another store. The
    # mount-aware boundary now applies to cleanup too: a delete that
    # cannot prove the file is still the registered snapshot on the
    # original store removes nothing (the registry entry is still
    # dropped).
    meta = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(meta, dict)
    old_sid = str(meta["screenshot_id"])
    old_file = config.screenshots_dir / str(meta["path"])
    assert old_file.is_file()
    service._screenshots[old_sid].created_at_mono = time.monotonic() - (SCREENSHOT_TTL_S + 1)
    _mount_bindings_for(monkeypatch, config.screenshots_dir.resolve())
    service._evict_stale_screenshots_locked()
    assert old_file.is_file()
    assert old_sid not in service._screenshots


def test_cleanup_skips_delete_when_file_replaced(
    service: HostDesktopService, config: DesktopConfig
) -> None:
    # Same finding, binding half: the file at the registered path was
    # replaced (different inode) — cleanup must not delete the
    # stranger, even though the path is string-nested and the mount
    # topology is unchanged.
    meta = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(meta, dict)
    old_sid = str(meta["screenshot_id"])
    old_file = config.screenshots_dir / str(meta["path"])
    assert old_file.is_file()
    # Replace via a temp file + rename: the temp's inode was allocated
    # while the old file still existed, so the stranger is guaranteed
    # a different inode (an unlink + recreate could reuse the inode
    # number and make the test flaky).
    stranger = old_file.with_name(old_file.name + ".stranger")
    stranger.write_bytes(b"not a screenshot")
    os.replace(stranger, old_file)
    service._screenshots[old_sid].created_at_mono = time.monotonic() - (SCREENSHOT_TTL_S + 1)
    service._evict_stale_screenshots_locked()
    assert old_file.is_file()
    assert old_file.read_bytes() == b"not a screenshot"
    assert old_sid not in service._screenshots


def test_expired_screenshot_keeps_file_when_topology_changes(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding, expired-meta path in _screenshot_meta: the stale
    # frame is refused, but its file must survive when the store
    # binding cannot be confirmed.
    meta = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(meta, dict)
    old_sid = str(meta["screenshot_id"])
    old_file = config.screenshots_dir / str(meta["path"])
    assert old_file.is_file()
    service._screenshots[old_sid].created_at_mono = time.monotonic() - (SCREENSHOT_TTL_S + 1)
    _mount_bindings_for(monkeypatch, config.screenshots_dir.resolve())
    with pytest.raises(DesktopError) as excinfo:
        service._screenshot_meta(old_sid)
    assert excinfo.value.code == "stale_screenshot"
    assert old_file.is_file()
    assert old_sid not in service._screenshots


def test_cleanup_skips_delete_when_mount_topology_unavailable(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding: when the mount topology cannot be read at all, the
    # binding cannot be confirmed — delete nothing (fail-closed).
    meta = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(meta, dict)
    old_sid = str(meta["screenshot_id"])
    old_file = config.screenshots_dir / str(meta["path"])
    assert old_file.is_file()
    service._screenshots[old_sid].created_at_mono = time.monotonic() - (SCREENSHOT_TTL_S + 1)

    def _unavailable() -> list[tuple[Path, Path]]:
        raise OSError("mounts unreadable")

    monkeypatch.setattr("core.desktop_security.read_mount_bindings", _unavailable)
    monkeypatch.setattr("host_bridge.desktop.read_mount_bindings", _unavailable, raising=False)
    service._evict_stale_screenshots_locked()
    assert old_file.is_file()
    assert old_sid not in service._screenshots


def test_startup_gc_keeps_files_regardless_of_mount_topology(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] 2026-12-03 17:49 (P1, same P1 as 17:22): the GC
    # deletes no previous-run file at all, so deletion no longer
    # depends on the mount topology in either direction — the stale
    # service-shaped file survives whether the topology check would
    # pass or fail. (The mount policy still guards the paths that
    # mutate: writes and registered deletes. The healthy-topology
    # case is covered by
    # test_startup_gc_keeps_unregistered_files_without_trusted_record.)
    subdir = config.screenshots_dir / "desktop-screenshots"
    subdir.mkdir(parents=True, exist_ok=True)
    stale = _plant_service_screenshot(subdir, suffix=".jpg", stale=True)
    _mount_bindings_for(monkeypatch, config.screenshots_dir.resolve())
    HostDesktopService(
        config, backend_factory=lambda: FakeBackend(), effect_emitter=EffectEmitter()
    )
    assert stale.exists()


def test_shutdown_keeps_screenshots_when_topology_changes(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding, shutdown path: shutdown() deletes the registered
    # files through the same helper — a changed topology must keep
    # them on disk (the registry is still cleared).
    meta = _call(service, "host.desktop.screenshot", {"window_id": 1})["screenshot"]
    assert isinstance(meta, dict)
    path = config.screenshots_dir / str(meta["path"])
    assert path.is_file()
    _mount_bindings_for(monkeypatch, config.screenshots_dir.resolve())
    service.shutdown()
    assert path.is_file()
    assert service._screenshots == {}


def test_shutdown_waits_for_inflight_recovery_spawn(config: DesktopConfig, wayland: None) -> None:
    # DOT [FINDING] 2026-12-03 16:51 (P2, shutdown recovery): the
    # recovery spawn starts outside the lifecycle check — shutdown()
    # could return between the registration and the spawn, and the
    # process then starts after shutdown returned. shutdown() must
    # wait for the reserved spawn to settle (started AND stopped)
    # before returning.
    backend = _UncancellableSpawnBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            service._record_cancelled_call(
                "host.desktop.click_at",
                {"window_id": 1, "app_id": EDITOR_APP_ID},
                "owner",
                "run-1",
            )
            outcome["done"] = True
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert backend.spawn_started.wait(timeout=10.0)
    thread, done = _shutdown_in_thread(service)
    time.sleep(0.5)
    try:
        assert not done.is_set(), "shutdown() returned while a spawn was still in flight"
    finally:
        backend.spawn_release.set()
    assert done.wait(timeout=10.0)
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    # The process DID start (this is a wait, not a pre-fork cancel)
    # and it is stopped before shutdown() returned.
    assert backend.spawn_count == 1
    assert backend.stopped is True
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    assert outcome.get("done") is True


def test_shutdown_waits_for_inflight_doctor_spawn(config: DesktopConfig, wayland: None) -> None:
    # Same finding, doctor path: it has the same shape (check +
    # register under the lock, spawn outside it) and the same window
    # — a probe whose spawn is in flight when shutdown lands must
    # settle before shutdown() returns.
    backend = _UncancellableSpawnBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    outcome: dict[str, object] = {}

    def run_probe() -> None:
        try:
            outcome["available"] = service.probe()
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    worker = threading.Thread(target=run_probe, daemon=True)
    worker.start()
    assert backend.spawn_started.wait(timeout=10.0)
    thread, done = _shutdown_in_thread(service)
    time.sleep(0.5)
    try:
        assert not done.is_set(), "shutdown() returned while a spawn was still in flight"
    finally:
        backend.spawn_release.set()
    assert done.wait(timeout=10.0)
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert backend.spawn_count == 1
    assert backend.stopped is True
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    assert outcome.get("available") is False


def test_shutdown_waits_for_inflight_control_spawn(config: DesktopConfig, wayland: None) -> None:
    # Same finding, _backend_for path: same reserve → spawn → publish
    # shape, same window — a control fetch whose spawn is in flight
    # when shutdown lands must settle (publish refused, backend
    # stopped) before shutdown() returns.
    backend = _UncancellableSpawnBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    outcome: dict[str, object] = {}

    def run_fetch() -> None:
        try:
            outcome["backend"] = service._backend_for("owner", "run-9", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    worker = threading.Thread(target=run_fetch, daemon=True)
    worker.start()
    assert backend.spawn_started.wait(timeout=10.0)
    thread, done = _shutdown_in_thread(service)
    time.sleep(0.5)
    try:
        assert not done.is_set(), "shutdown() returned while a spawn was still in flight"
    finally:
        backend.spawn_release.set()
    assert done.wait(timeout=10.0)
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert backend.spawn_count == 1
    assert backend.stopped is True
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    error = outcome.get("error")
    assert isinstance(error, DesktopError)
    assert error.code == "desktop_unavailable"


def test_shutdown_returns_promptly_without_inflight_spawn(
    service: HostDesktopService,
) -> None:
    # No-regression guard for the wait: with no spawn in flight,
    # shutdown() must return at once, not wait out any timeout.
    started = time.monotonic()
    service.shutdown()
    assert time.monotonic() - started < 2.0


# --- DOT [FINDING] 2026-12-03 17:22, wave-10 residuals round 2 (red first) ---


def _plant_service_screenshot(subdir: Path, *, suffix: str = ".jpg", stale: bool = True) -> Path:
    """Write a file exactly as _store_screenshot would: the service's
    filename scheme (uuid4 hex + suffix), mode 0600, valid image magic,
    owned by this UID. Since DOT [FINDING] 2026-12-03 17:49 the
    startup GC deletes no unregistered file — these markers only
    describe a file, they do not prove SlavikAI created it — so the
    helper plants the hardest case: a file that looks exactly like
    ours and must still survive the GC.
    """
    name = f"{uuid.uuid4().hex}{suffix}"
    path = subdir / name
    magic = b"\x89PNG\r\n\x1a\n" if suffix == ".png" else b"\xff\xd8\xff\xe0"
    path.write_bytes(magic + b"fake-image-bytes")
    os.chmod(path, 0o600)
    if stale:
        old_mtime = time.time() - SCREENSHOT_TTL_S - 60.0
        os.utime(path, (old_mtime, old_mtime))
    return path


def test_startup_gc_deletes_no_unregistered_files(
    config: DesktopConfig,
) -> None:
    """DOT [FINDING] 2026-12-03 17:49 (P1, startup GC — the same P1 as
    17:22): the 17:22 identity conjunction (service filename scheme,
    mode 0600, this UID, valid image magic, same device, stale) only
    describes a file — a foreign screenshot of the same user can
    match it without deliberate forgery — so the GC deletes NO
    previous-run file: without a trusted creation record, even the
    genuine service-shaped stale file stays. Only registered files
    are cleaned, at TTL eviction and shutdown.
    """
    subdir = config.screenshots_dir / "desktop-screenshots"
    subdir.mkdir(parents=True, exist_ok=True)
    old_mtime = time.time() - SCREENSHOT_TTL_S - 60.0

    def _plant(name: str, data: bytes, mode: int = 0o600) -> Path:
        path = subdir / name
        path.write_bytes(data)
        os.chmod(path, mode)
        os.utime(path, (old_mtime, old_mtime))
        return path

    jpeg = b"\xff\xd8\xff\xe0" + b"fake-image-bytes"
    # Foreign shapes: each fails exactly one identity marker.
    wrong_name = _plant("photo.jpg", jpeg)  # not the uuid scheme
    wrong_mode = _plant(f"{uuid.uuid4().hex}.jpg", jpeg, mode=0o644)
    wrong_magic = _plant(f"{uuid.uuid4().hex}.jpg", b"not-an-image")
    wrong_suffix = _plant(f"{uuid.uuid4().hex}.JPG", jpeg)  # uppercase suffix
    wrong_ext = _plant(f"{uuid.uuid4().hex}.txt", jpeg)
    target = subdir / f"{uuid.uuid4().hex}.jpg"
    os.symlink(subdir / "photo.jpg", target)  # symlink: never followed
    os.utime(target, (old_mtime, old_mtime), follow_symlinks=False)
    # Genuine service file: all 17:22 markers present, stale — it
    # survives too now: the markers do not prove SlavikAI created it.
    genuine = _plant_service_screenshot(subdir, suffix=".jpg", stale=True)
    # Fresh genuine file: kept on age, not on identity.
    fresh = _plant_service_screenshot(subdir, suffix=".png", stale=False)
    HostDesktopService(
        config, backend_factory=lambda: FakeBackend(), effect_emitter=EffectEmitter()
    )
    for path in (wrong_name, wrong_mode, wrong_magic, wrong_suffix, wrong_ext):
        assert path.exists(), f"foreign file was deleted: {path.name}"
    assert target.is_symlink(), "symlink must not be deleted"
    assert (subdir / "photo.jpg").exists()
    assert genuine.exists(), "genuine stale service file must not be deleted either"
    assert fresh.exists(), "fresh service file must be kept"


def test_failed_write_cleanup_keeps_replaced_file(
    service: HostDesktopService,
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same finding, failed-write path: _store_screenshot unlinked the
    path unconditionally after a failed write — but the file at that
    path is only provably ours while its (device, inode) still match
    the file this call created with O_EXCL. A same-UID actor replacing
    it between the create and the cleanup must keep its file.
    """
    shot = {
        "width": 1280,
        "height": 720,
        "coordinate_width": 2560,
        "coordinate_height": 1440,
        "scale": 0.5,
        "mime_type": "image/jpeg",
    }
    replaced: dict[str, object] = {}

    def _replacing_fdopen(fd: int, *args: object, **kwargs: object) -> object:
        # Replace the just-created file, then fail the write.
        path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        os.unlink(path)
        path.write_bytes(b"someone-elses-file")
        replaced["path"] = path
        raise OSError("simulated write failure")

    monkeypatch.setattr(os, "fdopen", _replacing_fdopen)
    # Codex #213 wave 18, P2 4804371028: the failed write used to
    # re-raise the original OSError after cleanup; the cleanup is
    # unchanged, but the error is now a request-bound screenshot_failed
    # (matched on the code, not the message — str(DesktopError) is the
    # stable message, "screenshot write failed", per DOT [FINDING]
    # 2026-12-04 21:48).
    with pytest.raises(DesktopError) as excinfo:
        service._store_screenshot(shot, data=b"\xff\xd8\xff\xe0data", target_window_id=1)
    assert excinfo.value.code == "screenshot_failed"
    assert isinstance(replaced.get("path"), Path)
    assert replaced["path"].read_bytes() == b"someone-elses-file"


def test_backend_for_spawn_cancelled_before_fork(
    config: DesktopConfig, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DOT [FINDING] 2026-12-03 17:22 (P2, shutdown recovery): the
    _backend_for spawn had no shutdown-reachable registration — its
    backend was created by the factory but published nowhere, so
    shutdown() could not stop it before the fork, and the spawn could
    start a process after shutdown() returned. The pre-spawn backend
    is now registered at reservation time, shutdown() stops it, and
    spawn() refuses a stopped backend before exec — so no process
    starts after shutdown() returns.
    """
    monkeypatch.setattr("host_bridge.desktop._SHUTDOWN_SPAWN_SETTLE_TIMEOUT_S", 2.0)
    backend = _BlockingSpawnBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    outcome: dict[str, object] = {}

    def run_fetch() -> None:
        try:
            outcome["backend"] = service._backend_for("owner", "run-9", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    worker = threading.Thread(target=run_fetch, daemon=True)
    worker.start()
    assert backend.spawn_started.wait(timeout=10.0)
    started = time.monotonic()
    try:
        service.shutdown()
    finally:
        # Red-run cleanup: on the unfixed code the spawn stays blocked
        # (shutdown never stopped it) — release it so the worker dies.
        backend.spawn_release.set()
    elapsed = time.monotonic() - started
    assert elapsed < 10.0, "shutdown() must not wait out the settle timeout"
    assert service._shutdown_spawns_settled is True
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    assert backend.spawn_count == 0, "stopped before the fork: no process"
    error = outcome.get("error")
    assert isinstance(error, DesktopError)
    assert error.code == "desktop_unavailable"


def test_shutdown_waits_for_in_flight_backend_stop(config: DesktopConfig, wayland: None) -> None:
    # Codex #213 wave 18, P2 4804371015 (shutdown level): a timeout had
    # already started _kill_tree on the run's backend when shutdown()
    # ran — the second stop() saw proc=None and returned at once, so
    # shutdown() could return (and the daemon exit) while the CUL
    # process was still alive and the first stop still killing it.
    # shutdown() now returns only after the in-flight kill finishes
    # and the process is dead.
    child_src = (
        "import os, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "os.write(int(sys.argv[1]), b'R'); time.sleep(120)"
    )
    backend = CulMcpBackend(config)
    rfd, wfd = os.pipe()
    proc = subprocess.Popen(
        [sys.executable, "-c", child_src, str(wfd)],
        start_new_session=True,
        pass_fds=(wfd,),
    )
    os.close(wfd)
    try:
        assert os.read(rfd, 1) == b"R", "child did not signal readiness"
        os.close(rfd)
        assert proc.poll() is None, "child died before the test"
        backend._proc = proc  # type: ignore[assignment]
        service = HostDesktopService(
            config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
        )
        service._backends[("owner", "run-1")] = backend

        done = threading.Event()

        def first_stop() -> None:
            backend.stop()
            done.set()

        started = time.monotonic()
        worker = threading.Thread(target=first_stop, daemon=True)
        worker.start()
        while backend._proc is not None and time.monotonic() - started < 5.0:
            time.sleep(0.01)
        assert backend._proc is None, "first stop did not claim _proc"
        # shutdown() is the second, concurrent stop — it must wait for
        # the in-flight kill instead of returning with a live process.
        service.shutdown()
        elapsed = time.monotonic() - started
        assert elapsed > 2.0, "shutdown() returned without waiting for the kill"
        assert proc.poll() is not None, "child still alive after shutdown()"
        assert done.wait(timeout=10.0), "first stop never finished"
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert backend.stopped
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=5.0)


def test_shutdown_records_spawn_wait_timeout(
    config: DesktopConfig, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same finding, claim v16: shutdown() ignored the Event.wait()
    result — a 48 s expiry and real completion were indistinguishable,
    so the unconditional "no CUL process can start after shutdown()
    returns" was not proven. The wait outcome is distinguished in code
    and visible (health reports it): a spawn still in flight past the
    (here shortened) timeout records False, and the late-settling
    spawn is still stopped.
    """
    monkeypatch.setattr("host_bridge.desktop._SHUTDOWN_SPAWN_SETTLE_TIMEOUT_S", 0.5)
    backend = _UncancellableSpawnBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            service._record_cancelled_call(
                "host.desktop.click_at",
                {"window_id": 1, "app_id": EDITOR_APP_ID},
                "owner",
                "run-1",
            )
            outcome["done"] = True
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert backend.spawn_started.wait(timeout=10.0)
    started = time.monotonic()
    try:
        service.shutdown()
    finally:
        backend.spawn_release.set()
    elapsed = time.monotonic() - started
    assert elapsed < 10.0, "bounded wait, not the full 48 s"
    assert service._shutdown_spawns_settled is False
    assert service.health()["shutdown_spawns_settled"] is False
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    assert backend.stopped is True
    assert outcome.get("done") is True


# --- Codex #213 fix-pass wave 11 (red first; fixes land after) ------------


def test_click_refuses_unscoped_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Codex #213 wave 11, P1 4787993784: _read_app_state stored the
    # tree_scoped flag but no control path checked it — click resolved
    # element_index against whatever tree _pre_dispatch returned. A tree
    # the backend does not scope to the requested window is refused
    # before dispatch now (typed error, no dispatch).
    fake.tree_scoped = False
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_set_text_refuses_unscoped_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Same finding, same class as click: set_text resolves element_index
    # against the pre-dispatch tree — an unscoped tree must refuse
    # before dispatch, not after set_value.
    fake.tree_scoped = False
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.set_text",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5, "text": "new text"},
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "set_value" for entry in fake.calls)


def test_type_text_focused_refuses_unscoped_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding: type_text_focused dispatches on the unique focused
    # node of the pre-dispatch tree.
    fake.tree_scoped = False
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_press_key_refuses_unscoped_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Same finding: press_key dispatches on the unique focused node of
    # the pre-dispatch tree.
    fake.tree_scoped = False
    assert (
        _call_error(
            service,
            "host.desktop.press_key",
            {"window_id": 1, "key": "Enter"},
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "press_key" for entry in fake.calls)


def test_click_at_refuses_unscoped_tree(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding: click_at's point-check reads the pre-dispatch tree
    # (_node_at_point) — an unscoped tree refuses before the point is
    # mapped or any portal click is sent.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.tree_scoped = False
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {
                "window_id": 1,
                "screenshot_id": meta["screenshot_id"],
                "x": 100,
                "y": 100,
            },
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_activate_window_refuses_unscoped_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, choke-point sweep: activate_window dispatches no
    # node index, but it is a control dispatch through _pre_dispatch —
    # an unscoped tree refuses it too, like the other five branches.
    fake.tree_scoped = False
    assert (
        _call_error(service, "host.desktop.activate_window", {"window_id": 1}) == "tree_not_scoped"
    )
    assert not any(entry[0] == "activate_window" for entry in fake.calls)


def test_observe_returns_unscoped_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Reads are unaffected by the refusal: an unscoped tree is still
    # returned for observe (the finding explicitly allows unscoped
    # trees for read).
    fake.tree_scoped = False
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert observed["tree_scoped"] is False
    assert observed["nodes"]


def test_click_at_visual_only_unscoped_tree_still_clicks(
    scoped_service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # Boundary of the tree_not_scoped refusal: with NO content tree
    # there is no tree-based check to be wrong, so tree_not_scoped
    # does not apply — but the visual-only click still needs the
    # caller assertion (E03-T10 slice C2), passed here, because the
    # password status of the point is unverifiable without a tree.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    fake.tree_scoped = False
    meta = _screenshot(scoped_service, full_screen=True)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 100,
            "y": 100,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True


def test_click_dispatches_with_scoped_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Positive control: tree_scoped=True (the default) dispatches as before.
    fake.tree_scoped = True
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert result["verified"] is True
    assert any(entry[0] == "click_element" for entry in fake.calls)


def test_type_text_focused_unverified_when_focus_moves_to_matching_node(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 11, P1 4787993793: _typed_text_confirmed checked
    # only the CURRENT focused node — if focus moved after dispatch to
    # another editable node already holding the expected text, ignored
    # input confirmed verified: true with a finalized effect. The
    # confirmation is bound to the pre-call focused node now
    # (object_ref, index fallback for ref-less backends, as
    # _key_confirmed does).
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("editable",),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello",
            caret_offset=5,
            object_ref=":1.1/org/test/text-5",
        ),
        TreeNode(
            index=6,
            role="text",
            name="Second",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="hello world",
            caret_offset=11,
            object_ref=":1.1/org/test/text-6",
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
            object_ref=":1.1/org/test/menubar-7",
        ),
    ]
    result = _call(service, "host.desktop.type_text_focused", {"window_id": 1, "text": " world"})
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_type_text_focused_unverified_when_focus_moves_without_refs(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, ref-less backends: no object_ref anywhere — with
    # the index fallback gone (DOT 19:18, ref-only) there is no stable
    # match at all, so the result stays UNVERIFIED.
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello",
            caret_offset=5,
        ),
        TreeNode(
            index=6,
            role="text",
            name="Second",
            states=("editable",),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="second",
            caret_offset=2,
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
        ),
    ]
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("editable",),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello",
            caret_offset=5,
        ),
        TreeNode(
            index=6,
            role="text",
            name="Second",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="hello world",
            caret_offset=11,
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
        ),
    ]
    result = _call(service, "host.desktop.type_text_focused", {"window_id": 1, "text": " world"})
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_type_text_focused_unverified_when_focus_stays_without_refs(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 19:18 (P1 follow-up): the index fallback
    # is gone — _typed_text_confirmed is ref-only now. A ref-less
    # backend offers no stable identity, so type_text can never confirm
    # from it: even when focus stays on the original node and its text
    # becomes the expected text, the result stays UNVERIFIED (never
    # no_effect — the input was sent).
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello",
            caret_offset=5,
        ),
        TreeNode(
            index=6,
            role="text",
            name="Second",
            states=("editable",),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="second",
            caret_offset=2,
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
        ),
    ]
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello world",
            caret_offset=11,
        ),
        TreeNode(
            index=6,
            role="text",
            name="Second",
            states=("editable",),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="second",
            caret_offset=2,
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
        ),
    ]
    result = _call(service, "host.desktop.type_text_focused", {"window_id": 1, "text": " world"})
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_stop_prunes_expired_marks_for_dead_runs(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Codex #213 wave 11, P2 4787993801: every stop added a mark but an
    # expired entry was deleted only on a same-key lookup — with unique
    # run IDs a long-lived daemon accumulated marks without limit past
    # the 600 s TTL. Expired marks with no live backend or pending
    # spawn are pruned on STOP now (mirror of the process service's
    # _prune_stopped_marks_locked).
    monkeypatch.setattr("host_bridge.desktop.STOPPED_RUN_MARK_TTL_S", 0.0)
    service.stop_run("owner", "run-1")
    service.stop_run("owner", "run-2")
    service.stop_run("owner", "run-3")
    assert list(service._stopped_runs) == [("owner", "run-3")]


def test_mark_run_stopped_prunes_expired_marks(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same finding, second insert site: _mark_run_stopped (window-changed
    # paths) prunes at insert too, so neither creation path can grow
    # the dict without bound.
    monkeypatch.setattr("host_bridge.desktop.STOPPED_RUN_MARK_TTL_S", 0.0)
    service._mark_run_stopped("owner", "run-1")
    service._mark_run_stopped("owner", "run-2")
    assert list(service._stopped_runs) == [("owner", "run-2")]


def test_stop_keeps_mark_for_run_with_live_backend(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression guard (wave-10 P1 4786068858): a stopped run WITH a live
    # backend keeps its mark past TTL — the prune drops only marks with
    # no run-bound resource left (same condition as
    # _is_run_stopped_locked). The second observe re-creates the run's
    # backend (reads keep working on a stopped run by design, wave 4).
    monkeypatch.setattr("host_bridge.desktop.STOPPED_RUN_MARK_TTL_S", 0.0)
    _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    service.stop_run("owner", "run-1")
    _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    service.stop_run("owner", "run-2")
    assert ("owner", "run-1") in service._stopped_runs
    assert ("owner", "run-2") in service._stopped_runs
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_stop_keeps_mark_for_run_with_pending_spawn(
    config: DesktopConfig,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Regression guard: same live-resource rule for a spawn in flight —
    # _pending_spawns holds the run, so the prune must not drop its
    # mark. The spawn settles after the stops (Phase 3 refuses the
    # publish for the stopped run, run_stopped).
    monkeypatch.setattr("host_bridge.desktop.STOPPED_RUN_MARK_TTL_S", 0.0)
    backend = _BlockingSpawnBackend()
    service = HostDesktopService(
        config, backend_factory=lambda: backend, effect_emitter=EffectEmitter()
    )
    outcome: dict[str, object] = {}

    def run_fetch() -> None:
        try:
            outcome["backend"] = service._backend_for("owner", "run-1", for_control=True)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    worker = threading.Thread(target=run_fetch, daemon=True)
    worker.start()
    assert backend.spawn_started.wait(timeout=10.0)
    service.stop_run("owner", "run-1")
    service.stop_run("owner", "run-2")
    assert ("owner", "run-1") in service._stopped_runs
    backend.spawn_release.set()
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    # No run_stopped expected here: TTL 0.0 expired the mark before
    # Phase 3, and Phase 3 discards the pending reservation before the
    # stopped re-check — so the expired mark no longer refuses and the
    # spawn publishes. That is the documented expiry semantic (after
    # expiry the run may be started again); the guard above — the mark
    # surviving the prune while the spawn was pending — is what this
    # test pins.
    assert outcome.get("backend") is backend


# --- DOT [FINDING] 2026-12-03 19:18 follow-up to wave 11 (red first) ------


def _chrome_only_nodes(*, focused_menu_item: bool = False) -> list[TreeNode]:
    # Chrome-only tree (has_tree=False): frame + menu item, no content
    # controls, no object_refs — the accessibility-off shape, and the
    # shape an unscoped tree can take. The menu item carries a
    # click-equivalent action so the old code would actually dispatch a
    # click on it (without the action the old code refuses with
    # no_atspi_action and the red would be a wrong-error red, not a
    # dispatch red).
    states = ("focused",) if focused_menu_item else ()
    return [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
        ),
        TreeNode(
            index=7,
            role="menu item",
            name="File",
            states=states,
            bounds={"x": 0, "y": 0, "width": 200, "height": 30},
            actions=("click",),
        ),
    ]


def test_click_refuses_unscoped_chrome_only_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 19:18 (P1, window boundary): the wave-11
    # gate applied only when has_tree — but has_tree=False means
    # chrome-only nodes, not no nodes. click resolved element_index
    # against those nodes, and with no object_refs anywhere the
    # _check_element_identity guard is skipped (observed ref None), so
    # the old code DISPATCHED a click on a node from an unscoped tree.
    # Scope is required wherever control uses nodes, regardless of
    # has_tree.
    fake.tree_nodes = _chrome_only_nodes()
    fake.tree_scoped = False
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 7},
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_press_key_refuses_unscoped_chrome_only_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding: press_key dispatches on the unique focused node of
    # the pre-dispatch tree and has no editable check to save it — a
    # focused chrome node in an unscoped tree passed the password check
    # and the key went out. The old code refused, but with the wrong
    # error (press_key_requires_tree, the has_tree refusal) instead of
    # the scope refusal; the scope gate must fire first.
    fake.tree_nodes = _chrome_only_nodes(focused_menu_item=True)
    fake.tree_scoped = False
    assert (
        _call_error(
            service,
            "host.desktop.press_key",
            {"window_id": 1, "key": "Enter"},
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "press_key" for entry in fake.calls)


def test_set_text_refuses_unscoped_chrome_only_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding: set_text resolves element_index against the
    # pre-dispatch tree. The old code refused, but with the wrong error
    # (invalid_params from the editable check — a chrome node is not
    # editable) instead of the scope refusal; the scope gate must fire
    # first, before any node-based check.
    fake.tree_nodes = _chrome_only_nodes()
    fake.tree_scoped = False
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.set_text",
            {"snapshot_id": observed["snapshot_id"], "element_index": 7, "text": "new text"},
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "set_value" for entry in fake.calls)


def test_type_text_focused_refuses_unscoped_chrome_only_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding: type_text_focused dispatches on the unique focused
    # node of the pre-dispatch tree. The old code refused, but with the
    # wrong error (type_text_requires_tree, the has_tree refusal)
    # instead of the scope refusal; the scope gate must fire first.
    fake.tree_nodes = _chrome_only_nodes(focused_menu_item=True)
    fake.tree_scoped = False
    assert (
        _call_error(
            service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "x"},
        )
        == "tree_not_scoped"
    )
    assert not any(entry[0] == "type_text_focused" for entry in fake.calls)


def test_click_dispatches_on_scoped_chrome_only_tree(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Positive control (guard, passes on the old code too): a SCOPED
    # chrome-only tree still dispatches — the gate refuses unscoped
    # trees, not chrome-only ones.
    fake.tree_nodes = _chrome_only_nodes()
    fake.tree_scoped = True
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 7},
    )
    assert result["ok"] is True
    assert any(entry[0] == "click_element" for entry in fake.calls)


def test_click_unverified_when_reobservation_tree_unscoped(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 19:18 (P1, window boundary, second
    # half): _reobserve confirmed target disappearance from whatever
    # tree the fresh read returned. Here the target disappears AND the
    # post-action tree is unscoped — disappearance in an unscoped tree
    # proves nothing about the requested window, so the effect stays
    # UNVERIFIED (never no_effect — the click was sent). The old code
    # confirmed verified: true from the disappearance alone.
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [node for node in _tree_nodes() if node.index != 5]
    fake.after_action_tree_scoped = False
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


def test_activate_window_confirms_when_reobservation_tree_unscoped(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Guard (passes on the old code too): activate_window's
    # re-observation check consults no nodes (window focus only), so
    # the _reobserve scope cutoff must not block it — an unscoped
    # post-action tree still confirms the activation.
    fake.after_action_tree_scoped = False
    result = _call(service, "host.desktop.activate_window", {"window_id": 1})
    assert result["verified"] is True


def test_type_text_focused_unverified_when_post_tree_refs_missing(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT [FINDING] 2026-12-03 19:18 (P1, text confirmation):
    # _typed_text_confirmed fell back to the positional index when no
    # stable ref was available — the same proof defect already removed
    # from click_at (DOT 15:29). Here the pre-call node HAS a ref, but
    # the post-action tree carries no refs at all and the node at the
    # pre-call index holds exactly the expected text: the old code
    # confirmed via the index fallback, but without a stable match the
    # result stays UNVERIFIED (never no_effect — the input was sent).
    fake.after_action_tree = [
        TreeNode(
            index=0,
            role="frame",
            name="Text Editor",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
        ),
        TreeNode(
            index=5,
            role="text",
            name="Text",
            states=("editable",),
            bounds={"x": 100, "y": 100, "width": 2000, "height": 1200},
            text="hello world",
            caret_offset=11,
        ),
        TreeNode(
            index=6,
            role="text",
            name="Second",
            states=("focused", "editable"),
            bounds={"x": 100, "y": 800, "width": 2000, "height": 400},
            text="second",
            caret_offset=2,
        ),
        TreeNode(
            index=7,
            role="menu bar",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 30},
        ),
    ]
    result = _call(service, "host.desktop.type_text_focused", {"window_id": 1, "text": " world"})
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result


# --- Codex #213 wave 12, P2 4790338034: the request token must reach the
# desktop availability check. The daemon ran _desktop_availability()
# (and through it _doctor_cached) WITHOUT a token before every handler,
# so a stale doctor cache cost up to 30 s spawn + 60 s doctor against a
# 30 s observe deadline — bypassing the wave-8 fix inside health().


def test_observe_availability_threads_request_token_to_doctor_probe(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # The availability check must hand the request token to the probe:
    # the spawn handshake gets the request token and the doctor token
    # is capped by the request deadline — not the bare 60 s budget.
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    seen_doctor_tokens: list[CancelToken | None] = []
    orig_doctor = FakeBackend.doctor

    def capturing_doctor(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> dict[str, object]:
        seen_doctor_tokens.append(token)
        return orig_doctor(self, token=token)

    monkeypatch.setattr(FakeBackend, "doctor", capturing_doctor)
    token = CancelToken(deadline=time.monotonic() + 5.0, request_id="test-1")
    assert service.is_observe_available(token=token) is True
    assert len(seen_doctor_tokens) == 1
    doctor_token = seen_doctor_tokens[0]
    assert doctor_token is not None
    assert doctor_token is not token
    assert 0.0 < doctor_token.remaining_s <= 5.0
    # The spawn handshake is the other leg: it gets the request token.
    assert fake.spawn_tokens == [token]


def test_observe_availability_waiter_bounded_by_request_deadline(
    config: DesktopConfig,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # Waiter path: a caller that finds a probe already running must wait
    # at most the remaining request deadline — not the old 60 s waiter
    # timeout — when it asks through is_observe_available(token=...).
    service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    started = threading.Event()
    orig_doctor = FakeBackend.doctor

    def blocking_doctor(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> dict[str, object]:
        started.set()
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if token is not None and token.cancelled:
                raise RequestTimeoutError(request_id=token.request_id)
            time.sleep(0.05)
        return orig_doctor(self, token=token)

    monkeypatch.setattr(FakeBackend, "doctor", blocking_doctor)
    outcomes: list[dict[str, object]] = [{}, {}]

    def run_health(i: int) -> None:
        try:
            token = CancelToken(deadline=time.monotonic() + 10.0, request_id="test-1")
            outcomes[i]["result"] = service.health(token=token)  # type: ignore[assignment]
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes[i]["error"] = exc

    def run_availability(i: int) -> None:
        try:
            token = CancelToken(deadline=time.monotonic() + 5.0, request_id="test-1")
            outcomes[i]["result"] = service.is_observe_available(token=token)  # type: ignore[assignment]
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcomes[i]["error"] = exc

    t1 = threading.Thread(target=run_health, args=(0,), daemon=True)
    t1.start()
    assert started.wait(timeout=10.0)
    t2 = threading.Thread(target=run_availability, args=(1,), daemon=True)
    t2.start()
    started_t = time.monotonic()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    elapsed = time.monotonic() - started_t
    assert not t1.is_alive() and not t2.is_alive()
    # Both callers are back within the request budgets, not after the
    # old 60 s waiter timeout (the hung probe outlives them both).
    assert elapsed < 12.0, f"doctor probe outlived the request deadline ({elapsed:.1f}s)"
    assert outcomes[0]["result"]["available"] is False  # type: ignore[index]
    assert outcomes[1]["result"] is False  # type: ignore[index]


# --- Codex #213 wave 12, P2 4790338042: drop a stopped backend before
# re-reading. After a read timeout _call() kills the CUL tree and the
# backend is terminal, but the object stayed in _backends — every later
# read of the run got run_stopped from _ensure_live(), and every refusal
# refreshed _backend_last_used, so idle reap / LRU eviction never fired.
# Phase 1 of _backend_for now drops a stopped cached backend (and its
# last-used entry) and respawns; control on a stopped run still refuses
# first and never gets a fresh backend.


def _refuse_when_stopped(fake: FakeBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model the real CulMcpBackend._ensure_live on the fake: a stopped
    backend refuses every call with run_stopped (the real backend kills
    its tree on timeout and never serves again)."""
    orig_get_app_state = FakeBackend.get_app_state
    orig_list_windows = FakeBackend.list_windows

    def guarded_get_app_state(
        self: FakeBackend,
        *,
        app_id: str | None = None,
        pid: int | None = None,
        window_id: int | None = None,
        include_screenshot: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        if self.stopped:
            raise DesktopError(
                "run_stopped",
                "CUL subprocess is stopped; spawn a fresh backend for a new run",
            )
        return orig_get_app_state(
            self,
            app_id=app_id,
            pid=pid,
            window_id=window_id,
            include_screenshot=include_screenshot,
            token=token,
        )

    def guarded_list_windows(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> list[WindowInfo]:
        if self.stopped:
            raise DesktopError(
                "run_stopped",
                "CUL subprocess is stopped; spawn a fresh backend for a new run",
            )
        return orig_list_windows(self, token=token)

    monkeypatch.setattr(FakeBackend, "get_app_state", guarded_get_app_state)
    monkeypatch.setattr(FakeBackend, "list_windows", guarded_list_windows)


def test_list_windows_replaces_stopped_backend_after_read_timeout(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One timed-out read kills the backend; the next read of the same run
    # must get a FRESH backend, not run_stopped forever — and the
    # replacement is published, so a further read reuses it.
    _refuse_when_stopped(fake, monkeypatch)
    result = _call(service, "host.desktop.list_windows", {})
    assert result["count"] == 1
    assert fake.spawn_count == 1
    # The read timeout killed the tree (real CulMcpBackend._call sets
    # _stopped and clears _proc; the fake models it with stopped=True).
    fake.stopped = True
    result = _call(service, "host.desktop.list_windows", {})
    assert result["count"] == 1
    assert fake.spawn_count == 2
    result = _call(service, "host.desktop.list_windows", {})
    assert result["count"] == 1
    assert fake.spawn_count == 2


def test_observe_replaces_stopped_backend_after_read_timeout(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same wedge, observe path: a dead backend must not wedge the run's
    # reads — the next observe respawns and reads the fresh tree.
    _refuse_when_stopped(fake, monkeypatch)
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert result["snapshot_id"] is not None
    assert fake.spawn_count == 1
    fake.stopped = True
    result = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert result["snapshot_id"] is not None
    assert fake.spawn_count == 2


def test_backend_for_drops_stopped_backend_without_refreshing_last_used(
    config: DesktopConfig, fake: FakeBackend, wayland: None
) -> None:
    # The drop must not refresh _backend_last_used: a fetch that only
    # drops a dead backend (and then fails to spawn) leaves no fresh
    # last-used behind, so idle reap still fires after the TTL when
    # reads stop. Direct _backend_for check with a failing factory.
    def failing_factory() -> FakeBackend:
        raise DesktopError("desktop_unavailable", "spawn failed in test")

    service = HostDesktopService(
        config, backend_factory=failing_factory, effect_emitter=EffectEmitter()
    )
    run_key = ("owner", "run-1")
    fake.stopped = True
    service._backends[run_key] = fake
    service._backend_last_used[run_key] = time.monotonic() - 700.0
    with pytest.raises(DesktopError) as excinfo:
        service._backend_for("owner", "run-1")
    assert excinfo.value.code == "desktop_unavailable"
    assert run_key not in service._backends
    assert run_key not in service._backend_last_used


def test_control_fetch_on_stopped_run_with_dead_backend_still_refuses(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Guard: the replacement never revives control for a stopped run.
    # The stop mark lands first; a read fetch then publishes a backend
    # (read publish has no stopped re-check by design — wave 4); that
    # backend dies; a control fetch must still refuse run_stopped and
    # must NOT spawn a fresh backend for control.
    _refuse_when_stopped(fake, monkeypatch)
    assert service.stop_run("owner", "run-1") is None
    result = _call(service, "host.desktop.list_windows", {})
    assert result["count"] == 1
    assert fake.spawn_count == 1
    fake.stopped = True
    with pytest.raises(DesktopError) as excinfo:
        service._backend_for("owner", "run-1", for_control=True)
    assert excinfo.value.code == "run_stopped"
    assert fake.spawn_count == 1


def test_dropped_stopped_backend_refreshes_stop_mark_by_full_ttl(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # DOT [FINDING] 2026-12-03 22:05 (P1): the wave-12 drop branch deleted
    # a stopped backend without refreshing the STOP-mark, while reap/evict
    # refresh it by a full TTL when they drop the last run-bound resource
    # of a stopped run. If the replacement never happens, the mark would
    # expire on its original deadline and stop blocking input. The drop
    # must apply the same rule: refresh the EXISTING mark at drop time.
    monkeypatch.setattr("host_bridge.desktop.STOPPED_RUN_MARK_TTL_S", 5.0)
    _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    service.stop_run("owner", "run-1")
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert fake.spawn_count == 2
    time.sleep(2.5)
    # The read timeout killed the tree; the next read drops the dead
    # backend (and refreshes the mark) and respawns.
    fake.stopped = True
    result = _call(service, "host.desktop.list_windows", {})
    assert result["count"] == 1
    assert fake.spawn_count == 3
    # The mark was refreshed at the drop: it must outlive its original
    # expiry (stop + 5 s) by a full TTL.
    run_key = ("owner", "run-1")
    assert service._stopped_runs[run_key] > time.monotonic() + 4.0
    time.sleep(2.6)
    # Original expiry has passed; the control call must still refuse
    # instead of spawning a fresh backend for the stopped run.
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "run_stopped"
    )
    assert not [call for call in fake.calls if call[0] == "click_element"]


def test_dropped_stopped_backend_of_unstopped_run_creates_no_mark(
    service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    wayland: None,
) -> None:
    # DOT [FINDING] 2026-12-03 22:05 (P1): the refresh applies only to an
    # EXISTING mark — a stopped backend can exist for a run that was
    # never stopped (a read timeout), and dropping it must not create a
    # mark that would wrongly ban a live run.
    _refuse_when_stopped(fake, monkeypatch)
    result = _call(service, "host.desktop.list_windows", {})
    assert result["count"] == 1
    assert fake.spawn_count == 1
    fake.stopped = True
    result = _call(service, "host.desktop.list_windows", {})
    assert result["count"] == 1
    assert fake.spawn_count == 2
    run_key = ("owner", "run-1")
    assert run_key not in service._stopped_runs
    # Control is still allowed on the live run: the fetch returns the
    # fresh backend instead of refusing.
    assert service._backend_for("owner", "run-1", for_control=True) is fake


def test_failed_replacement_after_drop_still_refreshes_stop_mark(
    config: DesktopConfig, fake: FakeBackend, wayland: None
) -> None:
    # DOT [FINDING] 2026-12-03 22:05 (P1): the refresh happens AT DROP
    # time, not after a successful respawn — if the spawn fails, the ban
    # must still hold for a full TTL. Direct _backend_for check with a
    # failing factory and a mark near expiry.
    def failing_factory() -> FakeBackend:
        raise DesktopError("desktop_unavailable", "spawn failed in test")

    service = HostDesktopService(
        config, backend_factory=failing_factory, effect_emitter=EffectEmitter()
    )
    run_key = ("owner", "run-1")
    fake.stopped = True
    service._backends[run_key] = fake
    service._backend_last_used[run_key] = time.monotonic()
    service._stopped_runs[run_key] = time.monotonic() + 5.0
    with pytest.raises(DesktopError) as excinfo:
        service._backend_for("owner", "run-1")
    assert excinfo.value.code == "desktop_unavailable"
    assert run_key not in service._backends
    assert run_key not in service._backend_last_used
    # The mark was refreshed by a full TTL at drop time even though the
    # replacement spawn failed.
    assert service._stopped_runs[run_key] > time.monotonic() + 590.0


# --- Codex #213 wave 14 fix-pass (DOT DEC-W14-D41-001, strict D4-1) ------


def test_screenshot_refuses_static_overlap(
    service: HostDesktopService, fake: FakeBackend, tmp_path: Path
) -> None:
    # Codex #213 wave 14, P1 4792460302 (class 4, finding A): a STATIC
    # overlap is invisible to the movement refusal — an overlapping
    # window that does not move during the capture still leaves its
    # pixels in the target's rectangle (a portal crop is a rectangle
    # cut from a full-screen capture). A windowed screenshot must not
    # publish the frame.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 200, "y": 200, "width": 500, "height": 400},
            focused=False,
            pid=2345,
        ),
    ]
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "overlapping_window"
    # The frame is refused before _store_screenshot: no file is created.
    shots_dir = tmp_path / "shots"
    assert not shots_dir.exists() or not list(shots_dir.iterdir())


def test_screenshot_publishes_disjoint_windows(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, negative: windows that do not intersect are not an
    # overlap — the frame publishes.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 3000, "y": 0, "width": 800, "height": 600},
            focused=False,
            pid=2345,
        ),
    ]
    result = _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert result["screenshot"]["screenshot_id"]


def test_screenshot_publishes_hidden_overlap(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # A hidden window cannot cover the target's pixels — it is excluded
    # from the overlap check.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 200, "y": 200, "width": 500, "height": 400},
            focused=False,
            hidden=True,
            pid=2345,
        ),
    ]
    result = _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert result["screenshot"]["screenshot_id"]


def test_screenshot_publishes_other_workspace_overlap(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # An overlapping window on another workspace cannot cover the
    # target's pixels on this one — excluded (same-workspace rule,
    # CUL check_point_on_target semantics).
    fake.windows = [
        _window(workspace=0),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 200, "y": 200, "width": 500, "height": 400},
            focused=False,
            pid=2345,
            workspace=2,
        ),
    ]
    result = _call(service, "host.desktop.screenshot", {"window_id": 1})
    assert result["screenshot"]["screenshot_id"]


def test_screenshot_refuses_when_bounds_read_fails(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding, fail-closed: an unreadable window list is not a
    # clean map — the overlap cannot be ruled out, so the windowed
    # frame is refused instead of published view-only.
    def failing_list_windows(
        self: FakeBackend, *, token: CancelToken | None = None
    ) -> list[WindowInfo]:
        raise RuntimeError("list_windows failed")

    monkeypatch.setattr(FakeBackend, "list_windows", failing_list_windows)
    assert _call_error(service, "host.desktop.screenshot", {"window_id": 1}) == "overlapping_window"


def test_windowed_frame_refusal_clean() -> None:
    # DOT [FINDING] P1 post-click, 2026-12-04 01:59 (D4-1): the shared
    # criterion — both sides confirm the frame, so it is publishable.
    target = _window()
    assert _windowed_frame_refusal([target], [target], target_window_id=1, context="test") is None


def test_windowed_frame_refusal_empty_side() -> None:
    # An unreadable window list is not a clean map — either side empty
    # refuses.
    target = _window()
    assert _windowed_frame_refusal([], [target], target_window_id=1, context="test") is not None
    assert _windowed_frame_refusal([target], [], target_window_id=1, context="test") is not None


def test_windowed_frame_refusal_target_absent() -> None:
    # A target absent from either side refuses — it cannot be proven
    # free of an overlap.
    target = _window()
    other = _window(
        window_id=2,
        app_id="org.gnome.Calculator",
        title="Calculator",
        bounds={"x": 3000, "y": 0, "width": 800, "height": 600},
        focused=False,
        pid=2345,
    )
    assert (
        _windowed_frame_refusal([other], [target], target_window_id=1, context="test") is not None
    )
    assert (
        _windowed_frame_refusal([target], [other], target_window_id=1, context="test") is not None
    )


def test_windowed_frame_refusal_target_moved() -> None:
    # Bounds that differ across the capture refuse — the frame cannot
    # be bound to its geometry on both sides.
    pre = _window()
    post = _window(bounds={"x": 10, "y": 0, "width": 2560, "height": 1440})
    assert _windowed_frame_refusal([pre], [post], target_window_id=1, context="test") is not None


def test_windowed_frame_refusal_overlap_either_side() -> None:
    # An overlap on either side refuses (each side against its own
    # target rect — here the bounds agree, so both rects are the same).
    target = _window()
    overlay = _window(
        window_id=2,
        app_id="org.gnome.Calculator",
        title="Calculator",
        bounds={"x": 200, "y": 200, "width": 500, "height": 400},
        focused=False,
        pid=2345,
    )
    assert (
        _windowed_frame_refusal([target, overlay], [target], target_window_id=1, context="test")
        is not None
    )
    assert (
        _windowed_frame_refusal([target], [target, overlay], target_window_id=1, context="test")
        is not None
    )


def test_window_from_raw_keeps_workspace() -> None:
    # Codex #213 wave 14 (class 4, prerequisite E2): the workspace
    # index rides through WindowInfo so the overlap checks can apply
    # the same-workspace rule; < 0 is sticky (on all workspaces).
    base: dict[str, object] = {
        "window_id": 1,
        "app_id": "org.gnome.TextEditor",
        "title": "Untitled 1",
        "bounds": {"x": 0, "y": 0, "width": 800, "height": 600},
        "client_type": "wayland",
        "backend": "atspi",
        "focused": True,
        "hidden": False,
    }
    assert _window_from_raw({**base, "workspace": 0}).workspace == 0
    assert _window_from_raw({**base, "workspace": 2}).workspace == 2
    assert _window_from_raw({**base, "workspace": -1}).workspace == -1
    assert _window_from_raw({**base, "workspace": None}).workspace is None


def test_window_from_raw_workspace_missing_is_none() -> None:
    # A backend that does not report a workspace (older CUL) yields
    # None — the overlap checks then treat it as same-workspace
    # (fail-closed), never as proof of a different workspace.
    raw: dict[str, object] = {
        "window_id": 1,
        "app_id": "org.gnome.TextEditor",
        "title": "Untitled 1",
        "bounds": {"x": 0, "y": 0, "width": 800, "height": 600},
        "client_type": "wayland",
        "backend": "atspi",
        "focused": True,
        "hidden": False,
    }
    assert _window_from_raw(raw).workspace is None


def test_click_at_refuses_point_under_overlay(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 14, P1 4792460302 (class 4, finding A): the bounds
    # checks prove the point is inside the target's fresh bounds, but a
    # static overlay on top of the target is invisible to them — the
    # click would land in the other window. Screen point (400,400) is
    # inside the overlay (200,200,500,400); screenshot pixels are
    # (200,200) at scale 0.5.
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 200, "y": 200, "width": 500, "height": 400},
            focused=False,
            pid=2345,
        ),
    ]
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 200, "y": 200},
        )
        == "overlapping_window"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_dispatches_point_outside_overlay(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, negative: a point outside every other window
    # dispatches as before — the overlay at (200,200,500,400) does not
    # cover screen (1280,720), screenshot pixels (640,360).
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 200, "y": 200, "width": 500, "height": 400},
            focused=False,
            pid=2345,
        ),
    ]
    meta = _screenshot(scoped_service, full_screen=True)
    # The click confirms fast (the caret moves into the text, as in the
    # D4 test) — the assertion is the dispatch itself, not the
    # confirmation mechanics.
    fake.after_action_tree = [
        replace(node, caret_offset=2) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 640, "y": 360},
    )
    assert result["ok"] is True
    click_calls = [entry for entry in fake.calls if entry[0] == "click_at"]
    assert click_calls[-1][1] == {"x": 1280, "y": 720, "window_id": 1}


def test_click_at_refuses_when_window_list_fails(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding, fail-closed: an unverifiable point is not a free
    # point. The overlap read is the module helper (patched here after
    # the screenshot, so _pre_dispatch's own list_windows still works).
    meta = _screenshot(scoped_service, full_screen=True)
    monkeypatch.setattr(
        "host_bridge.desktop._read_capture_windows",
        lambda backend, token: [],
    )
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 200, "y": 200},
        )
        == "overlapping_window"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_post_click_frame_overlapped_is_discarded(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #213 wave 14, P1 4792460302 (class 4, finding A; DOT
    # DEC-W14-D41-001): the audit's E4 (view-only + unclickable) was
    # NOT approved — a view-only frame with foreign pixels is not
    # published. The overlay at (2000,1000,500,400) intersects the
    # target's rect but does NOT cover the click point (1280,720), so
    # the click dispatches; the post-click frame is then DISCARDED
    # and the answer stays honestly unverified (no effect rewritten).
    fake.tree_nodes = _tree_nodes(visual_only=True)
    fake.windows = [
        _window(),
        _window(
            window_id=2,
            app_id="org.gnome.Calculator",
            title="Calculator",
            bounds={"x": 2000, "y": 1000, "width": 500, "height": 400},
            focused=False,
            pid=2345,
        ),
    ]
    meta = _screenshot(scoped_service, full_screen=True)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result
    assert result["post_screenshot"] is None
    assert any(entry[0] == "click_at" for entry in fake.calls)


def test_post_click_frame_clean_is_kept(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Same finding, negative: without a provable overlap the post-click
    # frame is stored as before (visual-only evidence for the caller).
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["post_screenshot"] is not None


def test_post_click_frame_discarded_when_target_absent_from_pre_capture(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] P1 post-click, 2026-12-04 01:59 (D4-1): the
    # post-click frame is published only when BOTH sides confirm it.
    # The target disappears during the dispatch (between the pre-click
    # point check and the post-click frame) — the pre read has no
    # target, so the frame is DISCARDED and the answer stays honestly
    # unverified (the click itself was already sent).
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    real_click_at = FakeBackend.click_at

    def click_at_and_lose_target(
        self: FakeBackend,
        *,
        x: int,
        y: int,
        window_id: int | None = None,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        result = real_click_at(self, x=x, y=y, window_id=window_id, token=token)
        self.windows = [w for w in self.windows if w.window_id != 1]
        return result

    monkeypatch.setattr(FakeBackend, "click_at", click_at_and_lose_target)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result
    assert result["post_screenshot"] is None
    assert any(entry[0] == "click_at" for entry in fake.calls)


def test_post_click_frame_discarded_when_target_absent_from_post_capture(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding: the target disappears between the two post-click
    # reads (during the post-click screenshot itself) — the post read
    # has no target, so the frame is DISCARDED.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    real_screenshot = FakeBackend.screenshot

    def screenshot_and_lose_target(
        self: FakeBackend,
        *,
        window_id: int | None = None,
        full_screen: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        result = real_screenshot(self, window_id=window_id, full_screen=full_screen, token=token)
        if not full_screen:
            # The post-click shot: the target is gone by the post read.
            self.windows = [w for w in self.windows if w.window_id != 1]
        return result

    monkeypatch.setattr(FakeBackend, "screenshot", screenshot_and_lose_target)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result
    assert result["post_screenshot"] is None
    assert any(entry[0] == "click_at" for entry in fake.calls)


def test_post_click_frame_discarded_when_target_moves_during_click(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding: the target moves between the two post-click reads,
    # so the frame cannot be bound to its geometry on both sides — the
    # frame is DISCARDED (there is no movement refusal on this path,
    # only the shared two-sided criterion).
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    real_screenshot = FakeBackend.screenshot

    def screenshot_and_move_target(
        self: FakeBackend,
        *,
        window_id: int | None = None,
        full_screen: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        result = real_screenshot(self, window_id=window_id, full_screen=full_screen, token=token)
        if not full_screen:
            # The post-click shot: the target moved by the post read.
            self.windows = [
                replace(w, bounds={"x": 10, "y": 0, "width": 2560, "height": 1440})
                if w.window_id == 1
                else w
                for w in self.windows
            ]
        return result

    monkeypatch.setattr(FakeBackend, "screenshot", screenshot_and_move_target)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result
    assert result["post_screenshot"] is None
    assert any(entry[0] == "click_at" for entry in fake.calls)


def test_post_click_frame_discarded_when_overlap_appears_after_click(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding, geometry point: the target moves AND an overlay
    # appears that intersects only the NEW rect (3000,1200,500,400 is
    # outside the pre rect (0,0,2560,1440) but inside the post rect
    # (2000,1000,2560,1440)). The old code checked the post side
    # against the FIRST sample's geometry and missed it. The frame is
    # DISCARDED — here by the bounds-agree refusal, which is what makes
    # a stale-geometry check impossible; the shared criterion still
    # checks each side against its own rect.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    real_screenshot = FakeBackend.screenshot

    def screenshot_and_move_target_with_overlay(
        self: FakeBackend,
        *,
        window_id: int | None = None,
        full_screen: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        result = real_screenshot(self, window_id=window_id, full_screen=full_screen, token=token)
        if not full_screen:
            # The post-click shot: the target moved and an overlay
            # appeared over its new position.
            self.windows = [
                replace(w, bounds={"x": 2000, "y": 1000, "width": 2560, "height": 1440})
                if w.window_id == 1
                else w
                for w in self.windows
            ] + [
                _window(
                    window_id=2,
                    app_id="org.gnome.Calculator",
                    title="Calculator",
                    bounds={"x": 3000, "y": 1200, "width": 500, "height": 400},
                    focused=False,
                    pid=2345,
                )
            ]
        return result

    monkeypatch.setattr(FakeBackend, "screenshot", screenshot_and_move_target_with_overlay)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result
    assert result["post_screenshot"] is None
    assert any(entry[0] == "click_at" for entry in fake.calls)


def test_post_click_frame_discarded_when_post_read_fails(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same finding: the second window-list read fails (an unreadable
    # list is not a clean map) — the frame is DISCARDED.
    fake.tree_nodes = _tree_nodes(visual_only=True)
    meta = _screenshot(scoped_service, full_screen=True)
    state = {"after_shot": False}
    real_read = _read_capture_windows

    def failing_post_read(backend: object, token: CancelToken | None) -> list[WindowInfo]:
        if state["after_shot"]:
            return []
        return real_read(backend, token)  # type: ignore[arg-type]

    monkeypatch.setattr("host_bridge.desktop._read_capture_windows", failing_post_read)
    real_screenshot = FakeBackend.screenshot

    def screenshot_and_flag(
        self: FakeBackend,
        *,
        window_id: int | None = None,
        full_screen: bool = False,
        token: CancelToken | None = None,
    ) -> dict[str, object]:
        result = real_screenshot(self, window_id=window_id, full_screen=full_screen, token=token)
        if not full_screen:
            # The post-click shot: the post read fails from here on.
            state["after_shot"] = True
        return result

    monkeypatch.setattr(FakeBackend, "screenshot", screenshot_and_flag)
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": 1,
            "screenshot_id": meta["screenshot_id"],
            "x": 640,
            "y": 360,
            "allow_unverified_password_status": True,
        },
    )
    assert result["ok"] is True
    assert result["verified"] is False
    assert result["verification"] == "unverified"
    assert "effect" not in result
    assert result["post_screenshot"] is None
    assert any(entry[0] == "click_at" for entry in fake.calls)


def test_click_refuses_truncated_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Codex #213 wave 14 (class 2 sweep, E8): click() did not call
    # _require_complete_tree — a truncated prefix with the target
    # visible and a password node in the dropped tail passed the
    # password check (the node is simply absent from the list).
    fake.tree_truncated = True
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "truncated_tree"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def test_set_text_refuses_truncated_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Same sweep, set_text(): the same truncated-tail hole — the
    # editable target is visible while a password node may hide in
    # the dropped tail.
    fake.tree_truncated = True
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    assert (
        _call_error(
            service,
            "host.desktop.set_text",
            {
                "snapshot_id": observed["snapshot_id"],
                "element_index": 5,
                "text": "new text",
            },
        )
        == "truncated_tree"
    )
    assert not any(entry[0] == "set_value" for entry in fake.calls)


def test_click_accepts_complete_tree(service: HostDesktopService, fake: FakeBackend) -> None:
    # Same sweep, negative: a complete tree clicks as before (the caret
    # moves into the text, as in the semantic click test).
    observed = _call(service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    result = _call(
        service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert result["ok"] is True
    assert result["verified"] is True


def test_readiness_snapshot_without_a_probe_is_unknown_and_cheap(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT P2 (#369 family): the listing reads readiness from the last
    # doctor result. With no result yet it says "not checked" and hides
    # the families; the read itself must not spawn or stop anything.
    assert service.readiness_snapshot() == {
        "checked": False,
        "age_s": None,
        "observe": False,
        "control": False,
    }
    assert fake.spawn_count == 0
    assert fake.stop_calls == 0
    assert service._stopping_backends == {}


def test_readiness_snapshot_uses_a_fresh_cached_result(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    _call(service, "host.desktop.health", {})
    spawns = fake.spawn_count
    stops = fake.stop_calls
    assert spawns >= 1
    snapshot = service.readiness_snapshot()
    assert snapshot["checked"] is True
    assert isinstance(snapshot["age_s"], float)
    assert snapshot["observe"] is True
    assert snapshot["control"] is True
    # Reading the snapshot is free: no new probe, no stop. (The health
    # probe above stops its own transient backend — that is the probe,
    # not the read.)
    assert fake.spawn_count == spawns
    assert fake.stop_calls == stops


def test_readiness_snapshot_treats_an_expired_result_as_unknown(
    service: HostDesktopService, fake: FakeBackend, wayland: None
) -> None:
    # A stale "ready" is NOT current readiness: past the TTL the
    # snapshot is unknown, so the listing hides the families.
    _call(service, "host.desktop.health", {})
    spawns = fake.spawn_count
    stops = fake.stop_calls
    service._doctor_cache_at -= DOCTOR_CACHE_TTL_S + 1.0
    snapshot = service.readiness_snapshot()
    assert snapshot["checked"] is False
    assert isinstance(snapshot["age_s"], float)
    assert snapshot["age_s"] >= DOCTOR_CACHE_TTL_S
    assert snapshot["observe"] is False
    assert snapshot["control"] is False
    assert fake.spawn_count == spawns
    assert fake.stop_calls == stops


def test_capabilities_listing_runs_no_probe_spawn_or_stop(
    tmp_path: Path,
    daemon_registry: RootsRegistry,
    fake: FakeBackend,
    config: DesktopConfig,
    wayland: None,
) -> None:
    # DOT P2 (#369 family): bridge.capabilities must not run the doctor
    # probe, spawn a backend or re-stop a retained tree. Checked by
    # FACT: spawn/stop counters and the retained registry.
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    fs_service = HostFsService(daemon_registry, trash_root=tmp_path / "Trash")
    desktop_service = HostDesktopService(
        config, backend_factory=lambda: fake, effect_emitter=EffectEmitter()
    )
    daemon = HostBridgeDaemon(socket_path, fs_service=fs_service, desktop_service=desktop_service)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        # daemon.start() runs the one eager desktop probe; from here on
        # the listing must add NOTHING to spawn/stop/registry.
        spawns = fake.spawn_count
        stops = fake.stop_calls
        retained = len(desktop_service._stopping_backends)
        caps = _daemon_call(socket_path, "bridge.capabilities")
        assert fake.spawn_count == spawns
        assert fake.stop_calls == stops
        assert len(desktop_service._stopping_backends) == retained
        readiness = caps["desktop_readiness"]
        assert isinstance(readiness, dict)
        assert readiness["checked"] is True
        assert "host.desktop.click_at" in caps["capabilities"]  # type: ignore[operator]
        # Past the freshness bound the cached answer is not current
        # readiness: the families hide and still nothing is spawned.
        desktop_service._doctor_cache_at -= DOCTOR_CACHE_TTL_S + 1.0
        caps = _daemon_call(socket_path, "bridge.capabilities")
        assert caps["desktop_readiness"] == {
            "checked": False,
            "age_s": caps["desktop_readiness"]["age_s"],  # type: ignore[index]
        }
        assert [str(c) for c in caps["capabilities"] if str(c).startswith("host.desktop.")] == [  # type: ignore[union-attr]
            "host.desktop.stop_state"
        ]
        assert fake.spawn_count == spawns
        assert fake.stop_calls == stops
        # A probe-refreshing call (health) makes the listing truthful
        # again; the listing after it still spawns nothing.
        _daemon_call(socket_path, "host.desktop.health")
        spawns_after_health = fake.spawn_count
        caps = _daemon_call(socket_path, "bridge.capabilities")
        assert "host.desktop.click_at" in caps["capabilities"]  # type: ignore[operator]
        assert caps["desktop_readiness"]["checked"] is True  # type: ignore[index]
        assert fake.spawn_count == spawns_after_health
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_stop_state_reads_registry_without_probe_or_spawn(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT P2 #368: reading the retained-unconfirmed-STOP counter must
    # not run the doctor probe (which reserves a slot and spawns a
    # transient backend) and must not stop anything. Checked by FACT:
    # zero spawns, empty registry, no stop call.
    assert _call(service, "host.desktop.stop_state", {}) == {"unconfirmed_stop_count": 0}
    assert fake.spawn_count == 0
    assert fake.stop_calls == 0
    assert service._stopping_backends == {}


def test_stop_state_reflects_retained_unconfirmed_stop(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # DOT P2 #368: an unconfirmed kill is retained, so the counter
    # reflects the registry (1) without creating a new backend. A
    # known 0 means an EMPTY registry, never a completed Run.
    _call(service, "host.desktop.list_windows", {})
    spawns = fake.spawn_count
    fake.stop_confirmed = False
    service.stop_run("owner", "run-1")
    assert len(service._stopping_backends) == 1
    assert _call(service, "host.desktop.stop_state", {}) == {"unconfirmed_stop_count": 1}
    # The read changed nothing: same registry, no new spawn, no STOP.
    assert len(service._stopping_backends) == 1
    assert fake.spawn_count == spawns
    assert fake.stop_calls == 1
    # Once the kill is confirmed and the entry drops, the counter is 0
    # again — the registry is empty, it does not prove the tree died.
    fake.stop_confirmed = True
    service.stop_run("owner", "run-1")
    assert _call(service, "host.desktop.stop_state", {}) == {"unconfirmed_stop_count": 0}
    assert fake.spawn_count == spawns


def test_stop_state_rejects_params(service: HostDesktopService, fake: FakeBackend) -> None:
    assert _call_error(service, "host.desktop.stop_state", {"run_id": "run-1"}) == "invalid_params"


# --- §9.3 owner-live fix-pass (2026-12-19) --------------------------------
# Live proven: enforced/connected start, health, STOP settlement,
# restart/live_handles, out-of-matrix refusal. Not proven: targeted
# screenshot (window_id bound), spill under confinement, indicator
# seen before effect, password-role hard deny on a live element.
# The tests below pin the offline fixes class-wide; the repeat live
# check still needs fresh Owner consent (design §9.3 checklist).

_BIG_WINDOW_ID = 2470903499  # real GNOME id from owner-live discovery


def test_window_id_unsigned32_accepted_class_wide(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Every window_id surface accepts a real unsigned-32 id and the
    # backend receives it unchanged (scope/target checks still run:
    # the window must exist in the backend list and be allowlisted).
    fake.windows = [_window(window_id=_BIG_WINDOW_ID)]
    observed = _call(scoped_service, "host.desktop.observe", {"window_id": _BIG_WINDOW_ID})
    assert observed["window"]["window_id"] == _BIG_WINDOW_ID  # type: ignore[index]
    shot = _call(scoped_service, "host.desktop.screenshot", {"window_id": _BIG_WINDOW_ID})
    assert shot["screenshot"]["target_window_id"] == _BIG_WINDOW_ID  # type: ignore[index]
    meta = _call(
        scoped_service,
        "host.desktop.screenshot",
        {"window_id": _BIG_WINDOW_ID, "full_screen": True},
    )["screenshot"]
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    clicked = _call(
        scoped_service,
        "host.desktop.click_at",
        {
            "window_id": _BIG_WINDOW_ID,
            "screenshot_id": meta["screenshot_id"],  # type: ignore[index]
            "x": 100,
            "y": 100,
        },
    )
    assert clicked["ok"] is True
    activated = _call(scoped_service, "host.desktop.activate_window", {"window_id": _BIG_WINDOW_ID})
    assert activated["window_id"] == _BIG_WINDOW_ID
    typed = _call(
        scoped_service,
        "host.desktop.type_text_focused",
        {"window_id": _BIG_WINDOW_ID, "text": "x"},
    )
    assert typed["ok"] is True
    pressed = _call(
        scoped_service, "host.desktop.press_key", {"window_id": _BIG_WINDOW_ID, "key": "Left"}
    )
    assert pressed["ok"] is True
    dispatched = [kwargs.get("window_id") for _name, kwargs in fake.calls]
    assert dispatched.count(_BIG_WINDOW_ID) >= 6


def test_window_id_garbage_refused_class_wide(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # Bool / string / float / negative / above-uint32 stay typed
    # refusals on every window_id surface, before any dispatch.
    surfaces: list[tuple[str, dict[str, object]]] = [
        ("host.desktop.observe", {}),
        ("host.desktop.screenshot", {}),
        ("host.desktop.activate_window", {}),
        ("host.desktop.click_at", {"screenshot_id": "x", "x": 1, "y": 1}),
        ("host.desktop.type_text_focused", {"text": "x"}),
        ("host.desktop.press_key", {"key": "Left"}),
    ]
    for bad in (True, "2470903499", 2470903499.0, -1, 2**32):
        for capability, extra in surfaces:
            params = {"window_id": bad, **extra}
            assert _call_error(service, capability, params) == "invalid_params", (
                capability,
                bad,
            )
    action_names = {"click_at", "activate_window", "type_text_focused", "press_key", "screenshot"}
    assert not any(name in action_names for name, _kwargs in fake.calls)


def test_indicator_timing_evidence_before_return(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Order evidence (§9.3): the announce pill is observed BEFORE
    # dispatch, so first_observed_ms is negative (offset back from
    # dispatch start) and announced_before_dispatch is True.
    meta = _screenshot(scoped_service, full_screen=True)
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    fake.block_on = threading.Event()
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["result"] = _call(
                scoped_service,
                "host.desktop.click_at",
                {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
            )
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.45)
    assert thread.is_alive()
    fake.block_on.set()
    thread.join(timeout=15.0)
    assert not thread.is_alive()
    assert "error" not in outcome
    result = outcome["result"]
    assert result["indicator_observed"] is True  # type: ignore[index]
    assert result["indicator_observed_before_return"] is True  # type: ignore[index]
    first_ms = result["indicator_first_observed_ms"]  # type: ignore[index]
    assert result["indicator_announced_before_dispatch"] is True  # type: ignore[index]
    assert isinstance(first_ms, int) and first_ms < 0


def test_indicator_timing_evidence_fast_call_honest(
    service: HostDesktopService, fake: FakeBackend
) -> None:
    # §9.3 repeat live: a fast AT-SPI call returns in ~6 ms, before
    # any sampler poll — the announce gate is what makes
    # before_return honestly True now (pill observed + dwelled
    # BEFORE dispatch, negative first_observed_ms).
    fake.after_action_tree = [
        replace(node, caret_offset=6, text="hellox") if node.index == 5 else node
        for node in _tree_nodes()
    ]
    result = _call(service, "host.desktop.type_text_focused", {"window_id": 1, "text": "x"})
    assert result["indicator_observed"] is True
    assert result["indicator_observed_before_return"] is True
    assert result["indicator_announced_before_dispatch"] is True
    assert isinstance(result["indicator_first_observed_ms"], int)
    assert result["indicator_first_observed_ms"] < 0  # type: ignore[operator]
    # Announce precedes the backend dispatch call in the record.
    names = [entry[0] for entry in fake.calls]
    assert names.index("announce_indicator") < names.index("type_text_focused")


def test_password_hard_deny_all_input_ops_offline(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # §9.3 password-role: offline class coverage — every input op
    # refuses a password element pre-dispatch and the backend never
    # receives the action. (Live repeat: design §9.3 checklist, the
    # disposable Gtk.PasswordEntry test window, no real secret.)
    fake.tree_nodes = _tree_nodes(password_focused=True)
    observed = _call(scoped_service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    snapshot_id = observed["snapshot_id"]
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click",
            {"snapshot_id": snapshot_id, "element_index": 5},
        )
        == "password_field"
    )
    assert (
        _call_error(
            scoped_service,
            "host.desktop.set_text",
            {"snapshot_id": snapshot_id, "element_index": 5, "text": "secret"},
        )
        == "password_field"
    )
    assert (
        _call_error(
            scoped_service,
            "host.desktop.type_text_focused",
            {"window_id": 1, "text": "secret"},
        )
        == "password_field"
    )
    assert (
        _call_error(scoped_service, "host.desktop.press_key", {"window_id": 1, "key": "Left"})
        == "password_field"
    )
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 150, "y": 60},
        )
        == "password_field"
    )
    action_names = {"click_element", "set_value", "type_text_focused", "press_key", "click_at"}
    assert not any(name in action_names for name, _kwargs in fake.calls)


# --- §9.3 repeat-live blockers (2026-12-19 evening) -----------------------
# Indicator: fast AT-SPI click returned in ~6 ms, before_return=False,
# Owner did not see the pill. Click_at password: node bounds all at the
# window origin, point->node ambiguous, dispatch reached CUL and only
# its portal coordinate mapping refused (backend_error, input not sent).


def test_indicator_announce_dwells_before_dispatch_semantic_click(
    scoped_service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Production dwell restored: the backend dispatch call must start
    # at least the dwell after the announce (semantic click here;
    # press_key has its own dwell/order test below, click_at dwells
    # via the CUL glide).
    monkeypatch.setattr(desktop_module, "INDICATOR_ANNOUNCE_DWELL_S", 0.3)
    monkeypatch.setattr(desktop_module, "INDICATOR_ANNOUNCE_TIMEOUT_S", 2.0)
    observed = _call(scoped_service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    fake.after_action_tree = [
        replace(node, caret_offset=0) if node.index == 5 else node for node in _tree_nodes()
    ]
    started = time.monotonic()
    result = _call(
        scoped_service,
        "host.desktop.click",
        {"snapshot_id": observed["snapshot_id"], "element_index": 5},
    )
    assert time.monotonic() - started >= 0.3
    assert result["indicator_announced_before_dispatch"] is True
    assert result["indicator_observed_before_return"] is True
    names = [entry[0] for entry in fake.calls]
    assert names.index("announce_indicator") < names.index("click_element")
    announce = [entry for entry in fake.calls if entry[0] == "announce_indicator"]
    assert announce[-1][1] == {"tool": "click"}


def test_indicator_announce_dwells_before_dispatch_press_key(
    service: HostDesktopService, fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Per-op dwell + announce order for press_key (the semantic-click
    # dwell test does not cover it): the backend press_key call must
    # start at least the production dwell after the announce, and the
    # announce must name press_key.
    monkeypatch.setattr(desktop_module, "INDICATOR_ANNOUNCE_DWELL_S", 0.3)
    monkeypatch.setattr(desktop_module, "INDICATOR_ANNOUNCE_TIMEOUT_S", 2.0)
    stamps: dict[str, float] = {}
    real_announce = fake.announce_indicator
    real_press = fake.press_key

    def announce(*, tool: str, token: CancelToken | None = None) -> None:
        stamps["announce"] = time.monotonic()
        real_announce(tool=tool, token=token)

    def press(
        *, key: str, window_id: int | None = None, token: CancelToken | None = None
    ) -> dict[str, object]:
        stamps["press_key"] = time.monotonic()
        return real_press(key=key, window_id=window_id, token=token)

    fake.announce_indicator = announce  # type: ignore[method-assign]
    fake.press_key = press  # type: ignore[method-assign]
    result = _call(service, "host.desktop.press_key", {"window_id": 1, "key": "Left"})
    assert stamps["press_key"] - stamps["announce"] >= 0.3
    names = [entry[0] for entry in fake.calls]
    assert names.index("announce_indicator") < names.index("press_key")
    announce_calls = [entry for entry in fake.calls if entry[0] == "announce_indicator"]
    assert announce_calls[-1][1] == {"tool": "press_key"}
    assert result["indicator_announced_before_dispatch"] is True
    assert result["indicator_observed_before_return"] is True


@pytest.mark.parametrize("mode", ["hidden", "replaced"])
def test_indicator_pill_lost_during_dwell_refuses_before_dispatch(
    scoped_service: HostDesktopService,
    fake: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    # Post-dwell re-read: a pill hidden or replaced during the dwell
    # (concurrent agent/event) must not dispatch on the pre-dwell
    # observation — typed indicator_unavailable, no backend call.
    monkeypatch.setattr(desktop_module, "INDICATOR_ANNOUNCE_DWELL_S", 0.4)
    monkeypatch.setattr(desktop_module, "INDICATOR_ANNOUNCE_TIMEOUT_S", 2.0)
    observed = _call(scoped_service, "host.desktop.observe", {"app_id": EDITOR_APP_ID})
    if mode == "hidden":
        # Pill auto-hides 0.15 s after the announce emission, i.e.
        # during the 0.4 s dwell.
        fake.indicator_hide_after_s = 0.15
    else:
        real_announce = fake.announce_indicator

        def announce_then_replace(*, tool: str, token: CancelToken | None = None) -> None:
            real_announce(tool=tool, token=token)

            def replace() -> None:
                fake.indicator_state = {
                    "visible": True,
                    "agent": "slavikai-desktop",
                    "tool": "screenshot",
                }

            threading.Timer(0.15, replace).start()

        fake.announce_indicator = announce_then_replace  # type: ignore[method-assign]
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click",
            {"snapshot_id": observed["snapshot_id"], "element_index": 5},
        )
        == "indicator_unavailable"
    )
    assert not any(entry[0] == "click_element" for entry in fake.calls)


def _fake_indicator_helper(tmp_path: Path) -> Path:
    # A stand-in upstream helper: binds the datagram socket in
    # XDG_RUNTIME_DIR, records one announce payload next to itself,
    # and exits. Models the pinned helper's contract (no arguments,
    # one instance per session) without the real binary.
    helper = tmp_path / "computer-use-linux-indicator"
    helper.write_text(
        "#!/usr/bin/env python3\n"
        "import os, socket, sys\n"
        "path = os.path.join(os.environ['XDG_RUNTIME_DIR'], "
        "'computer-use-linux-indicator.sock')\n"
        "sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)\n"
        "sock.bind(path)\n"
        "sock.settimeout(10)\n"
        "data, _ = sock.recvfrom(4096)\n"
        "with open(os.path.join(os.path.dirname(sys.argv[0]), 'payload.json'), 'wb') as fh:\n"
        "    fh.write(data)\n",
        encoding="utf-8",
    )
    helper.chmod(0o755)
    return helper


def test_indicator_announce_starts_helper_in_fresh_session(tmp_path: Path) -> None:
    # Codex #542 P1: in a fresh Wayland session the helper socket
    # does not exist until CUL's first action; the pre-dispatch
    # announce must start the sibling helper itself instead of
    # refusing the first control op indicator_unavailable.
    runtime_dir = tmp_path / "run"
    runtime_dir.mkdir()
    helper = _fake_indicator_helper(tmp_path)
    send_indicator_announce(
        runtime_dir,
        agent="slavikai-desktop",
        tool="click",
        helper_binary=helper,
        env={"XDG_RUNTIME_DIR": str(runtime_dir), "PATH": os.environ["PATH"]},
    )
    payload = tmp_path / "payload.json"
    deadline = time.monotonic() + 5.0
    while not payload.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert json.loads(payload.read_text(encoding="utf-8")) == {
        "agent": "slavikai-desktop",
        "tool": "click",
    }


def test_indicator_announce_missing_helper_still_refuses(tmp_path: Path) -> None:
    # No socket and no usable helper binary: fail closed, typed.
    runtime_dir = tmp_path / "run"
    runtime_dir.mkdir()
    with pytest.raises(DesktopError) as excinfo:
        send_indicator_announce(
            runtime_dir,
            agent="slavikai-desktop",
            tool="click",
            helper_binary=tmp_path / "does-not-exist",
            env={"XDG_RUNTIME_DIR": str(runtime_dir)},
        )
    assert excinfo.value.code == "indicator_unavailable"
    with pytest.raises(DesktopError) as excinfo:
        send_indicator_announce(runtime_dir, agent="slavikai-desktop", tool="click")
    assert excinfo.value.code == "indicator_unavailable"


def test_indicator_announce_foreign_socket_refuses_without_spawn(tmp_path: Path) -> None:
    # A present-but-foreign path at the socket name is never
    # announced into and never spawned over.
    runtime_dir = tmp_path / "run"
    runtime_dir.mkdir()
    (runtime_dir / "computer-use-linux-indicator.sock").write_text("not a socket")
    helper = _fake_indicator_helper(tmp_path)
    with pytest.raises(DesktopError) as excinfo:
        send_indicator_announce(
            runtime_dir,
            agent="slavikai-desktop",
            tool="click",
            helper_binary=helper,
            env={"XDG_RUNTIME_DIR": str(runtime_dir), "PATH": os.environ["PATH"]},
        )
    assert excinfo.value.code == "indicator_unavailable"
    assert not (tmp_path / "payload.json").exists()


def test_click_at_password_degenerate_bounds_deny_before_dispatch(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Live geometry: every content node bounds sit at the window
    # origin, so no point can be proven outside the password field.
    # Even a point over the (visual) button refuses password_field
    # pre-dispatch; semantic click on the button remains the route.
    fake.windows = [_window(bounds={"x": 100, "y": 100, "width": 800, "height": 600})]
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="frame",
            name="Login",
            bounds={"x": 100, "y": 100, "width": 800, "height": 600},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="password text",
            name="Password",
            states=("editable",),
            bounds={"x": 100, "y": 100, "width": 400, "height": 40},
            object_ref=":1.1/org/test/password-5",
        ),
        TreeNode(
            index=6,
            role="push button",
            name="OK",
            actions=("click",),
            bounds={"x": 100, "y": 100, "width": 120, "height": 40},
            object_ref=":1.1/org/test/button-6",
        ),
    ]
    meta = _screenshot(scoped_service, full_screen=True)
    # Screen (500,400) -> image (250,200) at scale 0.5: visually the
    # button area, but geometry cannot prove it is not the password.
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 250, "y": 200},
        )
        == "password_field"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_password_any_containing_node_denies(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # A smaller non-password child inside the password bounds must not
    # shadow the deny: ANY containing password node denies.
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="frame",
            name="Login",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="password text",
            name="Password",
            states=("editable",),
            bounds={"x": 100, "y": 100, "width": 400, "height": 40},
            object_ref=":1.1/org/test/password-5",
        ),
        TreeNode(
            index=6,
            role="text",
            name="inner",
            bounds={"x": 200, "y": 110, "width": 50, "height": 20},
            object_ref=":1.1/org/test/inner-6",
        ),
        TreeNode(
            index=7,
            role="push button",
            name="OK",
            actions=("click",),
            bounds={"x": 100, "y": 300, "width": 120, "height": 40},
            object_ref=":1.1/org/test/button-7",
        ),
    ]
    meta = _screenshot(scoped_service, full_screen=True)
    # Screen (220,120) -> image (110,60): inside password AND inner.
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 110, "y": 60},
        )
        == "password_field"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_password_sound_geometry_allows_other_point(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Sound, varied bounds: a point on the button, reliably outside
    # the password field, still dispatches (no blanket window ban).
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="frame",
            name="Login",
            bounds={"x": 0, "y": 0, "width": 2560, "height": 1440},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="password text",
            name="Password",
            states=("editable",),
            bounds={"x": 100, "y": 100, "width": 400, "height": 40},
            object_ref=":1.1/org/test/password-5",
        ),
        TreeNode(
            index=6,
            role="push button",
            name="OK",
            actions=("click",),
            bounds={"x": 100, "y": 300, "width": 120, "height": 40},
            object_ref=":1.1/org/test/button-6",
        ),
    ]
    fake.after_action_tree = [
        replace(node, states=("focused",)) if node.index == 6 else node for node in fake.tree_nodes
    ]
    meta = _screenshot(scoped_service, full_screen=True)
    # Screen (160,320) -> image (80,160): on the button.
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 80, "y": 160},
    )
    assert result["ok"] is True
    assert any(entry[0] == "click_at" for entry in fake.calls)


@pytest.mark.parametrize("boundless_button", [False, True])
def test_click_at_password_single_content_node_denies_before_dispatch(
    scoped_service: HostDesktopService, fake: FakeBackend, boundless_button: bool
) -> None:
    # Regression (independent review P2): frame + password only — the
    # password node is the ONLY content node with bounds (a boundless
    # button is filtered out of the content bounds), so there is no
    # varied geometry to cross-check its bounds against. A point
    # outside the password bounds must still refuse password_field
    # pre-dispatch; the whole-window frame under the point proves
    # nothing about the password field.
    fake.windows = [_window(bounds={"x": 100, "y": 100, "width": 800, "height": 600})]
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="frame",
            name="Login",
            bounds={"x": 100, "y": 100, "width": 800, "height": 600},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="password text",
            name="Password",
            states=("editable",),
            bounds={"x": 200, "y": 200, "width": 400, "height": 40},
            object_ref=":1.1/org/test/password-5",
        ),
    ]
    if boundless_button:
        fake.tree_nodes.append(
            TreeNode(
                index=6,
                role="push button",
                name="OK",
                actions=("click",),
                bounds=None,
                object_ref=":1.1/org/test/button-6",
            )
        )
    meta = _screenshot(scoped_service, full_screen=True)
    # Screen (500,400) -> image (250,200) at scale 0.5: outside the
    # password bounds, over the frame only.
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 250, "y": 200},
        )
        == "password_field"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_password_at_window_origin_denies_despite_varied_neighbours(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Partial degenerate origins: password bounds exactly at the
    # window origin while other content nodes have varied origins.
    # Indistinguishable from the degenerate extents-at-origin live
    # shape — varied neighbours prove their own geometry, not the
    # password node's — so click_at refuses fail-closed; semantic
    # click on the button remains the route.
    fake.windows = [_window(bounds={"x": 100, "y": 100, "width": 800, "height": 600})]
    fake.tree_nodes = [
        TreeNode(
            index=0,
            role="frame",
            name="Login",
            bounds={"x": 100, "y": 100, "width": 800, "height": 600},
            object_ref=":1.1/org/test/frame-0",
        ),
        TreeNode(
            index=5,
            role="password text",
            name="Password",
            states=("editable",),
            bounds={"x": 100, "y": 100, "width": 400, "height": 40},
            object_ref=":1.1/org/test/password-5",
        ),
        TreeNode(
            index=6,
            role="push button",
            name="OK",
            actions=("click",),
            bounds={"x": 200, "y": 400, "width": 120, "height": 40},
            object_ref=":1.1/org/test/button-6",
        ),
    ]
    meta = _screenshot(scoped_service, full_screen=True)
    # Screen (260,420) -> image (130,210) at scale 0.5: on the button,
    # outside the reported password bounds.
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 130, "y": 210},
        )
        == "password_field"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_partial_monitor_frame_refused_before_dispatch(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Two monitors, portal shared only one: coordinate space covers
    # 2560x1440 but the target window sits on the second monitor
    # (x=3000). The mapping cannot be proven — stale_screenshot
    # before dispatch, not a CUL backend_error after it.
    fake.windows = [_window(bounds={"x": 3000, "y": 100, "width": 800, "height": 600})]
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
        )
        == "stale_screenshot"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_inconsistent_scale_refused_before_dispatch(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Scale disagrees with coordinate dims on one axis (partial /
    # non-uniform capture): mapping unproven, refuse pre-dispatch.
    fake.screenshot_fields = {
        **fake.screenshot_fields,
        "width": 1280,
        "height": 720,
        "coordinate_width": 5120,
        "coordinate_height": 1440,
        "scale": 0.5,
    }
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
        )
        == "stale_screenshot"
    )
    assert not any(entry[0] == "click_at" for entry in fake.calls)


def test_click_at_byte_capped_frame_flooring_is_not_stale(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # Codex #542 P2: pinned CUL floors both image dims when
    # shrinking under its byte cap and derives scale from the
    # width — 7680x2160 -> 1410x396 at scale 0.18359375 disagrees
    # on height by 3.064 coordinate px. That sound full-desktop
    # frame must map (per-axis ratios), not refuse stale_screenshot.
    fake.windows = [_window(bounds={"x": 3000, "y": 500, "width": 1600, "height": 900})]
    fake.screenshot_fields = {
        **fake.screenshot_fields,
        "width": 1410,
        "height": 396,
        "coordinate_width": 7680,
        "coordinate_height": 2160,
        "scale": 0.18359375,
    }
    meta = _screenshot(scoped_service, full_screen=True)
    # Image centre (705,198) -> screen (3840,1080) by per-axis
    # ratios, inside the target window.
    result = _call(
        scoped_service,
        "host.desktop.click_at",
        {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 705, "y": 198},
    )
    assert result["ok"] is True
    click_at_calls = [entry for entry in fake.calls if entry[0] == "click_at"]
    assert click_at_calls[-1][1]["x"] == 3840
    assert click_at_calls[-1][1]["y"] == 1080


def test_portal_coordinate_unmapped_is_typed_not_backend_error(
    scoped_service: HostDesktopService, fake: FakeBackend
) -> None:
    # CUL portal mapping refusal (complete shared desktop) surfaces
    # as coordinate_unmapped with input-not-sent semantics, never a
    # generic backend_error.
    fake.action_extra = {
        "ok": False,
        "message": (
            "Remote desktop portal click was not sent because the "
            "coordinate could not be mapped safely to the complete "
            "shared desktop; input was not replayed through another backend."
        ),
    }
    meta = _screenshot(scoped_service, full_screen=True)
    assert (
        _call_error(
            scoped_service,
            "host.desktop.click_at",
            {"window_id": 1, "screenshot_id": meta["screenshot_id"], "x": 100, "y": 100},
        )
        == "coordinate_unmapped"
    )
