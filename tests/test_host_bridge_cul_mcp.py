"""CulMcpBackend fix-pass tests (E03-T10, PR #213, cul_mcp group).

Covers the three Codex P1 findings owned by this file:

- password-role enrichment is fail-closed: a tree whose text fields
  could not be enum-checked for PASSWORD_TEXT is refused with
  ``password_role_unverified`` instead of reaching a control decision
  with the reported role names;
- the pinned binary is re-verified (SHA-256 over an open fd) at every
  spawn and exec'd from that fd with ``fexecve`` — a binary replaced
  after the daemon started is never executed;
- ``screenshot`` passes ``raise_window=false`` and refuses an
  unfocused/hidden target with the typed ``window_not_focused`` error
  instead of raising the window from an observe-family call;
- ``_kill_tree`` escalates by process-group liveness, not by the
  leader's exit: a SIGTERM-ignoring child that outlives the leader is
  SIGKILLed with the group instead of keeping the portal session alive.

Unit tests run everywhere (stubbed MCP transport, no CUL, no GUI
session); they follow the pattern of ``tests/test_host_bridge_desktop.py``.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

from host_bridge.cul_mcp import _TRAMPOLINE_SRC, CulMcpBackend
from host_bridge.desktop import (
    CUL_PINNED_SHA256,
    CUL_PINNED_VERSION,
    DesktopConfig,
    DesktopError,
    _require_complete_tree,
)
from host_bridge.fs import CancelToken
from host_bridge.protocol import RequestTimeoutError

EDITOR_APP_ID = "org.gnome.TextEditor"
VSCODE_APP_ID = "com.microsoft.VSCode"

# 1x1 transparent PNG (screenshot image block payload).
_PNG_1X1_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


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
def wayland(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")


def _backend_with_config(config: DesktopConfig, *, binary: Path, sha256: str) -> CulMcpBackend:
    return CulMcpBackend(
        DesktopConfig(
            backend=config.backend,
            binary=binary,
            sha256=sha256,
            allowlist=config.allowlist,
            screenshots_dir=config.screenshots_dir,
            screenshots_root_id=config.screenshots_root_id,
            allow_full_desktop_capture=False,
        )
    )


def _app_state_nodes() -> list[dict[str, object]]:
    return [
        {"index": 0, "role": "frame", "name": "Login"},
        {
            "index": 1,
            "role": "text box",
            "name": "Password",
            "object_ref": ":1.1/org/test/pw",
            "parent_index": 0,
        },
        {
            "index": 2,
            "role": "text box",
            "name": "Plain",
            "object_ref": ":1.1/org/test/plain",
            "parent_index": 0,
        },
    ]


def _app_state_result(nodes: list[dict[str, object]]) -> dict[str, object]:
    return {
        "structuredContent": {
            "accessibility_tree": nodes,
            "accessibility_tree_raw_count": len(nodes),
            "snapshot_id": "snap-test-1",
            "window_context": {"window_id": 1, "app_id": "org.gnome.TextEditor.desktop"},
            "tree_scoped": True,
            "backend": "linux-atspi",
            "message": "ok",
        }
    }


def _stub_call_tool(
    backend: CulMcpBackend,
    monkeypatch: pytest.MonkeyPatch,
    result: dict[str, object],
    calls: list[dict[str, object]] | None = None,
) -> None:
    monkeypatch.setattr(backend, "_ensure_live", lambda: None)

    def fake_call_tool(
        name: str, arguments: dict[str, object], *, token: CancelToken | None = None
    ) -> dict[str, object]:
        if calls is not None:
            calls.append({"name": name, "arguments": dict(arguments)})
        assert name == "get_app_state"
        return result

    monkeypatch.setattr(backend, "_call_tool", fake_call_tool)


# --- finding 1: password-role enrichment is fail-closed -------------------


def test_get_app_state_refuses_tree_when_a11y_bus_unavailable(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AT-SPI bus down + text fields with refs -> password_role_unverified.

    The early return used to leave the hidden password field with the
    ordinary role "text box", and the service's name-only check would
    then permit input into it.
    """
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    _stub_call_tool(backend, monkeypatch, _app_state_result(_app_state_nodes()))
    monkeypatch.setattr(backend, "_a11y_bus_address_for", lambda token: None)
    with pytest.raises(DesktopError) as excinfo:
        backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    assert excinfo.value.code == "password_role_unverified"


def test_get_app_state_refuses_tree_when_role_lookup_fails(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bus answers, but a GetRole lookup fails -> same refusal.

    Sweep of the same class: the per-node ``None`` from ``_atspi_role``
    used to be silently ignored, node by node.
    """
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    _stub_call_tool(backend, monkeypatch, _app_state_result(_app_state_nodes()))
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(backend, "_atspi_role", lambda address, ref, token: None)
    with pytest.raises(DesktopError) as excinfo:
        backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    assert excinfo.value.code == "password_role_unverified"


def test_get_app_state_returns_tree_when_password_roles_verified(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every text node enum-checked: the password node is rewritten, the tree returns."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    _stub_call_tool(backend, monkeypatch, _app_state_result(_app_state_nodes()))
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(
        backend, "_atspi_role", lambda address, ref, token: 40 if ref.endswith("/pw") else 61
    )
    state = backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    nodes = state["nodes"]
    assert isinstance(nodes, list)
    assert nodes[1].role == "password text"
    assert nodes[2].role == "text box"


def test_get_app_state_returns_tree_without_text_candidates_when_bus_down(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No text-ish nodes -> nothing to verify, so a down bus does not block observe."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    nodes = [
        {"index": 0, "role": "frame", "name": "Text Editor"},
        {"index": 7, "role": "menu bar", "parent_index": 0},
    ]
    _stub_call_tool(backend, monkeypatch, _app_state_result(nodes))
    monkeypatch.setattr(backend, "_a11y_bus_address_for", lambda token: None)
    state = backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    assert len(state["nodes"]) == 2  # type: ignore[arg-type]


def test_enrich_password_roles_reports_unverified_without_bus(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct check: the helper returns False (not a silent skip) without a bus."""
    from host_bridge.cul_mcp import CulMcpBackend
    from host_bridge.desktop import TreeNode

    backend = CulMcpBackend(config)
    monkeypatch.setattr(backend, "_a11y_bus_address_for", lambda token: None)
    nodes = [TreeNode(index=1, role="text box", name="P", object_ref=":1.1/org/test/pw")]
    assert backend._enrich_password_roles(nodes, None) is False
    assert nodes[0].role == "text box"


def test_enrich_password_roles_reports_verified_when_all_lookups_succeed(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct check: the helper returns True when every candidate enum was read."""
    from host_bridge.cul_mcp import CulMcpBackend
    from host_bridge.desktop import TreeNode

    backend = CulMcpBackend(config)
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(
        backend, "_atspi_role", lambda address, ref, token: 40 if ref.endswith("/pw") else 61
    )
    nodes = [
        TreeNode(index=1, role="text box", name="P", object_ref=":1.1/org/test/pw"),
        TreeNode(index=2, role="text box", name="T", object_ref=":1.1/org/test/plain"),
    ]
    assert backend._enrich_password_roles(nodes, None) is True
    assert nodes[0].role == "password text"
    assert nodes[1].role == "text box"


def test_enrich_password_roles_checks_editable_roles_beyond_text(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 3, P1 4765426188: the candidates were only the
    # roles "text box"/"text"/"entry" — a node the service calls editable
    # by role ("editable text" / "text field") escaped the enum check
    # entirely, so a hidden password field kept its ordinary role.
    from host_bridge.cul_mcp import CulMcpBackend
    from host_bridge.desktop import TreeNode

    backend = CulMcpBackend(config)
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(
        backend, "_atspi_role", lambda address, ref, token: 40 if ref.endswith("/pw") else 61
    )
    nodes = [
        TreeNode(index=1, role="editable text", name="P", object_ref=":1.1/org/test/pw"),
        TreeNode(index=2, role="text field", name="T", object_ref=":1.1/org/test/plain"),
    ]
    assert backend._enrich_password_roles(nodes, None) is True
    assert nodes[0].role == "password text"
    assert nodes[1].role == "text field"


def test_enrich_password_roles_checks_editable_state(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same class: a node whose role is not text-ish at all but carries
    # the "editable" state is editable per the service predicate — its
    # enum must be read too.
    from host_bridge.cul_mcp import CulMcpBackend
    from host_bridge.desktop import TreeNode

    backend = CulMcpBackend(config)
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    monkeypatch.setattr(
        backend, "_atspi_role", lambda address, ref, token: 40 if ref.endswith("/pw") else 61
    )
    nodes = [
        TreeNode(
            index=1,
            role="paragraph",
            name="P",
            states=("editable",),
            object_ref=":1.1/org/test/pw",
        ),
    ]
    assert backend._enrich_password_roles(nodes, None) is True
    assert nodes[0].role == "password text"


def test_enrich_password_roles_refuses_no_ref_editable_node(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex #213 wave 3, P1 4765426188: a node without an object_ref
    # cannot be enum-checked at all — it is refused outright, not
    # returned as if verified.
    from host_bridge.cul_mcp import CulMcpBackend
    from host_bridge.desktop import TreeNode

    backend = CulMcpBackend(config)
    nodes = [TreeNode(index=1, role="text box", name="NoRef")]
    assert backend._enrich_password_roles(nodes, None) is False


def test_get_app_state_refuses_tree_with_no_ref_editable_node(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same strict refusal, end to end: the tree cannot be trusted for
    # control decisions when an editable node has no ref to check.
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    nodes = [
        {"index": 0, "role": "frame", "name": "Login"},
        {"index": 1, "role": "text box", "name": "NoRef", "parent_index": 0},
    ]
    _stub_call_tool(backend, monkeypatch, _app_state_result(nodes))
    with pytest.raises(DesktopError) as excinfo:
        backend.get_app_state(app_id="org.gnome.TextEditor.desktop", window_id=1)
    assert excinfo.value.code == "password_role_unverified"


# --- finding 2: SHA-256 re-verified at every spawn, exec from the fd -----


def test_open_verified_binary_returns_fd_for_matching_hash(
    config: DesktopConfig, tmp_path: Path
) -> None:
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary")
    backend = _backend_with_config(
        config, binary=binary, sha256=hashlib.sha256(b"fake-cul-binary").hexdigest()
    )
    fd = backend._open_verified_binary()
    try:
        assert os.fstat(fd).st_ino == os.stat(binary).st_ino
    finally:
        os.close(fd)


def test_open_verified_binary_refuses_mismatched_hash(
    config: DesktopConfig, tmp_path: Path
) -> None:
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary")
    backend = _backend_with_config(config, binary=binary, sha256="0" * 64)
    with pytest.raises(DesktopError) as excinfo:
        backend._open_verified_binary()
    assert excinfo.value.code == "desktop_unavailable"


def test_open_verified_binary_refuses_missing_binary(config: DesktopConfig) -> None:
    backend = _backend_with_config(
        config, binary=Path("/nonexistent/computer-use-linux"), sha256="0" * 64
    )
    with pytest.raises(DesktopError) as excinfo:
        backend._open_verified_binary()
    assert excinfo.value.code == "desktop_unavailable"


def test_spawn_refuses_replaced_binary_without_exec(
    config: DesktopConfig, tmp_path: Path, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A binary replaced after load (hash mismatch) refuses before any exec.

    The red case for the finding as written: spawn used to exec the
    file at the saved path without re-checking.
    """
    binary = tmp_path / "cul"
    binary.write_bytes(b"replaced-cul-binary")
    backend = _backend_with_config(config, binary=binary, sha256="0" * 64)

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("Popen must not run for an unverified binary")

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.Popen", _boom)
    with pytest.raises(DesktopError) as excinfo:
        backend.spawn()
    assert excinfo.value.code == "desktop_unavailable"


def test_spawn_execs_the_verified_fd(
    config: DesktopConfig, tmp_path: Path, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spawn passes the verified fd (same inode) to the trampoline via pass_fds."""
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary")
    digest = hashlib.sha256(b"fake-cul-binary").hexdigest()
    backend = _backend_with_config(config, binary=binary, sha256=digest)
    seen: dict[str, object] = {}

    class _FakeProc:
        pid = 4242
        stdin = io.StringIO()
        stdout = io.StringIO("")
        stderr = io.StringIO("")

        def poll(self) -> int:
            # Already exited: stop() then just reaps it, no kill wait.
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen(*args: object, **kwargs: object) -> _FakeProc:
        seen["args"] = args
        seen["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.Popen", _fake_popen)
    monkeypatch.setattr(
        backend,
        "_call",
        lambda method, params, **kwargs: {"serverInfo": {"version": CUL_PINNED_VERSION}},
    )
    monkeypatch.setattr(backend, "_notify", lambda method, params=None, token=None: None)
    try:
        backend.spawn()
    finally:
        backend.stop()
    args = seen["args"]
    assert isinstance(args, tuple)
    argv = args[0]
    assert argv[0] == sys.executable
    assert argv[1] == "-c"
    assert argv[2] == _TRAMPOLINE_SRC
    assert argv[3] == str(binary)
    assert argv[4] == "mcp"
    assert len(argv) == 6  # the verified fd is argv[5]
    fd = int(argv[5])
    kwargs = seen["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["pass_fds"] == (fd,)
    # The parent copy of the verified fd is closed after spawn (the
    # child holds its own dup past the exec); that the fd names the
    # verified inode is proven by test_trampoline_fexecve below.
    with pytest.raises(OSError):
        os.fstat(fd)


def test_spawn_refuses_stopped_backend(
    config: DesktopConfig, tmp_path: Path, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DOT [FINDING] 2026-12-03 17:22 (P2, shutdown recovery): shutdown()
    must be able to guarantee that no CUL process starts after it
    returns — so a backend stopped by shutdown must refuse to spawn
    (a pre-fork cancellation), not restart. The check is serialized
    against stop() on the backend lock, immediately before the exec:
    Popen must never run for a stopped backend.
    """
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary")
    digest = hashlib.sha256(b"fake-cul-binary").hexdigest()
    backend = _backend_with_config(config, binary=binary, sha256=digest)

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("Popen must not run for a stopped backend")

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.Popen", _boom)
    monkeypatch.setattr(
        backend,
        "_call",
        lambda method, params, **kwargs: {"serverInfo": {"version": CUL_PINNED_VERSION}},
    )
    monkeypatch.setattr(backend, "_notify", lambda method, params=None, token=None: None)
    backend.stop()  # never spawned: stop() still marks it stopped
    with pytest.raises(DesktopError) as excinfo:
        backend.spawn()
    assert excinfo.value.code == "desktop_unavailable"


def test_spawn_refuses_cancelled_token_before_fork(
    config: DesktopConfig, tmp_path: Path, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex #213 wave 13, P2 4791390036: the run's backend spawn got
    token=None, so a request whose deadline already fired still forked
    a CUL process and handshook for up to 30 s. spawn() checks the
    token immediately before the exec, beside the stopped check and
    under the same lock: a cancelled request never forks. Popen must
    never run for a cancelled token.
    """
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary")
    digest = hashlib.sha256(b"fake-cul-binary").hexdigest()
    backend = _backend_with_config(config, binary=binary, sha256=digest)

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("Popen must not run for a cancelled token")

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.Popen", _boom)
    monkeypatch.setattr(
        backend,
        "_call",
        lambda method, params, **kwargs: {"serverInfo": {"version": CUL_PINNED_VERSION}},
    )
    monkeypatch.setattr(backend, "_notify", lambda method, params=None, token=None: None)
    token = CancelToken(deadline=time.monotonic() - 1.0, request_id="test-cancelled")
    with pytest.raises(RequestTimeoutError) as excinfo:
        backend.spawn(token=token)
    assert excinfo.value.code == "request_timeout"
    assert excinfo.value.request_id == "test-cancelled"


def test_spawn_refuses_after_spawn_then_stop(
    config: DesktopConfig, tmp_path: Path, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same finding, the realistic sequence: spawn a live backend, stop
    it, and a second spawn must refuse instead of restarting it (the
    stopped backend is terminal — the service always uses a fresh
    backend from the factory).
    """
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary")
    digest = hashlib.sha256(b"fake-cul-binary").hexdigest()
    backend = _backend_with_config(config, binary=binary, sha256=digest)

    class _FakeProc:
        pid = 4242
        stdin = io.StringIO()
        stdout = io.StringIO("")
        stderr = io.StringIO("")

        def poll(self) -> int:
            return 0  # already exited: stop() just reaps it, no kill wait

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen(*args: object, **kwargs: object) -> _FakeProc:
        return _FakeProc()

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.Popen", _fake_popen)
    monkeypatch.setattr(
        backend,
        "_call",
        lambda method, params, **kwargs: {"serverInfo": {"version": CUL_PINNED_VERSION}},
    )
    monkeypatch.setattr(backend, "_notify", lambda method, params=None, token=None: None)
    try:
        backend.spawn()
    finally:
        backend.stop()

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("Popen must not run for a stopped backend")

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.Popen", _boom)
    with pytest.raises(DesktopError) as excinfo:
        backend.spawn()
    assert excinfo.value.code == "desktop_unavailable"


def test_trampoline_fexecve_executes_the_verified_inode(tmp_path: Path) -> None:
    """The trampoline runs the fd's inode, not the current file at the path.

    The old script is opened + verified, the path is then replaced by
    rename-over (a CUL update), and the trampoline must still run the
    OLD inode. Without the fd branch the new script would run.
    """
    old = tmp_path / "old.sh"
    new = tmp_path / "new.sh"
    path = tmp_path / "bin.sh"
    old.write_text("#!/bin/sh\necho OLD-INODE-RAN\n", encoding="utf-8")
    new.write_text("#!/bin/sh\necho NEW-INODE-RAN\n", encoding="utf-8")
    os.chmod(old, 0o755)
    os.chmod(new, 0o755)
    os.link(old, path)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.rename(new, path)  # replace the path with a different inode
        assert os.stat(path).st_ino != os.fstat(fd).st_ino
        completed = subprocess.run(
            [sys.executable, "-c", _TRAMPOLINE_SRC, str(path), "mcp", str(fd)],
            capture_output=True,
            text=True,
            timeout=30,
            pass_fds=(fd,),
        )
    finally:
        os.close(fd)
    assert completed.returncode == 0, completed.stderr[-500:]
    assert completed.stdout == "OLD-INODE-RAN\n"


def test_trampoline_without_fd_still_execs_by_path() -> None:
    """No-fd invocation keeps the old behaviour (argv [binary, "mcp"])."""
    assert "--listen" not in _TRAMPOLINE_SRC
    completed = subprocess.run(
        [sys.executable, "-c", _TRAMPOLINE_SRC, "/bin/echo", "mcp"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0
    assert completed.stdout == "mcp\n"


# --- finding 3: screenshot never raises the window ------------------------


def _screenshot_result() -> dict[str, object]:
    caption = {
        "width": 1920,
        "height": 1080,
        "coordinate_width": 1920,
        "coordinate_height": 1080,
        "scale": 1.0,
        "source": "portal",
        "cropped_to_window": True,
        "window_title": "Untitled 1 — Text Editor",
        "format": "png",
    }
    return {
        "content": [
            {"type": "image", "data": _PNG_1X1_B64, "mimeType": "image/png"},
            {"type": "text", "text": json.dumps(caption)},
        ]
    }


def _stub_screenshot_call(
    backend: CulMcpBackend,
    monkeypatch: pytest.MonkeyPatch,
    behaviour: object,
    calls: list[dict[str, object]] | None = None,
) -> None:
    monkeypatch.setattr(backend, "_ensure_live", lambda: None)

    def fake_call_tool(
        name: str, arguments: dict[str, object], *, token: CancelToken | None = None
    ) -> dict[str, object]:
        if calls is not None:
            calls.append({"name": name, "arguments": dict(arguments)})
        assert name == "screenshot"
        if isinstance(behaviour, Exception):
            raise behaviour
        assert isinstance(behaviour, dict)
        return behaviour

    monkeypatch.setattr(backend, "_call_tool", fake_call_tool)


def test_screenshot_passes_raise_window_false(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A window-targeted screenshot is requested with raise_window=false."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    calls: list[dict[str, object]] = []
    _stub_screenshot_call(backend, monkeypatch, _screenshot_result(), calls)
    shot = backend.screenshot(window_id=1)
    assert calls[0]["arguments"]["raise_window"] is False
    assert calls[0]["arguments"]["window_id"] == 1
    assert shot["width"] == 1920
    assert shot["scale"] == 1.0


def test_screenshot_full_screen_without_target_passes_raise_window_false(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full-desktop capture also passes raise_window=false (CUL ignores it without a target)."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    calls: list[dict[str, object]] = []
    _stub_screenshot_call(backend, monkeypatch, _screenshot_result(), calls)
    backend.screenshot(full_screen=True)
    assert calls[0]["arguments"]["raise_window"] is False
    assert "window_id" not in calls[0]["arguments"]


def test_screenshot_unfocused_window_is_typed_window_not_focused(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUL's raise_window=false refusal surfaces as window_not_focused, not backend_error."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    _stub_screenshot_call(
        backend,
        monkeypatch,
        DesktopError(
            "backend_error",
            "tool screenshot failed: raise_window=false requires the requested "
            "window to already be focused",
        ),
    )
    with pytest.raises(DesktopError) as excinfo:
        backend.screenshot(window_id=1)
    assert excinfo.value.code == "window_not_focused"


def test_screenshot_hidden_window_is_typed_window_not_focused(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hidden/minimized target is the same typed refusal (it also needs a raise)."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    _stub_screenshot_call(
        backend,
        monkeypatch,
        DesktopError(
            "backend_error",
            "tool screenshot failed: the requested window is hidden or minimized",
        ),
    )
    with pytest.raises(DesktopError) as excinfo:
        backend.screenshot(window_id=1)
    assert excinfo.value.code == "window_not_focused"


def test_screenshot_other_backend_errors_pass_through(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the unfocused/hidden refusal is remapped; other backend errors are untouched."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    _stub_screenshot_call(
        backend,
        monkeypatch,
        DesktopError("backend_error", "tool screenshot failed: portal blew up"),
    )
    with pytest.raises(DesktopError) as excinfo:
        backend.screenshot(window_id=1)
    assert excinfo.value.code == "backend_error"


def test_screenshot_portal_denial_still_denied(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A portal denial keeps its own code (it is not a focus refusal)."""
    from host_bridge.cul_mcp import CulMcpBackend

    backend = CulMcpBackend(config)
    _stub_screenshot_call(
        backend,
        monkeypatch,
        DesktopError("denied", "tool screenshot failed: portal denied the capture"),
    )
    with pytest.raises(DesktopError) as excinfo:
        backend.screenshot(window_id=1)
    assert excinfo.value.code == "denied"


# --- Codex #213 wave 3, A7: _kill_tree escalates by group liveness ---------

_CHILD_SCRIPT = (
    "import os, signal, sys, time\n"
    "pid_file = sys.argv[1]\n"
    "leader_exits = sys.argv[2] == 'exit'\n"
    "child = os.fork()\n"
    "if child == 0:\n"
    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "    fd = os.open(pid_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)\n"
    "    os.write(fd, str(os.getpid()).encode())\n"
    "    os.close(fd)\n"
    "    time.sleep(30)\n"
    "    os._exit(0)\n"
    "if leader_exits:\n"
    "    os._exit(0)\n"
    "time.sleep(30)\n"
)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_pid_dead(pid: int, *, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def _spawn_leader_with_ignoring_child(
    tmp_path: Path, *, leader_exits: bool
) -> tuple[subprocess.Popen[bytes], int]:
    """A process group whose leader exits (or is SIGTERMed) while a
    SIGTERM-ignoring child survives. Returns (leader Popen, child pid)."""
    pid_file = tmp_path / "child.pid"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _CHILD_SCRIPT,
            str(pid_file),
            "exit" if leader_exits else "wait",
        ],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    child_pid: int | None = None
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if pid_file.exists():
            try:
                child_pid = int(pid_file.read_text().strip())
            except ValueError:
                child_pid = None
            if child_pid is not None:
                break
        time.sleep(0.05)
    assert child_pid is not None, "the child never reported its pid"
    return proc, child_pid


def test_kill_tree_kills_child_after_leader_already_exited(
    config: DesktopConfig, tmp_path: Path
) -> None:
    # Codex #213 wave 3, P1 4765426210: the leader had already exited
    # before stop, so _kill_tree only reaped it and never SIGKILLed the
    # group — the SIGTERM-ignoring child kept the portal session alive.
    proc, child_pid = _spawn_leader_with_ignoring_child(tmp_path, leader_exits=True)
    # The leader exits right after forking; wait for it to be gone.
    deadline = time.monotonic() + 10.0
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.poll() is not None
    assert _pid_alive(child_pid)
    backend = CulMcpBackend(config)
    backend._proc = proc  # type: ignore[assignment]
    try:
        backend._kill_tree()
        assert _wait_pid_dead(child_pid, timeout=5.0)
    finally:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_kill_tree_kills_child_when_leader_dies_on_sigterm(
    config: DesktopConfig, tmp_path: Path
) -> None:
    # Codex #213 wave 3, P1 4765426210: the leader is alive at stop and
    # dies on SIGTERM, but the child ignores it — the old loop ended on
    # the leader's exit (proc.poll()) and skipped the SIGKILL, leaving
    # the child (and the portal session) alive.
    proc, child_pid = _spawn_leader_with_ignoring_child(tmp_path, leader_exits=False)
    assert proc.poll() is None  # leader is alive
    assert _pid_alive(child_pid)
    backend = CulMcpBackend(config)
    backend._proc = proc  # type: ignore[assignment]
    try:
        backend._kill_tree()
        assert _wait_pid_dead(child_pid, timeout=5.0)
    finally:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_kill_tree_with_stale_expected_proc_kills_nothing(
    config: DesktopConfig, tmp_path: Path
) -> None:
    # Gemini #312 round 5, medium (TOCTOU in _kill_tree_if_current):
    # a stale caller must never kill the live proc. The identity
    # check and the claim are one atomic lock section in _kill_tree,
    # so neither _kill_tree(expected=stale) nor
    # _kill_tree_if_current(stale) touches the live tree; a plain
    # stop() afterwards still kills it.
    proc, child_pid = _spawn_leader_with_ignoring_child(tmp_path, leader_exits=False)
    assert proc.poll() is None  # leader is alive
    assert _pid_alive(child_pid)
    backend = CulMcpBackend(config)
    backend._proc = proc  # type: ignore[assignment]
    stale = object()
    try:
        assert backend._kill_tree(expected=stale) is True
        assert proc.poll() is None
        assert _pid_alive(child_pid)
        backend._kill_tree_if_current(stale)
        assert proc.poll() is None
        assert _pid_alive(child_pid)
        backend.stop()
        assert _wait_pid_dead(child_pid, timeout=5.0)
    finally:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class _NeverExitingProc:
    """A proc whose exit is never observed (DOT P1 2026-12-07 21:21).

    Models a leader wedged past SIGKILL: poll() always reports it
    alive and wait() always times out. Only .pid is real (the pid of
    the process the kill body signals).
    """

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def poll(self) -> int | None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        raise subprocess.TimeoutExpired("sleep", timeout if timeout is not None else 0.0)


def test_stop_returns_true_when_tree_confirmed_dead(config: DesktopConfig, tmp_path: Path) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21: stop() reports True only
    # when the tree is confirmed dead — here the SIGTERM-ignoring
    # child forces the SIGKILL escalation and both leader and child
    # die. On unfixed code stop() returned None, so this fails there.
    proc, child_pid = _spawn_leader_with_ignoring_child(tmp_path, leader_exits=False)
    backend = CulMcpBackend(config)
    backend._proc = proc  # type: ignore[assignment]
    try:
        assert backend.stop() is True
        assert _wait_pid_dead(child_pid, timeout=5.0)
    finally:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_stop_returns_false_when_group_survives(config: DesktopConfig, tmp_path: Path) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21: the leader dies but a group
    # member survives the kill (pinned here — e.g. a child wedged in
    # D-state past SIGKILL). stop() must report False, not a normal
    # return. The real group is still SIGKILLed by the kill body;
    # only the confirmation is faked, so cleanup is trivial.
    proc, child_pid = _spawn_leader_with_ignoring_child(tmp_path, leader_exits=False)
    backend = CulMcpBackend(config)
    backend._proc = proc  # type: ignore[assignment]
    try:
        with mock.patch.object(backend, "_group_alive", return_value=True):
            assert backend.stop() is False
        assert _wait_pid_dead(child_pid, timeout=5.0)
    finally:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_stop_returns_false_when_leader_never_exits(
    config: DesktopConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21: the leader's wait times out
    # — the exact branch the finding names (proc.wait TimeoutExpired
    # swallowed, stop() returning normally). The proc stub never
    # reports an exit, so the confirmation is False even though
    # _kill_tree returns normally. The real process still gets
    # SIGTERM from the kill body and dies; only its exit is
    # unobserved. The short wait keeps this fast.
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        backend = CulMcpBackend(config)
        backend._proc = _NeverExitingProc(proc.pid)  # type: ignore[assignment]
        monkeypatch.setattr("host_bridge.cul_mcp.CUL_STOP_WAIT_S", 0.2)
        assert backend.stop() is False
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5.0)


def test_stop_returns_true_when_no_process(config: DesktopConfig) -> None:
    # A backend that never spawned has no tree to kill: stop() is
    # vacuously confirmed. On unfixed code it returned None.
    backend = CulMcpBackend(config)
    assert backend.stop() is True
    assert backend.stopped


def test_stop_reprobes_unconfirmed_kill(config: DesktopConfig, tmp_path: Path) -> None:
    # DOT [FINDING] P1 2026-12-07 21:21 (safe cleanup): a repeat
    # stop() re-probes the recorded group — here the group is faked
    # alive for the first kill and really dead by the second (the
    # first kill's SIGKILL took effect), so the outcome upgrades
    # from False to True without re-signalling.
    proc, child_pid = _spawn_leader_with_ignoring_child(tmp_path, leader_exits=False)
    backend = CulMcpBackend(config)
    backend._proc = proc  # type: ignore[assignment]
    try:
        with mock.patch.object(backend, "_group_alive", return_value=True):
            assert backend.stop() is False
        assert _wait_pid_dead(child_pid, timeout=5.0)
        assert backend.stop() is True
    finally:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_stop_reprobe_does_not_upgrade_when_leader_not_reaped(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] 2026-12-07 22:50: the re-probe must use the SAME
    # criterion as the first STOP (leader reaped AND group dead), not
    # group absence alone. The leader's exit is never observed (the
    # stub's poll() always returns None) while the real group is really
    # dead by the second stop, so the outcome must stay False. On
    # unfixed code the re-probe upgraded on group absence alone and
    # this fails.
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        backend = CulMcpBackend(config)
        backend._proc = _NeverExitingProc(proc.pid)  # type: ignore[assignment]
        monkeypatch.setattr("host_bridge.cul_mcp.CUL_STOP_WAIT_S", 0.2)
        assert backend.stop() is False
        # The real process died on the first stop's SIGTERM; reap it so
        # the group is really gone for the re-probe.
        proc.wait(timeout=5.0)
        assert backend.stop() is False
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5.0)


def test_stop_reprobe_does_not_upgrade_on_group_check_error(
    config: DesktopConfig, tmp_path: Path
) -> None:
    # DOT [FINDING] 2026-12-07 22:50 (composition): the re-probe must
    # not upgrade when the group check itself errors — an OSError from
    # killpg is not evidence the group is gone. The first stop is
    # unconfirmed (group faked alive) with the leader really reaped,
    # so only the erroring group check stands between the outcome and
    # an upgrade. On unfixed code the OSError read as absence and the
    # second stop returned True.
    proc, child_pid = _spawn_leader_with_ignoring_child(tmp_path, leader_exits=False)
    backend = CulMcpBackend(config)
    backend._proc = proc  # type: ignore[assignment]
    try:
        with mock.patch.object(backend, "_group_alive", return_value=True):
            assert backend.stop() is False
        assert _wait_pid_dead(child_pid, timeout=5.0)

        def _raise_einval(pgid: int, sig: int) -> None:
            raise OSError(errno.EINVAL, "Invalid argument")

        with mock.patch("os.killpg", side_effect=_raise_einval):
            assert backend.stop() is False
    finally:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_group_alive_returns_true_on_unexpected_oserror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # DOT [FINDING] 2026-12-07 22:50: a check error is not evidence
    # the group is gone (fail-closed) — an unexpected killpg failure
    # must read as alive, never as absence. On unfixed code this
    # returned False.
    def _raise_einval(pgid: int, sig: int) -> None:
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr("os.killpg", _raise_einval)
    assert CulMcpBackend._group_alive(12345) is True


def test_group_alive_lookup_and_permission_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No regression: ESRCH still means gone, EACCES still means alive.
    def _raise_lookup(pgid: int, sig: int) -> None:
        raise ProcessLookupError(errno.ESRCH, "No such process")

    def _raise_permission(pgid: int, sig: int) -> None:
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr("os.killpg", _raise_lookup)
    assert CulMcpBackend._group_alive(12345) is False
    monkeypatch.setattr("os.killpg", _raise_permission)
    assert CulMcpBackend._group_alive(12345) is True


# --- Codex #213 wave 8, P2 4783631561: D-Bus calls must not take the
# full remaining request deadline ----------------------------------------


def _fake_gdbus_run(monkeypatch: pytest.MonkeyPatch, stdout: str) -> dict[str, object]:
    """Stub ``subprocess.run`` in cul_mcp; returns the captured kwargs."""
    seen: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.update(kwargs)
        return subprocess.CompletedProcess(args=["gdbus"], returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.run", fake_run)
    return seen


def test_get_indicator_state_caps_gdbus_timeout_at_dbus_limit(
    config: DesktopConfig, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With a 120 s control token the gdbus call waited the whole
    # remaining deadline instead of the 10 s D-Bus budget.
    seen = _fake_gdbus_run(monkeypatch, "('{\"visible\": false}',)")
    backend = CulMcpBackend(config)
    token = CancelToken(deadline=time.monotonic() + 120.0, request_id="req-1")
    state = backend.get_indicator_state(token=token)
    assert state == {"visible": False}
    assert seen["timeout"] == 10.0


def test_get_indicator_state_short_token_bounds_gdbus_timeout(
    config: DesktopConfig, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The local cap is an upper bound: a shorter remaining deadline
    # still wins.
    seen = _fake_gdbus_run(monkeypatch, "('{\"visible\": false}',)")
    backend = CulMcpBackend(config)
    token = CancelToken(deadline=time.monotonic() + 5.0, request_id="req-1")
    backend.get_indicator_state(token=token)
    assert seen["timeout"] == pytest.approx(5.0, abs=0.05)


def test_get_indicator_state_without_token_uses_dbus_default(
    config: DesktopConfig, wayland: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _fake_gdbus_run(monkeypatch, "('{\"visible\": false}',)")
    backend = CulMcpBackend(config)
    backend.get_indicator_state(token=None)
    assert seen["timeout"] == 10.0


def test_a11y_bus_address_caps_gdbus_timeout_at_dbus_limit(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same defect as get_indicator_state, second gdbus site.
    seen = _fake_gdbus_run(monkeypatch, "('unix:path=/run/user/1000/bus;',)")
    backend = CulMcpBackend(config)
    token = CancelToken(deadline=time.monotonic() + 120.0, request_id="req-1")
    address = backend._a11y_bus_address_for(token)
    assert address == "unix:path=/run/user/1000/bus;"
    assert seen["timeout"] == 10.0


def test_a11y_bus_address_concurrent_callers_both_get_address(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Audit E03-T10 finding #4: _a11y_bus_address_for set
    # _a11y_bus_address_tried = True BEFORE the gdbus probe, without a
    # lock — a second parallel caller read None and reported a false
    # password_role_unverified. Both callers must get the real address.
    def slow_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        time.sleep(0.3)
        return subprocess.CompletedProcess(
            args=["gdbus"],
            returncode=0,
            stdout="('unix:path=/run/user/1000/bus;',)",
            stderr="",
        )

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.run", slow_run)
    backend = CulMcpBackend(config)
    results: list[str | None] = []
    barrier = threading.Barrier(2)

    def lookup() -> None:
        barrier.wait(timeout=10.0)
        results.append(backend._a11y_bus_address_for(None))

    threads = [threading.Thread(target=lookup, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert not any(thread.is_alive() for thread in threads)
    assert results.count("unix:path=/run/user/1000/bus;") == 2
    assert backend._a11y_bus_address_tried is True


def test_a11y_bus_address_failing_probe_first_never_clobbers_success(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Gemini review on PR #312 (78ccd9f9): two concurrent probes, the
    # failing one finishes FIRST and the succeeding one last — the
    # cached address must end up the good one, not None. Red on the
    # old unconditional finally write (the late success was already
    # correct here; the pin is the reverse order below).
    good = "unix:path=/run/user/1000/bus;"
    loser_returned = threading.Event()
    entered = threading.Barrier(2)

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        # Both callers must be inside the probe (past the tried-flag
        # check) before either finishes; otherwise the late caller
        # reads the cached value instead of probing.
        entered.wait(timeout=10.0)
        if threading.current_thread().name == "loser":
            raise subprocess.TimeoutExpired(cmd="gdbus", timeout=1.0)
        assert loser_returned.wait(timeout=10.0)
        return subprocess.CompletedProcess(
            args=["gdbus"],
            returncode=0,
            stdout=f"('{good}',)",
            stderr="",
        )

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.run", run)
    backend = CulMcpBackend(config)
    results: dict[str, str | None] = {}

    def lookup(name: str) -> None:
        results[name] = backend._a11y_bus_address_for(None)
        if name == "loser":
            loser_returned.set()

    threads = [
        threading.Thread(target=lookup, args=(name,), name=name, daemon=True)
        for name in ("loser", "winner")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert not any(thread.is_alive() for thread in threads)
    assert results == {"loser": None, "winner": good}
    assert backend._a11y_bus_address == good
    assert backend._a11y_bus_address_tried is True
    assert backend._a11y_bus_address_for(None) == good


def test_a11y_bus_address_late_failing_probe_keeps_cached_address(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Gemini review on PR #312 (78ccd9f9): the same race in the other
    # order — the succeeding probe finishes FIRST and the failing one
    # last. Red on the old unconditional finally write: the late
    # TimeoutExpired overwrote the good cached address with None and
    # tried=True disabled password-role enrichment for the rest of
    # the backend life.
    good = "unix:path=/run/user/1000/bus;"
    winner_returned = threading.Event()
    entered = threading.Barrier(2)

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        # Both callers must be inside the probe (past the tried-flag
        # check) before either finishes; otherwise the late caller
        # reads the cached value instead of probing.
        entered.wait(timeout=10.0)
        if threading.current_thread().name == "winner":
            return subprocess.CompletedProcess(
                args=["gdbus"],
                returncode=0,
                stdout=f"('{good}',)",
                stderr="",
            )
        assert winner_returned.wait(timeout=10.0)
        raise subprocess.TimeoutExpired(cmd="gdbus", timeout=1.0)

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.run", run)
    backend = CulMcpBackend(config)
    results: dict[str, str | None] = {}

    def lookup(name: str) -> None:
        results[name] = backend._a11y_bus_address_for(None)
        if name == "winner":
            winner_returned.set()

    threads = [
        threading.Thread(target=lookup, args=(name,), name=name, daemon=True)
        for name in ("winner", "loser")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert not any(thread.is_alive() for thread in threads)
    # Gemini review round 2 on PR #312 (036a6ff5): the failing
    # caller returns the cached address too, not its local None —
    # the parallel success already proved the bus reachable.
    assert results == {"winner": good, "loser": good}
    assert backend._a11y_bus_address == good
    assert backend._a11y_bus_address_tried is True
    assert backend._a11y_bus_address_for(None) == good


def test_a11y_bus_address_failed_lookup_is_not_retried(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The flag fix must not change the documented rule: a failed
    # lookup is never retried within one backend lifetime.
    calls: list[None] = []

    def failing_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(None)
        raise FileNotFoundError("no gdbus")

    monkeypatch.setattr("host_bridge.cul_mcp.subprocess.run", failing_run)
    backend = CulMcpBackend(config)
    assert backend._a11y_bus_address_for(None) is None
    assert backend._a11y_bus_address_tried is True
    assert backend._a11y_bus_address_for(None) is None
    assert len(calls) == 1


def test_atspi_role_caps_gdbus_timeout_at_role_limit(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Already capped (min with _ATSPI_ROLE_TIMEOUT_S): pin the
    # behaviour so a later refactor of the D-Bus helper cannot lift it.
    seen = _fake_gdbus_run(monkeypatch, "(uint32 40,)")
    backend = CulMcpBackend(config)
    token = CancelToken(deadline=time.monotonic() + 120.0, request_id="req-1")
    role = backend._atspi_role("unix:path=/run/user/1000/bus;", ":1.1/org/test/node", token)
    assert role == 40
    assert seen["timeout"] == 5.0


# --- Codex #213 wave 8, P2 4783631597: bound snapshot image data -----


def _image_result(data_b64: str) -> dict[str, object]:
    return {
        "content": [
            {"type": "image", "data": data_b64, "mimeType": "image/png"},
        ]
    }


def test_image_block_refuses_oversized_base64_before_decoding(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The length check runs BEFORE the decode: an overlong payload is
    # refused even when it is not valid base64 at all (the decode
    # itself is the allocation under attack).
    monkeypatch.setattr("host_bridge.cul_mcp._MAX_IMAGE_BASE64_CHARS", 16)
    backend = CulMcpBackend(config)
    with pytest.raises(DesktopError) as excinfo:
        backend._image_block(_image_result("!" * 17))
    assert excinfo.value.code == "screenshot_failed"


def test_image_block_refuses_oversized_decoded_bytes(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Encoded length is under the cap, decoded bytes over it: the
    # post-decode check must catch what the pre-decode check cannot
    # (base64 inflates by 4/3, so a short-looking string can still
    # decode large — here the cap is shrunk to prove the check).
    import base64

    monkeypatch.setattr("host_bridge.cul_mcp._MAX_IMAGE_BYTES", 4)
    backend = CulMcpBackend(config)
    with pytest.raises(DesktopError) as excinfo:
        backend._image_block(_image_result(base64.b64encode(b"12345").decode()))
    assert excinfo.value.code == "screenshot_failed"


def test_image_block_accepts_small_image(config: DesktopConfig) -> None:
    backend = CulMcpBackend(config)
    raw, mime = backend._image_block(_image_result(_PNG_1X1_B64)) or (None, None)
    assert raw is not None and len(raw) > 0
    assert mime == "image/png"


def test_image_caps_cover_real_4k_capture() -> None:
    # Measured worst case for a real 4K capture (2026-12-03): a noise
    # 4K RGB PNG is ~25 MB on disk (~33.2M base64 chars); 4K RGBA
    # pixels are 33,177,600 bytes. The caps must sit above that with
    # margin, or a legitimate full-desktop screenshot is refused.
    from host_bridge.cul_mcp import _MAX_IMAGE_BASE64_CHARS, _MAX_IMAGE_BYTES

    assert _MAX_IMAGE_BYTES > 3840 * 2160 * 4
    assert _MAX_IMAGE_BASE64_CHARS > 34_000_000


def test_read_lines_kills_tree_on_overlong_line(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A misbehaving CUL streaming an unbounded single line must not
    # grow the reply queue without limit: the reader kills the tree
    # and the line is never queued.
    from types import SimpleNamespace

    monkeypatch.setattr("host_bridge.cul_mcp._MAX_REPLY_LINE_CHARS", 10)
    backend = CulMcpBackend(config)
    proc = SimpleNamespace(stdout=io.StringIO("x" * 11 + "\n" + "ok\n"))
    backend._proc = proc  # type: ignore[assignment]
    killed: list[object] = []
    monkeypatch.setattr(backend, "_kill_tree", lambda expected=None: killed.append(expected))
    backend._read_lines()
    assert killed == [proc]
    queued: list[object] = []
    while not backend._lines.empty():
        queued.append(backend._lines.get_nowait())
    assert queued == [None]


def test_read_lines_passes_normal_lines_through(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr("host_bridge.cul_mcp._MAX_REPLY_LINE_CHARS", 10)
    backend = CulMcpBackend(config)
    backend._proc = SimpleNamespace(stdout=io.StringIO('{"a": 1}\n0123456789\n{"b": 2}\n'))  # type: ignore[assignment]
    backend._read_lines()
    queued: list[object] = []
    while not backend._lines.empty():
        queued.append(backend._lines.get_nowait())
    # A line of exactly cap + newline fits the readline limit whole
    # and is queued as-is — only a line that CONTINUES past the cap
    # is killed.
    assert queued == ['{"a": 1}\n', "0123456789\n", '{"b": 2}\n', None]


class _CapturingThread(threading.Thread):
    """Thread that records an exception from its target instead of
    routing it to threading.excepthook (so a test can assert on it)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            super().run()
        except BaseException as exc:  # noqa: BLE001 - observing, not handling
            self.error = exc


def test_stale_kill_request_does_not_claim_replaced_process(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CulMcpBackend(config)
    old_proc = object()
    replacement = mock.Mock()
    replacement.pid = 12345
    replacement.poll.return_value = 0
    replacement.wait.return_value = 0
    backend._proc = old_proc  # type: ignore[assignment]
    monkeypatch.setattr(backend, "_group_alive", lambda pgid: False)

    at_claim = threading.Event()
    allow_claim = threading.Event()
    original_kill = backend._kill_tree

    def gated_kill(expected: object | None = None) -> bool:
        at_claim.set()
        assert allow_claim.wait(timeout=10.0)
        if expected is None:
            return original_kill()
        return original_kill(expected=expected)

    monkeypatch.setattr(backend, "_kill_tree", gated_kill)
    worker = _CapturingThread(target=backend._kill_tree_if_current, args=(old_proc,), daemon=True)
    worker.start()
    try:
        assert at_claim.wait(timeout=10.0)
        with backend._state_lock:
            backend._proc = replacement
    finally:
        allow_claim.set()
        worker.join(timeout=10.0)

    assert not worker.is_alive()
    assert worker.error is None
    assert backend._proc is replacement
    assert not backend.stopped


def test_stale_kill_request_without_process_does_not_stop_backend(config: DesktopConfig) -> None:
    backend = CulMcpBackend(config)
    backend._kill_tree_if_current(object())
    assert backend._proc is None
    assert not backend.stopped


def test_read_lines_overlong_line_does_not_self_join(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] 2026-12-03 13:27 on 5a6f22c: the overlong-line branch
    # calls _kill_tree() from the reader thread, and _kill_tree joins
    # the reader - Thread.join() on the current thread raises
    # RuntimeError instead of completing cleanup. The refusal must
    # complete without joining the calling thread, and the EOF sentinel
    # must still reach the caller.
    monkeypatch.setattr("host_bridge.cul_mcp._MAX_REPLY_LINE_CHARS", 10)
    backend = CulMcpBackend(config)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time\nsys.stdout.write('x' * 11 + '\\n')\n",
            "sys.stdout.flush()\ntime.sleep(30)\n",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    backend._proc = proc  # type: ignore[assignment]
    try:
        reader = _CapturingThread(target=backend._read_lines, daemon=True, name="test-cul-reader")
        backend._reader = reader
        reader.start()
        reader.join(timeout=10.0)
        assert not reader.is_alive()
        assert reader.error is None
        assert backend._proc is None
        assert backend.stopped
        queued: list[object] = []
        while not backend._lines.empty():
            queued.append(backend._lines.get_nowait())
        assert queued == [None]
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=5.0)


def test_stop_works_after_reader_refusal(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] 2026-12-03 13:27: STOP must still work end to end
    # after the reader trips a refusal (overlong line -> _kill_tree
    # from the reader thread): idempotent, no error, backend stopped.
    # Pins the STOP semantics the self-join fix must not change.
    monkeypatch.setattr("host_bridge.cul_mcp._MAX_REPLY_LINE_CHARS", 10)
    backend = CulMcpBackend(config)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time\nsys.stdout.write('x' * 11 + '\\n')\n",
            "sys.stdout.flush()\ntime.sleep(30)\n",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    backend._proc = proc  # type: ignore[assignment]
    try:
        reader = _CapturingThread(target=backend._read_lines, daemon=True, name="test-cul-reader")
        backend._reader = reader
        reader.start()
        reader.join(timeout=10.0)
        assert not reader.is_alive()
        assert reader.error is None
        assert backend.stopped
        # STOP after the refusal: idempotent, no error.
        backend.stop()
        backend.stop()
        assert backend.stopped
        assert backend._proc is None
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=5.0)


def test_concurrent_stop_waits_for_in_flight_kill(config: DesktopConfig) -> None:
    # Codex #213 wave 18, P2 4804371015: _kill_tree took _proc under
    # _state_lock, set it to None, then SIGTERM/SIGKILL-waited OUTSIDE
    # the lock — a concurrent stop() (shutdown, STOP, or another
    # timeout) saw proc=None and returned at once while the process
    # was still alive and the first stop still killing it. The
    # in-flight kill is tracked separately from _proc now: the second
    # stop() waits for it to finish. (CUL_STOP_WAIT_S=4.0: the
    # SIGTERM-ignoring child forces the full wait + SIGKILL.)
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

        done = threading.Event()
        first_result: list[bool] = []

        def first_stop() -> None:
            first_result.append(backend.stop())
            done.set()

        started = time.monotonic()
        worker = threading.Thread(target=first_stop, daemon=True)
        worker.start()
        while backend._proc is not None and time.monotonic() - started < 5.0:
            time.sleep(0.01)
        assert backend._proc is None, "first stop did not claim _proc"
        # Second, concurrent stop — the shutdown()/STOP path. It must
        # wait for the in-flight kill: the child is dead when it
        # returns, and the first stop has finished. Both report the
        # same confirmation (DOT P1 2026-12-07 21:21: the joiner
        # returns the kill's outcome, not just "it finished").
        second_result = backend.stop()
        elapsed = time.monotonic() - started
        assert elapsed > 2.0, "second stop() returned without waiting for the kill"
        assert proc.poll() is not None, "child still alive after second stop()"
        assert done.wait(timeout=10.0), "first stop never finished"
        assert first_result == [True]
        assert second_result is True
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert backend.stopped
        # A third stop after the kill is idempotent and immediate.
        assert backend.stop() is True
        assert backend.stopped
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=5.0)


def test_reader_cleanup_waits_for_in_flight_kill_without_deadlock(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [OBLIGATION] 2026-12-04 21:12, point 3 (wave 18 P2 4804371015):
    # at STOP/shutdown, "backend no longer accepts calls" is not
    # "cleanup finished" — and a thread waiting for the in-flight kill
    # must not deadlock with the reader, which can itself start
    # cleanup. The reader reads an overlong line WHILE a stop() owns
    # the kill: the reader's _kill_tree is the waiter, the stop is the
    # owner. The wait holds no lock (the owner needs none to finish —
    # the completion event is set in a finally), the owner's join of
    # the reader is timeout-bounded (2 s), the event is checked under
    # the lock before waiting (no lost wakeup), and no new kill can
    # clear the event meanwhile (a stopped backend refuses spawn, so
    # no new _proc can appear). All three threads return, the child
    # is dead, and the reader still delivers its EOF sentinel.
    # (CUL_STOP_WAIT_S=4.0: the SIGTERM-ignoring child forces the
    # full wait + SIGKILL.)
    monkeypatch.setattr("host_bridge.cul_mcp._MAX_REPLY_LINE_CHARS", 10)
    child_src = (
        "import os, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "os.write(int(sys.argv[2]), b'R'); "  # readiness
        "os.read(int(sys.argv[1]), 1); "  # wait for the go-byte
        "sys.stdout.write('x' * 11); sys.stdout.flush(); time.sleep(120)"
    )
    backend = CulMcpBackend(config)
    crfd, cwfd = os.pipe()  # control: parent writes the go-byte
    rrfd, rwfd = os.pipe()  # readiness: child writes R
    proc = subprocess.Popen(
        [sys.executable, "-c", child_src, str(crfd), str(rwfd)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
        pass_fds=(crfd, rwfd),
    )
    os.close(crfd)
    os.close(rwfd)
    try:
        assert os.read(rrfd, 1) == b"R", "child did not signal readiness"
        os.close(rrfd)
        assert proc.poll() is None, "child died before the test"
        backend._proc = proc  # type: ignore[assignment]
        reader = _CapturingThread(target=backend._read_lines, daemon=True, name="test-cul-reader")
        backend._reader = reader
        reader.start()
        # Thread A owns the kill: stop() claims _proc, SIGTERM-waits.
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
        # Release the overlong line: the reader reads it and calls
        # _kill_tree WHILE the first stop owns the kill — the reader's
        # cleanup is the waiter, not the owner.
        os.write(cwfd, b"G")
        os.close(cwfd)
        # Main thread is a second waiter (the shutdown()/STOP path).
        backend.stop()
        elapsed = time.monotonic() - started
        assert elapsed > 2.0, "stop() returned without waiting for the kill"
        assert elapsed < 15.0, "stop() wedged — the kill wait deadlocked"
        assert proc.poll() is not None, "child still alive after stop()"
        assert done.wait(timeout=10.0), "first stop never finished"
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        reader.join(timeout=10.0)
        assert not reader.is_alive(), "reader wedged in its _kill_tree wait"
        assert reader.error is None
        assert backend._lines.get(timeout=5.0) is None  # reader's EOF sentinel
        assert backend.stopped
        # A further stop after the kill is idempotent and immediate.
        backend.stop()
        assert backend.stopped
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=5.0)


def test_read_lines_kills_tree_when_total_queue_budget_exceeded(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] 2026-12-03 13:27 on 5a6f22c, part 1: the per-line cap
    # does not bound the TOTAL queued volume - a misbehaving CUL
    # streaming many small lines grows the queue without limit when the
    # caller stops draining. The total budget trips the same fail-closed
    # refusal as an overlong line (tree killed, EOF sentinel delivered).
    from types import SimpleNamespace

    monkeypatch.setattr("host_bridge.cul_mcp._MAX_QUEUE_BYTES", 16)
    backend = CulMcpBackend(config)
    proc = SimpleNamespace(stdout=io.StringIO("012345678\n" * 5))
    backend._proc = proc  # type: ignore[assignment]
    killed: list[object] = []
    monkeypatch.setattr(backend, "_kill_tree", lambda expected=None: killed.append(expected))
    backend._read_lines()
    assert killed == [proc]
    queued: list[object] = []
    while not backend._lines.empty():
        queued.append(backend._lines.get_nowait())
    # Only the lines that fit the budget are queued; the rest never is.
    assert queued == ["012345678\n", None]


def test_call_observes_desktop_unavailable_when_reader_trips_queue_budget(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT [FINDING] 2026-12-03 13:27 on 5a6f22c: the pending _call must
    # observe the refusal as desktop_unavailable, not hang until its own
    # deadline. The child streams small notification lines (wrong id, so
    # _call skips them) until the reader trips the total budget and kills
    # the tree; _call then fails closed. The child waits for the request
    # on stdin first, so _call is inside its wait loop before any line
    # arrives (no start-up race). The flood must outrun _call draining:
    # consumed lines release their queued bytes, so a trickle the caller
    # keeps up with never trips the budget and the call ends at its
    # deadline instead (deterministic under single-core/CI scheduling
    # with only a handful of lines).
    monkeypatch.setattr("host_bridge.cul_mcp._MAX_QUEUE_BYTES", 100)
    backend = CulMcpBackend(config)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time\n"
            "sys.stdin.readline()\n"
            "for _ in range(2000):\n"
            '    sys.stdout.write(\'{"jsonrpc": "2.0", "id": 999, "result": {}}\\n\')\n'
            "    sys.stdout.flush()\n"
            "time.sleep(30)\n",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    backend._proc = proc  # type: ignore[assignment]
    try:
        reader = threading.Thread(target=backend._read_lines, daemon=True, name="test-cul-reader")
        backend._reader = reader
        reader.start()
        started = time.monotonic()
        with pytest.raises(DesktopError) as excinfo:
            backend._call("doctor", None, token=None, default_timeout_s=5.0)
        elapsed = time.monotonic() - started
        assert excinfo.value.code == "desktop_unavailable"
        # The refusal, not the 5 s call deadline, ends the wait.
        assert elapsed < 4.0
        assert backend.stopped
    finally:
        try:
            backend.stop()
        except DesktopError:
            pass
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=5.0)


def test_drain_stderr_truncates_overlong_line(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sweep (DOT [FINDING] 2026-12-03 13:27): _drain_stderr bounded the
    # TOTAL tail but read a single stderr line whole - one unbounded
    # line sat in memory as a single tail entry. The per-line cap keeps
    # the head of the line and discards the rest of that physical line;
    # the following line is still drained normally.
    from types import SimpleNamespace

    monkeypatch.setattr("host_bridge.cul_mcp._STDERR_LINE_CHARS", 10)
    backend = CulMcpBackend(config)
    backend._proc = SimpleNamespace(  # type: ignore[assignment]
        stderr=io.StringIO("x" * 50 + "\n" + "ok\n")
    )
    backend._drain_stderr()
    assert "".join(backend._stderr_tail) == "x" * 10 + "\n" + "ok\n"
    assert all(len(entry) <= 11 for entry in backend._stderr_tail)


def test_read_lines_stale_reader_does_not_poison_new_queue(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Audit E03-T10 finding #5: a reader thread that survives its
    # generation must not deliver lines or the EOF sentinel into the
    # queue a respawn created — a new _call would read EOF and kill
    # the new process. The respawn below mirrors what spawn() does
    # with the shared state (fresh queue, fresh proc, bytes reset).
    import queue
    from types import SimpleNamespace

    backend = CulMcpBackend(config)
    r_old, w_old = os.pipe()
    old_stdout = os.fdopen(r_old, "r", encoding="utf-8", errors="replace", buffering=1)
    w_old_text = os.fdopen(w_old, "w", encoding="utf-8", errors="replace", buffering=1)
    old_proc = SimpleNamespace(stdout=old_stdout)
    backend._proc = old_proc  # type: ignore[assignment]
    old_lines = backend._lines
    reader = threading.Thread(target=backend._read_lines, daemon=True, name="test-cul-reader")
    reader.start()
    try:
        # Prove the reader is live and serving the old generation.
        w_old_text.write('{"probe": 1}\n')
        w_old_text.flush()
        deadline = time.monotonic() + 5.0
        while old_lines.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not old_lines.empty()
        # Respawn: exactly what spawn() does with the shared state.
        new_lines: queue.Queue[str | None] = queue.Queue()
        with backend._state_lock:
            backend._proc = SimpleNamespace(stdout=io.StringIO(""))  # type: ignore[assignment]
            backend._lines = new_lines
            backend._lines_bytes = 0
        # The old proc delivers one more line, then EOF.
        w_old_text.write('{"stale": 1}\n')
        w_old_text.flush()
        w_old_text.close()
        reader.join(timeout=5.0)
        assert not reader.is_alive()
        # The stale line and the old EOF never reach the new queue...
        assert new_lines.empty()
        assert backend._lines_bytes == 0
        # ...and the probe line already delivered stays in the old queue.
        queued: list[object] = []
        while not old_lines.empty():
            queued.append(old_lines.get_nowait())
        assert queued == ['{"probe": 1}\n']
    finally:
        try:
            w_old_text.close()
        except (OSError, ValueError):
            pass
        old_stdout.close()


def test_drain_stderr_stale_thread_does_not_touch_new_tail(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Audit E03-T10 finding #6: same generation rule as _read_lines —
    # a stderr thread that survives its generation must not append to,
    # or trim, the tail a respawn created.
    from types import SimpleNamespace

    backend = CulMcpBackend(config)
    r_old, w_old = os.pipe()
    old_stderr = os.fdopen(r_old, "r", encoding="utf-8", errors="replace", buffering=1)
    w_old_text = os.fdopen(w_old, "w", encoding="utf-8", errors="replace", buffering=1)
    old_proc = SimpleNamespace(stderr=old_stderr)
    backend._proc = old_proc  # type: ignore[assignment]
    old_tail = backend._stderr_tail
    drainer = threading.Thread(target=backend._drain_stderr, daemon=True, name="test-cul-stderr")
    drainer.start()
    try:
        # Prove the drainer is live and serving the old generation.
        w_old_text.write("old\n")
        w_old_text.flush()
        deadline = time.monotonic() + 5.0
        while not old_tail and time.monotonic() < deadline:
            time.sleep(0.01)
        assert old_tail == ["old\n"]
        # Respawn: exactly what spawn() does with the shared state.
        new_tail: list[str] = []
        with backend._state_lock:
            backend._proc = SimpleNamespace(stderr=io.StringIO(""))  # type: ignore[assignment]
            backend._stderr_tail = new_tail
            backend._stderr_chars = 0
        # The old proc delivers one more line, then EOF.
        w_old_text.write("stale\n")
        w_old_text.flush()
        w_old_text.close()
        drainer.join(timeout=5.0)
        assert not drainer.is_alive()
        assert new_tail == []
        assert backend._stderr_chars == 0
        assert old_tail == ["old\n"]
    finally:
        try:
            w_old_text.close()
        except (OSError, ValueError):
            pass
        old_stderr.close()


def test_enrich_password_roles_aborts_after_first_failed_lookup(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex #213 wave 10, P2 4786068908: the enrichment loop kept
    spawning gdbus after the outcome was already unconditionally
    False — the result is all-or-nothing (get_app_state refuses the
    whole tree). Abort on the first unverified role: one lookup, no
    further spawns, same False outcome."""
    from host_bridge.cul_mcp import CulMcpBackend
    from host_bridge.desktop import TreeNode

    backend = CulMcpBackend(config)
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    calls: list[str] = []

    def failing_then_ok(address: str, ref: str, token: object) -> int | None:
        calls.append(ref)
        return None if len(calls) == 1 else 61

    monkeypatch.setattr(backend, "_atspi_role", failing_then_ok)
    nodes = [
        TreeNode(index=1, role="text box", name="A", object_ref=":1.1/org/test/a"),
        TreeNode(index=2, role="text box", name="B", object_ref=":1.1/org/test/b"),
        TreeNode(index=3, role="text box", name="C", object_ref=":1.1/org/test/c"),
    ]
    assert backend._enrich_password_roles(nodes, None) is False
    assert calls == [":1.1/org/test/a"]


def test_enrich_password_roles_spawns_nothing_with_expired_token(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same finding: with an exhausted token every _atspi_role call
    still forks+execs gdbus with timeout 0.0. The token is checked at
    the top of each iteration, before any spawn — zero lookups, False."""
    from host_bridge.cul_mcp import CulMcpBackend
    from host_bridge.desktop import TreeNode
    from host_bridge.fs import CancelToken

    backend = CulMcpBackend(config)
    monkeypatch.setattr(
        backend, "_a11y_bus_address_for", lambda token: "unix:path=/run/user/1000/at-spi/bus;"
    )
    calls: list[str] = []

    def counting_role(address: str, ref: str, token: object) -> int | None:
        calls.append(ref)
        return 61

    monkeypatch.setattr(backend, "_atspi_role", counting_role)
    nodes = [
        TreeNode(index=1, role="text box", name="A", object_ref=":1.1/org/test/a"),
        TreeNode(index=2, role="text box", name="B", object_ref=":1.1/org/test/b"),
    ]
    expired = CancelToken(deadline=time.monotonic() - 1.0, request_id="test-1")
    assert backend._enrich_password_roles(nodes, expired) is False
    # The load-bearing assertion: no lookup was attempted at all (the
    # stub returns success, so a call would have made this True).
    assert calls == []


# --- Codex #213 wave 12, P1 4790338019: keep the walk-incompleteness flag
# after paging/spill. The adapter merged the WALK flag
# (accessibility_tree_truncated — the AT-SPI walk stopped early, DOT 20:41)
# with the TRANSFER flag (accessibility_tree_partial — the compacted tree
# was too large inline) and then overwrote both with ``not complete``,
# where ``complete`` means only "all already-collected nodes arrived".
# A walk-truncated tree laundered to truncated=false and passed
# _require_complete_tree. The fix latches the walk flag from the initial
# response before the fetch: truncated = walk_truncated or not complete.


def _walk_partial_state(
    nodes: list[dict[str, object]],
    *,
    snapshot_id: str,
    spill: dict[str, object] | None = None,
    truncated: bool = True,
    partial: bool = True,
) -> dict[str, object]:
    structured: dict[str, object] = {
        "accessibility_tree": nodes,
        "accessibility_tree_raw_count": len(nodes),
        "accessibility_tree_truncated": truncated,
        "accessibility_tree_partial": partial,
        "snapshot_id": snapshot_id,
        "window_context": {"window_id": 1, "app_id": "org.gnome.TextEditor.desktop"},
        "tree_scoped": True,
        "backend": "linux-atspi",
        "message": "ok",
    }
    if spill is not None:
        structured["accessibility_tree_spill"] = spill
    return {"structuredContent": structured}


def _paging_stub(
    backend: CulMcpBackend,
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, object],
    pages: list[list[dict[str, object]]],
    calls: list[str],
) -> None:
    """Stub _call_tool: one get_app_state, then get_tree_page per page.

    ``pages`` is consumed in order; after it is exhausted the page comes
    back empty (the cached snapshot is exhausted, ended=True).
    """
    monkeypatch.setattr(backend, "_ensure_live", lambda: None)
    remaining = list(pages)

    def fake_call_tool(
        name: str, arguments: dict[str, object], *, token: CancelToken | None = None
    ) -> dict[str, object]:
        calls.append(name)
        if name == "get_app_state":
            return first
        assert name == "get_tree_page"
        page = remaining.pop(0) if remaining else []
        return {"structuredContent": {"accessibility_tree": page}}

    monkeypatch.setattr(backend, "_call_tool", fake_call_tool)


def test_get_app_state_keeps_walk_truncated_after_paging(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Walk stopped early AND the tree was too large inline; the next page
    # is empty (the cached snapshot holds only the collected nodes).
    # The transfer completed — the walk did not — so truncated stays True
    # and the complete-tree gate refuses.
    backend = CulMcpBackend(config)
    calls: list[str] = []
    _paging_stub(
        backend,
        monkeypatch,
        _walk_partial_state(
            [
                {"index": 0, "role": "frame", "name": "Login"},
                {"index": 1, "role": "menu bar", "parent_index": 0},
            ],
            snapshot_id="snap-wave12-paging",
        ),
        pages=[],
        calls=calls,
    )
    state = backend.get_app_state(app_id=EDITOR_APP_ID, window_id=1)
    assert calls == ["get_app_state", "get_tree_page"]
    assert state["truncated"] is True
    with pytest.raises(DesktopError) as excinfo:
        _require_complete_tree(state, "type_text_focused")
    assert excinfo.value.code == "truncated_tree"


def test_get_app_state_keeps_walk_truncated_after_spill(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Same two flags, but the transfer completes via the spill file: the
    # spill holds the whole COMPACTED (collected) tree, so
    # len(merged) >= spill_total is satisfied by construction — it must
    # not clear the walk flag either.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    trees_dir = tmp_path / "computer-use-linux" / "trees"
    trees_dir.mkdir(parents=True)
    spill_nodes = [
        {"index": 0, "role": "frame", "name": "Login"},
        {"index": 1, "role": "menu bar", "parent_index": 0},
    ]
    spill_path = trees_dir / "snap-wave12-spill.json"
    spill_path.write_text(json.dumps(spill_nodes))
    backend = CulMcpBackend(config)
    calls: list[str] = []
    _paging_stub(
        backend,
        monkeypatch,
        _walk_partial_state(
            [{"index": 0, "role": "frame", "name": "Login"}],
            snapshot_id="snap-wave12-spill",
            spill={"node_count": 2, "path": str(spill_path)},
        ),
        pages=[],
        calls=calls,
    )
    state = backend.get_app_state(app_id=EDITOR_APP_ID, window_id=1)
    # The spill path must not page at all.
    assert calls == ["get_app_state"]
    assert len(state["nodes"]) == 2
    assert state["truncated"] is True
    with pytest.raises(DesktopError) as excinfo:
        _require_complete_tree(state, "press_key")
    assert excinfo.value.code == "truncated_tree"


def test_get_app_state_clears_truncated_when_only_transfer_truncated(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Positive control: the walk was COMPLETE (truncated=false) and only
    # the transfer was partial. A successful page fetch completes the
    # transfer, so truncated stays False — the latch must not refuse a
    # complete walk.
    backend = CulMcpBackend(config)
    calls: list[str] = []
    _paging_stub(
        backend,
        monkeypatch,
        _walk_partial_state(
            [{"index": 0, "role": "frame", "name": "Login"}],
            snapshot_id="snap-wave12-transfer-only",
            truncated=False,
            partial=True,
        ),
        pages=[[{"index": 1, "role": "menu bar", "parent_index": 0}]],
        calls=calls,
    )
    state = backend.get_app_state(app_id=EDITOR_APP_ID, window_id=1)
    assert calls == ["get_app_state", "get_tree_page", "get_tree_page"]
    assert len(state["nodes"]) == 2
    assert state["truncated"] is False
    _require_complete_tree(state, "type_text_focused")


def test_get_app_state_keeps_walk_truncated_when_spill_succeeds_without_partial(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The latch pinned directly: truncated=true, partial=false, and the
    # spill read succeeds. The walk flag alone must survive the fetch —
    # the spill total can never prove the walk complete (it counts
    # collected nodes), so a successful spill must not clear it.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    trees_dir = tmp_path / "computer-use-linux" / "trees"
    trees_dir.mkdir(parents=True)
    spill_nodes = [
        {"index": 0, "role": "frame", "name": "Login"},
        {"index": 1, "role": "menu bar", "parent_index": 0},
    ]
    spill_path = trees_dir / "snap-wave12-latch.json"
    spill_path.write_text(json.dumps(spill_nodes))
    backend = CulMcpBackend(config)
    calls: list[str] = []
    _paging_stub(
        backend,
        monkeypatch,
        _walk_partial_state(
            [{"index": 0, "role": "frame", "name": "Login"}],
            snapshot_id="snap-wave12-latch",
            spill={"node_count": 2, "path": str(spill_path)},
            partial=False,
        ),
        pages=[],
        calls=calls,
    )
    state = backend.get_app_state(app_id=EDITOR_APP_ID, window_id=1)
    assert calls == ["get_app_state"]
    assert len(state["nodes"]) == 2
    assert state["truncated"] is True


# --- Codex #213 wave 14 fix-pass (DOT DEC-W14-D41-001, strict D4-1) ------

_STUB_CUL_SRC = '''#!/usr/bin/env python3
"""Minimal stub CUL for the wave-14 E5 tests: answers one initialize
handshake, then stops reading stdin and sleeps — the next large write
fills the 64 KiB pipe and blocks (the production trigger of finding
B)."""
import json
import sys
import time

for line in sys.stdin:
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        continue
    if msg.get("method") == "initialize":
        sys.stdout.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": msg.get("id"),
                    "result": {"serverInfo": {"version": "__CUL_PINNED_VERSION__"}},
                }
            )
            + chr(10)
        )
        sys.stdout.flush()
        break
time.sleep(120)
'''


def _spawn_stub_cul(config: DesktopConfig, tmp_path: Path) -> CulMcpBackend:
    """A real CulMcpBackend spawned from the stub above (real pipe,
    real process group): the initialize handshake succeeds, then the
    stub stops reading stdin."""
    binary = tmp_path / "stub-cul"
    binary.write_text(
        _STUB_CUL_SRC.replace("__CUL_PINNED_VERSION__", CUL_PINNED_VERSION),
        encoding="utf-8",
    )
    os.chmod(binary, 0o755)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    backend = _backend_with_config(config, binary=binary, sha256=digest)
    backend.spawn()
    return backend


def _call_in_worker(
    backend: CulMcpBackend,
    method: str,
    params: dict[str, object],
    token: CancelToken,
) -> _CapturingThread:
    """Run backend._call in a worker thread (bounded join in the
    caller): if the fix regresses, the test fails instead of hanging
    the suite on a blocked write."""
    worker = _CapturingThread(
        target=lambda: backend._call(method, params, token=token, default_timeout_s=30.0),
        daemon=True,
    )
    worker.start()
    return worker


def test_call_kills_backend_on_blocked_write(
    config: DesktopConfig, tmp_path: Path, wayland: None
) -> None:
    # Codex #213 wave 14, P2 4792460314 (class 3, finding B): the
    # production trigger is non-ASCII text — json.dumps with
    # ensure_ascii=True expands Cyrillic x6, so 20k chars are ~120 KB
    # on the wire against a 64 KiB pipe, and the stub has stopped
    # reading stdin. The write must not block past the deadline: the
    # backend is killed, the call raises RequestTimeoutError, and the
    # tx-lock is free for the next call (no wedge).
    backend = _spawn_stub_cul(config, tmp_path)
    proc = backend._proc
    assert proc is not None
    token = CancelToken(deadline=time.monotonic() + 2.0, request_id="wave14-b")
    try:
        worker = _call_in_worker(
            backend,
            "tools/call",
            {"name": "type_text", "arguments": {"text": "ж" * 20000}},
            token,
        )
        worker.join(timeout=30.0)
        assert not worker.is_alive()
        assert isinstance(worker.error, RequestTimeoutError)
    finally:
        backend.stop()
        if proc.poll() is None:
            proc.kill()
    assert backend.stopped
    assert proc.poll() is not None
    assert backend._call_lock.acquire(blocking=False)
    backend._call_lock.release()


def test_call_ascii_text_times_out_via_read_loop(
    config: DesktopConfig, tmp_path: Path, wayland: None
) -> None:
    # Same finding, control: ASCII never overflows the pipe — the same
    # 20k chars are ~20 KB on the wire, the write completes at once,
    # and the timeout comes from the read loop instead (the stub never
    # answers). This pins that the write-deadline change did not break
    # the small-payload path: same RequestTimeoutError, same killed
    # backend (the read loop kills the tree on its own deadline), same
    # free tx-lock.
    backend = _spawn_stub_cul(config, tmp_path)
    proc = backend._proc
    assert proc is not None
    token = CancelToken(deadline=time.monotonic() + 2.0, request_id="wave14-b-ascii")
    try:
        worker = _call_in_worker(
            backend,
            "tools/call",
            {"name": "type_text", "arguments": {"text": "a" * 20000}},
            token,
        )
        worker.join(timeout=30.0)
        assert not worker.is_alive()
        assert isinstance(worker.error, RequestTimeoutError)
    finally:
        backend.stop()
        if proc.poll() is None:
            proc.kill()
    assert backend.stopped
    assert proc.poll() is not None
    assert backend._call_lock.acquire(blocking=False)
    backend._call_lock.release()


def test_is_call_in_flight_true_only_during_call(
    config: DesktopConfig, tmp_path: Path, wayland: None
) -> None:
    # Codex #213 wave 15, P2 4799999757: the daemon-timeout backstop
    # reads is_call_in_flight() on the REAL backend — a stub CUL
    # that never answers keeps the worker inside _call (read loop)
    # until the token fires, so the flag must be True while the
    # worker is stuck and False once it returns. (Regression: the
    # first implementation read RLock.locked(), which does not
    # exist — AttributeError on every backstop consultation.)
    backend = _spawn_stub_cul(config, tmp_path)
    proc = backend._proc
    assert proc is not None
    assert backend.is_call_in_flight() is False
    token = CancelToken(deadline=time.monotonic() + 2.0, request_id="wave15-f4-flag")
    try:
        worker = _call_in_worker(
            backend,
            "tools/call",
            {"name": "type_text", "arguments": {"text": "a"}},
            token,
        )
        # The worker enters _call (the small write completes at
        # once) and then waits in the read loop — the flag must
        # already be True while it is stuck there.
        deadline = time.monotonic() + 10.0
        while not backend.is_call_in_flight():
            if time.monotonic() > deadline or not worker.is_alive():
                break
            time.sleep(0.01)
        assert backend.is_call_in_flight() is True
        worker.join(timeout=30.0)
        assert not worker.is_alive()
        assert isinstance(worker.error, RequestTimeoutError)
        assert backend.is_call_in_flight() is False
    finally:
        backend.stop()
        if proc.poll() is None:
            proc.kill()


def test_is_call_in_flight_matches_only_the_in_flight_token(
    config: DesktopConfig, tmp_path: Path, wayland: None
) -> None:
    # DOT [FINDING] P2 2026-12-04 15:43, residual of wave 15 F4: the
    # backstop must link the stop to the specific cancelled request.
    # The backend records the token of the call currently inside
    # _call; is_call_in_flight(token) is True only for that token —
    # a different request's token never matches a foreign in-flight
    # call, and the no-arg form keeps the old any-call answer.
    backend = _spawn_stub_cul(config, tmp_path)
    proc = backend._proc
    assert proc is not None
    mine = CancelToken(deadline=time.monotonic() + 2.0, request_id="mine")
    other = CancelToken(deadline=time.monotonic() + 30.0, request_id="other")
    assert backend.is_call_in_flight(mine) is False
    assert backend.is_call_in_flight(other) is False
    assert backend.is_call_in_flight() is False
    try:
        worker = _call_in_worker(
            backend,
            "tools/call",
            {"name": "type_text", "arguments": {"text": "a"}},
            mine,
        )
        # The worker enters _call (the small write completes at
        # once) and then waits in the read loop — the flag must
        # already be True for this call's token only, while it is
        # stuck there.
        deadline = time.monotonic() + 10.0
        while not backend.is_call_in_flight():
            if time.monotonic() > deadline or not worker.is_alive():
                break
            time.sleep(0.01)
        assert backend.is_call_in_flight() is True
        assert backend.is_call_in_flight(mine) is True
        assert backend.is_call_in_flight(other) is False
        worker.join(timeout=30.0)
        assert not worker.is_alive()
        assert isinstance(worker.error, RequestTimeoutError)
        assert backend.is_call_in_flight(mine) is False
        assert backend.is_call_in_flight(other) is False
        assert backend.is_call_in_flight() is False
    finally:
        backend.stop()
        if proc.poll() is None:
            proc.kill()


def test_notify_blocked_write_killed_on_deadline(
    config: DesktopConfig, tmp_path: Path, wayland: None
) -> None:
    # Same finding, _notify: a notification is a write too — with a
    # short token a large notification must die on the deadline
    # instead of blocking the caller past it (spawn's own
    # "notifications/initialized" is the live instance of this path).
    backend = _spawn_stub_cul(config, tmp_path)
    proc = backend._proc
    assert proc is not None
    token = CancelToken(deadline=time.monotonic() + 2.0, request_id="wave14-b-notify")
    try:
        worker = _CapturingThread(
            target=lambda: backend._notify(
                "notifications/cancelled",
                {"text": "ж" * 20000},
                token=token,
            ),
            daemon=True,
        )
        worker.start()
        worker.join(timeout=30.0)
        assert not worker.is_alive()
        assert isinstance(worker.error, RequestTimeoutError)
    finally:
        backend.stop()
        if proc.poll() is None:
            proc.kill()
    assert backend.stopped
    assert proc.poll() is not None


def test_spill_read_via_broker_relay_and_honest_degradation(
    config: DesktopConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # §9.3 fix-pass: with a broker client the spill is NOT read from
    # the filesystem (the confined worker has no trees grant — the
    # direct read is what failed on owner-live); only the basename
    # crosses the seam, bound to handle+generation. A relay refusal
    # degrades to None (paging fallback, truncated stays honest).
    from host_bridge.broker import BrokerCapability
    from host_bridge.broker_client import BrokerRemoteError

    calls: list[tuple[object, dict[str, object]]] = []

    class _FakeBroker:
        def request(
            self,
            capability: object,
            params: dict[str, object],
            *,
            timeout_s: float = 10.0,
        ) -> dict[str, object]:
            calls.append((capability, params))
            if params["spill_name"] == "missing.json":
                raise BrokerRemoteError("spill_not_recorded", "not recorded")
            return {
                "nodes": [
                    {"index": 0, "role": "frame", "name": "Files"},
                    {"index": 1, "role": "text", "name": "tail"},
                ]
            }

    backend = CulMcpBackend(config, broker_client=_FakeBroker())  # type: ignore[arg-type]
    backend._broker_handle_id = "handle-1"
    backend._broker_generation = 3
    # The trees directory does not even exist locally: proof the read
    # does not touch the filesystem on the broker path.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "no-such-runtime"))
    spill_path = str(tmp_path / "no-such-runtime/computer-use-linux/trees/snap-1.json")
    nodes = backend._read_spill_file(spill_path)
    assert nodes is not None and len(nodes) == 2
    assert calls == [
        (
            BrokerCapability.CUL_SPILL_READ,
            {"handle_id": "handle-1", "generation": 3, "spill_name": "snap-1.json"},
        )
    ]
    # Relay refusal -> None, never an exception or a fake complete tree.
    missing = str(tmp_path / "no-such-runtime/computer-use-linux/trees/missing.json")
    assert backend._read_spill_file(missing) is None
    # A traversal-shaped basename never reaches the broker.
    assert backend._read_spill_file("/x/trees/a..json") is None
    assert len(calls) == 2
