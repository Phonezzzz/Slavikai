"""E02-T07 — profile secret boundary.

Session cookies in a browser profile are credentials-equivalent state: no
workspace tool and no workspace executor may read the browser profile path,
a workspace root may not be pointed at it, and a symlink from a workspace
into the profile root is blocked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import shared.sandbox as sandbox_module
from core.approval_policy import ApprovalContext, decide_request
from core.browser_lease import BrowserProfileBusyError, acquire_profile_lease
from core.desktop_policy import DesktopPolicyRuntime
from core.desktop_security import DesktopPathSecurity
from core.managed_workspace import ManagedWorkspace, WorkspaceLimits
from shared.models import ToolRequest
from shared.sandbox import is_private_runtime_path
from shared.workspace_binding import WorkspaceUnavailable
from tools.desktop_browser_tool import DesktopBrowserTool, PlaywrightBrowserBackend
from tools.desktop_tools import (
    DesktopArchiveExtractTool,
    DesktopFileDeleteTool,
    DesktopFileReadTool,
    DesktopFileTransferTool,
    DesktopFileWriteTool,
    DesktopShellTool,
)
from tools.workspace_tools import (
    ListFilesTool,
    ReadFileTool,
    set_workspace_root,
    workspace_root_context,
)


@pytest.fixture()
def profile_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    profiles = tmp_path / "browser-profiles"
    leases = tmp_path / "browser-profiles.leases"
    profile_dir = profiles / "local" / "default"
    profile_dir.mkdir(parents=True)
    (profile_dir / "Cookies").write_text("synthetic-cookie-canary", encoding="utf-8")
    leases.mkdir(parents=True)
    (leases / "local").mkdir()
    (leases / "local" / "default.lease").write_text("{}", encoding="utf-8")
    foreign = profiles / "other" / "default"
    foreign.mkdir(parents=True)
    (foreign / "Cookies").write_text("foreign-cookie-canary", encoding="utf-8")
    (leases / "other").mkdir()
    (leases / "other" / "default.lease").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sandbox_module, "BROWSER_PROFILE_STORAGE", profiles)
    monkeypatch.setattr(sandbox_module, "BROWSER_PROFILE_LEASE_STORAGE", leases)
    return profiles


def _request(name: str, args: dict[str, object]) -> ToolRequest:
    return ToolRequest(name=name, args=args)


def test_profile_and_lease_paths_are_private(profile_storage: Path) -> None:
    assert is_private_runtime_path(profile_storage)
    assert is_private_runtime_path(profile_storage / "local" / "default" / "Cookies")
    assert is_private_runtime_path(
        profile_storage.parent / "browser-profiles.leases" / "local" / "default.lease"
    )
    assert not is_private_runtime_path(profile_storage.parent / "ordinary.txt")


def test_workspace_root_cannot_be_profile_dir(profile_storage: Path) -> None:
    with pytest.raises(ValueError, match="закрытому состоянию"):
        set_workspace_root(profile_storage / "local" / "default")


def test_workspace_root_cannot_be_profile_root(profile_storage: Path) -> None:
    with pytest.raises(ValueError, match="закрытому состоянию"):
        set_workspace_root(profile_storage)


def test_read_profile_file_under_parent_root_is_refused(
    profile_storage: Path,
) -> None:
    parent = profile_storage.parent
    with workspace_root_context(parent):
        result = ReadFileTool().handle(
            _request(
                "workspace_read",
                {"path": "browser-profiles/local/default/Cookies"},
            )
        )
    assert not result.ok
    assert "synthetic-cookie-canary" not in str(result.data)


def test_list_under_parent_root_hides_profile_dir(profile_storage: Path) -> None:
    parent = profile_storage.parent
    (parent / "visible.txt").write_text("ok", encoding="utf-8")
    with workspace_root_context(parent):
        result = ListFilesTool().handle(_request("workspace_list", {"recursive": True}))
    assert result.ok
    paths = str(result.data)
    assert "visible.txt" in paths
    assert "browser-profiles" not in paths
    assert "Cookies" not in paths


def test_symlink_from_workspace_to_profile_is_refused(
    profile_storage: Path, tmp_path: Path
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "link").symlink_to(profile_storage / "local" / "default")
    with workspace_root_context(workspace):
        result = ReadFileTool().handle(_request("workspace_read", {"path": "link/Cookies"}))
        listing = ListFilesTool().handle(_request("workspace_list", {"recursive": True}))
    assert not result.ok
    assert "synthetic-cookie-canary" not in str(result.data)
    assert listing.ok
    assert "Cookies" not in str(listing.data)


def test_managed_capture_refuses_symlink_to_profile(profile_storage: Path, tmp_path: Path) -> None:
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="alice")
    (workspace.root / "cookies-link").symlink_to(profile_storage / "local" / "default" / "Cookies")
    with pytest.raises(WorkspaceUnavailable, match="inode"):
        workspace.capture(
            workspace.bind(principal_id="alice", session_id="chat-a"),
            limits=WorkspaceLimits(file_bytes=1024, total_bytes=4096, entries=20, depth=8),
        )


def test_ordinary_workspace_access_still_works(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "note.txt").write_text("hello", encoding="utf-8")
    with workspace_root_context(workspace):
        result = ReadFileTool().handle(_request("workspace_read", {"path": "note.txt"}))
    assert result.ok
    assert result.data["output"] == "hello"


# --- Desktop tools must not bypass the private roots (E02 maintenance) ---
#
# shared/sandbox declares the profile/lease roots private, but only
# workspace tools consulted is_private_runtime_path: DesktopPathSecurity
# classified them normal/ordinary, so desktop read/copy/move/delete/
# write/download/archive/shell relied on require_not_denied alone and
# policy default allowed read/copy/move. Moving a held lease file would
# split the flock onto a new inode; copying a profile exports cookies.


def _desktop_security(tmp_path: Path) -> DesktopPathSecurity:
    return DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop-approvals.json",
    )


def _private_paths(profile_storage: Path) -> list[Path]:
    leases = profile_storage.parent / "browser-profiles.leases"
    return [
        profile_storage,
        profile_storage / "local" / "default" / "Cookies",
        profile_storage / "other" / "default" / "Cookies",
        leases,
        leases / "local" / "default.lease",
        leases / "other" / "default.lease",
    ]


def test_desktop_security_denies_private_roots_and_ancestors(
    profile_storage: Path, tmp_path: Path
) -> None:
    security = _desktop_security(tmp_path)
    for path in _private_paths(profile_storage):
        resolved = security.resolve(str(path))
        assert resolved.protection == "deny", path
        assert resolved.reason == "private_runtime_state", path
    # Ancestor of a private root: deny for mutation / recursive reads,
    # which would carry the private subtree with them.
    ancestor = profile_storage.parent
    assert security.resolve(str(ancestor), mutation=True).protection == "deny"
    assert security.resolve(str(ancestor), includes_descendants=True).protection == "deny"
    # Ordinary host path stays allowed.
    ordinary = tmp_path / "note.txt"
    ordinary.write_text("hello", encoding="utf-8")
    assert security.resolve(str(ordinary)).protection == "normal"


def test_desktop_policy_default_blocks_private_read_and_copy(
    profile_storage: Path, tmp_path: Path
) -> None:
    context = ApprovalContext(
        safe_mode=True,
        session_id="desktop-session",
        approved_categories=set(),
        execution_target="desktop",
        desktop_policy=DesktopPolicyRuntime(),
        desktop_security=_desktop_security(tmp_path),
    )
    cookies = profile_storage / "local" / "default" / "Cookies"
    read, _ = decide_request(
        context=context,
        request=_request("desktop_file_read", {"path": str(cookies)}),
    )
    assert read.status == "block"
    copy, _ = decide_request(
        context=context,
        request=_request(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": str(profile_storage / "local" / "default"),
                "destination": str(tmp_path / "stolen-profile"),
            },
        ),
    )
    assert copy.status == "block"
    ordinary = tmp_path / "note.txt"
    ordinary.write_text("hello", encoding="utf-8")
    allowed, _ = decide_request(
        context=context,
        request=_request("desktop_file_read", {"path": str(ordinary)}),
    )
    assert allowed.status == "allow"


def test_desktop_tools_deny_private_paths(profile_storage: Path, tmp_path: Path) -> None:
    security = _desktop_security(tmp_path)
    cookies = profile_storage / "local" / "default" / "Cookies"
    foreign_cookies = profile_storage / "other" / "default" / "Cookies"
    lease_file = profile_storage.parent / "browser-profiles.leases" / "local" / "default.lease"

    read = DesktopFileReadTool(security).handle(
        _request("desktop_file_read", {"path": str(cookies)})
    )
    assert not read.ok and "synthetic-cookie-canary" not in str(read.data)
    read_foreign = DesktopFileReadTool(security).handle(
        _request("desktop_file_read", {"path": str(foreign_cookies)})
    )
    assert not read_foreign.ok and "foreign-cookie-canary" not in str(read_foreign.data)

    destination = tmp_path / "stolen"
    copied = DesktopFileTransferTool(security).handle(
        _request(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": str(profile_storage / "local" / "default"),
                "destination": str(destination),
            },
        )
    )
    assert not copied.ok and not destination.exists()

    moved_lease = tmp_path / "moved.lease"
    moved = DesktopFileTransferTool(security).handle(
        _request(
            "desktop_file_transfer",
            {"operation": "move", "source": str(lease_file), "destination": str(moved_lease)},
        )
    )
    assert not moved.ok and lease_file.exists() and not moved_lease.exists()

    # Ancestor copy would carry the private subtree: denied too.
    ancestor_copy = DesktopFileTransferTool(security).handle(
        _request(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": str(profile_storage.parent),
                "destination": str(tmp_path / "ancestor-copy"),
            },
        )
    )
    assert not ancestor_copy.ok

    deleted = DesktopFileDeleteTool(security, trash_root=tmp_path / "trash").handle(
        _request("desktop_file_delete", {"path": str(cookies)})
    )
    assert not deleted.ok and cookies.exists()

    written = DesktopFileWriteTool(security).handle(
        _request(
            "desktop_file_write",
            {"path": str(profile_storage / "local" / "default" / "planted"), "content": "x"},
        )
    )
    assert not written.ok
    assert not (profile_storage / "local" / "default" / "planted").exists()

    archive_destination = profile_storage / "local" / "default" / "extracted"
    extracted = DesktopArchiveExtractTool(security).handle(
        _request(
            "desktop_archive_extract",
            {"archive": str(cookies), "destination": str(archive_destination)},
        )
    )
    assert not extracted.ok and not archive_destination.exists()

    shell = DesktopShellTool(security).handle(
        _request("desktop_shell", {"argv": ["cat", str(cookies)]})
    )
    assert not shell.ok and "synthetic-cookie-canary" not in str(shell.data)
    shell_move = DesktopShellTool(security).handle(
        _request(
            "desktop_shell",
            {"argv": ["mv", str(lease_file), str(tmp_path / "shell-moved.lease")]},
        )
    )
    assert not shell_move.ok and lease_file.exists()


class _DownloadPage:
    url = "https://example.test/download"

    def is_closed(self) -> bool:
        return False


def test_browser_download_destination_inside_profile_is_denied(
    profile_storage: Path, tmp_path: Path
) -> None:
    security = _desktop_security(tmp_path)
    backend = PlaywrightBrowserBackend(security, cancelled=lambda: False)
    backend._browser = object()  # type: ignore[assignment]
    backend._context = object()  # type: ignore[assignment]
    backend._pages["page-1"] = _DownloadPage()  # type: ignore[assignment]
    backend._active_page_id = "page-1"
    tool = DesktopBrowserTool(security, backend_factory=lambda: backend)
    destination = profile_storage / "local" / "default" / "downloaded.bin"
    result = tool.handle(
        _request(
            "desktop_browser",
            {
                "operation": "download",
                "selector_type": "text",
                "selector": "Download",
                "destination": str(destination),
            },
        )
    )
    assert not result.ok
    assert not destination.exists()


def test_move_held_lease_is_denied_and_second_acquire_stays_busy(
    profile_storage: Path, tmp_path: Path
) -> None:
    leases = profile_storage.parent / "browser-profiles.leases"
    profile_dir = profile_storage / "local" / "default"
    profile_dir.chmod(0o700)
    lease_path = leases / "local" / "held.lease"
    held = acquire_profile_lease(lease_path, profile_dir=profile_dir, holder="test")
    try:
        security = _desktop_security(tmp_path)
        moved = DesktopFileTransferTool(security).handle(
            _request(
                "desktop_file_transfer",
                {
                    "operation": "move",
                    "source": str(lease_path),
                    "destination": str(tmp_path / "held-moved.lease"),
                },
            )
        )
        assert not moved.ok
        assert lease_path.exists()
        with pytest.raises(BrowserProfileBusyError, match="profile_busy"):
            acquire_profile_lease(lease_path, profile_dir=profile_dir, holder="second")
    finally:
        held.release()
