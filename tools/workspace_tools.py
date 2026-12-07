from __future__ import annotations

import logging
import os
import shutil
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from shared.models import JSONValue, ToolRequest, ToolResult
from shared.patch import apply_unified_patch, validate_patch_contract
from shared.sandbox import (
    crosses_nested_mount,
    is_private_runtime_path,
    read_mount_bindings,
    source_mount_root,
)
from shared.sandbox_execution import sandbox_execution_failure
from shared.tool_capture import MAX_CAPTURE_BYTES, MAX_VIEW_BYTES, ToolCaptureFault
from shared.workspace_binding import WorkspaceFileBudgetExceeded, WorkspaceUnavailable
from tools.terminal_tool import TerminalTool

if TYPE_CHECKING:
    from core.computer_backend import ComputerBackend

SANDBOX_ROOT = Path("sandbox").resolve()
WORKSPACE_ROOT = (SANDBOX_ROOT / "project").resolve()
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
_workspace_root_current: ContextVar[Path | None] = ContextVar(
    "workspace_root_current",
    default=None,
)
ALLOWED_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".css",
    ".html",
    ".sql",
    ".sh",
}
IGNORED_DIR_NAMES = {
    ".git",
    "node_modules",
    "dist",
    "build",
    "venv",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".cache",
}
MAX_FILE_BYTES = 2_000_000  # 2 MB
MAX_TREE_ENTRIES = 2_500
MAX_TREE_DIRS = 800
MAX_TREE_FILES = 1_700
MAX_CHILDREN_PER_DIR = 300


def get_workspace_root() -> Path:
    return _workspace_root_current.get() or WORKSPACE_ROOT


def set_workspace_root(root: str | Path | None) -> Path:
    if root is None:
        _workspace_root_current.set(None)
        return get_workspace_root()
    candidate = _resolve_workspace_root(root)
    _workspace_root_current.set(candidate)
    return candidate


@contextmanager
def workspace_root_context(root: str | Path | None) -> Iterator[Path]:
    candidate: Path | None
    if root is None:
        candidate = None
    else:
        candidate = _resolve_workspace_root(root)
    token = _workspace_root_current.set(candidate)
    try:
        yield get_workspace_root()
    finally:
        _workspace_root_current.reset(token)


def _resolve_workspace_root(root: str | Path) -> Path:
    raw = Path(root).expanduser()
    candidate = raw.resolve()
    if is_private_runtime_path(candidate):
        raise ValueError("Путь относится к закрытому состоянию SlavikAI.")
    if not candidate.exists() or not candidate.is_dir():
        raise ValueError(f"Рабочая директория не найдена: {candidate}")
    return candidate


def _ensure_in_workspace(raw_path: str) -> Path:
    workspace_root = get_workspace_root()
    candidate = (workspace_root / raw_path).resolve()
    if is_private_runtime_path(candidate):
        raise ValueError("Путь относится к закрытому состоянию SlavikAI.")
    try:
        candidate.relative_to(workspace_root)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Путь вне рабочей директории запрещён.") from exc
    return candidate


_MAX_SYMLINK_DEPTH = 40  # kernel MAXSYMLINKS bound: a symlink loop ends in ELOOP.


class _PinnedWorkspace:
    """A pinned workspace-root directory descriptor (S5, DOT RESEARCH 16:55).

    Opens the workspace root once and keeps its file descriptor. Every
    entry a read traversal touches is opened relative to a pinned directory
    descriptor (openat-style, dir_fd), never by re-resolving a path string
    against the live filesystem. A symlink component is resolved by
    readlink plus a walk from the pinned root fd, so a link swapped after
    classification cannot redirect the open outside the pinned root: the
    walk starts at the pinned root fd, and a target escaping the root is
    rejected before any open. The boundary check happens at open time, on
    the pinned object — ``resolve()`` alone is a verified path string, not
    a pinned object, and is never the proof here. The open is non-blocking
    (``O_NONBLOCK``) and the obtained descriptor is fstat-checked: only a
    regular file or a directory is accepted, so a FIFO, socket or device
    can neither block the open nor be read as a workspace entry.

    Display (lexical) paths are tracked separately by the callers: the
    user sees the alias path, the pinned open returns the resolved target
    path used for classification.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass

    def __enter__(self) -> _PinnedWorkspace:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def open(self, rel: Path) -> tuple[int, Path]:
        """Open root-relative ``rel`` via the pinned root fd.

        Returns ``(fd, resolved_rel)``: ``fd`` is a descriptor to the entry
        itself (a directory fd for a directory, a file fd otherwise) and
        ``resolved_rel`` is the root-relative path of the actual target
        after resolving every symlink component. Raises FileNotFoundError
        when the entry does not exist, ValueError when a symlink target
        escapes the root or loops, NotADirectoryError when a non-final
        component is not a directory. The caller owns the returned fd.
        """
        parts = [part for part in rel.parts if part not in ("", ".")]
        return self._open_parts(parts, parent_fd=self.fd, parent_rel=Path("."), depth=0)

    def open_for_write(self, rel: Path, *, create: bool = False) -> tuple[int, Path]:
        """Open root-relative ``rel`` for writing via the pinned root fd.

        Returns ``(fd, resolved_rel)``: ``fd`` is a write descriptor to a
        regular file and ``resolved_rel`` is the root-relative path of the
        actual target after resolving every symlink component. The
        descriptor is opened ``O_WRONLY | O_NONBLOCK`` (plus ``O_CREAT``
        when ``create``) and is fstat-checked — only a regular file is
        accepted — but it is NOT truncated yet: the caller truncates with
        ``os.ftruncate`` after this call, on the same descriptor, so the
        type check always happens before any truncation (there is no
        ``O_TRUNC`` on the open). A FIFO without a reader fails the open
        (``ENXIO``); a FIFO with a reader, a socket or a device is
        rejected by the fstat check before any byte is written or
        truncated. The caller owns the returned fd.

        Raises FileNotFoundError when the entry (or its parent) does not
        exist and ``create`` is False, ValueError when a symlink target
        escapes the root or loops, or the entry is not a regular file,
        NotADirectoryError when a non-final component is not a directory.
        """
        parts = [part for part in rel.parts if part not in ("", ".")]
        if not parts:
            raise ValueError("Запись в корень рабочей директории запрещена.")
        parent_rel = Path(*parts[:-1]) if len(parts) > 1 else Path(".")
        name = parts[-1]
        parent_fd, parent_resolved = self.open(parent_rel)
        try:
            return self._open_write_final(parent_fd, parent_resolved, name, create=create, depth=0)
        finally:
            os.close(parent_fd)

    def _open_write_final(
        self,
        parent_fd: int,
        parent_rel: Path,
        name: str,
        *,
        create: bool,
        depth: int = 0,
    ) -> tuple[int, Path]:
        """Open the final path component for writing, relative to a pinned parent fd.

        Opens with ``O_WRONLY | O_NONBLOCK | O_NOFOLLOW`` (plus
        ``O_CREAT`` when ``create``) and fstat-checks the obtained
        descriptor: only a regular file is accepted, before any
        truncation. A symlink is resolved by readlink plus a walk from
        the pinned root fd, so a link swapped after the path check cannot
        redirect the write outside the pinned root.
        """
        try:
            fd = os.open(
                name,
                os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW | (os.O_CREAT if create else 0),
                0o666,
                dir_fd=parent_fd,
            )
        except OSError as exc:
            # A symlink is refused by O_NOFOLLOW (ELOOP). Confirm it is a
            # link with readlink; any other failure keeps the original error.
            try:
                target = os.readlink(name, dir_fd=parent_fd)
            except OSError:
                raise exc from None
            target_rel = self._resolve_link_target(parent_rel, target)
            if depth >= _MAX_SYMLINK_DEPTH:
                raise ValueError("Слишком много уровней символических ссылок.") from None
            return self._open_write_rel(target_rel, create=create, depth=depth + 1)
        # Metadata check, separate from the open, on the actually obtained
        # descriptor — and before any truncation: only a regular file may
        # be written. A FIFO, socket or device is rejected here; nothing
        # has been truncated yet (there is no O_TRUNC on the open).
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode):
            os.close(fd)
            raise ValueError(f"Запись в специальный файл запрещена: {parent_rel / name}")
        return fd, parent_rel / name

    def _open_write_rel(self, rel: Path, *, create: bool, depth: int) -> tuple[int, Path]:
        """Open a symlink target (root-relative) for writing, from the pinned root."""
        parts = [part for part in rel.parts if part not in ("", ".")]
        if not parts:
            raise ValueError("Запись в корень рабочей директории запрещена.")
        parent_rel = Path(*parts[:-1]) if len(parts) > 1 else Path(".")
        name = parts[-1]
        parent_fd, parent_resolved = self.open(parent_rel)
        try:
            return self._open_write_final(
                parent_fd, parent_resolved, name, create=create, depth=depth
            )
        finally:
            os.close(parent_fd)

    def _open_parts(
        self,
        parts: list[str],
        *,
        parent_fd: int,
        parent_rel: Path,
        depth: int,
    ) -> tuple[int, Path]:
        if not parts:
            return os.dup(parent_fd), parent_rel
        part, *rest = parts
        if part == "..":
            raise ValueError("Путь вне рабочей директории запрещён.")
        try:
            # O_NONBLOCK: the entry type is not known yet, and a plain
            # O_RDONLY open blocks on a FIFO until a writer appears (DOT
            # FINDING P1, PR #234). A special file must never block the open:
            # it is rejected by the fstat check below, on the descriptor.
            fd = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
        except OSError as exc:
            # A symlink is refused by O_NOFOLLOW (ELOOP, or ENOTDIR when a
            # directory was requested). Confirm it is a link with readlink;
            # any other failure keeps the original error.
            try:
                target = os.readlink(part, dir_fd=parent_fd)
            except OSError:
                raise exc from None
            target_rel = self._resolve_link_target(parent_rel, target)
            if depth >= _MAX_SYMLINK_DEPTH:
                raise ValueError("Слишком много уровней символических ссылок.") from None
            target_fd, target_resolved = self._open_parts(
                [p for p in target_rel.parts if p not in ("", ".")],
                parent_fd=self.fd,
                parent_rel=Path("."),
                depth=depth + 1,
            )
            if not rest:
                return target_fd, target_resolved
            try:
                return self._open_parts(
                    rest, parent_fd=target_fd, parent_rel=target_resolved, depth=depth + 1
                )
            finally:
                os.close(target_fd)
        # Metadata check, separate from the open, on the actually obtained
        # descriptor: only a regular file or a directory may be traversed or
        # read. A FIFO, socket or device is not a workspace entry; it is
        # rejected here, before any read, instead of hanging the open.
        mode = os.fstat(fd).st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            os.close(fd)
            raise ValueError(f"Запись не является файлом или директорией: {parent_rel / part}")
        if not rest:
            return fd, parent_rel / part
        try:
            if not stat.S_ISDIR(mode):
                raise NotADirectoryError(f"Не директория: {parent_rel / part}")
            return self._open_parts(rest, parent_fd=fd, parent_rel=parent_rel / part, depth=depth)
        finally:
            os.close(fd)

    def _resolve_link_target(self, parent_rel: Path, target: str) -> Path:
        """Resolve a readlink target to a root-relative path (lexical only).

        Absolute targets must stay under the root; relative targets resolve
        against the link's parent directory, normalising "." and ".."
        lexically. Raises ValueError when the target escapes the root.
        No filesystem access happens here: the caller walks the result
        from the pinned root fd, so a later swap cannot redirect it.
        """
        if os.path.isabs(target):
            try:
                rel = Path(target).relative_to(self.root)
            except ValueError as exc:
                raise ValueError("Путь вне рабочей директории запрещён.") from exc
            return _normalize_rel_parts(list(rel.parts))
        parent_parts: list[str] = [] if str(parent_rel) == "." else list(parent_rel.parts)
        return _normalize_rel_parts(parent_parts + list(Path(target).parts))


def _normalize_rel_parts(parts: list[str]) -> Path:
    """Normalise root-relative parts lexically ("." and "..").

    Raises ValueError when ".." would escape the root. A target such as
    "/root/real/../other" stays inside the root and must not be rejected
    just because ``relative_to`` keeps the ".." component.
    """
    out: list[str] = []
    for piece in parts:
        if piece in ("", "."):
            continue
        if piece == "..":
            if not out:
                raise ValueError("Путь вне рабочей директории запрещён.")
            out.pop()
            continue
        out.append(piece)
    return Path(*out) if out else Path(".")


def _workspace_rel_from_raw(raw_path: str, *, base_root: Path) -> Path:
    """Turn a user-supplied workspace path into a lexical root-relative path.

    Normalises "." and ".." lexically (no filesystem access) and rejects
    absolute paths outside the root and ".." escaping the root. Symlinks
    are NOT resolved here: the caller opens the result via the pinned root
    descriptor, which resolves symlinks under the pinned root.
    """
    candidate = Path(raw_path)
    if candidate.is_absolute():
        try:
            rel = candidate.relative_to(base_root)
        except ValueError as exc:
            raise ValueError("Путь вне рабочей директории запрещён.") from exc
        return _normalize_rel_parts(list(rel.parts))
    return _normalize_rel_parts(list(candidate.parts))


def _classify_pinned_entry(
    display_name: str, resolved_rel: Path, fd: int, *, base_root: Path
) -> str | None:
    """Classify one pinned entry for list/search (S5, DOT RESEARCH 16:55).

    ``fd`` is a pinned descriptor to the entry (opened via _PinnedWorkspace)
    and ``resolved_rel`` is the root-relative path of its actual target.
    Returns "dir" / "file" when the entry is visible, None when it must be
    skipped. Boundary is already enforced by the pinned open; this checks
    only visibility on the resolved target — hidden name, private runtime
    path, ignored directory name, allowed extension — plus the lexical
    display name (a hidden alias name stays hidden even when its target
    is visible). The entry kind comes from the pinned fd, never from a
    re-resolved path.
    """
    if display_name.startswith("."):
        return None
    resolved = base_root / resolved_rel
    if is_private_runtime_path(resolved):
        return None
    for part in resolved_rel.parts:
        if part.startswith("."):
            return None
        if part in IGNORED_DIR_NAMES:
            return None
    mode = os.fstat(fd).st_mode
    if stat.S_ISDIR(mode):
        return "dir"
    if stat.S_ISREG(mode) and _is_allowed_workspace_file(resolved):
        return "file"
    return None


def _check_start_path(target: Path, *, base_root: Path) -> None:
    """Reject a list/search starting path whose components break visibility.

    The target is already resolved and contained (via _ensure_in_workspace).
    Every component below the root must be visible: no hidden names, no
    ignored directory names, no private runtime path. Raises ValueError
    otherwise.
    """
    if is_private_runtime_path(target):
        raise ValueError("Путь относится к закрытому состоянию SlavikAI.")
    try:
        rel = target.relative_to(base_root)
    except ValueError as exc:
        raise ValueError("Путь вне рабочей директории запрещён.") from exc
    for part in rel.parts:
        if part.startswith("."):
            raise ValueError("Скрытый путь недоступен для просмотра.")
        if part in IGNORED_DIR_NAMES:
            raise ValueError("Каталог недоступен для просмотра.")


def _read_binary_handle(handle: BinaryIO, *, limit: int) -> tuple[str, int, bool]:
    raw = handle.read(limit + 1)
    truncated = len(raw) > limit
    prefix = raw[:limit]
    while prefix:
        try:
            content = prefix.decode("utf-8")
            break
        except UnicodeDecodeError as exc:
            if not truncated or exc.reason != "unexpected end of data" or exc.end != len(prefix):
                raise ValueError("Файл не является корректным UTF-8 текстом.") from exc
            prefix = prefix[: exc.start]
    else:
        content = ""
    return content, len(prefix), truncated


def _read_fd_content(fd: int, *, max_bytes: int | None = None) -> tuple[str, int, bool]:
    """Read a file from an already-open pinned descriptor (S5).

    The caller owns ``fd`` (it is not closed here). The size cap and UTF-8
    decoding are the same as _read_file; the bytes come from the pinned
    descriptor, not from a path re-resolved after the check.
    """
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise FileNotFoundError("Файл не найден.")
    size = os.fstat(fd).st_size
    if size > MAX_FILE_BYTES:
        raise ValueError("Файл слишком большой для чтения.")
    if max_bytes is not None and (max_bytes <= 0 or max_bytes > MAX_FILE_BYTES):
        raise ValueError(f"max_bytes должен быть в диапазоне 1..{MAX_FILE_BYTES}.")
    limit = max_bytes or MAX_FILE_BYTES
    with os.fdopen(fd, "rb", closefd=False) as handle:
        return _read_binary_handle(handle, limit=limit)


def _write_text_file(path: Path, content: str, *, create: bool) -> None:
    """Write UTF-8 text to a workspace file through the pinned root.

    The write-side choke point (DEC-E04-T02-BUDGET-001, S5; DOT FINDING
    20:03): the file is opened for writing through the pinned workspace
    root (``_PinnedWorkspace.open_for_write``), never by re-opening a
    path string. Every component is opened relative to a pinned directory
    descriptor, and a symlink target escaping the root is rejected before
    the write open — so a link swapped between the path check and the
    open cannot redirect the write outside the pinned root. The obtained
    descriptor is fstat-checked (only a regular file) and only then
    truncated with ``os.ftruncate`` on the same descriptor, so the type
    check always happens before any truncation: there is no ``O_TRUNC``
    on the open. A FIFO without a reader fails the open (``ENXIO``); a
    FIFO with a reader, a socket or a device is rejected by the fstat
    check before any byte is written or truncated. Like the read side,
    this does not prove device-open safety: opening a device may have
    driver-level side effects; only the absence of written bytes, of
    truncation, and of a hang is guaranteed.
    """
    root = get_workspace_root()
    rel = path.relative_to(root)
    with _PinnedWorkspace(root) as pinned:
        fd, _resolved_rel = pinned.open_for_write(rel, create=create)
        try:
            os.ftruncate(fd, 0)
            with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as handle:
                handle.write(content)
        finally:
            os.close(fd)


def _is_allowed_workspace_file(path: Path) -> bool:
    return path.suffix.lower() in ALLOWED_EXTENSIONS


# Patch application lives in shared.patch (E03-T04 extraction): one
# implementation for the sandbox workspace_patch tool and the Owner
# Host Bridge host.fs.patch capability. Private aliases keep the
# historical import surface of this module.
_validate_patch_contract = validate_patch_contract
_apply_unified_patch = apply_unified_patch


class ListFilesTool:
    class _WalkState:
        def __init__(self, *, max_depth_applied: int) -> None:
            self.returned_entries = 0
            self.returned_dirs = 0
            self.returned_files = 0
            self.max_depth_applied = max_depth_applied
            self.truncated_reasons: set[str] = set()

        def _mark(self, reason: str) -> None:
            self.truncated_reasons.add(reason)

        def can_append_dir(self) -> bool:
            if self.returned_entries >= MAX_TREE_ENTRIES:
                self._mark("max_entries")
                return False
            if self.returned_dirs >= MAX_TREE_DIRS:
                self._mark("max_dirs")
                return False
            return True

        def can_append_file(self) -> bool:
            if self.returned_entries >= MAX_TREE_ENTRIES:
                self._mark("max_entries")
                return False
            if self.returned_files >= MAX_TREE_FILES:
                self._mark("max_files")
                return False
            return True

        def consume_dir(self) -> None:
            self.returned_entries += 1
            self.returned_dirs += 1

        def consume_file(self) -> None:
            self.returned_entries += 1
            self.returned_files += 1

        def global_limit_reached(self) -> bool:
            return (
                self.returned_entries >= MAX_TREE_ENTRIES
                or self.returned_dirs >= MAX_TREE_DIRS
                or self.returned_files >= MAX_TREE_FILES
            )

        def meta(self) -> dict[str, JSONValue]:
            return {
                "returned_entries": self.returned_entries,
                "returned_dirs": self.returned_dirs,
                "returned_files": self.returned_files,
                "truncated": bool(self.truncated_reasons),
                "truncated_reasons": sorted(self.truncated_reasons),
                "max_depth_applied": self.max_depth_applied,
                "max_entries": MAX_TREE_ENTRIES,
                "max_dirs": MAX_TREE_DIRS,
                "max_files": MAX_TREE_FILES,
                "max_children_per_dir": MAX_CHILDREN_PER_DIR,
            }

    def handle(self, request: ToolRequest) -> ToolResult:
        root = get_workspace_root()
        raw_path = str(request.args.get("path") or "").strip()
        recursive = bool(request.args.get("recursive", False))
        max_depth_raw = request.args.get("max_depth")
        max_depth = 12
        if isinstance(max_depth_raw, int) and max_depth_raw >= 0:
            max_depth = max_depth_raw
        max_depth_applied = max_depth if recursive else 0
        state = self._WalkState(max_depth_applied=max_depth_applied)

        try:
            rel = Path(".") if not raw_path else _workspace_rel_from_raw(raw_path, base_root=root)
            with _PinnedWorkspace(root) as pinned:
                target_fd, target_resolved = pinned.open(rel)
                try:
                    _check_start_path(root / target_resolved, base_root=root)
                    if not stat.S_ISDIR(os.fstat(target_fd).st_mode):
                        return ToolResult.failure(
                            f"Директория не найдена: {root / target_resolved}"
                        )
                    tree, _ = self._walk(
                        pinned,
                        target_fd,
                        display_rel=target_resolved,
                        base_root=root,
                        recursive=recursive,
                        depth=0,
                        max_depth=max_depth,
                        state=state,
                    )
                finally:
                    os.close(target_fd)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))
        return ToolResult.success(
            {
                "output": "ok",
                "tree": tree,
                "path": str(target_resolved) if target_resolved != Path(".") else "",
                "tree_meta": state.meta(),
            }
        )

    def _dir_has_visible_children(
        self,
        pinned: _PinnedWorkspace,
        dir_fd: int,
        *,
        display_rel: Path,
        base_root: Path,
    ) -> bool:
        """Whether a pinned directory has any visible child (S5).

        ``dir_fd`` is a pinned descriptor to the directory and
        ``display_rel`` its lexical path relative to the root. Children are
        classified from their pinned open, so a swapped link cannot fake a
        visible child outside the root.
        """
        try:
            with os.scandir(dir_fd) as entries:
                names = [entry.name for entry in entries]
        except Exception:  # noqa: BLE001
            return False
        for name in names:
            display = display_rel / name
            try:
                fd, resolved_rel = pinned.open(display)
            except Exception:  # noqa: BLE001
                continue
            try:
                if _classify_pinned_entry(name, resolved_rel, fd, base_root=base_root) is not None:
                    return True
            finally:
                os.close(fd)
        return False

    def _walk(
        self,
        pinned: _PinnedWorkspace,
        dir_fd: int,
        *,
        display_rel: Path,
        base_root: Path,
        recursive: bool,
        depth: int,
        max_depth: int,
        state: _WalkState,
    ) -> tuple[list[dict[str, JSONValue]], bool]:
        """Walk one pinned directory (S5).

        ``dir_fd`` is a pinned descriptor to the directory being listed and
        ``display_rel`` its lexical path relative to the root (what the user
        sees). Every child is opened via the pinned root before it is
        classified or read, so the listing, ``has_children`` and the
        recursion all act on the pinned object, never on a path string
        re-resolved after the check.
        """
        entries: list[dict[str, JSONValue]] = []
        children_truncated = False
        try:
            with os.scandir(dir_fd) as it:
                dir_entries = list(it)
        except Exception:  # noqa: BLE001
            return entries, children_truncated

        # Sort dirs first, then files, each by name. A symlink's kind is
        # its target's kind, so resolve symlinks once to learn it; the
        # descriptor is closed right away and the entry is re-opened
        # (pinned) when processed, so a swap in between cannot redirect it.
        def sort_key(entry: os.DirEntry[str]) -> tuple[bool, str]:
            if entry.is_symlink():
                try:
                    fd, _resolved = pinned.open(display_rel / entry.name)
                except Exception:  # noqa: BLE001
                    return (True, entry.name.lower())
                try:
                    return (not stat.S_ISDIR(os.fstat(fd).st_mode), entry.name.lower())
                finally:
                    os.close(fd)
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                is_dir = False
            return (not is_dir, entry.name.lower())

        dir_entries.sort(key=sort_key)

        visible_children = 0
        for entry in dir_entries:
            name = entry.name
            display = display_rel / name
            try:
                fd, child_resolved = pinned.open(display)
            except Exception:  # noqa: BLE001
                continue
            try:
                kind = _classify_pinned_entry(name, child_resolved, fd, base_root=base_root)
                if kind is None:
                    continue
                is_dir = kind == "dir"
                if visible_children >= MAX_CHILDREN_PER_DIR:
                    state._mark("max_children_per_dir")
                    children_truncated = True
                    break
                visible_children += 1
                if is_dir:
                    if not state.can_append_dir():
                        children_truncated = True
                        break
                    state.consume_dir()
                    node: dict[str, JSONValue] = {
                        "name": name,
                        "type": "dir",
                        "path": str(display),
                        "has_children": self._dir_has_visible_children(
                            pinned, fd, display_rel=display, base_root=base_root
                        ),
                    }
                    if recursive and depth < max_depth:
                        children, node_children_truncated = self._walk(
                            pinned,
                            fd,
                            display_rel=display,
                            base_root=base_root,
                            recursive=recursive,
                            depth=depth + 1,
                            max_depth=max_depth,
                            state=state,
                        )
                        node["children"] = children
                        if node_children_truncated:
                            node["children_truncated"] = True
                    entries.append(node)
                    if state.global_limit_reached() and state.truncated_reasons:
                        children_truncated = True
                        break
                    continue

                if not state.can_append_file():
                    children_truncated = True
                    break
                state.consume_file()
                entries.append({"name": name, "type": "file", "path": str(display)})
            finally:
                os.close(fd)
        return entries, children_truncated


class ReadFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        if not raw_path:
            return ToolResult.failure("Не указан путь файла.")
        max_bytes_raw = request.args.get("max_bytes")
        if max_bytes_raw is not None and type(max_bytes_raw) is not int:
            return ToolResult.failure("max_bytes должен быть целым числом.")
        max_bytes = max_bytes_raw if type(max_bytes_raw) is int else None
        try:
            root = get_workspace_root()
            rel = _workspace_rel_from_raw(raw_path, base_root=root)
            with _PinnedWorkspace(root) as pinned:
                fd, resolved_rel = pinned.open(rel)
                try:
                    resolved = root / resolved_rel
                    if is_private_runtime_path(resolved):
                        raise ValueError("Путь относится к закрытому состоянию SlavikAI.")
                    if not _is_allowed_workspace_file(resolved):
                        return ToolResult.failure("Расширение файла запрещено для чтения.")
                    content, bytes_read, truncated = _read_fd_content(fd, max_bytes=max_bytes)
                finally:
                    os.close(fd)
            return ToolResult.success(
                {
                    "output": content,
                    "path": str(root / resolved_rel),
                    "bytes_read": bytes_read,
                    "truncated": truncated,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


def _workspace_subtree(path: Path) -> Iterator[Path]:
    yield path
    with os.scandir(path) as entries:
        for entry in entries:
            child = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                yield from _workspace_subtree(child)
            else:
                yield child


def _admit_workspace_write(
    request: ToolRequest,
    path: Path,
    *,
    destination: Path | None = None,
    create_parents: bool = False,
    subtree: bool = False,
    writes_bytes: bool = False,
) -> dict[str, JSONValue] | None:
    if subtree:
        mounts = read_mount_bindings()
        if not mounts or crosses_nested_mount(path, mounts):
            raise ValueError("Операция с каталогом требует проверяемых границ монтирования.")
        mount_root = source_mount_root(path, mounts)
        if is_private_runtime_path(path, includes_descendants=True) or (
            mount_root is not None
            and is_private_runtime_path(mount_root, includes_descendants=True)
        ):
            raise ValueError("Каталог содержит закрытое состояние SlavikAI.")
    budget = request.workspace_file_budget
    if budget is None:
        return None

    root = get_workspace_root()
    if writes_bytes:
        try:
            info = path.stat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise WorkspaceUnavailable("Файловые эффекты записи нельзя ограничить одним путём.")

    paths: set[str] = set()
    remaining = budget.limit - len(budget.touched_paths)

    def include(candidate: Path) -> None:
        nonlocal remaining
        relative = candidate.relative_to(root).as_posix()
        if relative == ".":
            raise WorkspaceUnavailable("Изменение корня workspace запрещено.")
        if relative not in paths and relative not in budget.touched_paths:
            if remaining <= 0:
                raise WorkspaceFileBudgetExceeded("Файловый бюджет исчерпан до начала записи.")
            remaining -= 1
        paths.add(relative)

    for source in _workspace_subtree(path) if subtree else (path,):
        include(source)
        if destination is not None:
            include(destination / source.relative_to(path))

    if create_parents:
        parent = (destination or path).parent
        while not parent.exists():
            include(parent)
            parent = parent.parent

    return {"workspace_changed_paths": sorted(paths)}


class WriteFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        content = request.args.get("content", "")
        if not raw_path:
            return ToolResult.failure("Не указан путь файла.")
        if not isinstance(content, str):
            return ToolResult.failure("content должен быть строкой.")
        try:
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return ToolResult.failure("Расширение файла запрещено для записи.")
            # F1 (Codex round 12): the binder must tell a fresh
            # creation from a replacement — this handler always
            # overwrites, so the tool reports the fact itself,
            # fixed at effect time, and the binder consumes it.
            existed = path.exists()
            effects = _admit_workspace_write(request, path, create_parents=True, writes_bytes=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_text_file(path, content, create=True)
            return ToolResult.success(
                {"output": "Файл сохранён.", "path": str(path), "existed": existed}, meta=effects
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class CreateFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        content = request.args.get("content", "")
        overwrite = bool(request.args.get("overwrite", False))
        if not raw_path:
            return ToolResult.failure("Не указан путь файла.")
        if not isinstance(content, str):
            return ToolResult.failure("content должен быть строкой.")
        try:
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return ToolResult.failure("Расширение файла запрещено для создания.")
            # F1 (Codex round 12): the binder must tell a fresh
            # creation from a replacement — the overwrite flag is
            # only a permission (checked only when the path already
            # exists), so the tool reports the fact itself, fixed
            # at effect time, and the binder consumes it.
            existed = path.exists()
            if existed and path.is_dir():
                return ToolResult.failure("По указанному пути уже существует директория.")
            if existed and not overwrite:
                return ToolResult.failure("Файл уже существует. Укажите overwrite=true.")
            effects = _admit_workspace_write(request, path, create_parents=True, writes_bytes=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_text_file(path, content, create=True)
            return ToolResult.success(
                {"output": "Файл создан.", "path": str(path), "existed": existed}, meta=effects
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class RenameFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        old_path_raw = str(request.args.get("old_path") or "").strip()
        new_path_raw = str(request.args.get("new_path") or "").strip()
        if not old_path_raw or not new_path_raw:
            return ToolResult.failure("Нужны old_path и new_path.")
        try:
            old_path = _ensure_in_workspace(old_path_raw)
            new_path = _ensure_in_workspace(new_path_raw)
            if not old_path.exists():
                return ToolResult.failure("Исходный путь не найден.")
            if old_path.is_file() and not _is_allowed_workspace_file(new_path):
                return ToolResult.failure("Расширение файла запрещено для переименования.")
            if new_path.exists():
                return ToolResult.failure("Целевой путь уже существует.")
            effects = _admit_workspace_write(
                request,
                old_path,
                destination=new_path,
                create_parents=True,
                subtree=old_path.is_dir(),
            )
            new_path.parent.mkdir(parents=True, exist_ok=True)
            # F1 (Codex round 12): the binder must know the
            # destination's type from a fact fixed at effect time,
            # not from bind-time state. The destination never
            # pre-existed — the handler fails when it does — and it
            # has the source's type by construction.
            destination_is_dir = old_path.is_dir()
            old_path.rename(new_path)
            return ToolResult.success(
                {
                    "output": "Файл переименован.",
                    "old_path": str(old_path),
                    "new_path": str(new_path),
                    "destination_existed": False,
                    "destination_is_dir": destination_is_dir,
                },
                meta=effects,
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class MoveFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        from_path_raw = str(request.args.get("from_path") or "").strip()
        to_path_raw = str(request.args.get("to_path") or "").strip()
        if not from_path_raw or not to_path_raw:
            return ToolResult.failure("Нужны from_path и to_path.")
        try:
            source = _ensure_in_workspace(from_path_raw)
            target = _ensure_in_workspace(to_path_raw)
            if not source.exists():
                return ToolResult.failure("Исходный путь не найден.")
            if source.is_file() and not _is_allowed_workspace_file(target):
                return ToolResult.failure("Расширение файла запрещено для перемещения.")
            if target.exists():
                return ToolResult.failure("Целевой путь уже существует.")
            effects = _admit_workspace_write(
                request, source, destination=target, create_parents=True, subtree=source.is_dir()
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            # F1 (Codex round 12): see RenameFileTool — the
            # destination never pre-existed and has the source's
            # type by construction.
            destination_is_dir = source.is_dir()
            source.rename(target)
            return ToolResult.success(
                {
                    "output": "Файл перемещён.",
                    "from_path": str(source),
                    "to_path": str(target),
                    "destination_existed": False,
                    "destination_is_dir": destination_is_dir,
                },
                meta=effects,
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class DeleteFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        recursive = bool(request.args.get("recursive", False))
        if not raw_path:
            return ToolResult.failure("Не указан путь.")
        try:
            target = _ensure_in_workspace(raw_path)
            if target == get_workspace_root():
                return ToolResult.failure("Удаление корня workspace запрещено.")
            if not target.exists():
                return ToolResult.failure("Путь не найден.")
            if target.is_dir():
                if not recursive:
                    return ToolResult.failure("Удаление директории требует recursive=true.")
            effects = _admit_workspace_write(request, target, subtree=target.is_dir())
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            return ToolResult.success({"output": "Удалено.", "path": str(target)}, meta=effects)
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class ApplyPatchTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        diff_text = str(request.args.get("patch") or "")
        dry_run = bool(request.args.get("dry_run", False))
        if not raw_path or not diff_text.strip():
            return ToolResult.failure("Нужны path и patch.")
        contract_error = _validate_patch_contract(diff_text)
        if contract_error is not None:
            return ToolResult.failure(contract_error)
        try:
            root = get_workspace_root()
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return ToolResult.failure("Расширение файла запрещено для patch.")
            # The original is read from the pinned root, not by re-resolving
            # the path (S5, DEC-E04-T02-BUDGET-001): _read_file stats the path
            # and then opens it, so a swap between the check and the open
            # could redirect the read to a FIFO (hang) or a device; the
            # pinned open fstats the obtained descriptor instead.
            with _PinnedWorkspace(root) as pinned:
                fd, _resolved_rel = pinned.open(path.relative_to(root))
                try:
                    original, _, _ = _read_fd_content(fd)
                finally:
                    os.close(fd)
            try:
                patched = _apply_unified_patch(original, diff_text)
            except Exception as exc:  # noqa: BLE001
                return ToolResult.failure(f"Патч не применён: {exc}")
            effects: dict[str, JSONValue] = (
                {"workspace_changed_paths": []} if request.workspace_file_budget else {}
            )
            if not dry_run:
                effects = _admit_workspace_write(request, path, writes_bytes=True) or {}
                _write_text_file(path, patched, create=False)
            return ToolResult.success(
                {
                    "output": "Патч применён." if not dry_run else "Патч проверен (dry run).",
                    "path": str(path),
                    "content": patched,
                    "dry_run": dry_run,
                },
                meta={**effects, "bytes": len(patched.encode("utf-8"))},
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


MAX_SEARCH_MATCHES = 50
MAX_SEARCH_MATCHES_LIMIT = 200
MAX_SEARCH_LINE_CHARS = 200


class SearchFilesTool:
    """Canonical workspace search (E04-T02): read-only substring search over
    file names and text contents under the managed workspace root.

    Uses the same visibility rules as ListFilesTool (dotfiles, ignored
    directories and private runtime paths are skipped; only allowed text
    extensions are read). Both tools share one pinned path check
    (_classify_pinned_entry): entries are opened via the pinned root
    descriptor, a link escaping the workspace root is invisible, a link
    staying inside is visible as its target kind, and file contents are
    read from the pinned descriptor — never from a path re-resolved after
    the check. Never writes; the gateway applies the inspection guard,
    and without a binding the call is refused before this handler.
    """

    def handle(self, request: ToolRequest) -> ToolResult:
        query = str(request.args.get("query") or "").strip()
        if not query:
            return ToolResult.failure("Не указан поисковый запрос.")
        max_matches_raw = request.args.get("max_matches")
        max_matches = MAX_SEARCH_MATCHES
        if max_matches_raw is not None:
            if type(max_matches_raw) is not int:
                return ToolResult.failure("max_matches должен быть целым числом.")
            max_matches = max(1, min(MAX_SEARCH_MATCHES_LIMIT, max_matches_raw))
        try:
            root = get_workspace_root()
            raw_path = str(request.args.get("path") or "").strip()
            rel = Path(".") if not raw_path else _workspace_rel_from_raw(raw_path, base_root=root)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))
        needle = query.casefold()
        matches: list[dict[str, JSONValue]] = []
        files_searched = 0
        truncated = False
        try:
            with _PinnedWorkspace(root) as pinned:
                base_fd, base_resolved = pinned.open(rel)
                try:
                    _check_start_path(root / base_resolved, base_root=root)
                    if not stat.S_ISDIR(os.fstat(base_fd).st_mode):
                        return ToolResult.failure(f"Директория не найдена: {root / base_resolved}")
                    # Each resolved directory is visited once: a link may
                    # point at a directory already reached via another path
                    # (e.g. two branches both linking back to the root).
                    # Without this, directory-only branches loop forever —
                    # neither files_searched nor matches ever grows there,
                    # and search has no depth cap (unlike list).
                    visited_dirs: set[Path] = {base_resolved}
                    # Stack of display paths (lexical, relative to root) of
                    # directories still to search. Descriptors are NOT kept
                    # on the stack: each directory is re-opened via the
                    # pinned root when popped, so a swap cannot redirect it.
                    stack: list[Path] = [base_resolved]
                    while stack and len(matches) < max_matches and files_searched < MAX_TREE_FILES:
                        current_display = stack.pop()
                        try:
                            current_fd, _current_resolved = pinned.open(current_display)
                        except Exception:  # noqa: BLE001
                            continue
                        try:
                            try:
                                with os.scandir(current_fd) as it:
                                    names = sorted((entry.name for entry in it), key=str.lower)
                            except Exception:  # noqa: BLE001
                                continue
                            for name in names:
                                if len(matches) >= max_matches or files_searched >= MAX_TREE_FILES:
                                    truncated = True
                                    break
                                display = current_display / name
                                try:
                                    fd, resolved_rel = pinned.open(display)
                                except Exception:  # noqa: BLE001
                                    continue
                                try:
                                    kind = _classify_pinned_entry(
                                        name, resolved_rel, fd, base_root=root
                                    )
                                    if kind is None:
                                        continue
                                    if kind == "dir":
                                        if resolved_rel in visited_dirs:
                                            continue
                                        visited_dirs.add(resolved_rel)
                                        stack.append(display)
                                        continue
                                    files_searched += 1
                                    if needle in name.casefold():
                                        matches.append(
                                            {
                                                "path": str(display),
                                                "line": None,
                                                "text": name,
                                            }
                                        )
                                        if len(matches) >= max_matches:
                                            truncated = True
                                            break
                                    try:
                                        content, _, _ = _read_fd_content(fd)
                                    except Exception:  # noqa: BLE001
                                        continue
                                    for lineno, line in enumerate(content.splitlines(), start=1):
                                        if len(matches) >= max_matches:
                                            truncated = True
                                            break
                                        if needle in line.casefold():
                                            matches.append(
                                                {
                                                    "path": str(display),
                                                    "line": lineno,
                                                    "text": line.strip()[:MAX_SEARCH_LINE_CHARS],
                                                }
                                            )
                                finally:
                                    os.close(fd)
                        finally:
                            os.close(current_fd)
                finally:
                    os.close(base_fd)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))
        return ToolResult.success(
            {
                "output": "ok",
                "query": query,
                "path": str(base_resolved) if base_resolved != Path(".") else "",
                "matches": matches,
                "files_searched": files_searched,
                "truncated": truncated or len(matches) >= max_matches,
            }
        )


def _captured_process_view(raw: bytes, seen: int) -> tuple[str, bool]:
    encoded = raw[:MAX_VIEW_BYTES].decode("utf-8", errors="replace").encode("utf-8")
    view = encoded[:MAX_VIEW_BYTES].decode("utf-8", errors="ignore")
    return view, seen > len(raw[:MAX_VIEW_BYTES]) or len(encoded) > MAX_VIEW_BYTES


class RunCodeTool:
    def __init__(self, timeout: int = 3, *, backend: ComputerBackend | None = None) -> None:
        self.timeout = timeout
        self.backend = backend

    def handle(self, request: ToolRequest) -> ToolResult:
        not_started: dict[str, JSONValue] = {"execution_started": False}
        raw_path = str(request.args.get("path") or "").strip()
        if not raw_path:
            return ToolResult.failure("Не указан путь скрипта.", meta=not_started)
        try:
            path = _ensure_in_workspace(raw_path)
            if path.suffix != ".py":
                return ToolResult.failure("Можно запускать только .py файлы.", meta=not_started)
            if not path.exists():
                return ToolResult.failure("Файл не найден.", meta=not_started)
            resolved = path.resolve()
            try:
                relative_path = resolved.relative_to(get_workspace_root()).as_posix()
            except ValueError:
                return ToolResult.failure(
                    "Скрипт вне рабочей директории запрещён.", meta=not_started
                )
        except (OSError, RuntimeError, ValueError) as exc:
            return ToolResult.failure(f"Ошибка запуска: {exc}", meta=not_started)
        try:
            if self.backend is None or request.workspace_binding is None:
                return sandbox_execution_failure()
            budget = request.workspace_file_budget
            try:
                outcome = self.backend.execute_python(
                    request.workspace_binding,
                    relative_path,
                    timeout=self.timeout,
                    capture=request.capture,
                    max_files_touched=budget.limit if budget is not None else None,
                    already_touched=budget.touched_paths if budget is not None else frozenset(),
                )
            except ToolCaptureFault:
                raise
            except Exception:  # noqa: BLE001
                logging.getLogger("SlavikAI.Workspace").exception(
                    "isolated Python outcome unavailable"
                )
                return ToolResult.failure(
                    "Результат исполнения неизвестен; "
                    "требуется проверка среды перед новым запуском.",
                    meta={
                        "reason_code": "workspace_transport_unknown",
                        "execution_started": None,
                        "execution_review_required": True,
                    },
                )
            if outcome.reason_code == "sandbox_execution_unavailable":
                return sandbox_execution_failure()
            # Только view; для admitted Auto raw observation уже committed в Store.
            receipt = outcome.capture_receipt
            if request.capture is not None and outcome.execution_started is not False:
                if receipt is None:
                    raise ToolCaptureFault("workspace_capture_receipt_unavailable")
            if receipt is not None:
                stdout, stdout_truncated = _captured_process_view(
                    outcome.stdout, receipt.observation.stdout_seen
                )
                stderr, stderr_truncated = _captured_process_view(
                    outcome.stderr, receipt.observation.stderr_seen
                )
            else:
                stdout = outcome.stdout.decode("utf-8", errors="replace")
                stderr = outcome.stderr.decode("utf-8", errors="replace")
            data: dict[str, JSONValue] = {
                "output": stdout
                if receipt is not None
                else stdout + ("\nSTDERR:\n" + stderr if stderr else ""),
                "stdout": stdout,
                "stderr": stderr,
                "publication": outcome.publication,
            }
            if receipt is not None:
                observation = receipt.observation
                data["capture"] = {
                    "result_id": receipt.result_id,
                    "operation_id": receipt.operation.operation_id,
                    "tool_attempt_id": receipt.operation.tool_attempt_id,
                    "view_encoding": "utf-8-replace",
                    "capture_limit_bytes": MAX_CAPTURE_BYTES,
                    "view_limit_bytes": MAX_VIEW_BYTES,
                    "stdout_seen": observation.stdout_seen,
                    "stderr_seen": observation.stderr_seen,
                    "stdout_complete": observation.stdout_complete,
                    "stderr_complete": observation.stderr_complete,
                    "timed_out": observation.timed_out,
                    "capture_error": observation.capture_error,
                    "stdout_resource_limited": observation.stdout_seen > MAX_CAPTURE_BYTES,
                    "stderr_resource_limited": observation.stderr_seen > MAX_CAPTURE_BYTES,
                    "stdout_view_truncated": stdout_truncated,
                    "stderr_view_truncated": stderr_truncated,
                }
            if outcome.exit_code is not None:
                data["exit_code"] = outcome.exit_code
            if outcome.publication == "published" and outcome.changed_paths is not None:
                # Only backend-verified publication evidence, never model/stdio text.
                data["changed_paths"] = sorted(outcome.changed_paths)
            review_required = (
                outcome.state == "conflict"
                or outcome.cleanup_warning
                or (outcome.execution_started is not False and outcome.publication == "retained")
            )
            meta: dict[str, JSONValue] = {
                "execution_started": outcome.execution_started,
                "execution_review_required": review_required,
                "cleanup_warning": outcome.cleanup_warning,
            }
            if outcome.reason_code is not None:
                meta["reason_code"] = outcome.reason_code
            if (
                outcome.state == "finished"
                and outcome.publication == "published"
                and outcome.exit_code == 0
            ):
                return ToolResult.success(data, meta=meta)
            if outcome.state == "unknown":
                error = (
                    "Результат исполнения неизвестен. "
                    "Изменения среды не опубликованы; требуется проверка."
                )
            elif review_required:
                error = "Изменения среды не опубликованы; сохранённый результат требует проверки."
            elif outcome.exit_code is not None:
                error = f"Скрипт завершился с кодом {outcome.exit_code}."
            else:
                error = "Изолированное исполнение недоступно для текущей привязки workspace."
            return ToolResult.failure(error, meta=meta, data=data)
        except ToolCaptureFault:
            raise
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(f"Ошибка запуска: {exc}")


class WorkspaceTerminalRunTool:
    def __init__(self, terminal_tool: TerminalTool | None = None) -> None:
        self._terminal_tool = terminal_tool or TerminalTool()

    def handle(self, request: ToolRequest) -> ToolResult:
        command = str(request.args.get("command") or "").strip()
        cwd_mode = str(request.args.get("cwd_mode") or "session_root").strip().lower()
        return self._terminal_tool.run_oneshot(
            command=command,
            cwd_mode=cwd_mode,
            workspace_root=get_workspace_root(),
            sandbox_root=SANDBOX_ROOT,
        )
