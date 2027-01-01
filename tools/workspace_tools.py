from __future__ import annotations

import ctypes
import errno
import logging
import os
import shlex
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final

from core.rootless_podman import QualifiedProcessProfile
from core.workspace_process_execution import RootlessProcessExecutor
from core.workspace_process_registry import ProcessRegistryError
from core.workspace_process_service import WorkspaceProcessService
from shared.command_safety import is_hard_unsafe_command
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.patch import apply_unified_patch, validate_patch_contract
from shared.sandbox import (
    crosses_nested_mount,
    is_private_runtime_path,
    read_mount_bindings,
    source_mount_root,
)
from shared.sandbox_execution import sandbox_execution_failure
from shared.tool_availability import ToolAvailability
from shared.tool_capture import MAX_CAPTURE_BYTES, MAX_VIEW_BYTES, ToolCaptureFault
from shared.workspace_binding import WorkspaceFileBudgetExceeded, WorkspaceUnavailable
from tools.terminal_tool import TerminalTool
from tools.workspace_process_tools import (
    detached_run_success,
    failure_from_registry,
    trusted_context_failure,
)

if TYPE_CHECKING:
    from core.computer_backend import ComputerBackend
    from core.workspace_python_execution import RootlessPythonExecutor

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
MAX_CHILDREN_PER_DIR = 300  # max visible children returned per directory by list
MAX_DIR_ENTRIES = 1_000  # max entries enumerated from one directory per list/search scan
MAX_SEARCH_BYTES = 10_000_000  # 10 MB of file content read per search

_O_PATH = getattr(os, "O_PATH", None)  # Linux-only: absent on macOS.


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

_RENAME_NOREPLACE: Final = 1  # renameat2(2) flag: refuse when the destination exists.


class _PartialWriteError(OSError):
    """A write that failed after the first effect (truncation).

    Raised by ``_write_text_file`` when the file was already truncated
    (``os.ftruncate`` succeeded) and the subsequent write failed (for
    example, disk full): the file on disk is truncated or partially
    written, and the failure result must report that actual effect
    instead of pretending nothing happened (S5, DOT FINDING 22:11 —
    audit of mutations after the first effect). Carries ``rel``, the
    root-relative path of the partially written file.
    """

    def __init__(self, rel: str, message: str) -> None:
        super().__init__(message)
        self.rel = rel


class _PartialDeleteError(OSError):
    """A recursive delete that failed after removing some entries.

    Raised by ``_PinnedWorkspace.delete`` when ``_rmtree_pinned``
    removed some entries and then failed: the failure result must
    report which paths were actually deleted (S5, DOT FINDING 22:11).
    Carries ``deleted``, the root-relative paths actually removed.
    """

    def __init__(self, deleted: list[str], message: str) -> None:
        super().__init__(message)
        self.deleted = deleted


class _PartialRollbackError(OSError):
    """A refusal that left created parent directories behind.

    Raised when the rollback of parent directories created for a refused
    operation could not remove some of them (S5, DOT FINDING 22:58 —
    AutoFileEffects / rollback accounting): the directories were created
    by this operation and the rollback is best-effort, so a directory a
    concurrent actor has since populated, or one whose parent vanished,
    stays behind — and the failure result must report it as a remaining
    effect instead of pretending the refusal left nothing. Carries
    ``remaining``, the root-relative paths actually left behind.
    """

    def __init__(self, remaining: list[str], message: str) -> None:
        super().__init__(message)
        self.remaining = remaining


def _rename_noreplace(src_dir_fd: int, src_name: str, dst_dir_fd: int, dst_name: str) -> None:
    """Atomically rename ``src_name`` to ``dst_name`` without overwriting.

    Linux ``renameat2`` with ``RENAME_NOREPLACE`` (S5, DOT FINDING 21:27):
    the rename itself refuses with ``EEXIST`` when the destination
    appeared — no separate absence check can close that window, because
    a concurrent actor (or an external process) can create the
    destination between the check and the rename. The names are single
    components inside the already pinned parent directories, so the
    operation cannot escape the root. There is deliberately no fallback
    to plain ``os.rename``: a fallback would silently reintroduce the
    overwrite race. When the syscall is unavailable (non-Linux kernel,
    old libc, unsupported filesystem) the rename is refused with
    ``ENOSYS`` instead of being performed unsafely.

    Raises OSError with the syscall errno (EEXIST when the destination
    exists).
    """
    try:
        # CDLL(None) raises TypeError on Windows (None is not a valid DLL
        # name) and may raise OSError on other platforms (Gemini medium,
        # PR #234): both are "renameat2 unavailable", not a crash — the
        # caller gets the same fail-closed ENOSYS as for a missing symbol.
        libc = ctypes.CDLL(None, use_errno=True)
    except (TypeError, OSError) as exc:
        raise OSError(
            errno.ENOSYS,
            "renameat2 unavailable: atomic no-overwrite rename is not supported",
        ) from exc
    try:
        renameat2 = libc.renameat2
    except AttributeError as exc:
        raise OSError(
            errno.ENOSYS,
            "renameat2 unavailable: atomic no-overwrite rename is not supported",
        ) from exc
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    if (
        renameat2(
            src_dir_fd,
            os.fsencode(src_name),
            dst_dir_fd,
            os.fsencode(dst_name),
            _RENAME_NOREPLACE,
        )
        != 0
    ):
        raise OSError(ctypes.get_errno(), "atomic no-overwrite rename failed")


def _open_pinned_component(part: str, *, dir_fd: int) -> int:
    """Open one path component as a pinned directory fd.

    ``O_PATH`` + ``O_NOFOLLOW`` opens the component itself without
    following it and without requiring read permission on it — the
    pinned walk depends on that. ``O_PATH`` is Linux-only: on a
    platform without it (macOS) the walk cannot be performed safely,
    so the operation is refused with ``ENOSYS`` instead of crashing
    with ``AttributeError`` or degrading to a weaker open (Gemini
    medium, PR #234; same fail-closed discipline as the ``renameat2``
    refusal, §12 п. 15).
    """
    if _O_PATH is None:
        raise OSError(
            errno.ENOSYS,
            "O_PATH is not supported on this platform: pinned directory walk unavailable",
        )
    return os.open(part, _O_PATH | os.O_NOFOLLOW, dir_fd=dir_fd)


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

    def open_parent(self, rel: Path) -> tuple[int, Path]:
        """Open a parent directory for traversal only (Greptile P2, PR #234).

        Like :meth:`open` but the directory is opened with ``O_PATH``: no
        read permission on the directory is required, so a 0300 parent
        (write+execute, no read) still allows a write, rename or delete
        under it. The returned fd serves only as a ``dir_fd`` for the
        next open (and for fstat); it must not be used to list the
        directory. Symlinks are resolved exactly as in :meth:`open`, so
        the same boundary discipline applies.
        """
        parts = [part for part in rel.parts if part not in ("", ".")]
        return self._open_parts(
            parts, parent_fd=self.fd, parent_rel=Path("."), depth=0, traverse_only=True
        )

    def open_for_write(
        self, rel: Path, *, create: bool = False, exclusive: bool = False
    ) -> tuple[int, Path]:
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

        When ``create`` and ``exclusive`` are both true the open uses
        ``O_CREAT | O_EXCL``: the open itself fails with ``EEXIST`` when
        the file appeared concurrently (S5, DOT FINDING 21:27), so a
        create without overwrite can never truncate a file that another
        actor created between the existence check and the open. A
        symlink as the final component refuses the exclusive create with
        ``FileExistsError`` before any recursion — the path is
        already occupied by the link, even when its target does not exist
        yet, so a dangling link cannot bypass the guarantee (Gemini
        high, PR #234, 2026-12-07). Along the resolution chain the
        ``O_EXCL`` flag is passed to every open. ``exclusive`` without
        ``create`` is meaningless and ignored.

        Raises FileNotFoundError when the entry (or its parent) does not
        exist and ``create`` is False, FileExistsError when the entry
        already exists and ``exclusive`` creation was requested, ValueError
        when a symlink target escapes the root or loops, or the entry is
        not a regular file, NotADirectoryError when a non-final component
        is not a directory.
        """
        parts = [part for part in rel.parts if part not in ("", ".")]
        if not parts:
            raise ValueError("Запись в корень рабочей директории запрещена.")
        parent_rel = Path(*parts[:-1]) if len(parts) > 1 else Path(".")
        name = parts[-1]
        # The parent is opened for traversal only (Greptile P2, PR #234):
        # a 0300 parent must not refuse a write into it.
        parent_fd, parent_resolved = self.open_parent(parent_rel)
        try:
            return self._open_write_final(
                parent_fd,
                parent_resolved,
                name,
                create=create,
                exclusive=exclusive,
                depth=0,
            )
        finally:
            os.close(parent_fd)

    def _open_write_final(
        self,
        parent_fd: int,
        parent_rel: Path,
        name: str,
        *,
        create: bool,
        exclusive: bool = False,
        depth: int = 0,
    ) -> tuple[int, Path]:
        """Open the final path component for writing, relative to a pinned parent fd.

        Opens with ``O_WRONLY | O_NONBLOCK | O_NOFOLLOW`` (plus
        ``O_CREAT`` when ``create``, plus ``O_EXCL`` when ``create`` and
        ``exclusive``) and fstat-checks the obtained descriptor: only a
        regular file is accepted, before any truncation. A symlink is
        resolved by readlink plus a walk from the pinned root fd, so a
        link swapped after the path check cannot redirect the write
        outside the pinned root. With ``exclusive`` the ``O_EXCL`` flag
        is passed to every open along the resolution chain, so a file
        that appeared concurrently is refused by the open itself
        (``EEXIST``) instead of being truncated. A symlink as the final
        component refuses an exclusive create with ``FileExistsError``
        before any recursion: the path is already occupied by the link,
        even when its target does not exist yet (Gemini high, PR #234,
        2026-12-07).
        """
        try:
            fd = os.open(
                name,
                os.O_WRONLY
                | os.O_NONBLOCK
                | os.O_NOFOLLOW
                | (os.O_CREAT if create else 0)
                | (os.O_EXCL if create and exclusive else 0),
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
            if create and exclusive:
                # The path is already occupied by the symlink itself: an
                # exclusive create (overwrite=False) must refuse here,
                # even when the link target does not exist yet — otherwise
                # the recursive open below would create the target and
                # the no-overwrite guarantee (S5, DOT FINDING 21:27)
                # would be bypassed through a dangling link (Gemini
                # high, PR #234, 2026-12-07).
                raise FileExistsError(f"Файл уже существует: {parent_rel / name}") from None
            target_rel = self._resolve_link_target(parent_rel, target)
            if depth >= _MAX_SYMLINK_DEPTH:
                raise ValueError("Слишком много уровней символических ссылок.") from None
            return self._open_write_rel(
                target_rel, create=create, exclusive=exclusive, depth=depth + 1
            )
        # Metadata check, separate from the open, on the actually obtained
        # descriptor — and before any truncation: only a regular file may
        # be written. A FIFO, socket or device is rejected here; nothing
        # has been truncated yet (there is no O_TRUNC on the open).
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode):
            os.close(fd)
            raise ValueError(f"Запись в специальный файл запрещена: {parent_rel / name}")
        # O_NONBLOCK was only needed to keep the open from hanging on a
        # special file (Gemini high, PR #234): the type is now proven to
        # be a regular file, so clear it — a later write on NFS/FUSE
        # must not fail with EAGAIN (BlockingIOError) after truncation.
        try:
            os.set_blocking(fd, True)
        except OSError:
            os.close(fd)
            raise
        return fd, parent_rel / name

    def _open_write_rel(
        self, rel: Path, *, create: bool, exclusive: bool = False, depth: int
    ) -> tuple[int, Path]:
        """Open a symlink target (root-relative) for writing, from the pinned root."""
        parts = [part for part in rel.parts if part not in ("", ".")]
        if not parts:
            raise ValueError("Запись в корень рабочей директории запрещена.")
        parent_rel = Path(*parts[:-1]) if len(parts) > 1 else Path(".")
        name = parts[-1]
        # Traversal only (Greptile P2, PR #234) — see open_for_write.
        parent_fd, parent_resolved = self.open_parent(parent_rel)
        try:
            return self._open_write_final(
                parent_fd, parent_resolved, name, create=create, exclusive=exclusive, depth=depth
            )
        finally:
            os.close(parent_fd)

    def ensure_parent_dirs(self, rel: Path) -> tuple[Path, list[Path]]:
        """Create the parent directories of root-relative ``rel`` via pinned fds.

        Returns ``(resolved, created)``: the resolved root-relative path
        of the parent directory and the root-relative paths actually
        created by this call (empty when every parent already existed).
        Each missing component is created with ``os.mkdir`` relative to
        the pinned parent fd, then opened and fstat-checked (directory
        only) before descending. A symlink component is resolved by
        readlink plus a walk from the pinned root fd, so a link swapped
        after the path check cannot redirect the creation outside the
        pinned root: the walk starts at the pinned root fd, and a target
        escaping the root is rejected before any creation under it. The
        creation happens one component at a time, so a refusal at a
        symlink leaves no created folder behind it. When the creation
        itself fails partway (S5, DOT FINDING 22:11), the components
        created so far are rolled back (``_remove_created_dirs``) before
        the error propagates, so the caller never sees a partial
        creation it did not ask for. Raises FileNotFoundError when a
        component cannot be created, ValueError when a symlink target
        escapes the root or loops, or a component is not a directory,
        NotADirectoryError when a non-final component is not a directory.
        """
        parts = [part for part in rel.parts if part not in ("", ".")]
        if not parts:
            raise ValueError("Запись в корень рабочей директории запрещена.")
        if len(parts) == 1:
            return Path("."), []
        created: list[Path] = []
        try:
            fd, resolved = self._mkdir_parts(
                parts[:-1], parent_fd=self.fd, parent_rel=Path("."), depth=0, created=created
            )
        except Exception as exc:
            remaining = self._remove_created_dirs(created)
            if remaining:
                raise _PartialRollbackError(
                    [p.as_posix() for p in remaining],
                    f"Откат созданных каталогов не выполнен полностью ({exc})",
                ) from exc
            raise
        os.close(fd)
        return resolved, created

    def _remove_created_dirs(self, created: list[Path]) -> list[Path]:
        """Best-effort rollback of directories created by ``_mkdir_parts``.

        Removes the created directories deepest first with ``os.rmdir``
        relative to a pinned parent fd. ``rmdir`` only removes empty
        directories, so a directory a concurrent actor has since
        populated is left alone — removing it would destroy the actor's
        file, and leaving it is the correct outcome (the refusal then
        reports a directory that holds another actor's file, not an
        empty folder we made). A directory that is already gone is not
        an error: the rollback is achieved for it. Returns the
        root-relative paths the rollback could NOT remove (S5, DOT
        FINDING 22:58): the caller must report them as a remaining
        effect of the refused operation instead of pretending the
        refusal left nothing. Never raises, so it cannot mask the
        refusal it is cleaning up after.
        """
        remaining: list[Path] = []
        for rel in sorted(created, key=lambda p: len(p.parts), reverse=True):
            parts = [part for part in rel.parts if part not in ("", ".")]
            if not parts:
                continue
            parent_rel = Path(*parts[:-1]) if len(parts) > 1 else Path(".")
            try:
                # Traversal only (Greptile P2, PR #234): rmdir needs no
                # read permission on the parent.
                parent_fd, _parent_resolved = self.open_parent(parent_rel)
            except FileNotFoundError:
                # The parent is gone, so the directory is gone with it:
                # the rollback is achieved, nothing remains.
                continue
            except Exception:  # noqa: BLE001 - best-effort rollback
                remaining.append(rel)
                continue
            try:
                os.rmdir(parts[-1], dir_fd=parent_fd)
            except FileNotFoundError:
                # Already gone: the rollback is achieved.
                pass
            except OSError:
                remaining.append(rel)
            finally:
                os.close(parent_fd)
        return remaining

    def _mkdir_parts(
        self,
        parts: list[str],
        *,
        parent_fd: int,
        parent_rel: Path,
        depth: int,
        created: list[Path],
    ) -> tuple[int, Path]:
        """Walk ``parts`` from a pinned parent fd, creating missing directories.

        Like ``_open_parts`` but a missing component is created with
        ``os.mkdir`` relative to the pinned parent fd (mode 0o777, the
        process umask applies) and then opened, instead of raising
        FileNotFoundError. Every component is opened with ``O_PATH`` and
        fstat-checked (directory only) before descending, so a FIFO,
        socket, device or regular file can neither block the walk nor be
        descended into — and no read permission on a parent directory is
        required (Greptile P2, PR #234): creating parents under a 0300
        directory works, as plain ``mkdir`` would. A symlink component
        is resolved by readlink plus a walk from the pinned root fd
        (``_mkdir_follow_link``), so a link swapped after the path check
        cannot redirect the creation outside the pinned root. Every
        component actually created by this walk is appended to
        ``created`` (root-relative resolved paths); the caller owns the
        rollback (``_remove_created_dirs``) when the operation that
        needed the parents is refused afterwards. Returns ``(fd,
        resolved_rel)`` for the final component; the caller owns the fd.
        """
        if not parts:
            return os.dup(parent_fd), parent_rel
        part, *rest = parts
        if part == "..":
            raise ValueError("Путь вне рабочей директории запрещён.")
        try:
            # O_PATH: the directory is opened only as a dir_fd for the
            # mkdir below and for descending — no read permission on it
            # is required (Greptile P2, PR #234). O_NOFOLLOW keeps a
            # symlink from being followed silently; a link is detected
            # by fstat below and resolved by _mkdir_follow_link.
            fd = _open_pinned_component(part, dir_fd=parent_fd)
        except FileNotFoundError:
            # Missing component: create it relative to the pinned parent
            # fd, then open it. A concurrent creator wins the race:
            # mkdir raises FileExistsError and the open below retries.
            # A symlink swapped in meanwhile is detected by fstat below
            # and resolved by _mkdir_follow_link, like on the first open.
            try:
                os.mkdir(part, 0o777, dir_fd=parent_fd)
            except FileExistsError:
                pass
            else:
                # Created by this walk (a concurrent creator's
                # FileExistsError above is not ours): record it so the
                # caller can roll it back on a later refusal (S5, DOT
                # FINDING 22:11).
                created.append(parent_rel / part)
            try:
                fd = _open_pinned_component(part, dir_fd=parent_fd)
            except OSError as exc:
                return self._mkdir_follow_link(
                    part, parent_fd, parent_rel, rest, depth, exc, created=created
                )
        except OSError as exc:
            return self._mkdir_follow_link(
                part, parent_fd, parent_rel, rest, depth, exc, created=created
            )
        # Metadata check, separate from the open, on the actually
        # obtained descriptor: only a directory may be descended into.
        # O_PATH + O_NOFOLLOW opens a symlink itself instead of refusing
        # it, so a link is detected here (not by the open failing).
        mode = os.fstat(fd).st_mode
        if stat.S_ISLNK(mode):
            os.close(fd)
            return self._mkdir_follow_link(
                part, parent_fd, parent_rel, rest, depth, None, created=created
            )
        if not stat.S_ISDIR(mode):
            os.close(fd)
            raise ValueError(f"Не директория: {parent_rel / part}")
        if not rest:
            return fd, parent_rel / part
        try:
            return self._mkdir_parts(
                rest, parent_fd=fd, parent_rel=parent_rel / part, depth=depth, created=created
            )
        finally:
            os.close(fd)

    def _mkdir_follow_link(
        self,
        part: str,
        parent_fd: int,
        parent_rel: Path,
        rest: list[str],
        depth: int,
        exc: OSError | None,
        created: list[Path],
    ) -> tuple[int, Path]:
        """Resolve a symlink component (refused by O_NOFOLLOW) via the pinned root.

        Confirms the component is a link with readlink and resolves its
        target by a walk from the pinned root fd (``_open_parts``), so a
        target escaping the root is rejected before any creation under
        it; the continuation for ``rest`` uses the mkdir walk, so missing
        components under the resolved target are created pinned as well.
        Components created under the resolved target are appended to
        ``created`` (see ``_mkdir_parts``). Raises the original ``exc``
        when the component is not a symlink (``exc`` is None when the
        link was detected by fstat after an O_PATH open — then a failed
        readlink raises ValueError), ValueError when the target escapes
        the root or loops. Returns ``(fd, resolved_rel)``; the caller
        owns the fd.
        """
        try:
            target = os.readlink(part, dir_fd=parent_fd)
        except OSError:
            if exc is not None:
                raise exc from None
            raise ValueError(f"Не удалось прочитать ссылку: {parent_rel / part}") from None
        target_rel = self._resolve_link_target(parent_rel, target)
        if depth >= _MAX_SYMLINK_DEPTH:
            raise ValueError("Слишком много уровней символических ссылок.") from None
        target_fd, target_resolved = self._open_parts(
            [p for p in target_rel.parts if p not in ("", ".")],
            parent_fd=self.fd,
            parent_rel=Path("."),
            depth=depth + 1,
            traverse_only=True,
        )
        if not rest:
            return target_fd, target_resolved
        try:
            if not stat.S_ISDIR(os.fstat(target_fd).st_mode):
                raise NotADirectoryError(f"Не директория: {target_resolved}")
            return self._mkdir_parts(
                rest,
                parent_fd=target_fd,
                parent_rel=target_resolved,
                depth=depth + 1,
                created=created,
            )
        finally:
            os.close(target_fd)

    def rename(self, src_rel: Path, dst_rel: Path) -> bool:
        """Rename root-relative ``src_rel`` to root-relative ``dst_rel`` via pinned fds.

        Both parent directories are opened via the pinned root, and the
        rename runs with ``renameat2`` (``RENAME_NOREPLACE``) on the
        pinned parent fds — so a link swapped after the path check cannot
        redirect the rename outside the pinned root: the source and
        destination names are single components inside pinned directories.
        No-overwrite is a property of the rename itself (S5, DOT FINDING
        21:27): the kernel refuses with ``EEXIST`` when the destination
        appeared concurrently; the ``lstat`` absence check below is only
        an early refusal with a clear message, not the guarantee. The
        destination parent is created (pinned) only when it does not
        exist yet — and hence the destination cannot exist at that
        moment — so a refusal before the creation leaves no created
        folder behind. A refusal after the creation (the destination
        appeared concurrently, or the rename itself failed) rolls the
        created parent folders back (``_remove_created_dirs``, S5, DOT
        FINDING 22:11), so the refusal leaves the tree as it was.
        Returns True when the renamed entry is a
        directory, determined by ``os.stat`` on the source name via the
        pinned source parent fd immediately before the rename — the type
        is fixed at effect time. Raises
        FileNotFoundError when the source (or its parent) does not
        exist, FileExistsError when the destination exists, ValueError
        when a symlink target escapes the root or loops, or a parent
        component is not a directory.
        """
        src_parts = [part for part in src_rel.parts if part not in ("", ".")]
        dst_parts = [part for part in dst_rel.parts if part not in ("", ".")]
        if not src_parts or not dst_parts:
            raise ValueError("Переименование корня рабочей директории запрещено.")
        src_parent_rel = Path(*src_parts[:-1]) if len(src_parts) > 1 else Path(".")
        dst_parent_rel = Path(*dst_parts[:-1]) if len(dst_parts) > 1 else Path(".")
        src_name, dst_name = src_parts[-1], dst_parts[-1]
        # Traversal only (Greptile P2, PR #234): stat/lstat/renameat2
        # need no read permission on the parents.
        src_parent_fd, _src_resolved = self.open_parent(src_parent_rel)
        try:
            # The source must exist; its type is fixed at effect time.
            # os.stat follows symlinks (like Path.is_dir) and never
            # blocks on a special file.
            try:
                is_dir = stat.S_ISDIR(os.stat(src_name, dir_fd=src_parent_fd).st_mode)
            except FileNotFoundError:
                raise FileNotFoundError(f"Исходный путь не найден: {src_rel}") from None
            # Open the destination parent without creating it yet: the
            # destination cannot exist when its parent does not exist.
            # ``created`` tracks the parent folders this rename creates
            # (if any): every refusal after the creation rolls them back
            # (S5, DOT FINDING 22:11), so the refusal leaves the tree
            # as it was.
            created: list[Path] = []
            try:
                # Traversal only (Greptile P2, PR #234) — see rename.
                dst_parent_fd, _dst_resolved = self.open_parent(dst_parent_rel)
            except FileNotFoundError:
                # Every refusal check has passed: create the parent
                # (pinned) only now, so a refusal above leaves no
                # created folder behind.
                dst_parent_parts = dst_parts[:-1]
                if not dst_parent_parts:
                    dst_parent_fd, _dst_resolved = os.dup(self.fd), Path(".")
                else:
                    try:
                        dst_parent_fd, _dst_resolved = self._mkdir_parts(
                            dst_parent_parts,
                            parent_fd=self.fd,
                            parent_rel=Path("."),
                            depth=0,
                            created=created,
                        )
                    except Exception as exc:
                        remaining = self._remove_created_dirs(created)
                        if remaining:
                            raise _PartialRollbackError(
                                [p.as_posix() for p in remaining],
                                f"Откат созданных каталогов не выполнен полностью ({exc})",
                            ) from exc
                        raise
            try:
                # Early refusal with a clear message when the destination
                # already exists. This check is NOT the no-overwrite
                # guarantee: a destination created concurrently after it
                # is refused by the atomic renameat2 below (EEXIST),
                # never overwritten.
                try:
                    os.lstat(dst_name, dir_fd=dst_parent_fd)
                except FileNotFoundError:
                    pass
                else:
                    raise FileExistsError(f"Целевой путь уже существует: {dst_rel}")
                try:
                    _rename_noreplace(src_parent_fd, src_name, dst_parent_fd, dst_name)
                except OSError as exc:
                    if exc.errno == errno.EEXIST:
                        # RENAME_NOREPLACE: the destination appeared
                        # between the check above and the rename —
                        # refuse, do not overwrite.
                        raise FileExistsError(f"Целевой путь уже существует: {dst_rel}") from None
                    raise
            except Exception as exc:
                # A refusal after the parent creation (destination
                # raced in, or the rename failed): roll the created
                # parent folders back before reporting the refusal.
                remaining = self._remove_created_dirs(created)
                if remaining:
                    raise _PartialRollbackError(
                        [p.as_posix() for p in remaining],
                        f"Откат созданных каталогов не выполнен полностью ({exc})",
                    ) from exc
                raise
            finally:
                os.close(dst_parent_fd)
            return is_dir
        finally:
            os.close(src_parent_fd)

    def delete(self, rel: Path, *, recursive: bool) -> None:
        """Delete root-relative ``rel`` via the pinned parent fd.

        The parent directory is opened via the pinned root, and the
        entry is removed relative to that fd: ``os.unlink`` for a file,
        symlink or other non-directory entry, a pinned recursive walk
        plus ``os.rmdir`` for a directory when ``recursive``. A link
        swapped after the path check cannot redirect the delete outside
        the pinned root: the entry name is a single component inside a
        pinned directory, and a symlink is unlinked, never followed.
        Raises FileNotFoundError when the entry does not exist,
        ValueError when the entry is the workspace root or a directory
        delete is requested without ``recursive``.
        """
        parts = [part for part in rel.parts if part not in ("", ".")]
        if not parts:
            raise ValueError("Удаление корня рабочей директории запрещено.")
        parent_rel = Path(*parts[:-1]) if len(parts) > 1 else Path(".")
        name = parts[-1]
        # Traversal only (Greptile P2, PR #234): lstat/unlink/rmdir need
        # no read permission on the parent.
        parent_fd, _parent_resolved = self.open_parent(parent_rel)
        try:
            try:
                mode = os.lstat(name, dir_fd=parent_fd).st_mode
            except FileNotFoundError:
                raise FileNotFoundError(f"Путь не найден: {rel}") from None
            if stat.S_ISDIR(mode):
                if not recursive:
                    raise ValueError("Удаление директории требует recursive=true.")
                deleted: list[str] = []
                try:
                    self._rmtree_pinned(parent_fd, name, base_rel=rel, deleted=deleted)
                except OSError as exc:
                    # A partial delete (S5, DOT FINDING 22:11): some
                    # entries were already removed, and the failure
                    # must report exactly which ones instead of
                    # pretending nothing happened. With nothing removed
                    # it is a plain refusal: re-raise the original.
                    if deleted:
                        raise _PartialDeleteError(
                            deleted, f"Удаление частично выполнено: {rel} ({exc})"
                        ) from exc
                    raise
            else:
                os.unlink(name, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)

    def _rmtree_pinned(
        self, parent_fd: int, name: str, *, base_rel: Path, deleted: list[str]
    ) -> None:
        """Recursively delete directory ``name`` relative to pinned ``parent_fd``.

        Walks the directory via ``os.scandir`` on a pinned directory fd
        and unlinks each entry relative to its pinned parent fd; a
        symlink is unlinked, never followed. A directory entry is
        recursed into and removed with ``os.rmdir``. The directory
        itself is removed with ``os.rmdir`` relative to ``parent_fd``
        after its contents. Every entry actually removed is appended to
        ``deleted`` (root-relative paths, children before their parent),
        so the caller can report the actual partial effect when the
        walk fails partway (S5, DOT FINDING 22:11) instead of
        pretending nothing happened. Raises OSError on failure; a
        partial delete may leave entries behind (the same as
        ``shutil.rmtree`` on error). A very deep tree may hit the
        Python recursion limit (the same bound as the budget subtree
        walk).
        """
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            with os.scandir(fd) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        self._rmtree_pinned(
                            fd, entry.name, base_rel=base_rel / entry.name, deleted=deleted
                        )
                    else:
                        os.unlink(entry.name, dir_fd=fd)
                        deleted.append((base_rel / entry.name).as_posix())
        finally:
            os.close(fd)
        os.rmdir(name, dir_fd=parent_fd)
        deleted.append(base_rel.as_posix())

    def _open_parts(
        self,
        parts: list[str],
        *,
        parent_fd: int,
        parent_rel: Path,
        depth: int,
        traverse_only: bool = False,
    ) -> tuple[int, Path]:
        if not parts:
            return os.dup(parent_fd), parent_rel
        part, *rest = parts
        if part == "..":
            # ".." resolves against the real parent directory (Greptile P1,
            # PR #234): each component is resolved before a following ".."
            # is applied, so "a/link/../note.txt" reads the file the
            # filesystem lookup (and the write path) targets — not the
            # lexically stripped "a/note.txt". The parent is re-walked
            # from the pinned root fd, never via os.open("..", dir_fd):
            # a directory renamed outside the root after it was opened
            # cannot pull the walk out with it. ".." at the root is an
            # escape attempt and is refused.
            if str(parent_rel) == ".":
                raise ValueError("Путь вне рабочей директории запрещён.")
            parent_parts = [p for p in parent_rel.parent.parts if p not in ("", ".")]
            fd, resolved = self._open_parts(
                parent_parts,
                parent_fd=self.fd,
                parent_rel=Path("."),
                depth=depth,
                traverse_only=traverse_only,
            )
            if not rest:
                return fd, resolved
            try:
                return self._open_parts(
                    rest,
                    parent_fd=fd,
                    parent_rel=resolved,
                    depth=depth,
                    traverse_only=traverse_only,
                )
            finally:
                os.close(fd)
        if traverse_only:
            # A parent directory is opened only as a dir_fd for the next
            # open (Greptile P2, PR #234): O_PATH needs no read permission
            # on the directory, so a 0300 parent (write+execute, no read)
            # no longer refuses an operation under it. O_PATH + O_NOFOLLOW
            # opens a symlink itself instead of refusing it, so a link is
            # detected by fstat below and resolved the same way.
            fd = _open_pinned_component(part, dir_fd=parent_fd)
            mode = os.fstat(fd).st_mode
            if stat.S_ISLNK(mode):
                os.close(fd)
                return self._follow_link(
                    part, parent_fd, parent_rel, rest, depth, None, traverse_only=True
                )
            if not stat.S_ISDIR(mode):
                os.close(fd)
                raise NotADirectoryError(f"Не директория: {parent_rel / part}")
            if not rest:
                return fd, parent_rel / part
            try:
                return self._open_parts(
                    rest,
                    parent_fd=fd,
                    parent_rel=parent_rel / part,
                    depth=depth,
                    traverse_only=True,
                )
            finally:
                os.close(fd)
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
            return self._follow_link(
                part, parent_fd, parent_rel, rest, depth, exc, traverse_only=False
            )
        # Metadata check, separate from the open, on the actually obtained
        # descriptor: only a regular file or a directory may be traversed or
        # read. A FIFO, socket or device is not a workspace entry; it is
        # rejected here, before any read, instead of hanging the open.
        mode = os.fstat(fd).st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            os.close(fd)
            raise ValueError(f"Запись не является файлом или директорией: {parent_rel / part}")
        # O_NONBLOCK was only needed to keep the open from hanging on a
        # special file (Gemini high, PR #234): the type is now proven, so
        # clear it — a later read on NFS/FUSE must not fail with EAGAIN
        # (BlockingIOError) on a regular file or directory.
        try:
            os.set_blocking(fd, True)
        except OSError:
            os.close(fd)
            raise
        if not rest:
            return fd, parent_rel / part
        try:
            if not stat.S_ISDIR(mode):
                raise NotADirectoryError(f"Не директория: {parent_rel / part}")
            return self._open_parts(rest, parent_fd=fd, parent_rel=parent_rel / part, depth=depth)
        finally:
            os.close(fd)

    def _follow_link(
        self,
        part: str,
        parent_fd: int,
        parent_rel: Path,
        rest: list[str],
        depth: int,
        exc: OSError | None,
        *,
        traverse_only: bool,
    ) -> tuple[int, Path]:
        """Resolve a symlink component by readlink plus a walk from the pinned root.

        Shared by the read walk (the link was refused by O_NOFOLLOW) and
        the traverse walk (the link was opened with O_PATH and detected by
        fstat). ``exc`` is the original open error (read walk) or None
        (traverse walk): when the component is not a link after all, the
        original error is re-raised.
        """
        try:
            target = os.readlink(part, dir_fd=parent_fd)
        except OSError:
            if exc is not None:
                raise exc from None
            raise
        target_rel = self._resolve_link_target(parent_rel, target)
        if depth >= _MAX_SYMLINK_DEPTH:
            raise ValueError("Слишком много уровней символических ссылок.") from None
        target_fd, target_resolved = self._open_parts(
            [p for p in target_rel.parts if p not in ("", ".")],
            parent_fd=self.fd,
            parent_rel=Path("."),
            depth=depth + 1,
            traverse_only=traverse_only,
        )
        if not rest:
            return target_fd, target_resolved
        try:
            return self._open_parts(
                rest,
                parent_fd=target_fd,
                parent_rel=target_resolved,
                depth=depth + 1,
                traverse_only=traverse_only,
            )
        finally:
            os.close(target_fd)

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

    Drops "" and "." components (no filesystem access) and rejects
    absolute paths outside the root. ".." components are PRESERVED:
    they are resolved component-wise against the real filesystem by
    the pinned walk (Greptile P1, PR #234) — stripping them lexically
    first would make "a/link/../note.txt" read "a/note.txt" while the
    write path (which resolves for real) targets "b/note.txt". Symlinks
    are NOT resolved here: the caller opens the result via the pinned
    root descriptor, which resolves symlinks under the pinned root;
    ".." at the root is refused by that walk.
    """
    candidate = Path(raw_path)
    if candidate.is_absolute():
        try:
            rel = candidate.relative_to(base_root)
        except ValueError as exc:
            raise ValueError("Путь вне рабочей директории запрещён.") from exc
        return _drop_empty_and_dot(list(rel.parts))
    return _drop_empty_and_dot(list(candidate.parts))


def _drop_empty_and_dot(parts: list[str]) -> Path:
    """Drop "" and "." components, keep ".." for the pinned walk."""
    kept = [p for p in parts if p not in ("", ".")]
    return Path(*kept) if kept else Path(".")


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


def _bounded_dir_entries(fd: int, *, limit: int) -> tuple[list[os.DirEntry[str]], bool]:
    """Enumerate at most ``limit`` entries of a pinned directory fd.

    Returns ``(entries, exhausted)``: ``entries`` are the first ``limit``
    entries in scandir order, ``exhausted`` is True when the directory
    holds more entries than ``limit``. Every seen entry counts toward the
    limit, including ones the caller will skip by name — otherwise a
    directory full of hidden entries would still cost an unbounded
    enumeration before any cap fires (DOT FINDING, PR #234 remainder:
    the search collected and sorted every name in a directory before the
    traversal budgets applied). Callers sort the bounded set themselves;
    the enumeration never accumulates more than ``limit`` entries, so one
    directory's work and memory stay bounded. ``DirEntry`` objects stay
    usable after the scandir context closes (the existing ``_walk`` code
    already sorts them after ``list(it)``).
    """
    entries: list[os.DirEntry[str]] = []
    exhausted = False
    with os.scandir(fd) as it:
        for entry in it:
            if len(entries) >= limit:
                exhausted = True
                break
            entries.append(entry)
    return entries, exhausted


def _entry_may_be_visible(name: str, entry: os.DirEntry[str]) -> bool:
    """Whether a directory entry can possibly be visible, by name alone.

    Mirrors the name-based rules of :func:`_classify_pinned_entry`
    without opening the entry (Greptile P2, PR #234): a hidden-entry-heavy
    directory must not cost a pinned open per entry just to learn it is
    invisible. A hidden name is invisible whatever it points at; a real
    (non-symlink) directory with an ignored name, a real file with a
    disallowed extension, and a non-file/non-directory entry (FIFO,
    socket, device) can never classify as visible. Symlinks must still
    be opened: their target — not their name — decides. Any entry this
    returns False for would classify as None; anything it returns True
    for is still opened and classified.
    """
    if name.startswith("."):
        return False
    if entry.is_symlink():
        return True
    if entry.is_dir(follow_symlinks=False):
        return name not in IGNORED_DIR_NAMES
    if entry.is_file(follow_symlinks=False):
        return _is_allowed_workspace_file(Path(name))
    return False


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


class _ReadContentError(ValueError):
    """Read bytes were not valid UTF-8."""


class _ReadSizeError(ValueError):
    """The pinned descriptor exceeded the read limit."""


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
                raise _ReadContentError("Файл не является корректным UTF-8 текстом.") from exc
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
        raise _ReadSizeError("Файл слишком большой для чтения.")
    if max_bytes is not None and (max_bytes <= 0 or max_bytes > MAX_FILE_BYTES):
        raise ValueError(f"max_bytes должен быть в диапазоне 1..{MAX_FILE_BYTES}.")
    limit = max_bytes or MAX_FILE_BYTES
    with os.fdopen(fd, "rb", closefd=False) as handle:
        return _read_binary_handle(handle, limit=limit)


def _write_text_file(path: Path, content: str, *, create: bool, exclusive: bool = False) -> None:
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

    Parent directories are created through the pinned root as well (DOT
    FINDING 20:44): when ``create`` is True, the missing parents are
    created one component at a time via pinned fds — but only after the
    write open itself fails with FileNotFoundError (S5, DOT FINDING
    22:11): a refusal that does not need a parent (EEXIST, a special
    file, a permission error) never creates anything, and a refusal
    after the creation rolls the created parents back
    (``_remove_created_dirs``), so the refusal leaves the tree as it
    was. A parent link swapped after the path check cannot redirect
    the creation outside the root, and a refusal at a symlink leaves
    no created folder behind it. When ``create`` is False the parent
    must already exist (the file was just read pinned); no directory
    is created. If the write itself fails after the truncation (S5,
    DOT FINDING 22:11), ``_PartialWriteError`` reports the truncated
    file, so the failure result accounts for the actual effect.

    When ``create`` and ``exclusive`` are both true, the open uses
    ``O_CREAT | O_EXCL`` (S5, DOT FINDING 21:27): a file that appeared
    concurrently between the handler's existence check and the open is
    refused with ``EEXIST`` instead of being truncated. Only a create
    without overwrite passes ``exclusive``; an unconditional write
    (``overwrite``) and a patch never do.
    """
    root = get_workspace_root()
    rel = path.relative_to(root)
    with _PinnedWorkspace(root) as pinned:
        # Open first, create parents only on FileNotFoundError (S5, DOT
        # FINDING 22:11): a refusal that does not need a parent (EEXIST,
        # a special file, a permission error) must not leave created
        # folders behind. The open creates nothing on failure (O_CREAT
        # creates only a regular file, which passes the fstat check), so
        # retrying after the parent creation is safe.
        created: list[Path] = []
        try:
            if create:
                try:
                    fd, _resolved_rel = pinned.open_for_write(rel, create=True, exclusive=exclusive)
                except FileNotFoundError:
                    _resolved, created = pinned.ensure_parent_dirs(rel)
                    fd, _resolved_rel = pinned.open_for_write(rel, create=True, exclusive=exclusive)
            else:
                fd, _resolved_rel = pinned.open_for_write(rel, create=False, exclusive=False)
        except Exception as exc:
            # A refusal after the parent creation (the retry open
            # failed): roll the created parents back before reporting.
            remaining = pinned._remove_created_dirs(created)
            if remaining:
                raise _PartialRollbackError(
                    [p.as_posix() for p in remaining],
                    f"Откат созданных каталогов не выполнен полностью ({exc})",
                ) from exc
            raise
        truncated = False
        try:
            os.ftruncate(fd, 0)
            truncated = True
            with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as handle:
                handle.write(content)
        except Exception as exc:
            # The file is already truncated (or partially written): the
            # failure must report that actual effect (S5, DOT FINDING
            # 22:11) instead of pretending nothing happened.
            if truncated:
                raise _PartialWriteError(
                    rel.as_posix(), f"Запись частично выполнена: {rel} ({exc})"
                ) from exc
            raise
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
        visible child outside the root. Entries that cannot be visible by
        name alone are skipped without opening them (Greptile P2, PR #234).
        The scan is bounded to ``MAX_DIR_ENTRIES`` entries; if the cap
        fires before a visible child is found, the directory is reported
        as possibly having children — entries beyond the cap were never
        examined, so claiming "no children" would hide them.
        """
        try:
            # Bounded enumeration (DOT FINDING, PR #234 remainder): scan
            # at most MAX_DIR_ENTRIES entries; a directory full of hidden
            # entries must not cost an unbounded scan to prove it has no
            # visible child.
            dir_entries, dir_exhausted = _bounded_dir_entries(dir_fd, limit=MAX_DIR_ENTRIES)
        except Exception:  # noqa: BLE001
            return False
        for entry in dir_entries:
            name = entry.name
            if not _entry_may_be_visible(name, entry):
                continue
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
        # The enumeration stopped at the cap without finding a visible
        # child: entries beyond the cap were never examined, so the
        # directory may still have children. Report that it may, rather
        # than hiding them behind a leaf.
        if dir_exhausted:
            return True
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
            # Bounded enumeration (DOT FINDING, PR #234 remainder): the
            # listing collected and sorted every entry before the
            # per-directory children cap applied. Count every seen entry
            # before sorting, including skipped ones.
            dir_entries, dir_exhausted = _bounded_dir_entries(dir_fd, limit=MAX_DIR_ENTRIES)
        except Exception:  # noqa: BLE001
            return entries, children_truncated
        if dir_exhausted:
            state._mark("max_dir_entries")
            children_truncated = True

        # Sort dirs first, then files, each by name. A symlink's kind is
        # its target's kind, so resolve symlinks once to learn it; the
        # descriptor is closed right away and the entry is re-opened
        # (pinned) when processed, so a swap in between cannot redirect it.
        # Hidden names never reach the output, so they sort as files
        # without an open (Greptile P2, PR #234).
        def sort_key(entry: os.DirEntry[str]) -> tuple[bool, str]:
            if entry.name.startswith("."):
                return (True, entry.name.lower())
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
            # Entries that cannot be visible by name alone are skipped
            # without a pinned open (Greptile P2, PR #234).
            if not _entry_may_be_visible(name, entry):
                continue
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


_TYPED_FAILURE_MESSAGES = {
    "invalid_argument": "Некорректный аргумент вызова.",
    "invalid_patch": "Некорректный формат patch.",
    "patch_not_applicable": "Patch не соответствует текущему содержимому файла.",
    "path_not_found": "Указанный путь не найден.",
    "path_is_directory": "Указанный путь является каталогом.",
    "path_not_directory": "Указанный путь не является каталогом.",
    "extension_not_allowed": "Расширение файла запрещено политикой workspace.",
    "permission_denied": "Доступ запрещён.",
    "path_not_allowed": "Путь вне рабочей директории запрещён политикой workspace.",
    "content_not_utf8": "Содержимое файла не является корректным UTF-8.",
    "file_too_large": "Файл слишком большой для чтения.",
    "read_failed": "Не удалось прочитать файл.",
    "partial_write": (
        "Запись выполнена частично: файл мог измениться. "
        "Не повторяйте автоматически, проверьте текущее содержимое."
    ),
    "partial_rollback": "Операция отклонена, но созданные каталоги удалить полностью не удалось.",
    "write_failed": (
        "Запись не завершена, результат не подтверждён. "
        "Не повторяйте автоматически, проверьте текущее содержимое."
    ),
    "unknown": "Результат операции не подтверждён.",
}
_TYPED_FAILURE_CATEGORIES = {
    "invalid_argument": "preexecution_validation",
    "invalid_patch": "preexecution_validation",
    "patch_not_applicable": "preexecution_validation",
    "path_not_found": "preexecution_validation",
    "path_is_directory": "preexecution_validation",
    "path_not_directory": "preexecution_validation",
    "extension_not_allowed": "policy_refusal",
    "permission_denied": "policy_refusal",
    "path_not_allowed": "policy_refusal",
    "content_not_utf8": "content",
    "file_too_large": "size",
    "read_failed": "post_execution",
    "partial_write": "post_execution",
    "partial_rollback": "post_execution",
    "write_failed": "post_execution",
    "unknown": "unknown",
}
_TYPED_FAILURE_HINTS = {
    "invalid_argument": "Исправьте аргумент и повторите вызов.",
    "invalid_patch": "Исправьте формат patch и повторите вызов.",
    "patch_not_applicable": "Перечитайте файл и сформируйте patch по текущему содержимому.",
    "path_not_found": "Проверьте путь и повторите вызов.",
    "path_is_directory": "Укажите путь к файлу, а не к каталогу.",
    "path_not_directory": "Укажите путь к каталогу.",
    "partial_write": "Проверьте текущее содержимое файла перед любым повтором.",
    "write_failed": "Проверьте текущее содержимое файла перед любым повтором.",
    "unknown": "Проверьте текущее состояние перед любым повтором.",
}


def _typed_failure(
    error: str,
    reason_code: str,
    *,
    correctable: bool,
    execution_started: bool | None = False,
    category: str | None = None,
    extra_meta: dict[str, JSONValue] | None = None,
    data: dict[str, JSONValue] | None = None,
) -> ToolResult:
    # Typed observation for the next model step. Messages are static and
    # safe: raw exception text (paths, OS detail) never reaches the model.
    # correctable never grants anything: the corrected call goes through
    # the same gateway/policy/budget as any other call.
    meta: dict[str, JSONValue] = {
        "reason_code": reason_code,
        "category": category or _TYPED_FAILURE_CATEGORIES.get(reason_code, "unknown"),
        "correctable": correctable,
        "execution_started": execution_started,
    }
    hint = _TYPED_FAILURE_HINTS.get(reason_code)
    if hint is not None:
        meta["hint"] = hint
    if extra_meta:
        meta.update(extra_meta)
    return ToolResult.failure(
        error or _TYPED_FAILURE_MESSAGES.get(reason_code, _TYPED_FAILURE_MESSAGES["unknown"]),
        meta=meta,
        data=data,
    )


class ReadFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        if not raw_path:
            return _typed_failure("", "invalid_argument", correctable=True)
        max_bytes_raw = request.args.get("max_bytes")
        if max_bytes_raw is not None and (
            type(max_bytes_raw) is not int or max_bytes_raw <= 0 or max_bytes_raw > MAX_FILE_BYTES
        ):
            # Range is validated before any open: an out-of-range argument
            # is a correctable caller mistake, never a policy refusal.
            return _typed_failure("", "invalid_argument", correctable=True)
        max_bytes = max_bytes_raw if type(max_bytes_raw) is int else None
        read_started = False
        try:
            root = get_workspace_root()
            rel = _workspace_rel_from_raw(raw_path, base_root=root)
            with _PinnedWorkspace(root) as pinned:
                fd, resolved_rel = pinned.open(rel)
                try:
                    resolved = root / resolved_rel
                    if is_private_runtime_path(resolved):
                        return _typed_failure("", "path_not_allowed", correctable=False)
                    # Verified type from the pinned descriptor, before the
                    # extension policy: an ordinary directory is a
                    # correctable path mistake, not a forbidden file.
                    mode = os.fstat(fd).st_mode
                    if stat.S_ISDIR(mode):
                        return _typed_failure("", "path_is_directory", correctable=True)
                    if not stat.S_ISREG(mode):
                        return _typed_failure("", "path_not_allowed", correctable=False)
                    if not _is_allowed_workspace_file(resolved):
                        return _typed_failure("", "extension_not_allowed", correctable=False)
                    if os.fstat(fd).st_size > MAX_FILE_BYTES:
                        return _typed_failure(
                            "",
                            "file_too_large",
                            correctable=False,
                            execution_started=True,
                        )
                    read_started = True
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
        except UnicodeDecodeError:
            # Decoding happens after bytes were read: execution did start.
            return _typed_failure("", "content_not_utf8", correctable=False, execution_started=True)
        except FileNotFoundError:
            return _typed_failure("", "path_not_found", correctable=True)
        except IsADirectoryError:
            return _typed_failure("", "path_is_directory", correctable=True)
        except PermissionError:
            return _typed_failure("", "permission_denied", correctable=False)
        except ValueError:
            if read_started:
                # _read_binary_handle wraps decode failure in ValueError;
                # size was pre-checked, so this stage means content.
                return _typed_failure(
                    "", "content_not_utf8", correctable=False, execution_started=True
                )
            return _typed_failure("", "path_not_allowed", correctable=False)
        except OSError:
            if read_started:
                return _typed_failure("", "read_failed", correctable=False, execution_started=True)
            return _typed_failure("", "unknown", correctable=False, execution_started=None)
        except Exception:  # noqa: BLE001
            return _typed_failure("", "unknown", correctable=False, execution_started=None)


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
            return _typed_failure("Не указан путь файла.", "invalid_argument", correctable=True)
        if not isinstance(content, str):
            return _typed_failure(
                "content должен быть строкой.", "invalid_argument", correctable=True
            )
        mutation_started = False
        try:
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return _typed_failure(
                    "Расширение файла запрещено для записи.",
                    "extension_not_allowed",
                    correctable=False,
                )
            if path.is_dir():
                return _typed_failure(
                    "По указанному пути уже существует директория.",
                    "path_is_directory",
                    correctable=True,
                )
            # F1 (Codex round 12): the binder must tell a fresh
            # creation from a replacement — this handler always
            # overwrites, so the tool reports the fact itself,
            # fixed at effect time, and the binder consumes it.
            existed = path.exists()
            effects = _admit_workspace_write(request, path, create_parents=True, writes_bytes=True)
            # Parents are created pinned inside _write_text_file (S5,
            # DOT FINDING 20:44): a string-path mkdir here would run
            # before the pinned write open and could create a folder
            # outside the root on a swapped parent link — and a writer
            # refusal would not undo it.
            # From here the mutation may create/truncate/write before it
            # fails: an error in this stage must never claim
            # execution_started=False or promise a safe retry.
            mutation_started = True
            _write_text_file(path, content, create=True)
            return ToolResult.success(
                {"output": "Файл сохранён.", "path": str(path), "existed": existed}, meta=effects
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except _PartialWriteError as exc:
            # The file was truncated (or partially written) before the
            # write failed: report the actual effect (S5, DOT FINDING
            # 22:11) instead of pretending nothing happened. The message
            # is static: exc text carries paths/OS detail.
            return _typed_failure(
                "",
                "partial_write",
                correctable=False,
                execution_started=True,
                extra_meta={"workspace_changed_paths": [exc.rel]},
                data={"partial_effect": "write", "affected_paths": [exc.rel]},
            )
        except _PartialRollbackError as exc:
            # The refusal left created parent directories behind:
            # report them as a remaining effect (S5, DOT FINDING
            # 22:58) instead of pretending the refusal left nothing.
            return _typed_failure(
                "",
                "partial_rollback",
                correctable=False,
                execution_started=True,
                extra_meta={"workspace_changed_paths": sorted(exc.remaining)},
                data={"partial_effect": "rollback", "remaining_paths": sorted(exc.remaining)},
            )
        except ValueError:
            if mutation_started:
                return _typed_failure("", "write_failed", correctable=False, execution_started=None)
            return _typed_failure("", "path_not_allowed", correctable=False)
        except PermissionError:
            if mutation_started:
                # May have surfaced after creation/truncation: outcome
                # is unconfirmed, never a policy refusal with no effect.
                return _typed_failure(
                    "",
                    "permission_denied",
                    correctable=False,
                    execution_started=None,
                    category="post_execution",
                )
            return _typed_failure("", "permission_denied", correctable=False)
        except FileNotFoundError:
            if mutation_started:
                return _typed_failure("", "write_failed", correctable=False, execution_started=None)
            return _typed_failure("", "path_not_found", correctable=True)
        except IsADirectoryError:
            if mutation_started:
                return _typed_failure("", "write_failed", correctable=False, execution_started=None)
            return _typed_failure("", "path_is_directory", correctable=True)
        except Exception:  # noqa: BLE001
            # Static message only: raw exception text carries paths.
            if mutation_started:
                return _typed_failure("", "write_failed", correctable=False, execution_started=None)
            return _typed_failure("", "unknown", correctable=False, execution_started=None)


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
            # Parents are created pinned inside _write_text_file (S5,
            # DOT FINDING 20:44) — see WriteFileTool.
            try:
                # O_EXCL when the file must not already exist (S5, DOT
                # FINDING 21:27): a file created concurrently between
                # the existence check above and the open is refused by
                # the open itself, never truncated.
                _write_text_file(path, content, create=True, exclusive=not overwrite)
            except FileExistsError:
                return ToolResult.failure("Файл уже существует. Укажите overwrite=true.")
            return ToolResult.success(
                {"output": "Файл создан.", "path": str(path), "existed": existed}, meta=effects
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except _PartialWriteError as exc:
            # The file was truncated (or partially written) before the
            # write failed: report the actual effect (S5, DOT FINDING
            # 22:11) instead of pretending nothing happened.
            return ToolResult.failure(
                str(exc),
                meta={"workspace_changed_paths": [exc.rel]},
                data={"partial_effect": "write", "affected_paths": [exc.rel]},
            )
        except _PartialRollbackError as exc:
            # The refusal left created parent directories behind:
            # report them as a remaining effect (S5, DOT FINDING
            # 22:58) instead of pretending the refusal left nothing.
            return ToolResult.failure(
                str(exc),
                meta={"workspace_changed_paths": sorted(exc.remaining)},
                data={"partial_effect": "rollback", "remaining_paths": sorted(exc.remaining)},
            )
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
            # The rename itself is pinned (S5, DOT FINDING 20:44): both
            # parents are opened via the pinned root and the rename runs
            # with dir_fd, so a link swapped after the check cannot
            # redirect it outside the pinned root. The destination
            # parent is created (pinned) only after the destination is
            # confirmed absent, so a refusal leaves no created folder
            # behind. The destination type comes from the pinned rename
            # (fixed at effect time), not from the pre-effect check.
            root = get_workspace_root()
            with _PinnedWorkspace(root) as pinned:
                destination_is_dir = pinned.rename(
                    old_path.relative_to(root), new_path.relative_to(root)
                )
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
        except _PartialRollbackError as exc:
            # The refusal left created parent directories behind:
            # report them as a remaining effect (S5, DOT FINDING
            # 22:58) instead of pretending the refusal left nothing.
            return ToolResult.failure(
                str(exc),
                meta={"workspace_changed_paths": sorted(exc.remaining)},
                data={"partial_effect": "rollback", "remaining_paths": sorted(exc.remaining)},
            )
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
            # Pinned rename (S5, DOT FINDING 20:44) — see RenameFileTool:
            # the destination never pre-existed (the handler fails when
            # it does) and it has the source's type by construction.
            root = get_workspace_root()
            with _PinnedWorkspace(root) as pinned:
                destination_is_dir = pinned.rename(
                    source.relative_to(root), target.relative_to(root)
                )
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
        except _PartialRollbackError as exc:
            # The refusal left created parent directories behind:
            # report them as a remaining effect (S5, DOT FINDING
            # 22:58) instead of pretending the refusal left nothing.
            return ToolResult.failure(
                str(exc),
                meta={"workspace_changed_paths": sorted(exc.remaining)},
                data={"partial_effect": "rollback", "remaining_paths": sorted(exc.remaining)},
            )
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
            # The delete itself is pinned (S5, DOT FINDING 20:44): the
            # parent is opened via the pinned root and the entry is
            # removed relative to that fd, so a link swapped after the
            # check cannot redirect the delete outside the pinned root.
            # A symlink is unlinked, never followed. A directory is
            # removed by a pinned recursive walk (no shutil.rmtree on a
            # path string).
            root = get_workspace_root()
            with _PinnedWorkspace(root) as pinned:
                pinned.delete(target.relative_to(root), recursive=recursive)
            return ToolResult.success({"output": "Удалено.", "path": str(target)}, meta=effects)
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except _PartialDeleteError as exc:
            # Some entries were already removed before the delete
            # failed: report exactly which ones (S5, DOT FINDING
            # 22:11) instead of pretending nothing happened.
            return ToolResult.failure(
                str(exc),
                meta={"workspace_changed_paths": sorted(exc.deleted)},
                data={"partial_effect": "delete", "deleted_paths": sorted(exc.deleted)},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class ApplyPatchTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        diff_text = str(request.args.get("patch") or "")
        dry_run = bool(request.args.get("dry_run", False))
        if not raw_path or not diff_text.strip():
            return _typed_failure("Нужны path и patch.", "invalid_argument", correctable=True)
        contract_error = _validate_patch_contract(diff_text)
        if contract_error is not None:
            return _typed_failure(contract_error, "invalid_patch", correctable=True)
        mutation_started = False
        try:
            root = get_workspace_root()
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return _typed_failure(
                    "Расширение файла запрещено для patch.",
                    "extension_not_allowed",
                    correctable=False,
                )
            # The original is read from the pinned root, not by re-resolving
            # the path (S5, DEC-E04-T02-BUDGET-001): _read_file stats the path
            # and then opens it, so a swap between the check and the open
            # could redirect the read to a FIFO (hang) or a device; the
            # pinned open fstats the obtained descriptor instead.
            with _PinnedWorkspace(root) as pinned:
                fd, _resolved_rel = pinned.open(path.relative_to(root))
                try:
                    try:
                        original, _, truncated = _read_fd_content(fd)
                        if truncated:
                            raise _ReadSizeError("Файл слишком большой для чтения.")
                    except _ReadSizeError:
                        return _typed_failure(
                            "",
                            "file_too_large",
                            correctable=False,
                            execution_started=True,
                            extra_meta={"workspace_changed_paths": []},
                        )
                    except (UnicodeDecodeError, _ReadContentError):
                        return _typed_failure(
                            "",
                            "content_not_utf8",
                            correctable=False,
                            execution_started=True,
                            extra_meta={"workspace_changed_paths": []},
                        )
                    except ValueError:
                        # Unexpected read failure is not evidence of invalid text.
                        return _typed_failure(
                            "", "unknown", correctable=False, execution_started=None
                        )
                finally:
                    os.close(fd)
            try:
                patched = _apply_unified_patch(original, diff_text)
            except Exception:  # noqa: BLE001
                # Context/version mismatch, detected on the in-memory
                # original before admission or any write.
                return _typed_failure("", "patch_not_applicable", correctable=True)
            effects: dict[str, JSONValue] = (
                {"workspace_changed_paths": []} if request.workspace_file_budget else {}
            )
            if not dry_run:
                effects = _admit_workspace_write(request, path, writes_bytes=True) or {}
                # From here the file may be truncated/partially written
                # before a failure: never claim not-started/correctable.
                mutation_started = True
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
        except _PartialWriteError as exc:
            # The file was truncated (or partially written) before the
            # write failed: report the actual effect (S5, DOT FINDING
            # 22:11) instead of pretending nothing happened. The message
            # is static: exc text carries paths/OS detail.
            return _typed_failure(
                "",
                "partial_write",
                correctable=False,
                execution_started=True,
                extra_meta={"workspace_changed_paths": [exc.rel]},
                data={"partial_effect": "write", "affected_paths": [exc.rel]},
            )
        except _PartialRollbackError as exc:
            # The refusal left created parent directories behind:
            # report them as a remaining effect (S5, DOT FINDING
            # 22:58) instead of pretending the refusal left nothing.
            return _typed_failure(
                "",
                "partial_rollback",
                correctable=False,
                execution_started=True,
                extra_meta={"workspace_changed_paths": sorted(exc.remaining)},
                data={"partial_effect": "rollback", "remaining_paths": sorted(exc.remaining)},
            )
        except FileNotFoundError:
            if mutation_started:
                return _typed_failure("", "write_failed", correctable=False, execution_started=None)
            return _typed_failure("", "path_not_found", correctable=True)
        except IsADirectoryError:
            if mutation_started:
                return _typed_failure("", "write_failed", correctable=False, execution_started=None)
            return _typed_failure("", "path_is_directory", correctable=True)
        except ValueError:
            if mutation_started:
                return _typed_failure("", "write_failed", correctable=False, execution_started=None)
            return _typed_failure("", "path_not_allowed", correctable=False)
        except PermissionError:
            if mutation_started:
                return _typed_failure(
                    "",
                    "permission_denied",
                    correctable=False,
                    execution_started=None,
                    category="post_execution",
                )
            return _typed_failure("", "permission_denied", correctable=False)
        except Exception:  # noqa: BLE001
            if mutation_started:
                return _typed_failure("", "write_failed", correctable=False, execution_started=None)
            return _typed_failure("", "unknown", correctable=False, execution_started=None)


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
    the check. One directory contributes at most ``MAX_DIR_ENTRIES``
    enumerated entries per call (including skipped ones); when the cap
    fires the result reports ``truncated`` with reason ``max_dir_entries``.
    Never writes; the gateway applies the inspection guard,
    and without a binding the call is refused before this handler.
    """

    def handle(self, request: ToolRequest) -> ToolResult:
        query = str(request.args.get("query") or "").strip()
        if not query:
            return _typed_failure(
                "Не указан поисковый запрос.", "invalid_argument", correctable=True
            )
        max_matches_raw = request.args.get("max_matches")
        max_matches = MAX_SEARCH_MATCHES
        if max_matches_raw is not None:
            if type(max_matches_raw) is not int:
                return _typed_failure(
                    "max_matches должен быть целым числом.",
                    "invalid_argument",
                    correctable=True,
                )
            max_matches = max(1, min(MAX_SEARCH_MATCHES_LIMIT, max_matches_raw))
        try:
            root = get_workspace_root()
            raw_path = str(request.args.get("path") or "").strip()
            rel = Path(".") if not raw_path else _workspace_rel_from_raw(raw_path, base_root=root)
        except FileNotFoundError:
            return _typed_failure("", "path_not_found", correctable=True)
        except PermissionError:
            return _typed_failure("", "permission_denied", correctable=False)
        except ValueError:
            return _typed_failure("", "path_not_allowed", correctable=False)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))
        needle = query.casefold()
        matches: list[dict[str, JSONValue]] = []
        files_searched = 0
        truncated = False
        # Traversal budgets (Greptile P2, PR #234): the walk used to stop
        # only on matches (<=200) or files searched (<=1700), while
        # directories were pushed uncounted and every allowed file was
        # read in full (1700 x 2 MB ~= 3.4 GB per call). The caps mirror
        # ListFilesTool: at most MAX_TREE_DIRS directories visited, at
        # most MAX_SEARCH_BYTES of file content read, and at most
        # MAX_DIR_ENTRIES entries enumerated from any one directory (the
        # enumeration itself is bounded before sorting — DOT FINDING,
        # PR #234 remainder); anything not examined because a cap fired
        # is accounted for below and the result reports truncated with
        # its reasons.
        bytes_read = 0
        files_skipped = 0
        dirs_skipped = 0
        truncated_reasons: set[str] = set()
        try:
            with _PinnedWorkspace(root) as pinned:
                base_fd, base_resolved = pinned.open(rel)
                try:
                    _check_start_path(root / base_resolved, base_root=root)
                    if not stat.S_ISDIR(os.fstat(base_fd).st_mode):
                        return _typed_failure(
                            f"Директория не найдена: {root / base_resolved}",
                            "path_not_directory",
                            correctable=True,
                        )
                    # Each resolved directory is visited once: a link may
                    # point at a directory already reached via another path
                    # (e.g. two branches both linking back to the root).
                    # Without this, directory-only branches loop forever —
                    # neither files_searched nor matches ever grows there.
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
                                # Bounded enumeration (DOT FINDING, PR #234
                                # remainder): count every seen entry before
                                # sorting, including skipped ones — a huge
                                # directory must not cost an unbounded
                                # collect-and-sort before the budgets apply.
                                dir_entries, dir_exhausted = _bounded_dir_entries(
                                    current_fd, limit=MAX_DIR_ENTRIES
                                )
                                names = sorted((entry.name for entry in dir_entries), key=str.lower)
                            except Exception:  # noqa: BLE001
                                continue
                            if dir_exhausted:
                                truncated = True
                                truncated_reasons.add("max_dir_entries")
                            for name in names:
                                if len(matches) >= max_matches or files_searched >= MAX_TREE_FILES:
                                    truncated = True
                                    if len(matches) >= max_matches:
                                        truncated_reasons.add("max_matches")
                                    if files_searched >= MAX_TREE_FILES:
                                        truncated_reasons.add("max_files")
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
                                        if len(visited_dirs) >= MAX_TREE_DIRS:
                                            dirs_skipped += 1
                                            truncated_reasons.add("max_dirs")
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
                                            truncated_reasons.add("max_matches")
                                            break
                                    # Bytes budget: do not read a file whose
                                    # content would exceed it. The name
                                    # match above is kept (it costs no
                                    # read); the content is not searched
                                    # and the file is accounted as skipped.
                                    size = os.fstat(fd).st_size
                                    if bytes_read + min(size, MAX_FILE_BYTES) > MAX_SEARCH_BYTES:
                                        files_skipped += 1
                                        truncated_reasons.add("max_bytes")
                                        continue
                                    try:
                                        content, nbytes, _ = _read_fd_content(fd)
                                    except Exception:  # noqa: BLE001
                                        continue
                                    bytes_read += nbytes
                                    for lineno, line in enumerate(content.splitlines(), start=1):
                                        if len(matches) >= max_matches:
                                            truncated = True
                                            truncated_reasons.add("max_matches")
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
        except FileNotFoundError:
            return _typed_failure("", "path_not_found", correctable=True)
        except PermissionError:
            return _typed_failure("", "permission_denied", correctable=False)
        except ValueError:
            return _typed_failure("", "path_not_allowed", correctable=False)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))
        if files_searched >= MAX_TREE_FILES:
            truncated_reasons.add("max_files")
        if len(matches) >= max_matches:
            truncated_reasons.add("max_matches")
        # Directories still on the stack were never visited because a
        # budget stopped the walk (not because enough matches were found):
        # they count as skipped, so the caller sees what was not examined.
        if truncated_reasons - {"max_matches"}:
            dirs_skipped += len(stack)
        return ToolResult.success(
            {
                "output": "ok",
                "query": query,
                "path": str(base_resolved) if base_resolved != Path(".") else "",
                "matches": matches,
                "files_searched": files_searched,
                "dirs_visited": len(visited_dirs),
                "bytes_read": bytes_read,
                "files_skipped": files_skipped,
                "dirs_skipped": dirs_skipped,
                "max_dir_entries": MAX_DIR_ENTRIES,
                "truncated": truncated or len(matches) >= max_matches or bool(truncated_reasons),
                "truncated_reasons": sorted(truncated_reasons),
            }
        )


def _captured_process_view(raw: bytes, seen: int) -> tuple[str, bool]:
    encoded = raw[:MAX_VIEW_BYTES].decode("utf-8", errors="replace").encode("utf-8")
    view = encoded[:MAX_VIEW_BYTES].decode("utf-8", errors="ignore")
    return view, seen > len(raw[:MAX_VIEW_BYTES]) or len(encoded) > MAX_VIEW_BYTES


# E04-T03 §6: ``workspace_run`` executes a user script on the isolated
# executor lane, whose budgets are sized for a bounded process, not for a
# three-second probe: ``RootlessPodmanProfile`` allows 15 s per engine CLI
# call and ``SubprocessContainerRunner.timeout`` is 60 s. A 3 s default
# expired on any ordinary script, and the expiry is not a benign error: the
# run reports ``unknown`` and retains the staging slot, which blocks further
# runs for the principal until the environment is reviewed by hand.
#
# This is also the deadline ``_collect`` enforces on the attached ``podman
# start --attach`` run (``core/workspace_python_execution.py:154``): one
# wall-clock budget covering admission-to-exit handshake and the script
# itself. It must dominate the 15 s per-call engine control budgets, so a
# healthy start is never misreported as an unattributed engine fault; it must
# stay finite and positive because the executors reject anything else. Expiry
# is a typed ``workspace_process_timeout`` with the stage retained, never a
# "never started" refusal.
RUN_CODE_DEFAULT_TIMEOUT_SECONDS = 60

# E04-T03 §6: a run stopped by one of these budgets is still an ``unknown``
# outcome for the environment (the stage is retained for review), but the cause
# is known and must be reported: an unattributed "результат неизвестен" hides a
# bounded stop. A bounded stop is not a completed script — ``_collect`` stops
# collecting and kills the attached client, so the process itself may still be
# running; the answer says both facts separately.
TERMINATION_UNCONFIRMED = "Завершение скрипта не подтверждено."
UNKNOWN_OUTCOME_MESSAGE = (
    "Результат исполнения неизвестен. Изменения среды не опубликованы; требуется проверка."
)


def unknown_outcome_message(reason_code: str | None, *, timeout: float | None = None) -> str:
    """Причина остановки, когда она известна, вместо общего «неизвестно».

    Причина остановки и её следствие — разные факты: таймаут или лимит вывода
    прекращают сбор результата, но не доказывают, что сам скрипт завершился.
    Поэтому сообщение называет причину и отдельно — неподтверждённое завершение.
    """
    if reason_code == "workspace_process_timeout":
        cause = "Остановка по таймауту исполнителя"
        if timeout is not None:
            cause += f" ({timeout:g} с)"
        return (
            f"{cause}. {TERMINATION_UNCONFIRMED} Изменения среды не опубликованы; "
            "требуется проверка перед новым запуском."
        )
    if reason_code == "workspace_output_limit":
        return (
            "Остановка по лимиту вывода исполнителя: вывод сверх лимита не записан. "
            f"{TERMINATION_UNCONFIRMED} Изменения среды не опубликованы; "
            "требуется проверка перед новым запуском."
        )
    return UNKNOWN_OUTCOME_MESSAGE


class RunCodeTool:
    def __init__(
        self,
        timeout: int = RUN_CODE_DEFAULT_TIMEOUT_SECONDS,
        *,
        backend: ComputerBackend | None = None,
        principal_id: str | None = None,
        process_service: WorkspaceProcessService | None = None,
    ) -> None:
        self.timeout = timeout
        self.backend = backend
        # The principal whose retained stage would block this run. It comes from
        # the caller, like the scoped binding: the model cannot set it.
        self.principal_id = principal_id
        # E04-T05 slice 2: detached launches go through the durable registry.
        self.process_service = process_service

    def _run_detached(self, request: ToolRequest, relative_path: str) -> ToolResult:
        service = self.process_service
        if not isinstance(service, WorkspaceProcessService):
            return ToolResult.failure(
                "Реестр процессов недоступен.",
                meta={
                    "reason_code": "workspace_process_registry_unavailable",
                    "execution_started": False,
                },
            )
        if not service.is_available():
            return ToolResult.failure(
                "Бэкенд процессов недоступен; состояние не подтверждено.",
                meta={"reason_code": "process_unavailable", "execution_started": False},
            )
        capture = request.capture
        if capture is None:
            return trusted_context_failure()
        binding = request.workspace_binding
        if binding is None:
            return ToolResult.failure(
                "Запуск требует scoped workspace binding.",
                meta={
                    "reason_code": "workspace_binding_required",
                    "execution_started": False,
                },
            )
        try:
            record = service.launch_script(
                run=capture.binding.run,
                store=capture.binding.store,
                binding=binding,
                relative_path=relative_path,
            )
        except ProcessRegistryError as exc:
            return failure_from_registry(exc)
        except Exception:  # noqa: BLE001 - never claim an unconfirmed launch started
            logging.getLogger("SlavikAI.Workspace").exception(
                "detached workspace process launch failed unexpectedly"
            )
            return ToolResult.failure(
                "Запуск процесса не подтверждён.",
                meta={"reason_code": "process_spawn_unconfirmed", "execution_started": None},
            )
        return detached_run_success(record)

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
        detached = request.args.get("detached", False)
        if type(detached) is not bool:
            return ToolResult.failure(
                "Параметр detached должен быть true или false.",
                meta={
                    "reason_code": "invalid_process_request",
                    "execution_started": False,
                },
            )
        if detached:
            return self._run_detached(request, relative_path)
        try:
            if self.backend is None:
                return sandbox_execution_failure()
            if request.workspace_binding is None:
                # E04-T04 DOT P2 (27f7e6a): three separate facts, three
                # separate answers. Only a proven UNAVAILABLE backend reports
                # ``sandbox_execution_unavailable`` — that code is the loop's
                # proven environment loss. A failed probe is UNKNOWN: no
                # execution, no loss signal. A healthy backend without a
                # scoped binding is a caller/policy fact.
                #
                # The probe and the principal-stage question come from one
                # reading (DOT P2 on #342): a busy stage is not a lost
                # environment, and asking the pool again here would explain
                # this refusal with a different moment than the probe's.
                from core.computer_backend import python_execution_reading

                reading = python_execution_reading(self.backend, principal_id=self.principal_id)
                if reading.principal_stage_busy:
                    # A retained stage refuses the next run of the same
                    # principal, so a healthy environment does not make this
                    # call executable; the operator must reconcile that stage.
                    return ToolResult.failure(
                        "Запуск заблокирован: у principal уже есть активный или удержанный "
                        "stage; требуется проверка среды перед новым запуском.",
                        meta={
                            "reason_code": "workspace_principal_stage_busy",
                            "execution_started": False,
                            "execution_review_required": True,
                        },
                    )
                if reading.availability is ToolAvailability.UNAVAILABLE:
                    # The stage is free, so the environment itself is the fact.
                    return sandbox_execution_failure()
                if reading.availability is not ToolAvailability.AVAILABLE:
                    return ToolResult.failure(
                        "Состояние изолированной среды не подтверждено.",
                        meta={
                            "reason_code": "sandbox_execution_unverified",
                            "execution_started": False,
                        },
                    )
                return ToolResult.failure(
                    "Запуск требует scoped workspace binding.",
                    meta={
                        "reason_code": "workspace_binding_required",
                        "execution_started": False,
                    },
                )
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
                # E04-T03 fix-pass #1 (DOT FINDING 09:01): a
                # ``WorkspaceUnavailable`` escaping ``execute_python``
                # carries no phase — the same type also leaves
                # ``stage.mark_settled()`` after the process started.
                # Only the executor knows the phase: it reports a
                # genuine pre-launch refusal as an outcome (reason
                # ``sandbox_execution_unavailable``), never as a bare
                # exception. An escaping refusal is therefore an unknown
                # outcome, never a typed "never started".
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
            # Привязка удержанного stage к контейнеру — доверенная служебная
            # запись исполнения (``retained_operation``/``container_id``), а не часть
            # ответа модели: сюда она не попадает ни в ``data``, ни в ``meta``.
            if outcome.reason_code == "sandbox_execution_unavailable":
                if outcome.publication == "retained":
                    # E04-T03 §6: a pre-launch refusal still holds a retained
                    # stage when the container removal or the stage release was
                    # not confirmed, and a retained stage refuses every later
                    # run of the principal ('principal has active or retained
                    # staging', core/rootless_staging.py:283). Reporting the
                    # bare "unavailable" here hid the blocked lane.
                    return ToolResult.failure(
                        "Запуск изолированного исполнения недоступен: staged snapshot "
                        "удержан, требуется проверка среды перед новым запуском.",
                        meta={
                            "reason_code": outcome.reason_code,
                            "execution_started": False,
                            "execution_review_required": True,
                            "publication": "retained",
                        },
                    )
                return sandbox_execution_failure()
            if outcome.reason_code == "workspace_principal_stage_busy":
                # E04-T04 follow-up: a blocked principal is not "changes were not
                # published" — this run never staged anything. The distinct code
                # tells the operator to reconcile the earlier retained stage.
                return ToolResult.failure(
                    "Запуск заблокирован: у principal уже есть активный или удержанный "
                    "stage; требуется проверка среды перед новым запуском.",
                    meta={
                        "reason_code": outcome.reason_code,
                        "execution_started": False,
                        "execution_review_required": True,
                    },
                )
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
            # E04-T03 §6: a retained stage occupies the principal's only
            # staging slot whether or not the process ever started, so the
            # review flag must not depend on the phase. Only a clean release
            # (publication "none") or a completed run needs no such review.
            review_required = (
                outcome.state == "conflict"
                or outcome.cleanup_warning
                or outcome.publication == "retained"
            )
            meta: dict[str, JSONValue] = {
                "execution_started": outcome.execution_started,
                "execution_review_required": review_required,
                "cleanup_warning": outcome.cleanup_warning,
                "publication": outcome.publication,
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
                error = unknown_outcome_message(outcome.reason_code, timeout=self.timeout)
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


# The managed image already has a qualified generic *read-only snapshot*
# process primitive. Do not silently interpret unsupported commands as host
# shell or publish writes from this diagnostic lane.
TERMINAL_DIAGNOSTIC_PROFILE = QualifiedProcessProfile(
    "terminal-diagnostics-v1", (("pwd",), ("ls",), ("ls", "-la"))
)


class WorkspaceTerminalRunTool:
    def __init__(
        self,
        terminal_tool: TerminalTool | None = None,
        *,
        python_executor: RootlessPythonExecutor | None = None,
    ) -> None:
        self._terminal_tool = terminal_tool or TerminalTool()
        self._python_executor = python_executor
        self._executor = (
            RootlessProcessExecutor(
                profile=python_executor.profile,
                workspace=python_executor.workspace,
                limits=python_executor.limits,
                max_output_bytes=python_executor.max_output_bytes,
                staging_pool=python_executor.staging_pool,
                profiles=(TERMINAL_DIAGNOSTIC_PROFILE,),
            )
            if python_executor is not None
            else None
        )

    def handle(self, request: ToolRequest) -> ToolResult:
        command = str(request.args.get("command") or "").strip()
        cwd_mode = str(request.args.get("cwd_mode") or "session_root").strip().lower()
        intent = request.owner_terminal_intent
        if intent is not None:
            return self._run_owner_terminal(request, command=command, cwd_mode=cwd_mode)
        executor = self._executor
        if executor is None or request.workspace_binding is None:
            # Legacy unqualified terminal remains fail-closed.
            return self._terminal_tool.run_oneshot(
                command=command,
                cwd_mode=cwd_mode,
                workspace_root=get_workspace_root(),
                sandbox_root=SANDBOX_ROOT,
            )
        if is_hard_unsafe_command(command):
            return ToolResult.failure("Dangerous command denied by policy.")
        try:
            argv = tuple(shlex.split(command))
        except ValueError:
            return ToolResult.failure("Invalid command syntax.")
        if cwd_mode != "session_root" or not TERMINAL_DIAGNOSTIC_PROFILE.permits(argv):
            return ToolResult.failure(
                "Managed Sandbox terminal currently supports only pwd, ls and ls -la "
                "in the selected workspace snapshot; no host fallback.",
                meta={"reason_code": "process_command_not_allowlisted", "execution_started": False},
            )
        outcome = executor.execute_process(
            request.workspace_binding,
            argv,
            process_profile=TERMINAL_DIAGNOSTIC_PROFILE,
            cwd=".",
            timeout=10,
        )
        data: dict[str, JSONValue] = {
            "output": outcome.stdout.decode("utf-8", errors="replace"),
            "stderr": outcome.stderr.decode("utf-8", errors="replace"),
            "cwd": "/workspace",
            "cwd_mode": cwd_mode,
        }
        review_required = (
            outcome.cleanup_warning
            or outcome.publication == "retained"
            or outcome.state == "unknown"
        )
        meta: dict[str, JSONValue] = {
            "reason_code": outcome.reason_code,
            "execution_started": outcome.execution_started,
            "execution_review_required": review_required,
        }
        if outcome.exit_code is not None:
            data["exit_code"] = outcome.exit_code
        if outcome.state == "exited" and not review_required and outcome.exit_code == 0:
            return ToolResult.success(data, meta=meta)
        return ToolResult.failure(
            "Managed Sandbox command did not complete successfully "
            f"({outcome.reason_code or outcome.state}).",
            meta=meta,
            data=data,
        )

    def _run_owner_terminal(
        self, request: ToolRequest, *, command: str, cwd_mode: str
    ) -> ToolResult:
        intent = request.owner_terminal_intent
        binding = request.workspace_binding
        backend = self._python_executor
        if (
            intent is None
            or binding is None
            or backend is None
            or binding.principal_id != intent.principal_id
            or binding.session_id != intent.session_id
            or command != intent.command.strip()
            or cwd_mode != "session_root"
        ):
            return sandbox_execution_failure()
        if is_hard_unsafe_command(command):
            return ToolResult.failure("Dangerous command denied by policy.")
        try:
            # Lexer recognizes unquoted command separators instead of
            # executing shell expansions/redirections. Quoted values are
            # literal argv; no shell is invoked by this lane.
            lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>")
            lexer.whitespace_split = True
            lexer.commenters = ""
            argv = tuple(lexer)
            if not argv or any(arg and all(c in ";&|<>" for c in arg) for arg in argv):
                raise ValueError("Shell operators are not supported.")
            if Path(argv[0]).name.lower() in {
                "sh",
                "bash",
                "dash",
                "zsh",
                "ksh",
                "fish",
                "csh",
                "tcsh",
                "ash",
                "busybox",
                "env",
                "xargs",
                "command",
                "nohup",
                "timeout",
                "setsid",
                "stdbuf",
            }:
                raise ValueError("Shell interpreters and command wrappers are not supported.")
            if argv[0].startswith("-") or is_hard_unsafe_command(
                shlex.join([Path(argv[0]).name, *argv[1:]])
            ):
                raise ValueError("Dangerous command denied.")
        except ValueError as exc:
            return ToolResult.failure(f"Invalid managed command: {exc}")
        outcome = backend.execute_owner_command(
            binding, argv, timeout=60, cancelled=intent.cancelled
        )
        review_required = (
            outcome.cleanup_warning
            or outcome.publication == "retained"
            or outcome.state == "unknown"
        )
        data: dict[str, JSONValue] = {
            "output": outcome.stdout.decode("utf-8", errors="replace"),
            "stderr": outcome.stderr.decode("utf-8", errors="replace"),
            "cwd": "/workspace",
            "cwd_mode": cwd_mode,
            "publication": outcome.publication,
            "reason_code": outcome.reason_code,
            "execution_review_required": review_required,
        }
        if outcome.changed_paths is not None:
            data["changed_paths"] = sorted(outcome.changed_paths)
        if outcome.exit_code is not None:
            data["exit_code"] = outcome.exit_code
        meta: dict[str, JSONValue] = {
            "reason_code": outcome.reason_code,
            "execution_started": outcome.execution_started,
            "execution_review_required": review_required,
            "publication": outcome.publication,
        }
        if (
            outcome.state == "finished"
            and outcome.publication in {"published", "none"}
            and outcome.exit_code == 0
            and not review_required
        ):
            return ToolResult.success(data, meta=meta)
        return ToolResult.failure(
            f"Managed command result: {outcome.reason_code or outcome.state}; "
            f"publication={outcome.publication}",
            data=data,
            meta=meta,
        )
