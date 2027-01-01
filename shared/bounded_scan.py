from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

# Shared bounded streaming scan (#672 workspace index + ProjectTool).
# One primitive so both index paths keep identical resource and
# honesty semantics: every directory entry is examined-counted,
# reads are bounded on the open fd, hitting a budget stops the
# scan, and errors/skips are totalled -- a partial index is never
# reported as complete.


@dataclass(frozen=True)
class ScanLimits:
    max_indexed_files: int = 10_000
    max_total_bytes: int = 64_000_000
    max_examined_entries: int = 100_000
    max_file_bytes: int = 1_000_000


@dataclass
class ScanStats:
    examined: int = 0
    skipped: int = 0
    errors: int = 0
    truncated: bool = False
    cap_reached: bool = False
    total_bytes: int = 0
    indexed: int = 0
    # Bounded human-readable skip reasons (paths already inside the
    # caller's sandbox); skipped_total above stays exact.
    skip_reasons: list[str] = field(default_factory=list)
    max_skip_reasons: int = 100

    def note_skip(self, reason: str) -> None:
        self.skipped += 1
        if len(self.skip_reasons) < self.max_skip_reasons:
            self.skip_reasons.append(reason)

    def note_error(self, reason: str) -> None:
        self.errors += 1
        self.truncated = True
        if len(self.skip_reasons) < self.max_skip_reasons:
            self.skip_reasons.append(reason)


@dataclass(frozen=True)
class ScanCandidate:
    # Path parts relative to the scan root (base), name included.
    parts: tuple[str, ...]
    data: bytes

    @property
    def name(self) -> str:
        return self.parts[-1]

    @property
    def suffix(self) -> str:
        return Path(self.name).suffix.lower()


def _read_open_fd(fd: int, *, max_bytes: int) -> tuple[bytes | None, int | None, bool]:
    """Bounded bytes from an open candidate fd.

    Returns ``(data, size, io_error)``; ``data`` is None to skip,
    ``size`` is the fstat size for a regular file, and ``io_error``
    distinguishes an actual fstat/read failure on an eligible file
    from an intentional skip (non-regular/oversize). Qualified on the open fd
    and read with ``pread`` bounded to cap + 1, so growth after
    fstat is caught on bytes actually read. Caller opens
    ``O_NONBLOCK`` so a FIFO cannot block and is refused here.
    """
    if max_bytes < 0:
        return None, None, False
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None, None, False
        if info.st_size > max_bytes:
            return None, info.st_size, False
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        offset = 0
        while remaining > 0:
            chunk = os.pread(fd, min(65536, remaining), offset)
            if not chunk:
                break
            chunks.append(chunk)
            offset += len(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    except OSError:
        return None, None, True
    if len(data) > max_bytes:
        return None, info.st_size, False
    return data, info.st_size, False


def _open_relative_no_follow(root_fd: int, parts: tuple[str, ...]) -> tuple[int | None, bool]:
    """Open ``parts`` below pinned root fd, refusing symlinks."""
    dir_fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            try:
                child_fd = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=dir_fd,
                )
            except OSError as exc:
                # Swapped symlink/non-dir component: intentional
                # fail-closed skip; other failures are I/O errors.
                return None, exc.errno not in (errno.ELOOP, errno.ENOTDIR, errno.ENOENT)
            os.close(dir_fd)
            dir_fd = child_fd
        try:
            return (
                os.open(
                    parts[-1],
                    os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=dir_fd,
                ),
                False,
            )
        except OSError as exc:
            return None, exc.errno not in (errno.ELOOP, errno.ENOENT)
    finally:
        os.close(dir_fd)


def _read_candidate(
    *,
    root_fd: int,
    root_resolved: Path,
    parent_fd: int,
    parent_parts: tuple[str, ...],
    name: str,
    max_bytes: int,
    path_allowed: Callable[[Path], bool],
) -> tuple[bytes | None, int | None, bool]:
    """Bounded bytes of one candidate, or ``(None, size, io_error)``.

    Opened ``O_NOFOLLOW`` from the pinned parent fd. A symlinked
    leaf indexes only when its target stays inside the root and
    passes ``path_allowed``; then it is opened component-wise from
    the pinned root fd, so a swapped component, chain or escape
    fails closed. Symlink to FIFO opens O_NONBLOCK, refused as
    non-regular.
    """
    try:
        fd = os.open(
            name,
            os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            return None, None, True
        fd = None
    if fd is None:
        try:
            target_raw = os.readlink(name, dir_fd=parent_fd)
        except OSError:
            return None, None, True
        target = Path(target_raw)
        if not target.is_absolute():
            target = root_resolved.joinpath(*parent_parts, target)
        candidate = Path(os.path.normpath(target))
        if not path_allowed(candidate):
            return None, None, False
        try:
            rel_parts = candidate.relative_to(root_resolved).parts
        except ValueError:
            return None, None, False
        if not rel_parts:
            return None, None, False
        fd, io_error = _open_relative_no_follow(root_fd, rel_parts)
        if fd is None:
            return None, None, io_error
    try:
        return _read_open_fd(fd, max_bytes=max_bytes)
    finally:
        os.close(fd)


def _open_dir_relative(root_fd: int, parts: tuple[str, ...]) -> int | None:
    """Open a directory below pinned root fd, refusing symlinks.

    Queue stores path parts, not descriptors: descriptor use stays
    bounded however wide the tree is, a swapped component fails
    closed as None.
    """
    dir_fd = os.dup(root_fd)
    for part in parts:
        try:
            child_fd = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=dir_fd,
            )
        except OSError:
            os.close(dir_fd)
            return None
        os.close(dir_fd)
        dir_fd = child_fd
    return dir_fd


def iter_bounded_candidates(
    *,
    root: Path,
    base_parts: tuple[str, ...] = (),
    limits: ScanLimits,
    stats: ScanStats,
    should_descend: Callable[[tuple[str, ...], str], bool],
    should_index: Callable[[str], bool],
    path_allowed: Callable[[Path], bool] = lambda _p: True,
) -> Iterator[ScanCandidate]:
    """Yield indexable files under ``root/base_parts``, bounded.

    ``should_descend(parent_parts, name)`` prunes directories
    (ignored/private/depth); pruned dirs are not errors.
    ``should_index(name)`` filters files by name/extension.
    ``path_allowed`` gates symlink targets (lexical, inside root).
    The caller indexes each candidate and increments
    ``stats.indexed``; the indexed-files budget is checked before
    each candidate is read. Any budget hit stops the whole scan
    with ``truncated`` + ``cap_reached``; open/scan/entry errors
    count in ``errors`` and mark ``truncated`` (partial), but do
    not stop sibling directories. Root open failure is one error.
    """
    root_resolved = Path(os.path.realpath(root))
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        stats.note_error("cannot open scan root")
        return
    pending: list[tuple[str, ...]] = [base_parts]
    try:
        while pending:
            if stats.cap_reached:
                break
            parent_parts = pending.pop()
            dir_fd = _open_dir_relative(root_fd, parent_parts)
            if dir_fd is None:
                stats.note_error("cannot open directory")
                continue
            try:
                # scandir does not close a descriptor passed to it;
                # the dup is ours to close after the scan.
                scan_fd = os.dup(dir_fd)
                try:
                    scan = os.scandir(scan_fd)
                except OSError:
                    os.close(scan_fd)
                    stats.note_error("cannot scan directory")
                    continue
                try:
                    with scan:
                        for entry in scan:
                            if stats.examined >= limits.max_examined_entries:
                                stats.truncated = True
                                stats.cap_reached = True
                                break
                            stats.examined += 1
                            try:
                                is_directory = entry.is_dir(follow_symlinks=False)
                            except OSError:
                                stats.note_error("cannot stat entry")
                                continue
                            if is_directory:
                                if should_descend(parent_parts, entry.name):
                                    pending.append((*parent_parts, entry.name))
                                continue
                            if not should_index(entry.name):
                                stats.note_skip("unsupported file type")
                                continue
                            if stats.indexed >= limits.max_indexed_files:
                                stats.truncated = True
                                stats.cap_reached = True
                                break
                            lexical = root_resolved.joinpath(*parent_parts, entry.name)
                            if not path_allowed(lexical):
                                stats.note_skip("path not allowed")
                                continue
                            remaining = limits.max_total_bytes - stats.total_bytes
                            if remaining <= 0:
                                stats.truncated = True
                                stats.cap_reached = True
                                break
                            data, size, io_error = _read_candidate(
                                root_fd=root_fd,
                                root_resolved=root_resolved,
                                parent_fd=dir_fd,
                                parent_parts=parent_parts,
                                name=entry.name,
                                max_bytes=min(limits.max_file_bytes, remaining),
                                path_allowed=path_allowed,
                            )
                            if data is None:
                                if io_error:
                                    stats.note_error("cannot open or read file")
                                    continue
                                if size is not None and remaining < size <= limits.max_file_bytes:
                                    stats.truncated = True
                                    stats.cap_reached = True
                                    stats.note_skip("total bytes budget reached")
                                    break
                                stats.note_skip("file skipped")
                                continue
                            stats.total_bytes += len(data)
                            yield ScanCandidate(parts=(*parent_parts, entry.name), data=data)
                finally:
                    os.close(scan_fd)
            finally:
                os.close(dir_fd)
    finally:
        os.close(root_fd)
