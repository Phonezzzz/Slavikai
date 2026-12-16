"""Cross-process active-writer lease for one browser profile directory.

One lease per profile (E02-T03): two runs — two ``BrowserService``
instances in one process, or two processes — must never drive one
Chromium ``user_data_dir`` at the same time. The lease is a kernel-held
``flock`` on a dedicated lease file, the same mechanism
``ManagedWorkspacePool`` already uses for workspace namespaces
(``core/managed_workspace.py``): strict ``fstat`` qualification of the
lease file, ``LOCK_EX | LOCK_NB``, a live holder reported as
``profile_busy``.

Lease files live in their own root, never next to or inside profile
directories (see ``core/browser_service.py``), so no profile id can ever
collide with a lease file.

The lease file is opened exactly once, with ``O_NOFOLLOW | O_NONBLOCK``
relative to its parent directory (itself opened with
``O_DIRECTORY | O_NOFOLLOW``): a symlink is refused instead of followed, a
FIFO or other special file is refused by ``fstat`` instead of blocking the
open, and the holder record is read and written through the same fd the
``flock`` is taken on — holder diagnostics and the lock always refer to
one inode.

The lease file persists on disk, but the lock itself does not survive a
dead holder: the kernel releases ``flock`` when the holder process dies,
however it dies, so a crashed holder never blocks the profile forever.
A later run re-acquires the flock only after health validation of the
profile directory (a real directory, owned by this user, private,
writable); the previous holder pid is reported back as
``recovered_from_pid`` so recovery is observable instead of silent. The
lease file is never unlinked while held — unlinking a locked file lets two
processes hold "the" lock on different inodes.

Nothing here touches browser internals: Chromium's own ``SingletonLock``
is Chromium's job to validate and clean on startup.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

_LEASE_RECORD_LIMIT = 4096
_PRIVATE_DIR_MODE = 0o700


class BrowserProfileBusyError(RuntimeError):
    """The profile is held by another live run: ``profile_busy``."""


class BrowserProfileLeaseError(RuntimeError):
    """The lease cannot be taken for a reason other than a live holder."""


class BrowserProfileLease:
    """A held profile lease: the open fd owns the ``flock``.

    Closing the fd releases the lock — the kernel does the same when the
    holder process dies. ``release`` is idempotent and best-effort.
    """

    def __init__(
        self,
        *,
        lease_path: Path,
        profile_dir: Path,
        holder_pid: int,
        recovered_from_pid: int | None,
        fd: int,
    ) -> None:
        self.lease_path = lease_path
        self.profile_dir = profile_dir
        self.holder_pid = holder_pid
        self.recovered_from_pid = recovered_from_pid
        self._fd = fd

    @property
    def closed(self) -> bool:
        return self._fd < 0

    def release(self) -> None:
        fd, self._fd = self._fd, -1
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> BrowserProfileLease:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


def acquire_profile_lease(
    lease_path: Path,
    *,
    profile_dir: Path,
    holder: str,
    lease_root: Path | None = None,
    profile_root: Path | None = None,
) -> BrowserProfileLease:
    """Take the active-writer lease for one profile directory.

    ``lease_path`` is the dedicated lease file (in the lease root, never
    inside a profile directory); ``profile_dir`` is health-validated after
    the lock is taken. Raises :class:`BrowserProfileBusyError` when
    another live run holds the profile, and
    :class:`BrowserProfileLeaseError` when the lease file is unqualified
    or the profile directory is unhealthy. The caller must
    :meth:`BrowserProfileLease.release` the returned lease.
    """
    if sys.platform != "linux":
        raise BrowserProfileLeaseError("browser profile lease requires a Linux host")
    if not holder.strip():
        raise ValueError("lease holder must not be blank")
    lease_path = Path(lease_path)
    profile_dir = Path(profile_dir)
    fd = _open_lease_file(lease_path, lease_root=lease_root)
    try:
        _qualify_lease_file(fd, lease_path)
        previous_pid = _read_holder_pid(fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BrowserProfileBusyError(
                "profile_busy: browser profile is held by another run"
                + (
                    f" (pid {previous_pid})"
                    if previous_pid is not None
                    else " (holder pid unknown)"
                )
            ) from exc
        _validate_profile_dir(profile_dir, profile_root=profile_root)
        _write_holder_record(
            fd,
            {
                "pid": os.getpid(),
                "holder": holder,
                "started_at": datetime.now(UTC).isoformat(),
            },
        )
    except (BrowserProfileBusyError, BrowserProfileLeaseError):
        os.close(fd)
        raise
    except OSError as exc:
        os.close(fd)
        raise BrowserProfileLeaseError(
            f"cannot take browser profile lease {lease_path}: {exc}"
        ) from exc
    recovered = previous_pid if previous_pid not in (None, os.getpid()) else None
    return BrowserProfileLease(
        lease_path=lease_path,
        profile_dir=profile_dir,
        holder_pid=os.getpid(),
        recovered_from_pid=recovered,
        fd=fd,
    )


def _open_lease_file(lease_path: Path, *, lease_root: Path | None = None) -> int:
    """Open the lease file once, never following a symlink or blocking.

    The parent chain (lease root, then owner directory) is created
    privately when missing and qualified top-down — ``O_DIRECTORY |
    O_NOFOLLOW`` open, ``fstat`` owner check, ``fchmod`` 0700 through
    the fd — so a group/other-writable parent cannot let another OS
    user unlink/replace the lease file. The lease file is then opened
    relative to the qualified parent with ``O_NOFOLLOW | O_NONBLOCK``,
    so the last component is checked by the kernel instead of being
    resolved first, and a FIFO opens without waiting for a writer
    (``fstat`` refuses it afterwards).
    """
    parent = lease_path.parent
    # The lease file is opened relative to the very parent fd the
    # qualification walk verified — the parent pathname is never
    # re-resolved between check and use.
    dir_fd = _qualify_parent_chain(lease_root, parent, what="browser profile lease")
    try:
        return os.open(
            lease_path.name,
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            0o600,
            dir_fd=dir_fd,
        )
    except OSError as exc:
        raise BrowserProfileLeaseError(
            f"cannot open browser profile lease {lease_path}: {exc}"
        ) from exc
    finally:
        os.close(dir_fd)


def _qualify_lease_file(fd: int, lease_path: Path) -> None:
    """Refuse a lease file that is not a private regular file of this user."""
    info = os.fstat(fd)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_nlink != 1
        or info.st_mode & 0o077
    ):
        raise BrowserProfileLeaseError(f"browser profile lease is unqualified: {lease_path}")


def _make_private_dirs(path: Path) -> None:
    """Create ``path`` and missing parents with ``0700``, regardless of umask.

    ``Path.mkdir(parents=True, mode=...)`` applies ``mode`` to the last
    component only and the umask to all of them, so every newly created
    component is created and then explicitly set to ``0700``. Existing
    components are left as they are.
    """
    missing: list[Path] = []
    current = path
    while not os.path.lexists(current):
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    for component in reversed(missing):
        try:
            os.mkdir(component, _PRIVATE_DIR_MODE)
        except FileExistsError:
            continue
        os.chmod(component, _PRIVATE_DIR_MODE, follow_symlinks=False)


def _validate_profile_dir(profile_dir: Path, *, profile_root: Path | None = None) -> None:
    """Health validation before a profile is used, including after a crash.

    The directory is created privately (``0700``, the mode Playwright
    itself uses for a new ``user_data_dir``) when missing. An existing one
    must be a real directory — not a symlink, not a file — owned by this
    user and writable; anything else is an explicit refusal, a broken
    profile is never silently adopted. An existing directory of this user
    with group/other permission bits is tightened to ``0700``: it lives in
    the dedicated profile root and is derived from profile identity, so it
    is ours by construction, and its browser state must stay private.
    """
    # The leaf is created and validated relative to the qualified
    # parent fd, never by re-resolving the profile pathname.
    parent_fd = _qualify_parent_chain(profile_root, profile_dir.parent, what="browser profile")
    try:
        name = profile_dir.name
        if not name:
            raise BrowserProfileLeaseError(
                f"browser profile directory is unqualified: {profile_dir}"
            )
        try:
            info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            try:
                os.mkdir(name, _PRIVATE_DIR_MODE, dir_fd=parent_fd)
            except FileExistsError:
                pass
            except OSError as exc:
                raise BrowserProfileLeaseError(
                    f"cannot create browser profile directory {profile_dir}: {exc}"
                ) from exc
            try:
                info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except OSError as exc:
                raise BrowserProfileLeaseError(
                    f"cannot create browser profile directory {profile_dir}: {exc}"
                ) from exc
        except OSError as exc:
            raise BrowserProfileLeaseError(
                f"cannot inspect browser profile directory {profile_dir}: {exc}"
            ) from exc
        if stat.S_ISLNK(info.st_mode):
            raise BrowserProfileLeaseError(
                f"browser profile directory must not be a symlink: {profile_dir}"
            )
        if not stat.S_ISDIR(info.st_mode):
            raise BrowserProfileLeaseError(
                f"browser profile directory is not a directory: {profile_dir}"
            )
        if info.st_uid != os.geteuid():
            raise BrowserProfileLeaseError(
                f"browser profile directory is not owned by this user: {profile_dir}"
            )
        if stat.S_IMODE(info.st_mode) != _PRIVATE_DIR_MODE:
            try:
                os.chmod(name, _PRIVATE_DIR_MODE, dir_fd=parent_fd, follow_symlinks=False)
                tightened = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except OSError as exc:
                raise BrowserProfileLeaseError(
                    f"cannot make browser profile directory private {profile_dir}: {exc}"
                ) from exc
            if (tightened.st_dev, tightened.st_ino) != (info.st_dev, info.st_ino) or stat.S_IMODE(
                tightened.st_mode
            ) != _PRIVATE_DIR_MODE:
                raise BrowserProfileLeaseError(
                    f"cannot make browser profile directory private {profile_dir}"
                )
        if not os.access(name, os.W_OK, dir_fd=parent_fd):
            raise BrowserProfileLeaseError(
                f"browser profile directory is not writable: {profile_dir}"
            )
    finally:
        os.close(parent_fd)


def _write_holder_record(fd: int, record: dict[str, object]) -> None:
    """Replace the lease file contents with the current holder record.

    The record is informational only — the ``flock`` is the lock — so a
    torn record is tolerated by readers; it only identifies the holder.
    """
    payload = json.dumps(record, sort_keys=True).encode()
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _read_holder_pid(fd: int) -> int | None:
    """Best-effort pid of the recorded holder, read through the lease fd.

    Reads the already qualified lease file — the same inode the ``flock``
    is taken on — and never opens the path again.
    """
    try:
        raw = os.pread(fd, _LEASE_RECORD_LIMIT, 0)
    except OSError:
        return None
    try:
        record = json.loads(raw.decode())
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(record, dict):
        return None
    pid = record.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    return pid


def _qualify_parent_chain(root: Path | None, parent: Path, *, what: str) -> int:
    """Qualify the dedicated root and owner directory above a leaf.

    One top-down fd walk from the filesystem anchor to ``parent``:
    every component is opened relative to its parent fd with
    ``O_PATH | O_DIRECTORY | O_NOFOLLOW`` (or created with
    ``mkdirat`` when missing), so no component is ever re-resolved by
    pathname between check and use. Ancestors above the dedicated
    root are qualified but never chmod'ed — they are not ours: a
    foreign-owned one (its owner can chmod it writable and unlink
    the chain below, sticky bit or not) and a group/other-writable
    non-sticky one (another OS user could unlink/replace the whole
    chain) are refused fail-closed. An ancestor we create ourselves
    is made private (0700): it is ours by creation. A component
    planted in the mkdir race — under a sticky writable ancestor
    another user can win that race — is qualified exactly like a
    pre-existing one, so a planted foreign, writable or symlinked
    ancestor is refused instead of silently adopted. The root and
    everything below it are dedicated: foreign-owned is refused,
    ours is tightened to 0700. Without a known root only the
    immediate parent is qualified.

    Returns an open fd for the qualified parent directory; the
    caller owns it and must close it. Leaf operations relative to
    this fd bind to the directory inode that was qualified, not to
    whatever the pathname resolves to later.
    """
    if root is None:
        _ensure_private_dir(parent, what=what)
        try:
            return os.open(parent, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            raise BrowserProfileLeaseError(
                f"{what} directory is unqualified: {parent}: {exc}"
            ) from exc
    # resolve, not abspath: a symlinked component must not hide a
    # writable ancestor behind a private-looking lexical chain. The
    # walk below then sees only real components of the resolved
    # chain; a symlink appearing afterwards is refused by O_NOFOLLOW.
    root = Path(root).resolve()
    parent = Path(parent).resolve()
    if parent != root and root not in parent.parents:
        raise BrowserProfileLeaseError(
            f"{what} parent {parent} is not under its dedicated root {root}"
        )
    # Index into parent.parts where the dedicated root sits; parts
    # before it are ancestors, the root and below are dedicated.
    dedicated_from = len(root.parts) - 1
    try:
        dir_fd = os.open(parent.anchor, os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        raise BrowserProfileLeaseError(
            f"cannot inspect {what} root parent {parent.anchor}: {exc}"
        ) from exc
    try:
        _qualify_chain_component(
            dir_fd,
            None,
            Path(parent.anchor),
            dedicated=dedicated_from == 0,
            created=False,
            what=what,
        )
        current = Path(parent.anchor)
        for index, name in enumerate(parent.parts[1:], start=1):
            current = current / name
            next_fd, created = _open_or_create_component(dir_fd, name, current, what=what)
            try:
                _qualify_chain_component(
                    next_fd,
                    (dir_fd, name),
                    current,
                    dedicated=index >= dedicated_from,
                    created=created,
                    what=what,
                )
            except BaseException:
                os.close(next_fd)
                raise
            os.close(dir_fd)
            dir_fd = next_fd
    except BaseException:
        os.close(dir_fd)
        raise
    return dir_fd


def _open_or_create_component(
    parent_fd: int, name: str, path: Path, *, what: str
) -> tuple[int, bool]:
    """Open one chain component relative to its parent fd, creating it if missing.

    Returns ``(fd, created)``. ``created`` is true only when this call
    made the directory; a component that appears between the failed
    open and the mkdir (planted, or a concurrent creator) is reported
    as pre-existing and qualified as such by the caller.
    """
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        return os.open(name, flags, dir_fd=parent_fd), False
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise BrowserProfileLeaseError(f"{what} directory is unqualified: {path}: {exc}") from exc
    created = True
    try:
        os.mkdir(name, _PRIVATE_DIR_MODE, dir_fd=parent_fd)
    except FileExistsError:
        created = False
    except OSError as exc:
        raise BrowserProfileLeaseError(f"cannot create {what} directory {path}: {exc}") from exc
    try:
        return os.open(name, flags, dir_fd=parent_fd), created
    except OSError as exc:
        raise BrowserProfileLeaseError(f"{what} directory is unqualified: {path}: {exc}") from exc


def _qualify_chain_component(
    dir_fd: int,
    at: tuple[int, str] | None,
    path: Path,
    *,
    dedicated: bool,
    created: bool,
    what: str,
) -> None:
    """Qualify one fd-walk component; tighten dedicated/created ones to 0700.

    ``at`` is ``(parent_fd, name)`` for the chmod of a component we
    may tighten (``None`` for the anchor, which is never chmod'ed
    here: a dedicated anchor is foreign-owned in practice and
    refused). The tightened mode is verified through the held fd, so
    a chmod that landed on a swapped component is detected, not
    trusted.
    """
    try:
        info = os.fstat(dir_fd)
    except OSError as exc:
        raise BrowserProfileLeaseError(f"cannot inspect {what} root parent {path}: {exc}") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise BrowserProfileLeaseError(f"{what} directory is not a directory: {path}")
    if dedicated or created:
        if info.st_uid != os.geteuid():
            raise BrowserProfileLeaseError(f"{what} directory is not owned by this user: {path}")
        if stat.S_IMODE(info.st_mode) != _PRIVATE_DIR_MODE:
            if at is None:
                raise BrowserProfileLeaseError(f"{what} directory is unqualified: {path}")
            parent_fd, name = at
            try:
                os.chmod(name, _PRIVATE_DIR_MODE, dir_fd=parent_fd, follow_symlinks=False)
                tightened = os.fstat(dir_fd)
            except OSError as exc:
                raise BrowserProfileLeaseError(
                    f"cannot make {what} directory private {path}: {exc}"
                ) from exc
            if stat.S_IMODE(tightened.st_mode) != _PRIVATE_DIR_MODE:
                raise BrowserProfileLeaseError(f"cannot make {what} directory private {path}")
        return
    # Pre-existing ancestor above the root: not ours to chmod.
    # A foreign-owned ancestor is never safe: its owner can chmod
    # it writable and unlink the chain below, sticky bit or not
    # (sticky restrains other users, not the directory owner).
    if info.st_uid not in (0, os.geteuid()):
        raise BrowserProfileLeaseError(f"{what} root parent is owned by another user: {path}")
    if (info.st_mode & 0o022) and not (info.st_mode & stat.S_ISVTX):
        raise BrowserProfileLeaseError(f"{what} root parent is group/other-writable: {path}")


def _ensure_private_dir(path: Path, *, what: str) -> None:
    """Create ``path`` privately if missing, then qualify and tighten it."""
    try:
        _make_private_dirs(path)
    except OSError as exc:
        raise BrowserProfileLeaseError(f"cannot create {what} directory {path}: {exc}") from exc
    _tighten_dir(path, what=what)


def _tighten_dir(path: Path, *, what: str) -> None:
    """Refuse a foreign-owned directory; fchmod ours to 0700 via fd."""
    try:
        dir_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise BrowserProfileLeaseError(f"{what} directory is unqualified: {path}: {exc}") from exc
    try:
        info = os.fstat(dir_fd)
        if info.st_uid != os.geteuid():
            raise BrowserProfileLeaseError(f"{what} directory is not owned by this user: {path}")
        if stat.S_IMODE(info.st_mode) != _PRIVATE_DIR_MODE:
            os.fchmod(dir_fd, _PRIVATE_DIR_MODE)
    except BrowserProfileLeaseError:
        raise
    except OSError as exc:
        raise BrowserProfileLeaseError(
            f"cannot make {what} directory private {path}: {exc}"
        ) from exc
    finally:
        os.close(dir_fd)
