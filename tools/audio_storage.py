from __future__ import annotations

import errno
import os
import stat
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

#: Legacy audio area for direct/local (owner-process) construction and
#: for the owner principal, whose sandbox area is ``sandbox/`` itself.
#: A scoped Agent binds its tools to ``<fallback_sandbox_root>/audio``
#: instead: owner ``sandbox/audio``, member
#: ``sandbox-principals/<hash>/audio`` (outside the owner's ``sandbox/``
#: tool area, holding no sibling member), managed pool
#: ``<managed root>/audio``. The basename is therefore only ever
#: resolved inside the caller's own audio root.
LEGACY_AUDIO_ROOT = Path("sandbox/audio")

_NOT_FOUND_ERRNOS = {
    errno.ENOENT,
    errno.ENOTDIR,
    errno.ELOOP,
    errno.EACCES,
    errno.ENAMETOOLONG,
}


class AudioNotFoundError(FileNotFoundError):
    """The named audio file is not in the caller's audio root.

    Missing, foreign (present only in another principal's root),
    symlinked, non-regular and traversal names all surface as this
    one error, so probing a basename gives no existence oracle.
    """


class AudioStorageError(OSError):
    """The caller's audio root cannot be written safely."""


def resolve_audio_root(
    audio_root_getter: Callable[[], Path | None] | None,
) -> Path:
    """Audio root bound to the owning Agent's principal, else legacy."""
    if audio_root_getter is not None:
        root = audio_root_getter()
        if root is not None:
            return Path(root)
    return LEGACY_AUDIO_ROOT


def _open_audio_dir(root: Path, *, create: bool) -> int:
    """Open the audio directory itself, refusing a symlinked root.

    ``O_NOFOLLOW`` on the final component means a planted
    ``audio -> <foreign tree>`` symlink fails closed instead of
    redirecting reads/writes into another principal's area.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        return os.open(root, flags)
    except FileNotFoundError:
        if not create:
            raise AudioNotFoundError("audio file not found") from None
    except OSError as exc:
        if create:
            raise AudioStorageError("audio root is not a usable directory") from exc
        if exc.errno in _NOT_FOUND_ERRNOS:
            raise AudioNotFoundError("audio file not found") from None
        # System errors (EMFILE, EIO, ...) are not a missing file:
        # propagate them instead of masking resource exhaustion as
        # "not found" (Gemini finding, PR #390).
        raise
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AudioStorageError("audio root cannot be created") from exc
    try:
        return os.open(root, flags)
    except OSError as exc:
        # A symlink (or file) raced into place: fail closed.
        raise AudioStorageError("audio root is not a usable directory") from exc


def open_audio_for_read(root: Path, raw_name: str) -> tuple[str, BinaryIO]:
    """Open ``raw_name``'s basename inside ``root``, pinned by fd.

    Only the basename is honoured (legacy semantics): a foreign
    absolute/relative path naming another principal's file resolves
    to the same basename in the caller's own root, and is
    indistinguishable from a missing file when the caller has no
    such file. The final component is opened ``O_NOFOLLOW`` and
    must fstat as a regular file, so a symlink planted in the
    caller's root cannot redirect the read outside it.
    """
    name = Path(raw_name.strip()).name
    if not name or name in {".", ".."}:
        raise AudioNotFoundError("audio file not found")
    dir_fd = _open_audio_dir(root, create=False)
    try:
        try:
            fd = os.open(
                name,
                os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=dir_fd,
            )
        except (OSError, ValueError) as exc:
            if isinstance(exc, ValueError) or exc.errno in _NOT_FOUND_ERRNOS:
                raise AudioNotFoundError("audio file not found") from None
            # EMFILE/EIO and other system errors propagate: masking
            # them as "not found" hides resource exhaustion.
            raise
    finally:
        os.close(dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise AudioNotFoundError("audio file not found")
        handle = os.fdopen(fd, "rb")
    except BaseException:
        # fdopen failure included: ownership never transferred.
        os.close(fd)
        raise
    return name, handle


def read_audio_bytes(root: Path, raw_name: str, *, max_bytes: int) -> bytes:
    """Read ``raw_name`` from ``root`` through the pinned fd opener.

    The HTTP TTS readback uses this same opener as STT instead of a
    pathname check followed by a separate open: the audio root and
    the final component are both opened ``O_NOFOLLOW`` and pinned by
    fd, so a symlinked root (or a root swapped for a symlink after
    any earlier check) fails closed as :class:`AudioNotFoundError`
    instead of redirecting the read into another principal's tree.
    The size cap is enforced on the bytes actually read from that
    fd (``max_bytes + 1``), so growth after the open is caught;
    exceeding it raises ``ValueError("file too large")``, preserving
    the readback's previous error contract.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    _name, handle = open_audio_for_read(root, raw_name)
    try:
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = handle.read(min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        handle.close()
    if len(data) > max_bytes:
        raise ValueError("file too large")
    return data


def write_audio(root: Path, file_name: str, data: bytes) -> Path:
    """Write ``data`` as a new file inside ``root``; return its path.

    The file is created ``O_CREAT|O_EXCL|O_NOFOLLOW`` relative to a
    pinned, non-symlink directory fd, so neither a symlinked audio
    root nor a pre-planted symlink at the target name can redirect
    the write into another principal's tree. A name collision (same
    text synthesized twice within one second) retries with a unique
    suffix instead of overwriting the earlier file.
    """
    name = Path(file_name).name
    if not name or name != file_name:
        raise AudioStorageError("invalid audio file name")
    dir_fd = _open_audio_dir(root, create=True)
    try:
        stem, dot, suffix = name.rpartition(".")
        candidates = [name] + [
            f"{stem}_{uuid.uuid4().hex[:8]}.{suffix}" if dot else f"{name}_{uuid.uuid4().hex[:8]}"
            for _ in range(8)
        ]
        for candidate in candidates:
            try:
                fd = os.open(
                    candidate,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
            except FileExistsError:
                continue
            except OSError as exc:
                raise AudioStorageError("audio file cannot be created") from exc
            owned_fd = fd
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise AudioStorageError("audio file is not a regular file")
                with os.fdopen(fd, "wb") as handle:
                    # The handle owns the fd from here; closing the
                    # raw number again could close a reused fd.
                    owned_fd = -1
                    handle.write(data)
            except BaseException:
                if owned_fd >= 0:
                    try:
                        os.close(owned_fd)
                    except OSError:
                        pass
                # Only the file this call exclusively created is
                # removed; a partial synthesis is not left behind.
                try:
                    os.unlink(candidate, dir_fd=dir_fd)
                except OSError:
                    pass
                raise
            return root / candidate
        raise AudioStorageError("audio file name collision")
    finally:
        os.close(dir_fd)
