"""Remember trusted configured execution namespaces across configuration changes.

Only startup configuration can add a namespace; session paths never grant
authority. The append-only inventory is private and a corrupted inventory
fails closed rather than un-fencing former principal directories.
"""

from __future__ import annotations

import fcntl
import os
import stat
from pathlib import Path

from config.private_json import write_private_json
from llm.strict_json import MAX_JSON_FILE_BYTES, loads_strict


def _private_file(fd: int) -> None:
    info = os.fstat(fd)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
        or info.st_nlink != 1
    ):
        raise ValueError("Invalid private workspace namespace inventory")


def remembered_workspace_states(
    state_dir: Path, configured: Path | None, *, read_only: bool
) -> tuple[Path, ...]:
    state_dir = state_dir.resolve()
    inventory = state_dir / "workspace-namespaces.json"
    if configured is None and not inventory.exists() and not inventory.is_symlink():
        return ()
    if not read_only:
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not state_dir.exists():
        return (configured,) if configured else ()
    info = state_dir.lstat()
    # Existing .run can be 0755, but may not be writable by other users.
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ValueError("Invalid workspace namespace inventory parent")

    def read() -> tuple[Path, ...]:
        try:
            fd = os.open(inventory, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        except FileNotFoundError:
            return ()
        with os.fdopen(fd, "rb") as handle:
            _private_file(handle.fileno())
            data = handle.read(MAX_JSON_FILE_BYTES + 1)
        if len(data) > MAX_JSON_FILE_BYTES:
            raise ValueError("Workspace namespace inventory too large")
        raw = loads_strict(data)
        if (
            not isinstance(raw, dict)
            or raw.keys() != {"roots"}
            or not isinstance(raw["roots"], list)
        ):
            raise ValueError("Invalid workspace namespace inventory")
        roots = []
        for value in raw["roots"]:
            if not isinstance(value, str):
                raise ValueError("Invalid workspace namespace inventory root")
            path = Path(value)
            if (
                not path.is_absolute()
                or path == Path("/")
                or ".." in path.parts
                or str(path) != value
            ):
                raise ValueError("Invalid workspace namespace inventory root")
            roots.append(path)
        return tuple(dict.fromkeys(roots))

    def append(roots: tuple[Path, ...]) -> tuple[Path, ...]:
        if configured is None:
            return roots
        if (
            not configured.is_absolute()
            or configured.resolve() != configured
            or configured == Path("/")
        ):
            raise ValueError("Configured workspace namespace must be canonical")
        # Fence even an unqualified installation namespace. A bad mode
        # can never grant access; the pool's readonly qualification checks
        # private directories independently before returning an owned root.
        return tuple(dict.fromkeys((*roots, configured)))

    if read_only:
        return append(read())
    fd = os.open(
        state_dir / "workspace-namespaces.lock",
        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
        0o600,
    )
    try:
        _private_file(fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        roots = read()
        updated = append(roots)
        if roots != updated:
            write_private_json(inventory, {"roots": [str(path) for path in updated]})
        return updated
    finally:
        os.close(fd)
