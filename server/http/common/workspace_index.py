from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Final

from config.ui_embeddings_settings import UIEmbeddingsSettings
from memory.vector_index import VectorIndex
from server.http.common.key_delegation import KeyAccessContext
from shared.models import JSONValue
from shared.sandbox import is_private_runtime_path
from shared.sandbox_execution import SANDBOX_EXECUTION_MESSAGE

DEFAULT_IGNORED_DIRS: Final[set[str]] = {
    "venv",
    "__pycache__",
    ".git",
    "node_modules",
    "dist",
    "build",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".cache",
}
DEFAULT_ALLOWED_EXTENSIONS: Final[set[str]] = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".json",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".html",
    ".css",
    ".sql",
    ".sh",
}
DEFAULT_MAX_FILE_BYTES: Final[int] = 1_000_000

# Bounded index scan (slice 97). The per-file cap alone left the
# scan itself unbounded: a workspace with 20000 small files was
# indexed and upserted whole (probe on b9a8759f), each upsert an
# embeddings call, and the walk examined however many entries the
# tree held. The caps below bound indexed files, their total
# bytes and examined directory entries; hitting one stops the
# scan and reports ``truncated`` instead of silently presenting
# a partial index as complete. They sit far above a legitimate
# project tree (the ignored dirs already prune venv/node_modules).
MAX_INDEXED_FILES: Final[int] = 10_000
MAX_INDEX_TOTAL_BYTES: Final[int] = 64_000_000
MAX_INDEX_EXAMINED_ENTRIES: Final[int] = 100_000


def env_flag_enabled(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def is_index_enabled(*, index_enabled_env: str) -> bool:
    return env_flag_enabled(index_enabled_env, default=True)


def index_workspace_root(
    *,
    root: Path,
    vectors_db_path: Path,
    load_embeddings_settings: Callable[[], UIEmbeddingsSettings],
    resolve_provider_api_key: Callable[..., str | None],
    access: KeyAccessContext,
    index_enabled_env: str,
    ignored_dirs: set[str],
    allowed_extensions: set[str],
    max_file_bytes: int,
) -> dict[str, JSONValue]:
    if not is_index_enabled(index_enabled_env=index_enabled_env):
        return {
            "ok": False,
            "message": "INDEX disabled",
            "root_path": str(root),
            "indexed_code": 0,
            "indexed_docs": 0,
            "skipped": 0,
            "truncated": False,
            "cap_reached": False,
            "errors": 0,
        }

    embeddings = load_embeddings_settings()
    # The owner OpenAI key is resolved only for the openai embeddings
    # route and only under this principal's access (ADR-0007); a local
    # route never materializes it.
    # Gate upfront (explicit 403 before any indexing work), then hand
    # the index a bounded handle so expiry/revocation mid-index stops
    # the next embeddings request instead of spending a captured key.
    if embeddings.provider == "openai":
        resolve_provider_api_key("openai", access=access, purpose="embeddings")
    openai_api_key = (
        (lambda: resolve_provider_api_key("openai", access=access, purpose="embeddings"))
        if embeddings.provider == "openai"
        else None
    )
    vector_index = VectorIndex(
        str(vectors_db_path),
        provider=embeddings.provider,
        local_model=embeddings.local_model,
        openai_model=embeddings.openai_model,
        openai_api_key=openai_api_key,
    )
    try:
        return _index_workspace_root_with_index(
            root=root,
            vector_index=vector_index,
            index_enabled_env=index_enabled_env,
            ignored_dirs=ignored_dirs,
            allowed_extensions=allowed_extensions,
            max_file_bytes=max_file_bytes,
        )
    finally:
        vector_index.close()


def _read_open_index_fd(fd: int, *, max_bytes: int) -> tuple[bytes | None, int | None]:
    """Bounded bytes from an already-open candidate fd.

    Returns ``(data, size)``; ``data`` is None to skip the file and
    ``size`` is the fstat size when the fd qualified as a regular
    file (so the caller can tell a total-bytes-budget refusal from
    other skips). The file is qualified on the open fd (regular
    file, size within cap) and read with ``pread`` bounded to
    cap + 1, so growth after fstat is caught on the bytes actually
    read. The caller opens with ``O_NONBLOCK``, so a FIFO cannot
    block and is refused here as non-regular.
    """
    if max_bytes < 0:
        return None, None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None, None
        if info.st_size > max_bytes:
            return None, info.st_size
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
        return None, None
    if len(data) > max_bytes:
        return None, info.st_size
    return data, info.st_size


def _open_relative_no_follow(root_fd: int, parts: tuple[str, ...]) -> int | None:
    """Open ``parts`` below the pinned root fd, refusing symlinks.

    Every directory component is opened ``O_DIRECTORY|O_NOFOLLOW``
    with ``openat`` from the previous component's fd and the final
    component ``O_RDONLY|O_NONBLOCK|O_NOFOLLOW``, so no component
    can be swapped for a symlink between a pathname check and the
    open (the SEC-04 descriptor discipline). Returns the final fd
    or None to skip.
    """
    dir_fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            try:
                child_fd = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=dir_fd,
                )
            except OSError:
                return None
            os.close(dir_fd)
            dir_fd = child_fd
        try:
            return os.open(
                parts[-1],
                os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=dir_fd,
            )
        except OSError:
            return None
    finally:
        os.close(dir_fd)


def _read_index_candidate(
    *,
    root_fd: int,
    root_resolved: Path,
    parent_fd: int,
    parent_parts: tuple[str, ...],
    name: str,
    max_bytes: int,
) -> tuple[bytes | None, int | None]:
    """Bounded bytes of one index candidate, or ``(None, size)``.

    The pathname form trusted the path twice: containment resolved
    one object, then ``stat`` + ``open`` on the pathname could
    consistently see a leaf swapped for a symlink out of the
    workspace after the check and index outside content (probe:
    leaf swapped between resolve and stat read the outside file).
    Now the candidate is opened ``O_NOFOLLOW`` from its pinned
    parent directory fd, so the opened object is the one in that
    directory. A symlinked leaf keeps indexing only when its
    target stays inside the root: the target is normalised
    lexically, containment/private checks run on it, and it is
    then opened component by component from the pinned root fd
    with ``O_NOFOLLOW`` — a swapped component, a symlink chain or
    an escape fails closed as a skip. A symlink to a FIFO opens
    ``O_NONBLOCK`` and is refused as non-regular.
    """
    try:
        fd = os.open(
            name,
            os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            return None, None
        fd = None
    if fd is None:
        try:
            target_raw = os.readlink(name, dir_fd=parent_fd)
        except OSError:
            return None, None
        target = Path(target_raw)
        if not target.is_absolute():
            target = root_resolved.joinpath(*parent_parts, target)
        candidate = Path(os.path.normpath(target))
        if is_private_runtime_path(candidate):
            return None, None
        try:
            rel_parts = candidate.relative_to(root_resolved).parts
        except ValueError:
            return None, None
        if not rel_parts:
            return None, None
        fd = _open_relative_no_follow(root_fd, rel_parts)
        if fd is None:
            return None, None
    try:
        return _read_open_index_fd(fd, max_bytes=max_bytes)
    finally:
        os.close(fd)


def _open_dir_relative(root_fd: int, parts: tuple[str, ...]) -> int | None:
    """Open a directory below the pinned root fd, refusing symlinks.

    The walk queue stores path parts, not descriptors: a wide tree
    queued one open fd per pending directory and hit EMFILE, after
    which opens failed silently. Opening component by component
    from the root fd at visit time keeps descriptor use bounded
    regardless of tree width, and a swapped component fails closed
    as None instead of escaping the root.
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


def _index_workspace_root_with_index(
    *,
    root: Path,
    vector_index: VectorIndex,
    index_enabled_env: str,
    ignored_dirs: set[str],
    allowed_extensions: set[str],
    max_file_bytes: int,
) -> dict[str, JSONValue]:
    vector_index.ensure_runtime_ready()
    indexed_code = 0
    indexed_docs = 0
    skipped = 0
    total_bytes = 0
    examined = 0
    truncated = False
    cap_reached = False
    errors = 0
    root_resolved = Path(os.path.realpath(root))
    result: dict[str, JSONValue] = {
        "ok": True,
        "message": None,
        "root_path": str(root),
        "indexed_code": 0,
        "indexed_docs": 0,
        "skipped": 0,
        "truncated": False,
        "cap_reached": False,
        "errors": 0,
    }
    if is_private_runtime_path(root) or is_private_runtime_path(root_resolved):
        # Nothing was indexed; do not present the refusal as a
        # complete successful index.
        result.update(ok=False, message="Workspace root is a private runtime path", truncated=True)
        return result
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        result.update(
            ok=False,
            message="Workspace root cannot be opened for indexing",
            truncated=True,
            errors=1,
        )
        return result
    # Own descriptor walk instead of os.walk: os.walk materialises
    # each directory's full name list before the caller can bound
    # anything, so one directory with a million entries was
    # unbounded memory before the first file was even examined.
    # Streaming scandir over the pinned directory fd lets
    # the examined cap stop the scan, and every child is opened
    # with openat + O_NOFOLLOW from its pinned parent, so neither
    # a parent nor the leaf can be swapped for a symlink between
    # listing and reading. Symlinked directories are not
    # descended, matching os.walk's followlinks=False.
    # Queue path parts only, never descriptors (see
    # _open_dir_relative): descriptor use stays bounded however
    # wide the tree is. Directory open/scan failures are counted
    # and mark the result truncated -- a partial index must not
    # read as complete success.
    pending: list[tuple[str, ...]] = [()]
    try:
        while pending and not truncated:
            parent_parts = pending.pop()
            dir_fd = _open_dir_relative(root_fd, parent_parts)
            if dir_fd is None:
                errors += 1
                truncated = True
                continue
            try:
                # scandir does not close a descriptor passed to it;
                # the dup is ours to close after the scan.
                scan_fd = os.dup(dir_fd)
                try:
                    scan = os.scandir(scan_fd)
                except OSError:
                    os.close(scan_fd)
                    errors += 1
                    truncated = True
                    continue
                try:
                    with scan:
                        for entry in scan:
                            if examined >= MAX_INDEX_EXAMINED_ENTRIES:
                                truncated = True
                                cap_reached = True
                                break
                            examined += 1
                            try:
                                is_directory = entry.is_dir(follow_symlinks=False)
                            except OSError:
                                errors += 1
                                truncated = True
                                continue
                            lexical = root_resolved.joinpath(*parent_parts, entry.name)
                            if is_directory:
                                if entry.name in ignored_dirs or is_private_runtime_path(lexical):
                                    continue
                                pending.append((*parent_parts, entry.name))
                                continue
                            if entry.name.endswith(".sqlite"):
                                skipped += 1
                                continue
                            suffix = Path(entry.name).suffix.lower()
                            if suffix not in allowed_extensions:
                                skipped += 1
                                continue
                            if indexed_code + indexed_docs >= MAX_INDEXED_FILES:
                                truncated = True
                                cap_reached = True
                                break
                            if is_private_runtime_path(lexical):
                                skipped += 1
                                continue
                            remaining_bytes = MAX_INDEX_TOTAL_BYTES - total_bytes
                            if remaining_bytes <= 0:
                                truncated = True
                                cap_reached = True
                                break
                            data, size = _read_index_candidate(
                                root_fd=root_fd,
                                root_resolved=root_resolved,
                                parent_fd=dir_fd,
                                parent_parts=parent_parts,
                                name=entry.name,
                                max_bytes=min(max_file_bytes, remaining_bytes),
                            )
                            if data is None:
                                if size is not None and remaining_bytes < size <= max_file_bytes:
                                    truncated = True
                                    cap_reached = True
                                skipped += 1
                                continue
                            content = data.decode("utf-8", errors="ignore")
                            namespace = (
                                "code"
                                if suffix in {".py", ".ts", ".tsx", ".js", ".jsx", ".sh"}
                                else "docs"
                            )
                            display_path = root.joinpath(*parent_parts, entry.name)
                            vector_index.upsert_text(
                                str(display_path), content, namespace=namespace
                            )
                            total_bytes += len(data)
                            if namespace == "code":
                                indexed_code += 1
                            else:
                                indexed_docs += 1
                finally:
                    os.close(scan_fd)
            finally:
                os.close(dir_fd)
    finally:
        os.close(root_fd)
    result.update(
        indexed_code=indexed_code,
        indexed_docs=indexed_docs,
        skipped=skipped,
        truncated=truncated,
        cap_reached=cap_reached,
        errors=errors,
    )
    return result


def workspace_git_diff(root: Path) -> tuple[str, str | None]:
    return "", SANDBOX_EXECUTION_MESSAGE
