"""Bounded host filesystem API for the Owner Host Bridge (E03-T04).

Implements the ``host.fs.*`` capabilities of ADR-0013 §6 on top of the
E03-T03 wire schema (``host_bridge.protocol``). The wire schema for
every capability's ``params``/result was fixed by the E03-T04 schema
proposal with owner corrections (2026-11-23); this module is the
daemon-side enforcement of that contract.

Trust-model points enforced here (ADR-0013 §5, §9, §10, §11):

- **Root-id addressing.** The model addresses files as ``root_id`` +
  relative ``path``; absolute paths are not expressible. Roots come
  from owner configuration only (``~/.config/slavikai/host-bridge.json``,
  fail-closed) or the single built-in workspace root. The config
  validator enforces the ADR §9 allowlist after canonicalization:
  only the built-in workspace and specific subdirectories of
  ``~/Project``, ``~/Documents``, ``~/Downloads`` may become roots.
- **Secret denial over the allowlist.** Every addressed path is
  classified with ``DesktopPathSecurity``; anything but ``normal``
  (including ``ask`` — the bridge never asks, ``/etc`` is a hard deny)
  is rejected with ``protected_path``.
- **Write-exclusions.** SlavikAI checkouts (the daemon's own tree plus
  any structurally detected checkout), the bridge config/launch files,
  the policy store (inside checkouts) and runtime state
  (``~/.local/state/slavikai``) are write-excluded even inside an
  allowed root, even when the config forgets to list them.
- **fd-relative operations (TOCTOU).** After lexical checks, every
  filesystem operation walks directory components with
  ``os.open(..., O_NOFOLLOW, dir_fd=...)`` starting from an fd pinned
  on the root. Symlink traversal is forbidden in v1 (``ELOOP`` →
  ``path_outside_root``) and nested mounts are rejected (``st_dev``
  change or a mount-point component). Containment is therefore
  enforced at operation time by the pinned fd chain, not only by
  string checks at validation time.
- **Frame budget on serialized JSON.** Every response — read chunks,
  list/search pages, capabilities — is shrunk until its serialized
  frame fits ``MAX_FRAME_BYTES`` (JSON escaping counts). A read chunk
  either advances the byte offset or fails with a typed error.
- **Chunked atomic writes.** ``create``/``overwrite`` write chunks to
  a temp file in the target directory (idempotent per offset via
  ``pwrite``, serialized per session under a lock so a delayed
  chunk can never mutate an already-published inode) and publish
  with a single commit: ``os.link`` for
  ``create`` (atomic absence check, no exists()+replace race),
  ``os.rename`` for ``overwrite``. Unfinished writes are size-capped
  and expire after a TTL. The staging file's identity
  (``st_dev``+``st_ino``) is recorded at creation; every later open
  uses ``O_NOFOLLOW`` and re-verifies the identity, so swapping the
  staging name for a symlink (or another file) cannot redirect
  writes outside the root. Orphan cleanup hard-deletes only staging
  files whose identity is in this process's registry (proven
  internal) and whose path is neither write-excluded nor protected;
  a user file that merely matches the staging name pattern is never
  removed by cleanup.
- **Cancel-before-commit.** Mutations check the request's
  ``CancelToken`` immediately before the single publish syscall
  (including the trash rename in delete, after the ``.trashinfo``
  write). A cancelled/timed-out mutation never publishes late; if
  the publish already happened when the response is lost, the
  outcome is unknown to the client (documented in
  ``host_bridge.client``) and must not be auto-retried.
- **Move** is a single ``renameat`` (``renameat2`` with
  ``RENAME_NOREPLACE`` when ``overwrite=false``, so a destination
  created concurrently is never destroyed); ``EXDEV`` is a typed
  error (no copy+delete fallback). **Delete** is trash-only with
  freedesktop ``.trashinfo`` created exclusively before the move; no
  trash on the source's mount → ``trash_unavailable`` and the source
  is untouched.
"""

from __future__ import annotations

import bisect
import ctypes
import errno
import hashlib
import os
import re
import stat as stat_mod
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Final
from urllib.parse import quote

from core.desktop_security import DesktopPathSecurity
from host_bridge.effect import EFFECT_BUILD_FAILED, EffectEmitter
from host_bridge.protocol import (
    CAPABILITY_FS_DELETE,
    CAPABILITY_FS_LIST,
    CAPABILITY_FS_MOVE,
    CAPABILITY_FS_PATCH,
    CAPABILITY_FS_READ,
    CAPABILITY_FS_SEARCH,
    CAPABILITY_FS_STAT,
    CAPABILITY_FS_WRITE,
    MAX_FRAME_BYTES,
    BridgeConfigError,
    BridgeProtocolError,
    BridgeRequest,
    RequestTimeoutError,
    UnknownCapabilityError,
    encode_success,
)
from llm.strict_json import loads_strict, read_bounded_text_file
from shared.patch import apply_unified_patch, validate_patch_contract
from shared.sandbox import read_mount_bindings

# Content budget per read/write chunk. The frame limit is 64 KiB; the
# read path additionally shrinks by serialized size, so this is an
# upper bound on raw bytes per call, not a guarantee of frame fit.
MAX_FS_CHUNK_BYTES: Final[int] = 32 * 1024
# Patch reads the whole file daemon-side; parity with the in-process
# MAX_DESKTOP_READ_BYTES bound.
MAX_PATCH_FILE_BYTES: Final[int] = 1_048_576
# Availability bound (ADR-0013 §7): one write session may not grow a
# temp file past this size.
MAX_WRITE_BYTES: Final[int] = 64 * 1024 * 1024
WRITE_SESSION_TTL_S: Final[float] = 600.0
# Retention bounds (slice 73): the TTL alone did not bound how many
# write sessions -- or how many staged bytes across them -- one
# caller could pin for the whole TTL window. New sessions / growth
# past these caps are refused typed (write_capacity_exceeded);
# live sessions are never evicted and can always commit or abort.
MAX_WRITE_SESSIONS: Final[int] = 32
MAX_STAGED_WRITE_BYTES: Final[int] = 256 * 1024 * 1024
# Positive-only checkout cache bound: eviction only forces a
# recheck, the fail-closed positive semantics are unchanged.
MAX_CHECKOUT_CACHE_ENTRIES: Final[int] = 4096

DEFAULT_LIST_LIMIT: Final[int] = 200
MAX_LIST_LIMIT: Final[int] = 500
DEFAULT_SEARCH_LIMIT: Final[int] = 50
MAX_SEARCH_LIMIT: Final[int] = 200
MAX_SEARCH_QUERY_CHARS: Final[int] = 256
MAX_SEARCH_VISITED: Final[int] = 200_000
MAX_SEARCH_COLLECTED: Final[int] = 10_000
MAX_SUBTREE_ENTRIES: Final[int] = 50_000
MAX_ORPHAN_SWEEP_ENTRIES: Final[int] = 50_000
MAX_LIST_VISITED: Final[int] = 200_000

CONFIG_ENV_VAR: Final[str] = "SLAVIK_HOST_BRIDGE_CONFIG"
CONFIG_FILE_NAME: Final[str] = "host-bridge.json"
BUILTIN_WORKSPACE_ID: Final[str] = "workspace"

_ROOT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9_-]{1,64}$")
_DRIVE_RE: Final[re.Pattern[str]] = re.compile(r"^[a-zA-Z]:")
_TEMP_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^\.(?:.*\.)?hb-[0-9a-f]{32}\.tmp$")


def _staging_name() -> str:
    """Short unique staging name.

    The target name is deliberately not embedded: with
    NAME_MAX=255 a long target name plus a suffix would exceed
    the limit and make valid files unwritable (ENAMETOOLONG).
    """
    return f".hb-{uuid.uuid4().hex}.tmp"


_NAME_MAX_BYTES: Final[int] = 255
_TRASHINFO_SUFFIX: Final[str] = ".trashinfo"
# Longest possible trash entry name (NAME_MAX minus the .trashinfo
# twin): the delete effect projection uses this placeholder, so the
# pre-publish frame check holds for whichever candidate name the
# trash loop finally picks (E03-T08, condition 5).
_MAX_TRASH_NAME_CHARS: Final[int] = _NAME_MAX_BYTES - len(_TRASHINFO_SUFFIX)
# A trash name is at most _MAX_TRASH_NAME_CHARS UTF-8 bytes, and
# json.dumps (ensure_ascii) renders every character as at most 6
# bytes per UTF-8 byte: a control character is 1 UTF-8 byte ->
# \uXXXX (6 bytes), the worst ratio (a non-BMP character is 4 bytes
# -> a 12-byte surrogate pair). The delete projection must budget
# the SERIALIZED name, not the character count: "x" * 245
# serializes to 245 bytes while a real name of 245 control
# characters serializes to 1470 (Codex round 9, finding 1).
_WORST_CASE_TRASH_NAME: Final[str] = "\x01" * _MAX_TRASH_NAME_CHARS
# Chunk size for hashing a staging file (bounded: at most
# MAX_WRITE_BYTES, read in bounded blocks, never loaded whole).
_SHA256_CHUNK_BYTES: Final[int] = 256 * 1024


def _sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of in-hand bytes (patch effect hash)."""
    return hashlib.sha256(data).hexdigest()


def _sha256_file_fd(fd: int, size: int) -> str:
    """SHA-256 hex digest of ``size`` bytes read from ``fd`` at
    offset 0, in bounded chunks (write-commit effect hash: the
    digest covers exactly the bytes the publish will expose)."""
    digest = hashlib.sha256()
    remaining = size
    offset = 0
    while remaining > 0:
        chunk = os.pread(fd, min(_SHA256_CHUNK_BYTES, remaining), offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def _trash_candidate(name: str, attempt: int) -> str:
    """Trash entry name that fits NAME_MAX together with its twin.

    The ``.trashinfo`` metadata file appends 10 bytes to the entry
    name and a collision suffix adds 9 more, so a valid file with a
    250-byte name would exceed NAME_MAX=255 and be undeletable
    (ENAMETOOLONG). The original part is byte-truncated to fit;
    the full original path is recorded inside ``.trashinfo`` per
    the freedesktop spec, so no information is lost.
    """
    suffix = Path(name).suffix
    if len(os.fsencode(suffix)) > 32:
        suffix = ""
    stem = name[: len(name) - len(suffix)] if suffix else name
    extra = "" if attempt == 0 else f"-{uuid.uuid4().hex[:8]}"
    budget = (
        _NAME_MAX_BYTES
        - len(_TRASHINFO_SUFFIX)
        - len(os.fsencode(extra))
        - len(os.fsencode(suffix))
    )
    stem_bytes = os.fsencode(stem)
    if len(stem_bytes) > budget:
        stem = stem_bytes[:budget].decode("utf-8", errors="ignore")
    return f"{stem}{extra}{suffix}"


_DIR_OPEN_FLAGS: Final[int] = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
# Ungranted root ancestors (E03-T11): O_PATH pins without read_dir.
# O_PATH is Linux-only; the getattr guard keeps this module
# importable on other platforms, where the ancestor walk falls
# back to O_RDONLY opens (the daemon itself is Linux-only).
_O_PATH: Final[int] = getattr(os, "O_PATH", 0)
_ANCESTOR_OPEN_FLAGS: Final[int] = _O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


class CancelToken:
    """Cooperative cancellation for one dispatched request.

    The daemon cancels the token when the per-request deadline fires.
    Handlers check it before any publish syscall and periodically in
    long walks, so a cancelled mutation never commits late.
    """

    def __init__(self, *, deadline: float | None = None, request_id: str | None = None) -> None:
        self._event = threading.Event()
        self._deadline = deadline
        self.request_id = request_id

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        if self._event.is_set():
            return True
        return self._deadline is not None and time.monotonic() >= self._deadline

    @property
    def remaining_s(self) -> float:
        """Seconds until the deadline; ``inf`` when there is none."""
        if self._deadline is None:
            return float("inf")
        return max(0.0, self._deadline - time.monotonic())

    def check(self) -> None:
        if self.cancelled:
            raise RequestTimeoutError(request_id=self.request_id)


class FsError(BridgeProtocolError):
    """Typed filesystem failure; ``code`` is the wire error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)


def _invalid_params(message: str) -> FsError:
    return FsError("invalid_params", message)


def _io_error(exc: OSError) -> FsError:
    name = errno.errorcode.get(exc.errno or 0, "EIO")
    return FsError("io_error", f"filesystem operation failed: {name}")


def _ensure_private_trash_dir(path: Path) -> None:
    """Create a trash directory with owner-only (0700) access.

    Trash must never widen access to owner files (ADR-0013 §7):
    creating ``Trash``/``files``/``info`` under a permissive umask
    would leave them 0755, so a 0644 file deleted from a private
    0700 directory would become readable by other local users.
    New directories are created 0700 (a umask can only strip bits);
    an existing directory owned by this user that grants group or
    other access is tightened to 0700; a directory owned by another
    user (or not a real directory) is refused, never used or
    chmodded.
    """
    try:
        st = path.lstat()
    except FileNotFoundError:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = path.lstat()
    if not stat_mod.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
        raise FsError("trash_unavailable", "trash directory is not owned by the user")
    if stat_mod.S_IMODE(st.st_mode) & 0o077:
        # fd-based tightening: no path chmod (the confined worker's
        # seccomp bans path-based metadata syscalls; an fd can only
        # name what Landlock already let it open), and no symlink
        # race between the lstat above and the chmod.
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            # TOCTOU replacement (symlink swap -> ELOOP) or a vanished
            # directory: typed refusal, never a raw OSError.
            raise FsError("trash_unavailable", "trash directory cannot be opened safely") from exc
        try:
            try:
                fst = os.fstat(fd)
            except OSError as exc:
                raise FsError("trash_unavailable", "trash directory cannot be verified") from exc
            if not stat_mod.S_ISDIR(fst.st_mode) or fst.st_uid != os.geteuid():
                raise FsError("trash_unavailable", "trash directory is not owned by the user")
            try:
                os.fchmod(fd, 0o700)
            except PermissionError as exc:
                # Confined worker: metadata syscalls are seccomp-
                # banned, so a loose trash dir cannot be tightened.
                # Refuse typed instead of using a world-readable
                # trash (ADR-0013 §7).
                raise FsError(
                    "trash_unavailable",
                    "trash directory permissions cannot be tightened",
                ) from exc
        finally:
            os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    """Write the whole chunk at ``offset`` or raise.

    ``os.pwrite`` may legally write fewer bytes than requested
    (file-size limit, disk full, signals). Ignoring the return
    value would let commit publish a truncated staging file as a
    successful write, so loop over the remainder and surface any
    failure before publish.
    """
    view = memoryview(data)
    written_total = 0
    while view:
        written = os.pwrite(fd, view, offset + written_total)
        if written <= 0 or written > len(view):
            raise OSError(errno.EIO, "short pwrite")
        written_total += written
        view = view[written:]


# renameat2 syscall number (x86_64) and RENAME_NOREPLACE flag. The
# bridge daemon runs on the owner's Linux host; if the syscall is
# unavailable the move fails typed instead of silently degrading to a
# racy stat+rename.
_SYS_RENAMEAT2: Final[int] = 316
_RENAME_NOREPLACE: Final[int] = 1


def _rename_noreplace(src: str, src_dir_fd: int, dst: str, dst_dir_fd: int) -> None:
    """Atomically rename without replacing an existing destination.

    Raises ``OSError`` with ``EEXIST`` when the destination exists at
    syscall time (a destination created concurrently is never
    destroyed), ``EXDEV`` across filesystems, etc.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(
        ctypes.c_long(_SYS_RENAMEAT2),
        ctypes.c_int(src_dir_fd),
        ctypes.c_char_p(os.fsencode(src)),
        ctypes.c_int(dst_dir_fd),
        ctypes.c_char_p(os.fsencode(dst)),
        ctypes.c_uint(_RENAME_NOREPLACE),
    )
    if result != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


@dataclass(frozen=True)
class Root:
    """One owner-approved filesystem root."""

    id: str
    path: Path  # canonical absolute path
    mode: str  # "ro" | "rw"
    builtin_workspace: bool = False


@dataclass(frozen=True)
class RootsRegistry:
    """Validated roots + write-exclusions the daemon enforces."""

    roots: tuple[Root, ...]
    write_excluded: tuple[Path, ...]  # canonical prefixes from config
    home: Path
    config_path: Path | None = None
    socket_dir: Path | None = None
    # Raw "desktop" section (E03-T10); validated by
    # host_bridge.desktop, never interpreted here.
    desktop_raw: dict[str, object] | None = None
    # Whether the config carries a non-empty "process_profiles"
    # section (E03-T11 split): the profiles themselves are validated
    # by host_bridge.process.load_profiles, but worker confinement
    # must know spawn surfaces are configured before building them.
    # Default False keeps existing constructors compatible.
    has_process_profiles: bool = False

    def by_id(self, root_id: str) -> Root | None:
        for root in self.roots:
            if root.id == root_id:
                return root
        return None

    def describe(self) -> list[dict[str, object]]:
        """Root ids + modes for ``bridge.capabilities`` (no host paths)."""
        return [{"id": root.id, "mode": root.mode} for root in self.roots]


def builtin_workspace_path(home: Path) -> Path:
    return home / ".local" / "share" / "slavikai" / "host-workspace"


def _expand_home(raw: str, home: Path) -> Path:
    if raw == "~":
        return home
    if raw.startswith("~/"):
        return home / raw[2:]
    return Path(raw)


def _canonical(raw: str, home: Path) -> Path:
    return _expand_home(raw, home).resolve()


def _never_root_prefixes(home: Path) -> tuple[Path, ...]:
    return (
        home / ".ssh",
        home / ".gnupg",
        home / ".config",
        home / ".local" / "state" / "slavikai",
        Path("/etc"),
        Path("/usr"),
        Path("/root"),
    )


def _validate_root_path(canonical: Path, *, home: Path, builtin: Path) -> None:
    """Enforce the ADR §9 root allowlist on a canonicalized root path."""
    if canonical == Path("/") or canonical == home:
        raise BridgeConfigError(f"root must not be the filesystem or home root: {canonical}")
    for prefix in _never_root_prefixes(home):
        if canonical == prefix or canonical.is_relative_to(prefix):
            raise BridgeConfigError(f"root is inside a never-root prefix: {canonical}")
    if canonical == builtin:
        return
    for parent_name in ("Project", "Documents", "Downloads"):
        parent = home / parent_name
        if canonical != parent and canonical.is_relative_to(parent):
            return
    raise BridgeConfigError(
        "root is outside the ADR-0013 allowlist (built-in workspace or a "
        f"specific subdirectory of ~/Project, ~/Documents, ~/Downloads): {canonical}"
    )


def resolve_config_path(env: Mapping[str, str] | None = None, *, home: Path | None = None) -> Path:
    """Resolve the host-bridge config path (env override, else XDG config)."""
    source = os.environ if env is None else env
    override = source.get(CONFIG_ENV_VAR, "").strip()
    if override:
        base_home = (home or Path.home()).expanduser()
        return _expand_home(override, base_home)
    xdg = source.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        base = _expand_home(xdg, (home or Path.home()).expanduser())
    else:
        base = (home or Path.home()).expanduser() / ".config"
    return base / "slavikai" / CONFIG_FILE_NAME


def default_registry(*, home: Path | None = None, socket_dir: Path | None = None) -> RootsRegistry:
    """Registry with only the built-in workspace root (no config read)."""
    resolved_home = (home or Path.home()).expanduser().resolve()
    workspace = builtin_workspace_path(resolved_home)
    return RootsRegistry(
        roots=(Root(id=BUILTIN_WORKSPACE_ID, path=workspace, mode="rw", builtin_workspace=True),),
        write_excluded=(),
        home=resolved_home,
        config_path=None,
        socket_dir=socket_dir,
    )


def load_registry(
    env: Mapping[str, str] | None = None,
    *,
    home: Path | None = None,
    socket_dir: Path | None = None,
) -> RootsRegistry:
    """Load and validate the roots config; absent file → built-in default.

    Fail-closed: any parse or validation error raises
    ``BridgeConfigError`` and the daemon refuses to start.
    """
    resolved_home = (home or Path.home()).expanduser().resolve()
    config_path = resolve_config_path(env, home=resolved_home)
    try:
        config_stat = config_path.stat()
    except FileNotFoundError:
        # A dangling symlink also raises FileNotFoundError from
        # stat(), but the path exists as an (invalid) config object:
        # only a truly absent path may fall back to defaults.
        if config_path.is_symlink() or os.path.lexists(config_path):
            raise BridgeConfigError(
                f"host bridge config path exists but is not a readable file: {config_path}"
            ) from None
        registry = default_registry(home=resolved_home, socket_dir=socket_dir)
        return RootsRegistry(
            roots=registry.roots,
            write_excluded=registry.write_excluded,
            home=registry.home,
            config_path=config_path,
            socket_dir=socket_dir,
        )
    except OSError as exc:
        raise BridgeConfigError(f"cannot read host bridge config {config_path}: {exc}") from exc
    if not stat_mod.S_ISREG(config_stat.st_mode):
        raise BridgeConfigError(
            f"host bridge config path exists but is not a regular file: {config_path}"
        )
    try:
        # Bounded+strict like every config loader: plain loads kept
        # the last of duplicate keys (a duplicated root mode
        # ro->rw silently widened access) and read_text had no
        # accumulation bound at all.
        payload = loads_strict(
            read_bounded_text_file(config_path, encoding="utf-8-sig"),
            duplicate_key_prefix="duplicate key in host bridge config: ",
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise BridgeConfigError(f"cannot read host bridge config {config_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise BridgeConfigError(f"host bridge config must be a JSON object: {config_path}")
    unknown = sorted(set(payload) - {"roots", "write_excluded", "process_profiles", "desktop"})
    if unknown:
        raise BridgeConfigError(f"host bridge config has unknown field(s): {', '.join(unknown)}")
    raw_roots = payload.get("roots")
    if not isinstance(raw_roots, list) or not raw_roots:
        raise BridgeConfigError("host bridge config must list at least one root")
    builtin = builtin_workspace_path(resolved_home)
    roots: list[Root] = []
    seen_ids: set[str] = set()
    for entry in raw_roots:
        if not isinstance(entry, dict) or set(entry) - {"id", "path", "mode"}:
            raise BridgeConfigError(f"invalid root entry in host bridge config: {entry!r}")
        root_id = entry.get("id")
        raw_path = entry.get("path")
        mode = entry.get("mode")
        if not isinstance(root_id, str) or not _ROOT_ID_RE.match(root_id):
            raise BridgeConfigError(f"invalid root id in host bridge config: {root_id!r}")
        if root_id in seen_ids:
            raise BridgeConfigError(f"duplicate root id in host bridge config: {root_id!r}")
        seen_ids.add(root_id)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise BridgeConfigError(f"root {root_id!r} has no path")
        if mode not in ("ro", "rw"):
            raise BridgeConfigError(f"root {root_id!r} has invalid mode: {mode!r}")
        canonical = _canonical(raw_path.strip(), resolved_home)
        _validate_root_path(canonical, home=resolved_home, builtin=builtin)
        is_builtin = canonical == builtin
        if is_builtin:
            canonical.mkdir(parents=True, exist_ok=True)
        if not canonical.is_dir():
            raise BridgeConfigError(f"root {root_id!r} is not an existing directory: {canonical}")
        if config_path.resolve().is_relative_to(canonical):
            raise BridgeConfigError(f"root {root_id!r} contains the bridge config file")
        if socket_dir is not None and socket_dir.resolve().is_relative_to(canonical):
            raise BridgeConfigError(f"root {root_id!r} contains the bridge socket directory")
        roots.append(Root(id=root_id, path=canonical, mode=mode, builtin_workspace=is_builtin))
    for i, first in enumerate(roots):
        for second in roots[i + 1 :]:
            if first.path.is_relative_to(second.path) or second.path.is_relative_to(first.path):
                raise BridgeConfigError(
                    f"roots {first.id!r} and {second.id!r} overlap; nested roots are rejected"
                )
    raw_excluded = payload.get("write_excluded", [])
    if not isinstance(raw_excluded, list) or not all(
        isinstance(item, str) and item.strip() for item in raw_excluded
    ):
        raise BridgeConfigError("host bridge config write_excluded must be a list of paths")
    write_excluded = tuple(_canonical(item.strip(), resolved_home) for item in raw_excluded)
    raw_desktop = payload.get("desktop")
    if raw_desktop is not None and not isinstance(raw_desktop, dict):
        raise BridgeConfigError("host bridge config desktop must be an object")
    raw_profiles = payload.get("process_profiles")
    return RootsRegistry(
        roots=tuple(roots),
        write_excluded=write_excluded,
        home=resolved_home,
        config_path=config_path,
        socket_dir=socket_dir,
        desktop_raw=raw_desktop,
        has_process_profiles=isinstance(raw_profiles, list) and bool(raw_profiles),
    )


# --- per-capability params validation (T03 validates the envelope only) ---


def _check_params(params: dict[str, object], allowed: frozenset[str]) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        shown = ", ".join(name[:64] for name in unknown[:8])
        raise _invalid_params(f"unknown params field(s): {shown}")


def _str_param(params: dict[str, object], name: str, *, required: bool = True) -> str | None:
    value = params.get(name)
    if value is None:
        if required:
            raise _invalid_params(f"params.{name} is required")
        return None
    if not isinstance(value, str):
        raise _invalid_params(f"params.{name} must be a string")
    return value


def _int_param(
    params: dict[str, object],
    name: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _invalid_params(f"params.{name} must be an integer")
    if not minimum <= value <= maximum:
        raise _invalid_params(f"params.{name} must be in {minimum}..{maximum}")
    return value


def _bool_param(params: dict[str, object], name: str, *, default: bool) -> bool:
    value = params.get(name, default)
    if not isinstance(value, bool):
        raise _invalid_params(f"params.{name} must be a boolean")
    return value


def _parse_rel_path(raw: str, *, allow_root: bool) -> tuple[str, ...]:
    """Validate a model-supplied relative path; return its components.

    ``()`` means the root itself (only when ``allow_root``). Absolute
    paths, ``~``, drive/UNC forms, NUL, empty components and ``..``
    are rejected before any filesystem touch.
    """
    if not raw or "\x00" in raw:
        raise FsError("invalid_path", "path is empty or contains NUL")
    if raw == ".":
        if allow_root:
            return ()
        raise FsError("invalid_path", "path must name an entry below the root")
    if raw.startswith(("/", "~", "\\")) or _DRIVE_RE.match(raw):
        raise FsError("invalid_path", "path must be relative to the root")
    parts = raw.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise FsError("invalid_path", f"path contains a forbidden component: {part!r}")
    return tuple(parts)


@dataclass(frozen=True)
class _Target:
    root: Root
    parts: tuple[str, ...]  # () = root itself
    lexical: Path  # canonical lexical absolute path (root.path / parts)
    display: str  # "." or "a/b/c" (echoed in results/errors)


@dataclass
class _WriteSession:
    write_id: str
    root_id: str
    dir_parts: tuple[str, ...]
    target_name: str
    temp_name: str
    mode: str  # "create" | "overwrite"
    size: int = 0
    # Bytes accounted against MAX_STAGED_WRITE_BYTES. Reserved
    # before the pwrite that grows the session so concurrent
    # chunks cannot overshoot the aggregate cap; a failed chunk
    # keeps its reservation (bytes may be partially on disk).
    reserved: int = 0
    last_touch: float = 0.0
    # Identity of the staging file recorded at creation. Every later
    # open re-verifies it (with O_NOFOLLOW), so replacing the staging
    # name with a symlink or another file cannot redirect the write.
    temp_dev: int = 0
    temp_ino: int = 0
    # Serializes chunk/commit/abort for this session so a delayed
    # pwrite can never land after commit published the inode.
    lock: threading.Lock = field(default_factory=threading.Lock)
    finished: bool = False
    # Range [dirty_start, dirty_end) that a failed chunk may have
    # partially overwritten in the staging file. While set, commit is
    # refused: publishing would expose bytes from a chunk the client
    # saw fail. Cleared only by a successful chunk write that fully
    # covers the range (or by abort/expiry discarding the session).
    dirty_start: int | None = None
    dirty_end: int = 0


def _type_name(mode: int) -> str:
    if stat_mod.S_ISREG(mode):
        return "file"
    if stat_mod.S_ISDIR(mode):
        return "directory"
    if stat_mod.S_ISLNK(mode):
        return "symlink"
    return "other"


def _iso(mtime: float) -> str:
    return datetime.fromtimestamp(mtime).astimezone().isoformat()


def _entry_dict(name: str, st: os.stat_result) -> dict[str, object]:
    return {
        "name": name,
        "type": _type_name(st.st_mode),
        "size": st.st_size,
        "modified_at": _iso(st.st_mtime),
    }


def is_slavikai_checkout(directory: Path) -> bool:
    """Pure structural checkout probe (no cache): a directory is a
    SlavikAI checkout when it carries the daemon source marker and the
    contract claims file. Callers that check repeatedly keep their own
    cache (``HostFsService._is_slavikai_checkout``); config-load callers
    use this directly (Codex #213 wave 7, P2 4782114073)."""
    return (directory / "host_bridge" / "daemon.py").is_file() and (
        directory / "docs" / "runtime_contract_claims.json"
    ).is_file()


def compute_builtin_exclusions(registry: RootsRegistry) -> tuple[Path, ...]:
    """Built-in write exclusions for a roots registry (no service
    needed): runtime state, bridge config, the service unit file, the
    daemon's own checkout tree, and the configured config/socket paths.
    The same list ``HostFsService`` enforces for every host write;
    reused by ``DesktopConfig.from_raw`` so the screenshots dir passes
    the same write policy (Codex #213 wave 7, P2 4782114073)."""
    home = registry.home
    excluded: list[Path] = [
        home / ".local" / "state" / "slavikai",  # runtime state (ADR §9)
        home / ".config" / "slavikai",  # bridge config dir (launch files)
        home / ".config" / "systemd" / "user" / "slavikai-host-bridge.service",
        Path(__file__).resolve().parents[1],  # the daemon's own checkout tree
    ]
    if registry.config_path is not None:
        excluded.append(registry.config_path.resolve())
    if registry.socket_dir is not None:
        excluded.append(registry.socket_dir.resolve())
    return tuple(dict.fromkeys(excluded))


class HostFsService:
    """Daemon-side ``host.fs.*`` capability handlers (E03-T04)."""

    def __init__(
        self,
        registry: RootsRegistry,
        *,
        security: DesktopPathSecurity | None = None,
        trash_root: Path | None = None,
        mount_bindings_fn: Callable[[], list[tuple[Path, Path]]] = read_mount_bindings,
        commit_hook: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        effect_emitter: EffectEmitter | None = None,
    ) -> None:
        self._registry = registry
        self._security = security or DesktopPathSecurity(home=registry.home)
        self._trash_root = trash_root
        self._mount_bindings_fn = mount_bindings_fn
        self._commit_hook = commit_hook
        self._clock = clock
        # Effect emission (E03-T08): the daemon binds its single
        # emitter here; a standalone service uses its own.
        self._effect_emitter = effect_emitter if effect_emitter is not None else EffectEmitter()
        self._sessions: dict[str, _WriteSession] = {}
        self._sessions_lock = threading.Lock()
        # (st_dev, st_ino) of every staging file this process has
        # created and not yet published/discarded. The orphan sweep
        # may hard-delete ONLY identities in this registry: a user
        # file that merely matches the staging name pattern is not
        # proven internal and must never be removed by cleanup
        # (trash-only semantics, ADR-0013 §11).
        self._staging_identities: set[tuple[int, int]] = set()
        self._checkout_cache: dict[Path, bool] = {}
        self._checkout_cache_lock = threading.Lock()
        self._builtin_excluded = self._compute_builtin_exclusions()
        self._handlers: dict[
            str,
            Callable[..., dict[str, object]],
        ] = {
            CAPABILITY_FS_STAT: self._stat,
            CAPABILITY_FS_LIST: self._list,
            CAPABILITY_FS_READ: self._read,
            CAPABILITY_FS_WRITE: self._write,
            CAPABILITY_FS_PATCH: self._patch,
            CAPABILITY_FS_MOVE: self._move,
            CAPABILITY_FS_DELETE: self._delete,
            CAPABILITY_FS_SEARCH: self._search,
        }

    def bind_effect_emitter(self, emitter: EffectEmitter) -> None:
        """Share the daemon's single emitter (E03-T08): one
        ``(boot_id, seq)`` sequence across both services."""
        self._effect_emitter = emitter

    @classmethod
    def default(
        cls,
        *,
        home: Path | None = None,
        socket_dir: Path | None = None,
        effect_emitter: EffectEmitter | None = None,
    ) -> HostFsService:
        """Service with only the built-in workspace root (no config read)."""
        return cls(
            default_registry(home=home, socket_dir=socket_dir),
            effect_emitter=effect_emitter,
        )

    @property
    def registry(self) -> RootsRegistry:
        return self._registry

    @property
    def effect_emitter(self) -> EffectEmitter:
        """The emitter this service stamps mutation effects with."""
        return self._effect_emitter

    def roots_description(self) -> list[dict[str, object]]:
        return self._registry.describe()

    def handle(
        self,
        request: BridgeRequest,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        handler = self._handlers.get(request.capability)
        if handler is None:
            raise UnknownCapabilityError(request.capability, request_id=request.request_id)
        try:
            # Envelope attribution (E03-T08): the mutation handlers
            # stamp it into the effect block; read-only handlers
            # ignore it. It is never used for authorization. The
            # request itself carries the envelope; the kwargs are
            # an override for callers that build requests without
            # attribution.
            return handler(
                request.params,
                request.request_id,
                token,
                principal_id=principal_id if principal_id is not None else request.principal_id,
                run_id=run_id if run_id is not None else request.run_id,
            )
        except FsError as exc:
            if exc.request_id is None:
                exc.request_id = request.request_id
            raise
        except OSError as exc:
            raise self._map_os_error(exc, request.request_id) from exc

    # --- built-in write exclusions & checkout detection ---

    def _compute_builtin_exclusions(self) -> tuple[Path, ...]:
        return compute_builtin_exclusions(self._registry)

    def _is_slavikai_checkout(self, directory: Path) -> bool:
        # Only positive results are cached: a directory that was not a
        # checkout at first check may become one later (clone/restore)
        # and must be write-excluded immediately, without a daemon
        # restart. A cached positive stays excluded (fail-closed).
        with self._checkout_cache_lock:
            if self._checkout_cache.get(directory):
                return True
        result = is_slavikai_checkout(directory)
        if result:
            with self._checkout_cache_lock:
                self._checkout_cache[directory] = True
                while len(self._checkout_cache) > MAX_CHECKOUT_CACHE_ENTRIES:
                    self._checkout_cache.pop(next(iter(self._checkout_cache)))
        return result

    def _check_write_excluded(self, target: _Target) -> None:
        lexical = target.lexical
        for prefix in (*self._registry.write_excluded, *self._builtin_excluded):
            if lexical == prefix or lexical.is_relative_to(prefix):
                raise FsError("write_excluded", f"path is write-excluded: {target.display}")
        # Structural checkout detection: any directory on the path
        # from the filesystem root down to the target that looks like
        # a SlavikAI checkout write-excludes its whole subtree, even
        # when the config forgot to list it (owner correction
        # 2026-11-23). Ancestors of the root are checked too: a root
        # configured inside another checkout (e.g.
        # ~/Project/clone/host_bridge) must not become a write path
        # into that clone. Per ADR-0013 §9 checkouts are
        # write-excluded even inside an allowed root, so the root is
        # excluded for mutations here rather than rejected at load
        # time (reads stay allowed).
        candidates = list(reversed(target.root.path.parents))
        current = target.root.path
        candidates.append(current)
        for part in target.parts:
            current = current / part
            candidates.append(current)
        for candidate in candidates:
            if self._is_slavikai_checkout(candidate):
                raise FsError(
                    "write_excluded",
                    f"path is inside a SlavikAI checkout: {target.display}",
                )

    def is_write_excluded(self, root: Root, lexical: Path) -> bool:
        """True when a mutation to ``lexical`` is refused by policy.

        Used by the process service when it builds Landlock grants:
        a path the FS API refuses to write (config ``write_excluded``
        or a SlavikAI checkout) must never be covered by an ``rw``
        grant (ADR-0013 §9). Reads stay allowed, so the path is
        downgraded to a read-only grant, not dropped. A path outside
        the root is never writable through it.
        """
        try:
            parts = lexical.relative_to(root.path).parts
        except ValueError:
            return True
        target = _Target(
            root=root,
            parts=tuple(parts),
            lexical=lexical,
            display="/".join(parts) or ".",
        )
        try:
            self._check_write_excluded(target)
        except FsError:
            return True
        return False

    # --- lexical resolution & classification ---

    def _classify(
        self, lexical: Path, *, mutation: bool, includes_descendants: bool = False
    ) -> str:
        try:
            resolved = self._security.resolve(
                str(lexical),
                mutation=mutation,
                includes_descendants=includes_descendants,
            )
        except (ValueError, RuntimeError) as exc:
            raise FsError("path_outside_root", "path cannot be resolved safely") from exc
        return resolved.protection

    def _require_normal(
        self, lexical: Path, *, mutation: bool, includes_descendants: bool = False
    ) -> None:
        if (
            self._classify(lexical, mutation=mutation, includes_descendants=includes_descendants)
            != "normal"
        ):
            raise FsError("protected_path", "path is protected by host policy")

    def _resolve(
        self,
        root_id_raw: object,
        path_raw: object,
        *,
        mutation: bool,
        allow_root: bool,
    ) -> _Target:
        if not isinstance(root_id_raw, str) or not root_id_raw:
            raise _invalid_params("params.root_id must be a non-empty string")
        root = self._registry.by_id(root_id_raw)
        if root is None:
            raise FsError("unknown_root", f"unknown root: {root_id_raw[:64]!r}")
        if mutation and root.mode != "rw":
            raise FsError("root_read_only", f"root {root.id!r} is read-only")
        if not isinstance(path_raw, str):
            raise _invalid_params("params.path must be a string")
        parts = _parse_rel_path(path_raw, allow_root=allow_root)
        lexical = root.path.joinpath(*parts) if parts else root.path
        if lexical != root.path and not lexical.is_relative_to(root.path):
            raise FsError("path_outside_root", "path escapes the root")
        display = "/".join(parts) if parts else "."
        target = _Target(root=root, parts=parts, lexical=lexical, display=display)
        if mutation:
            self._check_write_excluded(target)
        self._require_normal(lexical, mutation=mutation)
        return target

    # --- fd-relative walking (operation-time enforcement) ---

    def _mount_points(self) -> frozenset[Path]:
        try:
            return frozenset(mount for mount, _ in self._mount_bindings_fn())
        except (OSError, ValueError) as exc:
            raise FsError("io_error", "mount topology unavailable") from exc

    def _open_root(self, root: Root) -> int:
        # Built-in workspace is pre-created before worker confinement
        # restricts (E03-T11); only create it here when it is actually
        # absent, so a confined worker never needs make_dir on the
        # ungranted parents of an existing workspace.
        if root.builtin_workspace and not root.path.is_dir():
            root.path.mkdir(parents=True, exist_ok=True)
        # Ancestors of the root are walked with O_PATH (E03-T11
        # §4.1): opening them O_RDONLY would require read_dir on
        # every ungranted ancestor (the owner's HOME included) under
        # worker confinement. O_PATH pins the component without a
        # content right; O_NOFOLLOW plus the fstat directory check
        # keep the symlink refusal, and the final root is opened
        # O_RDONLY under its grant.
        parts = root.path.parts[1:]
        if not parts:
            return os.open("/", _DIR_OPEN_FLAGS)
        fd = os.open("/", _ANCESTOR_OPEN_FLAGS)
        try:
            for part in parts[:-1]:
                nfd = os.open(part, _ANCESTOR_OPEN_FLAGS, dir_fd=fd)
                try:
                    info = os.fstat(nfd)
                except BaseException:
                    os.close(nfd)
                    raise
                if not stat_mod.S_ISDIR(info.st_mode):
                    os.close(nfd)
                    raise FsError(
                        "path_outside_root",
                        "root ancestor is not a directory",
                    )
                if info.st_uid not in (0, os.geteuid()):
                    # A foreign-owned ancestor can chmod or unlink
                    # the chain below it regardless of mode bits;
                    # only root- or daemon-owned ancestors may pin
                    # a root path.
                    os.close(nfd)
                    raise FsError(
                        "path_outside_root",
                        "root ancestor is foreign-owned",
                    )
                os.close(fd)
                fd = nfd
            root_fd = os.open(parts[-1], _DIR_OPEN_FLAGS, dir_fd=fd)
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
        return root_fd

    def _open_dirs(
        self,
        root: Root,
        parts: Sequence[str],
        *,
        create: bool = False,
        token: CancelToken | None = None,
        created_out: list[str] | None = None,
    ) -> int:
        """Walk directory components below ``root``; return the final dir fd.

        Every component is opened relative to the previously pinned
        directory fd with ``O_NOFOLLOW``: symlink traversal fails with
        ``ELOOP`` and nested mounts are rejected (``st_dev`` change or
        a mount-point component). Containment therefore holds at
        operation time, not only at validation time.

        When ``created_out`` is given, every component this call
        actually created (a ``mkdir`` that succeeded, not one that
        hit an existing entry) is appended as its display path
        relative to the root (``"a"``, ``"a/b"``) — the caller
        needs it to journal the creation (E03-T08, Codex round 2,
        finding 2): a first write chunk inside missing parents
        mutates the tree before the file is published.
        """
        fd = self._open_root(root)
        try:
            root_dev = os.fstat(fd).st_dev
            mount_points = self._mount_points()
            lexical = root.path
            for index, part in enumerate(parts):
                lexical = lexical / part
                if create:
                    if token is not None:
                        # Cancel-before-commit: a deadline that fired
                        # while the root was opening must not leave
                        # freshly created parent directories behind.
                        token.check()
                    try:
                        os.mkdir(part, 0o755, dir_fd=fd)
                    except FileExistsError:
                        pass
                    else:
                        if created_out is not None:
                            created_out.append("/".join(parts[: index + 1]))
                try:
                    nfd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=fd)
                except OSError as exc:
                    # O_DIRECTORY|O_NOFOLLOW on a symlink reports ENOTDIR
                    # (not ELOOP) on Linux; name the actual refusal so a
                    # symlink escape is not masked as "not a directory".
                    if exc.errno == errno.ENOTDIR:
                        try:
                            st = os.stat(part, dir_fd=fd, follow_symlinks=False)
                        except OSError:
                            st = None
                        if st is not None and stat_mod.S_ISLNK(st.st_mode):
                            raise FsError(
                                "path_outside_root",
                                "symlink traversal is forbidden in v1",
                            ) from exc
                    raise
                st = os.fstat(nfd)
                if st.st_dev != root_dev or lexical in mount_points:
                    os.close(nfd)
                    raise FsError("path_outside_root", "nested mount traversal is forbidden in v1")
                os.close(fd)
                fd = nfd
        except BaseException:
            os.close(fd)
            raise
        return fd

    def _missing_parent_suffix(self, root: Root, parts: Sequence[str]) -> int:
        """Index of the first parent component that still needs
        creating (E03-T08, Codex round 3, finding 3).

        Read-only walk with the same open flags as ``_open_dirs``:
        a component that opens as a directory exists; the first
        component that does not open (ENOENT) — or cannot open as
        a directory at all (file, symlink, nested mount) — starts
        the suffix ``_open_dirs`` may still create. Everything
        before it exists, so a projection built from the suffix
        never charges the frame budget for directories that are
        already there. TOCTOU-safe by construction: the projection
        is a worst case, and ``_open_dirs`` only ever creates a
        subset of the suffix (a directory that appears between
        the check and the mkdir is a FileExistsError no-op; one
        that disappears is created). Returns ``len(parts)`` when
        nothing is missing.
        """
        fd = self._open_root(root)
        try:
            for index, part in enumerate(parts):
                try:
                    nfd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=fd)
                except OSError:
                    return index
                os.close(fd)
                fd = nfd
            return len(parts)
        finally:
            os.close(fd)

    def _remove_created_parents(self, root: Root, created: Sequence[str]) -> None:
        """Best-effort removal of directories this call created
        (Codex round 4, finding 3): when the finalized answer
        cannot fit the frame, the call fails with
        effect_build_failed -- which the journal reads as no_effect
        -- so nothing the call created may remain. Deepest first;
        a directory that is no longer empty (a concurrent actor
        used it in the meantime) is left in place."""
        for rel in reversed(created):
            parts = rel.split("/")
            try:
                fd = self._open_root(root)
            except OSError:
                continue
            try:
                ok = True
                for part in parts[:-1]:
                    try:
                        nfd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=fd)
                    except OSError:
                        ok = False
                        break
                    os.close(fd)
                    fd = nfd
                if ok:
                    try:
                        os.rmdir(parts[-1], dir_fd=fd)
                    except OSError:
                        pass
            finally:
                os.close(fd)

    def _rollback_created_parents(self, root: Root, created: Sequence[str]) -> bool:
        """Remove directories this call created and confirm none
        remain (Codex round 5, finding 1): an effect_build_failed
        is read by the journal as no_effect, so it may only be
        raised when the rollback is confirmed. A directory that
        survives (a concurrent actor used it in the meantime) is
        left in place, and the caller must keep the outcome
        unknown instead. Returns True only when no created
        directory still exists."""
        self._remove_created_parents(root, created)
        try:
            fd = self._open_root(root)
        except OSError:
            return False
        try:
            for rel in created:
                try:
                    nfd = os.open(rel, _DIR_OPEN_FLAGS, dir_fd=fd)
                except OSError:
                    continue
                os.close(nfd)
                return False
            return True
        finally:
            os.close(fd)

    def _undo_created_write(
        self,
        dir_fd: int,
        session: _WriteSession,
        root: Root,
        parents_created: Sequence[str],
    ) -> bool:
        """Undo a first write's whole footprint (Codex round 5,
        finding 1): unlink the staging temp (identity-checked --
        a foreign substitute is never touched) and remove the
        parent directories this call created. Returns True only
        when the staging name is gone and no created directory
        remains; the caller may then claim no_effect, and anything
        left behind keeps the outcome unknown instead."""
        self._discard_temp(dir_fd, session.temp_name, (session.temp_dev, session.temp_ino))
        return self._rollback_created_parents(root, parents_created)

    def _check_created_parents_frame(
        self,
        *,
        root: Root,
        parents_projection: dict[str, object] | None,
        parents_created: list[str],
        commit: bool,
        root_id: str,
        path: str,
        size: int,
        bytes_written: int,
        write_id: str,
        request_id: str,
        principal_id: str | None,
        run_id: str | None,
    ) -> dict[str, object] | None:
        """Frame-check the answer this first chunk will actually
        return, with the parents _open_dirs really created (Codex
        round 4, finding 3). Returns the projection covering the
        actual created set for the chunk answer (the caller's one
        when it already covers it, else a fresh one built from the
        actual set); for a commit the chunk projection is unused
        and the caller's value is returned unchanged. Raises
        effect_build_failed -- after removing the created
        directories again, confirmed -- when the real answer
        cannot fit: the journal reads that code as no_effect, so
        nothing the call created may remain. When the rollback
        cannot be confirmed (a concurrent actor used a created
        directory in the meantime), io_error instead: the outcome
        stays unknown (Codex round 8, finding 1)."""
        if not parents_created:
            return parents_projection
        projection: dict[str, object] | None = None
        if commit:
            # The commit answer carries content_sha256 and no
            # write_id; the chunk shape is not a worst case for
            # it. The sha256 placeholder is exactly 64 chars, like
            # any real hexdigest.
            projection = self._effect_emitter.build_projection(
                kind="fs.write",
                principal_id=principal_id,
                run_id=run_id,
                fields={
                    "root_id": root_id,
                    "path": path,
                    "size": size,
                    "bytes_written": bytes_written,
                    "committed": True,
                    "content_sha256": "0" * 64,
                    "parents_created": list(parents_created),
                },
            )
            answer: dict[str, object] = {
                "root_id": root_id,
                "path": path,
                "size": size,
                "bytes_written": bytes_written,
                "committed": True,
                "effect": projection,
            }
        else:
            projection = parents_projection
            if projection is None:
                projection = self._effect_emitter.build_projection(
                    kind="fs.write",
                    principal_id=principal_id,
                    run_id=run_id,
                    fields={
                        "root_id": root_id,
                        "path": path,
                        "size": size,
                        "bytes_written": bytes_written,
                        "committed": False,
                        "parents_created": list(parents_created),
                    },
                )
            answer = {
                "root_id": root_id,
                "path": path,
                "size": size,
                "bytes_written": bytes_written,
                "write_id": write_id,
                "effect": {**projection, "parents_created": list(parents_created)},
            }
        if not self._effect_emitter.frame_fits(answer, request_id):
            # Codex round 8, finding 1: effect_build_failed is
            # read by the journal as no_effect, so it may only be
            # raised when the rollback is confirmed — a concurrent
            # writer may have used a created directory in the
            # meantime (rmdir fails ENOTEMPTY and the directory
            # stays). Anything left behind keeps the outcome
            # unknown instead (the round 5, finding 1 discipline).
            if not self._rollback_created_parents(root, parents_created):
                raise FsError(
                    "io_error",
                    "effect does not fit the response frame budget and "
                    "the created parents could not be removed",
                )
            raise FsError(
                EFFECT_BUILD_FAILED,
                "effect does not fit the response frame budget",
            )
        return projection if not commit else parents_projection

    def _open_parent(
        self, target: _Target, *, create: bool = False, token: CancelToken | None = None
    ) -> tuple[int, str]:
        if not target.parts:
            raise FsError("invalid_path", "path must name an entry below the root")
        fd = self._open_dirs(target.root, target.parts[:-1], create=create, token=token)
        return fd, target.parts[-1]

    @staticmethod
    def _map_os_error(exc: OSError, request_id: str | None = None) -> FsError:
        err = exc.errno
        if err == errno.ENOENT:
            error = FsError("path_not_found", "path does not exist")
        elif err == errno.ENOTDIR:
            error = FsError("not_a_directory", "path component is not a directory")
        elif err == errno.EISDIR:
            error = FsError("is_a_directory", "path is a directory")
        elif err in (errno.EEXIST, errno.ENOTEMPTY):
            error = FsError("already_exists", "target already exists")
        elif err == errno.ELOOP:
            error = FsError("path_outside_root", "symlink traversal is forbidden in v1")
        elif err == errno.EXDEV:
            error = FsError("cross_device_move", "move across filesystems is not supported")
        else:
            error = _io_error(exc)
        error.request_id = request_id
        return error

    def _check_symlink_target(self, target: _Target, link: str) -> None:
        if os.path.isabs(link):
            dest = Path(os.path.normpath(link))
        else:
            dest = Path(os.path.normpath(str(target.lexical.parent / link)))
        if dest != target.root.path and not dest.is_relative_to(target.root.path):
            raise FsError("path_outside_root", "symlink target escapes the root")

    # --- frame budgeting on serialized JSON ---

    @staticmethod
    def _frame_fits(result: dict[str, object], request_id: str) -> bool:
        return len(encode_success(result, request_id)) - 1 <= MAX_FRAME_BYTES

    # --- host.fs.stat ---

    def _stat(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        _check_params(params, frozenset({"root_id", "path"}))
        target = self._resolve(
            params.get("root_id"), params.get("path"), mutation=False, allow_root=True
        )
        if not target.parts:
            fd = self._open_root(target.root)
            try:
                st = os.fstat(fd)
            finally:
                os.close(fd)
            return {
                "root_id": target.root.id,
                "path": target.display,
                "type": "directory",
                "size": st.st_size,
                "modified_at": _iso(st.st_mtime),
            }
        pfd, name = self._open_parent(target)
        try:
            st = os.stat(name, dir_fd=pfd, follow_symlinks=False)
            if stat_mod.S_ISLNK(st.st_mode):
                self._check_symlink_target(target, os.readlink(name, dir_fd=pfd))
        finally:
            os.close(pfd)
        return {
            "root_id": target.root.id,
            "path": target.display,
            "type": _type_name(st.st_mode),
            "size": st.st_size,
            "modified_at": _iso(st.st_mtime),
        }

    # --- host.fs.list ---

    def _list(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        _check_params(params, frozenset({"root_id", "path", "limit", "cursor"}))
        target = self._resolve(
            params.get("root_id"),
            params.get("path", "."),
            mutation=False,
            allow_root=True,
        )
        limit = _int_param(
            params, "limit", default=DEFAULT_LIST_LIMIT, minimum=1, maximum=MAX_LIST_LIMIT
        )
        cursor = _str_param(params, "cursor", required=False)
        fd = self._open_dirs(target.root, target.parts)
        try:
            # Bounded page selection (ADR-0013 §7 bounded
            # operations): scan via a checked scandir with a hard
            # visited cap, retaining only the smallest ``limit + 1``
            # allowed names strictly after the cursor — never the
            # whole directory, however small the requested page.
            # Continuation is "strictly after the cursor name", so
            # the cursor entry itself need not still exist (it may
            # have been deleted or renamed between pages). Denied
            # entries are omitted (no existence oracle) and do not
            # consume page slots.
            selected: list[str] = []
            visited = 0
            largest: str | None = None
            with os.scandir(fd) as it:
                for entry in it:
                    token.check()
                    visited += 1
                    if visited > MAX_LIST_VISITED:
                        raise FsError("io_error", "list exceeded the visited-entry limit")
                    name = entry.name
                    if cursor is not None and name <= cursor:
                        continue
                    if self._classify(target.lexical / name, mutation=False) != "normal":
                        continue
                    # Continuation (``largest``) counts allowed names
                    # only: a denied name after the last allowed entry
                    # must not flip ``truncated`` — that would both
                    # promise an empty next page and leak the denied
                    # entry's existence (no existence oracle).
                    if largest is None or name > largest:
                        largest = name
                    bisect.insort(selected, name)
                    if len(selected) > limit + 1:
                        selected.pop()
            entries: list[dict[str, object]] = []
            for name in selected[:limit]:
                token.check()
                try:
                    st = os.stat(name, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue  # vanished mid-listing
                entries.append(_entry_dict(name, st))
            truncated = len(selected) > limit or (
                len(entries) == limit and largest is not None and largest > str(entries[-1]["name"])
            )
        finally:
            os.close(fd)
        result: dict[str, object] = {
            "root_id": target.root.id,
            "path": target.display,
            "entries": entries,
            "truncated": truncated,
            "next_cursor": None,
        }

        def _sync_cursor() -> None:
            # The cursor resumes after the last kept entry. It is part
            # of the serialized frame, so it must be set BEFORE the
            # size check and recomputed whenever entries are trimmed.
            result["next_cursor"] = entries[-1]["name"] if result["truncated"] and entries else None

        _sync_cursor()
        # Frame budget: drop trailing entries until the serialized
        # frame (including the actual cursor) fits.
        while entries and not self._frame_fits(result, request_id):
            entries.pop()
            result["truncated"] = True
            _sync_cursor()
        return result

    # --- host.fs.read ---

    def _read(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        _check_params(params, frozenset({"root_id", "path", "offset", "length"}))
        target = self._resolve(
            params.get("root_id"), params.get("path"), mutation=False, allow_root=False
        )
        offset = _int_param(params, "offset", default=0, minimum=0, maximum=2**63 - 1)
        length = _int_param(
            params, "length", default=MAX_FS_CHUNK_BYTES, minimum=1, maximum=MAX_FS_CHUNK_BYTES
        )
        if target.lexical in self._mount_points():
            raise FsError("path_outside_root", "nested mount traversal is forbidden in v1")
        pfd, name = self._open_parent(target)
        try:
            # O_NONBLOCK: opening a FIFO without a writer must not
            # block the worker past the deadline; the fstat type
            # check below refuses non-regular files typed.
            fd = os.open(
                name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=pfd
            )
        finally:
            os.close(pfd)
        try:
            st = os.fstat(fd)
            if stat_mod.S_ISDIR(st.st_mode):
                raise FsError("is_a_directory", f"path is a directory: {target.display}")
            if not stat_mod.S_ISREG(st.st_mode):
                raise FsError("not_a_file", f"path is not a regular file: {target.display}")
            size = st.st_size
            if offset > size:
                raise FsError("offset_out_of_range", "offset is beyond end of file")
            raw = os.pread(fd, length, offset) if offset < size else b""
        finally:
            os.close(fd)
        if b"\x00" in raw:
            raise FsError("binary_file", "binary file cannot be returned as text")
        text, consumed = self._decode_chunk(raw, at_eof=offset + len(raw) >= size)
        if raw and consumed == 0:
            # Data exists but no full character fits in `length` bytes:
            # returning zero bytes would loop the client forever.
            raise _invalid_params("length is too small for the next character")
        result: dict[str, object] = {
            "root_id": target.root.id,
            "path": target.display,
            "content": text,
            "offset": offset,
            "bytes_read": consumed,
            "size": size,
            "truncated": offset + consumed < size,
            "encoding": "utf-8",
        }
        # Frame budget on serialized JSON (escaping counts): shrink
        # the content by whole characters until the frame fits. One
        # character always fits, so progress is guaranteed.
        while text and not self._frame_fits(result, request_id):
            text = text[: max(1, len(text) // 2)] if len(text) > 1 else ""
            consumed = len(text.encode("utf-8"))
            result["content"] = text
            result["bytes_read"] = consumed
            result["truncated"] = offset + consumed < size
        return result

    @staticmethod
    def _decode_chunk(raw: bytes, *, at_eof: bool) -> tuple[str, int]:
        """Decode a chunk, holding back a split trailing codepoint.

        Returns (text, bytes_consumed). A chunk that is not valid
        UTF-8 (including an offset inside a multibyte character)
        raises ``invalid_utf8``.
        """
        data = raw
        while data:
            try:
                return data.decode("utf-8"), len(data)
            except UnicodeDecodeError as exc:
                if not at_eof and exc.reason == "unexpected end of data" and exc.end == len(data):
                    data = data[: exc.start]
                    continue
                raise FsError("invalid_utf8", "file chunk is not valid UTF-8") from exc
        return "", 0

    # --- host.fs.write (chunked temp + single commit) ---

    def _sweep_sessions(self) -> None:
        now = self._clock()
        with self._sessions_lock:
            expired = [
                session
                for session in self._sessions.values()
                if now - session.last_touch > WRITE_SESSION_TTL_S
            ]
        for session in expired:
            # Never discard a staging file out from under an
            # in-flight chunk/commit; a busy session stays
            # registered and is retried on the next sweep. The
            # session also stays registered -- its slot and
            # staged-bytes reserve counted -- until the discard
            # completes, so a concurrent admission cannot reuse
            # the quota while the staging bytes still exist.
            if not session.lock.acquire(blocking=False):
                continue
            try:
                if now - session.last_touch > WRITE_SESSION_TTL_S:
                    self._discard_and_release_locked(session)
            finally:
                session.lock.release()

    def _discard_session_temp(self, session: _WriteSession) -> None:
        root = self._registry.by_id(session.root_id)
        if root is None:
            return
        try:
            fd = self._open_dirs(root, session.dir_parts)
            try:
                st = os.stat(session.temp_name, dir_fd=fd, follow_symlinks=False)
                if not stat_mod.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (
                    session.temp_dev,
                    session.temp_ino,
                ):
                    # The staging name no longer denotes this
                    # session's file (it was moved away and a foreign
                    # file substituted): never unlink foreign data.
                    # Drop the identity so the orphan sweep does not
                    # chase the moved staging file either.
                    self._forget_staging(session.temp_dev, session.temp_ino)
                    return
                os.unlink(session.temp_name, dir_fd=fd)
            finally:
                os.close(fd)
        except FileNotFoundError:
            # Staging file already gone; nothing left to discard.
            self._forget_staging(session.temp_dev, session.temp_ino)
            return
        except (FsError, OSError):
            # Best-effort: the identity stays registered so the
            # orphan sweep can retry the unlink later.
            return
        self._forget_staging(session.temp_dev, session.temp_ino)

    def _discard_and_release_locked(self, session: _WriteSession) -> None:
        """Discard staging and free the slot/reserve. Caller holds
        ``session.lock``. The session is unregistered only once the
        staging identity is confirmed gone; if the discard could
        not unlink it, the finished session stays registered (slot
        and reserve counted) for the expiry sweep to retry.
        """
        session.finished = True
        self._discard_session_temp(session)
        with self._sessions_lock:
            if (session.temp_dev, session.temp_ino) not in self._staging_identities:
                if self._sessions.get(session.write_id) is session:
                    del self._sessions[session.write_id]

    def _register_staging(self, dev: int, ino: int) -> None:
        with self._sessions_lock:
            self._staging_identities.add((dev, ino))

    def _forget_staging(self, dev: int, ino: int) -> None:
        with self._sessions_lock:
            self._staging_identities.discard((dev, ino))

    def _sweep_orphan_temps(
        self,
        dir_fd: int,
        now: float,
        root: Root,
        dir_parts: tuple[str, ...],
        token: CancelToken,
    ) -> None:
        """Remove proven-internal staging orphans from one directory.

        A file is unlinked only when ALL of these hold: its name
        matches the internal staging pattern, its (st_dev, st_ino)
        identity is in this daemon's staging registry (this process
        created it), no live write session owns it, it is older
        than the session TTL, and its path is neither write-excluded
        nor protected. A user file that merely matches the staging
        name pattern — including one in a write-excluded path — is
        never hard-deleted here: cleanup must not bypass trash-only
        semantics for anything not proven internal. Staging files
        left by a previous daemon instance are not in the registry
        and are left alone (inert, hidden); proving ownership
        across restarts is not worth deleting unproven user data.

        The walk is bounded and cancellable: with an empty staging
        registry nothing can match, so the directory is not scanned
        at all; otherwise entries are consumed from ``os.scandir``
        one at a time under ``MAX_ORPHAN_SWEEP_ENTRIES`` with a
        token check per entry, so a huge directory neither loads
        every name into memory nor keeps a cancelled worker busy
        after ``request_timeout``. Orphans past the budget are left
        for a later sweep (best-effort cleanup).
        """
        with self._sessions_lock:
            known = set(self._staging_identities)
            live = {(s.temp_dev, s.temp_ino) for s in self._sessions.values()}
        if not known:
            return
        seen = 0
        try:
            with os.scandir(dir_fd) as it:
                for entry in it:
                    token.check()
                    seen += 1
                    if seen > MAX_ORPHAN_SWEEP_ENTRIES:
                        return
                    name = entry.name
                    if not _TEMP_NAME_RE.match(name):
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    identity = (st.st_dev, st.st_ino)
                    if (
                        not stat_mod.S_ISREG(st.st_mode)
                        or identity not in known
                        or identity in live
                        or now - st.st_mtime <= WRITE_SESSION_TTL_S
                    ):
                        continue
                    lexical = root.path.joinpath(*dir_parts, name)
                    probe = _Target(
                        root=root,
                        parts=(*dir_parts, name),
                        lexical=lexical,
                        display="/".join((*dir_parts, name)),
                    )
                    try:
                        self._check_write_excluded(probe)
                        self._require_normal(lexical, mutation=True)
                    except FsError:
                        continue
                    try:
                        os.unlink(name, dir_fd=dir_fd)
                    except OSError:
                        continue
                    self._forget_staging(*identity)
        except OSError:
            return

    def _open_staging(self, dir_fd: int, session: _WriteSession, flags: int) -> int:
        """Open the session's staging file without following symlinks.

        ``O_NOFOLLOW`` refuses a symlink swapped in under the staging
        name (``ELOOP`` → ``path_outside_root``), and the recorded
        ``st_dev``+``st_ino`` identity refuses any other replacement:
        the write can only ever touch the file this session created.
        """
        fd = os.open(
            session.temp_name, flags | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd
        )
        try:
            st = os.fstat(fd)
            if not stat_mod.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (
                session.temp_dev,
                session.temp_ino,
            ):
                raise FsError("path_outside_root", "staging file identity changed")
        except BaseException:
            os.close(fd)
            raise
        return fd

    @staticmethod
    def _verify_staging_name(dir_fd: int, session: _WriteSession) -> None:
        """Verify the staging name still denotes the session's file."""
        st = os.stat(session.temp_name, dir_fd=dir_fd, follow_symlinks=False)
        if not stat_mod.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (
            session.temp_dev,
            session.temp_ino,
        ):
            raise FsError("path_outside_root", "staging file identity changed")

    @staticmethod
    def _verify_temp_name(dir_fd: int, temp_name: str, identity: tuple[int, int]) -> None:
        """Verify a staging name still denotes the file we created."""
        st = os.stat(temp_name, dir_fd=dir_fd, follow_symlinks=False)
        if not stat_mod.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != identity:
            raise FsError("path_outside_root", "staging file identity changed")

    def _discard_temp(self, dir_fd: int, temp_name: str, identity: tuple[int, int]) -> None:
        """Unlink a staging file only while it is still ours.

        If the name now denotes a foreign file (the staging file was
        moved away and a user file substituted), leave it untouched
        and drop the identity so the orphan sweep does not chase the
        moved staging file either.
        """
        try:
            st = os.stat(temp_name, dir_fd=dir_fd, follow_symlinks=False)
            if not stat_mod.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != identity:
                self._forget_staging(*identity)
                return
            os.unlink(temp_name, dir_fd=dir_fd)
        except FileNotFoundError:
            self._forget_staging(*identity)
            return
        except OSError:
            # Best-effort: the identity stays registered so the
            # orphan sweep can retry the unlink later.
            return
        self._forget_staging(*identity)

    def _write(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        _check_params(
            params,
            frozenset(
                {
                    "root_id",
                    "path",
                    "mode",
                    "content",
                    "offset",
                    "write_id",
                    "commit",
                    "abort",
                    "create_parents",
                }
            ),
        )
        target = self._resolve(
            params.get("root_id"), params.get("path"), mutation=True, allow_root=False
        )
        mode = params.get("mode", "create")
        if mode not in ("create", "overwrite"):
            raise _invalid_params("params.mode must be 'create' or 'overwrite'")
        content = params.get("content", "")
        if not isinstance(content, str):
            raise _invalid_params("params.content must be a string")
        data = content.encode("utf-8")
        if len(data) > MAX_FS_CHUNK_BYTES:
            raise FsError("content_too_large", "chunk exceeds the maximum chunk size")
        offset = _int_param(params, "offset", default=0, minimum=0, maximum=MAX_WRITE_BYTES)
        commit = _bool_param(params, "commit", default=False)
        abort = _bool_param(params, "abort", default=False)
        create_parents = _bool_param(params, "create_parents", default=True)
        write_id = _str_param(params, "write_id", required=False)
        if abort and commit:
            raise _invalid_params("params.abort and params.commit are mutually exclusive")
        self._sweep_sessions()

        if abort:
            if write_id is None:
                raise _invalid_params("params.write_id is required to abort")
            with self._sessions_lock:
                session = self._sessions.get(write_id)
            if session is None:
                raise _invalid_params("unknown write_id")
            # Serialize with any in-flight chunk/commit on this
            # session: the staging file is discarded only once no
            # other request can still write or publish it. The
            # session stays registered -- its slot and staged-bytes
            # reserve counted -- until the discard completes, so a
            # concurrent admission cannot reuse the quota while
            # the staging bytes still exist.
            with session.lock:
                if session.finished:
                    raise _invalid_params("write_id already finished")
                self._discard_and_release_locked(session)
            return {
                "root_id": target.root.id,
                "path": target.display,
                "size": 0,
                "bytes_written": 0,
                "aborted": True,
            }

        # The first chunk of a new session may create parent
        # directories (see below); later chunks never do.
        parents_projection: dict[str, object] | None = None
        parents_created: list[str] = []

        is_new_session = write_id is None
        if write_id is None:
            if offset != 0:
                raise _invalid_params("params.write_id is required when offset > 0")
            write_id = uuid.uuid4().hex
            session = _WriteSession(
                write_id=write_id,
                root_id=target.root.id,
                dir_parts=target.parts[:-1],
                target_name=target.parts[-1],
                temp_name=_staging_name(),
                mode=str(mode),
                # Reserve the first chunk's bytes at admission:
                # an aggregate-cap refusal here happens before
                # any parent/staging mutation and cannot strand
                # a session the client never learns the id of.
                reserved=len(data),
                last_touch=self._clock(),
            )
            with self._sessions_lock:
                if len(self._sessions) >= MAX_WRITE_SESSIONS:
                    raise FsError(
                        "write_capacity_exceeded",
                        "too many concurrent write sessions",
                    )
                staged = sum(s.reserved for s in self._sessions.values())
                if staged + len(data) > MAX_STAGED_WRITE_BYTES:
                    raise FsError(
                        "write_capacity_exceeded",
                        "aggregate staged write bytes exceed the limit",
                    )
                self._sessions[write_id] = session
            try:
                # E03-T08 (Codex round 2, finding 2): a first chunk
                # inside missing parents CREATES those directories
                # before the file is published — the chunk answer
                # must not claim no_effect. Frame-budget the
                # parents effect BEFORE _open_dirs creates anything
                # (condition 5): the projection lists every
                # creatable dir at worst case, so a check that
                # passes guarantees the finalized effect fits too.
                # The projection is finalized only with the
                # successful chunk answer below: a failed chunk
                # consumes no sequence number and leaves no hole
                # in the daemon sequence.
                if create_parents and session.dir_parts:
                    # E03-T08 (Codex round 3, finding 3): only the
                    # parents that still need creating go into the
                    # projection. The old code listed every prefix
                    # -- quadratic in depth -- so a write under an
                    # existing 120-deep path was rejected as
                    # effect_build_failed although nothing would be
                    # created and the real answer fits the frame.
                    # The read-only pre-check walks the same opens
                    # as _open_dirs. It is NOT an upper bound on
                    # what _open_dirs creates, though (Codex round
                    # 4, finding 3): a parent that existed at check
                    # time may be renamed away before the mkdir, so
                    # the actual created set is re-checked after
                    # _open_dirs below.
                    missing_from = self._missing_parent_suffix(target.root, session.dir_parts)
                    if missing_from < len(session.dir_parts):
                        suffix = [
                            "/".join(session.dir_parts[: index + 1])
                            for index in range(missing_from, len(session.dir_parts))
                        ]
                        if commit:
                            # E03-T08 (Codex round 4, finding 2):
                            # the commit answer carries
                            # content_sha256 and no write_id, so the
                            # chunk shape is NOT a worst case for
                            # it -- budget the commit shape here,
                            # before _open_dirs creates anything.
                            # The sha256 placeholder is exactly 64
                            # chars, like any real hexdigest, so a
                            # check that passes guarantees the real
                            # commit answer fits too.
                            commit_projection = self._effect_emitter.build_projection(
                                kind="fs.write",
                                principal_id=principal_id,
                                run_id=run_id,
                                fields={
                                    "root_id": target.root.id,
                                    "path": target.display,
                                    "size": len(data),
                                    "bytes_written": len(data),
                                    "committed": True,
                                    "content_sha256": "0" * 64,
                                    "parents_created": suffix,
                                },
                            )
                            projected_commit: dict[str, object] = {
                                "root_id": target.root.id,
                                "path": target.display,
                                "size": len(data),
                                "bytes_written": len(data),
                                "committed": True,
                                "effect": commit_projection,
                            }
                            if not self._effect_emitter.frame_fits(projected_commit, request_id):
                                raise FsError(
                                    EFFECT_BUILD_FAILED,
                                    "effect does not fit the response frame budget",
                                )
                        else:
                            parents_projection = self._effect_emitter.build_projection(
                                kind="fs.write",
                                principal_id=principal_id,
                                run_id=run_id,
                                fields={
                                    "root_id": target.root.id,
                                    "path": target.display,
                                    "size": len(data),
                                    "bytes_written": len(data),
                                    "committed": False,
                                    "parents_created": suffix,
                                },
                            )
                            projected_chunk: dict[str, object] = {
                                "root_id": target.root.id,
                                "path": target.display,
                                "size": len(data),
                                "bytes_written": len(data),
                                "write_id": write_id,
                                "effect": parents_projection,
                            }
                            if not self._effect_emitter.frame_fits(projected_chunk, request_id):
                                raise FsError(
                                    EFFECT_BUILD_FAILED,
                                    "effect does not fit the response frame budget",
                                )
                fd = self._open_dirs(
                    target.root,
                    session.dir_parts,
                    create=create_parents,
                    token=token,
                    created_out=parents_created,
                )
                try:
                    if parents_created:
                        # E03-T08 (Codex round 4, finding 3): the
                        # pre-check is not an upper bound on created
                        # parents -- account for the ACTUAL created
                        # set and frame-check the real answer now,
                        # before the staging file exists, so a
                        # failure can still roll the mutation back
                        # (the directories are removed again,
                        # confirmed, and effect_build_failed, which
                        # the journal reads as no_effect, stays
                        # true; an unconfirmed rollback is io_error
                        # instead — Codex round 8, finding 1).
                        parents_projection = self._check_created_parents_frame(
                            root=target.root,
                            parents_projection=parents_projection,
                            parents_created=parents_created,
                            commit=commit,
                            root_id=target.root.id,
                            path=target.display,
                            size=len(data),
                            bytes_written=len(data),
                            write_id=write_id,
                            request_id=request_id,
                            principal_id=principal_id,
                            run_id=run_id,
                        )
                    self._sweep_orphan_temps(fd, time.time(), target.root, session.dir_parts, token)
                    # Cancel-before-commit: never create the staging
                    # file for a request whose deadline already fired.
                    token.check()
                    tfd = os.open(
                        session.temp_name,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
                        0o600,
                        dir_fd=fd,
                    )
                    try:
                        tst = os.fstat(tfd)
                        session.temp_dev = tst.st_dev
                        session.temp_ino = tst.st_ino
                        self._register_staging(tst.st_dev, tst.st_ino)
                    except BaseException:
                        # fstat failed before the identity was
                        # recorded; the name was created O_EXCL by
                        # this call, so a best-effort unlink by name
                        # cannot remove a pre-existing user file.
                        try:
                            os.unlink(session.temp_name, dir_fd=fd)
                        except OSError:
                            pass
                        raise
                    finally:
                        os.close(tfd)
                finally:
                    os.close(fd)
            except BaseException:
                with self._sessions_lock:
                    self._sessions.pop(write_id, None)
                raise
        else:
            with self._sessions_lock:
                session = self._sessions.get(write_id)
            if session is None:
                raise _invalid_params("unknown write_id")
            if (
                session.root_id != target.root.id
                or session.dir_parts != target.parts[:-1]
                or session.target_name != target.parts[-1]
            ):
                raise _invalid_params("write_id does not match root_id/path")

        try:
            # Serialize chunk/commit on this session: a delayed
            # pwrite must never land after commit published the
            # inode, and two commits must not race the same staging
            # file. State is re-checked under the lock: an abort or
            # expiry that won the race makes this request fail typed
            # instead of touching a discarded staging file.
            with session.lock:
                if session.finished:
                    raise _invalid_params("unknown write_id")
                fd = self._open_dirs(target.root, session.dir_parts)
                try:
                    if data:
                        if offset > session.size:
                            raise _invalid_params("offset leaves a gap in the write session")
                        if offset + len(data) > MAX_WRITE_BYTES:
                            raise FsError("content_too_large", "write session exceeds size limit")
                        new_reserved = max(session.reserved, offset + len(data))
                        if new_reserved > session.reserved:
                            with self._sessions_lock:
                                staged = sum(s.reserved for s in self._sessions.values())
                                if (
                                    staged + (new_reserved - session.reserved)
                                    > MAX_STAGED_WRITE_BYTES
                                ):
                                    raise FsError(
                                        "write_capacity_exceeded",
                                        "aggregate staged write bytes exceed the limit",
                                    )
                                session.reserved = new_reserved
                        tfd = self._open_staging(fd, session, os.O_WRONLY)
                        try:
                            _pwrite_all(tfd, data, offset)
                        except OSError:
                            # The chunk may be partially on disk while the
                            # client only sees io_error. Poison the range
                            # so a later commit cannot publish bytes from
                            # a chunk that never succeeded; the session
                            # recovers only when a successful chunk write
                            # fully covers the poisoned range.
                            if session.dirty_start is None:
                                session.dirty_start = offset
                                session.dirty_end = offset + len(data)
                            else:
                                session.dirty_start = min(session.dirty_start, offset)
                                session.dirty_end = max(session.dirty_end, offset + len(data))
                            session.last_touch = self._clock()
                            raise
                        finally:
                            os.close(tfd)
                        session.size = max(session.size, offset + len(data))
                        session.last_touch = self._clock()
                        if (
                            session.dirty_start is not None
                            and offset <= session.dirty_start
                            and offset + len(data) >= session.dirty_end
                        ):
                            session.dirty_start = None
                            session.dirty_end = 0
                    elif offset > session.size:
                        raise _invalid_params("offset leaves a gap in the write session")
                    if not commit:
                        chunk_result: dict[str, object] = {
                            "root_id": target.root.id,
                            "path": target.display,
                            "size": session.size,
                            "bytes_written": len(data),
                            "write_id": write_id,
                        }
                        if parents_projection is not None and parents_created:
                            # This first chunk created parent directories:
                            # attach the pre-checked effect, finalized with
                            # the dirs this call actually created, so the
                            # journal records the mutation instead of a
                            # false no_effect (Codex round 2, finding 2).
                            # A later chunk in this session creates nothing
                            # and carries no effect.
                            chunk_result["effect"] = self._effect_emitter.finalize(
                                parents_projection,
                                fields={"parents_created": list(parents_created)},
                            )
                        return chunk_result
                    if session.dirty_start is not None:
                        # A previous chunk failed partway and was never
                        # fully rewritten: the staging file holds bytes
                        # from a chunk the client saw fail. Refuse to
                        # publish them; the client must rewrite the
                        # failed range in full or abort the session.
                        raise FsError(
                            "write_incomplete",
                            "a previous chunk failed partway; "
                            "rewrite it in full or abort the write session",
                        )
                    # Commit: fsync the temp, then the cancellation gate, then
                    # exactly one publish syscall. After the gate passes, a
                    # lost response means outcome-unknown (documented); the
                    # publish itself is atomic either way.
                    tfd = self._open_staging(fd, session, os.O_RDONLY)
                    try:
                        os.fsync(tfd)
                        # E03-T08: the effect hash covers exactly the bytes
                        # the publish will expose; read them now, from the
                        # identity-verified staging fd, before the publish.
                        # A hashing failure is an effect_build_failed
                        # (T-8.1): the file stays unpublished.
                        try:
                            content_sha256 = _sha256_file_fd(tfd, session.size)
                        except OSError as exc:
                            # The parents this call created are already
                            # on disk, and the staging temp sits inside
                            # them: effect_build_failed is read by the
                            # journal as no_effect, so it may only be
                            # raised when the call's whole footprint is
                            # confirmed gone. Anything left behind keeps
                            # the outcome unknown instead (Codex round
                            # 5, finding 1).
                            if parents_created and not self._undo_created_write(
                                fd, session, target.root, parents_created
                            ):
                                raise FsError(
                                    "io_error",
                                    "cannot hash the staged content and "
                                    "the created parents could not be "
                                    f"removed: {exc}",
                                ) from exc
                            raise FsError(
                                EFFECT_BUILD_FAILED,
                                f"cannot hash the staged content: {exc}",
                            ) from exc
                    finally:
                        os.close(tfd)
                    # E03-T08 (owner condition 5): serialize the result +
                    # effect and check the frame budget BEFORE any publish
                    # syscall. An overflow fails here with
                    # effect_build_failed, before the mutation — never as
                    # a new post-commit failure. The projection consumes
                    # no sequence number: a failed commit leaves no hole
                    # in the daemon sequence.
                    commit_fields: dict[str, object] = {
                        "root_id": target.root.id,
                        "path": target.display,
                        "size": session.size,
                        "bytes_written": len(data),
                        "committed": True,
                        "content_sha256": content_sha256,
                    }
                    if parents_created:
                        # The first chunk of this session created parent
                        # directories (Codex round 3, finding 3): the
                        # commit effect must record them, or the journal
                        # understates what the call changed (the file is
                        # recorded, the directories are not). The list
                        # is the actual created set, already bounded by
                        # the pre-checked chunk projection above, so the
                        # frame check below re-budgets it, not a new
                        # worst case.
                        commit_fields["parents_created"] = list(parents_created)
                    projection = self._effect_emitter.build_projection(
                        kind="fs.write",
                        principal_id=principal_id,
                        run_id=run_id,
                        fields=commit_fields,
                    )
                    committed_result: dict[str, object] = {
                        "root_id": target.root.id,
                        "path": target.display,
                        "size": session.size,
                        "bytes_written": len(data),
                        "committed": True,
                        "effect": projection,
                    }
                    if not self._effect_emitter.frame_fits(committed_result, request_id):
                        raise FsError(
                            EFFECT_BUILD_FAILED,
                            "effect does not fit the response frame budget",
                        )
                    if self._commit_hook is not None:
                        self._commit_hook()
                    # The publish syscalls address the staging file by name;
                    # re-verify its identity immediately before publishing so
                    # a swapped-in symlink/file is never published.
                    self._verify_staging_name(fd, session)
                    # Cancellation gate AFTER the identity verification: the
                    # stat inside it can block past the deadline, and a
                    # request_timeout already returned to the client must
                    # exclude the publish (cancel-before-commit).
                    token.check()
                    if session.mode == "create":
                        # linkat fails with EEXIST if the target appeared:
                        # absence is verified atomically, no exists()+replace race.
                        try:
                            os.link(
                                session.temp_name,
                                session.target_name,
                                src_dir_fd=fd,
                                dst_dir_fd=fd,
                            )
                        except FileExistsError as exc:
                            # E03-T08 (Codex round 9, finding 2): the
                            # target appeared after this call created
                            # its parents, so already_exists alone does
                            # not prove no_effect -- the created
                            # directories are still on disk. Roll the
                            # call's whole footprint back (staging temp
                            # + parents, round 5 discipline); a confirmed
                            # rollback keeps already_exists, anything
                            # left behind is io_error/unknown. A lost
                            # race to the same target normally ends
                            # unknown: the competitor's file inside the
                            # parents makes the deepest rmdir fail.
                            if parents_created and not self._undo_created_write(
                                fd, session, target.root, parents_created
                            ):
                                raise FsError(
                                    "io_error",
                                    "target already exists and the created "
                                    "parents could not be removed",
                                ) from exc
                            raise FsError(
                                "already_exists", f"target already exists: {target.display}"
                            ) from exc
                    else:
                        os.rename(
                            session.temp_name, session.target_name, src_dir_fd=fd, dst_dir_fd=fd
                        )
                    # The publish syscall has succeeded: finish the session
                    # irreversibly BEFORE any staging-name cleanup. After a
                    # link publish the staging name is a hardlink of the
                    # target, so a session kept alive by a failed cleanup
                    # unlink would let later chunks mutate the published
                    # file (atomic-publish contract).
                    session.finished = True
                    with self._sessions_lock:
                        self._sessions.pop(write_id, None)
                    if session.mode == "create":
                        try:
                            os.unlink(session.temp_name, dir_fd=fd)
                        except OSError:
                            # Best-effort: the identity stays registered so
                            # the orphan sweep removes the leftover staging
                            # name later. The session is already finished.
                            pass
                        else:
                            with self._sessions_lock:
                                self._staging_identities.discard(
                                    (session.temp_dev, session.temp_ino)
                                )
                    else:
                        with self._sessions_lock:
                            self._staging_identities.discard((session.temp_dev, session.temp_ino))
                    # The publish succeeded: assign the effect its real
                    # (boot_id, seq) now — the projection above was only a
                    # frame-budget placeholder.
                    committed_result["effect"] = self._effect_emitter.finalize(projection)
                    return committed_result
                finally:
                    os.close(fd)
        except BaseException:
            if is_new_session and not session.finished:
                # The first request failed and its answer carries
                # no write_id: the client can never abort this
                # session, so release its slot/reserve after a
                # confirmed staging discard instead of pinning
                # the quota until the TTL sweep.
                with session.lock:
                    if not session.finished:
                        self._discard_and_release_locked(session)
            raise

    # --- host.fs.patch ---

    def _patch(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        _check_params(params, frozenset({"root_id", "path", "patch", "dry_run"}))
        target = self._resolve(
            params.get("root_id"), params.get("path"), mutation=True, allow_root=False
        )
        patch_text = _str_param(params, "patch")
        assert patch_text is not None
        dry_run = _bool_param(params, "dry_run", default=False)
        violation = validate_patch_contract(patch_text)
        if violation is not None:
            raise FsError("invalid_patch", violation[:512])
        if target.lexical in self._mount_points():
            raise FsError("path_outside_root", "nested mount traversal is forbidden in v1")
        pfd, name = self._open_parent(target)
        try:
            # O_NONBLOCK: a FIFO target must fail typed below, not
            # block the worker in open() past the deadline.
            fd = os.open(
                name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=pfd
            )
            try:
                st = os.fstat(fd)
                if stat_mod.S_ISDIR(st.st_mode):
                    raise FsError("is_a_directory", f"path is a directory: {target.display}")
                if not stat_mod.S_ISREG(st.st_mode):
                    raise FsError("not_a_file", f"path is not a regular file: {target.display}")
                if st.st_size > MAX_PATCH_FILE_BYTES:
                    raise FsError("file_too_large", "file exceeds the patch size limit")
                raw = os.pread(fd, st.st_size, 0)
            finally:
                os.close(fd)
            if b"\x00" in raw:
                raise FsError("binary_file", "binary file cannot be patched as text")
            try:
                current = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise FsError("invalid_utf8", "file is not valid UTF-8") from exc
            try:
                updated = apply_unified_patch(current, patch_text)
            except (ValueError, IndexError) as exc:
                raise FsError("patch_mismatch", str(exc)[:512]) from exc
            if dry_run:
                return {
                    "root_id": target.root.id,
                    "path": target.display,
                    "applied": False,
                    "dry_run": True,
                    "size": len(updated.encode("utf-8")),
                }
            # E03-T08: the effect hash covers the bytes the publish
            # will expose; they are in hand here, before any staging
            # file exists. Frame-budget the result + effect BEFORE
            # the publish (owner condition 5): an overflow fails
            # here with effect_build_failed, before the mutation.
            updated_bytes = updated.encode("utf-8")
            try:
                content_sha256 = _sha256_bytes(updated_bytes)
            except Exception as exc:
                # A hashing failure is an effect_build_failed
                # (T-8.1): the file stays unpatched. hashlib on
                # in-hand bytes cannot fail in practice; the seam
                # exists so a fault-injected hash failure is typed.
                raise FsError(
                    EFFECT_BUILD_FAILED,
                    f"cannot hash the patched content: {exc}",
                ) from exc
            projection = self._effect_emitter.build_projection(
                kind="fs.patch",
                principal_id=principal_id,
                run_id=run_id,
                fields={
                    "root_id": target.root.id,
                    "path": target.display,
                    "size": len(updated_bytes),
                    "applied": True,
                    "content_sha256": content_sha256,
                },
            )
            patched_result: dict[str, object] = {
                "root_id": target.root.id,
                "path": target.display,
                "applied": True,
                "dry_run": False,
                "size": len(updated_bytes),
                "effect": projection,
            }
            if not self._effect_emitter.frame_fits(patched_result, request_id):
                raise FsError(
                    EFFECT_BUILD_FAILED,
                    "effect does not fit the response frame budget",
                )
            temp_name = _staging_name()
            # Create the staging file with the original mode already:
            # under worker confinement fchmod is seccomp-banned, so
            # the open mode (subject to umask) is what publish gets.
            tfd = os.open(
                temp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
                stat_mod.S_IMODE(st.st_mode),
                dir_fd=pfd,
            )
            temp_identity: tuple[int, int] | None = None
            try:
                try:
                    tst = os.fstat(tfd)
                    temp_identity = (tst.st_dev, tst.st_ino)
                    self._register_staging(*temp_identity)
                    _write_all(tfd, updated_bytes)
                    # Preserve the original file's permission bits: the
                    # publish replaces the inode, so without this an
                    # executable 0755 file would silently become 0600.
                    # The staging file was created with that mode; this
                    # fchmod only restores bits the umask stripped. Under
                    # worker confinement fchmod is seccomp-banned: if
                    # the created mode already matches, publish proceeds;
                    # if bits were stripped and cannot be restored,
                    # refuse typed instead of silently changing mode.
                    desired_mode = stat_mod.S_IMODE(st.st_mode)
                    # Only fchmod when the umask actually stripped
                    # bits: under confinement the call is seccomp-
                    # denied and would emit a security-audit event
                    # even when the mode already matches.
                    if stat_mod.S_IMODE(os.fstat(tfd).st_mode) != desired_mode:
                        try:
                            os.fchmod(tfd, desired_mode)
                        except PermissionError as exc:
                            raise FsError(
                                "mode_preservation_unavailable",
                                "original file mode cannot be preserved under worker confinement",
                            ) from exc
                    os.fsync(tfd)
                finally:
                    os.close(tfd)
            except BaseException:
                # Preparation failed after the staging file was
                # created: discard it (identity-checked) instead of
                # leaking a .hb-*.tmp that no write session owns and
                # _sweep_sessions will never remove.
                if temp_identity is not None:
                    self._discard_temp(pfd, temp_name, temp_identity)
                else:
                    # fstat failed before the identity was recorded;
                    # the name was created O_EXCL by this call, so a
                    # best-effort unlink by name cannot remove a
                    # pre-existing user file.
                    try:
                        os.unlink(temp_name, dir_fd=pfd)
                    except OSError:
                        pass
                raise
            try:
                if self._commit_hook is not None:
                    self._commit_hook()
                # The rename addresses the staging file by name;
                # re-verify its identity immediately before publishing
                # so a swapped-in foreign file is never published.
                self._verify_temp_name(pfd, temp_name, temp_identity)
                # Cancellation gate AFTER the identity verification:
                # the stat inside it can block past the deadline, and a
                # request_timeout already returned to the client must
                # exclude the publish (cancel-before-commit).
                token.check()
                os.rename(temp_name, name, src_dir_fd=pfd, dst_dir_fd=pfd)
            except BaseException:
                self._discard_temp(pfd, temp_name, temp_identity)
                raise
            self._forget_staging(*temp_identity)
        finally:
            os.close(pfd)
        # The publish succeeded: assign the effect its real
        # (boot_id, seq) now — the projection above was only a
        # frame-budget placeholder.
        patched_result["effect"] = self._effect_emitter.finalize(projection)
        return patched_result

    # --- subtree checks for move / recursive delete ---

    def _check_subtree(
        self, target: _Target, token: CancelToken, *, dest: _Target | None = None
    ) -> None:
        """Refuse when any descendant is protected, write-excluded or on
        another mount. Symlink entries are classified by their resolved
        path (conservative) and never descended.

        The walk holds at most one directory fd at a time: each
        directory is opened via ``_open_dirs`` (which re-enforces the
        fd-relative symlink/mount rules for the whole path), scanned,
        and closed before its children are visited, so the fd count
        does not grow with the number of directories in the tree.
        """
        mount_points = self._mount_points()
        seen = 0
        root_dev: int | None = None
        stack: list[tuple[str, ...]] = [target.parts]
        while stack:
            parts = stack.pop()
            fd = self._open_dirs(target.root, parts)
            try:
                if root_dev is None:
                    root_dev = os.fstat(fd).st_dev
                # Stat entries while the directory fd is open (DirEntry
                # stats are fd-relative for fd-based scandir). Check
                # cancellation and the entry cap inside the scan, before
                # stat'ing the next entry, so one huge directory cannot
                # be fully accumulated first (bounded operations).
                with os.scandir(fd) as it:
                    entries: list[tuple[str, os.stat_result]] = []
                    for entry in it:
                        token.check()
                        seen += 1
                        if seen > MAX_SUBTREE_ENTRIES:
                            raise FsError("subtree_too_large", "subtree exceeds the entry limit")
                        entries.append((entry.name, entry.stat(follow_symlinks=False)))
            finally:
                os.close(fd)
            current_lexical = target.root.path.joinpath(*parts) if parts else target.root.path
            for name, st in entries:
                # Same bounded-operations rule as the scan: checking
                # each collected entry classifies it (and, for a
                # move, its future destination path), so cancellation
                # must stop this loop too, not only the scandir.
                token.check()
                lexical = current_lexical / name
                self._require_normal(lexical, mutation=True)
                probe = _Target(
                    root=target.root,
                    parts=lexical.relative_to(target.root.path).parts,
                    lexical=lexical,
                    display=target.display,
                )
                self._check_write_excluded(probe)
                if dest is not None:
                    # A move must not create protected/excluded paths
                    # at the destination either: check every
                    # descendant by its future destination path, not
                    # only by its current source path.
                    rel_parts = probe.parts[len(target.parts) :]
                    future_parts = dest.parts + rel_parts
                    future_lexical = dest.root.path.joinpath(*future_parts)
                    self._require_normal(future_lexical, mutation=True)
                    self._check_write_excluded(
                        _Target(
                            root=dest.root,
                            parts=future_parts,
                            lexical=future_lexical,
                            display=dest.display,
                        )
                    )
                if stat_mod.S_ISDIR(st.st_mode):
                    if st.st_dev != root_dev or lexical in mount_points:
                        raise FsError(
                            "path_outside_root",
                            "subtree crosses a nested mount",
                        )
                    stack.append((*parts, name))

    # --- host.fs.move (single rename) ---

    def _move(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        _check_params(
            params,
            frozenset({"root_id", "path", "dest_root_id", "dest_path", "overwrite"}),
        )
        source = self._resolve(
            params.get("root_id"), params.get("path"), mutation=True, allow_root=False
        )
        dest = self._resolve(
            params.get("dest_root_id", params.get("root_id")),
            params.get("dest_path"),
            mutation=True,
            allow_root=False,
        )
        overwrite = _bool_param(params, "overwrite", default=False)
        if source.root.id == dest.root.id and source.parts == dest.parts:
            raise FsError("invalid_move", "source and destination are the same")
        if (
            source.root.id == dest.root.id
            and len(dest.parts) > len(source.parts)
            and dest.parts[: len(source.parts)] == source.parts
        ):
            raise FsError("invalid_move", "cannot move a directory into its own subtree")
        sfd, sname = self._open_parent(source)
        try:
            sst = os.stat(sname, dir_fd=sfd, follow_symlinks=False)
            if stat_mod.S_ISDIR(sst.st_mode):
                self._check_subtree(source, token, dest=dest)
            # E03-T08 (owner condition 5, Codex round 6, finding 1):
            # frame-budget the result + effect BEFORE creating the
            # destination parents — _open_parent(dest, create=True)
            # is a mutation, so an overflow must fail here with
            # effect_build_failed while the destination tree is
            # still untouched (otherwise the parents stay on disk
            # and the journal reads no_effect for a real mutation).
            # Every value the effect carries is known already:
            # root ids and displays come from _resolve.
            projection = self._effect_emitter.build_projection(
                kind="fs.move",
                principal_id=principal_id,
                run_id=run_id,
                fields={
                    "root_id": source.root.id,
                    "path": source.display,
                    "dest_root_id": dest.root.id,
                    "dest_path": dest.display,
                    "moved": True,
                },
            )
            moved_result: dict[str, object] = {
                "root_id": source.root.id,
                "path": source.display,
                "dest_root_id": dest.root.id,
                "dest_path": dest.display,
                "moved": True,
                "effect": projection,
            }
            if not self._effect_emitter.frame_fits(moved_result, request_id):
                raise FsError(
                    EFFECT_BUILD_FAILED,
                    "effect does not fit the response frame budget",
                )
            dfd, dname = self._open_parent(dest, create=True, token=token)
            try:
                token.check()
                try:
                    if overwrite:
                        os.rename(sname, dname, src_dir_fd=sfd, dst_dir_fd=dfd)
                    else:
                        # Atomic no-replace: a destination created
                        # concurrently (after any stat) is never
                        # destroyed; the syscall itself refuses.
                        _rename_noreplace(sname, sfd, dname, dfd)
                except OSError as exc:
                    if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                        raise FsError(
                            "already_exists",
                            f"destination exists: {dest.display}",
                        ) from exc
                    raise
            finally:
                os.close(dfd)
        finally:
            os.close(sfd)
        # The publish succeeded: assign the effect its real
        # (boot_id, seq) now.
        moved_result["effect"] = self._effect_emitter.finalize(projection)
        return moved_result

    # --- host.fs.delete (trash only) ---

    def _topdir_of(self, path: Path) -> Path | None:
        """Longest mountpoint containing ``path`` (freedesktop topdir)."""
        try:
            bindings = self._mount_bindings_fn()
        except (OSError, ValueError):
            return None
        best: Path | None = None
        for mount, _ in bindings:
            if path.is_relative_to(mount) and (best is None or len(mount.parts) > len(best.parts)):
                best = mount
        return best

    def _trash_dirs(self, source_lexical: Path, source_dev: int) -> tuple[Path, Path]:
        """Return (files_dir, info_dir) for the source's mount.

        Freedesktop trash: home trash when it shares the source's
        device, else the topdir ``.Trash/<uid>`` (only when a sticky
        ``.Trash`` exists) or ``.Trash-<uid>``. No trash on the same
        mount -> ``trash_unavailable`` and the source stays untouched.
        All trash directories are created/kept owner-only (0700) so a
        delete never widens access to owner files (ADR-0013 §7); see
        ``_ensure_private_trash_dir``.
        """
        uid = os.getuid()
        if self._trash_root is not None:
            files_dir = self._trash_root / "files"
            info_dir = self._trash_root / "info"
            _ensure_private_trash_dir(self._trash_root)
            _ensure_private_trash_dir(files_dir)
            _ensure_private_trash_dir(info_dir)
            return files_dir, info_dir
        home_trash = self._registry.home / ".local" / "share" / "Trash"
        # The home trash may not exist yet (fresh home): determine
        # its device from the nearest existing ancestor and create
        # it when that device is the source's, instead of giving up
        # on the first ENOENT.
        home_dev: int | None = None
        for candidate in (home_trash, *home_trash.parents):
            try:
                home_dev = candidate.stat().st_dev
                break
            except OSError:
                continue
        if home_dev == source_dev:
            try:
                files_dir = home_trash / "files"
                info_dir = home_trash / "info"
                _ensure_private_trash_dir(home_trash)
                _ensure_private_trash_dir(files_dir)
                _ensure_private_trash_dir(info_dir)
                return files_dir, info_dir
            except (OSError, FsError):
                pass
        mount_root = self._topdir_of(source_lexical)
        if mount_root is not None:
            shared = mount_root / ".Trash"
            try:
                st = shared.stat(follow_symlinks=False)
                if stat_mod.S_ISDIR(st.st_mode) and st.st_mode & stat_mod.S_ISVTX:
                    files_dir = shared / str(uid) / "files"
                    info_dir = shared / str(uid) / "info"
                    _ensure_private_trash_dir(shared / str(uid))
                    _ensure_private_trash_dir(files_dir)
                    _ensure_private_trash_dir(info_dir)
                    return files_dir, info_dir
            except (OSError, FsError):
                pass
            own = mount_root / f".Trash-{uid}"
            try:
                files_dir = own / "files"
                info_dir = own / "info"
                _ensure_private_trash_dir(own)
                _ensure_private_trash_dir(files_dir)
                _ensure_private_trash_dir(info_dir)
                return files_dir, info_dir
            except (OSError, FsError):
                pass
        raise FsError("trash_unavailable", "no trash available on the source mount")

    def _delete(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        _check_params(params, frozenset({"root_id", "path", "recursive"}))
        target = self._resolve(
            params.get("root_id"), params.get("path"), mutation=True, allow_root=False
        )
        recursive = _bool_param(params, "recursive", default=False)
        pfd, name = self._open_parent(target)
        try:
            st = os.stat(name, dir_fd=pfd, follow_symlinks=False)
            if stat_mod.S_ISDIR(st.st_mode):
                if not recursive:
                    raise FsError(
                        "is_a_directory",
                        f"path is a directory; recursive=true required: {target.display}",
                    )
                self._check_subtree(target, token)
            files_dir, info_dir = self._trash_dirs(target.lexical, st.st_dev)
            token.check()
            # E03-T08 (owner condition 5): the trash name the loop
            # finally picks is unknown here, so the projection uses
            # the longest possible SERIALIZED trash name
            # (_WORST_CASE_TRASH_NAME) -- the frame check then holds
            # for any candidate, and it runs before any .trashinfo
            # is written, so an overflow fails with
            # effect_build_failed before the mutation.
            projection = self._effect_emitter.build_projection(
                kind="fs.delete",
                principal_id=principal_id,
                run_id=run_id,
                fields={
                    "root_id": target.root.id,
                    "path": target.display,
                    "trash_name": _WORST_CASE_TRASH_NAME,
                    "recoverable": True,
                },
            )
            deleted_result: dict[str, object] = {
                "root_id": target.root.id,
                "path": target.display,
                "trash_name": _WORST_CASE_TRASH_NAME,
                "recoverable": True,
                "effect": projection,
            }
            if not self._effect_emitter.frame_fits(deleted_result, request_id):
                raise FsError(
                    EFFECT_BUILD_FAILED,
                    "effect does not fit the response frame budget",
                )
            # Exclusive .trashinfo first; on failure the metadata is
            # removed again and the source stays untouched.
            info_fd = os.open(str(info_dir), _DIR_OPEN_FLAGS)
            try:
                files_fd = os.open(str(files_dir), _DIR_OPEN_FLAGS)
            except BaseException:
                # The protecting finally below starts only once both
                # descriptors exist; without this, a failed second
                # open leaks info_fd on every delete (EMFILE).
                os.close(info_fd)
                raise
            try:
                trash_name: str | None = None
                for attempt in range(10):
                    candidate = _trash_candidate(name, attempt)
                    info_name = f"{candidate}.trashinfo"
                    try:
                        ifd = os.open(
                            info_name,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
                            0o644,
                            dir_fd=info_fd,
                        )
                    except FileExistsError:
                        continue
                    info_identity: tuple[int, int] | None = None
                    try:
                        try:
                            ist = os.fstat(ifd)
                            info_identity = (ist.st_dev, ist.st_ino)
                            body = (
                                "[Trash Info]\n"
                                f"Path={quote(str(target.lexical), safe='/')}\n"
                                f"DeletionDate={datetime.now().astimezone().isoformat(timespec='seconds')}\n"
                            )
                            _write_all(ifd, body.encode("utf-8"))
                        finally:
                            os.close(ifd)
                    except BaseException:
                        # Metadata preparation/write failed: remove
                        # the .trashinfo (identity-checked) instead of
                        # leaving an orphan no cleanup path owns; the
                        # source stays untouched.
                        if info_identity is not None:
                            self._discard_temp(info_fd, info_name, info_identity)
                        else:
                            # fstat failed before the identity was
                            # recorded; the name was created O_EXCL by
                            # this call, so a best-effort unlink by
                            # name cannot remove a pre-existing file.
                            try:
                                os.unlink(info_name, dir_fd=info_fd)
                            except OSError:
                                pass
                        raise
                    assert info_identity is not None
                    try:
                        # Cancel gate immediately before the publish
                        # syscall: if the deadline fired while the
                        # .trashinfo was being written, the source
                        # stays in place and the cleanup below removes
                        # the metadata (cancel-before-commit).
                        token.check()
                        # Atomic no-replace publish: an existing
                        # Trash/files entry (e.g. orphaned without
                        # .trashinfo by another trash client) must
                        # never be destroyed by this delete.
                        _rename_noreplace(name, pfd, candidate, files_fd)
                    except OSError as exc:
                        self._discard_temp(info_fd, info_name, info_identity)
                        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                            continue  # name collision: pick another name
                        raise
                    except BaseException:
                        self._discard_temp(info_fd, info_name, info_identity)
                        raise
                    trash_name = candidate
                    break
                if trash_name is None:
                    raise FsError("already_exists", "no free trash name available")
            finally:
                os.close(info_fd)
                os.close(files_fd)
        finally:
            os.close(pfd)
        # The publish succeeded: assign the effect its real
        # (boot_id, seq) and the real trash name now — the
        # projection above used the longest possible name only for
        # the frame-budget check, and the real name is never longer.
        deleted_result["trash_name"] = trash_name
        deleted_result["effect"] = self._effect_emitter.finalize(
            projection,
            fields={"trash_name": trash_name},
        )
        return deleted_result

    # --- host.fs.search (name-only, v1) ---

    def _search(
        self,
        params: dict[str, object],
        request_id: str,
        token: CancelToken,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, object]:
        _check_params(
            params,
            frozenset({"root_id", "query", "path", "limit", "modified_after"}),
        )
        target = self._resolve(
            params.get("root_id"),
            params.get("path", "."),
            mutation=False,
            allow_root=True,
        )
        query = _str_param(params, "query")
        assert query is not None
        if not query:
            raise _invalid_params("params.query must not be empty")
        limit = _int_param(
            params, "limit", default=DEFAULT_SEARCH_LIMIT, minimum=1, maximum=MAX_SEARCH_LIMIT
        )
        modified_after: datetime | None = None
        raw_after = _str_param(params, "modified_after", required=False)
        if raw_after is not None:
            try:
                modified_after = datetime.fromisoformat(raw_after)
            except ValueError as exc:
                raise _invalid_params("params.modified_after is not ISO-8601") from exc
            if modified_after.tzinfo is None:
                modified_after = modified_after.astimezone()
        needle = query.casefold()
        collected: list[tuple[float, str, os.stat_result]] = []
        visited = 0
        mount_points = self._mount_points()
        root_dev: int | None = None
        # Bounded-fd walk: each directory is opened via _open_dirs
        # (fd-relative symlink/mount rules re-enforced per path),
        # scanned and closed before its children are visited, so the
        # open-fd count does not grow with the tree size. Nested
        # mounts (including same-device bind mounts) are never
        # descended, matching direct list behavior.
        stack: list[tuple[tuple[str, ...], str]] = [(target.parts, "")]
        while stack:
            parts, rel = stack.pop()
            fd = self._open_dirs(target.root, parts)
            try:
                if root_dev is None:
                    root_dev = os.fstat(fd).st_dev
                with os.scandir(fd) as it:
                    scanned: list[tuple[str, os.stat_result | None]] = []
                    for entry in it:
                        # Bound the scan itself, not just the processing
                        # below: check cancellation and the visited cap
                        # before stat'ing the next entry, so a huge
                        # directory cannot exhaust memory or keep a
                        # cancelled worker walking (ADR-0013 §7 bounded
                        # operations).
                        token.check()
                        visited += 1
                        if visited > MAX_SEARCH_VISITED:
                            raise FsError("io_error", "search exceeded the visited-entry limit")
                        try:
                            scanned.append((entry.name, entry.stat(follow_symlinks=False)))
                        except FileNotFoundError:
                            scanned.append((entry.name, None))
            finally:
                os.close(fd)
            for name, st in scanned:
                # The scan above is bounded, but processing the
                # collected entries must be cancellable too: each
                # _classify resolves the path and reads mount
                # topology, so a deadline firing after scandir must
                # not leave the worker classifying the whole
                # directory (ADR-0013 §7 bounded operations).
                token.check()
                rel_path = f"{rel}/{name}" if rel else name
                lexical = target.lexical / rel_path
                if self._classify(lexical, mutation=False) != "normal":
                    continue  # denied entries omitted, dirs not descended
                if st is None:
                    continue  # vanished mid-scan
                if needle in name.casefold():
                    if (
                        modified_after is None
                        or datetime.fromtimestamp(st.st_mtime).astimezone() >= modified_after
                    ):
                        collected.append((st.st_mtime, rel_path, st))
                        if len(collected) > MAX_SEARCH_COLLECTED:
                            raise FsError(
                                "io_error",
                                "search exceeded the collected-result limit",
                            )
                if (
                    stat_mod.S_ISDIR(st.st_mode)
                    and st.st_dev == root_dev
                    and lexical not in mount_points
                ):
                    stack.append(((*parts, name), rel_path))
        collected.sort(key=lambda item: item[0], reverse=True)
        matches = [
            {
                "path": rel_path,
                "type": _type_name(st.st_mode),
                "size": st.st_size,
                "modified_at": _iso(st.st_mtime),
            }
            for _, rel_path, st in collected[:limit]
        ]
        result: dict[str, object] = {
            "root_id": target.root.id,
            "path": target.display,
            "matches": matches,
            "truncated": len(collected) > limit,
        }
        while matches and not self._frame_fits(result, request_id):
            matches.pop()
            result["truncated"] = True
        return result
