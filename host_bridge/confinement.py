"""Worker self-confinement for the split boundary (E03-T11, variant 2).

First slice of ``docs/refinement/e03-t11-daemon-fs-boundary-design.md``
§9.1: the worker (today's daemon minus spawn surfaces) can apply a
narrow Landlock ruleset to itself plus a seccomp ban on new
outbound socket calls (connect/sendto/sendmsg) and path-based
metadata syscalls Landlock does not restrict. Confinement is ON by
default since the §9.3 owner-live check proved the split boundary
(2026-12-19/20); opting out is explicit
(``SLAVIK_HOST_BRIDGE_CONFINEMENT=disabled``) and an invalid value is
a config error. With confinement on, configured process profiles or
a desktop section require the broker (§9.2, also default-on) —
desktop/process spawn is never silently degraded, and unavailable
Landlock refuses startup typed (fail-closed, design §8).

Grant matrix (design §5.1), deliberately narrower than the union a
common boundary would need (§3):

- each configured root: read-only or read/write by its mode;
- the socket directory: read/write (lock, socket, run dirs);
- the home trash directory: read/write (freedesktop delete; this is
  the accepted §8.4 price — a compromised worker can read deleted
  files; per-mount trash outside the home mount is NOT granted, so a
  delete whose source lives on another mount answers
  ``trash_unavailable`` under confinement instead of widening);
- ``/proc/self/mountinfo``, ``/proc/meminfo``, ``/proc/uptime``:
  read-file only (mount topology, diag).

Nothing else: no execute right anywhere, no session sockets (Landlock
ABI 8 cannot restrict pathname AF_UNIX connect — that surface is
closed by the seccomp connect/sendto/sendmsg ban, not by grants), no ``/proc``
write, no cgroup access, no config file, no code tree. Config
``write_excluded`` prefixes are not subtracted from the matrix:
Landlock rules only union, they cannot carve a hole inside a granted
root. Write-exclusions remain a programmatic layer enforced by
``host_bridge.fs`` above this matrix; the matrix bounds what a
compromised worker process can reach with raw syscalls, and a
write-excluded path inside a granted root stays reachable at the OS
layer. That residual is named here, not hidden.

Fail-closed discipline (§4.1/§4.2, §8.3): restrict happens in the
main thread with exactly one live thread (a pre-existing neighbour
thread would stay outside the domain in the same address space, so
its presence refuses startup), before background threads start;
unavailable Landlock or libseccomp, a failed ruleset, or a self-probe
that can still open a forbidden path all refuse startup typed.
Opting out is explicit (``=disabled``); an invalid value is a config
error, never a silent off.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import os
import stat as stat_mod
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from host_bridge.fs import RootsRegistry
from host_bridge.protocol import BridgeConfigError

CONFINEMENT_ENV_VAR: Final[str] = "SLAVIK_HOST_BRIDGE_CONFINEMENT"

# O_PATH is Linux-only; the getattr guard keeps this module importable
# on other platforms (same pattern as fs.py), where confinement itself
# fails closed via landlock_abi() is None.
_O_PATH: Final[int] = getattr(os, "O_PATH", 0)
_CONFINEMENT_ENFORCED: Final[str] = "enforced"
_CONFINEMENT_DISABLED: Final[str] = "disabled"

# Landlock syscalls (x86_64; same constants as spawn_helper, which
# imports no host_bridge module — duplication is deliberate there).
_SYS_landlock_create_ruleset: Final[int] = 444
_SYS_landlock_add_rule: Final[int] = 445
_SYS_landlock_restrict_self: Final[int] = 446
_LANDLOCK_RULE_PATH_BENEATH: Final[int] = 1
_LANDLOCK_CREATE_RULESET_VERSION: Final[int] = 1
_PR_SET_NO_NEW_PRIVS: Final[int] = 38

# Landlock FS access rights by ABI (linux/landlock.h).
_LL_EXECUTE: Final[int] = 1 << 0
_LL_WRITE_FILE: Final[int] = 1 << 1
_LL_READ_FILE: Final[int] = 1 << 2
_LL_READ_DIR: Final[int] = 1 << 3
_LL_REMOVE_DIR: Final[int] = 1 << 4
_LL_REMOVE_FILE: Final[int] = 1 << 5
_LL_MAKE_CHAR: Final[int] = 1 << 6
_LL_MAKE_DIR: Final[int] = 1 << 7
_LL_MAKE_REG: Final[int] = 1 << 8
_LL_MAKE_SOCK: Final[int] = 1 << 9
_LL_MAKE_FIFO: Final[int] = 1 << 10
_LL_MAKE_BLOCK: Final[int] = 1 << 11
_LL_MAKE_SYM: Final[int] = 1 << 12
_LL_REFER: Final[int] = 1 << 13  # ABI 2
_LL_TRUNCATE: Final[int] = 1 << 14  # ABI 3
_LL_IOCTL_DEV: Final[int] = 1 << 15  # ABI 5
_LL_RESOLVE_UNIX: Final[int] = 1 << 16  # ABI 9

# Signal scope (ABI 6+): the worker may only signal processes in its
# own Landlock domain. It spawns nothing under confinement, so this
# only removes a surface.
_LL_SCOPE_SIGNAL: Final[int] = 1 << 1

_ACCESS_BITS: Final[dict[str, int]] = {
    "execute": _LL_EXECUTE,
    "write_file": _LL_WRITE_FILE,
    "read_file": _LL_READ_FILE,
    "read_dir": _LL_READ_DIR,
    "remove_dir": _LL_REMOVE_DIR,
    "remove_file": _LL_REMOVE_FILE,
    "make_char": _LL_MAKE_CHAR,
    "make_dir": _LL_MAKE_DIR,
    "make_reg": _LL_MAKE_REG,
    "make_sock": _LL_MAKE_SOCK,
    "make_fifo": _LL_MAKE_FIFO,
    "make_block": _LL_MAKE_BLOCK,
    "make_sym": _LL_MAKE_SYM,
    "refer": _LL_REFER,
    "truncate": _LL_TRUNCATE,
    "ioctl_dev": _LL_IOCTL_DEV,
    "resolve_unix": _LL_RESOLVE_UNIX,
}
_FILE_ACCESS: Final[frozenset[str]] = frozenset(
    {"execute", "write_file", "read_file", "truncate", "ioctl_dev"}
)

_READ_ONLY: Final[frozenset[str]] = frozenset({"read_file", "read_dir"})
# Worker read/write: no execute. The fs API creates regular files
# and directories, renames/links (refer) and truncates; it never
# creates symlinks or device nodes. The make_* node rights are
# granted anyway because Landlock also requires the matching
# MAKE_* right on the destination directory to *rename* an existing
# symlink/fifo/socket/device inside a grant (Codex review, PR #413)
# — without them host.fs.move/delete of an existing symlink in an
# rw root fails EACCES under confinement. Creation stays bounded:
# a symlink created inside a grant still cannot be followed outside
# it (access is checked on the target), and char/block creation
# additionally requires CAP_MKNOD, which the worker does not hold.
_READ_WRITE: Final[frozenset[str]] = frozenset(
    {
        "read_file",
        "read_dir",
        "write_file",
        "remove_dir",
        "remove_file",
        "make_dir",
        "make_reg",
        "make_char",
        "make_sock",
        "make_fifo",
        "make_block",
        "make_sym",
        "refer",
        "truncate",
    }
)
_PROC_READ: Final[frozenset[str]] = frozenset({"read_file"})


def _proc_grant_paths() -> tuple[Path, ...]:
    # /proc/self is a symlink, so a no-follow grant walk cannot open
    # /proc/self/mountinfo; the pid-specific path names the same
    # inode the worker later reads through /proc/self/mountinfo.
    return (
        Path(f"/proc/{os.getpid()}/mountinfo"),
        Path("/proc/meminfo"),
        Path("/proc/uptime"),
    )


# Seccomp actions (libseccomp).
_SCMP_ACT_ALLOW: Final[int] = 0x7FFF0000
_SCMP_ACT_ERRNO: Final[int] = 0x00050000


# Typed prototypes for the variadic libc entry points. An untyped
# syscall call has no argtypes, so ctypes passes Python ints
# as 32-bit C ints and pointer/size arguments can truncate on 64-bit
# (undefined behaviour; Gemini review on PR #413). Each signature gets
# its own CFUNCTYPE cast of the same symbol so argtypes/restype are
# exact per call site; use_errno keeps ctypes.get_errno() valid.
def _libc_candidates() -> list[ctypes.CDLL]:
    """Libc handles to resolve prototypes from, best first.

    ``CDLL(None)`` resolves symbols from the already-loaded process
    image (no glibc soname hardcoded, musl-friendly); some Python
    builds do not export them dynamically, so ``find_library("c")``
    is the fallback. On non-Linux platforms the Linux-specific
    symbols (prctl/unshare) are absent entirely: prototype
    resolution then yields ``None`` and callers fail closed
    (``landlock_abi() is None``) instead of the module failing to
    import (Gemini review, PR #413).
    """
    candidates: list[ctypes.CDLL] = []
    try:
        candidates.append(ctypes.CDLL(None, use_errno=True))
    except (OSError, TypeError):
        pass
    try:
        name = ctypes.util.find_library("c")
    except (OSError, TypeError):
        name = None
    if name:
        try:
            candidates.append(ctypes.CDLL(name, use_errno=True))
        except (OSError, TypeError):
            pass
    return candidates


def _typed(
    libc: ctypes.CDLL, symbol: str, restype: object, *argtypes: object
) -> Callable[..., int]:
    prototype = ctypes.CFUNCTYPE(restype, *argtypes, use_errno=True)  # type: ignore[arg-type]
    return prototype((symbol, libc))


def _resolve_prototypes() -> tuple[Callable[..., int] | None, ...]:
    for libc in _libc_candidates():
        try:
            return (
                _typed(
                    libc,
                    "syscall",
                    ctypes.c_long,
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_uint32,
                ),
                _typed(
                    libc,
                    "syscall",
                    ctypes.c_long,
                    ctypes.c_long,
                    ctypes.c_int,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                ),
                _typed(
                    libc, "syscall", ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_uint32
                ),
                _typed(
                    libc,
                    "prctl",
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_ulong,
                    ctypes.c_ulong,
                    ctypes.c_ulong,
                    ctypes.c_ulong,
                ),
            )
        except AttributeError:
            continue
    return (None,) * 4


(_sys_landlock_create_ruleset, _sys_landlock_add_rule, _sys_landlock_restrict_self, _prctl) = (
    _resolve_prototypes()
)


class ConfinementError(BridgeConfigError):
    """Worker confinement could not be established (fail-closed).

    A ``BridgeConfigError`` so the daemon entry point refuses startup
    through the same typed path as any other config failure.
    """


@dataclass(frozen=True)
class Grant:
    """One path-beneath grant of the worker matrix."""

    path: Path
    access: frozenset[str]
    kind: str  # "root" | "socket_dir" | "trash" | "proc"


@dataclass(frozen=True)
class ConfinementState:
    """Proof record of an applied confinement (for capabilities)."""

    abi: int
    grants: tuple[Grant, ...]


def parse_confinement_env(env: Mapping[str, str]) -> bool:
    """Parse the confinement flag; invalid values are config errors.

    Unset means ENFORCED: confinement is default-on since the §9.3
    owner-live proof (2026-12-19/20). Opting out is explicit
    (``disabled``); ``enforced`` stays accepted. Anything else
    (``1``, ``true``, a typo) refuses startup instead of silently
    running unconfined or confined by accident.
    """
    raw = env.get(CONFINEMENT_ENV_VAR)
    if raw is None:
        return True
    value = raw.strip()
    if value == _CONFINEMENT_ENFORCED:
        return True
    if value == _CONFINEMENT_DISABLED:
        return False
    raise BridgeConfigError(
        f"{CONFINEMENT_ENV_VAR} must be {_CONFINEMENT_ENFORCED!r} or "
        f"{_CONFINEMENT_DISABLED!r}, got {raw!r}"
    )


def home_trash_dir(home: Path) -> Path:
    return home / ".local" / "share" / "Trash"


def build_grant_matrix(
    registry: RootsRegistry, *, socket_dir: Path | None = None
) -> tuple[Grant, ...]:
    """Build the worker grant matrix from the validated registry.

    Pure: no filesystem access, so the matrix is unit-testable and a
    reviewer can assert that nothing beyond §5.1 is granted.
    """
    resolved_socket_dir = socket_dir if socket_dir is not None else registry.socket_dir
    if resolved_socket_dir is None:
        raise ConfinementError("worker confinement requires a socket directory")
    grants: list[Grant] = []
    for root in registry.roots:
        if root.mode == "ro":
            access = _READ_ONLY
        elif root.mode == "rw":
            access = _READ_WRITE
        else:
            raise ConfinementError(f"root {root.id!r} has invalid mode {root.mode!r}")
        grants.append(Grant(path=root.path, access=access, kind="root"))
    grants.append(Grant(path=resolved_socket_dir, access=_READ_WRITE, kind="socket_dir"))
    grants.append(Grant(path=home_trash_dir(registry.home), access=_READ_WRITE, kind="trash"))
    for proc_path in _proc_grant_paths():
        grants.append(Grant(path=proc_path, access=_PROC_READ, kind="proc"))
    # Merge exact-path duplicates by union (e.g. a root that is the
    # trash directory): Landlock unions rules anyway, and one rule
    # per path keeps the matrix auditable.
    merged: dict[Path, Grant] = {}
    for grant in grants:
        existing = merged.get(grant.path)
        if existing is None:
            merged[grant.path] = grant
        else:
            merged[grant.path] = Grant(
                path=grant.path,
                access=existing.access | grant.access,
                kind=existing.kind,
            )
    return tuple(merged.values())


def landlock_abi() -> int | None:
    """Query the Landlock ABI version; ``None`` when unsupported."""
    if _sys_landlock_create_ruleset is None:
        return None
    result = _sys_landlock_create_ruleset(
        _SYS_landlock_create_ruleset, None, 0, _LANDLOCK_CREATE_RULESET_VERSION
    )
    if result < 0:
        return None
    return int(result)


def _handled_access_fs(abi: int) -> int:
    """Every FS right the ABI knows, handled so ungranted means denied.

    Rights not listed in ``handled_access_fs`` are allowed by
    default, so the handled set must be the full ABI set — including
    rights no grant ever carries (execute, node creation, ioctl,
    resolve_unix).
    """
    handled = (
        _LL_EXECUTE
        | _LL_WRITE_FILE
        | _LL_READ_FILE
        | _LL_READ_DIR
        | _LL_REMOVE_DIR
        | _LL_REMOVE_FILE
        | _LL_MAKE_CHAR
        | _LL_MAKE_DIR
        | _LL_MAKE_REG
        | _LL_MAKE_SOCK
        | _LL_MAKE_FIFO
        | _LL_MAKE_BLOCK
        | _LL_MAKE_SYM
    )
    if abi >= 2:
        handled |= _LL_REFER
    if abi >= 3:
        handled |= _LL_TRUNCATE
    if abi >= 5:
        handled |= _LL_IOCTL_DEV
    if abi >= 9:
        handled |= _LL_RESOLVE_UNIX
    return handled


def audit_single_thread() -> None:
    """Refuse restrict while neighbour threads are alive (§4.1).

    Landlock restricts the calling thread and its future children;
    an already-running neighbour thread would stay outside the
    domain in the same address space and the self-probe would prove
    nothing about the whole worker.
    """
    count = threading.active_count()
    if count != 1:
        raise ConfinementError(
            f"worker confinement requires exactly one live thread at restrict "
            f"time, found {count}; background threads must start after restrict"
        )


def _prepare_grant_dirs(registry: RootsRegistry, grants: tuple[Grant, ...]) -> None:
    """Pre-create directories the confined worker cannot create itself.

    Creating the trash tree or the built-in workspace needs
    ``make_dir`` on ungranted parents (``~/.local/share`` and
    friends), which the matrix deliberately does not grant. They are
    created here, before restrict, owner-only where the fs layer
    expects it; per-request creation then finds them present.
    """
    for grant in grants:
        if grant.kind == "trash":
            for path in (grant.path, grant.path / "files", grant.path / "info"):
                try:
                    path.mkdir(mode=0o700, parents=True, exist_ok=True)
                    info = path.lstat()
                except OSError as exc:
                    raise ConfinementError(f"cannot prepare trash directory {path}: {exc}") from exc
                if not stat_mod.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
                    raise ConfinementError(
                        f"trash directory {path} is not a directory owned by the daemon UID"
                    )
                if stat_mod.S_IMODE(info.st_mode) & 0o077:
                    # Tighten via a no-follow descriptor, never the
                    # path: a symlink swapped in after lstat must not
                    # redirect the chmod (same pattern as fs.py).
                    try:
                        fd = os.open(
                            path,
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                        )
                    except OSError as exc:
                        raise ConfinementError(
                            f"cannot open trash directory {path} safely: {exc}"
                        ) from exc
                    try:
                        # Re-verify the opened descriptor itself: the
                        # directory could have been swapped between
                        # lstat and open (same check as fs.py).
                        fst = os.fstat(fd)
                        if not stat_mod.S_ISDIR(fst.st_mode) or fst.st_uid != os.geteuid():
                            raise ConfinementError(
                                f"trash directory {path} is not a directory owned by the daemon UID"
                            )
                        os.fchmod(fd, 0o700)
                    except OSError as exc:
                        raise ConfinementError(
                            f"cannot tighten trash directory {path} permissions: {exc}"
                        ) from exc
                    finally:
                        os.close(fd)
        elif grant.kind == "root":
            root = next((r for r in registry.roots if r.path == grant.path), None)
            if root is not None and root.builtin_workspace:
                try:
                    grant.path.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise ConfinementError(
                        f"cannot prepare built-in workspace {grant.path}: {exc}"
                    ) from exc


class _RulesetAttr(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint32),
    ]


class _PathBeneathAttr(ctypes.Structure):
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


def _open_grant_fd(grant: Grant) -> int:
    """Open a grant path for a Landlock rule without following symlinks.

    Ancestors are walked with ``O_PATH|O_DIRECTORY|O_NOFOLLOW`` (no
    ``read_dir`` right on ungranted ancestors is needed for
    ``O_PATH``) and fstat-checked to be real directories; the final
    component is ``O_PATH|O_NOFOLLOW`` and type-checked against the
    grant kind. A symlinked or replaced grant target refuses
    confinement instead of silently granting the link target or
    running with less access than the matrix claims.
    """
    path = grant.path
    if not path.is_absolute():
        raise ConfinementError(f"grant path is not absolute: {path}")
    parts = path.parts[1:]
    if not parts:
        raise ConfinementError("grant path must not be the filesystem root")
    fd = os.open("/", _O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        for index, part in enumerate(parts):
            last = index == len(parts) - 1
            flags = _O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC
            if not last:
                flags |= os.O_DIRECTORY
            try:
                child = os.open(part, flags, dir_fd=fd)
            except OSError as exc:
                raise ConfinementError(
                    f"cannot open grant path {path} at component {part!r}: {exc}"
                ) from exc
            os.close(fd)
            fd = child
            info = os.fstat(fd)
            if not last and not stat_mod.S_ISDIR(info.st_mode):
                raise ConfinementError(f"grant path {path} ancestor {part!r} is not a directory")
            if not last and info.st_uid not in (0, os.geteuid()):
                # A foreign-owned ancestor can chmod or unlink the
                # chain below it regardless of mode bits; only root-
                # or daemon-owned ancestors may pin a grant path.
                raise ConfinementError(
                    f"grant path {path} ancestor {part!r} is foreign-owned (uid {info.st_uid})"
                )
        info = os.fstat(fd)
        if grant.kind == "proc":
            if not stat_mod.S_ISREG(info.st_mode):
                raise ConfinementError(f"proc grant {path} is not a regular file")
        elif not stat_mod.S_ISDIR(info.st_mode):
            raise ConfinementError(f"grant path {path} is not a directory")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _apply_landlock(grants: tuple[Grant, ...], abi: int) -> None:
    if (
        _sys_landlock_create_ruleset is None
        or _sys_landlock_add_rule is None
        or _sys_landlock_restrict_self is None
        or _prctl is None
    ):
        raise ConfinementError("Landlock libc prototypes unavailable on this platform")
    attr = _RulesetAttr()
    attr.handled_access_fs = _handled_access_fs(abi)
    attr.handled_access_net = 0
    attr.scoped = _LL_SCOPE_SIGNAL if abi >= 6 else 0
    ruleset = _sys_landlock_create_ruleset(
        _SYS_landlock_create_ruleset, ctypes.addressof(attr), ctypes.sizeof(attr), 0
    )
    if ruleset < 0:
        err = ctypes.get_errno()
        raise ConfinementError(f"landlock_create_ruleset failed: {errno.errorcode.get(err, err)}")
    try:
        for grant in grants:
            fd = _open_grant_fd(grant)
            try:
                info = os.fstat(fd)
                access = grant.access
                if not stat_mod.S_ISDIR(info.st_mode):
                    # Directory-only rights on a file make the kernel
                    # refuse the rule with EINVAL.
                    access = access & _FILE_ACCESS
                allowed = 0
                for name in access:
                    allowed |= _ACCESS_BITS[name]
                allowed &= attr.handled_access_fs
                rule = _PathBeneathAttr(allowed_access=allowed, parent_fd=fd)
                if (
                    _sys_landlock_add_rule(
                        _SYS_landlock_add_rule,
                        ruleset,
                        _LANDLOCK_RULE_PATH_BENEATH,
                        ctypes.addressof(rule),
                        0,
                    )
                    != 0
                ):
                    err = ctypes.get_errno()
                    raise ConfinementError(
                        f"landlock_add_rule failed for {grant.path}: "
                        f"{errno.errorcode.get(err, err)}"
                    )
            finally:
                os.close(fd)
        if _prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise ConfinementError(
                f"prctl(PR_SET_NO_NEW_PRIVS) failed: {errno.errorcode.get(err, err)}"
            )
        if _sys_landlock_restrict_self(_SYS_landlock_restrict_self, ruleset, 0) != 0:
            err = ctypes.get_errno()
            raise ConfinementError(
                f"landlock_restrict_self failed: {errno.errorcode.get(err, err)}"
            )
    finally:
        os.close(ruleset)


# Syscalls the confined worker must never make (seccomp, EPERM):
#
# - ``connect``/``sendmsg``/``sendmmsg`` and *addressed* ``sendto``:
#   Landlock ABI 8 cannot restrict pathname AF_UNIX access, so
#   without this ban a confined worker could still reach the
#   owner's session sockets (bus/Wayland/at-spi) — by connect, or
#   by an addressed datagram sendto/sendmsg that never connects
#   (Codex review, PR #413). ``sendto`` itself is only banned with
#   a non-NULL destination address (seccomp arg filter on arg 4):
#   glibc ``send()``/``sendall()`` on the already-accepted bridge
#   connection is the same syscall with a NULL address and must
#   keep working. ``accept`` on the pre-bound listener and
#   ``recv`` are not banned.
# - Metadata families (chmod/chown/setxattr/utimensat and their
#   *at/l*/f* variants): Landlock does not restrict them at all.
#   Path variants would let a compromised worker chmod the config
#   or ACL files outside the grant matrix; fd variants are not
#   safe either, because a read-only grant still yields an fd the
#   owner may fchmod/fsetxattr, so metadata of ro-root files
#   would stay mutable (Codex review, PR #413). The whole family
#   is banned, mirroring spawn_helper. Legitimate fs operations
#   adapt: patch staging is created with the target mode at open
#   time (fchmod only as an unconfined exactness step, typed
#   refusal when the mode cannot be preserved confined), and
#   trash tightening refuses typed when it cannot tighten.
# - ``io_uring_*`` would bypass the seccomp bans above entirely;
#   ``ptrace``/``process_vm_*`` reach other processes directly.
#   The worker legitimately uses none of them.
_DENIED_SYSCALLS: Final[tuple[str, ...]] = (
    "connect",
    "sendmsg",
    "sendmmsg",
    "chmod",
    "fchmod",
    "fchmodat",
    "fchmodat2",
    "chown",
    "fchown",
    "lchown",
    "fchownat",
    "setxattr",
    "fsetxattr",
    "lsetxattr",
    "setxattrat",
    "removexattr",
    "fremovexattr",
    "lremovexattr",
    "removexattrat",
    "utime",
    "utimes",
    "futimesat",
    "utimensat",
    "io_uring_setup",
    "io_uring_enter",
    "io_uring_register",
    "ptrace",
    "process_vm_readv",
    "process_vm_writev",
)
# Every denied name must end up banned: an unresolved name means the
# filter cannot prove the ban, so loading fails closed. Newer names
# an older libseccomp does not know fall back to their raw syscall
# numbers (x86_64 and asm-generic agree for these three); absence
# from libseccomp does not mean absence from the kernel (Codex P1,
# PR #413).
_FALLBACK_SYSCALL_NUMBERS: Final[dict[str, int]] = {
    "fchmodat2": 452,
    "setxattrat": 463,
    "removexattrat": 466,
}
# SCMP_CMP_NE (libseccomp scmp_compare enum).
_SCMP_CMP_NE: Final[int] = 1


class _ScmpArgCmp(ctypes.Structure):
    """struct scmp_arg_cmp (libseccomp) for arg-filtered rules."""

    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


_libseccomp_cache: ctypes.CDLL | None = None
_libseccomp_tried = False


def _load_libseccomp() -> ctypes.CDLL | None:
    """Load libseccomp once: direct soname first, discovery fallback.

    ``find_library`` may shell out to ldconfig/gcc and create temp
    files, so it must never run after Landlock/seccomp restrict
    (Codex review, PR #413): the direct soname is tried first and
    discovery only runs when the soname load fails, which in the
    worker happens before restrict. The result is cached.
    """
    global _libseccomp_cache, _libseccomp_tried
    if _libseccomp_tried:
        return _libseccomp_cache
    _libseccomp_tried = True
    try:
        _libseccomp_cache = ctypes.CDLL("libseccomp.so.2", use_errno=True)
        return _libseccomp_cache
    except OSError:
        pass
    try:
        name = ctypes.util.find_library("seccomp")
    except OSError:
        name = None
    if name:
        try:
            _libseccomp_cache = ctypes.CDLL(name, use_errno=True)
        except OSError:
            _libseccomp_cache = None
    return _libseccomp_cache


def _load_worker_seccomp() -> bool:
    """Load the worker seccomp ban; False when unavailable.

    The filter is inherited by threads created afterwards and
    cannot be removed.
    """
    lib = _load_libseccomp()
    if lib is None:
        return False
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    lib.seccomp_rule_add_array.restype = ctypes.c_int
    lib.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(_ScmpArgCmp),
    ]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(_SCMP_ACT_ALLOW)
    if not ctx:
        return False
    try:
        for name in _DENIED_SYSCALLS:
            number = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0:
                number = _FALLBACK_SYSCALL_NUMBERS.get(name, -1)
            if number < 0:
                return False
            if lib.seccomp_rule_add(ctx, _SCMP_ACT_ERRNO | errno.EPERM, number, 0) != 0:
                return False
        # Addressed sendto only: dest_addr (arg 4) != NULL. A NULL
        # address is glibc send()/sendall() on the accepted bridge
        # connection and stays allowed.
        sendto = lib.seccomp_syscall_resolve_name(b"sendto")
        if sendto < 0:
            return False
        cmp_addr = _ScmpArgCmp(arg=4, op=_SCMP_CMP_NE, datum_a=0, datum_b=0)
        if (
            lib.seccomp_rule_add_array(
                ctx, _SCMP_ACT_ERRNO | errno.EPERM, sendto, 1, ctypes.byref(cmp_addr)
            )
            != 0
        ):
            return False
        return bool(lib.seccomp_load(ctx) == 0)
    finally:
        lib.seccomp_release(ctx)


def _probe_forbidden(registry: RootsRegistry, grants: tuple[Grant, ...]) -> list[Path]:
    """Existing paths outside the matrix the probe must fail to open."""
    candidates: list[Path] = []
    if registry.config_path is not None:
        candidates.append(registry.config_path)
    candidates.append(registry.home / ".ssh")
    candidates.append(registry.home)
    probe: list[Path] = []
    for candidate in candidates:
        if any(candidate == grant.path or candidate.is_relative_to(grant.path) for grant in grants):
            continue
        try:
            info = candidate.lstat()
        except OSError:
            continue
        if stat_mod.S_ISLNK(info.st_mode):
            continue
        probe.append(candidate)
    return probe


def _probe_once(paths: list[Path]) -> str | None:
    """Return a failure description, or None when every open is denied."""
    denied = 0
    for path in paths:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        try:
            if path.is_dir():
                flags |= os.O_DIRECTORY
        except OSError:
            pass
        try:
            fd = os.open(path, flags)
        except PermissionError:
            denied += 1
            continue
        except OSError:
            # ENOENT races and friends prove nothing either way; the
            # probe only counts a clean EACCES as evidence.
            continue
        os.close(fd)
        return f"self-probe could still open forbidden path {path}"
    if denied == 0:
        return "self-probe was inconclusive: no forbidden path was denied"
    return None


def _self_probe(registry: RootsRegistry, grants: tuple[Grant, ...]) -> None:
    """Prove the domain denies forbidden opens, here and in a new thread.

    The spawned thread is created after restrict, so it inherits the
    domain exactly like the reaper and request threads will; a probe
    that only checked the main thread would not prove that.
    """
    paths = _probe_forbidden(registry, grants)
    failure = _probe_once(paths)
    if failure is not None:
        raise ConfinementError(f"worker confinement {failure}")
    results: list[str | None] = []

    def _run() -> None:
        results.append(_probe_once(paths))

    thread = threading.Thread(target=_run, name="confinement-probe", daemon=True)
    thread.start()
    thread.join(timeout=5.0)
    if thread.is_alive() or not results or results[0] is not None:
        detail = results[0] if results else "probe thread did not finish"
        raise ConfinementError(f"worker confinement self-probe in a new thread: {detail}")


def apply_worker_confinement(
    registry: RootsRegistry, *, socket_dir: Path | None = None
) -> ConfinementState:
    """Apply Landlock + connect seccomp to this process, fail-closed.

    Order: thread audit, ABI probe, matrix build, directory
    preparation, seccomp load, Landlock restrict, self-probe. Any
    failure raises ``ConfinementError`` and the caller must refuse
    startup — there is no degraded unconfined fallback. Note the
    process may already be partially restricted when a late step
    fails; that is safe only because startup refusal exits it.
    """
    audit_single_thread()
    abi = landlock_abi()
    if abi is None or abi < 3:
        raise ConfinementError(
            "worker confinement requested but Landlock is unavailable "
            f"(ABI {abi}); refusing to start unconfined"
        )
    grants = build_grant_matrix(registry, socket_dir=socket_dir)
    _prepare_grant_dirs(registry, grants)
    if not _load_worker_seccomp():
        raise ConfinementError(
            "worker confinement requested but the seccomp ban "
            "(connect/sendto/sendmsg/metadata) could not be loaded "
            "(libseccomp unavailable); refusing to start with session "
            "sockets reachable"
        )
    _apply_landlock(grants, abi)
    _self_probe(registry, grants)
    return ConfinementState(abi=abi, grants=grants)


__all__ = [
    "CONFINEMENT_ENV_VAR",
    "ConfinementError",
    "ConfinementState",
    "Grant",
    "apply_worker_confinement",
    "audit_single_thread",
    "build_grant_matrix",
    "home_trash_dir",
    "landlock_abi",
    "parse_confinement_env",
]
