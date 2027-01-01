"""Browser session lifecycle, separated from the browser tool.

``DesktopBrowserTool`` is a thin adapter: it validates the request, honours
cancellation and delegates every browser operation to a ``BrowserService``.
The service owns the durable part — which backend instance serves which
profile, when it is created and when it is torn down. The generic browser
actions themselves stay in ``PlaywrightBrowserBackend`` untouched
(action implementation reuse, E02-T01 delete-vs-wrap decision).

A profile is identity plus ownership only. Persistence (dedicated
``user_data_dir`` / persistent context, E02-T02) and the active-writer
lease (E02-T03) live here; login handoff is a later E02 ticket and
deliberately has no surface here.

Persistence (E02-T02): every profile owns one dedicated directory under
``DEFAULT_BROWSER_PROFILE_ROOT`` (``~/.local/state/slavikai/browser-profiles``,
the same XDG state home the repo already uses for durable agent state —
``shared/sandbox.py``: ``CHATGPT_PLAN_STORAGE``). The directory is derived
from profile identity only; identity values are encoded into single safe
path components (plain ids stay readable, production principals such as
``email:owner@example.com`` become ``email%3Aowner%40example.com``), so no
caller can point the browser at an arbitrary directory, the owner's main
Chrome profile can never be selected and no password database is ever
copied — see :func:`validate_browser_profile_dir`. Below the root every
path component must be a real directory, never a symlink: an alias (one
profile or owner directory symlinked to another) would let two identities
drive one ``user_data_dir`` under two different leases, so it is refused.

Capacity: live sessions are bounded process-wide
(``MAX_LIVE_BROWSER_SESSIONS``). Agents are scoped per
principal/session and each owns its own ``BrowserService``, so a
per-instance cap would not bound the process: with 200 sessions per
principal, every chat that opened the browser could hold its own
Chromium indefinitely. Admission is a slot reservation taken before
the lease and backend creation, so concurrent creators of distinct
profiles cannot race past the cap; a refused creation is the typed
``BrowserSessionCapacityError`` and no lease or backend is started.
Live sessions are never evicted to admit a new one, closing a
session frees its slot, the close operation itself is never refused
(a temporary close session takes an unchecked slot), and a stranded
lease from an unconfirmed close keeps its slot -- that Chromium may
still be alive, so the slot is not recycled on an unproven close.

Lease (E02-T03): lease files live in their own root,
``<profile-root>.leases`` next to the profile root
(``~/.local/state/slavikai/browser-profiles.leases`` by default), as
``<lease-root>/<owner_id>/<profile_id>.lease``. Profile directories and
lease files never share a namespace, so no profile id can collide with a
lease file, and existing profile paths are unchanged.
"""

from __future__ import annotations

import os
import stat
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, urlsplit

from core.browser_lease import (
    BrowserProfileBusyError,
    BrowserProfileLease,
    BrowserProfileLeaseError,
    acquire_profile_lease,
)
from shared.models import ToolRequest, ToolResult
from shared.sandbox import BROWSER_PROFILE_STORAGE

DEFAULT_PROFILE_ID = "default"
DEFAULT_OWNER_ID = "local"

DEFAULT_BROWSER_PROFILE_ROOT = BROWSER_PROFILE_STORAGE

_LEASE_ROOT_SUFFIX = ".leases"
_LEASE_FILE_SUFFIX = ".lease"


class BrowserAutomationBackend(Protocol):
    def handle(self, request: ToolRequest) -> ToolResult: ...

    def close(self) -> None: ...


def browser_origin_of_url(url: str | None) -> str | None:
    """Точный origin URL: scheme + hostname + port, без wildcard.

    Default-порты (80/http, 443/https) нормализуются прочь — так их
    пишет ``page.url``. Не-http(s) URL (about:blank, data:) и мусор
    дают None: origin неизвестен, editing-грант не совпадает (ask).
    """
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").lower()
    if scheme not in {"http", "https"} or not hostname:
        return None
    # IPv6: parts.hostname отдаёт адрес без квадратных скобок. Без них
    # http://[2001:db8::1]:8080 и http://[2001:db8::1:8080] нормализуются
    # в один origin — грант протекал бы между разными сайтами.
    host = f"[{hostname}]" if ":" in hostname else hostname
    if port is None or (scheme, port) in {("http", 80), ("https", 443)}:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


@dataclass(frozen=True)
class BrowserProfile:
    """Identity and ownership of one browser session.

    ``profile_id`` names the session within one owner; ``owner_id`` is the
    principal the session belongs to (the agent ``user_id`` in production).
    The pair ``(owner_id, profile_id)`` is the session key, so two owners
    never share a backend even when they use the same profile id.
    """

    profile_id: str = DEFAULT_PROFILE_ID
    owner_id: str = DEFAULT_OWNER_ID

    def __post_init__(self) -> None:
        if not self.profile_id.strip():
            raise ValueError("profile_id must not be blank")
        if not self.owner_id.strip():
            raise ValueError("owner_id must not be blank")

    @classmethod
    def default(cls, owner_id: str = DEFAULT_OWNER_ID) -> BrowserProfile:
        return cls(profile_id=DEFAULT_PROFILE_ID, owner_id=owner_id)


def resolve_browser_profile_dir(profile: BrowserProfile, *, root: Path | None = None) -> Path:
    """Dedicated on-disk directory for one browser profile.

    ``<root>/<owner_id>/<profile_id>``. The directory is derived from
    profile identity only and validated to stay under the dedicated root,
    so the browser can never be pointed at the owner's main Chrome profile
    (``~/.config/google-chrome`` and friends live outside the root) and no
    foreign profile — passwords included — is ever read or copied. Identity
    values are encoded, not rejected, so production principals such as
    ``email:owner@example.com`` work: see :func:`_profile_component`.
    """
    base = Path(root) if root is not None else DEFAULT_BROWSER_PROFILE_ROOT
    return validate_browser_profile_dir(
        base
        / _profile_component(profile.owner_id, "owner_id")
        / _profile_component(profile.profile_id, "profile_id"),
        root=base,
    )


def validate_browser_profile_dir(path: Path, *, root: Path | None = None) -> Path:
    """Require a browser profile directory to live under the dedicated root.

    Returns the canonical path. Anything outside the root — the owner's main
    Chrome profile, the root itself, a ``..`` traversal escaping it — is
    refused with ``ValueError`` before any browser is launched, and so is
    an alias: a symlink anywhere below the root (see
    :func:`_canonical_under_root`).
    """
    base = Path(root) if root is not None else DEFAULT_BROWSER_PROFILE_ROOT
    return _canonical_under_root(
        path,
        base,
        what="browser profile directory",
        error=ValueError,
    )


def _canonical_under_root(
    path: Path,
    root: Path,
    *,
    what: str,
    error: type[Exception],
) -> Path:
    """Canonical ``path`` strictly under ``root``, without following aliases.

    The root itself may sit behind a symlink (it is resolved once); below
    it the path is checked lexically (``..`` collapsed, never resolved) and
    every existing component is ``lstat``-ed: a symlink is refused with
    ``error`` instead of being followed, so two identities can never reach
    one directory through two different paths.
    """
    base_lexical = _lexical_root(root)
    base_resolved = _canonical_root(root)
    lexical = Path(os.path.normpath(os.path.abspath(Path(path).expanduser())))
    relative: Path | None = None
    for base in (base_lexical, base_resolved):
        if lexical != base and base in lexical.parents:
            relative = lexical.relative_to(base)
            break
    if relative is None:
        raise error(f"{what} must live under its dedicated root")
    current = base_resolved
    for part in relative.parts:
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            break
        except OSError as exc:
            raise error(f"cannot inspect {what} path {current}: {exc}") from exc
        if stat.S_ISLNK(info.st_mode):
            raise error(f"{what} must not be a symlink alias: {current}")
    return base_resolved / relative


def _lexical_root(root: Path) -> Path:
    """Absolute, ``..``-collapsed spelling of ``root`` (not resolved)."""
    return Path(os.path.normpath(os.path.abspath(Path(root).expanduser())))


def _canonical_root(root: Path) -> Path:
    """The one canonical path of a dedicated root.

    Both the profile directory (:func:`_canonical_under_root`) and the
    sibling lease root (:func:`browser_profile_lease_root`) are derived from
    this single value, so two spellings of one root (``/x/profiles`` and a
    symlink ``/x/alias`` pointing at it) always meet the same lease file.
    """
    return _lexical_root(root).resolve()


def browser_profile_lease_root(root: Path | None = None) -> Path:
    """Dedicated lease root for a profile root: ``<profile-root>.leases``.

    A sibling of the *canonical* profile root, never inside it, so lease
    files and profile directories can never collide, and an alias of the
    profile root (a symlink to it) resolves to the same lease root as the
    root itself: one actual ``user_data_dir`` always has exactly one lease.
    """
    base = Path(root) if root is not None else DEFAULT_BROWSER_PROFILE_ROOT
    canonical = _canonical_root(base)
    return canonical.with_name(canonical.name + _LEASE_ROOT_SUFFIX)


def resolve_browser_profile_lease_path(
    profile: BrowserProfile, *, root: Path | None = None
) -> Path:
    """Dedicated lease file for one browser profile.

    ``<lease-root>/<owner_id>/<profile_id>.lease`` in the lease root of
    ``root`` (:func:`browser_profile_lease_root`), never inside the profile
    root: Chromium owns ``user_data_dir`` contents and must never see our
    lock file, and no profile id can collide with a lease file. Components
    are encoded exactly like the profile directory, so the lease path is
    derived from identity only; parent components are checked for symlink
    aliases, and the last component is left to the lease open
    (``O_NOFOLLOW``).
    """
    lease_root = browser_profile_lease_root(root)
    candidate = (
        lease_root
        / _profile_component(profile.owner_id, "owner_id")
        / (_profile_component(profile.profile_id, "profile_id") + _LEASE_FILE_SUFFIX)
    )
    parent = _canonical_under_root(
        candidate.parent,
        lease_root,
        what="browser profile lease directory",
        error=BrowserProfileLeaseError,
    )
    return parent / candidate.name


def acquire_browser_profile_lease(
    profile: BrowserProfile, *, root: Path | None = None
) -> BrowserProfileLease:
    """Take the active-writer lease for one profile.

    Raises :class:`BrowserProfileBusyError` (a ``RuntimeError``) when
    another live run holds the profile, and
    :class:`BrowserProfileLeaseError` when the lease itself is unusable.
    The caller must release the returned lease.
    """
    base = Path(root) if root is not None else DEFAULT_BROWSER_PROFILE_ROOT
    return acquire_profile_lease(
        resolve_browser_profile_lease_path(profile, root=base),
        profile_dir=resolve_browser_profile_dir(profile, root=base),
        holder=f"{profile.owner_id}/{profile.profile_id}",
        lease_root=browser_profile_lease_root(base),
        profile_root=_canonical_root(base),
    )


def _profile_component(value: str, field: str) -> str:
    """Encode one identity value as a single safe path component.

    ``urllib.parse.quote`` with ``safe="._-"`` is deterministic and
    injective: plain ids such as ``local`` stay readable, while production
    principals such as ``email:owner@example.com`` become
    ``email%3Aowner%40example.com`` instead of being rejected — and two
    different principals can never share one directory. ``.`` and ``..``
    are refused outright: quoting leaves them unchanged and they would
    escape the profile directory.
    """
    encoded = quote(value, safe="._-")
    if not encoded or encoded in {".", ".."}:
        raise ValueError(f"{field} must not be empty, '.' or '..'")
    return encoded


#: Live browser sessions per process, mirroring the desktop
#: ``MAX_LIVE_BACKENDS`` admission cap: each session is a Chromium
#: backend, and the closed owner/member group needs a handful of
#: concurrent profiles, not one per chat session.
MAX_LIVE_BROWSER_SESSIONS = 16


class BrowserSessionCapacityError(RuntimeError):
    """The process live-session budget is exhausted.

    Raised before any lease is taken or backend constructed, so a
    refusal starts no Chromium and holds no profile. The tool layer
    maps it to the stable ``browser_capacity_exceeded`` code, like
    ``profile_busy``; the message carries no principal or profile.
    """


# RLock, not Lock: garbage collection can run a dead slot's
# __del__ -> release() on a thread that already holds this lock
# (allocation inside the critical section), and a plain Lock
# would self-deadlock that thread.
_capacity_lock = threading.RLock()
_capacity_used = 0


class _CapacitySlot:
    """One reserved live-session slot, released exactly once.

    The slot is taken before lease/backend creation and held for the
    session's whole life, so in-flight creations, published sessions
    and stranded unconfirmed closes all count against the same
    budget with no window between judging the cap and occupying it.
    Release is explicit on every confirmed-close path; ``__del__``
    is only the backstop for a session abandoned without close
    (its backend is then unreachable too), never the mechanism a
    live session relies on.
    """

    __slots__ = ("_released",)

    def __init__(self) -> None:
        self._released = False

    def release(self) -> None:
        global _capacity_used
        with _capacity_lock:
            if self._released:
                return
            self._released = True
            _capacity_used -= 1

    def __del__(self) -> None:  # backstop, see class docstring
        try:
            self.release()
        except BaseException:  # noqa: BLE001 - interpreter shutdown
            pass


def _acquire_capacity_slot(*, refuse_when_full: bool) -> _CapacitySlot:
    """Reserve one slot atomically, or refuse typed before any effect.

    ``refuse_when_full=False`` is the close path: closing must never
    be refused by the budget it is trying to free, but the temporary
    close backend still occupies a slot while it exists (and keeps
    it if its close strands), so load accounting stays honest and
    new creations wait until it drains.
    """
    global _capacity_used
    with _capacity_lock:
        if refuse_when_full and _capacity_used >= MAX_LIVE_BROWSER_SESSIONS:
            raise BrowserSessionCapacityError(
                "browser_capacity_exceeded: too many live browser sessions"
            )
        _capacity_used += 1
    return _CapacitySlot()


# Stranded leases and their capacity slots, retained process-wide
# until process end. Retention must not live on a BrowserService
# instance: agents are scoped per principal/session, so the service
# that stranded a close is garbage-collected with its agent, and a
# per-instance list would drop the lease fd (releasing the profile
# flock) and the slot (via ``_CapacitySlot.__del__``) while the
# Chromium may still be alive -- silently recycling both. The
# per-service ``_unconfirmed_leases`` list remains only the state
# projection for that service; this registry is the retention.
_stranded_retained: list[tuple[BrowserProfileLease | None, _CapacitySlot | None]] = []
_stranded_lock = threading.Lock()


@dataclass
class _BrowserSession:
    """One live session: the backend plus its profile lease, if any."""

    backend: BrowserAutomationBackend
    lease: BrowserProfileLease | None = None
    slot: _CapacitySlot | None = None


SESSION_PRESENT = "present"
SESSION_ABSENT = "absent"
SESSION_UNKNOWN = "unknown"

LEASE_HELD_BY_SESSION = "held_by_session"
LEASE_UNCONFIRMED = "unconfirmed"
LEASE_NOT_HELD = "not_held"
LEASE_UNKNOWN = "unknown"


@dataclass(frozen=True)
class BrowserStateSnapshot:
    """Read-only browser target fact for one principal profile.

    ``session`` is ``present`` only when a live session for the
    profile exists in this process; ``absent`` claims no more than
    that (another process may hold the profile lease — the flock is
    never probed by a read). ``lease`` is ``held_by_session`` when
    the live session holds the profile lease, ``unconfirmed`` when a
    stranded lease from an unconfirmed close is retained for the
    profile in this process, ``not_held`` when neither is true in
    this process, and ``unknown`` when the fact is unreadable or a
    live session carries no lease whose state could be proven. While
    a create/close transition for the profile is in flight in this
    process both fields are ``unknown``: the lease may already (or
    still) be held while no dispatchable session is published, so
    ``absent``/``not_held`` would be a false claim and
    ``present``/``held_by_session`` is not (or no longer) usable.
    No counter is exposed: a count could reveal other principals.
    """

    session: str
    lease: str


class BrowserService:
    """Owns browser backends keyed by profile.

    A backend is created lazily on the first operation for a profile and
    reused by every later operation for the same profile, until the profile
    session is closed. Closing drops the backend from the map, so the next
    operation starts a fresh session instead of reusing a closed one.

    The service never interprets browser operations beyond the ``close``
    lifecycle operation; all generic actions are delegated to the backend
    unchanged. When a ``lease_provider`` is given, starting a session also
    takes the profile's active-writer lease (E02-T03) and holds it until
    the session closes: a second run on the same profile gets
    ``profile_busy`` instead of a second Chromium on one ``user_data_dir``.
    Without a provider (disposable backends, tests) there is no lease.
    """

    def __init__(
        self,
        backend_factory: Callable[[BrowserProfile], BrowserAutomationBackend],
        *,
        lease_provider: Callable[[BrowserProfile], BrowserProfileLease] | None = None,
    ) -> None:
        self._backend_factory = backend_factory
        self._lease_provider = lease_provider
        self._sessions: dict[tuple[str, str], _BrowserSession] = {}
        # Stranded leases keep their profile key: the state projection
        # must answer per profile without revealing other principals.
        self._unconfirmed_leases: list[tuple[tuple[str, str], BrowserProfileLease]] = []
        self._unconfirmed_close_profiles: set[tuple[str, str]] = set()
        # Guards the session map and the stranded list only; backend
        # operations never run under it.
        self._lock = threading.Lock()
        # Per-profile creation locks: concurrent creators of one
        # profile serialize instead of racing the lease flock (the
        # loser would see a spurious profile_busy while the winner is
        # still constructing its backend). RLock, not Lock: a lease
        # provider or backend factory that re-enters handle() for the
        # same profile on the same thread must not deadlock. The
        # registry holds weak values only: a holder, waiter or
        # re-entrant caller keeps a strong reference through its
        # ``with`` frame, so an entry lives exactly while that lock
        # instance can still be acquired and dies with the last
        # reference instead of accumulating one entry per distinct
        # profile ever served. Removal cannot race a waiter, because
        # a waiter is itself a reference holder.
        self._creation_locks: weakref.WeakValueDictionary[tuple[str, str], threading.RLock] = (
            weakref.WeakValueDictionary()
        )
        # In-flight create/close transitions per profile, counted
        # (re-entrant provider/factory paths nest). The state
        # projection answers unknown while a count is non-zero:
        # mid-transition the lease may be held with no published
        # session, so absent/not_held would be false. Entries are
        # deleted at zero, so the map is bounded by transitions
        # actually in flight. Guarded by the map lock.
        self._transitions: dict[tuple[str, str], int] = {}
        _register_live_service(self)

    def handle(self, profile: BrowserProfile, request: ToolRequest) -> ToolResult:
        key = self._key(profile)
        if _operation(request) == "close":
            return self._handle_close(key, profile, request)
        with self._lock:
            session = self._sessions.get(key)
        if session is None:
            with self._creation_lock(key):
                with self._lock:
                    session = self._sessions.get(key)
                if session is None:
                    session = self._create_session(key, profile)
        return session.backend.handle(request)

    def _handle_close(
        self, key: tuple[str, str], profile: BrowserProfile, request: ToolRequest
    ) -> ToolResult:
        """Close operation, serialized with creation/close for the profile.

        Holding the creation lock across pop, backend close and lease
        release means a concurrent creator waits instead of hitting
        the closing session's flock as a spurious profile_busy, and a
        session installed by a racing creator is the one closed.
        """
        with self._creation_lock(key):
            with self._lock:
                session = self._sessions.pop(key, None)
                # Marked atomically with the pop: from here until the
                # close completes the lease may still be held with no
                # published session, so the projection is unknown,
                # never absent/not_held. The temporary-session path
                # below is a transition from the same point (its
                # lease is taken before the backend exists).
                self._begin_transition_locked(key)
            try:
                if session is None:
                    # Temporary session for the close operation: never
                    # published, so a concurrent handle() cannot
                    # discover and use a backend that is already
                    # closing (use-after-close). A session installed
                    # by a racing or re-entrant creator is popped
                    # before closing.
                    session = self._create_session(key, profile, publish=False)
                    with self._lock:
                        if self._sessions.get(key) is session:
                            self._sessions.pop(key, None)
                try:
                    result = session.backend.handle(request)
                except BaseException:
                    self._strand(key, session.lease, session.slot)
                    raise
                if result.ok:
                    self._release_lease(session.lease)
                    if session.slot is not None:
                        session.slot.release()
                else:
                    self._strand(key, session.lease, session.slot)
                return result
            finally:
                self._end_transition(key)

    def _creation_lock(self, key: tuple[str, str]) -> threading.RLock:
        with self._lock:
            return self._creation_locks.setdefault(key, threading.RLock())

    def _create_session(
        self, key: tuple[str, str], profile: BrowserProfile, *, publish: bool = True
    ) -> _BrowserSession:
        # The lease is taken before the backend is constructed and
        # published, so the whole creation is a transition for the
        # projection: unknown until it completes, never a false
        # absent/not_held while the lease is already held.
        self._begin_transition(key)
        try:
            return self._create_session_inner(key, profile, publish=publish)
        finally:
            self._end_transition(key)

    def _create_session_inner(
        self, key: tuple[str, str], profile: BrowserProfile, *, publish: bool = True
    ) -> _BrowserSession:
        """Create the profile session, safe against a concurrent creator.

        Lease acquisition and backend construction run outside the map
        lock (backend operations never run under it), so two threads
        can race here. The loser of the race closes its redundant
        backend and releases its lease instead of overwriting the
        winner in the map and leaking a Chromium; a redundant close
        that fails strands the lease like any unconfirmed close
        (E02-T04). A ``profile_busy`` from the lease provider while a
        racing thread just installed the session in this service is
        not a real busy profile: the installed session is used.
        ``publish=False`` keeps a temporary session (created only to
        run a close operation) out of the session map, so concurrent
        requests can never discover a backend that is already
        closing.
        """
        # Reserve capacity before the lease: a refusal must start no
        # Chromium and hold no profile, and concurrent creators of
        # distinct profiles must not race past the process cap while
        # their backends are still being constructed. The temporary
        # close session (publish=False) is never refused -- closing
        # frees capacity -- but still occupies a slot while it lives.
        slot = _acquire_capacity_slot(refuse_when_full=publish)
        try:
            lease = self._acquire_lease(profile)
        except BrowserProfileBusyError:
            slot.release()
            with self._lock:
                session = self._sessions.get(key)
            if session is None:
                raise
            return session
        except BaseException:
            slot.release()
            raise
        try:
            backend = self._backend_factory(profile)
        except BaseException:
            self._release_lease(lease)
            slot.release()
            raise
        candidate = _BrowserSession(backend=backend, lease=lease, slot=slot)
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                if publish:
                    self._sessions[key] = candidate
                return candidate
        # Lost the creation race: dispose of the redundant session
        # outside the lock, never overwrite the winner.
        try:
            candidate.backend.close()
        except BaseException:  # noqa: BLE001 - redundant close is best-effort
            self._strand(key, candidate.lease, candidate.slot)
        else:
            self._release_lease(candidate.lease)
            if candidate.slot is not None:
                candidate.slot.release()
        return session

    def close(self, profile: BrowserProfile) -> None:
        key = self._key(profile)
        # Serialized with creation for this profile: a concurrent
        # creator waits for the lease release instead of seeing the
        # closing session's flock as a spurious profile_busy, and a
        # session being constructed is closed, not leaked past close.
        with self._creation_lock(key):
            with self._lock:
                session = self._sessions.pop(key, None)
                if session is not None:
                    # Atomic with the pop: backend close and lease
                    # release are still ahead, so the projection is
                    # unknown, never absent/not_held, until done.
                    self._begin_transition_locked(key)
            if session is not None:
                try:
                    self._close_session(key, session)
                finally:
                    self._end_transition(key)

    def close_confirmed(self, profile: BrowserProfile) -> bool:
        """Close this service's exact profile, refusing a stale no-op proof."""
        key = self._key(profile)
        with self._creation_lock(key):
            self.close(profile)
            with self._lock:
                return (
                    key not in self._unconfirmed_close_profiles
                    and key not in self._sessions
                    and key not in self._transitions
                )

    def close_all(self) -> None:
        with self._lock:
            keys = list(self._sessions)
        first_error: Exception | None = None
        for key in keys:
            try:
                with self._creation_lock(key):
                    with self._lock:
                        session = self._sessions.pop(key, None)
                        if session is not None:
                            # Only the profile whose close is in
                            # flight is unknown; profiles not yet
                            # reached stay honestly present/held.
                            self._begin_transition_locked(key)
                    if session is not None:
                        try:
                            self._close_session(key, session)
                        finally:
                            self._end_transition(key)
            except Exception as exc:  # noqa: BLE001 - shutdown is best-effort
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _close_session(self, key: tuple[str, str], session: _BrowserSession) -> None:
        """Закрыть backend и только после подтверждённого закрытия отпустить lease.

        E02-T04 (решение владельца): lease профиля освобождается ТОЛЬКО после
        того, как Chromium подтверждённо закрыт. Если ``backend.close()``
        упал, процесс Chromium может быть жив на этом ``user_data_dir``:
        lease остаётся удержанным до конца процесса (fail-closed — следующий
        run получит ``profile_busy``, а не второй Chromium на том же профиле).
        """
        try:
            session.backend.close()
        except BaseException:
            self._strand(key, session.lease, session.slot)
            raise
        self._release_lease(session.lease)
        if session.slot is not None:
            session.slot.release()

    def _strand(
        self,
        key: tuple[str, str],
        lease: BrowserProfileLease | None,
        slot: _CapacitySlot | None = None,
    ) -> None:
        # Retained until process end by design (E02-T04): the stranded
        # fd still holds the profile flock, so no later leased session
        # for this profile can start (profile_busy) and a disposable
        # session closing cleanly proves nothing about the possibly
        # live Chromium. The state projection therefore keeps
        # reporting unconfirmed; clearing the record on any later
        # close would invent a confirmation that never happened.
        with self._lock:
            self._unconfirmed_close_profiles.add(key)
            if lease is not None:
                self._unconfirmed_leases.append((key, lease))
        if lease is not None or slot is not None:
            # Process-wide retention, not per-service: this service
            # dies with its agent, but the possibly-live Chromium,
            # its profile flock and its capacity slot must not be
            # recycled on garbage collection. Retained even without
            # a lease (disposable backend) for the same reason.
            with _stranded_lock:
                _stranded_retained.append((lease, slot))

    def unconfirmed_close_count(self) -> int:
        """Сколько lease удержано из-за неподтверждённого закрытия Chromium."""
        with self._lock:
            return len(self._unconfirmed_leases)

    def _begin_transition(self, key: tuple[str, str]) -> None:
        with self._lock:
            self._begin_transition_locked(key)

    def _begin_transition_locked(self, key: tuple[str, str]) -> None:
        # Caller holds the map lock, so marking is atomic with the
        # session-map change that starts the transition (the pop in
        # the close paths): no snapshot can slip between the pop and
        # the mark and read a false absent/not_held.
        self._transitions[key] = self._transitions.get(key, 0) + 1

    def _end_transition(self, key: tuple[str, str]) -> None:
        with self._lock:
            remaining = self._transitions.get(key, 0) - 1
            if remaining > 0:
                self._transitions[key] = remaining
            else:
                self._transitions.pop(key, None)

    def _profile_state(self, key: tuple[str, str]) -> tuple[bool, bool, bool, bool]:
        """(present, lease held, stranded lease, transitioning) for one key.

        Pure read under the map lock: creates no session, takes and
        releases no lease, launches nothing.
        """
        with self._lock:
            session = self._sessions.get(key)
            unconfirmed = any(stranded_key == key for stranded_key, _ in self._unconfirmed_leases)
            transitioning = key in self._transitions
        return (
            session is not None,
            session is not None and session.lease is not None,
            unconfirmed,
            transitioning,
        )

    def _acquire_lease(self, profile: BrowserProfile) -> BrowserProfileLease | None:
        if self._lease_provider is None:
            return None
        return self._lease_provider(profile)

    @staticmethod
    def _release_lease(lease: BrowserProfileLease | None) -> None:
        if lease is not None:
            lease.release()

    def current_origin(self, profile: BrowserProfile, page_id: str | None = None) -> str | None:
        """Origin фактической целевой страницы профиля (E02-T09).

        Читается из живого ``page.url`` backend'а при каждом вызове:
        redirect и переключение вкладки отражаются сразу. Сессия не
        создаётся ради проверки: нет активной сессии, backend не умеет
        ``page_url`` или страницы нет — None (fail-closed: грант не
        совпадает, policy спрашивает). ``page_id`` — идентификатор
        страницы в backend-состоянии, не источник origin.
        """
        with self._lock:
            session = self._sessions.get(self._key(profile))
        if session is None:
            return None
        page_url = getattr(session.backend, "page_url", None)
        if not callable(page_url):
            return None
        try:
            url = page_url(page_id)
        except Exception:  # noqa: BLE001 - policy-провайдер не должен ронять decide
            return None
        return browser_origin_of_url(url if isinstance(url, str) else None)

    def is_active(self, profile: BrowserProfile) -> bool:
        with self._lock:
            return self._key(profile) in self._sessions

    def active_profiles(self) -> tuple[BrowserProfile, ...]:
        with self._lock:
            keys = list(self._sessions)
        return tuple(
            BrowserProfile(profile_id=profile_id, owner_id=owner_id)
            for owner_id, profile_id in keys
        )

    @staticmethod
    def _key(profile: BrowserProfile) -> tuple[str, str]:
        return (profile.owner_id, profile.profile_id)


# Live-instance registry for the read-only state projection. Agents are
# scoped per principal/session and each owns its BrowserService, so no
# single instance knows the whole process state; the instance owner
# registers the projection here instead of the HTTP layer assembling a
# fact from private fields (seam: interaction-e06-browser-state-seam).
# Weak references only: a retired agent service leaves the registry
# with its last strong reference, and the snapshot below is scoped to
# one principal profile, so other principals are never enumerated.
# A plain set of weakref.ref, not WeakSet: WeakSet removal callbacks
# mutate the set from whichever thread garbage-collects the service,
# unsynchronized with the snapshot copy (RuntimeError: set changed
# size during iteration). Here the callback takes the registry lock
# or, if contended, leaves the dead ref for the next snapshot to
# prune under the lock — mutation and iteration never race.
_live_service_refs: set[weakref.ref[BrowserService]] = set()
_live_services_lock = threading.Lock()


def _register_live_service(service: BrowserService) -> None:
    def _cleanup(ref: weakref.ref[BrowserService]) -> None:
        if _live_services_lock.acquire(blocking=False):
            try:
                _live_service_refs.discard(ref)
            finally:
                _live_services_lock.release()

    ref = weakref.ref(service, _cleanup)
    with _live_services_lock:
        _live_service_refs.add(ref)


def _live_services_snapshot() -> list[BrowserService]:
    """Strong refs to every live service; dead refs pruned under the lock."""
    with _live_services_lock:
        services: list[BrowserService] = []
        dead: list[weakref.ref[BrowserService]] = []
        for ref in _live_service_refs:
            service = ref()
            if service is None:
                dead.append(ref)
            else:
                services.append(service)
        for ref in dead:
            _live_service_refs.discard(ref)
        return services


def browser_state_snapshot(
    owner_id: str, profile_id: str = DEFAULT_PROFILE_ID
) -> BrowserStateSnapshot:
    """Merged session/lease fact for one principal profile, read-only.

    Merges every live service instance in this process: a session in
    any instance is present, a stranded lease in any instance is
    unconfirmed. The read creates no session, takes and releases no
    lease and launches no browser; the profile flock is never probed,
    so ``absent``/``not_held`` claim only this process state. A blank
    owner or an unreadable instance is ``unknown``, never absent: a
    failed read must not masquerade as a clean state, and a foreign
    profile is indistinguishable from an absent one. An in-flight
    create/close transition for the profile in any instance is
    ``unknown``/``unknown`` until it completes: mid-transition the
    lease may be held with no dispatchable session published, so
    neither absent/not_held nor present/held is proven. The unknown
    is scoped to the transitioning profile itself; a foreign profile
    still reads absent/not_held, so no existence oracle is created.
    """
    if (
        not isinstance(owner_id, str)
        or not isinstance(profile_id, str)
        or not owner_id.strip()
        or not profile_id.strip()
    ):
        return BrowserStateSnapshot(session=SESSION_UNKNOWN, lease=LEASE_UNKNOWN)
    key = (owner_id, profile_id)
    try:
        services = _live_services_snapshot()
        present = held = unconfirmed = transitioning = False
        for service in services:
            (
                instance_present,
                instance_held,
                instance_unconfirmed,
                instance_transitioning,
            ) = service._profile_state(key)
            present = present or instance_present
            held = held or instance_held
            unconfirmed = unconfirmed or instance_unconfirmed
            transitioning = transitioning or instance_transitioning
    except Exception:  # noqa: BLE001 - unreadable projection is unknown, not absent
        return BrowserStateSnapshot(session=SESSION_UNKNOWN, lease=LEASE_UNKNOWN)
    if transitioning:
        return BrowserStateSnapshot(session=SESSION_UNKNOWN, lease=LEASE_UNKNOWN)
    # Unconfirmed outranks held deliberately: it is the warning state
    # (a possibly live previous browser). Co-occurrence with a leased
    # live session cannot arise through the flock — the stranded fd
    # blocks any later lease acquisition for the profile — so this
    # ordering only governs disposable sessions beside a stranded
    # lease, where hiding the warning would be dishonest.
    if unconfirmed:
        lease = LEASE_UNCONFIRMED
    elif held:
        lease = LEASE_HELD_BY_SESSION
    elif present:
        # Live session without a lease (disposable backend): the lease
        # state is not proven either way.
        lease = LEASE_UNKNOWN
    else:
        lease = LEASE_NOT_HELD
    return BrowserStateSnapshot(
        session=SESSION_PRESENT if present else SESSION_ABSENT,
        lease=lease,
    )


def _operation(request: ToolRequest) -> str:
    raw = request.args.get("operation")
    return raw.strip().lower() if isinstance(raw, str) and raw.strip() else "snapshot"
