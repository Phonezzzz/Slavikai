from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from aiohttp import web

from server.http.common.singleton_headers import single_header
from shared.models import JSONValue

DEFAULT_IDEMPOTENCY_WINDOW_SECONDS = 90
MAX_IDEMPOTENCY_KEY_CHARS = 128
MAX_IDEMPOTENCY_ENTRIES = 4096

# A normalized long key is represented by its digest under this prefix.
# A literal client key already spelled in that form is hashed under a
# different domain below, so it can never forge a long key's identity.
_HASHED_KEY_PREFIX = "sha256:"
_HASHED_KEY_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class IdempotencyReplay:
    status: int
    payload: dict[str, JSONValue]


@dataclass
class _IdempotencyEntry:
    fingerprint: str
    expires_at: datetime
    replay: IdempotencyReplay | None = None


class IdempotencyStore:
    """In-memory idempotency for one step attempt (90 s window).

    A key identifies one attempt of one step (plan or act call), not the
    whole plan->act flow: the fingerprint includes `mode`, so the two steps
    need two different keys (the UI mints a fresh UUID per call). Records
    do not survive a server restart and are not persisted anywhere; a retry
    after restart with the same key starts a new run. Durable storage is a
    follow-up (PLAN-03 full).

    The store is bounded: at most `max_entries` live attempts are held.
    A new attempt beyond capacity is refused (`capacity`) instead of
    evicting a live entry, because eviction would silently drop the
    exactly-once record and let a retry of the evicted attempt execute
    a second time. Existing identities keep replay/conflict/in-progress
    semantics at capacity; expired entries free their slot on the next
    `begin`/`complete`.
    """

    def __init__(
        self,
        *,
        window_seconds: int = DEFAULT_IDEMPOTENCY_WINDOW_SECONDS,
        max_entries: int = MAX_IDEMPOTENCY_ENTRIES,
    ) -> None:
        self._window_seconds = (
            window_seconds if window_seconds > 0 else DEFAULT_IDEMPOTENCY_WINDOW_SECONDS
        )
        self._max_entries = max_entries if max_entries > 0 else MAX_IDEMPOTENCY_ENTRIES
        self._lock = asyncio.Lock()
        self._entries: dict[tuple[str, str, str], _IdempotencyEntry] = {}

    async def begin(
        self,
        *,
        endpoint: str,
        session_id: str,
        key: str,
        fingerprint: str,
    ) -> tuple[str, IdempotencyReplay | None]:
        storage_key = (endpoint, session_id, key)
        async with self._lock:
            self._prune_locked()
            existing = self._entries.get(storage_key)
            if existing is None:
                if len(self._entries) >= self._max_entries:
                    return "capacity", None
                self._entries[storage_key] = _IdempotencyEntry(
                    fingerprint=fingerprint,
                    expires_at=datetime.now(timezone.utc)  # noqa: UP017
                    + timedelta(seconds=self._window_seconds),
                    replay=None,
                )
                return "execute", None
            if existing.fingerprint != fingerprint:
                return "conflict", None
            if existing.replay is not None:
                # Hand out a copy: the caller may refresh fields of the
                # replayed payload, and that must not poison the stored
                # result for the next retry.
                return "replay", IdempotencyReplay(
                    status=existing.replay.status,
                    payload=copy.deepcopy(existing.replay.payload),
                )
            return "in_progress", None

    async def complete(
        self,
        *,
        endpoint: str,
        session_id: str,
        key: str,
        fingerprint: str,
        status: int,
        payload: dict[str, JSONValue],
    ) -> None:
        storage_key = (endpoint, session_id, key)
        async with self._lock:
            self._prune_locked()
            existing = self._entries.get(storage_key)
            if existing is None or existing.fingerprint != fingerprint:
                return
            existing.replay = IdempotencyReplay(status=status, payload=copy.deepcopy(payload))
            existing.expires_at = (
                datetime.now(timezone.utc)  # noqa: UP017
                + timedelta(seconds=self._window_seconds)
            )

    async def abort(
        self,
        *,
        endpoint: str,
        session_id: str,
        key: str,
        fingerprint: str,
    ) -> None:
        storage_key = (endpoint, session_id, key)
        async with self._lock:
            existing = self._entries.get(storage_key)
            if existing is None or existing.fingerprint != fingerprint:
                return
            self._entries.pop(storage_key, None)

    def _prune_locked(self) -> None:
        now = datetime.now(timezone.utc)  # noqa: UP017
        stale_keys = [key for key, entry in self._entries.items() if entry.expires_at < now]
        for key in stale_keys:
            self._entries.pop(key, None)


def normalize_idempotency_key(value: str | None) -> str | None:
    """Exact attempt identity for a client `Idempotency-Key`.

    Short keys keep their literal form, so existing clients (the UI
    mints UUIDs) keep the same in-memory and durable identity. A key
    longer than the bound is represented by the SHA-256 of its full
    text instead of a truncated prefix: truncation made two distinct
    keys sharing a 128-char prefix one identity, so the second attempt
    replayed the first attempt's result or got a false conflict
    instead of executing.
    """
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized:
        return None
    if len(normalized) > MAX_IDEMPOTENCY_KEY_CHARS:
        digest = hashlib.sha256(
            b"slavikai-idempotency-long-key\x00" + normalized.encode("utf-8")
        ).hexdigest()
        return f"{_HASHED_KEY_PREFIX}{digest}"
    if _HASHED_KEY_RE.fullmatch(normalized):
        digest = hashlib.sha256(
            b"slavikai-idempotency-literal-key\x00" + normalized.encode("utf-8")
        ).hexdigest()
        return f"{_HASHED_KEY_PREFIX}{digest}"
    return normalized


def legacy_idempotency_key(value: str | None) -> str | None:
    """Pre-exact-identity normalization, only where it differs.

    Before exact identity, a long key was truncated to its first 128
    chars and that truncated form was baked into durable request keys
    (TaskRunStore). A retry of such a request after the upgrade derives
    the new exact identity and would miss the already-admitted run, so
    durable consumers must also look up this legacy identity and refuse
    instead of starting a second run. Returns None when the legacy and
    current identities coincide (the common short-key case).
    """
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized:
        return None
    legacy = normalized[:MAX_IDEMPOTENCY_KEY_CHARS]
    if legacy == normalize_idempotency_key(value):
        return None
    return legacy


def read_idempotency_key_header(
    request: web.Request,
) -> tuple[str | None, str | None]:
    """(exact, legacy) attempt identity from the one header.

    A duplicated ``Idempotency-Key`` is ambiguous attempt
    identity, not first-wins: raises ``AmbiguousHeaderError``
    so the handler refuses before any side effect instead of
    executing under whichever key came first.
    """
    raw = single_header(request, "Idempotency-Key")
    return normalize_idempotency_key(raw), legacy_idempotency_key(raw)


def duplicate_idempotency_key_refusal() -> tuple[int, str, str]:
    """Typed refusal for a duplicated ``Idempotency-Key`` header."""
    return (
        400,
        "duplicate_idempotency_key",
        "Idempotency-Key должен быть передан один раз.",
    )


def idempotency_refusal(state: str) -> tuple[int, str, str] | None:
    """Typed HTTP refusal for a non-executing `begin` state.

    Returns None only for `execute` and `replay`, which the caller
    handles itself. Every other state — including one this build does
    not know — is a refusal: falling through to execution would run
    the attempt without its exactly-once record.
    """
    if state in ("execute", "replay"):
        return None
    if state == "conflict":
        return (
            409,
            "idempotency_key_reused",
            "Idempotency-Key уже использован с другим payload.",
        )
    if state == "in_progress":
        return (
            409,
            "idempotency_in_progress",
            "Запрос с таким Idempotency-Key уже выполняется.",
        )
    if state == "capacity":
        return (
            503,
            "idempotency_capacity_exceeded",
            "Слишком много незавершённых попыток с Idempotency-Key. Повторите позже.",
        )
    return (
        503,
        "idempotency_unavailable",
        "Проверка Idempotency-Key недоступна. Повторите позже.",
    )


def durable_ui_request_key(endpoint: str, session_id: str, normalized_key: str) -> str:
    """Existing durable UI admission identity, shared by send and lookup.

    Keep the JSON encoding stable for records admitted before the lookup
    endpoint existed. The key is correlation metadata, never authorization.
    """
    return hashlib.sha256(json.dumps([endpoint, session_id, normalized_key]).encode()).hexdigest()


def fingerprint_json_payload(value: dict[str, JSONValue]) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
