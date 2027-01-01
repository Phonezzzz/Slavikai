from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import sqlite3
import uuid
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, TypedDict, TypeVar, cast

from core.computer_activity_log import build_computer_activity_summary
from core.decision.session_end import is_session_end_decision
from server.artifact_records import (
    merge_against_tombstone,
    merge_artifact,
    merge_artifact_tombstones,
    normalize_artifact,
    normalize_artifact_state,
    trim_artifact_retention,
)
from server.dialogue_survivors import (
    SurvivorDialogueProof,
    SurvivorReferenceError,
    checked_reference_digest,
)
from server.http.common.chat_cancellation import ActiveChatGeneration, ChatCancellationRegistry
from server.http.common.mode_transitions import auto_run_active, build_mode_transitions
from server.observability import correlation_fields, log_event
from server.ui_session_storage import (
    KNOWN_TOOLS_STATE_KEYS,
    AutoCurrentRunPointer,
    InMemoryUISessionStorage,
    OriginalHistoryPage,
    PersistedFolder,
    PersistedSession,
    PrimarySessionConflictError,
    PrimarySessionState,
    PrimarySessionUnavailableError,
    SQLiteUISessionStorage,
    TranscriptDelta,
    TranscriptMessageErasedError,
    TranscriptRevisionConflictError,
    UISessionStorage,
    bounded_route_options,
    bounded_tools_state,
    legacy_session_from_domain_records,
    split_persisted_session_domains,
)
from shared.auto_models import AUTO_RUN_TERMINAL_STATUSES, normalize_auto_state
from shared.dialogue_references import DialogueReferences
from shared.models import ActiveGenerationSnapshot, JSONValue
from shared.project_pin import ProjectPin
from shared.session_domain import (
    ChatThread,
    WorkspaceSession,
    legacy_messages_for_lane,
    normalize_session_mode,
)
from shared.task_run import (
    AutoGoalReference,
    ResolvedAutoGoal,
    RunScope,
    RunState,
    TaskRun,
    sha256_hex,
)


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def _bounded_computer_event(event: Mapping[str, object]) -> dict[str, JSONValue]:
    """Normalize one computer-activity event to the stored bound.

    The stored shape is exactly the producer/UI contract
    (kind/tool/ts/ok/path/command/error/duration_ms): unknown keys
    and wrong-typed values are dropped, kind/tool/ts fall back to
    the UI parse defaults, and an oversize optional string is not
    recorded at all -- never truncated, which would present a
    partial command or error as the original. The event fact
    (kind/tool/ok/ts) always survives: the producer is internal
    chat completion, so refusing the append would fail the turn
    that produced it (the session files/output pattern). A fresh
    dict is built, so caller mutation cannot rewrite stored state.
    """
    kind = event.get("kind")
    tool = event.get("tool")
    ts = event.get("ts")
    normalized: dict[str, JSONValue] = {
        "kind": kind
        if isinstance(kind, str) and kind and len(kind) <= MAX_COMPUTER_EVENT_KIND_CHARS
        else "tool_started",
        "tool": tool
        if isinstance(tool, str) and len(tool) <= MAX_COMPUTER_EVENT_TOOL_CHARS
        else "",
        "ts": ts
        if isinstance(ts, (int, float)) and not isinstance(ts, bool) and math.isfinite(ts)
        else 0,
    }
    call_id = event.get("call_id")
    if (
        isinstance(call_id, str)
        and len(call_id) == 32
        and all(c in "0123456789abcdef" for c in call_id)
    ):
        normalized["call_id"] = call_id
    ok = event.get("ok")
    if isinstance(ok, bool):
        normalized["ok"] = ok
    for field_name, cap in (
        ("path", MAX_COMPUTER_EVENT_PATH_CHARS),
        ("command", MAX_COMPUTER_EVENT_COMMAND_CHARS),
        ("error", MAX_COMPUTER_EVENT_ERROR_CHARS),
    ):
        value = event.get(field_name)
        if isinstance(value, str) and value and len(value) <= cap:
            normalized[field_name] = value
    duration_ms = event.get("duration_ms")
    if (
        isinstance(duration_ms, (int, float))
        and not isinstance(duration_ms, bool)
        and math.isfinite(duration_ms)
        and duration_ms >= 0
    ):
        normalized["duration_ms"] = duration_ms
    return normalized


def _bounded_session_files(files: Iterable[object]) -> list[str]:
    """Normalize a session file list to the retention bound.

    Strips entries, drops empties and paths past
    MAX_SESSION_FILE_PATH_CHARS, deduplicates keeping the newest
    occurrence, then evicts oldest entries until both the count and
    total-character budgets hold. Every ingress (merge, import,
    restore) goes through here so a legacy over-bound list cannot
    resurrect past the bound.
    """
    newest_first: list[str] = []
    seen: set[str] = set()
    total_chars = 0
    for item in reversed(list(files)):
        if not isinstance(item, str):
            continue
        path = item.strip()
        if not path or len(path) > MAX_SESSION_FILE_PATH_CHARS or path in seen:
            continue
        if len(newest_first) >= MAX_SESSION_FILES:
            break
        if total_chars + len(path) > MAX_SESSION_FILES_TOTAL_CHARS:
            break
        seen.add(path)
        newest_first.append(path)
        total_chars += len(path)
    newest_first.reverse()
    return newest_first


def _bounded_session_output(value: object) -> str | None:
    """Normalize a session output to the retention bound.

    Strips, maps empty to None, and refuses an oversize output
    whole -- never truncated, mirroring artifact content: a
    truncated final would silently present a partial answer as
    the delivered one. Every ingress (set, import, restore) goes
    through here so a legacy over-bound output cannot resurrect
    past the bound.
    """
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized or len(normalized) > MAX_SESSION_OUTPUT_CHARS:
        return None
    return normalized


_EPOCH_ISO = datetime.fromtimestamp(0, tz=UTC).isoformat()
_FRACTIONAL_SECONDS = re.compile(r"(\.\d{6})\d+")


def _canonical_timestamp(value: str) -> str | None:
    """The instant ``value`` names, as a bounded UTC ISO string.

    Fractional seconds past microsecond precision are dropped
    before parsing, so canonicalizing an oversize-but-valid stamp
    never hands the parser an unbounded digit run. Anything that
    does not parse as an ISO instant is None.
    """
    candidate = _FRACTIONAL_SECONDS.sub(r"\1", value, count=1)
    try:
        parsed = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).isoformat()
    except (ValueError, OverflowError):
        # Overflow: a stamp at the datetime range edge whose UTC
        # conversion leaves the range (0001-01-01 with a positive
        # offset) names no representable instant; the caller
        # fallback applies instead of crashing restore.
        return None


def _bounded_timestamp(value: object, *, fallback: str) -> str:
    """Normalize a persisted timestamp to the retention bound.

    A bounded stamp is kept as written. An oversize stamp that
    still names an instant is canonicalized to that same instant
    (never truncated -- a cut stamp could name a different time),
    so TTL pruning and sorting keep their meaning. Oversize
    garbage takes the caller fallback: the field was never a
    usable time, and keeping it would persist and echo an
    unbounded string in every list/export. Every ingress
    (import, restore) goes through here so a legacy over-bound
    stamp cannot resurrect past the bound.
    """
    if isinstance(value, str):
        normalized = value.strip()
        if normalized and len(normalized) <= MAX_TIMESTAMP_CHARS:
            return normalized
        if normalized:
            canonical = _canonical_timestamp(normalized)
            if canonical is not None:
                return canonical
    return fallback


def _bounded_optional_timestamp(value: object) -> str | None:
    """``_bounded_timestamp`` for a stamp that may be absent."""
    if value is None:
        return None
    bounded = _bounded_timestamp(value, fallback="")
    return bounded or None


def _bounded_workspace_root(value: object) -> str | None:
    """Normalize an imported/restored workspace root to the bound.

    Strips, maps empty to None, and drops an oversize root whole --
    never truncated, which would point the session at a different
    directory. An oversize root cannot name a real directory (past
    PATH_MAX), so dropping it fails closed to the principal
    fallback root instead of resurrecting an unusable stored path.
    """
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized or len(normalized) > MAX_WORKSPACE_ROOT_CHARS:
        return None
    return normalized


def _decision_expires_at(decision: dict[str, JSONValue]) -> datetime | None:
    """Срок ``expires_at`` decision в UTC (зеркало проверки в session GET)."""
    raw = decision.get("expires_at")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


SessionStatus = Literal["ok", "busy", "error"]
MessageLane = Literal["chat", "workspace"]
PolicyProfile = Literal["sandbox", "index", "yolo"]
SessionMode = Literal["ask", "plan", "act", "auto", "desktop"]
SessionAccess = Literal["owned", "forbidden", "missing"]
_ActionResult = TypeVar("_ActionResult")
_UNSET: object = object()
# Distinguishes "options absent, preserve" from explicit None (reset).
_ROUTE_OPTIONS_UNSET: object = object()
DEFAULT_LEGACY_PRINCIPAL_ID = "legacy"


class SessionCapacityError(RuntimeError):
    """A new session would exceed the per-principal or global budget."""


class FolderCapacityError(RuntimeError):
    """A new folder would exceed the per-principal or global budget."""


class SubscriberCapacityError(RuntimeError):
    """A new SSE subscriber would exceed the per-session or total budget."""


class FolderNameTooLongError(ValueError):
    """A new folder name exceeds MAX_FOLDER_NAME_LENGTH characters."""


class SessionTitleTooLongError(ValueError):
    """A new session title exceeds MAX_SESSION_TITLE_LENGTH characters."""


class SessionModelIdTooLongError(ValueError):
    """A new session model id exceeds MAX_SESSION_MODEL_ID_LENGTH."""


class WorkspaceRootTooLongError(ValueError):
    """A new workspace root exceeds MAX_WORKSPACE_ROOT_CHARS."""


class SessionIdTooLongError(ValueError):
    """A new client-supplied session id exceeds MAX_SESSION_ID_LENGTH.

    Raised only for an absent id: an existing own legacy oversize
    session stays readable, and a foreign one stays missing
    (PermissionError), so the refusal is not an existence oracle.
    """


class FolderNameConflictError(ValueError):
    """A rename would collide with another folder of the same principal."""


class DurableHistoryUnavailableError(RuntimeError):
    """The configured session storage does not provide durable original history."""


class MessageHistoryConflictError(RuntimeError):
    """Accepted lane history changed before the atomic append."""


class MessageTooLargeError(ValueError):
    """A live message record exceeds the message bounds.

    Raised only after the incarnation check, so a foreign or
    absent session stays indistinguishable (KeyError) even for an
    oversize message; the message is refused whole, never
    truncated into a partial record presented as the original.
    """


class SessionReplacedError(RuntimeError):
    """The session id now names a successor incarnation.

    Raised by incarnation-bound mutations when the incarnation
    whose ownership was verified has been replaced (import
    replace/merge-overwrite, prune and recreate) by a successor
    of the same principal. A foreign or absent successor reads
    as missing instead, so the refusal is not an existence
    oracle across principals.
    """


class SessionListItem(TypedDict):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
    chat_message_count: int
    workspace_message_count: int
    last_message_lane: MessageLane | None
    title_override: str | None
    folder_id: str | None


class _SessionListSortableItem(TypedDict):
    session_id: str
    title: str
    created_at: str
    updated_at: datetime
    message_count: int
    chat_message_count: int
    workspace_message_count: int
    last_message_lane: MessageLane | None
    title_override: str | None
    folder_id: str | None


DEFAULT_SESSION_TTL_SECONDS = 7 * 24 * 60 * 60
MAX_COMPUTER_EVENTS = 200
# Computer-activity events are in-memory only but returned whole in
# every session snapshot and chat response, and the summary repeats
# the latest error. The count was capped; the event size was not, so
# one tool call with an unbounded path/command/error (or any extra
# nested payload a caller attached) grew memory and every snapshot
# without limit. Fields are capped at the single append ingress
# (_bounded_computer_event): path mirrors the session-file path cap,
# command/error are display strings generous for a real command line
# or error message. Worst case retained text is therefore
# 200 * (128 + 128 + 4096 + 8192 + 8192) chars per session.
MAX_COMPUTER_EVENT_KIND_CHARS = 128
MAX_COMPUTER_EVENT_TOOL_CHARS = 128
MAX_COMPUTER_EVENT_PATH_CHARS = 4096
MAX_COMPUTER_EVENT_COMMAND_CHARS = 8192
MAX_COMPUTER_EVENT_ERROR_CHARS = 8192
# Client-supplied session ids are persisted as the storage key and
# echoed whole in every session payload, list, export and response
# header; the server-generated id is a 32-char uuid hex. The cap
# mirrors the message-id bound. A legacy oversize id already in
# storage stays readable/deletable -- only creating or importing a
# new oversize id is refused, never truncated (a truncated id would
# name a different session).
MAX_SESSION_ID_LENGTH = 256
DEFAULT_MAX_SESSIONS = 200
# Instance-wide budget across principals. The per-principal cap alone
# would let total sessions grow with the number of principals; at the
# global budget new sessions are refused, never evicted from others.
DEFAULT_MAX_TOTAL_SESSIONS = 1000
# Folders are persisted per principal; the budget mirrors the
# session caps: generous enough that a human organizing chats never
# hits it, bounded so folder creation cannot grow storage or the
# folder list without limit. At the budget new folders are refused,
# never evicted; folders restored over the budget stay until the
# owner renames or deletes them through the folder endpoints.
DEFAULT_MAX_FOLDERS = 200
DEFAULT_MAX_TOTAL_FOLDERS = 1000
# The UI creates folders through window.prompt with no maxlength;
# the bound lives server-side so every creation path shares it.
MAX_FOLDER_NAME_LENGTH = 200
# Session titles are persisted in title_override and returned whole in
# every session list; the bound mirrors the folder-name cap. A legacy
# oversize title restored from storage stays readable and a no-op
# rename to the same value still succeeds -- only a new oversize
# title is refused, never truncated.
MAX_SESSION_TITLE_LENGTH = 200
# Session files accumulate one merge per chat turn (paths extracted
# from tool calls) and are persisted in files_json and returned whole
# by get_session_files/get_session/export. Retention mirrors
# messages/artifacts: newest win, oldest are evicted, never a refusal
# -- the merge producer is internal chat completion, so refusing a
# new file would fail the turn that produced it. A path past
# PATH_MAX cannot name a real file and is not recorded. Re-merging a
# known path refreshes it to newest so a file the agent just touched
# again is not the next eviction victim.
MAX_SESSION_FILES = 1000
MAX_SESSION_FILE_PATH_CHARS = 4096
MAX_SESSION_FILES_TOTAL_CHARS = 1_000_000
# Session output is the last chat final, replaced whole each turn,
# persisted in output_text and returned whole by
# get_session_output/get_session/export. The cap mirrors artifact
# content and imported message content. An oversize final is not
# recorded (and clears the previous output rather than leaving it
# stale): the producer is internal chat completion, so a refusal
# exception would fail the turn after its assistant message was
# already appended, and that message keeps the full final.
MAX_SESSION_OUTPUT_CHARS = 1_000_000
# Session model ids are persisted, returned whole in session payloads
# and broadcast in session.model events; the bound mirrors the model
# catalog cap (MODEL_ID_MAX_CHARS in ui_settings). Manual entry for a
# custom provider whose catalog is unavailable bypasses the catalog
# check, so the bound lives at the hub write. A legacy oversize id
# stays readable and a no-op re-set of the same value still succeeds
# (the runtime override sync relies on it); only a new oversize id is
# refused, never truncated.
MAX_SESSION_MODEL_ID_LENGTH = 512
# Session workspace roots are persisted and returned whole in every
# session snapshot and export. The cap mirrors the session-file
# path cap: a root past PATH_MAX cannot name a real directory, so
# only an unbounded ingress (direct hub caller, a policy returning
# the selected string as-is, direct import, legacy restore) could
# store one. A new oversize root is refused typed, never truncated
# -- a truncated path would silently select a different directory.
# A legacy oversize root stays readable and a no-op re-set of the
# same value still succeeds; import/restore drop it whole through
# _bounded_workspace_root, failing closed to the principal fallback.
MAX_WORKSPACE_ROOT_CHARS = 4096
# Live message records are persisted whole and returned whole by
# get_messages/get_session/export and the message.append event.
# The bounds mirror the imported-message bounds
# (server/http/common/session_transfer.py) and the live chat
# attachment ingress (server/http/common/chat_payload.py): an
# imported session was already held to them, but a live append
# (user content past a raised request-body bound, an assistant
# final, direct hub callers) was not, so one record could grow
# storage, every history read and the LLM serialization without
# limit while the message count stayed bounded. Oversize is
# refused whole with MessageTooLargeError -- never truncated,
# which would present a partial message as the original -- and
# the check runs after the incarnation check so foreign/absent
# sessions stay indistinguishable. Direct import and restore
# drop an oversize record through the same bound, exactly as
# transfer-parse drops it; an idempotent retry of an already
# stored legacy oversize message still returns the stored copy.
MAX_MESSAGE_CONTENT_CHARS = 1_000_000
MAX_MESSAGE_ID_CHARS = 256
MAX_MESSAGE_CREATED_AT_CHARS = 64
# Persisted session/folder timestamps (session created_at/updated_at/
# output_updated_at, folder created_at/updated_at) are returned whole
# in every session/folder list and export. Message and artifact
# created_at were capped at 64, but these stamps were not: a transfer
# import could persist a megabyte created_at and echo it forever.
# The cap mirrors the message/artifact stamp bound; an oversize
# valid instant is canonicalized, oversize garbage falls back per
# field (see _bounded_timestamp).
MAX_TIMESTAMP_CHARS = 64
MAX_MESSAGE_ATTACHMENTS = 8
MAX_MESSAGE_ATTACHMENT_CHARS = 80_000
MAX_MESSAGE_ATTACHMENTS_TOTAL_CHARS = 160_000
MAX_MESSAGE_ATTACHMENT_NAME_CHARS = 255
MAX_MESSAGE_ATTACHMENT_MIME_CHARS = 128
# Typed settlement facts (run_stop / plan_cancel) are persisted and
# returned whole in every workflow snapshot, SSE session.workflow
# event, resync and export, and the generation-snapshot signature
# serializes run_stop on each snapshot build. Their producers emit
# one exact small shape (RunStopOutcome.to_payload plus stream_id;
# the plan-cancel fact), but the hub stored any dict as supplied --
# unknown keys, arbitrary nesting and unbounded strings/collections
# -- shallow-copied, so caller mutation of a nested block rewrote
# the stored fact. Facts are normalized at the _normalize_run_stop /
# _normalize_plan_cancel ingresses (workflow write, record_*,
# workflow+decision, import, restore) to the producer contract:
# core booleans only as exact bools (a missing or wrong-typed flag
# is never invented, so the UI fail-closed parse still reads
# unknown; a settled claim is never manufactured and an unconfirmed
# warning never dropped), ids mirror the stop/message id cap,
# stable codes mirror the computer-event kind cap, and the nested
# workspace-process block mirrors the Execution STOP bounds
# (target/evidence/records). An oversize optional field or
# collection is not recorded at all -- never truncated, which
# would present a partial census as the whole one -- while the
# fact itself survives: the producer is internal, so refusing the
# record would lose the unconfirmed warning it exists to carry.
MAX_SETTLEMENT_ID_CHARS = 256
MAX_SETTLEMENT_CODE_CHARS = 128
MAX_SETTLEMENT_COVERS = 8
MAX_SETTLEMENT_TARGETS = 256
MAX_SETTLEMENT_TARGET_CHARS = 64
MAX_SETTLEMENT_EVIDENCE_CHARS = 512
MAX_SETTLEMENT_UPDATED_AT_CHARS = 64
DEFAULT_MAX_MESSAGES_PER_SESSION = 500
DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE = 256
# SSE subscriber budgets (E08 slice 45). The per-subscriber queue was
# bounded, but the subscriber count was not: one session could hold
# every connection slot and 256 queued events per subscriber while
# other surfaces starved. The caps mirror the session/folder budgets
# -- generous for real tabs (one chat stream per tab), refused at the
# budget, never evicting a live subscriber; a disconnect frees the
# slot. The total also bounds subscribers admitted without HTTP.
DEFAULT_MAX_SUBSCRIBERS_PER_SESSION = 32
DEFAULT_MAX_TOTAL_SUBSCRIBERS = 256
SubscriberDropPolicy = Literal["drop_newest", "coalesce_deltas"]
DEFAULT_SUBSCRIBER_DROP_POLICY: SubscriberDropPolicy = "coalesce_deltas"
DEFAULT_EVENT_BUFFER_SIZE = 512
DEFAULT_EVENT_BUFFER_TTL_SECONDS = 10 * 60

_MESSAGE_ROLES = {"user", "assistant", "system"}
_MESSAGE_LANES = {"chat", "workspace"}
_DELTA_EVENT_TYPES = {"chat.stream.delta", "canvas.stream.delta"}
_CONTROL_EVENT_TYPES = {"decision.packet", "session.workflow", "status"}
# Terminal delivery events: losing one silently would lose the final result
# (or its removal / decision state) for a subscriber. They are must-deliver:
# overflow evicts progress first and, when delivery is impossible, marks the
# subscriber out of sync so a resync reload recovers the persisted state
# instead of the event vanishing. A queued terminal event is never evicted
# by another event.
_TERMINAL_EVENT_TYPES = {
    "message.append",
    "artifact.append",
    "artifacts.removed",
    "messages.removed",
    "chat.stream.done",
    "chat.stream.error",
    "decision.packet",
}
# The resync signal itself is must-deliver: once queued it must not be
# evicted as droppable progress, or the subscriber loses both the missed
# terminal event and the instruction to reload persisted state.
_MUST_DELIVER_EVENT_TYPES = (
    _CONTROL_EVENT_TYPES | _TERMINAL_EVENT_TYPES | {"session.resync_required"}
)
# Snapshot control events are superseded by a resync reload (workflow/state
# is re-read), so they may be evicted to make room for a terminal event or
# for the resync signal itself. decision.packet is terminal, not a snapshot.
_SNAPSHOT_EVENT_TYPES = {"status", "session.workflow"}


def _normalize_message_lane(value: object, *, default: MessageLane = "chat") -> MessageLane:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "workspace":
            return "workspace"
        if normalized == "chat":
            return "chat"
    return default


def _normalize_message_attachments(value: JSONValue) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("attachments must be array")
    normalized: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("attachments item must be object")
        name_raw = item.get("name")
        mime_raw = item.get("mime")
        content_raw = item.get("content")
        if not isinstance(name_raw, str) or not name_raw.strip():
            raise ValueError("attachments.name required")
        if not isinstance(mime_raw, str) or not mime_raw.strip():
            raise ValueError("attachments.mime required")
        if not isinstance(content_raw, str):
            raise ValueError("attachments.content required")
        normalized.append(
            {
                "name": name_raw.strip(),
                "mime": mime_raw.strip(),
                "content": content_raw,
            }
        )
    return normalized


def _build_message(
    *,
    role: str,
    content: str,
    lane: MessageLane = "chat",
    trace_id: str | None = None,
    parent_user_message_id: str | None = None,
    attachments: list[dict[str, str]] | None = None,
    message_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, JSONValue]:
    normalized_role = role.strip()
    if normalized_role not in _MESSAGE_ROLES:
        raise ValueError(f"unsupported message role: {role}")
    normalized_lane = _normalize_message_lane(lane)
    return {
        "message_id": (message_id or uuid.uuid4().hex).strip(),
        "role": normalized_role,
        "lane": normalized_lane,
        "content": content,
        "created_at": (created_at or _utc_iso_now()).strip(),
        "trace_id": trace_id.strip() if isinstance(trace_id, str) and trace_id.strip() else None,
        "parent_user_message_id": (
            parent_user_message_id.strip()
            if isinstance(parent_user_message_id, str) and parent_user_message_id.strip()
            else None
        ),
        "attachments": list(attachments or []),
    }


def _normalize_message_payload(message: dict[str, JSONValue]) -> dict[str, JSONValue]:
    message_id = message.get("message_id")
    role = message.get("role")
    lane = message.get("lane")
    content = message.get("content")
    created_at = message.get("created_at")
    trace_id = message.get("trace_id")
    parent_user_message_id = message.get("parent_user_message_id")
    attachments = message.get("attachments")

    if not isinstance(message_id, str) or not message_id.strip():
        raise ValueError("message_id required")
    if not isinstance(role, str) or role.strip() not in _MESSAGE_ROLES:
        raise ValueError("role required")
    if lane is not None and (not isinstance(lane, str) or lane.strip() not in _MESSAGE_LANES):
        raise ValueError("lane must be chat|workspace")
    if not isinstance(content, str):
        raise ValueError("content required")
    if not isinstance(created_at, str) or not created_at.strip():
        raise ValueError("created_at required")
    if trace_id is not None and (not isinstance(trace_id, str) or not trace_id.strip()):
        raise ValueError("trace_id must be string or null")
    if parent_user_message_id is not None and (
        not isinstance(parent_user_message_id, str) or not parent_user_message_id.strip()
    ):
        raise ValueError("parent_user_message_id must be string or null")

    normalized_role = role.strip()
    normalized_lane = _normalize_message_lane(lane, default="chat")
    normalized_trace = trace_id.strip() if isinstance(trace_id, str) and trace_id.strip() else None
    normalized_parent = (
        parent_user_message_id.strip()
        if isinstance(parent_user_message_id, str) and parent_user_message_id.strip()
        else None
    )
    normalized_attachments = _normalize_message_attachments(attachments)
    if normalized_role != "assistant":
        normalized_trace = None
        normalized_parent = None
    if normalized_role != "user":
        normalized_attachments = []

    return {
        "message_id": message_id.strip(),
        "role": normalized_role,
        "lane": normalized_lane,
        "content": content,
        "created_at": created_at.strip(),
        "trace_id": normalized_trace,
        "parent_user_message_id": normalized_parent,
        "attachments": [
            {"name": item["name"], "mime": item["mime"], "content": item["content"]}
            for item in normalized_attachments
        ],
    }


def _message_bounds_violation(message: dict[str, JSONValue]) -> str | None:
    """Name the first message bound ``message`` exceeds, or None.

    Only string fields are measured: structural validation lives
    in _normalize_message_payload (live append) and transfer-parse
    (import), so a legacy record with a malformed field is not
    dropped here for shape, only for size.
    """
    content = message.get("content")
    if isinstance(content, str) and len(content) > MAX_MESSAGE_CONTENT_CHARS:
        return f"message content exceeds {MAX_MESSAGE_CONTENT_CHARS} characters"
    for id_field in ("message_id", "trace_id", "parent_user_message_id"):
        value = message.get(id_field)
        if isinstance(value, str) and len(value) > MAX_MESSAGE_ID_CHARS:
            return f"message {id_field} exceeds {MAX_MESSAGE_ID_CHARS} characters"
    created_at = message.get("created_at")
    if isinstance(created_at, str) and len(created_at) > MAX_MESSAGE_CREATED_AT_CHARS:
        return f"message created_at exceeds {MAX_MESSAGE_CREATED_AT_CHARS} characters"
    attachments = message.get("attachments")
    if isinstance(attachments, list):
        if len(attachments) > MAX_MESSAGE_ATTACHMENTS:
            return f"message attachments exceed {MAX_MESSAGE_ATTACHMENTS} files"
        total_chars = 0
        for item in attachments:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if isinstance(name, str) and len(name) > MAX_MESSAGE_ATTACHMENT_NAME_CHARS:
                return (
                    "message attachment name exceeds "
                    f"{MAX_MESSAGE_ATTACHMENT_NAME_CHARS} characters"
                )
            mime = item.get("mime")
            if isinstance(mime, str) and len(mime) > MAX_MESSAGE_ATTACHMENT_MIME_CHARS:
                return (
                    "message attachment mime exceeds "
                    f"{MAX_MESSAGE_ATTACHMENT_MIME_CHARS} characters"
                )
            attachment_content = item.get("content")
            if isinstance(attachment_content, str):
                if len(attachment_content) > MAX_MESSAGE_ATTACHMENT_CHARS:
                    return (
                        "message attachment content exceeds "
                        f"{MAX_MESSAGE_ATTACHMENT_CHARS} characters"
                    )
                total_chars += len(attachment_content)
        if total_chars > MAX_MESSAGE_ATTACHMENTS_TOTAL_CHARS:
            return (
                "message attachments total exceeds "
                f"{MAX_MESSAGE_ATTACHMENTS_TOTAL_CHARS} characters"
            )
    return None


def _check_message_bounds(message: dict[str, JSONValue]) -> None:
    violation = _message_bounds_violation(message)
    if violation is not None:
        raise MessageTooLargeError(violation)


def _bounded_messages(
    messages: Iterable[dict[str, JSONValue]],
) -> list[dict[str, JSONValue]]:
    """Drop oversize records on import/restore, as transfer-parse does."""
    return [dict(message) for message in messages if _message_bounds_violation(message) is None]


@dataclass
class _EventRecord:
    event_id: str
    recorded_at: datetime
    event: dict[str, JSONValue]


@dataclass
class _SubscriberState:
    session_id: str
    queue: asyncio.Queue[dict[str, JSONValue]]
    out_of_sync: bool = False
    pending_resync: bool = False
    out_of_sync_count: int = 0
    resync_reason: str = "subscriber_overflow"


class SessionHistory(list[dict[str, JSONValue]]):
    """History and opaque revision read under one hub lock."""

    def __init__(self, messages: list[dict[str, JSONValue]], revision: str) -> None:
        super().__init__(messages)
        self.revision = revision


@dataclass(frozen=True)
class SessionSecuritySnapshot:
    profile: PolicyProfile
    tools_state: dict[str, bool] | None
    revision: str


@dataclass(frozen=True)
class BoundedAutoHubState:
    """Process-local owned read-only snapshot, not an execution grant."""

    scope: RunScope
    incarnation: str
    workspace_selection: tuple[str, str, str, str]
    history_revision: str
    transcript_revision: str
    lineage_id: str = field(repr=False)
    provider: str
    model: str
    route_options_digest: str
    selected_root: str | None = field(repr=False)
    profile: PolicyProfile
    tools_override: tuple[tuple[str, bool], ...] | None
    terminal_decision: tuple[str, str] | None


@dataclass(frozen=True, slots=True)
class BoundedAutoPublication:
    """One final bounded transcript commit, with exact generation and Hub CAS.

    This is not a transaction with the separately stored TaskRun result.
    The receipt records only whether this exact assistant message persisted.
    """

    expected: BoundedAutoHubState
    registry: ChatCancellationRegistry = field(repr=False)
    generation: ActiveChatGeneration = field(repr=False)
    _committed: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def committed(self) -> bool:
        return self._committed


@dataclass
class _SessionState:
    principal_id: str = DEFAULT_LEGACY_PRINCIPAL_ID
    # Stable identity of this incarnation of the session id.
    # Import replace/merge-overwrite, prune and recreate install a
    # successor state with a fresh id under the same session id;
    # in-place transitions (security/workflow commits build a
    # ``replace()`` copy) preserve it, so a captured incarnation
    # does not read as replaced after a policy or workflow commit
    # of the same incarnation. In-memory only: after a restart no
    # stale request is in flight to bind.
    incarnation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # SQLite-minted recovery identity: distinct from a process-live incarnation.
    lineage_id: str | None = field(default=None, repr=False)
    messages: list[dict[str, JSONValue]] = field(default_factory=list)
    # The durable CAS token comes from the same SQLite snapshot as the hot
    # tail or from a committed write. Never refresh it to retry a stale write.
    transcript_revision: str | None = None
    transcript_initialized: bool = False
    # Process-local CAS changes on every history mutation, including ABA.
    # Restoring/importing a session mints a fresh revision.
    history_revision: str = field(default_factory=lambda: uuid.uuid4().hex)
    output_text: str | None = None
    output_updated_at: str | None = None
    files: list[str] = field(default_factory=list)
    artifacts: list[dict[str, JSONValue]] = field(default_factory=list)
    # Bounded id+version+digest residue of retention-evicted artifacts:
    # a replay of an evicted delivery is suppressed instead of
    # resurrecting it and evicting a live record. Persisted/exported
    # with the session, never sent in the client snapshot.
    artifact_tombstones: list[dict[str, JSONValue]] = field(default_factory=list)
    subscribers: dict[
        asyncio.Queue[dict[str, JSONValue]],
        _SubscriberState,
    ] = field(default_factory=dict)
    event_buffer: deque[_EventRecord] = field(default_factory=deque)
    # Set when the bounded event buffer evicts its oldest event
    # (size or TTL trim): a cursorless replay from the buffer start
    # is then a suffix, not the whole history, and must say so
    # instead of silently presenting a truncated prefix as
    # complete. Same contract as the terminal surface.
    events_evicted: bool = False
    last_decision_id: str | None = None
    decision_packet: dict[str, JSONValue] | None = None
    status_state: SessionStatus = "ok"
    model_provider: str | None = None
    model_id: str | None = None
    route_options: dict[str, JSONValue] | None = None
    title_override: str | None = None
    folder_id: str | None = None
    workspace_root: str | None = None
    connected_pin: ProjectPin | None = None
    workspace_selection_revision: str = field(default_factory=lambda: uuid.uuid4().hex)
    policy_profile: PolicyProfile = "sandbox"
    tools_state: dict[str, bool] | None = None
    security_revision: str = field(default_factory=lambda: uuid.uuid4().hex)
    mode: SessionMode = "ask"
    active_plan: dict[str, JSONValue] | None = None
    active_task: dict[str, JSONValue] | None = None
    auto_state: dict[str, JSONValue] | None = None
    # Comparable version of auto_state: bumped on every recorded change
    # so a resync client can tell a snapshot that postdates the auto
    # progress it observed (missed completion) from a late snapshot
    # that predates it (stale permissions).
    auto_state_revision: int = 0
    # Typed settlement of the last attempted host-process STOP for this
    # session (RunStopOutcome.to_payload()), or None when no STOP was
    # attempted / a new generation superseded it. Workflow state, not a
    # transient cancel response: resync and a second tab must restore an
    # unconfirmed stop instead of presenting the run as cleanly stopped.
    run_stop: dict[str, JSONValue] | None = None
    # Stream id of the chat generation that owns the run_stop slot:
    # claimed (with the fact cleared) when a generation starts, checked
    # atomically under the hub lock when a cancel records its
    # settlement. A bridge answer that arrives after a newer
    # generation claimed the slot belongs to the old generation only
    # and must not become the current workflow fact. In-memory only:
    # after a restart no cancel is in flight, and the next generation
    # claims the slot before any new settlement can be recorded.
    run_stop_generation_id: str | None = None
    # Typed settlement of the last plan-cancel attempt for the current
    # plan/task ({attempted, settled, unconfirmed, plan_id, task_id,
    # reason_code}), or None when no cancel was attempted for it. Like
    # run_stop it is workflow state, not a transient cancel response:
    # an unconfirmed stop must survive resync and a second tab instead
    # of the plan being presented as cancelled. The fact names its
    # plan/task, so currency is checked against the workflow identity
    # itself (see record_plan_cancel); a new plan/task clears it.
    plan_cancel: dict[str, JSONValue] | None = None
    computer_events: list[dict[str, JSONValue]] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_iso_now)
    updated_at: str = field(default_factory=_utc_iso_now)


@dataclass
class _FolderState:
    principal_id: str
    name: str
    created_at: str = field(default_factory=_utc_iso_now)
    updated_at: str = field(default_factory=_utc_iso_now)


def _copy_run_stop(
    run_stop: dict[str, JSONValue] | None,
) -> dict[str, JSONValue] | None:
    # Deep copy: the nested desktop/workspace_processes blocks and
    # their target lists must not alias stored state, or a caller
    # mutating a snapshot it was handed rewrites the fact every
    # other tab and the next persist then read.
    return deepcopy(run_stop) if run_stop is not None else None


def _settlement_bool(fact: dict[str, JSONValue], key: str, value: object) -> None:
    if isinstance(value, bool):
        fact[key] = value


def _settlement_text(
    fact: dict[str, JSONValue],
    key: str,
    value: object,
    cap: int,
    *,
    nullable: bool = False,
) -> None:
    if value is _UNSET:
        return
    if value is None and nullable:
        fact[key] = None
    elif isinstance(value, str) and len(value) <= cap:
        fact[key] = value


def _settlement_int(
    fact: dict[str, JSONValue],
    key: str,
    value: object,
    *,
    nullable: bool = False,
    minimum: int = 0,
) -> None:
    if value is _UNSET:
        return
    if value is None and nullable:
        fact[key] = None
    elif type(value) is int and minimum <= value <= 2**63 - 1:
        fact[key] = value


def _bounded_code_list(value: object, *, cap: int, item_cap: int) -> list[JSONValue] | None:
    """The whole list, or None when it cannot be recorded whole.

    A partial scope/target list would present a truncated census
    as the complete one, so an over-cap or malformed collection
    is omitted by the caller instead of truncated.
    """
    if not isinstance(value, list) or len(value) > cap:
        return None
    if not all(isinstance(item, str) and len(item) <= item_cap for item in value):
        return None
    return list(value)


def _bounded_settlement_targets(value: object) -> list[JSONValue] | None:
    if not isinstance(value, list) or len(value) > MAX_SETTLEMENT_TARGETS:
        return None
    targets: list[JSONValue] = []
    for entry in value:
        if not isinstance(entry, dict):
            return None
        record: dict[str, JSONValue] = {}
        _settlement_text(record, "target", entry.get("target"), MAX_SETTLEMENT_TARGET_CHARS)
        _settlement_text(record, "state", entry.get("state"), MAX_SETTLEMENT_CODE_CHARS)
        _settlement_text(record, "evidence", entry.get("evidence"), MAX_SETTLEMENT_EVIDENCE_CHARS)
        _settlement_int(record, "version", entry.get("version"), minimum=1)
        _settlement_text(
            record, "updated_at", entry.get("updated_at"), MAX_SETTLEMENT_UPDATED_AT_CHARS
        )
        if len(record) != 5:
            # A record missing a producer field is not the typed
            # evidence it claims to be; the whole list is omitted
            # rather than a partial census presented as complete.
            return None
        targets.append(record)
    return targets


def _bounded_target_outcomes(value: object) -> dict[str, JSONValue] | None:
    if not isinstance(value, dict) or len(value) > MAX_SETTLEMENT_TARGETS:
        return None
    outcomes: dict[str, JSONValue] = {}
    for target, outcome in value.items():
        if (
            not isinstance(target, str)
            or len(target) > MAX_SETTLEMENT_TARGET_CHARS
            or not isinstance(outcome, str)
            or len(outcome) > MAX_SETTLEMENT_CODE_CHARS
        ):
            return None
        outcomes[target] = outcome
    return outcomes


def _bounded_workspace_processes(value: object) -> dict[str, JSONValue] | None:
    """Whitelist the workspace-process STOP block, or None.

    None means the block cannot be recorded as supplied (not a
    dict); the caller omits the key, which claims nothing about
    that scope, instead of recording None -- the producer's
    explicit "no workspace scope configured" fact.
    """
    if not isinstance(value, dict):
        return None
    block: dict[str, JSONValue] = {}
    _settlement_text(block, "principal_id", value.get("principal_id"), MAX_SETTLEMENT_ID_CHARS)
    _settlement_text(block, "run_id", value.get("run_id", _UNSET), MAX_SETTLEMENT_ID_CHARS)
    _settlement_bool(block, "requested", value.get("requested"))
    _settlement_text(
        block, "outcome", value.get("outcome", _UNSET), MAX_SETTLEMENT_CODE_CHARS, nullable=True
    )
    outcomes = _bounded_target_outcomes(value.get("target_outcomes"))
    if outcomes is not None:
        block["target_outcomes"] = outcomes
    _settlement_bool(block, "stopped", value.get("stopped"))
    _settlement_bool(block, "unconfirmed", value.get("unconfirmed"))
    _settlement_text(
        block, "reason_code", value.get("reason_code", _UNSET), MAX_SETTLEMENT_CODE_CHARS
    )
    _settlement_text(block, "error_type", value.get("error_type"), MAX_SETTLEMENT_CODE_CHARS)
    expected = _bounded_code_list(
        value.get("expected_targets"),
        cap=MAX_SETTLEMENT_TARGETS,
        item_cap=MAX_SETTLEMENT_TARGET_CHARS,
    )
    if expected is not None:
        block["expected_targets"] = expected
    targets = _bounded_settlement_targets(value.get("targets"))
    if targets is not None:
        block["targets"] = targets
    _settlement_bool(block, "census_complete", value.get("census_complete"))
    return block


def _normalize_run_stop(value: object) -> dict[str, JSONValue] | None:
    """Bound one run-stop settlement fact to the producer contract.

    Only a dict fact is stored; anything else is no fact (None),
    as before. A dict keeps exactly the producer fields
    (RunStopOutcome.to_payload plus the stream_id the cancel path
    binds the fact to) at their bounds; unknown keys, wrong types
    and oversize optional values are not recorded, never
    truncated. The core attempted/settled/unconfirmed flags are
    kept only as exact bools and never defaulted: a present but
    unreadable fact stays present and reads unknown in the UI,
    never settled and never silently absent.
    """
    if not isinstance(value, dict):
        return None
    fact: dict[str, JSONValue] = {}
    _settlement_text(
        fact, "run_id", value.get("run_id", _UNSET), MAX_SETTLEMENT_ID_CHARS, nullable=True
    )
    covers_raw = value.get("covers")
    if isinstance(covers_raw, str):
        # Legacy facts recorded before covers became a scope list
        # carry the single scope as a bare string; adopt it as the
        # one-element list the current producer emits.
        covers_raw = [covers_raw]
    covers = _bounded_code_list(
        covers_raw, cap=MAX_SETTLEMENT_COVERS, item_cap=MAX_SETTLEMENT_CODE_CHARS
    )
    if covers is not None:
        fact["covers"] = covers
    _settlement_bool(fact, "attempted", value.get("attempted"))
    _settlement_bool(fact, "settled", value.get("settled"))
    _settlement_bool(fact, "unconfirmed", value.get("unconfirmed"))
    _settlement_text(fact, "reason", value.get("reason"), MAX_SETTLEMENT_CODE_CHARS)
    desktop = value.get("desktop", _UNSET)
    if desktop is None:
        fact["desktop"] = None
    elif isinstance(desktop, dict):
        block: dict[str, JSONValue] = {}
        _settlement_bool(block, "stopped", desktop.get("stopped"))
        _settlement_bool(block, "unconfirmed", desktop.get("unconfirmed"))
        if block:
            fact["desktop"] = block
    _settlement_text(
        fact, "error", value.get("error", _UNSET), MAX_SETTLEMENT_CODE_CHARS, nullable=True
    )
    _settlement_int(fact, "effect_seq", value.get("effect_seq", _UNSET), nullable=True)
    _settlement_text(
        fact,
        "effect_outcome",
        value.get("effect_outcome", _UNSET),
        MAX_SETTLEMENT_CODE_CHARS,
        nullable=True,
    )
    workspace = value.get("workspace_processes", _UNSET)
    if workspace is None:
        fact["workspace_processes"] = None
    elif workspace is not _UNSET:
        bounded_workspace = _bounded_workspace_processes(workspace)
        if bounded_workspace is not None:
            fact["workspace_processes"] = bounded_workspace
    local = value.get("local_desktop_cleanup")
    if isinstance(local, dict):
        status = local.get("state")
        resources = local.get("resources")
        rollback = local.get("rollback")
        if (
            status in ("pending", "confirmed", "unknown", "not_started")
            and resources in ("not_attempted", "confirmed", "unknown")
            and rollback in ("not_applicable", "confirmed", "unknown")
        ):
            fact["local_desktop_cleanup"] = {
                "state": status,
                "resources": resources,
                "rollback": rollback,
            }
    if covers is not None and "local_desktop_cleanup" in covers:
        local_fact = fact.get("local_desktop_cleanup")
        if (
            covers != ["local_desktop_cleanup"]
            or not isinstance(local_fact, dict)
            or local_fact.get("state") != "confirmed"
            or local_fact.get("resources") != "confirmed"
            or local_fact.get("rollback") not in ("confirmed", "not_applicable")
        ) and fact.get("settled") is True:
            fact.pop("settled", None)
    _settlement_text(
        fact, "stream_id", value.get("stream_id", _UNSET), MAX_SETTLEMENT_ID_CHARS, nullable=True
    )
    return fact


def _copy_plan_cancel(
    plan_cancel: dict[str, JSONValue] | None,
) -> dict[str, JSONValue] | None:
    return deepcopy(plan_cancel) if plan_cancel is not None else None


def _is_canonical_settlement_id(value: str) -> bool:
    return (
        len(value) == 71
        and value.startswith("sha256:")
        and all(char in "0123456789abcdef" for char in value[7:])
    )


def _bounded_settlement_id(value: str) -> str:
    """Exact bounded identity for a raw plan/task id a fact binds to.

    Plan/task ids are not length-bounded by their producer
    (normalize_plan_payload accepts any non-empty string), so a
    cap that simply dropped an oversize id would unbind the
    fact: the next same-plan workflow write -- and restore --
    would drop the unconfirmed warning for an execution that may
    still be running. Short ids keep their literal form; a
    longer id is represented by the domain-separated SHA-256 of
    its full text (the idempotency-key pattern), and a literal
    id spelled like that hashed form is rehashed under its own
    domain so it cannot forge a long id's identity. Comparisons
    against the workflow's raw ids go through the same function
    (_plan_cancel_id_matches), so binding stays exact.

    This maps a raw id only. The stored fact marks a hashed
    identity explicitly (``<key>_hashed``), and the persisted
    ingresses (restore, snapshot import) honour that marker:
    without it, re-normalizing the stored canonical form would
    rehash it as a literal, unbind the fact from its execution
    and drop the unconfirmed warning on the first restart. A
    raw producer fact never carries the marker -- the raw
    ingresses ignore it -- so a literal id spelled like the
    hashed form still cannot forge a long id's identity there.
    """
    if len(value) > MAX_SETTLEMENT_ID_CHARS:
        digest = hashlib.sha256(
            b"slavikai-settlement-long-id\x00" + value.encode("utf-8")
        ).hexdigest()
        return f"sha256:{digest}"
    if _is_canonical_settlement_id(value):
        digest = hashlib.sha256(
            b"slavikai-settlement-literal-id\x00" + value.encode("utf-8")
        ).hexdigest()
        return f"sha256:{digest}"
    return value


def _settlement_binding_id(
    fact: dict[str, JSONValue], key: str, value: object, *, canonical: bool
) -> None:
    if value is _UNSET:
        return
    if value is None:
        fact[key] = None
    elif isinstance(value, str):
        if canonical and _is_canonical_settlement_id(value):
            # Already the persisted identity, marked as such by
            # the fact that stored it: keep it verbatim so
            # normalization is idempotent across restarts.
            fact[key] = value
            fact[f"{key}_hashed"] = True
            return
        bounded = _bounded_settlement_id(value)
        fact[key] = bounded
        if bounded != value:
            fact[f"{key}_hashed"] = True


def _plan_cancel_id_matches(fact_value: object, workflow_value: str | None) -> bool:
    """True iff the fact's bounded id names this workflow id."""
    return (
        isinstance(fact_value, str)
        and workflow_value is not None
        and fact_value == _bounded_settlement_id(workflow_value)
    )


def _normalize_plan_cancel(
    value: object, *, persisted: bool = False
) -> dict[str, JSONValue] | None:
    """Bound one plan-cancel settlement fact to the producer contract.

    Only a dict fact is stored; anything else is no fact (None),
    as before. The fact keeps exactly attempted/settled/
    unconfirmed (exact bools only, never defaulted -- an
    unreadable fact reads unknown, never settled), the plan/task
    ids it names (exact bounded identity, see
    _bounded_settlement_id) and its reason code at its bound;
    unknown keys and oversize values are not recorded, never
    truncated. ``persisted`` marks a fact read back from storage
    or a snapshot import: only there does an explicit
    ``<key>_hashed`` marker make a canonical hashed id the
    already-stored identity instead of a raw literal to rehash,
    which keeps record -> persist -> restore idempotent. A
    marker that is not exactly True, or one beside a
    non-canonical id, claims nothing and the id is read raw.
    """
    if not isinstance(value, dict):
        return None
    fact: dict[str, JSONValue] = {}
    _settlement_bool(fact, "attempted", value.get("attempted"))
    _settlement_bool(fact, "settled", value.get("settled"))
    _settlement_bool(fact, "unconfirmed", value.get("unconfirmed"))
    _settlement_binding_id(
        fact,
        "plan_id",
        value.get("plan_id", _UNSET),
        canonical=persisted and value.get("plan_id_hashed") is True,
    )
    _settlement_binding_id(
        fact,
        "task_id",
        value.get("task_id", _UNSET),
        canonical=persisted and value.get("task_id_hashed") is True,
    )
    _settlement_text(
        fact,
        "reason_code",
        value.get("reason_code", _UNSET),
        MAX_SETTLEMENT_CODE_CHARS,
        nullable=True,
    )
    return fact


_PLAN_TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


def _workflow_plan_task_ids(
    plan: dict[str, JSONValue] | None,
    task: dict[str, JSONValue] | None,
) -> tuple[str | None, str | None]:
    plan_id = plan.get("plan_id") if isinstance(plan, dict) else None
    task_id = task.get("task_id") if isinstance(task, dict) else None
    return (
        plan_id if isinstance(plan_id, str) and plan_id else None,
        task_id if isinstance(task_id, str) and task_id else None,
    )


_WORKFLOW_MODES = {"ask", "plan", "act", "auto", "desktop"}
_IDENTITY_PLAN_STATUSES = {"draft", "approved", "running", "completed", "failed", "cancelled"}
_IDENTITY_TASK_STATUSES = {"running", "completed", "failed", "cancelled"}


def workflow_identity_fields(
    mode: object,
    plan: dict[str, JSONValue] | None,
    task: dict[str, JSONValue] | None,
) -> dict[str, JSONValue]:
    """Plan-workflow identity a transition decision was made against.

    The fields a snapshot-based transition (cancel/mode/draft/decision
    cleanup) must re-check under the hub lock at write time: mode,
    plan id/revision/status, task id/status and the task execution
    status (``waiting_approval`` pause vs live execution). Values are
    normalized exactly like the HTTP plan/task payload normalization
    (invalid plan status reads as ``draft``, invalid task status as
    ``running``, a plan/task without its identity strings reads as
    absent), so an identity built by a handler from a normalized
    workflow snapshot matches the identity of the raw stored state.
    """
    normalized_mode = mode.strip().lower() if isinstance(mode, str) else ""
    fields: dict[str, JSONValue] = {
        "mode": normalized_mode if normalized_mode in _WORKFLOW_MODES else "ask",
        "plan_id": None,
        "plan_revision": None,
        "plan_status": None,
        "task_id": None,
        "task_status": None,
        "execution_status": None,
    }
    if isinstance(plan, dict):
        plan_id = plan.get("plan_id")
        if isinstance(plan_id, str) and plan_id.strip():
            revision = plan.get("plan_revision")
            status = plan.get("status")
            fields["plan_id"] = plan_id.strip()
            fields["plan_revision"] = revision if isinstance(revision, int) and revision > 0 else 1
            fields["plan_status"] = (
                status if isinstance(status, str) and status in _IDENTITY_PLAN_STATUSES else "draft"
            )
    if isinstance(task, dict):
        task_id = task.get("task_id")
        task_plan_id = task.get("plan_id")
        task_plan_hash = task.get("plan_hash")
        if (
            isinstance(task_id, str)
            and task_id.strip()
            and isinstance(task_plan_id, str)
            and task_plan_id.strip()
            and isinstance(task_plan_hash, str)
            and task_plan_hash.strip()
        ):
            status = task.get("status")
            execution = task.get("execution")
            execution_status = execution.get("status") if isinstance(execution, dict) else None
            fields["task_id"] = task_id.strip()
            fields["task_status"] = (
                status
                if isinstance(status, str) and status in _IDENTITY_TASK_STATUSES
                else "running"
            )
            fields["execution_status"] = (
                execution_status if isinstance(execution_status, str) else None
            )
    return fields


def workflow_identity_matches(
    expected: Mapping[str, JSONValue],
    mode: object,
    plan: dict[str, JSONValue] | None,
    task: dict[str, JSONValue] | None,
) -> bool:
    """CAS check: every expected identity field still holds.

    Only the fields the caller names are checked, so a transition
    that must survive runner progress (mode switch) can omit
    ``plan_revision`` while a cancel that must not overwrite a
    changed plan names it. An unknown field never matches.
    """
    current = workflow_identity_fields(mode, plan, task)
    return all(key in current and current[key] == value for key, value in expected.items())


def _plan_cancel_reconciled(
    plan_cancel: dict[str, JSONValue] | None,
    plan: dict[str, JSONValue] | None,
    task: dict[str, JSONValue] | None,
) -> dict[str, JSONValue] | None:
    """Settle an unconfirmed fact when its execution reaches terminal.

    A cancel that timed out leaves the fact unconfirmed; when the
    runner later publishes the terminal plan/task for the same
    plan/task ids, that publication is the settlement evidence, so
    the fact stops claiming the stop is unconfirmed. A terminal
    state for a different plan/task settles nothing.
    """
    if plan_cancel is None or plan_cancel.get("unconfirmed") is not True:
        return plan_cancel
    plan_id, task_id = _workflow_plan_task_ids(plan, task)
    if not _plan_cancel_id_matches(plan_cancel.get("plan_id"), plan_id):
        return plan_cancel
    fact_task_id = plan_cancel.get("task_id")
    if (
        fact_task_id is not None
        and task_id is not None
        and not _plan_cancel_id_matches(fact_task_id, task_id)
    ):
        return plan_cancel
    plan_terminal = isinstance(plan, dict) and plan.get("status") in _PLAN_TERMINAL_STATUSES
    task_terminal = isinstance(task, dict) and task.get("status") in _PLAN_TERMINAL_STATUSES
    if not (plan_terminal or task_terminal):
        return plan_cancel
    return {**plan_cancel, "settled": True, "unconfirmed": False, "reason_code": None}


def _plan_cancel_for_workflow(
    plan_cancel: dict[str, JSONValue] | None,
    plan: dict[str, JSONValue] | None,
    task: dict[str, JSONValue] | None,
) -> dict[str, JSONValue] | None:
    """The fact iff it belongs to this plan/task execution, else None.

    A fact lives only for the execution it names: it must name the
    current plan, and when a task is present it must name that task
    (a fact recorded with no task does not describe a task that
    appeared later). Clearing the task keeps the fact -- the plan it
    names is still current and no new execution superseded it. A
    surviving unconfirmed fact is reconciled against a terminal
    publication of its own execution.
    """
    if plan_cancel is None:
        return None
    plan_id, task_id = _workflow_plan_task_ids(plan, task)
    if not _plan_cancel_id_matches(plan_cancel.get("plan_id"), plan_id):
        return None
    if task_id is not None and not _plan_cancel_id_matches(plan_cancel.get("task_id"), task_id):
        return None
    return _plan_cancel_reconciled(plan_cancel, plan, task)


def _plan_cancel_after_transition(
    plan_cancel: dict[str, JSONValue] | None,
    previous_plan: dict[str, JSONValue] | None,
    previous_task: dict[str, JSONValue] | None,
    next_plan: dict[str, JSONValue] | None,
    next_task: dict[str, JSONValue] | None,
) -> dict[str, JSONValue] | None:
    """The fact after a workflow write that does not set it explicitly.

    One reset principle for every workflow write path: a plan change
    (including clearing or first appearing) and a task start -- a
    different task, or any task appearing where none was, even one
    reusing the fact's task id -- supersede the previous execution's
    fact. Progress of the same task and clearing the task without a
    new one keep it (settled by ``_plan_cancel_reconciled`` when the
    publication is terminal). A fact that does not belong to the
    resulting workflow at all is dropped, so a stale fact persisted
    by an older reset rule heals on the next write instead of
    riding the new execution.
    """
    if plan_cancel is None:
        return None
    previous_plan_id, previous_task_id = _workflow_plan_task_ids(previous_plan, previous_task)
    next_plan_id, next_task_id = _workflow_plan_task_ids(next_plan, next_task)
    if next_plan_id != previous_plan_id or (
        next_task_id is not None and next_task_id != previous_task_id
    ):
        return None
    return _plan_cancel_for_workflow(plan_cancel, next_plan, next_task)


def _workflow_payload(
    session_id: str,
    *,
    mode: str,
    active_plan: dict[str, JSONValue] | None,
    active_task: dict[str, JSONValue] | None,
    auto_state: dict[str, JSONValue] | None,
    auto_state_revision: int = 0,
    run_stop: dict[str, JSONValue] | None = None,
    plan_cancel: dict[str, JSONValue] | None = None,
    generation_snapshot: tuple[ActiveGenerationSnapshot | None | object, int | None, str | None] = (
        _UNSET,
        None,
        None,
    ),
) -> dict[str, JSONValue]:
    """Session workflow snapshot with its mode transitions contract.

    mode and mode_transitions travel together in every session.workflow
    payload: a tab that learns a new mode from another tab must receive
    the matching transitions in the same event, never a stale contract.
    active_generation and run_stop travel together the same way: both
    are read under the hub lock (shared with the generation registry
    in the wired app), so the pair is one consistent cut. The field
    is absent only when no generation provider is wired (hub-only
    embedding): absent claims nothing, explicit None is the server
    saying no generation is live. generation_snapshot_seq is a
    hub-monotonic sequence assigned under the same lock: HTTP and
    SSE snapshots are built in parallel channels, so delivery order
    does not prove freshness -- the sequence does, and a client
    must not close a generation (or clear/settle its STOP warning)
    from a snapshot older than one it already applied.
    """
    (
        active_generation,
        generation_snapshot_seq,
        generation_snapshot_epoch,
    ) = generation_snapshot
    payload: dict[str, JSONValue] = {
        "session_id": session_id,
        "mode": mode,
        "active_plan": dict(active_plan) if active_plan is not None else None,
        "active_task": dict(active_task) if active_task is not None else None,
        "auto_state": dict(auto_state) if auto_state is not None else None,
        "auto_state_revision": auto_state_revision,
        "run_stop": _copy_run_stop(run_stop),
        "plan_cancel": _copy_plan_cancel(plan_cancel),
        "mode_transitions": build_mode_transitions(
            current_mode=mode,
            active_plan=active_plan,
            active_task=active_task,
            auto_state=auto_state,
        ),
    }
    if active_generation is not _UNSET:
        payload["active_generation"] = (
            dict(active_generation)  # type: ignore[arg-type]
            if isinstance(active_generation, dict)
            else None
        )
        payload["generation_snapshot_seq"] = generation_snapshot_seq
        payload["generation_snapshot_epoch"] = generation_snapshot_epoch
    return payload


def _auto_state_is_historical(
    stored: dict[str, JSONValue] | None,
    candidate: dict[str, JSONValue],
) -> bool:
    """True when candidate predates the stored auto_state.

    Accumulated progress can be published after the final state was
    already recorded (non-stream path); such historical progress must
    not roll the snapshot back or earn a fresh revision. A terminal
    stored state for the same run also outranks any active candidate,
    and a strictly newer updated_at outranks an older candidate
    across runs.
    """
    if stored is None:
        return False
    if stored.get("run_id") == candidate.get("run_id"):
        if (
            stored.get("status") in AUTO_RUN_TERMINAL_STATUSES
            and candidate.get("status") not in AUTO_RUN_TERMINAL_STATUSES
        ):
            return True
    stored_updated = stored.get("updated_at")
    candidate_updated = candidate.get("updated_at")
    return (
        isinstance(stored_updated, str)
        and isinstance(candidate_updated, str)
        and bool(stored_updated)
        and bool(candidate_updated)
        and candidate_updated < stored_updated
    )


class UIHub:
    def __init__(
        self,
        *,
        storage: UISessionStorage | None = None,
        session_ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        max_total_sessions: int = DEFAULT_MAX_TOTAL_SESSIONS,
        max_folders: int = DEFAULT_MAX_FOLDERS,
        max_total_folders: int = DEFAULT_MAX_TOTAL_FOLDERS,
        max_messages_per_session: int = DEFAULT_MAX_MESSAGES_PER_SESSION,
        subscriber_queue_maxsize: int = DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE,
        max_subscribers_per_session: int = DEFAULT_MAX_SUBSCRIBERS_PER_SESSION,
        max_total_subscribers: int = DEFAULT_MAX_TOTAL_SUBSCRIBERS,
        subscriber_drop_policy: SubscriberDropPolicy = DEFAULT_SUBSCRIBER_DROP_POLICY,
        event_buffer_size: int = DEFAULT_EVENT_BUFFER_SIZE,
        event_buffer_ttl_seconds: int = DEFAULT_EVENT_BUFFER_TTL_SECONDS,
        legacy_principal_id: str = DEFAULT_LEGACY_PRINCIPAL_ID,
        legacy_principal_aliases: Collection[str] = (),
        on_session_pruned: Callable[[str, str], None] | None = None,
        default_model_getter: Callable[[], tuple[str, str] | None] | None = None,
        workspace_root_policy: Callable[[str, str | None], str | None] | None = None,
        workspace_target_root_policy: Callable[[str, str | None, str], str | None] | None = None,
        lock: asyncio.Lock | None = None,
        active_generation_provider: (
            Callable[[str], ActiveGenerationSnapshot | None] | None
        ) = None,
        read_only: bool = False,
    ) -> None:
        # E08 effects-disabled verification boot: restored state is
        # served as persisted. No principal migration, no session-end
        # recovery rewrite, no folder reconcile, no prune, no session
        # creation and no decision-expiry background task -- the next
        # normal boot performs all of those exactly as before.
        self._read_only = read_only
        self._workspace_root_policy = workspace_root_policy
        self._workspace_target_root_policy = workspace_target_root_policy
        self._storage: UISessionStorage = storage or InMemoryUISessionStorage()
        normalized_legacy_principal = legacy_principal_id.strip()
        self._legacy_principal_id = normalized_legacy_principal or DEFAULT_LEGACY_PRINCIPAL_ID
        legacy_aliases = {
            alias.strip()
            for alias in legacy_principal_aliases
            if isinstance(alias, str) and alias.strip()
        }
        legacy_aliases.add(DEFAULT_LEGACY_PRINCIPAL_ID)
        migration_subject = hashlib.sha256(self._legacy_principal_id.encode("utf-8")).hexdigest()[
            :16
        ]
        if not self._read_only:
            self._storage.migrate_principals_once(
                migration_id=f"owner-principal-v1:{migration_subject}",
                source_principal_ids=legacy_aliases,
                target_principal_id=self._legacy_principal_id,
            )
        self._sessions: dict[str, _SessionState] = {}
        self._folders: dict[str, _FolderState] = {}
        self._session_ttl_seconds = session_ttl_seconds
        self._max_sessions = max_sessions
        self._max_total_sessions = max_total_sessions
        self._max_folders = max_folders
        self._max_total_folders = max_total_folders
        self._max_messages_per_session = max_messages_per_session
        self._subscriber_queue_maxsize = (
            subscriber_queue_maxsize
            if subscriber_queue_maxsize > 0
            else DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE
        )
        self._max_subscribers_per_session = (
            max_subscribers_per_session
            if max_subscribers_per_session > 0
            else DEFAULT_MAX_SUBSCRIBERS_PER_SESSION
        )
        self._max_total_subscribers = (
            max_total_subscribers if max_total_subscribers > 0 else DEFAULT_MAX_TOTAL_SUBSCRIBERS
        )
        self._subscriber_drop_policy = (
            subscriber_drop_policy
            if subscriber_drop_policy in {"drop_newest", "coalesce_deltas"}
            else DEFAULT_SUBSCRIBER_DROP_POLICY
        )
        self._event_buffer_size = (
            event_buffer_size if event_buffer_size > 0 else DEFAULT_EVENT_BUFFER_SIZE
        )
        self._event_buffer_ttl_seconds = (
            event_buffer_ttl_seconds
            if event_buffer_ttl_seconds > 0
            else DEFAULT_EVENT_BUFFER_TTL_SECONDS
        )
        self._default_model_getter = default_model_getter
        self._on_session_pruned = on_session_pruned
        # The app passes one lock shared with the chat cancellation
        # registry plus its synchronous snapshot peek: snapshot
        # builders below read active_generation under this lock, in
        # the same section as run_stop and the rest of the workflow,
        # so no generation change can split the pair.
        self._lock = lock if lock is not None else asyncio.Lock()
        self._active_generation_provider = active_generation_provider
        # Explicit hub-instance epoch: sequences are only compared
        # inside one instance, so a restart (even with the host
        # clock moved backwards) never reissues a watermarked
        # (epoch, seq) pair to a still-open tab.
        self._generation_snapshot_epoch = uuid.uuid4().hex
        self._generation_snapshot_seq = 0
        self._generation_snapshot_by_session: dict[str, tuple[str, int]] = {}
        # E02-T04: фоновые задачи истечения pending decision по expires_at —
        # отмена run по второму дедлайну публикуется в SSE сразу, а не при
        # следующем GET сессии.
        self._decision_expiry_tasks: dict[str, asyncio.Task[None]] = {}
        self._restore_sessions()
        self._restore_folders()
        self._reconcile_session_folders()

    @property
    def read_only(self) -> bool:
        """Effects-disabled verification boot: restored state as-is."""
        return self._read_only

    @property
    def legacy_principal_id(self) -> str:
        """Owner principal id sessions are normalized against."""
        return self._legacy_principal_id

    def _generation_snapshot(
        self,
        session_id: str,
        run_stop: dict[str, JSONValue] | None = None,
    ) -> tuple[ActiveGenerationSnapshot | None | object, int | None, str | None]:
        """Live-generation fact + freshness sequence for a snapshot.

        Must be called with the hub lock held (every snapshot
        builder does): the provider is the registry's synchronous
        peek and the registry mutates under the same shared lock,
        so the fact cannot change between the workflow read and
        this one. The sequence versions the (active_generation,
        run_stop) pair for the session: it increments under the
        same lock whenever the pair changes, so it orders pair
        states across the HTTP and SSE channels -- a client that
        already applied a higher sequence must ignore an older
        pair whole, however late it was delivered. Rebuilding a
        snapshot of an unchanged pair keeps its sequence: a read
        must not mutate observable state. (_UNSET, None, None)
        when no provider is wired: the payload then carries no
        field and claims nothing. The epoch identifies this hub
        instance; clients compare sequences only within it, adopt
        a new epoch only from an authoritative (SSE/resync)
        snapshot, and retire the old one against late answers.
        """
        if self._active_generation_provider is None:
            return _UNSET, None, None
        active = self._active_generation_provider(session_id)
        signature = json.dumps([active, run_stop], sort_keys=True, default=str)
        cached = self._generation_snapshot_by_session.get(session_id)
        if cached is not None and cached[0] == signature:
            return active, cached[1], self._generation_snapshot_epoch
        self._generation_snapshot_seq += 1
        seq = self._generation_snapshot_seq
        self._generation_snapshot_by_session[session_id] = (signature, seq)
        return active, seq, self._generation_snapshot_epoch

    def _new_session_state(self, principal_id: str) -> _SessionState:
        state = _SessionState(principal_id=principal_id)
        selected = self._default_model_getter() if self._default_model_getter else None
        if selected is not None:
            state.model_provider, state.model_id = selected
        return state

    @staticmethod
    def _check_new_session_id(session_id: str) -> None:
        # Legacy unbound writes create a session for an absent id;
        # that creation obeys the same bound as get_or_create, so no
        # ingress installs an oversize id. Existing sessions (own
        # legacy oversize included) never reach this check.
        if len(session_id.strip()) > MAX_SESSION_ID_LENGTH:
            raise SessionIdTooLongError(f"session id exceeds {MAX_SESSION_ID_LENGTH} characters")

    def _check_session_admission_locked(self, principal_id: str) -> None:
        try:
            primary_id = (
                self._storage.get_primary_session(principal_id).session_id
                if isinstance(self._storage, SQLiteUISessionStorage)
                else None
            )
        except (PrimarySessionUnavailableError, sqlite3.Error) as exc:
            raise SessionCapacityError("Protected session capacity unavailable") from exc
        protected = sum(
            1
            for session_id, state in self._sessions.items()
            if state.principal_id == principal_id
            and (state.connected_pin is not None or session_id == primary_id)
        )
        if self._max_sessions > 0 and protected >= self._max_sessions:
            raise SessionCapacityError(
                "Protected session capacity exceeded; explicitly archive or redesignate first"
            )
        if self._max_total_sessions <= 0 or len(self._sessions) < self._max_total_sessions:
            return
        # Rotating within the caller's own quota keeps the total flat:
        # creating prunes the caller's oldest session, nobody else's.
        own = sum(1 for state in self._sessions.values() if state.principal_id == principal_id)
        if self._max_sessions > 0 and own >= self._max_sessions:
            return
        raise SessionCapacityError("session capacity exceeded")

    async def get_or_create_session(
        self, session_id: str | None, principal_id: str, *, connected_pin: ProjectPin | None = None
    ) -> str:
        normalized = session_id.strip() if session_id else ""
        normalized_principal = self._normalize_principal_id(principal_id)
        if connected_pin is not None and normalized:
            raise ValueError("A connected project requires a newly minted session")
        if self._read_only:
            # Read surfaces resolve through here; in the verification
            # boot they may only name an already-restored session.
            # Missing, foreign and unnamed are indistinguishable
            # (the caller maps PermissionError to 404 session_not_found).
            async with self._lock:
                state = self._sessions.get(normalized) if normalized else None
                if state is None or state.principal_id != normalized_principal:
                    raise PermissionError("session is not available read-only")
                return normalized
        async with self._lock:
            self._prune_sessions_locked(keep_session_id=normalized if normalized else None)
            if normalized:
                state = self._sessions.get(normalized)
                if state is None:
                    if len(normalized) > MAX_SESSION_ID_LENGTH:
                        raise SessionIdTooLongError(
                            f"session id exceeds {MAX_SESSION_ID_LENGTH} characters"
                        )
                    self._check_session_admission_locked(normalized_principal)
                    self._sessions[normalized] = self._new_session_state(normalized_principal)
                    if await self._persist_session_locked(normalized):
                        raise asyncio.CancelledError()
                    # Same post-create prune as the generated-id path:
                    # quota rotation must actually evict the caller's
                    # oldest session, or the global budget grows.
                    self._prune_sessions_locked(keep_session_id=normalized)
                elif state.principal_id != normalized_principal:
                    raise PermissionError("session belongs to another principal")
                return normalized
            self._check_session_admission_locked(normalized_principal)
            new_id = uuid.uuid4().hex
            while new_id in self._sessions:
                new_id = uuid.uuid4().hex
            self._sessions[new_id] = self._new_session_state(normalized_principal)
            self._sessions[new_id].connected_pin = connected_pin
            if await self._persist_session_locked(new_id):
                raise asyncio.CancelledError()
            self._prune_sessions_locked(keep_session_id=new_id)
            return new_id

    async def get_primary_session(self, principal_id: str) -> PrimarySessionState:
        if not isinstance(principal_id, str) or not principal_id.strip():
            raise PermissionError("Session unavailable")
        async with self._lock:
            if not isinstance(self._storage, SQLiteUISessionStorage):
                raise PrimarySessionUnavailableError("Primary session storage unavailable")
            return await asyncio.to_thread(
                self._storage.get_primary_session, self._normalize_principal_id(principal_id)
            )

    async def set_primary_session(
        self,
        principal_id: str,
        session_id: str | None,
        *,
        expected_revision: str | None,
        expected_target_history_revision: str | None,
    ) -> PrimarySessionState:
        if not isinstance(principal_id, str) or not principal_id.strip():
            raise PermissionError("Session unavailable")
        normalized = self._normalize_principal_id(principal_id)
        async with self._lock:
            if self._read_only or not isinstance(self._storage, SQLiteUISessionStorage):
                raise PrimarySessionUnavailableError("Primary session storage unavailable")
            state = self._sessions.get(session_id) if session_id is not None else None
            if session_id is not None and (
                state is None or state.principal_id != normalized or state.connected_pin is not None
            ):
                raise PermissionError("Session unavailable")
            if (
                state is not None and state.history_revision != expected_target_history_revision
            ) or (state is None and expected_target_history_revision is not None):
                raise PrimarySessionConflictError("Primary target changed")
            # No pin or execution state is touched. Store rechecks owner
            # and the currently observed transcript revision atomically.
            task = asyncio.create_task(
                asyncio.to_thread(
                    self._storage.set_primary_session,
                    normalized,
                    session_id,
                    expected_revision=expected_revision,
                    expected_transcript_revision=state.transcript_revision if state else None,
                )
            )
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                # A cancelled HTTP request has no authority to release
                # the hub lock while its designation is still committing.
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                task.result()
                raise

    async def create_session(
        self, principal_id: str, *, connected_pin: ProjectPin | None = None
    ) -> str:
        return await self.get_or_create_session(None, principal_id, connected_pin=connected_pin)

    def connected_project_pin_now(self, principal_id: str, session_id: str) -> ProjectPin | None:
        """Event-loop-only snapshot used by the trusted Agent composition root."""
        if not isinstance(principal_id, str) or not principal_id.strip():
            return None
        state = self._sessions.get(session_id)
        if state is None or state.principal_id != self._normalize_principal_id(principal_id):
            return None
        return state.connected_pin

    async def get_session_access(self, session_id: str, principal_id: str) -> SessionAccess:
        normalized_session = session_id.strip()
        normalized_principal = self._normalize_principal_id(principal_id)
        if not normalized_session:
            return "missing"
        async with self._lock:
            state = self._sessions.get(normalized_session)
            if state is None:
                return "missing"
            if state.principal_id != normalized_principal:
                return "forbidden"
            return "owned"

    async def get_plan_quota_lock(self, principal_id: str, provider: str) -> str | None:
        """Locked-at stamp for this principal's plan provider, or None."""
        normalized = self._normalize_principal_id(principal_id)
        return await asyncio.to_thread(self._storage.get_plan_quota_lock, normalized, provider)

    async def set_plan_quota_lock(self, principal_id: str, provider: str) -> None:
        """Persist a quota-exhausted proof for this principal+provider.

        No reset time is known or stored: the provider does not
        report one, so the lock stands until the user clears it
        explicitly after checking ChatGPT Usage.
        """
        if self._read_only:
            return
        normalized = self._normalize_principal_id(principal_id)
        locked_at = datetime.now(UTC).isoformat()
        await asyncio.to_thread(self._storage.set_plan_quota_lock, normalized, provider, locked_at)

    async def clear_plan_quota_lock(self, principal_id: str, provider: str) -> None:
        if self._read_only:
            return
        normalized = self._normalize_principal_id(principal_id)
        await asyncio.to_thread(self._storage.clear_plan_quota_lock, normalized, provider)

    async def find_owned_trace_session(
        self,
        trace_id: str,
        principal_id: str,
    ) -> str | None:
        normalized_trace = trace_id.strip()
        normalized_principal = self._normalize_principal_id(principal_id)
        if not normalized_trace:
            return None
        async with self._lock:
            for session_id, state in self._sessions.items():
                if state.principal_id != normalized_principal:
                    continue
                for message in state.messages:
                    if message.get("trace_id") == normalized_trace:
                        return session_id
        return None

    async def get_session_principal_id(self, session_id: str) -> str | None:
        normalized_session = session_id.strip()
        if not normalized_session:
            return None
        async with self._lock:
            state = self._sessions.get(normalized_session)
            return state.principal_id if state is not None else None

    async def delete_session(self, session_id: str) -> bool:
        normalized = session_id.strip()
        if not normalized:
            return False
        async with self._lock:
            if normalized not in self._sessions:
                return False
            self._drop_sessions_locked([normalized])
            return True

    async def allows_manual_git_mutation(
        self, session_id: str, principal_id: str, incarnation: str, root: Path
    ) -> bool:
        """One atomic policy + selected-root check immediately before a manual effect."""
        async with self._lock:
            state = self._sessions.get(session_id)
            if (
                state is None
                or state.principal_id != self._normalize_principal_id(principal_id)
                or state.incarnation_id != incarnation
                or state.policy_profile != "yolo"
                or state.mode == "plan"
            ):
                return False
            try:
                policy = self._workspace_root_policy
                selected = (
                    policy(state.principal_id, state.workspace_root)
                    if policy is not None
                    else state.workspace_root
                )
                return selected is not None and Path(selected).resolve() == root
            except (OSError, ValueError):
                return False

    async def capture_owned_session_incarnation(
        self,
        session_id: str,
        principal_id: str,
    ) -> str | None:
        """Opaque identity of the incarnation currently owned.

        A session id alone does not name an incarnation: import
        replace/merge-overwrite, prune and recreate install a
        successor under the same id. An operation that verified
        ownership and then awaited (request body, catalog fetch,
        terminal cleanup) must bind to the incarnation it
        verified, or the stale operation mutates the successor.
        Callers only pass the token back to incarnation-bound
        mutations; missing and foreign sessions capture ``None``
        identically (no existence oracle).
        """
        normalized_session = session_id.strip()
        normalized_principal = self._normalize_principal_id(principal_id)
        if not normalized_session:
            return None
        async with self._lock:
            state = self._sessions.get(normalized_session)
            if state is None or state.principal_id != normalized_principal:
                return None
            return state.incarnation_id

    async def capture_owned_session_lineage(self, session_id: str, principal_id: str) -> str | None:
        """Trusted internal recovery identity; never a grant or client/API token.

        Only durable storage provides it. The exact already-authorized principal
        is required again; never normalize an empty/alias caller into the owner.
        """
        if not isinstance(self._storage, SQLiteUISessionStorage) or self._read_only:
            return None
        if not principal_id or not session_id:
            return None
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None or state.principal_id != principal_id or state.lineage_id is None:
                return None
            # Revalidate against durable ownership and identity, never adopting a
            # replacement behind the live Hub state.
            durable = await asyncio.to_thread(
                self._storage.get_owned_session_lineage, session_id, principal_id
            )
            return durable if durable == state.lineage_id else None

    async def resolve_surviving_dialogue(
        self,
        references: DialogueReferences,
        *,
        principal_id: str,
        session_id: str,
        expected_current_transcript_cas: str,
        expected_incarnation: str | None = None,
    ) -> SurvivorDialogueProof:
        """Internal exact survivor proof; no public endpoint or model use."""
        checked_reference_digest(
            references,
            principal_id=principal_id,
            session_id=session_id,
            expected_current_transcript_cas=expected_current_transcript_cas,
        )
        if expected_incarnation is not None and (
            type(expected_incarnation) is not str
            or re.fullmatch(r"[0-9a-f]{32}", expected_incarnation) is None
        ):
            raise SurvivorReferenceError("malformed")
        if not isinstance(self._storage, SQLiteUISessionStorage):
            raise SurvivorReferenceError("unavailable")
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None or state.principal_id != principal_id:
                raise SurvivorReferenceError("unavailable")
            if state.lineage_id != references.session_lineage_id or (
                expected_incarnation is not None and expected_incarnation != state.incarnation_id
            ):
                raise SurvivorReferenceError("replaced")
            if state.transcript_revision != expected_current_transcript_cas:
                raise SurvivorReferenceError("stale")
            # Hold the existing mutation lock until this one read transaction
            # completes. A later write invalidates the returned CAS, not the
            # contents of its coherent proof. No state is changed here.
            return await asyncio.to_thread(
                self._storage.resolve_surviving_dialogue,
                references,
                principal_id=principal_id,
                session_id=session_id,
                expected_current_transcript_cas=expected_current_transcript_cas,
            )

    @staticmethod
    def _workspace_selection(state: _SessionState) -> tuple[str, str, str, str]:
        return (
            state.incarnation_id,
            state.workspace_selection_revision,
            state.security_revision,
            state.mode,
        )

    async def capture_owned_workspace_selection(
        self, session_id: str, principal_id: str
    ) -> tuple[str, str, str, str] | None:
        """Opaque root/mode/security selection CAS scoped to the current session."""
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None or state.principal_id != self._normalize_principal_id(principal_id):
                return None
            return self._workspace_selection(state)

    async def capture_owned_bounded_auto_state(
        self,
        scope: RunScope,
        *,
        expected_incarnation: str,
        registry: ChatCancellationRegistry,
        generation: ActiveChatGeneration,
    ) -> BoundedAutoHubState | None:
        """One coherent Hub + exact live generation read, no callbacks or writes.

        Current terminal decision identity is observed, not an approval grant.
        No assertion about a decision which changed and returned between reads.
        """
        async with self._lock:
            return self._capture_bounded_auto_state_locked(
                scope,
                expected_incarnation=expected_incarnation,
                registry=registry,
                generation=generation,
            )

    def _capture_bounded_auto_state_locked(
        self,
        scope: RunScope,
        *,
        expected_incarnation: str,
        registry: ChatCancellationRegistry,
        generation: ActiveChatGeneration,
    ) -> BoundedAutoHubState | None:
        if (
            type(scope) is not RunScope
            or type(registry) is not ChatCancellationRegistry
            or type(generation) is not ActiveChatGeneration
        ):
            return None
        state = self._sessions.get(scope.session_id)
        if (
            self._read_only
            or state is None
            or state.principal_id != scope.principal_id
            or state.incarnation_id != expected_incarnation
            or generation.session_id != scope.session_id
            or not registry.matches_live_locked(generation, caller_lock=self._lock)
            or state.mode != "auto"
            or state.connected_pin is not None
            or not state.model_provider
            or not state.model_id
            or not state.lineage_id
            or not state.transcript_revision
            or state.policy_profile not in {"sandbox", "index"}
            or state.active_plan is not None
            or state.active_task is not None
        ):
            return None
        decision = state.decision_packet
        terminal_decision = None
        if decision is not None:
            decision_id, status = decision.get("id"), decision.get("status")
            if (
                not isinstance(decision_id, str)
                or not decision_id
                or state.last_decision_id != decision_id
                or not isinstance(status, str)
                or status not in {"resolved", "rejected", "expired", "cancelled"}
            ):
                return None
            terminal_decision = (decision_id, status)
        elif state.last_decision_id is not None:
            return None
        tools = self._normalize_tools_state(state.tools_state)
        options = bounded_route_options(state.route_options)
        return BoundedAutoHubState(
            scope=scope,
            incarnation=state.incarnation_id,
            workspace_selection=self._workspace_selection(state),
            history_revision=state.history_revision,
            transcript_revision=state.transcript_revision,
            lineage_id=state.lineage_id,
            provider=state.model_provider,
            model=state.model_id,
            route_options_digest=sha256_hex(
                json.dumps(
                    options,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                )
            ),
            selected_root=state.workspace_root,
            profile=state.policy_profile,
            tools_override=tuple(sorted(tools.items())) if tools is not None else None,
            terminal_decision=terminal_decision,
        )

    async def run_if_incarnation_current(
        self,
        session_id: str,
        principal_id: str,
        expected_incarnation: str,
        action: Callable[[], _ActionResult],
        *,
        expected_workspace_selection: tuple[str, str, str, str] | None = None,
    ) -> _ActionResult:
        """Run a synchronous action iff the incarnation is current.

        The check and the action share the hub lock section, so a
        successor installed by import (which takes the same lock)
        either lands first -- and the action never runs -- or after
        the action committed. This binds id-addressed synchronous
        effects that live outside the hub (a generation/plan cancel
        token in a registry sharing this lock, or a sync registry
        signal) to the incarnation whose ownership was verified.
        A same-principal successor raises
        :class:`SessionReplacedError`; a foreign or absent one
        raises ``KeyError`` (missing, no existence oracle). The
        action must not await or take the hub lock.
        """
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError(session_id)
            if (
                expected_workspace_selection is not None
                and self._workspace_selection(state) != expected_workspace_selection
            ):
                from shared.workspace_binding import WorkspaceConflict

                raise WorkspaceConflict("workspace target selection changed")
            return action()

    async def _auto_source_digest_locked(
        self,
        state: _SessionState,
        session_id: str,
        message_id: str,
        run_identity: tuple[str, str],
        *,
        expected_source: dict[str, JSONValue] | None = None,
    ) -> tuple[str, ResolvedAutoGoal | None]:
        """Exact owned original at the current Hub/SQLite transcript revision.

        Scope lineage stays inside the digest; it is not exported to decisions.
        The in-memory backend can prove only the current live incarnation.
        """
        fields = (
            "message_id",
            "lane",
            "role",
            "content",
            "created_at",
            "trace_id",
            "parent_user_message_id",
            "attachments",
        )
        users = [
            message
            for message in state.messages
            if message.get("role") == "user" and message.get("lane") == "chat"
        ]
        if not users or users[-1].get("message_id") != message_id:
            raise MessageHistoryConflictError("Auto source unavailable")
        current = users[-1]
        if isinstance(self._storage, SQLiteUISessionStorage):
            if not state.lineage_id or not state.transcript_revision:
                raise MessageHistoryConflictError("Auto source unavailable")
            try:
                original = await asyncio.to_thread(
                    self._storage.find_original_message,
                    session_id,
                    state.principal_id,
                    message_id,
                    expected_transcript_revision=state.transcript_revision,
                    expected_lineage=state.lineage_id,
                )
            except (
                PermissionError,
                ValueError,
                TranscriptMessageErasedError,
                sqlite3.Error,
            ) as exc:
                raise MessageHistoryConflictError("Auto source unavailable") from exc
            if original is None or any(original.get(k) != current.get(k) for k in fields):
                raise MessageHistoryConflictError("Auto source unavailable")
            lineage = state.lineage_id
        elif isinstance(self._storage, InMemoryUISessionStorage):
            original = current
            lineage = state.incarnation_id
        else:
            raise MessageHistoryConflictError("Auto source unavailable")
        if expected_source is not None and any(
            expected_source.get(k) != original.get(k) for k in fields
        ):
            raise MessageHistoryConflictError("Auto source unavailable")
        if (
            original.get("role") != "user"
            or original.get("lane") != "chat"
            or original.get("parent_user_message_id") is not None
        ):
            raise MessageHistoryConflictError("Auto source unavailable")
        digest = hashlib.sha256(
            json.dumps(
                [
                    "auto-approval-original-v1",
                    state.principal_id,
                    session_id,
                    lineage,
                    run_identity,
                    {k: original.get(k) for k in fields},
                    original.get("seq"),
                ],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        content = original.get("content")
        proof = None
        if (
            isinstance(self._storage, SQLiteUISessionStorage)
            and original.get("attachments") == []
            and isinstance(content, str)
            and content
            and content == content.strip()
            and len(content) <= 16384
        ):
            proof = ResolvedAutoGoal(AutoGoalReference(digest, sha256_hex(content)), content)
        return digest, proof

    async def capture_auto_approval_source(
        self,
        session_id: str,
        principal_id: str,
        expected_incarnation: str,
        expected_source: dict[str, JSONValue],
        run_identity: tuple[str, str],
    ) -> str:
        """Capture digest only of the exact user original from the paused request."""
        message_id = expected_source.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            raise MessageHistoryConflictError("Auto source unavailable")
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id),
                principal_id,
                expected_incarnation,
            )
            if state is None:
                raise KeyError(session_id)
            digest, _ = await self._auto_source_digest_locked(
                state,
                session_id,
                message_id,
                run_identity,
                expected_source=expected_source,
            )
            return digest

    async def capture_auto_goal_reference(
        self,
        session_id: str,
        principal_id: str,
        expected_incarnation: str,
        expected_source: dict[str, JSONValue],
        run_identity: tuple[str, str],
        *,
        stream_id: str | None = None,
    ) -> AutoGoalReference | None:
        """Optional v3 pause qualification: durable exact text-only original."""
        if not isinstance(self._storage, SQLiteUISessionStorage):
            return None
        message_id = expected_source.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            raise MessageHistoryConflictError("Auto source unavailable")
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id),
                principal_id,
                expected_incarnation,
            )
            if state is None:
                raise KeyError(session_id)
            _, proof = await self._auto_source_digest_locked(
                state,
                session_id,
                message_id,
                run_identity,
                expected_source=expected_source,
            )
            if proof is not None and stream_id is not None:
                await self._set_auto_current_locked(
                    state,
                    session_id,
                    message_id,
                    proof.reference.source_digest,
                    run_identity,
                    stream_id,
                    existing_only=False,
                )
                _, confirmed = await self._auto_source_digest_locked(
                    state,
                    session_id,
                    message_id,
                    run_identity,
                    expected_source=expected_source,
                )
                if confirmed != proof:
                    raise MessageHistoryConflictError("Auto source unavailable")
            return proof.reference if proof is not None else None

    async def _set_auto_current_locked(
        self,
        state: _SessionState,
        session_id: str,
        message_id: str,
        source_digest: str,
        run_identity: tuple[str, str],
        stream_id: str,
        *,
        existing_only: bool,
    ) -> None:
        """Best-effort readback pointer, bound to the exact live generation and CAS."""
        if (
            not isinstance(self._storage, SQLiteUISessionStorage)
            or not state.lineage_id
            or not state.transcript_revision
            or state.mode != "auto"
            or self._active_generation_provider is None
        ):
            return
        live = self._active_generation_provider(session_id)
        if (
            not isinstance(live, dict)
            or live.get("stream_id") != stream_id
            or live.get("cancelling") is not False
        ):
            return
        try:
            current = await asyncio.to_thread(
                self._storage.read_auto_current_pointer,
                session_id,
                state.principal_id,
                expected_lineage=state.lineage_id,
                expected_transcript_revision=state.transcript_revision,
            )
            if existing_only and (
                current is None
                or current.ambiguous
                or (current.run_id, current.attempt_id, current.message_id, current.source_digest)
                != (*run_identity, message_id, source_digest)
            ):
                return
            if (
                current is not None
                and current.stream_id == stream_id
                and (
                    current.ambiguous
                    or (
                        current.run_id,
                        current.attempt_id,
                        current.message_id,
                        current.source_digest,
                    )
                    != (*run_identity, message_id, source_digest)
                )
            ):
                # Contradictory claims for the same generation carry no new
                # identity. Keep its exact mapping but mark readback unknown;
                # an older callback never overwrites or clears a newer Run.
                if not current.ambiguous:
                    await asyncio.to_thread(
                        self._storage.write_auto_current_pointer,
                        session_id,
                        state.principal_id,
                        replace(current, revision=uuid.uuid4().hex, ambiguous=True),
                        expected_revision=current.revision,
                        expected_transcript_revision=state.transcript_revision,
                    )
                return
            pointer = AutoCurrentRunPointer(
                uuid.uuid4().hex,
                state.lineage_id,
                *run_identity,
                message_id,
                source_digest,
                stream_id,
            )
            await asyncio.to_thread(
                self._storage.write_auto_current_pointer,
                session_id,
                state.principal_id,
                pointer,
                expected_revision=current.revision if current is not None else None,
                expected_transcript_revision=state.transcript_revision,
            )
        except (
            ValueError,
            PermissionError,
            TranscriptMessageErasedError,
            sqlite3.Error,
            RecursionError,
        ):
            # Unavailable readback must not create or revoke runtime authority.
            return

    async def clear_auto_current_pointer(
        self,
        session_id: str,
        principal_id: str,
        expected_incarnation: str,
        run_identity: tuple[str, str],
        stream_id: str,
    ) -> None:
        async with self._lock:
            state = self._sessions.get(session_id)
            if (
                state is None
                or state.principal_id != principal_id
                or state.incarnation_id != expected_incarnation
                or not state.lineage_id
                or not isinstance(self._storage, SQLiteUISessionStorage)
            ):
                return
            try:
                await asyncio.to_thread(
                    self._storage.clear_auto_current_pointer,
                    session_id,
                    principal_id,
                    expected_lineage=state.lineage_id,
                    run_id=run_identity[0],
                    attempt_id=run_identity[1],
                    stream_id=stream_id,
                )
            except (ValueError, PermissionError, sqlite3.Error, RecursionError):
                return

    async def clear_terminal_auto_pointer(
        self,
        session_id: str,
        principal_id: str,
        expected_incarnation: str,
        settled: TaskRun,
    ) -> None:
        """Clear only exact already-proven terminal Run; never a decision-only STOP."""
        if settled.scope != RunScope(principal_id, session_id) or settled.state not in {
            RunState.RESULT_SUBMITTED,
            RunState.ACCEPTED,
            RunState.COMPLETED,
            RunState.ABORTED,
        }:
            return
        async with self._lock:
            state = self._sessions.get(session_id)
            if (
                state is None
                or state.principal_id != principal_id
                or state.incarnation_id != expected_incarnation
                or not state.lineage_id
                or not isinstance(self._storage, SQLiteUISessionStorage)
            ):
                return
            try:
                pointer = await asyncio.to_thread(
                    self._storage.read_auto_current_pointer,
                    session_id,
                    principal_id,
                    expected_lineage=state.lineage_id,
                    expected_transcript_revision=state.transcript_revision,
                )
                if pointer is not None and (pointer.run_id, pointer.attempt_id) == (
                    settled.task_run_id,
                    settled.attempt_id,
                ):
                    await asyncio.to_thread(
                        self._storage.clear_auto_current_pointer,
                        session_id,
                        principal_id,
                        expected_lineage=state.lineage_id,
                        run_id=pointer.run_id,
                        attempt_id=pointer.attempt_id,
                        stream_id=pointer.stream_id,
                    )
            except (ValueError, PermissionError, sqlite3.Error, RecursionError):
                return

    async def read_auto_current_task(
        self,
        session_id: str,
        principal_id: str,
        expected_incarnation: str,
        read_run: Callable[[RunScope, str, str, str], dict[str, JSONValue] | None],
    ) -> dict[str, JSONValue] | None:
        """Read exact current Auto correlation; unknown is not a permission or progress claim."""
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError(session_id)
            if state.mode != "auto":
                return None
            live = (
                self._active_generation_provider(session_id)
                if self._active_generation_provider is not None
                else None
            )
            unknown: dict[str, JSONValue] | None = (
                {"availability": "unknown"}
                if isinstance(live, dict) or auto_run_active(state.auto_state)
                else None
            )
            if (
                not isinstance(self._storage, SQLiteUISessionStorage)
                or not state.lineage_id
                or not state.transcript_revision
            ):
                return unknown
            try:
                pointer = await asyncio.to_thread(
                    self._storage.read_auto_current_pointer,
                    session_id,
                    principal_id,
                    expected_lineage=state.lineage_id,
                    expected_transcript_revision=state.transcript_revision,
                )
                if pointer is None:
                    return unknown
                if isinstance(live, dict) and live.get("stream_id") != pointer.stream_id:
                    return {"availability": "unknown"}
                result = await asyncio.to_thread(
                    read_run,
                    RunScope(principal_id, session_id),
                    pointer.run_id,
                    pointer.attempt_id,
                    pointer.source_digest,
                )
                if result is None:
                    return None  # canonical terminal/non-active; never resurrect a pointer
                if pointer.ambiguous:
                    return {"availability": "unknown"}
                digest, proof = await self._auto_source_digest_locked(
                    state,
                    session_id,
                    pointer.message_id,
                    (pointer.run_id, pointer.attempt_id),
                )
                if digest != pointer.source_digest or proof is None:
                    return {"availability": "unknown"}
                confirmed_run = await asyncio.to_thread(
                    read_run,
                    RunScope(principal_id, session_id),
                    pointer.run_id,
                    pointer.attempt_id,
                    pointer.source_digest,
                )
                if confirmed_run is None:
                    return None
                if confirmed_run != result:
                    return {"availability": "unknown"}
                confirmed_digest, confirmed_proof = await self._auto_source_digest_locked(
                    state,
                    session_id,
                    pointer.message_id,
                    (pointer.run_id, pointer.attempt_id),
                )
                if confirmed_digest != digest or confirmed_proof != proof:
                    return {"availability": "unknown"}
            except (LookupError, RuntimeError, ValueError, sqlite3.Error, RecursionError):
                return {"availability": "unknown"}
            decision = state.decision_packet
            context = decision.get("context") if isinstance(decision, dict) else None
            resume = context.get("resume_payload") if isinstance(context, dict) else None
            waiting = (
                result.get("pause_pending") is True
                and isinstance(decision, dict)
                and decision.get("status") == "pending"
                and isinstance(context, dict)
                and context.get("source_endpoint") == "chat.tool_continue"
                and isinstance(resume, dict)
                and resume.get("durable_run_id") == pointer.run_id
                and resume.get("auto_source_digest") == pointer.source_digest
            )
            activity = "unknown"
            if result.get("stop_requested") is True:
                activity = "stop_requested"
            elif isinstance(live, dict):
                activity = "cancelling" if live.get("cancelling") is True else "generation_active"
            elif waiting:
                activity = "waiting_approval"
            elif result.get("run_state") == "recovery_required":
                activity = "recovery_required"
            result.pop("pause_pending", None)
            if not waiting:
                result["recorded_limits"] = None  # not a live budget fact
            return {
                "availability": "verified",
                "activity": activity,
                "goal": proof.text,
                "stream_id": live.get("stream_id") if isinstance(live, dict) else None,
                "decision_id": decision.get("id")
                if waiting and isinstance(decision, dict)
                else None,
                **result,
            }

    async def claim_auto_approval_source(
        self,
        session_id: str,
        principal_id: str,
        expected_incarnation: str,
        message_id: str,
        expected_digest: str,
        run_identity: tuple[str, str],
        action: Callable[[ResolvedAutoGoal | None], _ActionResult],
        *,
        stream_id: str | None = None,
    ) -> _ActionResult:
        """Linearize source validation and the existing synchronous worker enqueue.

        No provider, tool, or awaited worker runs under the Hub lock. The
        existing Run approval/STOP claim still governs actual dispatch.
        """
        if re.fullmatch(r"[0-9a-f]{64}", expected_digest) is None:
            raise MessageHistoryConflictError("Auto source unavailable")
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id),
                principal_id,
                expected_incarnation,
            )
            if state is None:
                raise KeyError(session_id)
            digest, proof = await self._auto_source_digest_locked(
                state, session_id, message_id, run_identity
            )
            if digest != expected_digest:
                raise MessageHistoryConflictError("Auto source unavailable")
            if proof is not None and stream_id is not None:
                await self._set_auto_current_locked(
                    state,
                    session_id,
                    message_id,
                    digest,
                    run_identity,
                    stream_id,
                    existing_only=True,
                )
                current_digest, current_proof = await self._auto_source_digest_locked(
                    state,
                    session_id,
                    message_id,
                    run_identity,
                )
                if current_digest != digest or current_proof != proof:
                    raise MessageHistoryConflictError("Auto source unavailable")
            return action(proof)

    async def delete_owned_session_incarnation(
        self,
        session_id: str,
        principal_id: str,
        expected_incarnation: str,
    ) -> Literal["deleted", "missing", "replaced"]:
        """Drop the session only if it is still the captured one.

        ``replaced`` is reported only when the successor belongs
        to the same principal: a successor owned by another
        principal (or no session at all) reads ``missing``, so
        the refusal is not an existence oracle across principals.
        Nothing is cleared on refusal -- in particular the
        successor's decision-expiry task is not cancelled.
        """
        normalized_session = session_id.strip()
        normalized_principal = self._normalize_principal_id(principal_id)
        if not normalized_session:
            return "missing"
        async with self._lock:
            state = self._sessions.get(normalized_session)
            if state is None or state.principal_id != normalized_principal:
                return "missing"
            if state.incarnation_id != expected_incarnation:
                return "replaced"
            self._drop_sessions_locked([normalized_session])
            return "deleted"

    def _check_incarnation_locked(
        self,
        state: _SessionState | None,
        principal_id: str | None,
        expected_incarnation: str | None,
    ) -> _SessionState | None:
        """Resolve a mutation target under the hub lock.

        Without an expected incarnation the legacy id-only
        behaviour is kept (internal callers). With one, the
        mutation is bound to the incarnation whose ownership
        was verified: a same-principal successor raises
        :class:`SessionReplacedError`, a foreign or absent
        successor returns ``None`` (missing, no oracle).
        """
        if expected_incarnation is None:
            return state
        if state is None:
            return None
        normalized_principal = self._normalize_principal_id(principal_id or "")
        if state.principal_id != normalized_principal:
            return None
        if state.incarnation_id != expected_incarnation:
            raise SessionReplacedError("session replaced by a newer incarnation")
        return state

    def _messages_for_lane(
        self,
        messages: list[dict[str, JSONValue]],
        *,
        lane: MessageLane,
    ) -> list[dict[str, JSONValue]]:
        normalized_lane = _normalize_message_lane(lane)
        filtered: list[dict[str, JSONValue]] = []
        for message in messages:
            message_lane = _normalize_message_lane(message.get("lane"), default="chat")
            if message_lane != normalized_lane:
                continue
            # "seq" is an internal storage ordering key (v2); it never
            # leaves the server. It is stripped here so the wire format and
            # the expected-history comparison in _append_message are
            # unchanged.
            item = dict(message)
            item.pop("seq", None)
            filtered.append(item)
        return filtered

    def _session_lane_stats(
        self,
        messages: list[dict[str, JSONValue]],
    ) -> tuple[int, int, MessageLane | None]:
        chat_count = 0
        workspace_count = 0
        last_lane: MessageLane | None = None
        for message in messages:
            message_lane = _normalize_message_lane(message.get("lane"), default="chat")
            if message_lane == "workspace":
                workspace_count += 1
                last_lane = "workspace"
            else:
                chat_count += 1
                last_lane = "chat"
        return chat_count, workspace_count, last_lane

    async def get_messages(
        self,
        session_id: str,
        *,
        lane: MessageLane = "chat",
    ) -> list[dict[str, JSONValue]]:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return []
            return self._messages_for_lane(state.messages, lane=lane)

    async def get_session_history(
        self,
        session_id: str,
        *,
        lane: MessageLane = "chat",
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> SessionHistory | None:
        async with self._lock:
            # Bound read: a successor installed after ownership was
            # verified refuses typed (same principal) or as missing
            # (foreign/absent, no oracle) instead of serving its
            # history to the stale caller.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return None
            return SessionHistory(
                self._messages_for_lane(state.messages, lane=lane), state.history_revision
            )

    async def assert_replay_not_erased(
        self,
        session_id: str,
        message_ids: set[str],
        *,
        principal_id: str,
        expected_incarnation: str,
    ) -> None:
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError("session not found")
            if isinstance(self._storage, SQLiteUISessionStorage):
                try:
                    await asyncio.to_thread(
                        self._storage.assert_replay_not_erased,
                        session_id,
                        state.principal_id,
                        message_ids,
                        expected_transcript_revision=state.transcript_revision,
                    )
                except ValueError as exc:
                    raise MessageHistoryConflictError("Transcript history changed") from exc

    async def get_original_history_page(
        self,
        session_id: str,
        *,
        principal_id: str,
        expected_incarnation: str,
        lane: MessageLane = "chat",
        after_seq: int = 0,
        limit: int = 100,
        continuation_revision: str | None = None,
    ) -> OriginalHistoryPage | None:
        """Owner-bound, bounded durable history read; never part of model history.

        The caller must pass the returned revision on subsequent pages.
        New writes or incarnation replacement require restarting the read.
        The HTTP route uses the same scoped continuation semantics.
        """
        if (
            not isinstance(expected_incarnation, str)
            or not expected_incarnation
            or not isinstance(principal_id, str)
            or not principal_id.strip()
        ):
            return None
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return None
            if not isinstance(self._storage, SQLiteUISessionStorage):
                raise DurableHistoryUnavailableError("Durable transcript storage unavailable")
            if after_seq != 0 and continuation_revision != state.transcript_revision:
                raise MessageHistoryConflictError("Transcript history changed")
            try:
                return await asyncio.to_thread(
                    self._storage.get_original_history_page,
                    session_id,
                    state.principal_id,
                    lane=lane,
                    after_seq=after_seq,
                    limit=limit,
                    expected_transcript_revision=state.transcript_revision,
                )
            except PermissionError:
                return None
            except TranscriptRevisionConflictError as exc:
                raise MessageHistoryConflictError("Transcript history changed") from exc

    async def get_chat_thread(self, session_id: str) -> ChatThread | None:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return None
            workspace_session_id = session_id if state.workspace_root is not None else None
            return ChatThread(
                thread_id=session_id,
                model_provider=state.model_provider,
                model_id=state.model_id,
                messages=legacy_messages_for_lane(state.messages, lane="chat"),
                workspace_session_id=workspace_session_id,
            )

    async def get_workspace_session_domain(
        self,
        session_id: str,
    ) -> WorkspaceSession | None:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return None
            return WorkspaceSession(
                session_id=session_id,
                root=state.workspace_root,
                policy_profile=state.policy_profile,
                mode=normalize_session_mode(state.mode),
                messages=legacy_messages_for_lane(state.messages, lane="workspace"),
                active_plan=dict(state.active_plan) if state.active_plan is not None else None,
                active_task=dict(state.active_task) if state.active_task is not None else None,
                auto_state=dict(state.auto_state) if state.auto_state is not None else None,
            )

    async def get_session_output(
        self,
        session_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, str | None] | None:
        async with self._lock:
            # Bound read: see get_session_history.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return None
            return {
                "content": state.output_text,
                "updated_at": state.output_updated_at,
            }

    async def set_session_output(
        self,
        session_id: str,
        content: str | None,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> None:
        next_content = _bounded_session_output(content)
        async with self._lock:
            # Bound write: a successor installed after admission
            # refuses typed (same principal) or as missing
            # (foreign/absent) instead of receiving the stale
            # output, and an absent id is not recreated.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                self._check_new_session_id(session_id)
                state = _SessionState()
                self._sessions[session_id] = state
            if state.output_text == next_content:
                return
            state.output_text = next_content
            state.output_updated_at = _utc_iso_now() if next_content is not None else None
            state.updated_at = _utc_iso_now()
            if await self._persist_session_locked(session_id):
                raise asyncio.CancelledError()
            self._prune_sessions_locked(keep_session_id=session_id)

    async def get_session_files(
        self,
        session_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> list[str] | None:
        async with self._lock:
            # Bound read: see get_session_history.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return None
            return list(state.files)

    async def merge_session_files(
        self,
        session_id: str,
        paths: list[str],
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> list[str]:
        normalized: list[str] = []
        for item in paths:
            path = item.strip()
            if path:
                normalized.append(path)
        if not normalized:
            async with self._lock:
                state = self._check_incarnation_locked(
                    self._sessions.get(session_id), principal_id, expected_incarnation
                )
                if state is None and expected_incarnation is not None:
                    raise KeyError("session not found")
                return list(state.files) if state is not None else []
        async with self._lock:
            # Bound merge: see set_session_output.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                self._check_new_session_id(session_id)
                state = _SessionState()
                self._sessions[session_id] = state
            # Retention bound: newest win (a re-merged path counts
            # as newest), oldest evict; oversize paths never record.
            merged = _bounded_session_files([*state.files, *normalized])
            if merged == list(state.files):
                return list(state.files)
            state.files = merged
            state.updated_at = _utc_iso_now()
            if await self._persist_session_locked(session_id):
                raise asyncio.CancelledError()
            self._prune_sessions_locked(keep_session_id=session_id)
            return list(state.files)

    async def get_session_artifacts(
        self,
        session_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> list[dict[str, JSONValue]] | None:
        async with self._lock:
            # Bound read: see get_session_history.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return None
            # Normalized at ingress (append/import/restore); copy only.
            return [dict(item) for item in state.artifacts]

    async def append_session_artifact(
        self,
        session_id: str,
        artifact: dict[str, JSONValue],
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue]:
        """Deliver one output artifact exactly once per identity/version.

        Same id + same content digest is a redelivery of the same final:
        the stored record returns unchanged and no second event is
        published, so a replay/retry cannot duplicate the artifact in a
        second tab. Same id with new content is the next version of that
        identity (monotonic, hub-assigned on equal version); a stale
        lower-version replay never rolls it back. Retention keeps the
        newest MAX_ARTIFACTS_PER_SESSION records and publishes
        artifacts.removed for trimmed ids; a trimmed id leaves a
        bounded tombstone (id+version+digest), so replaying the evicted
        delivery is suppressed -- it returns the tombstone marked
        removed, publishes nothing and evicts nothing -- while genuinely
        newer content under the same id is adopted and retires the
        tombstone. Both events are must-deliver:
        an open second tab sees the final artifact without a reload, and
        overflow forces resync instead of silently dropping it.
        """
        incoming = normalize_artifact(artifact)
        if incoming is None:
            raise ValueError("artifact requires id, kind=output and content")
        events: list[dict[str, JSONValue]] = []
        cancelled = False
        subscribers: list[_SubscriberState] = []
        async with self._lock:
            # Bound delivery: a successor installed after admission
            # refuses typed/missing instead of receiving (and
            # publishing) the stale artifact; absent is not
            # recreated.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                self._check_new_session_id(session_id)
                state = _SessionState()
                self._sessions[session_id] = state
            previous_artifacts = state.artifacts
            previous_tombstones = state.artifact_tombstones
            current = list(previous_artifacts)
            next_tombstones = list(previous_tombstones)
            existing = next(
                (item for item in current if item["id"] == incoming["id"]),
                None,
            )
            if existing is not None:
                merged, changed = merge_artifact(existing, incoming)
                if not changed:
                    return dict(existing)
                delivered = merged
                next_artifacts = [item for item in current if item["id"] != incoming["id"]] + [
                    merged
                ]
            else:
                tombstone = next(
                    (item for item in next_tombstones if item["id"] == incoming["id"]),
                    None,
                )
                if tombstone is not None:
                    accepted_record, accepted = merge_against_tombstone(tombstone, incoming)
                    if not accepted or accepted_record is None:
                        return {**tombstone, "removed": True}
                    delivered = accepted_record
                    next_tombstones = [
                        item for item in next_tombstones if item["id"] != incoming["id"]
                    ]
                else:
                    delivered = incoming
                next_artifacts = [*current, delivered]
            trimmed_ids: list[JSONValue] = []
            next_artifacts, trimmed = trim_artifact_retention(next_artifacts)
            if trimmed:
                trimmed_ids = [item["id"] for item in trimmed]
                next_tombstones = merge_artifact_tombstones(next_tombstones, trimmed)
            state.artifacts = next_artifacts
            state.artifact_tombstones = next_tombstones
            state.updated_at = _utc_iso_now()
            try:
                cancelled = await self._persist_session_state_locked_uninterruptible(
                    session_id, state
                )
            except Exception:
                # Roll back: an unpersisted artifact must not satisfy the
                # idempotent-append check on retry, or the retry would
                # report success without persisting or publishing. The
                # tombstones roll back with it: an unpersisted eviction
                # must not suppress the retry either.
                state.artifacts = previous_artifacts
                state.artifact_tombstones = previous_tombstones
                raise
            self._prune_sessions_locked(keep_session_id=session_id)
            subscribers = list(state.subscribers.values())
            append_event = self._build_event(
                "artifact.append",
                {
                    "session_id": session_id,
                    "lane": "chat",
                    "artifact": dict(delivered),
                },
            )
            self._append_event_record_locked(state, append_event)
            events.append(append_event)
            if trimmed_ids:
                removed_event = self._build_event(
                    "artifacts.removed",
                    {
                        "session_id": session_id,
                        "lane": "chat",
                        "artifact_ids": trimmed_ids,
                    },
                )
                self._append_event_record_locked(state, removed_event)
                events.append(removed_event)
        for event in events:
            self._publish_to_subscribers(subscribers, event)
        if cancelled:
            # Persisted and published; only now propagate cancellation,
            # or subscribers miss the final and a retry hits the
            # idempotent early return without ever publishing it.
            raise asyncio.CancelledError()
        return dict(delivered)

    async def list_sessions(self, principal_id: str) -> list[SessionListItem]:
        normalized_principal = self._normalize_principal_id(principal_id)
        async with self._lock:
            self._prune_sessions_locked()
            items: list[_SessionListSortableItem] = []
            for session_id, state in self._sessions.items():
                if state.principal_id != normalized_principal:
                    continue
                chat_count, workspace_count, last_lane = self._session_lane_stats(state.messages)
                chat_messages = self._messages_for_lane(state.messages, lane="chat")
                title = state.title_override or self._build_session_title(chat_messages)
                items.append(
                    {
                        "session_id": session_id,
                        "title": title,
                        "created_at": state.created_at,
                        # _parse_session_timestamp brings naive and
                        # aware stamps to one UTC basis (a canonicalized
                        # oversize stamp is aware, a bounded legacy one
                        # may be naive) and maps garbage to epoch, so
                        # sorting never mixes the two or crashes.
                        "updated_at": self._parse_session_timestamp(state.updated_at),
                        "message_count": chat_count,
                        "chat_message_count": chat_count,
                        "workspace_message_count": workspace_count,
                        "last_message_lane": last_lane,
                        "title_override": state.title_override,
                        "folder_id": state.folder_id,
                    },
                )
            items.sort(key=lambda item: item["updated_at"], reverse=True)
            return [
                {
                    "session_id": item["session_id"],
                    "title": item["title"],
                    "created_at": item["created_at"],
                    "updated_at": item["updated_at"].isoformat(),
                    "message_count": item["message_count"],
                    "chat_message_count": item["chat_message_count"],
                    "workspace_message_count": item["workspace_message_count"],
                    "last_message_lane": item["last_message_lane"],
                    "title_override": item["title_override"],
                    "folder_id": item["folder_id"],
                }
                for item in items
            ]

    async def list_folders(self, principal_id: str) -> list[dict[str, JSONValue]]:
        normalized_principal = self._normalize_principal_id(principal_id)
        async with self._lock:
            items: list[dict[str, JSONValue]] = []
            for folder_id, state in self._folders.items():
                if state.principal_id != normalized_principal:
                    continue
                items.append(
                    {
                        "folder_id": folder_id,
                        "name": state.name,
                        "created_at": state.created_at,
                        "updated_at": state.updated_at,
                    },
                )
            # Sort by instant, not lexicographically: a canonicalized
            # oversize stamp is UTC while a bounded legacy one may
            # carry another offset, and string order would invert them.
            items.sort(
                key=lambda item: self._parse_session_timestamp(str(item["updated_at"])),
                reverse=True,
            )
            return items

    def _raise_if_read_only(self) -> None:
        if self._read_only:
            # Second line behind the HTTP effects gate, same as the
            # session persist funnel: a folder mutation in the
            # verification boot fails closed instead of writing
            # restored state.
            raise RuntimeError("UI hub is read-only (effects disabled)")

    @staticmethod
    def _folder_payload(folder_id: str, state: _FolderState) -> dict[str, JSONValue]:
        return {
            "folder_id": folder_id,
            "name": state.name,
            "created_at": state.created_at,
            "updated_at": state.updated_at,
        }

    async def create_folder(self, name: str, principal_id: str) -> dict[str, JSONValue]:
        self._raise_if_read_only()
        normalized = name.strip()
        if not normalized:
            raise ValueError("folder name required")
        normalized_principal = self._normalize_principal_id(principal_id)
        async with self._lock:
            # Duplicate lookup first: re-creating an existing folder
            # (case-insensitive, same principal) stays idempotent at
            # the cap and for a legacy over-long name; only genuinely
            # new folders are bounded below.
            for folder_id, state in self._folders.items():
                if (
                    state.principal_id == normalized_principal
                    and state.name.lower() == normalized.lower()
                ):
                    return {
                        "folder_id": folder_id,
                        "name": state.name,
                        "created_at": state.created_at,
                        "updated_at": state.updated_at,
                    }
            if len(normalized) > MAX_FOLDER_NAME_LENGTH:
                raise FolderNameTooLongError(
                    f"folder name exceeds {MAX_FOLDER_NAME_LENGTH} characters"
                )
            # Budgets refuse new folders only: nothing is evicted, a
            # foreign principal's folders count toward the total but
            # never toward the caller's per-principal budget, and
            # folders restored over budget keep listing/assigning.
            own = sum(
                1 for state in self._folders.values() if state.principal_id == normalized_principal
            )
            if self._max_folders > 0 and own >= self._max_folders:
                raise FolderCapacityError("folder capacity exceeded")
            if self._max_total_folders > 0 and len(self._folders) >= self._max_total_folders:
                raise FolderCapacityError("folder capacity exceeded")
            folder_id = uuid.uuid4().hex
            now = _utc_iso_now()
            # Persist before publishing, under the same lock: a save
            # failure must leave no folder behind — a published but
            # unpersisted folder would occupy budget and answer the
            # duplicate lookup above as if it existed (DOT P2).
            self._storage.save_folder(
                PersistedFolder(
                    folder_id=folder_id,
                    name=normalized,
                    created_at=now,
                    updated_at=now,
                    principal_id=normalized_principal,
                ),
            )
            self._folders[folder_id] = _FolderState(
                principal_id=normalized_principal,
                name=normalized,
                created_at=now,
                updated_at=now,
            )
            return {
                "folder_id": folder_id,
                "name": normalized,
                "created_at": now,
                "updated_at": now,
            }

    async def rename_folder(
        self,
        folder_id: str,
        name: str,
        principal_id: str,
    ) -> dict[str, JSONValue]:
        self._raise_if_read_only()
        normalized = name.strip()
        if not normalized:
            raise ValueError("folder name required")
        normalized_principal = self._normalize_principal_id(principal_id)
        normalized_folder = folder_id.strip()
        async with self._lock:
            state = self._folders.get(normalized_folder)
            if state is None or state.principal_id != normalized_principal:
                # Foreign and missing are indistinguishable: the
                # caller maps both to the same folder_not_found.
                raise KeyError("folder not found")
            if state.name == normalized:
                # Renaming to the exact current name is a no-op,
                # including a legacy over-long name: nothing is
                # persisted and updated_at does not move.
                return self._folder_payload(normalized_folder, state)
            if len(normalized) > MAX_FOLDER_NAME_LENGTH:
                raise FolderNameTooLongError(
                    f"folder name exceeds {MAX_FOLDER_NAME_LENGTH} characters"
                )
            # Create keeps one folder per case-insensitive name per
            # principal (a duplicate returns the existing folder).
            # Rename must not break that invariant, and returning
            # the other folder would silently not rename this one,
            # so a collision with a different own folder refuses.
            # A case-only change of the folder's own name collides
            # with nothing else and stays allowed.
            for other_id, other in self._folders.items():
                if (
                    other_id != normalized_folder
                    and other.principal_id == normalized_principal
                    and other.name.lower() == normalized.lower()
                ):
                    raise FolderNameConflictError("folder name already exists")
            now = _utc_iso_now()
            # Persist before publishing, under the same lock, as in
            # create: a save failure leaves the old name in storage
            # and in memory, and a retry is a genuine rename.
            self._storage.save_folder(
                PersistedFolder(
                    folder_id=normalized_folder,
                    name=normalized,
                    created_at=state.created_at,
                    updated_at=now,
                    principal_id=normalized_principal,
                ),
            )
            state.name = normalized
            state.updated_at = now
            return self._folder_payload(normalized_folder, state)

    async def delete_folder(self, folder_id: str, principal_id: str) -> dict[str, JSONValue]:
        self._raise_if_read_only()
        normalized_principal = self._normalize_principal_id(principal_id)
        normalized_folder = folder_id.strip()
        async with self._lock:
            state = self._folders.get(normalized_folder)
            if state is None or state.principal_id != normalized_principal:
                # Foreign, missing and already-deleted are
                # indistinguishable: a repeated delete answers the
                # same folder_not_found, never an existence oracle.
                raise KeyError("folder not found")
            # Storage first, under the same lock: delete_folders
            # removes the folder row and nulls folder_id on its
            # persisted sessions in one transaction, so a failure
            # leaves the folder and every assignment untouched.
            # Sessions themselves are never deleted.
            self._storage.delete_folders([normalized_folder])
            del self._folders[normalized_folder]
            for session_state in self._sessions.values():
                if session_state.folder_id == normalized_folder:
                    session_state.folder_id = None
            return {"folder_id": normalized_folder, "deleted": True}

    async def set_session_title(
        self,
        session_id: str,
        title: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue]:
        normalized = title.strip()
        if not normalized:
            raise ValueError("title required")
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError("session not found")
            if state.title_override == normalized:
                return {"session_id": session_id, "title": normalized}
            if len(normalized) > MAX_SESSION_TITLE_LENGTH:
                raise SessionTitleTooLongError(
                    f"session title exceeds {MAX_SESSION_TITLE_LENGTH} characters"
                )
            state.title_override = normalized
            state.updated_at = _utc_iso_now()
            if await self._persist_session_locked(session_id):
                raise asyncio.CancelledError()
            self._prune_sessions_locked(keep_session_id=session_id)
            return {"session_id": session_id, "title": normalized}

    async def assign_session_folder(
        self,
        session_id: str,
        folder_id: str | None,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue]:
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError("session not found")
            normalized_folder = folder_id.strip() if folder_id else None
            if normalized_folder:
                folder = self._folders.get(normalized_folder)
                if folder is None or folder.principal_id != state.principal_id:
                    raise KeyError("folder not found")
            if state.folder_id == normalized_folder:
                return {"session_id": session_id, "folder_id": normalized_folder}
            state.folder_id = normalized_folder
            state.updated_at = _utc_iso_now()
            if await self._persist_session_locked(session_id):
                raise asyncio.CancelledError()
            self._prune_sessions_locked(keep_session_id=session_id)
            return {"session_id": session_id, "folder_id": normalized_folder}

    async def export_sessions(self, principal_id: str) -> list[PersistedSession]:
        normalized_principal = self._normalize_principal_id(principal_id)
        async with self._lock:
            self._prune_sessions_locked()
            if isinstance(self._storage, SQLiteUISessionStorage):
                await asyncio.to_thread(
                    self._storage.assert_complete_export,
                    normalized_principal,
                    {
                        session_id: (state.transcript_revision, state.messages)
                        for session_id, state in self._sessions.items()
                        if state.principal_id == normalized_principal
                    },
                )
            items: list[PersistedSession] = []
            for session_id, state in self._sessions.items():
                if state.principal_id != normalized_principal:
                    continue
                items.append(
                    PersistedSession(
                        session_id=session_id,
                        principal_id=state.principal_id,
                        created_at=state.created_at,
                        updated_at=state.updated_at,
                        status=self._normalize_status(state.status_state),
                        decision=(
                            dict(state.decision_packet)
                            if state.decision_packet is not None
                            else None
                        ),
                        messages=[dict(message) for message in state.messages],
                        model_provider=state.model_provider,
                        model_id=state.model_id,
                        route_options=bounded_route_options(state.route_options),
                        title_override=state.title_override,
                        folder_id=state.folder_id,
                        output_text=state.output_text,
                        output_updated_at=state.output_updated_at,
                        files=list(state.files),
                        artifacts=[dict(item) for item in state.artifacts],
                        artifact_tombstones=[dict(item) for item in state.artifact_tombstones],
                        workspace_root=state.workspace_root,
                        policy_profile=state.policy_profile,
                        tools_state=self._normalize_tools_state(state.tools_state),
                        security_revision=state.security_revision,
                        mode=state.mode,
                        active_plan=(
                            dict(state.active_plan) if state.active_plan is not None else None
                        ),
                        active_task=(
                            dict(state.active_task) if state.active_task is not None else None
                        ),
                        auto_state=(
                            dict(state.auto_state) if isinstance(state.auto_state, dict) else None
                        ),
                        run_stop=_copy_run_stop(state.run_stop),
                        plan_cancel=_copy_plan_cancel(state.plan_cancel),
                    ),
                )
            items.sort(
                key=lambda item: self._parse_session_timestamp(item.updated_at),
                reverse=True,
            )
            return items

    async def import_sessions(
        self,
        sessions: list[PersistedSession],
        *,
        principal_id: str,
        mode: Literal["replace", "merge"] = "replace",
    ) -> int:
        normalized_principal = self._normalize_principal_id(principal_id)
        async with self._lock:
            imported_ids = {item.session_id for item in sessions}
            if any(
                state.principal_id == normalized_principal
                and state.connected_pin is not None
                and (mode == "replace" or session_id in imported_ids)
                for session_id, state in self._sessions.items()
            ):
                raise ValueError("Import cannot replace a connected project session")
            # An oversize imported id is refused whole before
            # capacity/replace, so a refused import leaves existing
            # sessions intact and never installs a truncated id
            # naming a different session. A legacy oversize session
            # already stored is untouched by this check.
            if any(len(item.session_id.strip()) > MAX_SESSION_ID_LENGTH for item in sessions):
                raise SessionIdTooLongError(
                    f"session id exceeds {MAX_SESSION_ID_LENGTH} characters"
                )
            # Capacity is checked before replace drops anything, so a
            # refused import leaves existing sessions intact and the
            # reported count never claims sessions the cap then prunes.
            admissible_ids = {
                item.session_id
                for item in sessions
                if not (
                    (existing := self._sessions.get(item.session_id)) is not None
                    and existing.principal_id != normalized_principal
                )
            }
            own_existing_ids = {
                session_id
                for session_id, state in self._sessions.items()
                if state.principal_id == normalized_principal
            }
            resulting_own = (
                len(admissible_ids) if mode == "replace" else len(own_existing_ids | admissible_ids)
            )
            if self._max_sessions > 0 and resulting_own > self._max_sessions:
                raise SessionCapacityError("session capacity exceeded")
            resulting_total = len(self._sessions) - len(own_existing_ids) + resulting_own
            if self._max_total_sessions > 0 and resulting_total > self._max_total_sessions:
                raise SessionCapacityError("session capacity exceeded")
            if mode == "replace":
                self._drop_sessions_locked(
                    [
                        session_id
                        for session_id, state in self._sessions.items()
                        if state.principal_id == normalized_principal
                    ]
                )
            for item in sessions:
                decision = dict(item.decision) if item.decision is not None else None
                last_decision_id: str | None = None
                if decision is not None:
                    decision_id = decision.get("id")
                    if isinstance(decision_id, str):
                        last_decision_id = decision_id
                restored_updated_at = _utc_iso_now()
                created_at = _bounded_timestamp(item.created_at, fallback=restored_updated_at)
                existing = self._sessions.get(item.session_id)
                if existing is not None and existing.principal_id != normalized_principal:
                    continue
                subscribers = dict(existing.subscribers) if existing is not None else {}
                folder_id = item.folder_id.strip() if item.folder_id else None
                folder = self._folders.get(folder_id) if folder_id is not None else None
                if folder is None or folder.principal_id != normalized_principal:
                    folder_id = None
                imported_plan = dict(item.active_plan) if item.active_plan is not None else None
                imported_task = dict(item.active_task) if item.active_task is not None else None
                imported_artifacts, imported_tombstones = normalize_artifact_state(
                    item.artifacts,
                    item.artifact_tombstones,
                )
                imported_messages = _bounded_messages(item.messages)
                imported_originals = imported_messages
                imported_output = _bounded_session_output(item.output_text)
                if (
                    self._max_messages_per_session > 0
                    and len(imported_messages) > self._max_messages_per_session
                ):
                    # Import ingress obeys the same retention as the
                    # append path: newest messages win, an imported
                    # history cannot exceed the session bound until
                    # the next append happens to trim it. List order
                    # is not chronological for an import (export
                    # splits chat/workspace lanes and parse
                    # concatenates them), so restore chronology by
                    # created_at (stable for equal/unreadable stamps)
                    # before trimming, or newer chat messages would
                    # be evicted in favour of older workspace ones.
                    def _created_at_key(message: dict[str, JSONValue]) -> str:
                        created_at = message.get("created_at")
                        return created_at if isinstance(created_at, str) else ""

                    imported_originals = sorted(imported_messages, key=_created_at_key)
                    imported_messages = imported_originals[-self._max_messages_per_session :]
                next_state = _SessionState(
                    principal_id=normalized_principal,
                    messages=imported_messages,
                    output_text=imported_output,
                    output_updated_at=(
                        _bounded_optional_timestamp(item.output_updated_at)
                        if imported_output is not None
                        else None
                    ),
                    files=_bounded_session_files(item.files),
                    artifacts=imported_artifacts,
                    artifact_tombstones=imported_tombstones,
                    subscribers=subscribers,
                    last_decision_id=last_decision_id,
                    decision_packet=decision,
                    status_state=self._normalize_status(item.status),
                    model_provider=item.model_provider,
                    model_id=item.model_id,
                    route_options=bounded_route_options(item.route_options),
                    title_override=item.title_override,
                    folder_id=folder_id,
                    workspace_root=_bounded_workspace_root(item.workspace_root),
                    policy_profile=self._normalize_policy_profile(item.policy_profile),
                    tools_state=(self._normalize_tools_state(item.tools_state)),
                    mode=self._normalize_mode(item.mode),
                    active_plan=imported_plan,
                    active_task=imported_task,
                    auto_state=normalize_auto_state(item.auto_state),
                    run_stop=_normalize_run_stop(item.run_stop),
                    # Snapshot install, not a transition: the fact
                    # survives only if it names the imported
                    # workflow's own plan/task execution.
                    plan_cancel=_plan_cancel_for_workflow(
                        _normalize_plan_cancel(item.plan_cancel, persisted=True),
                        imported_plan,
                        imported_task,
                    ),
                    created_at=created_at,
                    updated_at=restored_updated_at,
                )
                cancelled = await self._persist_session_state_locked_uninterruptible(
                    item.session_id,
                    next_state,
                    expected_security_revision=existing.security_revision if existing else None,
                    snapshot_messages=imported_originals,
                    snapshot_existing=existing,
                )
                if existing is not None:
                    # Merge-import overwrites the live incarnation
                    # with a sanitized snapshot: the previous
                    # incarnation's approvals, model override,
                    # terminal, agent and plan checkpoints must not
                    # carry into it (replace-import gets the same
                    # cleanup through _drop_sessions_locked).
                    # Subscribers are carried over deliberately --
                    # the stream stays open on the successor -- but
                    # not silently: the content they hold was
                    # replaced wholesale and the replay buffer
                    # reset, so a resync fact (below, after the
                    # successor is installed) tells every tab to
                    # refetch instead of applying successor events
                    # on top of the previous incarnation.
                    self._generation_snapshot_by_session.pop(item.session_id, None)
                    if self._on_session_pruned is not None:
                        self._on_session_pruned(normalized_principal, item.session_id)
                self._sessions[item.session_id] = next_state
                if existing is not None:
                    self._notify_session_replaced(
                        item.session_id, list(next_state.subscribers.values())
                    )
                self._schedule_decision_expiry(item.session_id, decision)
                if cancelled:
                    raise asyncio.CancelledError()
            self._prune_sessions_locked()
            # Report what actually survived, not what was attempted.
            return sum(1 for session_id in admissible_ids if session_id in self._sessions)

    async def get_session(
        self,
        session_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue] | None:
        async with self._lock:
            # Bound read: see get_session_history. The whole
            # snapshot is built in this lock section, so it can
            # never mix predecessor and successor state.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return None
            decision = dict(state.decision_packet) if state.decision_packet is not None else None
            status_value = self._normalize_status(state.status_state)
            selected_model = self._selected_model_payload(state)
            chat_messages = self._messages_for_lane(state.messages, lane="chat")
            workspace_messages = self._messages_for_lane(state.messages, lane="workspace")
            chat_count, workspace_count, last_lane = self._session_lane_stats(state.messages)
            (
                active_generation,
                generation_snapshot_seq,
                generation_snapshot_epoch,
            ) = self._generation_snapshot(session_id, state.run_stop)
            session_payload: dict[str, JSONValue] = {
                "session_id": session_id,
                "created_at": state.created_at,
                "updated_at": state.updated_at,
                "status": status_value,
                "messages": chat_messages,
                "history_revision": state.history_revision,
                "workspace_messages": workspace_messages,
                "lane_stats": {
                    "chat_message_count": chat_count,
                    "workspace_message_count": workspace_count,
                    "last_message_lane": last_lane,
                },
                "output": {
                    "content": state.output_text,
                    "updated_at": state.output_updated_at,
                },
                "files": list(state.files),
                "artifacts": [dict(item) for item in state.artifacts],
                "decision": decision,
                "selected_model": selected_model,
                "route_options": bounded_route_options(state.route_options),
                "title_override": state.title_override,
                "folder_id": state.folder_id,
                "workspace_root": state.workspace_root,
                "connected_project": state.connected_pin.to_payload()
                if state.connected_pin
                else None,
                "policy": {"profile": state.policy_profile},
                "tools_state": self._normalize_tools_state(state.tools_state),
                "mode": state.mode,
                "active_plan": dict(state.active_plan) if state.active_plan is not None else None,
                "active_task": dict(state.active_task) if state.active_task is not None else None,
                "auto_state": dict(state.auto_state) if state.auto_state is not None else None,
                "run_stop": _copy_run_stop(state.run_stop),
                "plan_cancel": _copy_plan_cancel(state.plan_cancel),
                "computer_events": [dict(item) for item in state.computer_events],
                "computer_summary": build_computer_activity_summary(state.computer_events),
            }
            if active_generation is not _UNSET:
                # Initial/select snapshot: the live generation and
                # the run_stop fact above were read in this same
                # locked section, so the first frame shows the same
                # pair /ui/api/state and status report.
                session_payload["active_generation"] = (
                    dict(active_generation)  # type: ignore[arg-type]
                    if isinstance(active_generation, dict)
                    else None
                )
                session_payload["generation_snapshot_seq"] = generation_snapshot_seq
                session_payload["generation_snapshot_epoch"] = generation_snapshot_epoch
            return session_payload

    async def get_session_decision(
        self,
        session_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue] | None:
        async with self._lock:
            # Bound read: see get_session_history. ``None`` still
            # means no decision on the bound incarnation (or a
            # foreign/absent successor); callers that must tell
            # those apart sandwich-recheck the incarnation.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None or state.decision_packet is None:
                return None
            return dict(state.decision_packet)

    async def get_computer_events(self, session_id: str) -> list[dict[str, JSONValue]]:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return []
            return [dict(item) for item in state.computer_events]

    async def get_computer_summary(self, session_id: str) -> dict[str, JSONValue]:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return build_computer_activity_summary([])
            return build_computer_activity_summary(state.computer_events)

    async def append_computer_events(
        self,
        session_id: str,
        events: list[dict[str, JSONValue]],
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> list[dict[str, JSONValue]]:
        if not events:
            return []
        async with self._lock:
            # Bound append: successor refuses typed/missing.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                return []
            appended = [
                _bounded_computer_event(event) for event in events if isinstance(event, Mapping)
            ][-MAX_COMPUTER_EVENTS:]
            state.computer_events.extend(appended)
            if len(state.computer_events) > MAX_COMPUTER_EVENTS:
                state.computer_events = state.computer_events[-MAX_COMPUTER_EVENTS:]
            return [dict(event) for event in appended]

    async def get_workspace_root(
        self, session_id: str, *, target_mode: str | None = None
    ) -> str | None:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return None
            principal, root = state.principal_id, state.workspace_root
            mode = target_mode or state.mode
        policy = self._workspace_root_policy
        selected = policy(principal, root) if policy is not None else root
        target_policy = self._workspace_target_root_policy
        return target_policy(principal, selected, mode) if target_policy is not None else selected

    async def set_workspace_root(
        self,
        session_id: str,
        root_path: str | None,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> None:
        normalized = root_path.strip() if isinstance(root_path, str) and root_path.strip() else None
        async with self._lock:
            # With an expected incarnation the root write binds to
            # the incarnation verified at admission: a successor
            # installed meanwhile refuses typed (same principal) or
            # as missing (foreign/absent, no oracle) instead of
            # receiving the stale root, and an absent id is not
            # recreated as a legacy session.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None and expected_incarnation is not None:
                raise KeyError("session not found")
            if state is None:
                self._check_new_session_id(session_id)
            owner = (
                state.principal_id
                if state is not None
                else self._normalize_principal_id(principal_id)
            )
            policy = self._workspace_root_policy
            if policy is not None and normalized is not None:
                candidate = policy(owner, normalized)
                if candidate is None:
                    raise ValueError("workspace root policy returned no candidate")
                normalized = candidate
            if normalized is not None and len(normalized) > MAX_WORKSPACE_ROOT_CHARS:
                # After the incarnation check and the policy, so
                # foreign/absent sessions stay indistinguishable
                # even for an oversize root, and a refused legacy
                # write creates no session. The bound check must
                # not skip the legacy absent-session creation
                # below for an in-bound (or clearing) write: boot
                # relies on it materializing the default session.
                if state is None or state.workspace_root != normalized:
                    raise WorkspaceRootTooLongError(
                        f"workspace root exceeds {MAX_WORKSPACE_ROOT_CHARS} characters"
                    )
            state_created = state is None
            if state is None:
                state = _SessionState(principal_id=owner)
                self._sessions[session_id] = state
            if not state_created and state.workspace_root == normalized:
                return
            state.workspace_root = normalized
            state.workspace_selection_revision = uuid.uuid4().hex
            state.updated_at = _utc_iso_now()
            if await self._persist_session_locked(session_id):
                raise asyncio.CancelledError()
            self._prune_sessions_locked(keep_session_id=session_id)

    async def get_session_security_snapshot(
        self, session_id: str, *, principal_id: str
    ) -> SessionSecuritySnapshot | None:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None or state.principal_id != self._normalize_principal_id(principal_id):
                return None
            return self._security_snapshot(state)

    async def compare_and_set_session_security(
        self,
        session_id: str,
        *,
        principal_id: str,
        expected_revision: str,
        profile: str | None = None,
        tools_state: dict[str, bool] | None = None,
        expected_incarnation: str | None = None,
    ) -> SessionSecuritySnapshot:
        if profile is not None and profile not in {"sandbox", "index", "yolo"}:
            raise ValueError("Invalid session policy")
        if tools_state is not None and any(
            key not in KNOWN_TOOLS_STATE_KEYS or not isinstance(value, bool)
            for key, value in tools_state.items()
        ):
            raise ValueError("Invalid session tools")
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None or state.principal_id != self._normalize_principal_id(principal_id):
                raise PermissionError("Session security principal conflict")
            if expected_incarnation is not None and state.incarnation_id != expected_incarnation:
                # The revision CAS alone would refuse a successor
                # too (import mints a fresh revision), but as a
                # revision conflict; binding the incarnation makes
                # a same-principal successor read typed
                # session_replaced, exactly like the other
                # incarnation-bound mutations. Foreign/absent
                # already refused above as missing (no oracle).
                raise SessionReplacedError("session replaced by a newer incarnation")
            if expected_revision != state.security_revision:
                raise ValueError("Session security revision conflict")
            merged = dict(state.tools_state or {})
            if tools_state is not None:
                merged.update(tools_state)
            next_state = await self._commit_session_security_locked(
                session_id,
                state,
                profile=self._normalize_policy_profile(profile)
                if profile is not None
                else state.policy_profile,
                tools_state=merged or None,
            )
            return self._security_snapshot(next_state)

    def _security_snapshot(self, state: _SessionState) -> SessionSecuritySnapshot:
        return SessionSecuritySnapshot(
            profile=state.policy_profile,
            tools_state=self._normalize_tools_state(state.tools_state),
            revision=state.security_revision,
        )

    async def _commit_session_security_locked(
        self,
        session_id: str,
        state: _SessionState,
        *,
        profile: PolicyProfile,
        tools_state: dict[str, bool] | None,
    ) -> _SessionState:
        # A merge of two bounded maps can exceed the entry cap; the
        # commit is the last funnel before memory and storage, so it
        # canonicalizes (False entries win) instead of trusting the
        # caller. Comparing bounded-to-bounded keeps a no-op commit
        # over legacy over-bound state a no-op.
        tools_state = bounded_tools_state(tools_state)
        existing = self._sessions.get(session_id)
        if (
            existing is not None
            and state.policy_profile == profile
            and bounded_tools_state(state.tools_state) == tools_state
        ):
            return state
        candidate = replace(
            state,
            policy_profile=profile,
            tools_state=tools_state,
            security_revision=uuid.uuid4().hex,
            updated_at=_utc_iso_now(),
        )
        self._prune_sessions_locked(keep_session_id=session_id)
        cancelled = await self._persist_session_state_locked_uninterruptible(
            session_id,
            candidate,
            expected_security_revision=existing.security_revision if existing else None,
        )
        self._sessions[session_id] = candidate
        if cancelled:
            raise asyncio.CancelledError()
        return candidate

    async def get_session_policy(self, session_id: str) -> dict[str, JSONValue]:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return {"profile": "sandbox"}
            return {"profile": state.policy_profile}

    async def set_session_policy(
        self,
        session_id: str,
        *,
        profile: str | None = None,
    ) -> dict[str, JSONValue]:
        async with self._lock:
            state = self._sessions.get(session_id) or _SessionState()
            state = await self._commit_session_security_locked(
                session_id,
                state,
                profile=self._normalize_policy_profile(profile)
                if profile is not None
                else state.policy_profile,
                tools_state=state.tools_state,
            )
            self._prune_sessions_locked(keep_session_id=session_id)
            return {"profile": state.policy_profile}

    async def get_session_tools_state(self, session_id: str) -> dict[str, bool] | None:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None or not isinstance(state.tools_state, dict):
                return None
            return self._normalize_tools_state(state.tools_state)

    async def set_session_tools_state(
        self,
        session_id: str,
        *,
        tools_state: dict[str, bool] | None,
        merge: bool = True,
    ) -> dict[str, bool] | None:
        normalized = self._normalize_tools_state(tools_state)
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                self._check_new_session_id(session_id)
                state = _SessionState()
            current = self._normalize_tools_state(state.tools_state) or {}
            next_value: dict[str, bool] | None
            if normalized is None:
                next_value = None if not merge else (current or None)
            elif merge:
                merged = dict(current)
                merged.update(normalized)
                next_value = merged or None
            else:
                next_value = dict(normalized)
            state = await self._commit_session_security_locked(
                session_id, state, profile=state.policy_profile, tools_state=next_value
            )
            self._prune_sessions_locked(keep_session_id=session_id)
            return self._normalize_tools_state(state.tools_state)

    async def set_session_model(
        self,
        session_id: str,
        provider: str,
        model_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
        on_commit: Callable[[], None] | None = None,
        route_options: dict[str, JSONValue] | None | object = _ROUTE_OPTIONS_UNSET,
    ) -> bool:
        """Set the session model, optionally bound to an incarnation.

        With ``expected_incarnation`` the check and the mutation
        are one hub-lock section: a same-principal successor
        raises :class:`SessionReplacedError`, a foreign or absent
        successor returns ``False`` (missing, no oracle) and --
        unlike the legacy id-only path -- no session is created
        for the absent id. ``on_commit`` runs synchronously
        inside the same lock section after the write lands, so a
        companion mutation keyed by session id outside the hub
        (the runtime model override) cannot land on a successor
        installed between the check and the companion write:
        import needs this lock to install one. A refused or
        failed write never runs ``on_commit``.
        """
        event: dict[str, JSONValue] | None = None
        subscribers: list[_SubscriberState] = []
        cancelled = False
        state: _SessionState | None
        async with self._lock:
            if expected_incarnation is not None:
                checked = self._check_incarnation_locked(
                    self._sessions.get(session_id), principal_id, expected_incarnation
                )
                if checked is None:
                    return False
                state = checked
            else:
                state = self._sessions.get(session_id)
                if state is None:
                    if len(model_id) > MAX_SESSION_MODEL_ID_LENGTH:
                        raise SessionModelIdTooLongError(
                            f"session model id exceeds {MAX_SESSION_MODEL_ID_LENGTH} characters"
                        )
                    self._check_new_session_id(session_id)
                    state = _SessionState()
                    self._sessions[session_id] = state
            assert state is not None
            # Absent options preserve the session's stored options
            # (a model switch recalculates discrepancies, it does
            # not reset the owner's explicit choice); an explicit
            # dict replaces them, explicit None resets to inherit.
            next_options = (
                bounded_route_options(state.route_options)
                if route_options is _ROUTE_OPTIONS_UNSET
                else bounded_route_options(route_options)
            )
            changed = (
                state.model_provider != provider
                or state.model_id != model_id
                or bounded_route_options(state.route_options) != next_options
            )
            if changed and len(model_id) > MAX_SESSION_MODEL_ID_LENGTH:
                raise SessionModelIdTooLongError(
                    f"session model id exceeds {MAX_SESSION_MODEL_ID_LENGTH} characters"
                )
            if not changed:
                if on_commit is not None:
                    on_commit()
                return True
            previous = (
                state.model_provider,
                state.model_id,
                state.route_options,
                state.updated_at,
            )
            state.model_provider = provider
            state.model_id = model_id
            state.route_options = next_options
            state.updated_at = _utc_iso_now()
            try:
                cancelled = await self._persist_session_locked(session_id)
            except BaseException:
                # Write refused: memory must not keep a model SQLite
                # never stored, and nothing is published.
                (
                    state.model_provider,
                    state.model_id,
                    state.route_options,
                    state.updated_at,
                ) = previous
                raise
            self._prune_sessions_locked(keep_session_id=session_id)
            if on_commit is not None:
                on_commit()
            selected_model: dict[str, JSONValue] = {"provider": provider, "model": model_id}
            payload: dict[str, JSONValue] = {
                "session_id": session_id,
                "selected_model": selected_model,
                "route_options": bounded_route_options(state.route_options),
            }
            subscribers = list(state.subscribers.values())
            event = self._build_event("session.model", payload)
            self._append_event_record_locked(state, event)
        if event is None:
            return True
        self._publish_to_subscribers(subscribers, event)
        if cancelled:
            # The write landed and the event is delivered; only now
            # propagate the cancellation that raced the write.
            raise asyncio.CancelledError()
        return True

    async def get_session_model(self, session_id: str) -> dict[str, str] | None:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return None
            payload = self._selected_model_payload(state)
            if payload is None:
                return None
            provider = payload.get("provider")
            model_id = payload.get("model")
            if not isinstance(provider, str) or not isinstance(model_id, str):
                return None
            return {"provider": provider, "model": model_id}

    async def get_session_model_and_options(
        self,
        session_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> tuple[dict[str, str] | None, dict[str, JSONValue] | None] | None:
        """Selected model + route options from one lock section.

        ``None`` means absent/foreign (no oracle); a same-principal
        successor raises :class:`SessionReplacedError`, matching the
        other incarnation-bound reads. A tuple with ``(None,
        options)`` is a real session with options but no selected
        model yet.
        """
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return None
            payload = self._selected_model_payload(state)
            model: dict[str, str] | None = None
            if payload is not None:
                provider = payload.get("provider")
                model_id = payload.get("model")
                if isinstance(provider, str) and isinstance(model_id, str):
                    model = {"provider": provider, "model": model_id}
            return model, bounded_route_options(state.route_options)

    async def set_session_status(
        self,
        session_id: str,
        status_state: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> None:
        normalized = self._normalize_status(status_state)
        event: dict[str, JSONValue] | None = None
        subscribers: list[_SubscriberState] = []
        cancelled = False
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    # Bound write to a foreign/absent successor:
                    # refuse as missing, never recreate the id.
                    raise KeyError("session not found")
                self._check_new_session_id(session_id)
                state = _SessionState()
                self._sessions[session_id] = state
            if state.status_state == normalized:
                return
            previous = (state.status_state, state.updated_at)
            state.status_state = normalized
            state.updated_at = _utc_iso_now()
            try:
                cancelled = await self._persist_session_locked(session_id)
            except BaseException:
                # Write refused: restore the stored status, publish
                # nothing.
                state.status_state, state.updated_at = previous
                raise
            self._prune_sessions_locked(keep_session_id=session_id)
            payload = self._status_payload(session_id, normalized)
            subscribers = list(state.subscribers.values())
            event = self._build_event("status", payload)
            self._append_event_record_locked(state, event)
        if event is None:
            return
        self._publish_to_subscribers(subscribers, event)
        if cancelled:
            # The write landed and the event is delivered; only now
            # propagate the cancellation that raced the write.
            raise asyncio.CancelledError()

    async def get_session_status_event(self, session_id: str) -> dict[str, JSONValue]:
        async with self._lock:
            state = self._sessions.get(session_id) or _SessionState()
            payload = self._status_payload(session_id, state.status_state)
        # A snapshot is not a replay position: it is never appended
        # to the event buffer, so a minted id would read stale on
        # reconnect and poison the client cursor. No id, exactly
        # like the resync/drop signals.
        return self._build_snapshot_event("status", payload)

    async def get_session_workflow_event(self, session_id: str) -> dict[str, JSONValue]:
        async with self._lock:
            state = self._sessions.get(session_id) or _SessionState()
            payload: dict[str, JSONValue] = _workflow_payload(
                session_id,
                mode=state.mode,
                active_plan=state.active_plan,
                active_task=state.active_task,
                auto_state=state.auto_state,
                auto_state_revision=state.auto_state_revision,
                run_stop=state.run_stop,
                plan_cancel=state.plan_cancel,
                generation_snapshot=self._generation_snapshot(session_id, state.run_stop),
            )
        return self._build_snapshot_event("session.workflow", payload)

    async def publish_generation_snapshot(
        self,
        session_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> None:
        """Publish the current workflow pair as a session.workflow event.

        A generation can end without any stream event (early
        refusal before chat.stream.start): tabs that adopted it
        from the claim snapshot would keep Stop and a blocked
        composer forever. The authoritative removal is this
        snapshot -- active_generation as the registry now reports
        it (null, or a newer generation), run_stop beside it,
        sequenced after the pair it supersedes.
        """
        async with self._lock:
            # Bound snapshot: a stale generation ending after a
            # successor was installed publishes nothing onto it
            # (typed/missing refusal; teardown callers swallow).
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                return
            payload: dict[str, JSONValue] = _workflow_payload(
                session_id,
                mode=state.mode,
                active_plan=state.active_plan,
                active_task=state.active_task,
                auto_state=state.auto_state,
                auto_state_revision=state.auto_state_revision,
                run_stop=state.run_stop,
                plan_cancel=state.plan_cancel,
                generation_snapshot=self._generation_snapshot(session_id, state.run_stop),
            )
            event = self._build_event("session.workflow", payload)
            self._append_event_record_locked(state, event)
            subscribers = list(state.subscribers.values())
        self._publish_to_subscribers(subscribers, event)

    async def get_events_since(
        self,
        session_id: str,
        *,
        last_event_id: str | None,
        from_start: bool = False,
    ) -> tuple[list[dict[str, JSONValue]], bool]:
        normalized_last_id = (
            last_event_id.strip()
            if isinstance(last_event_id, str) and last_event_id.strip()
            else None
        )
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return [], normalized_last_id is not None
            self._trim_event_buffer_locked(state)
            if normalized_last_id is None:
                if not from_start:
                    # No replay position was named (ambiguous
                    # cursor): the caller signals resync instead.
                    return [], False
                # Cursorless connect replays the whole bounded
                # buffer: message events published before the
                # connect (or between a REST snapshot fetch and
                # subscribe) are delivered, not silently lost
                # until a later resync refetch. The flag reports
                # a truncated prefix when the buffer already
                # evicted events. Same contract as terminal.
                return (
                    [dict(record.event) for record in state.event_buffer],
                    state.events_evicted,
                )
            if not state.event_buffer:
                return [], True
            events = list(state.event_buffer)
            replay_start = -1
            for idx, record in enumerate(events):
                if record.event_id == normalized_last_id:
                    replay_start = idx + 1
                    break
            if replay_start < 0:
                return [], True
            replay = [dict(record.event) for record in events[replay_start:]]
            return replay, False

    async def get_session_workflow(self, session_id: str) -> dict[str, JSONValue]:
        async with self._lock:
            state = self._sessions.get(session_id) or _SessionState()
            workflow: dict[str, JSONValue] = {
                "mode": state.mode,
                "active_plan": dict(state.active_plan) if state.active_plan is not None else None,
                "active_task": dict(state.active_task) if state.active_task is not None else None,
                "auto_state": dict(state.auto_state) if state.auto_state is not None else None,
                "auto_state_revision": state.auto_state_revision,
                "run_stop": _copy_run_stop(state.run_stop),
                "plan_cancel": _copy_plan_cancel(state.plan_cancel),
            }
            (
                active_generation,
                generation_snapshot_seq,
                generation_snapshot_epoch,
            ) = self._generation_snapshot(session_id, state.run_stop)
            if active_generation is not _UNSET:
                workflow["generation_snapshot_seq"] = generation_snapshot_seq
                workflow["generation_snapshot_epoch"] = generation_snapshot_epoch
                workflow["active_generation"] = (
                    dict(active_generation)  # type: ignore[arg-type]
                    if isinstance(active_generation, dict)
                    else None
                )
            return workflow

    async def start_plan_task_if_possible(
        self,
        session_id: str,
        *,
        expected_mode: str,
        expected_plan_id: str,
        expected_plan_hash: str,
        expected_plan_revision: int,
        running_plan: dict[str, JSONValue],
        task_payload: dict[str, JSONValue],
        next_mode: str = "act",
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> tuple[bool, dict[str, JSONValue], str | None]:
        event: dict[str, JSONValue] | None = None
        subscribers: list[_SubscriberState] = []
        reason: str | None = None
        succeeded = False
        cancelled = False
        payload: dict[str, JSONValue] | None = None
        async with self._lock:
            # The plan id/hash/revision CAS alone would start an
            # imported successor carrying an identical approved
            # plan copy; the incarnation binding refuses it typed
            # (same principal) or as missing (foreign/absent, no
            # oracle) before any workflow payload is built.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if expected_incarnation is not None and state is None:
                raise KeyError("session not found")
            if state is None:
                payload = {
                    "session_id": session_id,
                    "mode": "ask",
                    "active_plan": None,
                    "active_task": None,
                    "auto_state": None,
                    "run_stop": None,
                    "plan_cancel": None,
                }
                reason = "plan_not_found"
            else:
                if state.mode != self._normalize_mode(expected_mode):
                    reason = "mode_mismatch"
                current_plan = state.active_plan if isinstance(state.active_plan, dict) else None
                current_task = state.active_task if isinstance(state.active_task, dict) else None
                if reason is None and isinstance(current_task, dict):
                    task_status = current_task.get("status")
                    if task_status == "running":
                        reason = "task_already_running"
                if reason is None and current_plan is None:
                    reason = "plan_not_found"
                if reason is None and current_plan is not None:
                    current_plan_id = current_plan.get("plan_id")
                    current_plan_hash = current_plan.get("plan_hash")
                    current_plan_revision_raw = current_plan.get("plan_revision")
                    current_plan_revision = (
                        current_plan_revision_raw
                        if (
                            isinstance(current_plan_revision_raw, int)
                            and current_plan_revision_raw > 0
                        )
                        else 1
                    )
                    if (
                        current_plan_id != expected_plan_id
                        or current_plan_hash != expected_plan_hash
                        or current_plan_revision != expected_plan_revision
                    ):
                        reason = "plan_mismatch"
                    elif current_plan.get("status") != "approved":
                        reason = "plan_not_approved"
                if reason is None:
                    normalized_mode = self._normalize_mode(next_mode)
                    normalized_plan = self._normalize_optional_object(running_plan)
                    normalized_task = self._normalize_optional_object(task_payload)
                    previous = (
                        state.mode,
                        state.active_plan,
                        state.active_task,
                        state.plan_cancel,
                        state.updated_at,
                    )
                    state.mode = normalized_mode
                    state.active_plan = normalized_plan
                    state.active_task = normalized_task
                    # A new execution occupies the plan_cancel slot: a
                    # previous task's settlement (settled or not) is
                    # not a fact about this task, and a late record
                    # for the old task is refused by its guard.
                    # Unconditional, stricter than the transition
                    # helper: even a reused task id is a new execution.
                    state.plan_cancel = None
                    state.updated_at = _utc_iso_now()
                    try:
                        cancelled = await self._persist_session_locked(session_id)
                    except BaseException:
                        # Write refused: restore the stored workflow
                        # and publish nothing.
                        (
                            state.mode,
                            state.active_plan,
                            state.active_task,
                            state.plan_cancel,
                            state.updated_at,
                        ) = previous
                        raise
                    if state.mode != previous[0]:
                        state.workspace_selection_revision = uuid.uuid4().hex
                    self._prune_sessions_locked(keep_session_id=session_id)
                    payload = _workflow_payload(
                        session_id,
                        mode=state.mode,
                        active_plan=state.active_plan,
                        active_task=state.active_task,
                        auto_state=state.auto_state,
                        auto_state_revision=state.auto_state_revision,
                        run_stop=state.run_stop,
                        plan_cancel=state.plan_cancel,
                        generation_snapshot=self._generation_snapshot(session_id, state.run_stop),
                    )
                    subscribers = list(state.subscribers.values())
                    event = self._build_event("session.workflow", payload)
                    self._append_event_record_locked(state, event)
                    succeeded = True
                else:
                    payload = _workflow_payload(
                        session_id,
                        mode=state.mode,
                        active_plan=state.active_plan,
                        active_task=state.active_task,
                        auto_state=state.auto_state,
                        auto_state_revision=state.auto_state_revision,
                        run_stop=state.run_stop,
                        plan_cancel=state.plan_cancel,
                        generation_snapshot=self._generation_snapshot(session_id, state.run_stop),
                    )
        if event is not None:
            self._publish_to_subscribers(subscribers, event)
        if cancelled:
            # The write landed and the workflow event is recorded and
            # delivered; only now propagate the cancellation.
            raise asyncio.CancelledError()
        if payload is None:
            payload = _workflow_payload(
                session_id,
                mode="ask",
                active_plan=None,
                active_task=None,
                auto_state=None,
                generation_snapshot=self._generation_snapshot(session_id),
            )
        return succeeded, payload, reason

    async def approve_plan_if_current(
        self,
        session_id: str,
        *,
        expected_plan: dict[str, JSONValue],
        approved_plan: dict[str, JSONValue],
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue] | None:
        cancelled = False
        async with self._lock:
            # The exact-plan CAS alone would approve an imported
            # successor carrying an identical plan copy; the
            # incarnation binding refuses it typed (same principal)
            # or as missing (foreign/absent, no oracle).
            previous = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if expected_incarnation is not None and previous is None:
                raise KeyError("session not found")
            if (
                previous is None
                or previous.mode != "plan"
                or previous.active_plan != expected_plan
                or expected_plan.get("status") != "draft"
            ):
                return None
            approved = self._normalize_optional_object(approved_plan)
            next_state = replace(
                previous,
                active_plan=approved,
                plan_cancel=_plan_cancel_after_transition(
                    previous.plan_cancel,
                    previous.active_plan,
                    previous.active_task,
                    approved,
                    previous.active_task,
                ),
                updated_at=_utc_iso_now(),
            )
            self._sessions[session_id] = next_state
            try:
                cancelled = await self._persist_session_locked(session_id)
            except BaseException:
                # Write refused: restore the stored plan, publish
                # nothing. A cancellation after a landed write does
                # not reach here (it returns cancelled=True below).
                self._sessions[session_id] = previous
                raise
            payload: dict[str, JSONValue] = _workflow_payload(
                session_id,
                mode=next_state.mode,
                active_plan=next_state.active_plan,
                active_task=next_state.active_task,
                auto_state=next_state.auto_state,
                auto_state_revision=next_state.auto_state_revision,
                run_stop=next_state.run_stop,
                plan_cancel=next_state.plan_cancel,
                generation_snapshot=self._generation_snapshot(session_id, next_state.run_stop),
            )
            event = self._build_event("session.workflow", payload)
            subscribers = list(next_state.subscribers.values())
            try:
                self._append_event_record_locked(next_state, event)
            except Exception:  # noqa: BLE001
                log_event(
                    logging.getLogger(__name__),
                    logging.ERROR,
                    "ui_hub.event_buffering_failed",
                    "Committed plan approval buffering failed",
                    component="ui_hub",
                    state="failed",
                    reason_code="plan_approval_buffering_failed",
                    exc_info=True,
                )
        try:
            self._publish_to_subscribers(subscribers, event)
        except Exception:  # noqa: BLE001
            log_event(
                logging.getLogger(__name__),
                logging.ERROR,
                "ui_hub.event_delivery_failed",
                "Committed plan approval delivery failed",
                component="ui_hub",
                state="failed",
                reason_code="plan_approval_delivery_failed",
                exc_info=True,
            )
        if cancelled:
            raise asyncio.CancelledError()
        return payload

    async def edit_plan_if_current(
        self,
        session_id: str,
        *,
        expected_plan: dict[str, JSONValue],
        updated_plan: dict[str, JSONValue],
        allow_approved: bool = False,
        clear_decision: bool = True,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> tuple[dict[str, JSONValue] | None, str | None]:
        # Atomic plan edit (PLAN-01/02): check+write under ONE lock
        # acquisition. Returns (committed_workflow_payload, None) on success
        # or (None, reason) with reason in {"plan_changed", "not_draft",
        # "task_running", "mode_mismatch"}. The response is built from the
        # returned payload; no re-read is needed (R6). Residual: the runner's
        # terminal write is still unconditional (R5, follow-up PLAN-04).
        # allow_approved=True is the explicit, documented exception for
        # decision-time edits (decision/respond edit_plan at execute
        # confirmation): the user explicitly confirmed the edit, so an
        # approved plan may be edited back to draft through the same CAS;
        # every other CAS invariant still holds. The plain plan/edit
        # endpoint keeps allow_approved=False (draft-only).
        # clear_decision=False leaves the pending decision packet untouched:
        # the caller owns the decision lifecycle (decision/respond
        # transitions pending -> executing -> resolved/pending itself).
        cancelled = False
        async with self._lock:
            previous = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if previous is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                return None, "plan_changed"
            if previous.mode != "plan":
                return None, "mode_mismatch"
            if previous.active_plan != expected_plan:
                return None, "plan_changed"
            current_plan = previous.active_plan if isinstance(previous.active_plan, dict) else None
            current_status = current_plan.get("status") if current_plan is not None else None
            if current_plan is None or (
                current_status != "draft" and not (allow_approved and current_status == "approved")
            ):
                return None, "not_draft"
            current_task = previous.active_task if isinstance(previous.active_task, dict) else None
            if current_task is not None and current_task.get("status") == "running":
                return None, "task_running"
            edited = self._normalize_optional_object(updated_plan)
            next_state = replace(
                previous,
                active_plan=edited,
                active_task=None,
                plan_cancel=_plan_cancel_after_transition(
                    previous.plan_cancel,
                    previous.active_plan,
                    previous.active_task,
                    edited,
                    None,
                ),
                decision_packet=None if clear_decision else previous.decision_packet,
                updated_at=_utc_iso_now(),
            )
            self._sessions[session_id] = next_state
            try:
                cancelled = await self._persist_session_locked(session_id)
            except BaseException:
                # Write refused: restore the stored plan, publish
                # nothing. A cancellation after a landed write does
                # not reach here (it returns cancelled=True below).
                self._sessions[session_id] = previous
                raise
            self._prune_sessions_locked(keep_session_id=session_id)
            payload: dict[str, JSONValue] = _workflow_payload(
                session_id,
                mode=next_state.mode,
                active_plan=next_state.active_plan,
                active_task=next_state.active_task,
                auto_state=next_state.auto_state,
                auto_state_revision=next_state.auto_state_revision,
                run_stop=next_state.run_stop,
                plan_cancel=next_state.plan_cancel,
                generation_snapshot=self._generation_snapshot(session_id, next_state.run_stop),
            )
            event = self._build_event("session.workflow", payload)
            subscribers = list(next_state.subscribers.values())
            try:
                self._append_event_record_locked(next_state, event)
            except Exception:  # noqa: BLE001
                log_event(
                    logging.getLogger(__name__),
                    logging.ERROR,
                    "ui_hub.event_buffering_failed",
                    "Committed plan edit buffering failed",
                    component="ui_hub",
                    state="failed",
                    reason_code="plan_edit_buffering_failed",
                    exc_info=True,
                )
        try:
            self._publish_to_subscribers(subscribers, event)
        except Exception:  # noqa: BLE001
            log_event(
                logging.getLogger(__name__),
                logging.ERROR,
                "ui_hub.event_delivery_failed",
                "Committed plan edit delivery failed",
                component="ui_hub",
                state="failed",
                reason_code="plan_edit_delivery_failed",
                exc_info=True,
            )
        if cancelled:
            raise asyncio.CancelledError()
        return payload, None

    async def claim_run_stop_generation(
        self,
        session_id: str,
        generation_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue]:
        """A new chat generation supersedes the previous STOP settlement.

        Atomically (hub lock) claims the run_stop slot for
        ``generation_id`` and clears the previous fact, so a late
        settlement from an older generation can no longer be recorded
        as the current workflow fact (see ``record_run_stop``).
        Publishes/persists only when a fact was actually cleared.
        """
        payload, _, _, _ = await self._set_session_workflow(
            session_id,
            run_stop=None,
            run_stop_generation_id=generation_id,
            claim_run_stop_generation=True,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        return payload

    async def record_run_stop(
        self,
        session_id: str,
        *,
        generation_id: str,
        run_stop: dict[str, JSONValue],
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> bool:
        """Record a STOP settlement iff its generation still owns the slot.

        The currency check and the write happen under the same hub
        lock as the claim in ``claim_run_stop_generation``, so a newer
        generation starting concurrently either claims first (this
        record is refused: no workflow change, no SSE event, no
        persisted snapshot) or claims after (and clears the fact).
        Returns True when the fact is the session's current one.
        """
        _, recorded, _, _ = await self._set_session_workflow(
            session_id,
            run_stop=run_stop,
            run_stop_generation_id=generation_id,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        return recorded

    async def record_plan_cancel(
        self,
        session_id: str,
        *,
        plan_cancel: dict[str, JSONValue],
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> bool:
        """Record a plan-cancel settlement iff it is still current.

        The fact names its plan/task; the write is refused under the
        hub lock when the workflow has moved on to a different plan
        or task (a settlement that arrives after a new plan/execute
        belongs to the old execution only and must not become the
        current workflow fact). Returns True when recorded.
        """
        plan_id = plan_cancel.get("plan_id")
        task_id = plan_cancel.get("task_id")
        _, _, recorded, _ = await self._set_session_workflow(
            session_id,
            plan_cancel=plan_cancel,
            plan_cancel_guard=(
                plan_id if isinstance(plan_id, str) and plan_id else None,
                task_id if isinstance(task_id, str) and task_id else None,
            ),
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        return recorded

    async def set_session_workflow(
        self,
        session_id: str,
        *,
        mode: str | None = None,
        active_plan: dict[str, JSONValue] | None | object = _UNSET,
        active_task: dict[str, JSONValue] | None | object = _UNSET,
        auto_state: dict[str, JSONValue] | None | object = _UNSET,
        run_stop: dict[str, JSONValue] | None | object = _UNSET,
        plan_cancel: dict[str, JSONValue] | None | object = _UNSET,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue]:
        payload, _, _, _ = await self._set_session_workflow(
            session_id,
            mode=mode,
            active_plan=active_plan,
            active_task=active_task,
            auto_state=auto_state,
            run_stop=run_stop,
            plan_cancel=plan_cancel,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        return payload

    async def settle_rejected_auto_workflow(
        self,
        session_id: str,
        *,
        decision_id: str,
        durable_run_id: str,
        legacy_run_id: str,
        continuation_id: str,
        principal_id: str,
        expected_incarnation: str,
    ) -> bool:
        """Publish a proven Auto rejection only on its exact workflow cut."""
        _, _, _, applied = await self._set_session_workflow(
            session_id,
            expected_auto_rejection=(decision_id, durable_run_id, legacy_run_id, continuation_id),
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        return applied

    async def set_session_workflow_if_current(
        self,
        session_id: str,
        *,
        expected_workflow: Mapping[str, JSONValue],
        mode: str | None = None,
        active_plan: dict[str, JSONValue] | None | object = _UNSET,
        active_task: dict[str, JSONValue] | None | object = _UNSET,
        auto_state: dict[str, JSONValue] | None | object = _UNSET,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
        on_commit: Callable[[], None] | None = None,
    ) -> tuple[bool, dict[str, JSONValue]]:
        """Workflow transition conditional on plan-workflow identity.

        The expected identity (see ``workflow_identity_fields``) is
        checked under the same hub lock as the write, so a transition
        decided from a snapshot -- mode switch clearing the task,
        draft replacing the plan -- is refused instead of overwriting
        a plan/task that appeared or changed meanwhile (e.g. an
        execute that started a running task, which does not hold the
        agent lock). Returns ``(applied, current_workflow)``; on
        refusal nothing is written or published.

        The identity alone does not name an incarnation: a fresh
        successor with the default mode and no plan/task matches a
        snapshot taken from its predecessor. With
        ``expected_incarnation`` the principal+incarnation check
        shares the lock section (same-principal successor raises
        :class:`SessionReplacedError`, foreign/absent raises
        ``KeyError``), and ``on_commit`` runs synchronously inside
        that section after the write lands -- the mode switch uses
        it to cancel the generation token under the shared
        hub/registry lock, so a successor generation can neither
        start nor be cancelled in between.
        """
        payload, _, _, applied = await self._set_session_workflow(
            session_id,
            mode=mode,
            active_plan=active_plan,
            active_task=active_task,
            auto_state=auto_state,
            expected_workflow=expected_workflow,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
            on_commit=on_commit,
        )
        return applied, payload

    async def _set_session_workflow(
        self,
        session_id: str,
        *,
        mode: str | None = None,
        active_plan: dict[str, JSONValue] | None | object = _UNSET,
        active_task: dict[str, JSONValue] | None | object = _UNSET,
        auto_state: dict[str, JSONValue] | None | object = _UNSET,
        run_stop: dict[str, JSONValue] | None | object = _UNSET,
        run_stop_generation_id: str | None = None,
        claim_run_stop_generation: bool = False,
        plan_cancel: dict[str, JSONValue] | None | object = _UNSET,
        plan_cancel_guard: tuple[str | None, str | None] | None = None,
        expected_workflow: Mapping[str, JSONValue] | None = None,
        expected_auto_rejection: tuple[str, str, str, str] | None = None,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
        on_commit: Callable[[], None] | None = None,
    ) -> tuple[dict[str, JSONValue], bool, bool, bool]:
        cancelled = False
        subscribers: list[_SubscriberState] = []
        event: dict[str, JSONValue] | None = None
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                self._check_new_session_id(session_id)
                state = _SessionState()
                self._sessions[session_id] = state
            auto_rejection_matches = True
            if expected_auto_rejection is not None:
                decision_id, durable_id, legacy_id, continuation_id = expected_auto_rejection
                packet = state.decision_packet
                context = packet.get("context") if packet is not None else None
                resume = context.get("resume_payload") if isinstance(context, dict) else None
                current_auto = state.auto_state
                auto_rejection_matches = (
                    state.mode == "auto"
                    and packet is not None
                    and packet.get("id") == decision_id
                    and packet.get("status") == "rejected"
                    and isinstance(context, dict)
                    and context.get("session_id") == session_id
                    and context.get("source_endpoint") == "chat.tool_continue"
                    and isinstance(resume, dict)
                    and resume.get("execution_mode") == "auto"
                    and resume.get("durable_run_id") == durable_id
                    and resume.get("continuation_id") == continuation_id
                    and current_auto is not None
                    and current_auto.get("run_id") == legacy_id
                    and current_auto.get("status") in {"waiting_approval", "cancelled"}
                )
                if auto_rejection_matches and current_auto is not None:
                    if current_auto.get("status") == "waiting_approval":
                        now = _utc_iso_now()
                        previous_time = current_auto.get("updated_at")
                        if isinstance(previous_time, str) and previous_time > now:
                            now = previous_time
                        auto_state = {
                            **current_auto,
                            "status": "cancelled",
                            "approval": {"status": "rejected"},
                            "error": "cancelled_by_user",
                            "updated_at": now,
                        }
            if not auto_rejection_matches or (
                expected_workflow is not None
                and not workflow_identity_matches(
                    expected_workflow, state.mode, state.active_plan, state.active_task
                )
            ):
                # CAS refusal: the workflow identity the transition
                # was decided against is gone; write and publish
                # nothing, hand back the current workflow.
                return (
                    _workflow_payload(
                        session_id,
                        mode=state.mode,
                        active_plan=state.active_plan,
                        active_task=state.active_task,
                        auto_state=state.auto_state,
                        auto_state_revision=state.auto_state_revision,
                        run_stop=state.run_stop,
                        plan_cancel=state.plan_cancel,
                        generation_snapshot=self._generation_snapshot(session_id, state.run_stop),
                    ),
                    False,
                    False,
                    False,
                )
            # Snapshot every field this method may mutate: if the
            # persist below is refused by storage, memory must not
            # keep a workflow fact (run_stop and its generation owner
            # included) that SQLite never stored — resync would show
            # it now and a restart would resurrect the previous one.
            previous = (
                state.mode,
                state.active_plan,
                state.active_task,
                state.auto_state,
                state.auto_state_revision,
                state.run_stop,
                state.run_stop_generation_id,
                state.plan_cancel,
                state.updated_at,
            )
            changed = False
            if mode is not None:
                normalized_mode = self._normalize_mode(mode)
                if state.mode != normalized_mode:
                    state.mode = normalized_mode
                    changed = True
            if active_plan is not _UNSET:
                next_plan = self._normalize_optional_object(active_plan)
                if state.active_plan != next_plan:
                    state.active_plan = next_plan
                    changed = True
            if active_task is not _UNSET:
                next_task = self._normalize_optional_object(active_task)
                if state.active_task != next_task:
                    state.active_task = next_task
                    changed = True
            if auto_state is not _UNSET:
                next_auto_state = normalize_auto_state(auto_state)
                if next_auto_state is not None and _auto_state_is_historical(
                    state.auto_state, next_auto_state
                ):
                    next_auto_state = state.auto_state
                if state.auto_state != next_auto_state:
                    state.auto_state = next_auto_state
                    state.auto_state_revision += 1
                    changed = True
            run_stop_applied = run_stop is _UNSET
            if claim_run_stop_generation:
                # Claim + clear are one locked step: from here a late
                # settlement of any older generation is refused.
                state.run_stop_generation_id = run_stop_generation_id
            if run_stop is not _UNSET:
                if (
                    run_stop_generation_id is not None
                    and not claim_run_stop_generation
                    and state.run_stop_generation_id != run_stop_generation_id
                ):
                    # Superseded generation: its settlement stays in
                    # the cancel response only, never in the workflow.
                    run_stop_applied = False
                else:
                    run_stop_applied = True
                    next_run_stop = _normalize_run_stop(run_stop)
                    if state.run_stop != next_run_stop:
                        state.run_stop = next_run_stop
                        changed = True
            plan_cancel_applied = plan_cancel is _UNSET
            if plan_cancel is not _UNSET:
                if plan_cancel_guard is not None and plan_cancel_guard != _workflow_plan_task_ids(
                    state.active_plan, state.active_task
                ):
                    # Superseded plan/task: its settlement stays in
                    # the cancel response only, never in the workflow.
                    plan_cancel_applied = False
                else:
                    plan_cancel_applied = True
                    next_plan_cancel = _normalize_plan_cancel(plan_cancel)
                    if state.plan_cancel != next_plan_cancel:
                        state.plan_cancel = next_plan_cancel
                        changed = True
            else:
                # No explicit fact: the shared transition principle
                # decides whether the previous execution's fact
                # survives this write (see _plan_cancel_after_transition).
                next_plan_cancel = _plan_cancel_after_transition(
                    state.plan_cancel,
                    previous[1],
                    previous[2],
                    state.active_plan,
                    state.active_task,
                )
                if state.plan_cancel != next_plan_cancel:
                    state.plan_cancel = next_plan_cancel
                    changed = True
            reconciled_plan_cancel = _plan_cancel_reconciled(
                state.plan_cancel, state.active_plan, state.active_task
            )
            if reconciled_plan_cancel != state.plan_cancel:
                state.plan_cancel = reconciled_plan_cancel
                changed = True
            if changed:
                state.updated_at = _utc_iso_now()
                try:
                    cancelled = await self._persist_session_locked(session_id)
                except BaseException:
                    # A confirmed write refusal (the uninterruptible
                    # funnel re-raises the storage error, including
                    # when cancellation raced it): restore the
                    # previous fact and owner, publish nothing.
                    (
                        state.mode,
                        state.active_plan,
                        state.active_task,
                        state.auto_state,
                        state.auto_state_revision,
                        state.run_stop,
                        state.run_stop_generation_id,
                        state.plan_cancel,
                        state.updated_at,
                    ) = previous
                    raise
                if state.mode != previous[0]:
                    state.workspace_selection_revision = uuid.uuid4().hex
                # Cancellation may have arrived while waiting, but
                # the write itself landed: memory and storage already
                # agree on the new fact, so it stays installed and
                # the regular session.workflow event is still
                # recorded and delivered below — an open tab must
                # not keep the old fact until a resync while GET
                # already serves the new one. Only then does the
                # cancellation propagate.
                self._prune_sessions_locked(keep_session_id=session_id)
            if on_commit is not None:
                # Synchronous commit hook inside the hub-lock
                # section, after the write landed: the caller binds
                # a side effect that must not split from the
                # incarnation/workflow checks above (desktop-exit
                # generation cancel under the shared lock). It must
                # not raise or await.
                on_commit()
            # Built after on_commit so the generation fact in the
            # payload/event already reflects a token it cancelled.
            payload: dict[str, JSONValue] = _workflow_payload(
                session_id,
                mode=state.mode,
                active_plan=state.active_plan,
                active_task=state.active_task,
                auto_state=state.auto_state,
                auto_state_revision=state.auto_state_revision,
                run_stop=state.run_stop,
                plan_cancel=state.plan_cancel,
                generation_snapshot=self._generation_snapshot(session_id, state.run_stop),
            )
            if changed:
                subscribers = list(state.subscribers.values())
                event = self._build_event("session.workflow", payload)
                self._append_event_record_locked(state, event)
        if subscribers and event is not None:
            self._publish_to_subscribers(subscribers, event)
        if cancelled:
            raise asyncio.CancelledError()
        return payload, run_stop_applied, plan_cancel_applied, True

    async def append_message(
        self,
        session_id: str,
        message: dict[str, JSONValue],
        *,
        lane: MessageLane = "chat",
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> dict[str, JSONValue]:
        if expected_incarnation is None:
            # Legacy unbound call shape: internal wrappers around
            # _append_message (admission fencing in tests and
            # runtime) keep their exact signature.
            appended, _ = await self._append_message(session_id, message, lane=lane)
        else:
            appended, _ = await self._append_message(
                session_id,
                message,
                lane=lane,
                principal_id=principal_id,
                expected_incarnation=expected_incarnation,
            )
        return appended

    async def append_message_with_history(
        self,
        session_id: str,
        message: dict[str, JSONValue],
        *,
        lane: MessageLane,
        expected_history: list[dict[str, JSONValue]],
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> list[dict[str, JSONValue]]:
        if expected_incarnation is None:
            # Legacy unbound call shape, as in append_message.
            _, history = await self._append_message(
                session_id, message, lane=lane, expected_history=expected_history
            )
        else:
            _, history = await self._append_message(
                session_id,
                message,
                lane=lane,
                expected_history=expected_history,
                principal_id=principal_id,
                expected_incarnation=expected_incarnation,
            )
        return history

    async def append_bounded_auto_result(
        self,
        publication: BoundedAutoPublication,
        message: dict[str, JSONValue],
        *,
        expected_history: list[dict[str, JSONValue]],
    ) -> list[dict[str, JSONValue]]:
        """Persist final assistant output only on the exact live bounded generation.

        STOP and the Hub state CAS share the transcript mutation lock. The
        cross-store model/approval proof is checked separately by the caller.
        """
        scope = publication.expected.scope
        _, history = await self._append_message(
            scope.session_id,
            message,
            lane="chat",
            expected_history=expected_history,
            principal_id=scope.principal_id,
            expected_incarnation=publication.expected.incarnation,
            bounded_publication=publication,
        )
        return history

    async def _append_message(
        self,
        session_id: str,
        message: dict[str, JSONValue],
        *,
        lane: MessageLane = "chat",
        expected_history: list[dict[str, JSONValue]] | None = None,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
        bounded_publication: BoundedAutoPublication | None = None,
    ) -> tuple[dict[str, JSONValue], list[dict[str, JSONValue]]]:
        normalized_message = _normalize_message_payload(message)
        normalized_message["lane"] = _normalize_message_lane(lane)
        event: dict[str, JSONValue] | None = None
        trimmed_events: list[dict[str, JSONValue]] = []
        cancelled = False
        subscribers: list[_SubscriberState] = []

        def check_bounded_publication() -> None:
            if bounded_publication is None:
                return
            expected = bounded_publication.expected
            if (
                bounded_publication.committed
                or lane != "chat"
                or normalized_message.get("role") != "assistant"
                or expected_history is None
                or not expected_history
                or expected_history[-1].get("role") != "user"
                or normalized_message.get("parent_user_message_id")
                != expected_history[-1].get("message_id")
                or expected.scope.session_id != session_id
                or expected.scope.principal_id != principal_id
                or expected.incarnation != expected_incarnation
                or self._capture_bounded_auto_state_locked(
                    expected.scope,
                    expected_incarnation=expected.incarnation,
                    registry=bounded_publication.registry,
                    generation=bounded_publication.generation,
                )
                != expected
            ):
                raise MessageHistoryConflictError("Bounded final publication changed")

        async with self._lock:
            # With an expected incarnation the append binds to the
            # incarnation verified at admission (same-principal
            # successor raises SessionReplacedError, foreign/absent
            # raises KeyError): the stale message is not appended
            # to -- or published on -- a successor, and an absent
            # id is not recreated as a legacy session.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                # Bound before creating the legacy session, so a
                # refused oversize append leaves no empty session.
                _check_message_bounds(normalized_message)
                self._check_new_session_id(session_id)
                state = _SessionState()
                self._sessions[session_id] = state
            check_bounded_publication()
            existing_message = next(
                (
                    message
                    for message in state.messages
                    if message.get("message_id") == normalized_message["message_id"]
                ),
                None,
            )
            if isinstance(self._storage, SQLiteUISessionStorage) and state.transcript_initialized:
                # The ID may be cold. Check durable identity with the token
                # observed when this state was loaded/committed, never a new one.
                await asyncio.to_thread(
                    self._storage.assert_replay_not_erased,
                    session_id,
                    state.principal_id,
                    {
                        value
                        for field in ("message_id", "parent_user_message_id")
                        if isinstance(value := normalized_message.get(field), str) and value
                    },
                    expected_transcript_revision=state.transcript_revision,
                )
                existing_message = await asyncio.to_thread(
                    self._storage.find_original_message,
                    session_id,
                    state.principal_id,
                    cast(str, normalized_message["message_id"]),
                    expected_transcript_revision=state.transcript_revision,
                )
            if existing_message is not None:
                if bounded_publication is not None:
                    raise MessageHistoryConflictError("Bounded final publication already exists")
                # Idempotent append: a repeated message_id returns the stored
                # message and publishes no second event, so memory and the
                # persisted snapshot cannot diverge into two copies. This
                # also makes an append_message_with_history retry safe: the
                # returned history already contains the message exactly once.
                result = dict(existing_message)
                if isinstance(self._storage, SQLiteUISessionStorage):
                    _check_message_bounds(result)
                result.pop("seq", None)
                return result, self._messages_for_lane(state.messages, lane=lane)
            # After the incarnation check (foreign/absent stay
            # KeyError, not an oracle) and the idempotent lookup
            # (a retry of a stored legacy oversize message returns
            # the stored copy), before any mutation.
            _check_message_bounds(normalized_message)
            if (
                expected_history is not None
                and self._messages_for_lane(state.messages, lane=lane) != expected_history
            ):
                raise MessageHistoryConflictError("Accepted history changed")
            check_bounded_publication()
            previous_messages = state.messages
            state.messages = [*previous_messages, normalized_message]
            trimmed_ids_by_lane: dict[str, list[JSONValue]] = {}
            if (
                self._max_messages_per_session > 0
                and len(state.messages) > self._max_messages_per_session
            ):
                trimmed = state.messages[: -self._max_messages_per_session]
                for message in trimmed:
                    message_id = message.get("message_id")
                    if isinstance(message_id, str):
                        trimmed_lane: str = _normalize_message_lane(message.get("lane"))
                        trimmed_ids_by_lane.setdefault(trimmed_lane, []).append(message_id)
                state.messages = state.messages[-self._max_messages_per_session :]
            history = self._messages_for_lane(state.messages, lane=lane)
            state.updated_at = _utc_iso_now()
            try:
                cancelled = await self._persist_session_state_locked_uninterruptible(
                    session_id,
                    state,
                    transcript_delta=TranscriptDelta(accepted_messages=(normalized_message,)),
                )
            except Exception:
                # Roll back: an unpersisted message must not satisfy the
                # idempotent-append check on retry, or the retry would
                # report success without persisting or publishing.
                state.messages = previous_messages
                raise
            if bounded_publication is not None:
                # Persistence has returned a confirmed commit. Even if the
                # caller was cancelled during that commit, do not mislabel
                # the durable transcript as refused.
                object.__setattr__(bounded_publication, "_committed", True)
            state.history_revision = uuid.uuid4().hex
            self._prune_sessions_locked(keep_session_id=session_id)
            subscribers = list(state.subscribers.values())
            event = self._build_event(
                "message.append",
                {
                    "session_id": session_id,
                    "lane": _normalize_message_lane(lane),
                    "message": dict(normalized_message),
                },
            )
            self._append_event_record_locked(state, event)
            # Retention trimming is a removal subscribers must observe
            # (grouped by each trimmed message's own lane so lane-filtered
            # streams see it), or observing tabs grow history the server
            # no longer has.
            for trimmed_lane, trimmed_ids in trimmed_ids_by_lane.items():
                trimmed_event = self._build_event(
                    "messages.removed",
                    {
                        "session_id": session_id,
                        "lane": trimmed_lane,
                        "message_ids": trimmed_ids,
                    },
                )
                self._append_event_record_locked(state, trimmed_event)
                trimmed_events.append(trimmed_event)
        if event is None:
            return dict(normalized_message), history
        self._publish_to_subscribers(subscribers, event)
        for trimmed_event in trimmed_events:
            self._publish_to_subscribers(subscribers, trimmed_event)
        if cancelled:
            # The message is persisted and published; only now propagate
            # the cancellation so subscribers are not left without the
            # final (a retry would hit the idempotent early return).
            raise asyncio.CancelledError()
        return dict(normalized_message), history

    def _regeneration_history_locked(
        self,
        state: _SessionState,
        *,
        expected_revision: str,
        assistant_message_id: str,
        parent_user_message_id: str,
    ) -> list[dict[str, JSONValue]]:
        messages = self._messages_for_lane(state.messages, lane="chat")
        if (
            state.history_revision != expected_revision
            or len(messages) < 2
            or messages[-1].get("role") != "assistant"
            or messages[-1].get("message_id") != assistant_message_id
            or messages[-1].get("parent_user_message_id") != parent_user_message_id
            or messages[-2].get("role") != "user"
            or messages[-2].get("message_id") != parent_user_message_id
            or sum(m.get("message_id") == assistant_message_id for m in state.messages) != 1
            or sum(m.get("message_id") == parent_user_message_id for m in state.messages) != 1
        ):
            raise MessageHistoryConflictError("Regeneration target/history changed")
        return messages

    async def capture_regeneration_history(
        self,
        session_id: str,
        *,
        principal_id: str,
        expected_incarnation: str,
        expected_revision: str,
        assistant_message_id: str,
        parent_user_message_id: str,
    ) -> list[dict[str, JSONValue]]:
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError("session not found")
            return self._regeneration_history_locked(
                state,
                expected_revision=expected_revision,
                assistant_message_id=assistant_message_id,
                parent_user_message_id=parent_user_message_id,
            )

    async def replace_regenerated_response(
        self,
        session_id: str,
        response: dict[str, JSONValue],
        *,
        principal_id: str,
        expected_incarnation: str,
        expected_revision: str,
        assistant_message_id: str,
        parent_user_message_id: str,
        cancellation_token: asyncio.Event,
    ) -> SessionHistory | None:
        """CAS the final answer and output in a single persisted session snapshot.

        STOP and the CAS share the hub/registry lock: cancellation before
        admission leaves the old response intact. Once the write is admitted
        it is settled exactly like an ordinary message append. Storage failure
        cannot install or publish the candidate. Existing clients see the new
        answer then removal via two existing must-deliver events, never a
        committed empty history between those events.
        """
        normalized = _normalize_message_payload(response)
        _check_message_bounds(normalized)
        if (
            normalized.get("role") != "assistant"
            or normalized.get("lane") != "chat"
            or normalized.get("parent_user_message_id") != parent_user_message_id
            or normalized.get("message_id") == assistant_message_id
        ):
            raise ValueError("Invalid regenerated response")
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError("session not found")
            self._regeneration_history_locked(
                state,
                expected_revision=expected_revision,
                assistant_message_id=assistant_message_id,
                parent_user_message_id=parent_user_message_id,
            )
            if cancellation_token.is_set():
                return None
            if any(
                message.get("message_id") == normalized["message_id"] for message in state.messages
            ):
                raise ValueError("Regeneration message id already exists")
            next_messages = [
                normalized
                if (
                    message.get("message_id") == assistant_message_id
                    and _normalize_message_lane(message.get("lane"), default="chat") == "chat"
                )
                else message
                for message in state.messages
            ]
            now = _utc_iso_now()
            next_state = replace(
                state,
                messages=next_messages,
                history_revision=uuid.uuid4().hex,
                output_text=_bounded_session_output(cast(str, normalized["content"])),
                output_updated_at=now,
                updated_at=now,
            )
            cancelled = await self._persist_session_state_locked_uninterruptible(
                session_id,
                next_state,
                transcript_delta=TranscriptDelta(
                    accepted_messages=(normalized,),
                    erased_message_ids=(assistant_message_id,),
                    replacement_ids=((assistant_message_id, cast(str, normalized["message_id"])),),
                ),
            )
            self._sessions[session_id] = next_state
            self._prune_sessions_locked(keep_session_id=session_id)
            subscribers = list(next_state.subscribers.values())
            events = [
                self._build_event(
                    "message.append",
                    {"session_id": session_id, "lane": "chat", "message": dict(normalized)},
                ),
                self._build_event(
                    "messages.removed",
                    {
                        "session_id": session_id,
                        "lane": "chat",
                        "message_ids": [assistant_message_id],
                    },
                ),
            ]
            if isinstance(self._storage, SQLiteUISessionStorage):
                # The durable replacement erased the old assistant original.
                # Preserve the new ordered effects, but never replay the prior
                # buffer (which can still contain the erased content/output).
                next_state.event_buffer.clear()
                next_state.events_evicted = True
            for event in events:
                self._append_event_record_locked(next_state, event)
            history = SessionHistory(
                self._messages_for_lane(next_state.messages, lane="chat"),
                next_state.history_revision,
            )
        for event in events:
            self._publish_to_subscribers(subscribers, event)
        if cancelled:
            raise asyncio.CancelledError()
        return history

    async def delete_last_message_pair(
        self,
        session_id: str,
        *,
        lane: MessageLane = "chat",
        expected_assistant_message_id: str | None = None,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> tuple[list[dict[str, JSONValue]] | None, list[dict[str, JSONValue]]]:
        """Remove the last pair; return (removed, remaining lane).

        The remaining messages are snapshotted under the same
        lock section: refetching them by id afterwards could
        read a successor incarnation installed in between.
        ``removed`` is ``None`` when the session (or the bound
        incarnation) is missing/foreign.
        """
        normalized_lane = _normalize_message_lane(lane)
        event: dict[str, JSONValue] | None = None
        resync: dict[str, JSONValue] | None = None
        cancelled = False
        subscribers: list[_SubscriberState] = []
        remaining: list[dict[str, JSONValue]] = []
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return None, []
            remaining = self._messages_for_lane(state.messages, lane=normalized_lane)
            if expected_assistant_message_id is not None and not any(
                message.get("message_id") == expected_assistant_message_id
                for message in state.messages
            ):
                return [], remaining
            lane_indices = [
                index
                for index, message in enumerate(state.messages)
                if _normalize_message_lane(message.get("lane"), default="chat") == normalized_lane
            ]
            if len(lane_indices) < 2:
                return [], remaining
            user_index, assistant_index = lane_indices[-2:]
            if (
                expected_assistant_message_id is not None
                and state.messages[assistant_index].get("message_id")
                != expected_assistant_message_id
            ):
                raise ValueError("Regeneration target is no longer the last response")
            user_message = state.messages[user_index]
            assistant_message = state.messages[assistant_index]
            if user_message.get("role") != "user" or assistant_message.get("role") != "assistant":
                return [], remaining
            user_id = user_message.get("message_id")
            parent_id = assistant_message.get("parent_user_message_id")
            if parent_id is not None and parent_id != user_id:
                return [], remaining
            assistant_id = assistant_message.get("message_id")
            if not isinstance(user_id, str) or not isinstance(assistant_id, str):
                return [], remaining
            removed = [dict(user_message), dict(assistant_message)]
            previous_messages = state.messages
            state.messages = [
                message
                for index, message in enumerate(previous_messages)
                if index not in {user_index, assistant_index}
            ]
            previous_updated_at = state.updated_at
            post_erase_ids = {message.get("message_id") for message in state.messages}
            state.updated_at = _utc_iso_now()
            try:
                cancelled = await self._persist_session_state_locked_uninterruptible(
                    session_id,
                    state,
                    transcript_delta=TranscriptDelta(erased_message_ids=(user_id, assistant_id)),
                    refill_hot_tail=self._max_messages_per_session > 0,
                )
            except Exception:
                state.messages = previous_messages
                state.updated_at = previous_updated_at
                raise
            state.history_revision = uuid.uuid4().hex
            self._prune_sessions_locked(keep_session_id=session_id)
            subscribers = list(state.subscribers.values())
            event = self._build_event(
                "messages.removed",
                {
                    "session_id": session_id,
                    "lane": normalized_lane,
                    "message_ids": [user_id, assistant_message.get("message_id")],
                },
            )
            self._append_event_record_locked(state, event)
            if isinstance(self._storage, SQLiteUISessionStorage):
                # Old replay events may contain the explicitly erased
                # originals or omit newly visible cold messages. They
                # cannot describe the current projection. Invalidate the
                # cursor history; reconnect uses existing stale resync.
                state.event_buffer.clear()
                state.events_evicted = True
                if any(
                    message.get("message_id") not in post_erase_ids for message in state.messages
                ):
                    resync = self._build_resync_required_event(
                        session_id=session_id, reason="history_refilled", resync_only=True
                    )
            remaining = self._messages_for_lane(state.messages, lane=normalized_lane)
        if event is not None:
            self._publish_to_subscribers(subscribers, event)
        if resync is not None:
            self._publish_to_subscribers(subscribers, resync)
        if cancelled:
            raise asyncio.CancelledError()
        return removed, remaining

    def _check_subscriber_admission_locked(self, state: _SessionState) -> None:
        # One admission point for every subscribe path, under the hub
        # lock so concurrent subscribes cannot race past the budget.
        if len(state.subscribers) >= self._max_subscribers_per_session:
            raise SubscriberCapacityError("subscriber capacity exceeded")
        total = sum(len(item.subscribers) for item in self._sessions.values())
        if total >= self._max_total_subscribers:
            raise SubscriberCapacityError("subscriber capacity exceeded")

    async def subscribe(
        self,
        session_id: str,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> asyncio.Queue[dict[str, JSONValue]]:
        queue: asyncio.Queue[dict[str, JSONValue]] = asyncio.Queue(
            maxsize=self._subscriber_queue_maxsize
        )
        async with self._lock:
            # With an expected incarnation the subscription binds to
            # the incarnation whose ownership was verified: a
            # same-principal successor raises SessionReplacedError,
            # a foreign or absent one raises KeyError (missing, no
            # existence oracle), and no subscriber is registered on
            # the successor. The check precedes admission so a
            # capacity refusal cannot oracle a foreign successor.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError(session_id)
            self._check_subscriber_admission_locked(state)
            subscriber = _SubscriberState(session_id=session_id, queue=queue)
            state.subscribers[queue] = subscriber
            self._flush_pending_resync(subscriber)
        return queue

    async def subscribe_with_initial_snapshot(
        self,
        session_id: str,
        *,
        last_event_id: str | None,
        from_start: bool = False,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> tuple[
        asyncio.Queue[dict[str, JSONValue]],
        list[dict[str, JSONValue]],
        bool,
        dict[str, JSONValue],
        dict[str, JSONValue],
    ]:
        """Subscribe and build the reconnect snapshot in one lock section.

        Returns (queue, replay_events, stale_last_event_id,
        status_event, workflow_event). Registering the subscriber,
        slicing the replay buffer and reading status/workflow --
        active_generation and run_stop included -- happen under the
        same lock acquisition, so every event queued live after
        this point is strictly newer than the snapshot and every
        replayed event strictly older. Building the snapshot after
        subscribing (the old sequence) let an event published in
        between land in the live queue yet predate the snapshot,
        so its stale workflow could overwrite the fresh one.
        """
        queue: asyncio.Queue[dict[str, JSONValue]] = asyncio.Queue(
            maxsize=self._subscriber_queue_maxsize
        )
        normalized_last_id = (
            last_event_id.strip()
            if isinstance(last_event_id, str) and last_event_id.strip()
            else None
        )
        async with self._lock:
            # Incarnation binding as in subscribe(): the check, the
            # admission, the registration, the replay slice and the
            # snapshot are one lock section, so a successor installed
            # after ownership was verified refuses typed instead of
            # serving its replay/snapshot/live events to the stale
            # subscriber, and no subscriber lands on the successor.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                raise KeyError(session_id)
            self._check_subscriber_admission_locked(state)
            subscriber = _SubscriberState(session_id=session_id, queue=queue)
            state.subscribers[queue] = subscriber
            self._flush_pending_resync(subscriber)
            self._trim_event_buffer_locked(state)
            replay: list[dict[str, JSONValue]] = []
            stale_last_event_id = False
            if normalized_last_id is None and from_start:
                # Genuine cursorless connect: replay the whole
                # bounded buffer, exactly like the terminal
                # surface. Message events published before the
                # connect -- in particular between the client's
                # REST snapshot fetch and this subscribe -- are
                # delivered instead of being lost until a later
                # resync refetch. The slice is taken in this same
                # lock section as the subscription and the initial
                # snapshot below, so replayed events predate the
                # snapshot and live-queued events postdate it; the
                # handler suppresses any replay/live overlap by
                # event id. An already-evicted prefix is reported
                # through stale_last_event_id so the handler can
                # signal replay_truncated after the surviving
                # suffix instead of presenting it as complete.
                replay = [dict(record.event) for record in state.event_buffer]
                stale_last_event_id = state.events_evicted
            elif normalized_last_id is not None:
                if not state.event_buffer:
                    stale_last_event_id = True
                else:
                    events = list(state.event_buffer)
                    replay_start = -1
                    for idx, record in enumerate(events):
                        if record.event_id == normalized_last_id:
                            replay_start = idx + 1
                            break
                    if replay_start < 0:
                        stale_last_event_id = True
                    else:
                        replay = [dict(record.event) for record in events[replay_start:]]
            # The initial snapshot is taken at a known buffer
            # position, so it carries that position as its id: the
            # tail event id at snapshot time (no id when the buffer
            # is empty). A freshly minted id is not in the buffer,
            # so a client whose last seen event is the snapshot
            # (the normal EventSource Last-Event-ID after connect)
            # reconnected stale and lost the replay of everything
            # published after the snapshot. With the tail id the
            # reconnect replays exactly the events after the
            # snapshot, and a stale/ambiguous reconnect recovers in
            # one step: resync signal (no id), then the snapshot
            # re-anchors the cursor at the tail.
            cursor_id = state.event_buffer[-1].event_id if state.event_buffer else None
            status_event = self._build_snapshot_event(
                "status",
                self._status_payload(session_id, state.status_state),
                cursor_id=cursor_id,
            )
            workflow_event = self._build_snapshot_event(
                "session.workflow",
                _workflow_payload(
                    session_id,
                    mode=state.mode,
                    active_plan=state.active_plan,
                    active_task=state.active_task,
                    auto_state=state.auto_state,
                    auto_state_revision=state.auto_state_revision,
                    run_stop=state.run_stop,
                    plan_cancel=state.plan_cancel,
                    generation_snapshot=self._generation_snapshot(session_id, state.run_stop),
                ),
                cursor_id=cursor_id,
            )
        return queue, replay, stale_last_event_id, status_event, workflow_event

    async def unsubscribe(
        self,
        session_id: str,
        queue: asyncio.Queue[dict[str, JSONValue]],
    ) -> None:
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return
            state.subscribers.pop(queue, None)

    async def publish(
        self,
        session_id: str,
        event: dict[str, JSONValue],
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> None:
        subscribers: list[_SubscriberState] = []
        events: list[dict[str, JSONValue]] = []
        cancelled = False
        async with self._lock:
            # With an expected incarnation the publication (and
            # the auto_state record an auto.progress event makes)
            # binds to the incarnation verified at admission:
            # same-principal successor raises SessionReplacedError,
            # foreign/absent raises KeyError, nothing is published
            # to or recorded on the successor.
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                return
            previous_auto = (
                state.auto_state,
                state.auto_state_revision,
                state.updated_at,
            )
            publish_workflow = False
            if event.get("type") == "auto.progress":
                # Snapshot endpoints derive mode_transitions from the
                # stored auto_state. Progress that only reaches live
                # subscribers would leave resync/initial snapshots
                # permitting Desktop and leaving Auto during an active
                # run, so record it as the session's auto_state too.
                payload = event.get("payload")
                if isinstance(payload, dict):
                    progress_state = normalize_auto_state(payload.get("auto_state"))
                    if progress_state is not None:
                        if _auto_state_is_historical(state.auto_state, progress_state):
                            # Historical progress published after a
                            # fresher state was recorded: keep the
                            # snapshot and revision authoritative, and
                            # deliver the stored state instead of
                            # rolling subscribers back.
                            payload["auto_state"] = (
                                dict(state.auto_state)
                                if state.auto_state is not None
                                else progress_state
                            )
                        elif state.auto_state != progress_state:
                            was_active = auto_run_active(state.auto_state)
                            state.auto_state = progress_state
                            state.auto_state_revision += 1
                            # The derived mode_transitions depend on
                            # whether an Auto run is active, so a flip
                            # of that flag (run start as well as
                            # finish) must publish the workflow pair:
                            # auto.progress alone only updates
                            # auto_state on clients, and a second tab
                            # would keep Desktop / leaving Auto
                            # visually available during the run (or
                            # disabled after it). Ticks that keep the
                            # flag publish no workflow.
                            publish_workflow = (
                                was_active != auto_run_active(progress_state)
                                or progress_state.get("status") in AUTO_RUN_TERMINAL_STATUSES
                            )
                        payload["auto_state_revision"] = state.auto_state_revision
            hydrated = self._ensure_event_fields(event)
            if publish_workflow:
                # auto.progress alone does not carry mode_transitions,
                # and a later set_session_workflow with the same
                # recorded state sees no change and publishes nothing:
                # tabs that restored during the run would keep stale
                # transitions. Publish the derived workflow pair with
                # the progress that flipped the active flag (or
                # recorded a terminal state), and persist the state
                # it records. Persist before recording either event:
                # a refused write records/publishes nothing and rolls
                # the auto_state back, while a cancellation after the
                # landed write still records and delivers both
                # events before propagating below.
                state.updated_at = _utc_iso_now()
                try:
                    cancelled = await self._persist_session_locked(session_id)
                except BaseException:
                    (
                        state.auto_state,
                        state.auto_state_revision,
                        state.updated_at,
                    ) = previous_auto
                    raise
            self._append_event_record_locked(state, hydrated)
            events.append(hydrated)
            if publish_workflow:
                workflow_event = self._build_event(
                    "session.workflow",
                    _workflow_payload(
                        session_id,
                        mode=state.mode,
                        active_plan=state.active_plan,
                        active_task=state.active_task,
                        auto_state=state.auto_state,
                        auto_state_revision=state.auto_state_revision,
                        run_stop=state.run_stop,
                        plan_cancel=state.plan_cancel,
                        generation_snapshot=self._generation_snapshot(session_id, state.run_stop),
                    ),
                )
                self._append_event_record_locked(state, workflow_event)
                events.append(workflow_event)
            subscribers = list(state.subscribers.values())
        for published in events:
            self._publish_to_subscribers(subscribers, published)
        if cancelled:
            raise asyncio.CancelledError()

    async def set_session_workflow_and_decision(
        self,
        session_id: str,
        *,
        mode: str,
        active_plan: dict[str, JSONValue] | None,
        active_task: dict[str, JSONValue] | None,
        decision: dict[str, JSONValue] | None,
        expected_decision_id: str | None = None,
        expected_decision_status: str | None = None,
        plan_cancel: dict[str, JSONValue] | None | object = _UNSET,
        expected_workflow: Mapping[str, JSONValue] | None = None,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> bool:
        async with self._lock:
            # With an expected incarnation the workflow/decision
            # identity CAS below is not enough: an imported copy
            # carries the same plan/task/decision identity, so the
            # write also binds to the incarnation verified at
            # admission (same-principal successor raises
            # SessionReplacedError, foreign/absent reads missing).
            previous = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if previous is None:
                raise ValueError("session_not_found")
            if expected_workflow is not None and not workflow_identity_matches(
                expected_workflow, previous.mode, previous.active_plan, previous.active_task
            ):
                # The plan/task identity this transition was decided
                # against changed meanwhile (e.g. execute started a
                # running task after a cancel snapshot): refuse the
                # whole workflow+decision write, publish nothing.
                return False
            if expected_decision_id is not None:
                current = previous.decision_packet
                if (
                    current is None
                    or current.get("id") != expected_decision_id
                    or current.get("status") != expected_decision_status
                ):
                    return False
            if plan_cancel is not _UNSET:
                next_plan_cancel = _normalize_plan_cancel(plan_cancel)
            else:
                # Same reset principle as _set_session_workflow: a
                # plan change or a task start (including a different
                # task for the same plan) supersedes the fact.
                next_plan_cancel = _plan_cancel_after_transition(
                    previous.plan_cancel,
                    previous.active_plan,
                    previous.active_task,
                    active_plan,
                    active_task,
                )
            next_state = replace(
                previous,
                mode=self._normalize_mode(mode),
                active_plan=dict(active_plan) if active_plan is not None else None,
                active_task=dict(active_task) if active_task is not None else None,
                plan_cancel=next_plan_cancel,
                decision_packet=dict(decision) if decision is not None else None,
                last_decision_id=str(decision["id"]) if decision is not None else None,
                updated_at=_utc_iso_now(),
            )
            events = [
                self._build_event(
                    "decision.packet",
                    {
                        "session_id": session_id,
                        "decision": decision,
                        "cleared": decision is None,
                    },
                ),
                self._build_event(
                    "session.workflow",
                    _workflow_payload(
                        session_id,
                        mode=next_state.mode,
                        active_plan=active_plan,
                        active_task=active_task,
                        auto_state=next_state.auto_state,
                        auto_state_revision=next_state.auto_state_revision,
                        run_stop=next_state.run_stop,
                        plan_cancel=next_state.plan_cancel,
                        generation_snapshot=self._generation_snapshot(
                            session_id, next_state.run_stop
                        ),
                    ),
                ),
            ]
            self._sessions[session_id] = next_state
            try:
                cancelled = await self._persist_session_state_locked_uninterruptible(
                    session_id, next_state
                )
            except Exception:
                self._sessions[session_id] = previous
                raise
            subscribers = list(next_state.subscribers.values())
            try:
                for event in events:
                    self._append_event_record_locked(next_state, event)
            except Exception:  # noqa: BLE001
                log_event(
                    logging.getLogger(__name__),
                    logging.ERROR,
                    "ui_hub.event_buffering_failed",
                    "Committed approval event buffering failed",
                    component="ui_hub",
                    state="failed",
                    reason_code="approval_buffering_failed",
                    exc_info=True,
                )
        for event in events:
            try:
                self._publish_to_subscribers(subscribers, event)
            except Exception:  # noqa: BLE001
                log_event(
                    logging.getLogger(__name__),
                    logging.ERROR,
                    "ui_hub.event_delivery_failed",
                    "Committed approval event delivery failed",
                    component="ui_hub",
                    state="failed",
                    reason_code="approval_delivery_failed",
                    exc_info=True,
                )
        if cancelled:
            raise asyncio.CancelledError()
        return True

    async def set_session_decision(
        self,
        session_id: str,
        decision: dict[str, JSONValue] | None,
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> None:
        await self._set_session_decision(
            session_id,
            decision,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )

    async def clear_session_decision_if_current(
        self,
        session_id: str,
        *,
        expected_id: str | None,
        expected_status: str | None,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> bool:
        """Clear the decision iff it is still the expected one.

        Decision cleanup decided from a snapshot (execute start,
        mode switch) must not clear a decision that appeared or
        changed meanwhile -- e.g. a waiting-approval decision the
        runner published after the snapshot. Returns True when the
        expected decision is gone (cleared here or already absent).
        """
        return await self._set_session_decision(
            session_id,
            None,
            expected_decision=(expected_id, expected_status),
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )

    async def set_session_decision_if_workflow_current(
        self,
        session_id: str,
        decision: dict[str, JSONValue] | None,
        *,
        expected_workflow: Mapping[str, JSONValue],
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> bool:
        """Publish a decision iff the workflow identity still holds.

        Decision creation decided from a snapshot (plan-execute
        confirmation) must not land on a plan/task that changed
        meanwhile -- e.g. an execute that already started, whose
        waiting-approval decision the stale confirmation would
        displace. Check and write share the hub lock.
        """
        return await self._set_session_decision(
            session_id,
            decision,
            expected_workflow=expected_workflow,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )

    async def _set_session_decision(
        self,
        session_id: str,
        decision: dict[str, JSONValue] | None,
        *,
        expected_decision: tuple[str | None, str | None] | None = None,
        expected_workflow: Mapping[str, JSONValue] | None = None,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> bool:
        event: dict[str, JSONValue] | None = None
        decision_payload: dict[str, JSONValue] | None = None
        cancelled = False
        subscribers: list[_SubscriberState] = []
        async with self._lock:
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                if expected_incarnation is not None:
                    raise KeyError("session not found")
                self._check_new_session_id(session_id)
                state = _SessionState()
                self._sessions[session_id] = state
            previous_decision = (
                dict(state.decision_packet) if state.decision_packet is not None else None
            )
            if expected_workflow is not None and not workflow_identity_matches(
                expected_workflow, state.mode, state.active_plan, state.active_task
            ):
                return False
            if expected_decision is not None:
                current_id = previous_decision.get("id") if previous_decision is not None else None
                current_status = (
                    previous_decision.get("status") if previous_decision is not None else None
                )
                if (
                    current_id if isinstance(current_id, str) else None,
                    current_status if isinstance(current_status, str) else None,
                ) != expected_decision:
                    return False
            next_decision = dict(decision) if decision is not None else None
            if previous_decision == next_decision:
                return True
            state.decision_packet = next_decision
            state.updated_at = _utc_iso_now()
            # No rollback on persist failure: the in-memory decision is
            # the live state callers observe (session-end close relies on
            # it surviving a persistence failure).
            cancelled = await self._persist_session_state_locked_uninterruptible(session_id, state)
            self._prune_sessions_locked(keep_session_id=session_id)
            if state.decision_packet is None:
                state.last_decision_id = None
                self._schedule_decision_expiry(session_id, None)
                # Clearing is a state change other tabs must observe: publish
                # an explicit cleared packet instead of leaving subscribers
                # with a stale pending decision.
                subscribers = list(state.subscribers.values())
                event = self._build_event(
                    "decision.packet",
                    {"session_id": session_id, "decision": None, "cleared": True},
                )
                self._append_event_record_locked(state, event)
            else:
                decision_id = state.decision_packet.get("id")
                if isinstance(decision_id, str):
                    state.last_decision_id = decision_id
                else:
                    state.last_decision_id = None
                subscribers = list(state.subscribers.values())
                decision_payload = dict(state.decision_packet)
                event = self._build_event(
                    "decision.packet",
                    {
                        "session_id": session_id,
                        "decision": decision_payload,
                        "cleared": False,
                    },
                )
                self._append_event_record_locked(state, event)
        if event is None:
            return True
        self._publish_to_subscribers(subscribers, event)
        if decision_payload is not None:
            self._schedule_decision_expiry(session_id, decision_payload)
        if cancelled:
            raise asyncio.CancelledError()
        return True

    async def transition_session_decision(
        self,
        session_id: str,
        *,
        expected_id: str | None,
        expected_status: str | None,
        next_decision: dict[str, JSONValue],
        cancellation_tokens: tuple[asyncio.Event, ...] = (),
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> tuple[bool, dict[str, JSONValue] | None]:
        event: dict[str, JSONValue] | None = None
        cancelled = False
        subscribers: list[_SubscriberState] = []
        async with self._lock:
            # An imported copy carries the same decision id/status,
            # so the identity CAS alone would transition a
            # successor's decision; with an expected incarnation
            # the transition binds to the verified incarnation
            # (same-principal successor raises SessionReplacedError,
            # foreign/absent reads missing with no decision leak).
            state = self._check_incarnation_locked(
                self._sessions.get(session_id), principal_id, expected_incarnation
            )
            if state is None:
                return False, None
            current = dict(state.decision_packet) if state.decision_packet is not None else {}
            if self._read_only:
                # A read surface (session GET expiry) must not expire
                # or otherwise rewrite a restored decision, in memory
                # or in storage; the next normal boot transitions it.
                return False, current
            current_id_raw = current.get("id")
            current_status_raw = current.get("status")
            current_id = current_id_raw if isinstance(current_id_raw, str) else None
            current_status = current_status_raw if isinstance(current_status_raw, str) else None
            if current_id != expected_id or current_status != expected_status:
                return False, current
            if any(token.is_set() for token in cancellation_tokens):
                return False, current

            previous_decision = (
                dict(state.decision_packet) if state.decision_packet is not None else None
            )
            candidate = dict(next_decision)
            if previous_decision == candidate:
                return True, candidate

            state.decision_packet = candidate
            state.updated_at = _utc_iso_now()
            # No rollback on persist failure: the in-memory decision is
            # the live state callers observe (session-end close relies on
            # it surviving a persistence failure).
            cancelled = await self._persist_session_state_locked_uninterruptible(session_id, state)
            self._prune_sessions_locked(keep_session_id=session_id)
            decision_id_raw = candidate.get("id")
            if isinstance(decision_id_raw, str):
                state.last_decision_id = decision_id_raw
            else:
                state.last_decision_id = None
            subscribers = list(state.subscribers.values())
            decision_payload = dict(candidate)
            event = self._build_event(
                "decision.packet",
                {
                    "session_id": session_id,
                    "decision": decision_payload,
                    "cleared": False,
                },
            )
            self._append_event_record_locked(state, event)
        if event is None:
            return True, decision_payload
        self._publish_to_subscribers(subscribers, event)
        self._schedule_decision_expiry(session_id, decision_payload)
        if cancelled:
            raise asyncio.CancelledError()
        return True, decision_payload

    def _schedule_decision_expiry(
        self,
        session_id: str,
        decision: dict[str, JSONValue] | None,
    ) -> None:
        """(Пере)запланировать публикацию ``expired`` по ``expires_at``.

        E02-T04: run отменяется runtime'ом по второму дедлайну (попытка +
        окно retry), но открытая вкладка узнавала об этом только из
        следующего GET сессии. Теперь переход в ``expired`` происходит по
        сроку и публикуется событием ``decision.packet`` через
        :meth:`transition_session_decision`. Любая замена decision
        отменяет прежнюю задачу; не-pending decision задачу не создаёт.
        """
        if self._read_only:
            return
        previous = self._decision_expiry_tasks.pop(session_id, None)
        if previous is not None and previous is not asyncio.current_task():
            previous.cancel()
        if decision is None or decision.get("status") != "pending":
            return
        decision_id_raw = decision.get("id")
        if not isinstance(decision_id_raw, str) or not decision_id_raw:
            return
        expires_at = _decision_expires_at(decision)
        if expires_at is None:
            return
        self._decision_expiry_tasks[session_id] = asyncio.create_task(
            self._expire_decision_at(session_id, decision_id_raw, expires_at)
        )

    async def _expire_decision_at(
        self,
        session_id: str,
        decision_id: str,
        expires_at: datetime,
    ) -> None:
        try:
            while True:
                remaining = (expires_at - datetime.now(UTC)).total_seconds()
                if remaining <= 0:
                    break
                await asyncio.sleep(remaining)
            current = await self.get_session_decision(session_id)
            if (
                current is None
                or current.get("id") != decision_id
                or current.get("status") != "pending"
            ):
                return
            # Та же трансформация, что decision_flow.decision_with_status
            # (status/resolved): expired + resolved_at + blocking=False.
            expired = dict(current)
            expired["status"] = "expired"
            expired["updated_at"] = _utc_iso_now()
            expired["resolved_at"] = _utc_iso_now()
            expired["blocking"] = False
            await self.transition_session_decision(
                session_id,
                expected_id=decision_id,
                expected_status="pending",
                next_decision=expired,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - фоновая публикация; lazy GET остаётся запасным путём
            log_event(
                logging.getLogger(__name__),
                logging.ERROR,
                "decision.expiry_publication_failed",
                "Decision expiry publication failed",
                component="ui_hub",
                state="failed",
                reason_code="expiry_publication_failed",
                exc_info=True,
                **correlation_fields(session_id=session_id),
            )
        finally:
            if self._decision_expiry_tasks.get(session_id) is asyncio.current_task():
                self._decision_expiry_tasks.pop(session_id, None)

    def _ensure_event_fields(self, event: dict[str, JSONValue]) -> dict[str, JSONValue]:
        if "id" not in event:
            event = {**event, "id": uuid.uuid4().hex}
        if "ts" not in event:
            event = {**event, "ts": _utc_iso_now()}
        return event

    def _build_event(self, event_type: str, payload: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return {
            "id": uuid.uuid4().hex,
            "type": event_type,
            "ts": _utc_iso_now(),
            "payload": payload,
        }

    def _build_snapshot_event(
        self,
        event_type: str,
        payload: dict[str, JSONValue],
        *,
        cursor_id: str | None = None,
    ) -> dict[str, JSONValue]:
        """Snapshot/signal event that is not appended to the buffer.

        It carries an id only when the caller names a real replay
        position (the buffer tail at snapshot time); otherwise it
        carries none, so the client cursor does not advance onto a
        fabricated id that would read stale on reconnect. Buffered
        events keep using ``_build_event``: their minted id is the
        replay position because the event is appended.
        """
        event: dict[str, JSONValue] = {
            "type": event_type,
            "ts": _utc_iso_now(),
            "payload": payload,
        }
        if cursor_id is not None:
            event["id"] = cursor_id
        return event

    def build_resync_required_event(
        self,
        *,
        session_id: str,
        reason: str,
        resync_only: bool,
    ) -> dict[str, JSONValue]:
        return self._build_resync_required_event(
            session_id=session_id,
            reason=reason,
            resync_only=resync_only,
        )

    def _selected_model_payload(self, state: _SessionState) -> dict[str, JSONValue] | None:
        provider = state.model_provider
        model_id = state.model_id
        if not provider or not model_id:
            return None
        return {"provider": provider, "model": model_id}

    def _status_payload(self, session_id: str, status_state: str) -> dict[str, JSONValue]:
        return {
            "session_id": session_id,
            "state": status_state,
            "ok": status_state != "error",
        }

    def _normalize_status(self, status_state: str) -> SessionStatus:
        if status_state == "ok":
            return "ok"
        if status_state == "busy":
            return "busy"
        if status_state == "error":
            return "error"
        return "ok"

    def _normalize_policy_profile(self, value: str | None) -> PolicyProfile:
        if value == "index":
            return "index"
        if value == "yolo":
            return "yolo"
        return "sandbox"

    def _normalize_principal_id(self, value: str | None) -> str:
        normalized = value.strip() if isinstance(value, str) else ""
        if not normalized or normalized == DEFAULT_LEGACY_PRINCIPAL_ID:
            return self._legacy_principal_id
        return normalized

    def _normalize_persisted_principal_id(self, value: str | None) -> str:
        return self._normalize_principal_id(value)

    def _normalize_mode(self, value: str | None) -> SessionMode:
        normalized = value.strip().lower() if isinstance(value, str) else ""
        if normalized == "plan":
            return "plan"
        if normalized == "act":
            return "act"
        if normalized == "auto":
            return "auto"
        if normalized == "desktop":
            return "desktop"
        return "ask"

    def _normalize_optional_object(
        self,
        value: dict[str, JSONValue] | None | object,
    ) -> dict[str, JSONValue] | None:
        if value is None or value is _UNSET:
            return None
        if not isinstance(value, dict):
            return None
        normalized: dict[str, JSONValue] = {}
        for key, item in value.items():
            normalized[str(key)] = item
        return normalized

    def _normalize_tools_state(
        self,
        value: dict[str, bool] | None,
    ) -> dict[str, bool] | None:
        # One bounded canonicalization for every ingress and egress
        # (set, CAS merge, import, restore, snapshot, export):
        # storage owns it so the persisted form obeys the same bound.
        return bounded_tools_state(value)

    def _publish_to_subscribers(
        self,
        subscribers: list[_SubscriberState],
        event: dict[str, JSONValue],
    ) -> None:
        for subscriber in subscribers:
            self._flush_pending_resync(subscriber)
            try:
                subscriber.queue.put_nowait(event)
            except asyncio.QueueFull:
                self._handle_subscriber_queue_overflow(subscriber, event)

    def _handle_subscriber_queue_overflow(
        self,
        subscriber: _SubscriberState,
        event: dict[str, JSONValue],
    ) -> None:
        queue = subscriber.queue
        if self._subscriber_drop_policy == "coalesce_deltas":
            if self._is_delta_event(event) and self._coalesce_delta_event(queue, event):
                return
            if self._evict_oldest_delta_event(queue):
                try:
                    queue.put_nowait(event)
                    return
                except asyncio.QueueFull:
                    pass
        if not self._is_must_deliver_event(event):
            # Progress/activity may be dropped under overflow; the final
            # state still arrives via a must-deliver event or a resync.
            return
        # Must-deliver: evict droppable progress first, then superseded
        # snapshot control events. Queued terminal events are never evicted.
        if self._evict_oldest_droppable_event(queue):
            try:
                queue.put_nowait(event)
                return
            except asyncio.QueueFull:
                pass
        evicted_snapshot = self._evict_oldest_snapshot_event(queue)
        if evicted_snapshot is not None:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
            else:
                if evicted_snapshot == "session.workflow" and event.get("type") != (
                    "session.workflow"
                ):
                    # The evicted workflow snapshot is not replaced by this
                    # event; without resync the tab keeps stale mode/task
                    # state indefinitely.
                    self._mark_subscriber_out_of_sync(subscriber, reason="snapshot_evicted")
                    self._flush_pending_resync(subscriber)
                return
        # Delivery is impossible without dropping a terminal event: fail
        # loudly via resync instead of losing the event silently. The
        # persisted message/workflow state is reloaded by the client.
        self._mark_subscriber_out_of_sync(subscriber, reason="control_overflow")
        self._flush_pending_resync(subscriber)

    async def flush_pending_resync(
        self,
        session_id: str,
        queue: asyncio.Queue[dict[str, JSONValue]],
    ) -> None:
        """Deliver a pending resync signal once queue space frees up.

        The SSE loop calls this after draining an event: when overflow left
        the queue full of terminal events, the resync could not be queued
        then, and no later publish is guaranteed to flush it.
        """
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return
            subscriber = state.subscribers.get(queue)
            if subscriber is None:
                return
            self._flush_pending_resync(subscriber)

    def _is_delta_event(self, event: dict[str, JSONValue]) -> bool:
        event_type = event.get("type")
        return isinstance(event_type, str) and event_type in _DELTA_EVENT_TYPES

    def _is_must_deliver_event(self, event: dict[str, JSONValue]) -> bool:
        event_type = event.get("type")
        return isinstance(event_type, str) and event_type in _MUST_DELIVER_EVENT_TYPES

    def _is_terminal_event(self, event: dict[str, JSONValue]) -> bool:
        event_type = event.get("type")
        return isinstance(event_type, str) and event_type in _TERMINAL_EVENT_TYPES

    def _coalesce_delta_event(
        self,
        queue: asyncio.Queue[dict[str, JSONValue]],
        event: dict[str, JSONValue],
    ) -> bool:
        queue_items_raw = getattr(queue, "_queue", None)
        if not isinstance(queue_items_raw, deque) or not queue_items_raw:
            return False
        queue_items = cast(deque[dict[str, JSONValue]], queue_items_raw)
        # Only merge into the last queued event. Merging across queued
        # intermediate events would move the merged delta's (newest) id
        # ahead of them in queue order: a reconnect with Last-Event-ID at
        # the merged id would then skip those intermediates in replay.
        # The terminal-barrier rule is subsumed: a must-deliver event at
        # the tail is not a mergeable delta.
        candidate = queue_items[-1]
        if not isinstance(candidate, dict):
            return False
        merged = self._merge_delta_event(candidate, event)
        if merged is None:
            return False
        queue_items[-1] = merged
        return True

    def _merge_delta_event(
        self,
        queued_event: dict[str, JSONValue],
        incoming_event: dict[str, JSONValue],
    ) -> dict[str, JSONValue] | None:
        queued_type = queued_event.get("type")
        incoming_type = incoming_event.get("type")
        if not isinstance(queued_type, str) or queued_type != incoming_type:
            return None
        if queued_type not in _DELTA_EVENT_TYPES:
            return None
        queued_payload = queued_event.get("payload")
        incoming_payload = incoming_event.get("payload")
        if not isinstance(queued_payload, dict) or not isinstance(incoming_payload, dict):
            return None
        incoming_delta = incoming_payload.get("delta")
        if not isinstance(incoming_delta, str) or not incoming_delta:
            return None
        if queued_type == "chat.stream.delta":
            queued_stream = queued_payload.get("stream_id")
            incoming_stream = incoming_payload.get("stream_id")
            queued_lane = queued_payload.get("lane")
            incoming_lane = incoming_payload.get("lane")
            if queued_stream != incoming_stream or queued_lane != incoming_lane:
                return None
            queued_mode = "replace" if queued_payload.get("mode") == "replace" else "append"
            incoming_mode = "replace" if incoming_payload.get("mode") == "replace" else "append"
            queued_delta_raw = queued_payload.get("delta")
            queued_delta = queued_delta_raw if isinstance(queued_delta_raw, str) else ""
            if incoming_mode == "replace":
                merged_mode: JSONValue = "replace"
                merged_delta = incoming_delta
            elif queued_mode == "replace":
                merged_mode = "replace"
                merged_delta = f"{queued_delta}{incoming_delta}"
            else:
                merged_mode = "append"
                merged_delta = f"{queued_delta}{incoming_delta}"
            merged_payload = dict(queued_payload)
            merged_payload["delta"] = merged_delta
            merged_payload["mode"] = merged_mode
            # Carry the newest event id: replay resumes after the merged
            # delta instead of re-delivering its second half as a duplicate.
            return {
                **queued_event,
                "id": incoming_event.get("id", queued_event.get("id")),
                "ts": incoming_event.get("ts", queued_event.get("ts")),
                "payload": merged_payload,
            }
        if queued_type == "canvas.stream.delta":
            queued_artifact = queued_payload.get("artifact_id")
            incoming_artifact = incoming_payload.get("artifact_id")
            if queued_artifact != incoming_artifact:
                return None
            queued_delta_raw = queued_payload.get("delta")
            queued_delta = queued_delta_raw if isinstance(queued_delta_raw, str) else ""
            merged_payload = dict(queued_payload)
            merged_payload["delta"] = f"{queued_delta}{incoming_delta}"
            # Carry the newest event id: replay resumes after the merged
            # delta instead of re-delivering its second half as a duplicate.
            return {
                **queued_event,
                "id": incoming_event.get("id", queued_event.get("id")),
                "ts": incoming_event.get("ts", queued_event.get("ts")),
                "payload": merged_payload,
            }
        return None

    def _evict_oldest_delta_event(self, queue: asyncio.Queue[dict[str, JSONValue]]) -> bool:
        queue_items_raw = getattr(queue, "_queue", None)
        if not isinstance(queue_items_raw, deque):
            return False
        queue_items = cast(deque[dict[str, JSONValue]], queue_items_raw)
        for idx, candidate in enumerate(queue_items):
            if isinstance(candidate, dict) and self._is_delta_event(candidate):
                del queue_items[idx]
                return True
        return False

    def _evict_oldest_droppable_event(self, queue: asyncio.Queue[dict[str, JSONValue]]) -> bool:
        """Evict the oldest non-must-deliver event (progress/activity)."""
        queue_items_raw = getattr(queue, "_queue", None)
        if not isinstance(queue_items_raw, deque):
            return False
        queue_items = cast(deque[dict[str, JSONValue]], queue_items_raw)
        for idx, candidate in enumerate(queue_items):
            if not isinstance(candidate, dict):
                del queue_items[idx]
                return True
            if not self._is_must_deliver_event(candidate):
                del queue_items[idx]
                return True
        return False

    def _evict_oldest_snapshot_event(
        self, queue: asyncio.Queue[dict[str, JSONValue]]
    ) -> str | None:
        """Evict the oldest superseded snapshot (status/workflow).

        Returns the evicted event type, or None. Snapshots are re-read on
        resync/reconnect, unlike terminal events, which are never evicted.
        """
        queue_items_raw = getattr(queue, "_queue", None)
        if not isinstance(queue_items_raw, deque):
            return None
        queue_items = cast(deque[dict[str, JSONValue]], queue_items_raw)
        for idx, candidate in enumerate(queue_items):
            if isinstance(candidate, dict) and candidate.get("type") in _SNAPSHOT_EVENT_TYPES:
                evicted_type = candidate.get("type")
                del queue_items[idx]
                return evicted_type if isinstance(evicted_type, str) else None
        return None

    def _mark_subscriber_out_of_sync(self, subscriber: _SubscriberState, *, reason: str) -> None:
        subscriber.out_of_sync = True
        subscriber.pending_resync = True
        subscriber.out_of_sync_count += 1
        subscriber.resync_reason = reason

    def _build_resync_required_event(
        self,
        *,
        session_id: str,
        reason: str,
        resync_only: bool,
    ) -> dict[str, JSONValue]:
        # No id: a resync signal is not a replay position (the
        # same contract as the terminal resync and the chat
        # session_deleted/session_replaced signals). A minted id
        # is not in the buffer, so a client reconnecting with it
        # as Last-Event-ID read stale again instead of continuing
        # from its last real cursor.
        return self._build_snapshot_event(
            "session.resync_required",
            {
                "session_id": session_id,
                "reason": reason,
                "resync_only": resync_only,
            },
        )

    def _flush_pending_resync(self, subscriber: _SubscriberState) -> None:
        if not subscriber.pending_resync:
            return
        event = self._build_resync_required_event(
            session_id=subscriber.session_id,
            reason=subscriber.resync_reason,
            resync_only=True,
        )
        queue = subscriber.queue
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            if not (
                self._evict_oldest_droppable_event(queue)
                or self._evict_oldest_snapshot_event(queue)
            ):
                # Queue holds only terminal events; keep the resync pending
                # until the consumer drains space (flush_pending_resync).
                return
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                return
        subscriber.pending_resync = False
        subscriber.out_of_sync = False

    def _append_event_record_locked(
        self,
        state: _SessionState,
        event: dict[str, JSONValue],
    ) -> None:
        event_id_raw = event.get("id")
        event_id = event_id_raw if isinstance(event_id_raw, str) and event_id_raw.strip() else None
        if event_id is None:
            return
        now = datetime.now(timezone.utc)  # noqa: UP017
        state.event_buffer.append(
            _EventRecord(
                event_id=event_id,
                recorded_at=now,
                event=dict(event),
            )
        )
        self._trim_event_buffer_locked(state, now=now)

    def _trim_event_buffer_locked(
        self,
        state: _SessionState,
        *,
        now: datetime | None = None,
    ) -> None:
        current_now = now or datetime.now(timezone.utc)  # noqa: UP017
        cutoff = current_now - timedelta(seconds=self._event_buffer_ttl_seconds)
        while state.event_buffer and state.event_buffer[0].recorded_at < cutoff:
            state.event_buffer.popleft()
            state.events_evicted = True
        while len(state.event_buffer) > self._event_buffer_size:
            state.event_buffer.popleft()
            state.events_evicted = True

    def _restore_sessions(self) -> None:
        migrated_session_ids: list[str] = []
        recovered_session_ids: list[str] = []
        recovered_messages: dict[str, dict[str, JSONValue]] = {}
        records = (
            self._storage.load_hot_sessions_with_revisions(self._max_messages_per_session)
            if isinstance(self._storage, SQLiteUISessionStorage)
            else [(item, None) for item in self._storage.load_sessions()]
        )
        for item, transcript_revision in records:
            domains = split_persisted_session_domains(item)
            restored = legacy_session_from_domain_records(domains)
            decision = dict(restored.decision) if restored.decision is not None else None
            messages = _bounded_messages(restored.messages)
            if (
                not self._read_only
                and is_session_end_decision(decision)
                and decision is not None
                and decision.get("status") == "executing"
            ):
                now = _utc_iso_now()
                context = decision.get("context")
                choice = context.get("session_end_choice") if isinstance(context, dict) else None
                if choice in ("reject", "abort"):
                    notice = (
                        "Сессия завершена без сохранения в Memory. История чата сохранена."
                        if decision.get("decision_type") == "end_session" and choice == "reject"
                        else (
                            "Завершение сессии отменено. Разговор доступен; "
                            "запись Memory не выполнялась."
                        )
                    )
                    decision = {
                        **decision,
                        "status": "resolved",
                        "blocking": False,
                        "updated_at": now,
                        "resolved_at": now,
                        "summary": notice,
                    }
                elif decision.get("decision_type") == "end_session":
                    expiry = decision.get("expires_at")
                    expired = not isinstance(expiry, str) or self._parse_session_timestamp(
                        expiry
                    ) <= self._parse_session_timestamp(now)
                    decision = {
                        **decision,
                        "status": "expired" if expired else "pending",
                        "blocking": not expired,
                        "updated_at": now,
                    }
                    notice = (
                        "Срок выбора завершения истёк. Отправьте /end-session снова."
                        if expired
                        else "Завершение сессии прервано перезапуском. Выбор можно повторить."
                    )
                else:
                    # Запись могла завершиться до сбоя. Не повторяем её без нового запроса.
                    notice = (
                        "Подтверждение Memory прервано перезапуском. Запись могла завершиться; "
                        "проверьте Memory перед новым сохранением."
                    )
                    decision = {
                        **decision,
                        "status": "resolved",
                        "blocking": False,
                        "updated_at": now,
                        "resolved_at": now,
                        "summary": notice,
                    }
                recovery_message = self.create_message(
                    role="assistant", content=notice, lane="chat"
                )
                messages.append(recovery_message)
                recovered_messages[restored.session_id] = recovery_message
                recovered_session_ids.append(restored.session_id)
            last_decision_id: str | None = None
            if decision is not None:
                decision_id = decision.get("id")
                if isinstance(decision_id, str):
                    last_decision_id = decision_id
            principal_id = self._normalize_persisted_principal_id(restored.principal_id)
            restored_artifacts, restored_tombstones = normalize_artifact_state(
                restored.artifacts,
                restored.artifact_tombstones,
            )
            if (
                self._max_messages_per_session > 0
                and len(messages) > self._max_messages_per_session
            ):
                # Restore obeys the same retention as append/import:
                # a snapshot written under a larger (or no) bound
                # cannot resurrect an over-bound history.
                messages = messages[-self._max_messages_per_session :]
            restored_output = _bounded_session_output(restored.output_text)
            restored_updated_at = _bounded_timestamp(restored.updated_at, fallback=_EPOCH_ISO)
            restored_created_at = _bounded_timestamp(
                restored.created_at, fallback=restored_updated_at
            )
            restored_plan = dict(restored.active_plan) if restored.active_plan is not None else None
            restored_task = dict(restored.active_task) if restored.active_task is not None else None
            self._sessions[restored.session_id] = _SessionState(
                principal_id=principal_id,
                messages=messages,
                transcript_revision=transcript_revision,
                lineage_id=restored.lineage_id,
                transcript_initialized=isinstance(self._storage, SQLiteUISessionStorage),
                output_text=restored_output,
                output_updated_at=(
                    _bounded_optional_timestamp(restored.output_updated_at)
                    if restored_output is not None
                    else None
                ),
                files=_bounded_session_files(restored.files),
                artifacts=restored_artifacts,
                artifact_tombstones=restored_tombstones,
                last_decision_id=last_decision_id,
                decision_packet=decision,
                status_state=self._normalize_status(restored.status),
                model_provider=restored.model_provider,
                model_id=restored.model_id,
                route_options=bounded_route_options(restored.route_options),
                title_override=restored.title_override,
                folder_id=restored.folder_id,
                workspace_root=_bounded_workspace_root(restored.workspace_root),
                connected_pin=restored.connected_pin,
                policy_profile=self._normalize_policy_profile(restored.policy_profile),
                tools_state=(self._normalize_tools_state(restored.tools_state)),
                security_revision=restored.security_revision,
                mode=self._normalize_mode(restored.mode),
                active_plan=restored_plan,
                active_task=restored_task,
                auto_state=normalize_auto_state(restored.auto_state),
                run_stop=_normalize_run_stop(restored.run_stop),
                # A fact persisted beside a workflow it does not name
                # (e.g. by an older reset rule) is not restored as
                # that workflow's settlement.
                plan_cancel=_plan_cancel_for_workflow(
                    _normalize_plan_cancel(restored.plan_cancel, persisted=True),
                    restored_plan,
                    restored_task,
                ),
                created_at=restored_created_at,
                updated_at=restored_updated_at,
            )
            if restored.principal_id != principal_id:
                migrated_session_ids.append(restored.session_id)
        for session_id in [] if self._read_only else migrated_session_ids:
            # Sync __init__ path: save directly (the async funnel cannot
            # run before the event loop exists). Same storage call, no
            # split/rejoin round-trip, so the loaded seq order is kept.
            state = self._sessions[session_id]
            if isinstance(self._storage, SQLiteUISessionStorage):
                recovery = recovered_messages.get(session_id)
                state.transcript_revision = self._storage.restore_session_hot_delta(
                    self._build_persisted_session(session_id, state),
                    TranscriptDelta(accepted_messages=(recovery,) if recovery is not None else ()),
                    restore_owner_principal_id=self._legacy_principal_id,
                    expected_transcript_revision=state.transcript_revision,
                )
            else:
                self._storage.save_session(
                    self._build_persisted_session(session_id, state),
                    restore_owner_principal_id=self._legacy_principal_id,
                )
        for session_id in recovered_session_ids:
            try:
                recovered_state = self._sessions.get(session_id)
                if recovered_state is not None:
                    if isinstance(self._storage, SQLiteUISessionStorage):
                        if session_id not in migrated_session_ids:
                            recovered_token = self._storage.save_session_hot_delta(
                                self._build_persisted_session(session_id, recovered_state),
                                TranscriptDelta(
                                    accepted_messages=(recovered_messages[session_id],)
                                ),
                                expected_security_revision=recovered_state.security_revision,
                                expected_transcript_revision=recovered_state.transcript_revision,
                            )
                            recovered_state.transcript_revision = recovered_token
                    else:
                        self._storage.save_session(
                            self._build_persisted_session(session_id, recovered_state)
                        )
            except Exception:  # noqa: BLE001
                log_event(
                    logging.getLogger(__name__),
                    logging.ERROR,
                    "session.decision_persistence_failed",
                    "Recovered session decision persistence failed",
                    component="ui_hub",
                    state="failed",
                    reason_code="recovered_decision_persistence_failed",
                    exc_info=True,
                    **correlation_fields(session_id=session_id),
                )
                if isinstance(self._storage, SQLiteUISessionStorage):
                    # No hot-only recovery notice may be exposed as durable.
                    raise

    def _restore_folders(self) -> None:
        migrated_folder_ids: list[str] = []
        for item in self._storage.load_folders():
            principal_id = self._normalize_persisted_principal_id(item.principal_id)
            folder_updated_at = _bounded_timestamp(item.updated_at, fallback=_EPOCH_ISO)
            self._folders[item.folder_id] = _FolderState(
                principal_id=principal_id,
                name=item.name,
                created_at=_bounded_timestamp(item.created_at, fallback=folder_updated_at),
                updated_at=folder_updated_at,
            )
            if item.principal_id != principal_id:
                migrated_folder_ids.append(item.folder_id)
        for folder_id in [] if self._read_only else migrated_folder_ids:
            state = self._folders[folder_id]
            self._storage.save_folder(
                PersistedFolder(
                    folder_id=folder_id,
                    name=state.name,
                    created_at=state.created_at,
                    updated_at=state.updated_at,
                    principal_id=state.principal_id,
                )
            )

    def _reconcile_session_folders(self) -> None:
        if self._read_only:
            return
        for session_id, state in self._sessions.items():
            if state.folder_id is None:
                continue
            folder = self._folders.get(state.folder_id)
            if folder is not None and folder.principal_id == state.principal_id:
                continue
            state.folder_id = None
            # Sync __init__ path: metadata only, never truncate stored originals.
            persisted = self._build_persisted_session(session_id, state)
            if isinstance(self._storage, SQLiteUISessionStorage):
                state.transcript_revision = self._storage.save_session_hot_delta(
                    persisted,
                    TranscriptDelta(),
                    expected_security_revision=state.security_revision,
                    expected_transcript_revision=state.transcript_revision,
                )
            else:
                self._storage.save_session(persisted)

    async def _persist_session_locked(self, session_id: str) -> bool:
        state = self._sessions.get(session_id)
        if state is None:
            return False
        # Every ordinary write goes through the same cancellation-safe
        # path as the security commit and the import: the off-loop write
        # cannot be cancelled once started, and releasing the lock while
        # it is still in flight lets a newer write commit first and then
        # be deleted by the stale delta save. Wait for the write to land
        # and report whether cancellation raced it: the caller already
        # installed the in-memory state before persisting, so there is
        # nothing to install here — but a caller that publishes an event
        # for the committed state must record and deliver it before
        # propagating the cancellation, or subscribers keep the old
        # state until a resync while GET already serves the new one.
        # Callers without an event to publish raise CancelledError
        # immediately on a True return.
        return await self._persist_session_state_locked_uninterruptible(session_id, state)

    def _build_persisted_session(
        self,
        session_id: str,
        state: _SessionState,
    ) -> PersistedSession:
        return PersistedSession(
            session_id=session_id,
            principal_id=state.principal_id,
            created_at=state.created_at,
            updated_at=state.updated_at,
            status=state.status_state,
            decision=(dict(state.decision_packet) if state.decision_packet is not None else None),
            messages=[dict(message) for message in state.messages],
            model_provider=state.model_provider,
            model_id=state.model_id,
            route_options=bounded_route_options(state.route_options),
            title_override=state.title_override,
            folder_id=state.folder_id,
            output_text=state.output_text,
            output_updated_at=state.output_updated_at,
            files=list(state.files),
            artifacts=[dict(item) for item in state.artifacts],
            artifact_tombstones=[dict(item) for item in state.artifact_tombstones],
            workspace_root=state.workspace_root,
            connected_pin=state.connected_pin,
            lineage_id=state.lineage_id,
            policy_profile=state.policy_profile,
            tools_state=self._normalize_tools_state(state.tools_state),
            security_revision=state.security_revision,
            mode=state.mode,
            active_plan=(dict(state.active_plan) if state.active_plan is not None else None),
            active_task=(dict(state.active_task) if state.active_task is not None else None),
            auto_state=(dict(state.auto_state) if state.auto_state is not None else None),
            run_stop=_copy_run_stop(state.run_stop),
            plan_cancel=_copy_plan_cancel(state.plan_cancel),
        )

    async def _persist_session_state_locked(
        self,
        session_id: str,
        state: _SessionState,
        *,
        expected_security_revision: str | None = None,
        restore_owner_principal_id: str | None = None,
        transcript_delta: TranscriptDelta | None = None,
        snapshot_messages: list[dict[str, JSONValue]] | None = None,
        snapshot_existing: _SessionState | None = None,
        refill_hot_tail: bool = False,
    ) -> None:
        if self._read_only:
            # Second line behind the HTTP effects gate: a read path
            # that tries to persist fails closed instead of writing
            # restored state.
            raise RuntimeError("UI hub is read-only (effects disabled)")
        # The in-memory message order is persisted as-is: no split/rejoin
        # round-trip here. The round-trip reorders messages lane-major,
        # which would misassign the v2 global seq to interleaved messages.
        # (The restore path still goes through split/rejoin at load, where
        # every message carries a seq and the merge restores true order.)
        persisted = self._build_persisted_session(session_id, state)
        # MEM-01: SQLite writes run off the event loop, so a 2000-message
        # save no longer stalls every concurrent request.
        if isinstance(self._storage, SQLiteUISessionStorage):
            store = self._storage
            delta = transcript_delta if transcript_delta is not None else TranscriptDelta()
            if restore_owner_principal_id is not None:
                token = await asyncio.to_thread(
                    store.restore_session_hot_delta,
                    persisted,
                    delta,
                    restore_owner_principal_id=restore_owner_principal_id,
                    expected_transcript_revision=state.transcript_revision,
                )
            elif snapshot_messages is not None or not state.transcript_initialized:
                if snapshot_messages is not None:
                    persisted = replace(persisted, messages=snapshot_messages)
                if snapshot_existing is not None:
                    commit = await asyncio.to_thread(
                        store.save_session_snapshot_commit,
                        persisted,
                        expected_security_revision=expected_security_revision,
                        expected_transcript_revision=snapshot_existing.transcript_revision,
                    )
                else:
                    commit = await asyncio.to_thread(
                        store.save_session_snapshot_commit,
                        persisted,
                        expected_security_revision=expected_security_revision,
                    )
                token = commit.revision
                state.lineage_id = commit.lineage_id
            elif refill_hot_tail:
                commit = await asyncio.to_thread(
                    store.erase_with_hot_refill,
                    persisted,
                    delta,
                    expected_security_revision=(
                        expected_security_revision
                        if expected_security_revision is not None
                        else state.security_revision
                    ),
                    expected_transcript_revision=state.transcript_revision,
                    hot_limit=self._max_messages_per_session,
                )
                token = commit.revision
                state.messages = _bounded_messages(commit.hot_messages)
            else:
                token = await asyncio.to_thread(
                    store.save_session_hot_delta,
                    persisted,
                    delta,
                    expected_security_revision=(
                        expected_security_revision
                        if expected_security_revision is not None
                        else state.security_revision
                    ),
                    expected_transcript_revision=state.transcript_revision,
                )
            state.transcript_revision = token
            state.transcript_initialized = True
            return
        if restore_owner_principal_id is not None:
            await asyncio.to_thread(
                self._storage.save_session,
                persisted,
                expected_security_revision=expected_security_revision,
                restore_owner_principal_id=restore_owner_principal_id,
            )
        else:
            await asyncio.to_thread(
                self._storage.save_session,
                persisted,
                expected_security_revision=expected_security_revision,
            )

    async def _persist_session_state_locked_uninterruptible(
        self,
        session_id: str,
        state: _SessionState,
        *,
        expected_security_revision: str | None = None,
        restore_owner_principal_id: str | None = None,
        transcript_delta: TranscriptDelta | None = None,
        snapshot_messages: list[dict[str, JSONValue]] | None = None,
        snapshot_existing: _SessionState | None = None,
        refill_hot_tail: bool = False,
    ) -> bool:
        """Persist a state snapshot, waiting out a cancellation of the write.

        The off-loop write cannot be cancelled once started, but the
        awaiting coroutine can: without this, the caller releases the lock
        and skips installing the new in-memory state while the thread still
        commits it, leaving the new revision in SQLite and the old one in
        memory. This waits for the write to finish and returns True when
        cancellation was requested: the caller installs the new in-memory
        state first and only then re-raises CancelledError. Repeated
        cancellations while waiting are swallowed until the write finishes.
        """
        task = asyncio.ensure_future(
            self._persist_session_state_locked(
                session_id,
                state,
                expected_security_revision=expected_security_revision,
                restore_owner_principal_id=restore_owner_principal_id,
                transcript_delta=transcript_delta,
                snapshot_messages=snapshot_messages,
                snapshot_existing=snapshot_existing,
                refill_hot_tail=refill_hot_tail,
            )
        )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # A repeated cancellation while waiting must not release the
            # lock before the write lands: keep waiting until it finishes.
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
            # The write finished while the caller was being cancelled:
            # check its outcome before reporting the cancellation. If
            # the write failed, the caller must see the write error,
            # not a cancellation-after-success — otherwise it publishes
            # state that SQLite never stored.
            if task.cancelled():
                raise asyncio.CancelledError() from None
            exc = task.exception()
            if exc is not None:
                raise exc from None
            return True
        return False

    def _prune_sessions_locked(self, *, keep_session_id: str | None = None) -> None:
        if self._read_only:
            # TTL/capacity eviction deletes restored sessions; the
            # verification boot must show the restored set as-is.
            return
        primary_ids: set[str] = set()
        if isinstance(self._storage, SQLiteUISessionStorage):
            try:
                pointers = self._storage.get_retention_primary_sessions(
                    {state.principal_id for state in self._sessions.values()}
                )
            except sqlite3.Error:
                log_event(
                    logging.getLogger(__name__),
                    logging.WARNING,
                    "server.cleanup_failed",
                    "Session retention skipped: pointer storage unavailable",
                    component="ui_hub",
                    state="failed",
                    reason_code="retention_pointer_storage_unavailable",
                )
                return
            primary_ids = {
                pointer.session_id
                for pointer in pointers.values()
                if pointer is not None and pointer.session_id is not None
            }
            primary_ids.update(
                session_id
                for session_id, state in self._sessions.items()
                if pointers[state.principal_id] is None
            )
        to_remove: set[str] = set()
        now = datetime.now(timezone.utc)  # noqa: UP017
        if self._session_ttl_seconds > 0:
            cutoff = now - timedelta(seconds=self._session_ttl_seconds)
            for session_id, state in self._sessions.items():
                if (
                    session_id == keep_session_id
                    or state.connected_pin is not None
                    or session_id in primary_ids
                ):
                    continue
                updated_at = self._parse_session_timestamp(state.updated_at)
                if updated_at < cutoff:
                    to_remove.add(session_id)
        if self._max_sessions > 0:
            # The cap applies per principal: one principal creating
            # sessions must not evict another principal's sessions.
            by_principal: dict[str, list[tuple[str, _SessionState]]] = {}
            for session_id, state in self._sessions.items():
                by_principal.setdefault(state.principal_id, []).append((session_id, state))
            keep_ids: set[str] = set()
            for owned in by_principal.values():
                owned_sorted = sorted(
                    owned,
                    key=lambda item: (
                        item[1].connected_pin is not None or item[0] in primary_ids,
                        self._parse_session_timestamp(item[1].updated_at),
                    ),
                    reverse=True,
                )
                keep_ids.update(session_id for session_id, _ in owned_sorted[: self._max_sessions])
            if keep_session_id is not None:
                keep_ids.add(keep_session_id)
            for session_id, state in self._sessions.items():
                if (
                    session_id not in keep_ids
                    and state.connected_pin is None
                    and session_id not in primary_ids
                ):
                    to_remove.add(session_id)
        self._drop_sessions_locked(to_remove, automatic=True)

    def _drop_sessions_locked(self, session_ids: Iterable[str], *, automatic: bool = False) -> None:
        to_remove = [session_id for session_id in session_ids if session_id in self._sessions]
        if not to_remove:
            return
        if automatic and isinstance(self._storage, SQLiteUISessionStorage):
            try:
                to_remove = self._storage.prune_sessions(
                    {
                        session_id: (
                            self._sessions[session_id].principal_id,
                            self._sessions[session_id].transcript_revision,
                        )
                        for session_id in to_remove
                    }
                )
            except sqlite3.Error:
                log_event(
                    logging.getLogger(__name__),
                    logging.WARNING,
                    "server.cleanup_failed",
                    "Session retention skipped: prune transaction unavailable",
                    component="ui_hub",
                    state="failed",
                    reason_code="retention_prune_transaction_unavailable",
                )
                return
        else:
            self._storage.delete_sessions(to_remove)
        if not to_remove:
            return
        removed_scopes = [
            (self._sessions[session_id].principal_id, session_id) for session_id in to_remove
        ]
        removed_subscribers = [
            (session_id, list(self._sessions[session_id].subscribers.values()))
            for session_id in to_remove
        ]
        for session_id in to_remove:
            self._sessions.pop(session_id, None)
            # Per-session hub registries die with the session: a
            # recreated id must not inherit the generation-snapshot
            # signature/sequence, and a pending-decision expiry
            # task must not fire against a successor incarnation.
            self._generation_snapshot_by_session.pop(session_id, None)
            self._schedule_decision_expiry(session_id, None)
        if self._on_session_pruned is not None:
            for principal_id, session_id in removed_scopes:
                self._on_session_pruned(principal_id, session_id)
        for session_id, subscribers in removed_subscribers:
            self._notify_session_dropped(session_id, subscribers)

    def _notify_session_replaced(
        self, session_id: str, subscribers: list[_SubscriberState]
    ) -> None:
        """Resync signal for subscribers carried into a successor.

        Merge-import overwrites the live incarnation and carries
        its subscribers over: the stream stays open, but the
        session content was replaced wholesale and the replay
        buffer reset. Without this fact a second tab keeps the
        previous incarnation's messages/workflow and applies
        successor events on top of them until it happens to
        reconnect (where the old cursor correctly reads stale).
        Same wire contract as the drop signal -- no id, not a
        replay position, resync_only: refetch the snapshot (the
        successor is already installed, so it does not 404) and
        reopen; the handler ends the stream only on
        ``session_deleted``, so this signal alone does not EOF a
        stream the client chooses to keep.
        """
        self._notify_session_dropped(session_id, subscribers, reason="session_replaced")

    def _notify_session_dropped(
        self,
        session_id: str,
        subscribers: list[_SubscriberState],
        *,
        reason: str = "session_deleted",
    ) -> None:
        """Terminal signal for subscribers of a dropped session.

        Without it the SSE handler holds an orphan stream on
        keep-alives forever: the state (and its subscriber count)
        is gone, no event can ever arrive, and the client believes
        the session is still live. The signal carries no id -- it
        is not a replay position, the same contract as the
        terminal stream: close, refetch, reopen cursorless (the
        refetch 404s for a deleted session). Force-delivered like
        terminal.closed: a full queue evicts droppable/snapshot
        events first and its oldest event as a last resort, because
        this fact supersedes everything queued for the session.
        """
        if not subscribers:
            return
        event: dict[str, JSONValue] = {
            "type": "session.resync_required",
            "payload": {
                "session_id": session_id,
                "reason": reason,
                "resync_only": True,
            },
        }
        for subscriber in subscribers:
            subscriber.pending_resync = False
            subscriber.out_of_sync = False
            queue = subscriber.queue
            try:
                queue.put_nowait(event)
                continue
            except asyncio.QueueFull:
                pass
            if not (
                self._evict_oldest_droppable_event(queue)
                or self._evict_oldest_snapshot_event(queue)
            ):
                queue_items_raw = getattr(queue, "_queue", None)
                if isinstance(queue_items_raw, deque) and queue_items_raw:
                    queue_items_raw.popleft()
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                continue

    def _parse_session_timestamp(self, value: str) -> datetime:
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)  # noqa: UP017
            return parsed.astimezone(timezone.utc)  # noqa: UP017
        except (ValueError, OverflowError):
            return datetime.fromtimestamp(0, tz=timezone.utc)  # noqa: UP017

    def _build_session_title(self, messages: list[dict[str, JSONValue]]) -> str:
        for message in messages:
            lane_raw = message.get("lane")
            lane = _normalize_message_lane(lane_raw, default="chat")
            if lane != "chat":
                continue
            role_raw = message.get("role")
            role = role_raw if isinstance(role_raw, str) else ""
            if role != "user":
                continue
            content_raw = message.get("content")
            raw_content = content_raw.strip() if isinstance(content_raw, str) else ""
            if not raw_content:
                continue
            first_line = raw_content.splitlines()[0].strip()
            compact = " ".join(first_line.split())
            if not compact:
                continue
            if len(compact) <= 48:
                return compact
            return f"{compact[:45].rstrip()}..."
        return "New chat"

    def create_message(
        self,
        *,
        role: str,
        content: str,
        lane: MessageLane = "chat",
        trace_id: str | None = None,
        parent_user_message_id: str | None = None,
        attachments: list[dict[str, str]] | None = None,
        message_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, JSONValue]:
        return _build_message(
            role=role,
            content=content,
            lane=lane,
            trace_id=trace_id,
            parent_user_message_id=parent_user_message_id,
            attachments=attachments,
            message_id=message_id,
            created_at=created_at,
        )
