from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol

from server.dialogue_survivors import (
    MAX_SURVIVOR_FRAME_BYTES,
    SurvivorDialogueProof,
    SurvivorReferenceError,
    checked_reference_digest,
    frame_surviving_dialogue,
    survivor_frame_item,
)
from server.observability import log_event
from shared.dialogue_references import DialogueReferences
from shared.models import JSONValue
from shared.project_pin import ProjectPin
from shared.sanitize import safe_json_loads
from shared.session_domain import normalize_policy_profile

logger = logging.getLogger(__name__)

MessageLane = Literal["chat", "workspace"]

# Current versioned schema for UI session storage (DB-06/DB-01/DB-02).
# The layout follows TaskRunStore's pattern: PRAGMA user_version stamps the
# schema, ordered atomic steps migrate it, unknown schemas fail closed.
# v1 is the pre-existing ad-hoc schema, normalized additively; v2 adds the
# global monotonic message sequence (DB-04/DB-05) and the meta table; v3
# adds artifact_tombstones_json (bounded evicted-artifact identity);
# v4 adds route_options_json; v5 adds the immutable connected project binding;
# v6 adds durable, non-exported session lineage.
SCHEMA_VERSION_CURRENT = 6
_MESSAGE_SEQ_KEY = "message_seq"
_NO_TRANSCRIPT_CAS = object()
MAX_ORIGINAL_HISTORY_PAGE = 100
# Bound bytes as well as row count before original content is loaded into Python.
MAX_ORIGINAL_HISTORY_PAGE_BYTES = 8 * 1024 * 1024
_TRANSCRIPT_ROW_BYTES = " + ".join(
    f"COALESCE(length(CAST({field} AS BLOB)), 0)"
    for field in (
        "message_id",
        "role",
        "content",
        "created_at",
        "trace_id",
        "parent_user_message_id",
        "attachments_json",
    )
)


def _plan_quota_lock_key(principal_id: str, provider: str) -> str:
    """Meta key for one principal's ChatGPT-plan quota lock.

    The lock is principal- and provider-scoped: a quota proof for
    one account never blocks another principal or another plan
    account. The key is hashed so the meta table does not carry a
    second copy of the principal id.
    """
    digest = hashlib.sha256(f"{principal_id}\0{provider}".encode()).hexdigest()
    return f"plan_quota_lock:{digest}"


def _transcript_revision_key(session_id: str, principal_id: str | None) -> str:
    # The key includes both identities (including a distinct JSON null for
    # legacy records). The authoritative owner is still checked in SQL.
    raw = json.dumps([session_id, principal_id], ensure_ascii=False)
    return f"transcript_revision:{hashlib.sha256(raw.encode()).hexdigest()}"


def _auto_current_key(session_id: str, principal_id: str | None) -> str:
    scope = _transcript_revision_key(session_id, principal_id).split(":", 1)[1]
    return f"auto_current_run:{scope}"


_PRIMARY_PREFIX = "primary_session:"


def _primary_key(principal_id: str) -> str:
    return _PRIMARY_PREFIX + hashlib.sha256(principal_id.encode()).hexdigest()


def _erased_message_prefix(session_id: str, principal_id: str | None) -> str:
    scope = _transcript_revision_key(session_id, principal_id).split(":", 1)[1]
    return f"transcript_erased:{scope}:"


def _erased_message_key(session_id: str, principal_id: str | None, message_id: str) -> str:
    return (
        _erased_message_prefix(session_id, principal_id)
        + hashlib.sha256(message_id.encode()).hexdigest()
    )


_V1_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "ui_sessions": (
        "session_id",
        "principal_id",
        "created_at",
        "updated_at",
        "status",
        "decision_json",
        "model_provider",
        "model_id",
        "title_override",
        "folder_id",
        "output_text",
        "output_updated_at",
        "files_json",
        "artifacts_json",
        "workspace_root",
        "policy_profile",
        "yolo_armed",
        "yolo_armed_at",
        "tools_state_json",
        "security_revision",
        "mode",
        "active_plan_json",
        "active_task_json",
        "auto_state_json",
        "run_stop_json",
        "plan_cancel_json",
    ),
    "ui_folders": ("folder_id", "name", "created_at", "updated_at", "principal_id"),
    "chat_messages": (
        "message_id",
        "session_id",
        "role",
        "content",
        "created_at",
        "trace_id",
        "parent_user_message_id",
        "attachments_json",
    ),
    "workspace_messages": (
        "message_id",
        "session_id",
        "role",
        "content",
        "created_at",
        "trace_id",
        "parent_user_message_id",
        "attachments_json",
    ),
    "ui_storage_migrations": ("migration_id",),
}

_V2_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    **_V1_TABLE_COLUMNS,
    "chat_messages": (*_V1_TABLE_COLUMNS["chat_messages"], "seq"),
    "workspace_messages": (*_V1_TABLE_COLUMNS["workspace_messages"], "seq"),
    "ui_storage_meta": ("key", "value"),
}

_V3_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    **_V2_TABLE_COLUMNS,
    "ui_sessions": (*_V2_TABLE_COLUMNS["ui_sessions"], "artifact_tombstones_json"),
}

_V4_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    **_V3_TABLE_COLUMNS,
    "ui_sessions": (*_V3_TABLE_COLUMNS["ui_sessions"], "route_options_json"),
}

_V5_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    **_V4_TABLE_COLUMNS,
    "ui_sessions": (*_V4_TABLE_COLUMNS["ui_sessions"], "connected_pin_json"),
}

_V6_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    **_V5_TABLE_COLUMNS,
    "ui_sessions": (*_V5_TABLE_COLUMNS["ui_sessions"], "lineage_id"),
}


def _new_lineage_id() -> str:
    return f"lineage:{uuid.uuid4().hex}"


def _checked_lineage_id(value: object) -> str:
    if (
        not isinstance(value, str)
        or re.fullmatch(r"lineage:[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}", value) is None
    ):
        raise ValueError("Invalid persisted session lineage")
    return value


ROUTE_OPTION_EFFORTS = frozenset({"instant", "low", "medium", "high", "max"})


def bounded_route_options(value: object) -> dict[str, JSONValue] | None:
    """Canonical session route options, or None when nothing is set.

    Only the three contract fields survive, each validated; an
    all-null object is the inherit state and stores as None. Used
    at every ingress (storage decode, import, hub) so a malformed
    snapshot cannot persist options the contract would reject.
    """
    if not isinstance(value, dict):
        return None
    effort = value.get("reasoning_effort")
    thinking = value.get("thinking_enabled")
    summary = value.get("reasoning_summary")
    result: dict[str, JSONValue] = {
        "reasoning_effort": effort if effort in ROUTE_OPTION_EFFORTS else None,
        "thinking_enabled": thinking if isinstance(thinking, bool) else None,
        "reasoning_summary": summary if isinstance(summary, bool) else None,
    }
    if all(item is None for item in result.values()):
        return None
    return result


# Canonical v1 DDL for the message tables (no seq; seq arrives with v2).
_MESSAGE_TABLE_DDL_V1 = """
    CREATE TABLE {table_name} (
        message_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL,
        trace_id TEXT,
        parent_user_message_id TEXT,
        attachments_json TEXT NOT NULL DEFAULT '[]',
        FOREIGN KEY(session_id) REFERENCES ui_sessions(session_id) ON DELETE CASCADE
    )
"""

# ADD COLUMN definitions for additive repair of a message table. NOT NULL
# columns need a default value (SQLite refuses ADD COLUMN ... NOT NULL
# without one); the defaults only ever apply to a column a legacy table
# lacked, and every write supplies the real value.
_MESSAGE_COLUMN_ADD: tuple[tuple[str, str], ...] = (
    ("session_id", "session_id TEXT NOT NULL DEFAULT ''"),
    ("role", "role TEXT NOT NULL DEFAULT ''"),
    ("content", "content TEXT NOT NULL DEFAULT ''"),
    ("created_at", "created_at TEXT NOT NULL DEFAULT ''"),
    ("trace_id", "trace_id TEXT"),
    ("parent_user_message_id", "parent_user_message_id TEXT"),
    ("attachments_json", "attachments_json TEXT NOT NULL DEFAULT '[]'"),
)


# Session tools_state is a bool map over a handful of known tool keys
# (seven today, safe_mode excluded -- policy owns it), persisted in
# tools_state_json and returned whole in every session snapshot,
# export and security read. The HTTP security endpoint and the CAS
# whitelist the keys, but hub set/import/restore and the storage
# decode accepted an arbitrary map: 100k entries with a megabyte key
# persisted and echoed forever. The caps are generous for real tool
# growth (entry cap mirrors no registry -- the hub must not learn the
# tool list -- key cap mirrors the computer-event tool cap). An
# oversize key is not recorded, never truncated into a different
# tool name. Past the entry cap, entries survive by tier -- known
# False, unknown False, known True, unknown True: a dropped known
# restriction would silently re-enable a tool the owner disabled
# (64 unknown False entries must not crowd out fs=False), while a
# dropped True override only falls back to the default. The known
# set mirrors DEFAULT_TOOLS_STATE minus safe_mode and is the same
# whitelist the hub CAS enforces, defined here so both share it.
MAX_TOOLS_STATE_ENTRIES = 64
MAX_TOOLS_STATE_KEY_CHARS = 128
KNOWN_TOOLS_STATE_KEYS = frozenset({"fs", "shell", "web", "project", "img", "tts", "stt"})


def bounded_tools_state(value: object) -> dict[str, bool] | None:
    """Canonical bounded tools_state, or None when nothing survives."""
    if not isinstance(value, dict):
        return None
    entries = [
        (key, item)
        for key, item in value.items()
        if isinstance(key, str)
        and isinstance(item, bool)
        and key != "safe_mode"
        and 0 < len(key) <= MAX_TOOLS_STATE_KEY_CHARS
    ]
    if len(entries) > MAX_TOOLS_STATE_ENTRIES:
        tiers = (
            [entry for entry in entries if entry[0] in KNOWN_TOOLS_STATE_KEYS and not entry[1]]
            + [
                entry
                for entry in entries
                if entry[0] not in KNOWN_TOOLS_STATE_KEYS and not entry[1]
            ]
            + [entry for entry in entries if entry[0] in KNOWN_TOOLS_STATE_KEYS and entry[1]]
            + [entry for entry in entries if entry[0] not in KNOWN_TOOLS_STATE_KEYS and entry[1]]
        )
        kept = {key for key, _item in tiers[:MAX_TOOLS_STATE_ENTRIES]}
        entries = [entry for entry in entries if entry[0] in kept]
    return dict(entries) or None


class PrimarySessionConflictError(ValueError):
    """The observed primary pointer or target has changed."""


class PrimarySessionUnavailableError(RuntimeError):
    """A primary pointer is not backed by a valid scoped session."""


class TranscriptRevisionConflictError(ValueError):
    """The observed transcript revision no longer matches storage."""


class OriginalHistoryPageTooLargeError(ValueError):
    """One original cannot fit in a bounded history page."""


class OriginalHistorySequenceError(ValueError):
    """The durable ordering cannot be represented safely."""


class TranscriptMessageErasedError(RuntimeError):
    """An accepted message identity or its parent was explicitly erased."""


class TranscriptExportIncompleteError(RuntimeError):
    """The legacy export cannot include all durable originals."""


class TranscriptExportChangedError(RuntimeError):
    """The in-memory snapshot no longer represents the owned archive."""


class _UnsupportedSchemaError(RuntimeError):
    """UI session schema cannot be adopted or migrated automatically.

    Raised for a legacy layout (ui_messages), an unknown user_version, or a
    table/column set that additive normalization cannot repair (for example
    an extra column, DB-02). The destructive-reset path catches only this
    error, never unrelated SQLite or programming errors.
    """


@dataclass(frozen=True)
class PersistedSession:
    session_id: str
    created_at: str
    updated_at: str
    status: str
    decision: dict[str, JSONValue] | None
    messages: list[dict[str, JSONValue]]
    principal_id: str | None = None
    model_provider: str | None = None
    model_id: str | None = None
    route_options: dict[str, JSONValue] | None = None
    title_override: str | None = None
    folder_id: str | None = None
    output_text: str | None = None
    output_updated_at: str | None = None
    files: list[str] = field(default_factory=list)
    artifacts: list[dict[str, JSONValue]] = field(default_factory=list)
    artifact_tombstones: list[dict[str, JSONValue]] = field(default_factory=list)
    workspace_root: str | None = None
    policy_profile: str | None = None
    yolo_armed: bool = False
    yolo_armed_at: str | None = None
    tools_state: dict[str, bool] | None = None
    security_revision: str = field(default_factory=lambda: uuid.uuid4().hex)
    mode: str = "ask"
    active_plan: dict[str, JSONValue] | None = None
    active_task: dict[str, JSONValue] | None = None
    auto_state: dict[str, JSONValue] | None = None
    run_stop: dict[str, JSONValue] | None = None
    plan_cancel: dict[str, JSONValue] | None = None
    connected_pin: ProjectPin | None = None
    lineage_id: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class AutoCurrentRunPointer:
    """Private readback correlation only, never an execution grant."""

    revision: str
    lineage: str
    run_id: str
    attempt_id: str
    message_id: str
    source_digest: str
    stream_id: str
    ambiguous: bool = False

    def __post_init__(self) -> None:
        _checked_lineage_id(self.lineage)
        if type(self.ambiguous) is not bool:
            raise ValueError("Invalid Auto current pointer")
        for value in (self.revision, self.message_id, self.stream_id):
            if type(value) is not str or re.fullmatch(r"[0-9a-f]{32}", value) is None:
                raise ValueError("Invalid Auto current pointer")
        for value in (self.run_id, self.attempt_id):
            if (
                type(value) is not str
                or re.fullmatch(
                    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value
                )
                is None
            ):
                raise ValueError("Invalid Auto current pointer")
        if (
            type(self.source_digest) is not str
            or re.fullmatch(r"[0-9a-f]{64}", self.source_digest) is None
        ):
            raise ValueError("Invalid Auto current pointer")

    def encode(self) -> str:
        return json.dumps(
            {
                "revision": self.revision,
                "lineage": self.lineage,
                "run_id": self.run_id,
                "attempt_id": self.attempt_id,
                "message_id": self.message_id,
                "source_digest": self.source_digest,
                "stream_id": self.stream_id,
                "ambiguous": self.ambiguous,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def decode(cls, raw: object) -> AutoCurrentRunPointer:
        def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("Invalid Auto current pointer")
            return result

        if type(raw) is not str or len(raw) > 1024:
            raise ValueError("Invalid Auto current pointer")
        value = json.loads(raw, object_pairs_hook=unique_object)
        if type(value) is not dict or set(value) != {
            "revision",
            "lineage",
            "run_id",
            "attempt_id",
            "message_id",
            "source_digest",
            "stream_id",
            "ambiguous",
        }:
            raise ValueError("Invalid Auto current pointer")
        pointer = cls(**value)
        if pointer.encode() != raw:
            raise ValueError("Invalid Auto current pointer")
        return pointer


@dataclass(frozen=True)
class PrimarySessionState:
    session_id: str | None = None
    revision: str | None = None


@dataclass(frozen=True)
class TranscriptDelta:
    """Explicit mutations of durable history; omission is not erasure.

    Callers must supply accepted, original messages only. The hot snapshot
    on PersistedSession is not authoritative for this operation. Existing
    messages are immutable; erase their IDs explicitly for replacement.
    """

    accepted_messages: tuple[dict[str, JSONValue], ...] = ()
    erased_message_ids: tuple[str, ...] = ()
    # Explicit regen: replace one erased original with a new accepted
    # message in the same lane and chronological slot.
    replacement_ids: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class TranscriptCommit:
    revision: str
    hot_messages: tuple[dict[str, JSONValue], ...] = ()
    lineage_id: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class OriginalHistoryPage:
    messages: tuple[dict[str, JSONValue], ...]
    revision: str | None
    next_after_seq: int | None


@dataclass(frozen=True)
class PersistedChatThreadRecord:
    thread_id: str
    principal_id: str | None
    created_at: str
    updated_at: str
    status: str
    decision: dict[str, JSONValue] | None
    messages: list[dict[str, JSONValue]]
    model_provider: str | None = None
    model_id: str | None = None
    route_options: dict[str, JSONValue] | None = None
    title_override: str | None = None
    folder_id: str | None = None
    output_text: str | None = None
    output_updated_at: str | None = None
    files: list[str] = field(default_factory=list)
    artifacts: list[dict[str, JSONValue]] = field(default_factory=list)
    artifact_tombstones: list[dict[str, JSONValue]] = field(default_factory=list)


@dataclass(frozen=True)
class PersistedWorkspaceSessionRecord:
    session_id: str
    principal_id: str | None
    created_at: str
    updated_at: str
    messages: list[dict[str, JSONValue]]
    workspace_root: str | None = None
    policy_profile: str | None = None
    yolo_armed: bool = False
    yolo_armed_at: str | None = None
    tools_state: dict[str, bool] | None = None
    security_revision: str = field(default_factory=lambda: uuid.uuid4().hex)
    mode: str = "ask"
    active_plan: dict[str, JSONValue] | None = None
    active_task: dict[str, JSONValue] | None = None
    auto_state: dict[str, JSONValue] | None = None
    run_stop: dict[str, JSONValue] | None = None
    plan_cancel: dict[str, JSONValue] | None = None
    connected_pin: ProjectPin | None = None
    lineage_id: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class PersistedSessionDomainRecords:
    chat: PersistedChatThreadRecord
    workspace: PersistedWorkspaceSessionRecord


@dataclass(frozen=True)
class PersistedFolder:
    folder_id: str
    name: str
    created_at: str
    updated_at: str
    principal_id: str | None = None


def split_persisted_session_domains(session: PersistedSession) -> PersistedSessionDomainRecords:
    chat_messages: list[dict[str, JSONValue]] = []
    workspace_messages: list[dict[str, JSONValue]] = []
    for message in session.messages:
        lane = _normalize_legacy_lane(message.get("lane"))
        stripped = _message_without_legacy_lane(message)
        if lane == "workspace":
            workspace_messages.append(stripped)
        else:
            chat_messages.append(stripped)
    return PersistedSessionDomainRecords(
        chat=PersistedChatThreadRecord(
            thread_id=session.session_id,
            principal_id=session.principal_id,
            created_at=session.created_at,
            updated_at=session.updated_at,
            status=session.status,
            decision=(dict(session.decision) if session.decision is not None else None),
            messages=chat_messages,
            model_provider=session.model_provider,
            model_id=session.model_id,
            route_options=bounded_route_options(session.route_options),
            title_override=session.title_override,
            folder_id=session.folder_id,
            output_text=session.output_text,
            output_updated_at=session.output_updated_at,
            files=list(session.files),
            artifacts=[dict(item) for item in session.artifacts],
            artifact_tombstones=[dict(item) for item in session.artifact_tombstones],
        ),
        workspace=PersistedWorkspaceSessionRecord(
            session_id=session.session_id,
            principal_id=session.principal_id,
            created_at=session.created_at,
            updated_at=session.updated_at,
            messages=workspace_messages,
            workspace_root=session.workspace_root,
            policy_profile=session.policy_profile,
            yolo_armed=session.yolo_armed,
            yolo_armed_at=session.yolo_armed_at,
            tools_state=bounded_tools_state(session.tools_state),
            security_revision=session.security_revision,
            mode=session.mode,
            active_plan=(dict(session.active_plan) if session.active_plan is not None else None),
            active_task=(dict(session.active_task) if session.active_task is not None else None),
            auto_state=(dict(session.auto_state) if session.auto_state is not None else None),
            run_stop=(dict(session.run_stop) if session.run_stop is not None else None),
            plan_cancel=(dict(session.plan_cancel) if session.plan_cancel is not None else None),
            connected_pin=session.connected_pin,
            lineage_id=session.lineage_id,
        ),
    )


def legacy_session_from_domain_records(records: PersistedSessionDomainRecords) -> PersistedSession:
    chat = records.chat
    workspace = records.workspace
    chat_messages = [_message_with_legacy_lane(message, lane="chat") for message in chat.messages]
    workspace_messages = [
        _message_with_legacy_lane(message, lane="workspace") for message in workspace.messages
    ]
    if all(isinstance(message.get("seq"), int) for message in chat_messages + workspace_messages):
        # v2: every message carries the global monotonic sequence, so the
        # true interleaved order survives the lane split. Without seq (v1
        # records, tests) fall back to the historical lane-major order.
        messages = sorted(chat_messages + workspace_messages, key=_message_seq_key)
    else:
        messages = chat_messages + workspace_messages
    return PersistedSession(
        session_id=chat.thread_id,
        principal_id=chat.principal_id,
        created_at=chat.created_at,
        updated_at=max(chat.updated_at, workspace.updated_at),
        status=chat.status,
        decision=(dict(chat.decision) if chat.decision is not None else None),
        messages=messages,
        model_provider=chat.model_provider,
        model_id=chat.model_id,
        route_options=bounded_route_options(chat.route_options),
        title_override=chat.title_override,
        folder_id=chat.folder_id,
        output_text=chat.output_text,
        output_updated_at=chat.output_updated_at,
        files=list(chat.files),
        artifacts=[dict(item) for item in chat.artifacts],
        artifact_tombstones=[dict(item) for item in chat.artifact_tombstones],
        workspace_root=workspace.workspace_root,
        policy_profile=workspace.policy_profile,
        yolo_armed=workspace.yolo_armed,
        yolo_armed_at=workspace.yolo_armed_at,
        tools_state=bounded_tools_state(workspace.tools_state),
        security_revision=workspace.security_revision,
        mode=workspace.mode,
        active_plan=(dict(workspace.active_plan) if workspace.active_plan is not None else None),
        active_task=(dict(workspace.active_task) if workspace.active_task is not None else None),
        auto_state=(dict(workspace.auto_state) if workspace.auto_state is not None else None),
        run_stop=(dict(workspace.run_stop) if workspace.run_stop is not None else None),
        plan_cancel=(dict(workspace.plan_cancel) if workspace.plan_cancel is not None else None),
        connected_pin=workspace.connected_pin,
        lineage_id=workspace.lineage_id,
    )


def _check_security_revision(
    session: PersistedSession,
    current: tuple[str | None, str | None, str | None, dict[str, bool] | None] | None,
    expected_revision: str | None,
    restore_owner_principal_id: str | None,
) -> None:
    if len(session.security_revision) != 32 or any(
        char not in "0123456789abcdef" for char in session.security_revision
    ):
        raise ValueError("Invalid session security revision")
    if current is None:
        if expected_revision is not None:
            raise ValueError("Session security revision conflict")
        return
    current_principal, current_revision, current_profile, current_tools = current
    if current_principal != session.principal_id:
        # Only startup may perform UIHub's existing persisted-principal normalization.
        normalized = current_principal.strip() if isinstance(current_principal, str) else ""
        restored_principal = (
            restore_owner_principal_id if not normalized or normalized == "legacy" else normalized
        )
        if restore_owner_principal_id is None or session.principal_id != restored_principal:
            raise PermissionError("Session security principal conflict")
    expected = expected_revision if expected_revision is not None else session.security_revision
    if current_revision is None or current_revision != expected:
        raise ValueError("Session security revision conflict")
    # Match the existing UIHub restore normalization, without rewriting stored data.
    # Both sides bounded: a save that only drops over-bound legacy
    # entries is not a security change and must not demand a new
    # revision from an ordinary persist.
    previous_tools = bounded_tools_state(current_tools) or {}
    next_tools = bounded_tools_state(session.tools_state) or {}
    changed = (
        normalize_policy_profile(current_profile)
        != normalize_policy_profile(session.policy_profile)
        or previous_tools != next_tools
    )
    if changed and session.security_revision == current_revision:
        raise ValueError("Session security update requires a new revision")


class UISessionStorage(Protocol):
    def migrate_principals_once(
        self,
        *,
        migration_id: str,
        source_principal_ids: Collection[str],
        target_principal_id: str,
    ) -> None: ...

    def load_sessions(self) -> list[PersistedSession]: ...

    def save_session(
        self,
        session: PersistedSession,
        *,
        expected_security_revision: str | None = None,
        restore_owner_principal_id: str | None = None,
    ) -> None: ...

    def delete_sessions(self, session_ids: Sequence[str]) -> None: ...

    def load_folders(self) -> list[PersistedFolder]: ...

    def save_folder(self, folder: PersistedFolder) -> None: ...

    def delete_folders(self, folder_ids: Sequence[str]) -> None: ...

    def get_plan_quota_lock(self, principal_id: str, provider: str) -> str | None: ...

    def set_plan_quota_lock(self, principal_id: str, provider: str, locked_at: str) -> None: ...

    def clear_plan_quota_lock(self, principal_id: str, provider: str) -> None: ...


class InMemoryUISessionStorage:
    def __init__(self) -> None:
        self._sessions: dict[str, PersistedSession] = {}
        self._folders: dict[str, PersistedFolder] = {}
        self._principal_migrations: set[str] = set()
        self._plan_quota_locks: dict[str, str] = {}

    def migrate_principals_once(
        self,
        *,
        migration_id: str,
        source_principal_ids: Collection[str],
        target_principal_id: str,
    ) -> None:
        if migration_id in self._principal_migrations:
            return
        sources = {value.strip() for value in source_principal_ids if value.strip()}
        for session_id, session in tuple(self._sessions.items()):
            if session.principal_id in sources:
                self._sessions[session_id] = replace(
                    session,
                    principal_id=target_principal_id,
                )
        for folder_id, folder in tuple(self._folders.items()):
            if folder.principal_id in sources:
                self._folders[folder_id] = replace(
                    folder,
                    principal_id=target_principal_id,
                )
        self._principal_migrations.add(migration_id)

    def load_sessions(self) -> list[PersistedSession]:
        return [self._clone_session(item) for item in self._sessions.values()]

    def save_session(
        self,
        session: PersistedSession,
        *,
        expected_security_revision: str | None = None,
        restore_owner_principal_id: str | None = None,
    ) -> None:
        current = self._sessions.get(session.session_id)
        _check_security_revision(
            session,
            (
                current.principal_id,
                current.security_revision,
                current.policy_profile,
                current.tools_state,
            )
            if current is not None
            else None,
            expected_security_revision,
            restore_owner_principal_id,
        )
        if current is not None and current.connected_pin != session.connected_pin:
            raise ValueError("Connected project binding is immutable")
        self._sessions[session.session_id] = self._clone_session(session)

    def delete_sessions(self, session_ids: Sequence[str]) -> None:
        for session_id in session_ids:
            self._sessions.pop(session_id, None)

    def load_folders(self) -> list[PersistedFolder]:
        return [self._clone_folder(item) for item in self._folders.values()]

    def save_folder(self, folder: PersistedFolder) -> None:
        self._folders[folder.folder_id] = self._clone_folder(folder)

    def delete_folders(self, folder_ids: Sequence[str]) -> None:
        # Mirror the SQLite implementation: deleting a folder
        # unassigns its persisted sessions in the same operation,
        # so a restart never resurrects a dangling folder_id.
        removed = set(folder_ids)
        for folder_id in folder_ids:
            self._folders.pop(folder_id, None)
        for session_id, session in tuple(self._sessions.items()):
            if session.folder_id in removed:
                self._sessions[session_id] = replace(session, folder_id=None)

    def get_plan_quota_lock(self, principal_id: str, provider: str) -> str | None:
        return self._plan_quota_locks.get(_plan_quota_lock_key(principal_id, provider))

    def set_plan_quota_lock(self, principal_id: str, provider: str, locked_at: str) -> None:
        self._plan_quota_locks[_plan_quota_lock_key(principal_id, provider)] = locked_at

    def clear_plan_quota_lock(self, principal_id: str, provider: str) -> None:
        self._plan_quota_locks.pop(_plan_quota_lock_key(principal_id, provider), None)

    def _clone_session(self, session: PersistedSession) -> PersistedSession:
        decision = dict(session.decision) if session.decision is not None else None
        messages = [dict(item) for item in session.messages]
        return PersistedSession(
            session_id=session.session_id,
            principal_id=session.principal_id,
            created_at=session.created_at,
            updated_at=session.updated_at,
            status=session.status,
            decision=decision,
            messages=messages,
            model_provider=session.model_provider,
            model_id=session.model_id,
            route_options=bounded_route_options(session.route_options),
            title_override=session.title_override,
            folder_id=session.folder_id,
            output_text=session.output_text,
            output_updated_at=session.output_updated_at,
            files=list(session.files),
            artifacts=[dict(item) for item in session.artifacts],
            artifact_tombstones=[dict(item) for item in session.artifact_tombstones],
            workspace_root=session.workspace_root,
            policy_profile=session.policy_profile,
            yolo_armed=session.yolo_armed,
            yolo_armed_at=session.yolo_armed_at,
            tools_state=bounded_tools_state(session.tools_state),
            security_revision=session.security_revision,
            mode=session.mode,
            active_plan=(dict(session.active_plan) if session.active_plan is not None else None),
            active_task=(dict(session.active_task) if session.active_task is not None else None),
            auto_state=(dict(session.auto_state) if session.auto_state is not None else None),
            run_stop=(dict(session.run_stop) if session.run_stop is not None else None),
            plan_cancel=(dict(session.plan_cancel) if session.plan_cancel is not None else None),
            connected_pin=session.connected_pin,
        )

    def _clone_folder(self, folder: PersistedFolder) -> PersistedFolder:
        return PersistedFolder(
            folder_id=folder.folder_id,
            name=folder.name,
            created_at=folder.created_at,
            updated_at=folder.updated_at,
            principal_id=folder.principal_id,
        )


class SQLiteUISessionStorage:
    def __init__(self, db_path: Path, *, allow_destructive_reset: bool = False) -> None:
        self._db_path = db_path
        # Off by default: an unsupported schema fails the start instead of
        # silently discarding stored sessions (DB-01/DB-02). Only an explicit
        # opt-in (SLAVIK_UI_STORAGE_ALLOW_DESTRUCTIVE_RESET=true) resets.
        self._allow_destructive_reset = allow_destructive_reset
        self._initialize_schema()

    def migrate_principals_once(
        self,
        *,
        migration_id: str,
        source_principal_ids: Collection[str],
        target_principal_id: str,
    ) -> None:
        sources = sorted({value.strip() for value in source_principal_ids if value.strip()})
        if not sources:
            return
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            migrated = conn.execute(
                "SELECT 1 FROM ui_storage_migrations WHERE migration_id = ?",
                (migration_id,),
            ).fetchone()
            if migrated is not None:
                return
            placeholders = ", ".join("?" for _ in sources)
            parameters = (target_principal_id, *sources)
            affected = conn.execute(
                "SELECT session_id, principal_id, lineage_id FROM ui_sessions "
                f"WHERE principal_id IN ({placeholders})",
                tuple(sources),
            ).fetchall()
            for row in affected:
                _checked_lineage_id(row["lineage_id"])
            conn.execute(
                f"UPDATE ui_sessions SET principal_id = ? WHERE principal_id IN ({placeholders})",
                parameters,
            )
            for row in affected:
                if row["principal_id"] != target_principal_id:
                    self._clear_primary_session_if_target(
                        conn, row["principal_id"], row["session_id"]
                    )
                    # A formerly foreign/dangling target pointer is not a
                    # designation of this incoming session incarnation.
                    self._clear_primary_session_if_target(
                        conn, target_principal_id, row["session_id"]
                    )
                self._move_transcript_scope(
                    conn, row["session_id"], row["principal_id"], target_principal_id
                )
                self._rotate_transcript_revision(conn, row["session_id"], target_principal_id)
            conn.execute(
                f"UPDATE ui_folders SET principal_id = ? WHERE principal_id IN ({placeholders})",
                parameters,
            )
            conn.execute(
                "INSERT INTO ui_storage_migrations (migration_id) VALUES (?)",
                (migration_id,),
            )
            conn.commit()

    def _read_primary_session(
        self, conn: sqlite3.Connection, principal_id: str
    ) -> PrimarySessionState:
        row = conn.execute(
            "SELECT value FROM ui_storage_meta WHERE key=?", (_primary_key(principal_id),)
        ).fetchone()
        return (
            self._decode_primary_session(row["value"]) if row is not None else PrimarySessionState()
        )

    @staticmethod
    def _decode_primary_session(raw: object) -> PrimarySessionState:
        def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("Invalid pointer")
            return result

        try:
            if not isinstance(raw, str) or len(raw) > 2048:
                raise ValueError("Invalid pointer")
            obj = json.loads(raw, object_pairs_hook=unique_object)
            if not isinstance(obj, dict) or set(obj) != {"session_id", "revision"}:
                raise ValueError("Invalid pointer")
            session_id = obj["session_id"]
            revision = obj["revision"]
            if (
                (
                    session_id is not None
                    and (
                        not isinstance(session_id, str)
                        or not 1 <= len(session_id) <= 256
                        or session_id.strip() != session_id
                    )
                )
                or not isinstance(revision, str)
                or re.fullmatch(r"[0-9a-f]{32}", revision) is None
            ):
                raise ValueError("Invalid pointer")
            if session_id is not None:
                # Reject JSON-escaped unpaired surrogates before SQLite binding.
                session_id.encode("utf-8")
        except (ValueError, TypeError, RecursionError) as exc:
            raise PrimarySessionUnavailableError("Primary session unavailable") from exc
        return PrimarySessionState(session_id, revision)

    def _write_primary_session(
        self, conn: sqlite3.Connection, principal_id: str, session_id: str | None
    ) -> PrimarySessionState:
        pointer = PrimarySessionState(session_id, uuid.uuid4().hex)
        conn.execute(
            "INSERT INTO ui_storage_meta(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (
                _primary_key(principal_id),
                json.dumps(
                    {"session_id": pointer.session_id, "revision": pointer.revision},
                    ensure_ascii=False,
                ),
            ),
        )
        return pointer

    def _clear_primary_session_if_target(
        self, conn: sqlite3.Connection, principal_id: str | None, session_id: str
    ) -> None:
        if principal_id and self._read_primary_session(conn, principal_id).session_id == session_id:
            # Empty pointer carries a fresh CAS revision, not the erased ID.
            self._write_primary_session(conn, principal_id, None)

    @staticmethod
    def _check_primary_scope(
        conn: sqlite3.Connection, principal_id: str, pointer: PrimarySessionState
    ) -> None:
        if (
            pointer.session_id is not None
            and conn.execute(
                "SELECT 1 FROM ui_sessions WHERE session_id=? AND principal_id=? "
                "AND connected_pin_json IS NULL",
                (pointer.session_id, principal_id),
            ).fetchone()
            is None
        ):
            raise PrimarySessionUnavailableError("Primary session unavailable")

    def get_retention_primary_sessions(
        self, principal_ids: Collection[str]
    ) -> dict[str, PrimarySessionState | None]:
        """Return None for an uncertain principal: protect all its sessions from retention.

        A database-wide failure is not an empty pointer set and must propagate.
        An absent pointer instead returns the ordinary empty PrimarySessionState.
        """
        by_key = {_primary_key(principal): principal for principal in principal_ids}
        result: dict[str, PrimarySessionState | None] = {
            principal: PrimarySessionState() for principal in principal_ids
        }
        keys = tuple(by_key)
        with self._connect() as conn:
            conn.execute("BEGIN")
            # Bound SQL variables on SQLite installations with low limits.
            for start in range(0, len(keys), 250):
                batch = keys[start : start + 250]
                placeholders = ", ".join("?" for _ in batch)
                for row in conn.execute(
                    f"SELECT key,value FROM ui_storage_meta WHERE key IN ({placeholders})", batch
                ):
                    principal_id = by_key[str(row["key"])]
                    try:
                        pointer = self._decode_primary_session(row["value"])
                        self._check_primary_scope(conn, principal_id, pointer)
                    except PrimarySessionUnavailableError:
                        result[principal_id] = None
                    else:
                        result[principal_id] = pointer
        return result

    def get_primary_sessions(
        self, principal_ids: Collection[str]
    ) -> dict[str, PrimarySessionState]:
        result = self.get_retention_primary_sessions(principal_ids)
        if any(pointer is None for pointer in result.values()):
            raise PrimarySessionUnavailableError("Primary session unavailable")
        return {principal: pointer for principal, pointer in result.items() if pointer is not None}

    def get_primary_session(self, principal_id: str) -> PrimarySessionState:
        return self.get_primary_sessions([principal_id])[principal_id]

    def set_primary_session(
        self,
        principal_id: str,
        session_id: str | None,
        *,
        expected_revision: str | None,
        expected_transcript_revision: str | None,
    ) -> PrimarySessionState:
        if not isinstance(principal_id, str) or not principal_id.strip():
            raise PermissionError("Session unavailable")
        if session_id is not None and (
            not isinstance(session_id, str)
            or not 1 <= len(session_id) <= 256
            or session_id.strip() != session_id
        ):
            raise ValueError("Invalid primary session")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if session_id is not None:
                if (
                    conn.execute(
                        "SELECT 1 FROM ui_sessions WHERE session_id=? AND principal_id=? "
                        "AND connected_pin_json IS NULL",
                        (session_id, principal_id),
                    ).fetchone()
                    is None
                ):
                    raise PermissionError("Session unavailable")
                try:
                    self._check_transcript_read(
                        conn, session_id, principal_id, expected_transcript_revision
                    )
                except TranscriptRevisionConflictError as exc:
                    raise PrimarySessionConflictError("Primary target changed") from exc
            current = self._read_primary_session(conn, principal_id)
            self._check_primary_scope(conn, principal_id, current)
            if current.revision != expected_revision:
                raise PrimarySessionConflictError("Primary pointer changed")
            if current.session_id == session_id:
                return current
            pointer = self._write_primary_session(conn, principal_id, session_id)
            conn.commit()
            return pointer

    def load_sessions(self) -> list[PersistedSession]:
        with self._connect() as conn:
            return self._load_sessions(conn)

    def load_hot_sessions_with_revisions(
        self, hot_limit: int
    ) -> list[tuple[PersistedSession, str | None]]:
        """Read session hot tails and durable revisions in the same DB snapshot."""
        with self._connect() as conn:
            conn.execute("BEGIN")
            sessions = self._load_sessions(conn, hot_limit=hot_limit if hot_limit > 0 else None)
            revisions = {
                str(row["key"]): str(row["value"])
                for row in conn.execute(
                    "SELECT key, value FROM ui_storage_meta WHERE key LIKE 'transcript_revision:%'"
                )
            }
            return [
                (
                    session,
                    revisions.get(
                        _transcript_revision_key(session.session_id, session.principal_id)
                    ),
                )
                for session in sessions
            ]

    def _load_sessions(
        self, conn: sqlite3.Connection, *, hot_limit: int | None = None
    ) -> list[PersistedSession]:
        sessions: list[PersistedSession] = []
        rows = conn.execute(
            """
            SELECT session_id, created_at, updated_at, status, decision_json
                , principal_id
                , model_provider, model_id, title_override, folder_id
                , output_text, output_updated_at, files_json, artifacts_json
                , workspace_root, policy_profile, yolo_armed, yolo_armed_at
                , tools_state_json, security_revision
                , mode, active_plan_json, active_task_json, auto_state_json
                , run_stop_json, plan_cancel_json, artifact_tombstones_json, route_options_json
                , connected_pin_json, lineage_id
            FROM ui_sessions
            """,
        ).fetchall()
        # DB-03: one batched message load (two SELECTs, one per lane)
        # instead of one _load_messages call per session.
        session_ids = [str(row["session_id"]) for row in rows]
        messages_by_session = self._load_messages_for_sessions(
            conn, session_ids, hot_limit=hot_limit
        )
        for row in rows:
            session_id = str(row["session_id"])
            messages = messages_by_session.get(session_id, [])
            sessions.append(
                PersistedSession(
                    session_id=session_id,
                    principal_id=row["principal_id"],
                    created_at=str(row["created_at"]),
                    updated_at=str(row["updated_at"]),
                    status=str(row["status"]),
                    decision=self._decode_decision(row["decision_json"]),
                    messages=messages,
                    model_provider=_optional_str(row["model_provider"]),
                    model_id=_optional_str(row["model_id"]),
                    route_options=self._decode_route_options(row["route_options_json"]),
                    title_override=_optional_str(row["title_override"]),
                    folder_id=_optional_str(row["folder_id"]),
                    output_text=_optional_str(row["output_text"]),
                    output_updated_at=_optional_str(row["output_updated_at"]),
                    files=self._decode_files(row["files_json"]),
                    artifacts=self._decode_artifacts(row["artifacts_json"]),
                    artifact_tombstones=self._decode_artifacts(row["artifact_tombstones_json"]),
                    workspace_root=_optional_str(row["workspace_root"]),
                    policy_profile=_optional_str(row["policy_profile"]),
                    yolo_armed=bool(int(row["yolo_armed"] or 0)),
                    yolo_armed_at=_optional_str(row["yolo_armed_at"]),
                    tools_state=self._decode_tools_state(row["tools_state_json"]),
                    security_revision=str(row["security_revision"]),
                    mode=self._decode_mode(row["mode"]),
                    active_plan=self._decode_json_object(row["active_plan_json"]),
                    active_task=self._decode_json_object(row["active_task_json"]),
                    auto_state=self._decode_json_object(row["auto_state_json"]),
                    run_stop=self._decode_json_object(row["run_stop_json"]),
                    plan_cancel=self._decode_json_object(row["plan_cancel_json"]),
                    connected_pin=ProjectPin.decode(row["connected_pin_json"]),
                    lineage_id=_checked_lineage_id(row["lineage_id"]),
                ),
            )
        return sessions

    def save_session(
        self,
        session: PersistedSession,
        *,
        expected_security_revision: str | None = None,
        restore_owner_principal_id: str | None = None,
    ) -> None:
        """Legacy authoritative snapshot replacement (including explicit omissions)."""
        self._save_session(
            session,
            expected_security_revision=expected_security_revision,
            restore_owner_principal_id=restore_owner_principal_id,
        )

    def save_session_snapshot_with_revision(
        self,
        session: PersistedSession,
        *,
        expected_security_revision: str | None = None,
        expected_transcript_revision: object = _NO_TRANSCRIPT_CAS,
    ) -> str:
        """Explicit full replacement, returning the revision assigned in its transaction."""
        return self.save_session_snapshot_commit(
            session,
            expected_security_revision=expected_security_revision,
            expected_transcript_revision=expected_transcript_revision,
        ).revision

    def save_session_snapshot_commit(
        self,
        session: PersistedSession,
        *,
        expected_security_revision: str | None = None,
        expected_transcript_revision: object = _NO_TRANSCRIPT_CAS,
    ) -> TranscriptCommit:
        """Full replacement: both revision and fresh lineage come from the write transaction."""
        return self._save_session(
            session,
            expected_security_revision=expected_security_revision,
            expected_transcript_revision=expected_transcript_revision,
        )

    def restore_session_hot_delta(
        self,
        session: PersistedSession,
        delta: TranscriptDelta,
        *,
        restore_owner_principal_id: str,
        expected_transcript_revision: str | None,
    ) -> str:
        """Startup-only principal normalization using the existing restore-owner check."""
        if not isinstance(delta, TranscriptDelta):
            raise TypeError("TranscriptDelta required")
        return self._save_session(
            session,
            expected_security_revision=session.security_revision,
            restore_owner_principal_id=restore_owner_principal_id,
            transcript_delta=delta,
            expected_transcript_revision=expected_transcript_revision,
        ).revision

    def get_owned_session_lineage(self, session_id: str, principal_id: str) -> str | None:
        """Read only the exact owned durable identity; never a transcript or grant."""
        if not session_id or not principal_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT lineage_id FROM ui_sessions WHERE session_id=? AND principal_id=?",
                (session_id, principal_id),
            ).fetchone()
            return _checked_lineage_id(row["lineage_id"]) if row is not None else None

    def get_transcript_revision(self, session_id: str, principal_id: str) -> str | None:
        """Return the scoped optimistic token; None means an unversioned legacy row."""
        if not principal_id:
            raise PermissionError("Session unavailable")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT m.value FROM ui_sessions s "
                "LEFT JOIN ui_storage_meta m ON m.key = ? "
                "WHERE s.session_id = ? AND s.principal_id = ?",
                (_transcript_revision_key(session_id, principal_id), session_id, principal_id),
            ).fetchone()
            if row is None:
                raise PermissionError("Session unavailable")
            return str(row["value"]) if row["value"] is not None else None

    def _check_transcript_read(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        principal_id: str,
        expected_transcript_revision: str | None,
    ) -> None:
        if not isinstance(principal_id, str) or not principal_id.strip():
            raise PermissionError("Session unavailable")
        row = conn.execute(
            "SELECT m.value FROM ui_sessions s "
            "LEFT JOIN ui_storage_meta m ON m.key = ? "
            "WHERE s.session_id = ? AND s.principal_id = ?",
            (_transcript_revision_key(session_id, principal_id), session_id, principal_id),
        ).fetchone()
        if row is None:
            raise PermissionError("Session unavailable")
        current = str(row["value"]) if row["value"] is not None else None
        if current != expected_transcript_revision:
            raise TranscriptRevisionConflictError("Session transcript revision conflict")

    def assert_complete_export(
        self,
        principal_id: str,
        snapshots: dict[str, tuple[str | None, list[dict[str, JSONValue]]]],
    ) -> None:
        """Verify the complete legacy export without loading cold content.

        A single read transaction binds all owned sessions and transcript
        revisions. Refuse rather than return an ordinary partial export.
        """
        with self._connect() as conn:
            conn.execute("BEGIN")
            owned = conn.execute(
                "SELECT session_id FROM ui_sessions WHERE principal_id=? LIMIT ?",
                (principal_id, len(snapshots) + 1),
            ).fetchall()
            if {str(row["session_id"]) for row in owned} != snapshots.keys():
                raise TranscriptExportChangedError("Export archive changed")
            for session_id, (revision, messages) in snapshots.items():
                try:
                    self._check_transcript_read(conn, session_id, principal_id, revision)
                except (PermissionError, ValueError) as exc:
                    raise TranscriptExportChangedError("Export archive changed") from exc
                for table in ("chat_messages", "workspace_messages"):
                    expected = [
                        message["message_id"]
                        for message in messages
                        if self._message_table_for_lane(message.get("lane")) == table
                    ]
                    rows = conn.execute(
                        f"SELECT message_id FROM {table} WHERE session_id=? LIMIT ?",
                        (session_id, len(expected) + 1),
                    ).fetchall()
                    if len(rows) != len(expected) or {
                        str(row["message_id"]) for row in rows
                    } != set(expected):
                        raise TranscriptExportIncompleteError("Export archive incomplete")

    def _assert_not_erased(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        principal_id: str | None,
        message_ids: Collection[str],
    ) -> None:
        for message_id in message_ids:
            if (
                conn.execute(
                    "SELECT 1 FROM ui_storage_meta WHERE key=?",
                    (_erased_message_key(session_id, principal_id, message_id),),
                ).fetchone()
                is not None
            ):
                raise TranscriptMessageErasedError("Transcript message erased")

    def assert_replay_not_erased(
        self,
        session_id: str,
        principal_id: str,
        message_ids: Collection[str],
        *,
        expected_transcript_revision: str | None,
    ) -> None:
        """Check only hashed IDs; do not load or retain any erased content."""
        with self._connect() as conn:
            conn.execute("BEGIN")
            self._check_transcript_read(
                conn, session_id, principal_id, expected_transcript_revision
            )
            self._assert_not_erased(conn, session_id, principal_id, message_ids)

    def resolve_surviving_dialogue(
        self,
        references: DialogueReferences,
        *,
        principal_id: str,
        session_id: str,
        expected_current_transcript_cas: str,
    ) -> SurvivorDialogueProof:
        """One coherent, bounded SQL read of exact current owned originals.

        Nothing is selected by similarity, and no archived or hot snapshot
        fallback exists. The caller must separately bind any use of this
        proof to its own fresh authorization; this is not a dispatch grant.
        """
        reference_digest = checked_reference_digest(
            references,
            principal_id=principal_id,
            session_id=session_id,
            expected_current_transcript_cas=expected_current_transcript_cas,
        )
        try:
            return self._read_surviving_dialogue(
                references,
                principal_id=principal_id,
                session_id=session_id,
                expected_current_transcript_cas=expected_current_transcript_cas,
                reference_digest=reference_digest,
            )
        except (sqlite3.Error, UnicodeError):
            # Corrupt/unavailable storage is never a partial recovery, and a
            # driver diagnostic must not expose malformed raw message bytes.
            raise SurvivorReferenceError("unavailable") from None

    def _read_surviving_dialogue(
        self,
        references: DialogueReferences,
        *,
        principal_id: str,
        session_id: str,
        expected_current_transcript_cas: str,
        reference_digest: str,
    ) -> SurvivorDialogueProof:
        ids = tuple(ref.message_id for ref in references.inputs)
        placeholders = ", ".join("?" for _ in ids)
        with self._connect() as conn:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT s.lineage_id, m.value FROM ui_sessions s "
                "LEFT JOIN ui_storage_meta m ON m.key=? "
                "WHERE s.session_id=? AND s.principal_id=?",
                (_transcript_revision_key(session_id, principal_id), session_id, principal_id),
            ).fetchone()
            if row is None:
                raise SurvivorReferenceError("unavailable")
            try:
                current_lineage = _checked_lineage_id(row["lineage_id"])
            except ValueError as exc:
                raise SurvivorReferenceError("malformed") from exc
            if current_lineage != references.session_lineage_id:
                raise SurvivorReferenceError("replaced")
            if row["value"] != expected_current_transcript_cas:
                raise SurvivorReferenceError("stale")
            try:
                # The strict metadata contract includes every assistant parent.
                # Explicitly check all selected IDs and all parent IDs.
                self._assert_not_erased(
                    conn,
                    session_id,
                    principal_id,
                    {
                        identity
                        for ref in references.inputs
                        for identity in (ref.message_id, ref.parent_user_message_id)
                        if identity is not None
                    },
                )
            except TranscriptMessageErasedError as exc:
                raise SurvivorReferenceError("erased") from exc
            lanes: dict[str, str] = {}
            total_bytes = 0
            tables = (("chat_messages", "chat"), ("workspace_messages", "workspace"))
            for table, lane in tables:
                # Bound raw bytes before loading any content or attachment blobs.
                for size in conn.execute(
                    f"SELECT message_id, {_TRANSCRIPT_ROW_BYTES} AS row_bytes, "
                    f"attachments_json='[]' AS empty_attachments FROM {table} "
                    f"WHERE session_id=? AND message_id IN ({placeholders})",
                    (session_id, *ids),
                ):
                    message_id = size["message_id"]
                    if message_id in lanes:
                        raise SurvivorReferenceError("replaced")
                    lanes[message_id] = lane
                    if size["empty_attachments"] != 1:
                        raise SurvivorReferenceError("unsupported")
                    total_bytes += size["row_bytes"]
                    if total_bytes > MAX_SURVIVOR_FRAME_BYTES:
                        raise SurvivorReferenceError("overlong")
            if set(lanes) != set(ids):
                raise SurvivorReferenceError("missing")
            if any(lanes[ref.message_id] != ref.lane for ref in references.inputs):
                raise SurvivorReferenceError("replaced")
            rows: dict[str, dict[str, object]] = {}
            for table, lane in tables:
                lane_ids = tuple(ref.message_id for ref in references.inputs if ref.lane == lane)
                if not lane_ids:
                    continue
                lane_placeholders = ", ".join("?" for _ in lane_ids)
                for original in conn.execute(
                    f"SELECT message_id,role,content,created_at,trace_id,"
                    f"parent_user_message_id,attachments_json,seq FROM {table} "
                    f"WHERE session_id=? AND message_id IN ({lane_placeholders})",
                    (session_id, *lane_ids),
                ):
                    if original["message_id"] in rows:
                        raise SurvivorReferenceError("replaced")
                    rows[original["message_id"]] = dict(original)
            if set(rows) != set(ids):
                raise SurvivorReferenceError("missing")
            items = [
                survivor_frame_item(ref, rows[ref.message_id], lane=lanes[ref.message_id])
                for ref in references.inputs
            ]
            return frame_surviving_dialogue(
                references,
                items,
                expected_current_transcript_cas=expected_current_transcript_cas,
                references_digest=reference_digest,
            )

    def _auto_pointer_in_tx(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        principal_id: str,
        expected_lineage: str,
    ) -> AutoCurrentRunPointer | None:
        owner = conn.execute(
            "SELECT lineage_id FROM ui_sessions WHERE session_id=? AND principal_id=?",
            (session_id, principal_id),
        ).fetchone()
        if owner is None or _checked_lineage_id(owner[0]) != _checked_lineage_id(expected_lineage):
            raise TranscriptRevisionConflictError("Auto current task unavailable")
        row = conn.execute(
            "SELECT value FROM ui_storage_meta WHERE key=?",
            (_auto_current_key(session_id, principal_id),),
        ).fetchone()
        if row is None:
            return None
        pointer = AutoCurrentRunPointer.decode(row[0])
        if pointer.lineage != expected_lineage:
            raise TranscriptRevisionConflictError("Auto current task unavailable")
        return pointer

    def read_auto_current_pointer(
        self,
        session_id: str,
        principal_id: str,
        *,
        expected_lineage: str,
        expected_transcript_revision: str | None,
    ) -> AutoCurrentRunPointer | None:
        with self._connect() as conn:
            conn.execute("BEGIN")
            self._check_transcript_read(
                conn, session_id, principal_id, expected_transcript_revision
            )
            return self._auto_pointer_in_tx(conn, session_id, principal_id, expected_lineage)

    def write_auto_current_pointer(
        self,
        session_id: str,
        principal_id: str,
        pointer: AutoCurrentRunPointer,
        *,
        expected_revision: str | None,
        expected_transcript_revision: str | None,
    ) -> None:
        # A generation-bound caller has already checked the exact original.
        # Require the same owned lineage and unchanged transcript in this write.
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_transcript_read(
                conn, session_id, principal_id, expected_transcript_revision
            )
            current = self._auto_pointer_in_tx(conn, session_id, principal_id, pointer.lineage)
            if (current.revision if current is not None else None) != expected_revision:
                raise TranscriptRevisionConflictError("Auto current task unavailable")
            self._assert_not_erased(conn, session_id, principal_id, {pointer.message_id})
            if (
                conn.execute(
                    "SELECT 1 FROM chat_messages WHERE session_id=? AND message_id=? "
                    "AND role='user'",
                    (session_id, pointer.message_id),
                ).fetchone()
                is None
            ):
                raise TranscriptRevisionConflictError("Auto current task unavailable")
            conn.execute(
                "INSERT INTO ui_storage_meta(key,value) VALUES (?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (_auto_current_key(session_id, principal_id), pointer.encode()),
            )

    def clear_auto_current_pointer(
        self,
        session_id: str,
        principal_id: str,
        *,
        expected_lineage: str,
        run_id: str,
        attempt_id: str,
        stream_id: str,
    ) -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._auto_pointer_in_tx(conn, session_id, principal_id, expected_lineage)
            if current is None or (current.run_id, current.attempt_id, current.stream_id) != (
                run_id,
                attempt_id,
                stream_id,
            ):
                return False
            return (
                conn.execute(
                    "DELETE FROM ui_storage_meta WHERE key=? AND value=?",
                    (_auto_current_key(session_id, principal_id), current.encode()),
                ).rowcount
                == 1
            )

    def find_original_message(
        self,
        session_id: str,
        principal_id: str,
        message_id: str,
        *,
        expected_transcript_revision: str | None,
        expected_lineage: str | None = None,
    ) -> dict[str, JSONValue] | None:
        with self._connect() as conn:
            conn.execute("BEGIN")
            self._check_transcript_read(
                conn, session_id, principal_id, expected_transcript_revision
            )
            if expected_lineage is not None:
                # Trusted Auto continuation reads exact current ownership,
                # lineage, CAS and erasure in this same SQLite snapshot.
                lineage = conn.execute(
                    "SELECT lineage_id FROM ui_sessions WHERE session_id=? AND principal_id=?",
                    (session_id, principal_id),
                ).fetchone()
                if lineage is None or _checked_lineage_id(lineage[0]) != _checked_lineage_id(
                    expected_lineage
                ):
                    raise TranscriptRevisionConflictError("Session source unavailable")
                self._assert_not_erased(conn, session_id, principal_id, {message_id})
            found = []
            for table, lane in (("chat_messages", "chat"), ("workspace_messages", "workspace")):
                size = conn.execute(
                    f"SELECT {_TRANSCRIPT_ROW_BYTES} AS row_bytes FROM {table} "
                    "WHERE session_id=? AND message_id=?",
                    (session_id, message_id),
                ).fetchone()
                if size is None:
                    continue
                if size["row_bytes"] > MAX_ORIGINAL_HISTORY_PAGE_BYTES:
                    raise ValueError("Original history row exceeds page byte limit")
                row = conn.execute(
                    f"SELECT *, '{lane}' AS lane FROM {table} WHERE session_id=? AND message_id=?",
                    (session_id, message_id),
                ).fetchone()
                if row is not None:
                    found.append(self._decode_message_row(row))
            if len(found) > 1:
                raise ValueError("Transcript message conflict")
            return found[0] if found else None

    def get_original_history_page(
        self,
        session_id: str,
        principal_id: str,
        *,
        lane: MessageLane,
        after_seq: int = 0,
        limit: int = MAX_ORIGINAL_HISTORY_PAGE,
        expected_transcript_revision: str | None,
    ) -> OriginalHistoryPage:
        if lane not in ("chat", "workspace"):
            raise ValueError("Invalid history lane")
        if type(after_seq) is not int or not 0 <= after_seq <= 2**63 - 1:
            raise ValueError("Invalid history cursor")
        if type(limit) is not int or not 1 <= limit <= MAX_ORIGINAL_HISTORY_PAGE:
            raise ValueError("Invalid history page limit")
        table = self._message_table_for_lane(lane)
        with self._connect() as conn:
            conn.execute("BEGIN")
            self._check_transcript_read(
                conn, session_id, principal_id, expected_transcript_revision
            )
            sizes = conn.execute(
                f"SELECT seq, {_TRANSCRIPT_ROW_BYTES} AS row_bytes FROM {table} "
                "WHERE session_id=? AND seq>? ORDER BY seq ASC LIMIT ?",
                (session_id, after_seq, limit + 1),
            ).fetchall()
            if any(
                later["seq"] <= earlier["seq"]
                for earlier, later in zip(sizes, sizes[1:], strict=False)
            ):
                raise OriginalHistorySequenceError("Invalid history sequence")
            count, total = 0, 0
            for row in sizes[:limit]:
                if total + row["row_bytes"] > MAX_ORIGINAL_HISTORY_PAGE_BYTES:
                    if count == 0:
                        raise OriginalHistoryPageTooLargeError(
                            "Original history row exceeds page byte limit"
                        )
                    break
                total += row["row_bytes"]
                count += 1
            if not count:
                return OriginalHistoryPage((), expected_transcript_revision, None)
            last_seq = int(sizes[count - 1]["seq"])
            rows = conn.execute(
                f"SELECT *, '{lane}' AS lane FROM {table} WHERE session_id=? AND seq>? AND seq<=? "
                "ORDER BY seq ASC LIMIT ?",
                (session_id, after_seq, last_seq, count),
            ).fetchall()
            messages = tuple(self._decode_message_row(row) for row in rows)
            return OriginalHistoryPage(
                messages, expected_transcript_revision, last_seq if count < len(sizes) else None
            )

    def save_session_hot_delta(
        self,
        session: PersistedSession,
        delta: TranscriptDelta,
        *,
        expected_security_revision: str,
        expected_transcript_revision: str | None,
    ) -> str:
        """Persist metadata and explicit transcript changes in one checked transaction.

        This store-level API is not the UIHub save path. The caller must bind
        the operation to the owned session and the observed transcript token.
        An immutable duplicate is a no-op; stale or conflicting writes fail.
        """
        self._validate_hot_delta(session, delta, expected_security_revision)
        return self._save_session(
            session,
            expected_security_revision=expected_security_revision,
            transcript_delta=delta,
            expected_transcript_revision=expected_transcript_revision,
        ).revision

    @staticmethod
    def _validate_hot_delta(
        session: PersistedSession, delta: TranscriptDelta, expected_security_revision: str
    ) -> None:
        if not session.principal_id:
            raise PermissionError("Session unavailable")
        if not isinstance(delta, TranscriptDelta):
            raise TypeError("TranscriptDelta required")
        if not isinstance(expected_security_revision, str) or not expected_security_revision:
            raise ValueError("Session security revision conflict")

    def erase_with_hot_refill(
        self,
        session: PersistedSession,
        delta: TranscriptDelta,
        *,
        expected_security_revision: str,
        expected_transcript_revision: str | None,
        hot_limit: int,
    ) -> TranscriptCommit:
        """Return the committed post-erase projection from the same write transaction."""
        self._validate_hot_delta(session, delta, expected_security_revision)
        if (
            type(hot_limit) is not int
            or hot_limit <= 0
            or not delta.erased_message_ids
            or delta.accepted_messages
            or delta.replacement_ids
        ):
            raise ValueError("Invalid erase refill")
        return self._save_session(
            session,
            expected_security_revision=expected_security_revision,
            transcript_delta=delta,
            expected_transcript_revision=expected_transcript_revision,
            refill_hot_limit=hot_limit,
        )

    def _save_session(
        self,
        session: PersistedSession,
        *,
        expected_security_revision: str | None = None,
        restore_owner_principal_id: str | None = None,
        transcript_delta: TranscriptDelta | None = None,
        expected_transcript_revision: object = _NO_TRANSCRIPT_CAS,
        refill_hot_limit: int | None = None,
    ) -> TranscriptCommit:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute(
                "SELECT principal_id, security_revision, policy_profile, tools_state_json, "
                "connected_pin_json, lineage_id "
                "FROM ui_sessions WHERE session_id = ?",
                (session.session_id,),
            ).fetchone()
            if transcript_delta is not None and (
                current is None
                or (
                    current["principal_id"] != session.principal_id
                    and restore_owner_principal_id is None
                )
            ):
                raise PermissionError("Session unavailable")
            _check_security_revision(
                session,
                (
                    current["principal_id"],
                    current["security_revision"],
                    current["policy_profile"],
                    self._decode_tools_state(current["tools_state_json"]),
                )
                if current is not None
                else None,
                expected_security_revision,
                restore_owner_principal_id,
            )
            if (
                transcript_delta is not None
                or expected_transcript_revision is not _NO_TRANSCRIPT_CAS
            ):
                if current is None:
                    raise ValueError("Session transcript revision conflict")
                row = conn.execute(
                    "SELECT value FROM ui_storage_meta WHERE key = ?",
                    (_transcript_revision_key(session.session_id, current["principal_id"]),),
                ).fetchone()
                current_token = str(row["value"]) if row is not None else None
                if current_token != expected_transcript_revision:
                    raise ValueError("Session transcript revision conflict")
            if (
                current is not None
                and ProjectPin.decode(current["connected_pin_json"]) != session.connected_pin
            ):
                raise ValueError("Connected project binding is immutable")
            current_lineage = (
                _checked_lineage_id(current["lineage_id"]) if current is not None else None
            )
            if transcript_delta is not None:
                # A delta and authorized restore normalization preserve the identity.
                # Existing transcript CAS remains mandatory; a stale internal lineage
                # cannot be combined with a fresh revision to overwrite a successor.
                if current_lineage is None or (
                    session.lineage_id is not None and session.lineage_id != current_lineage
                ):
                    raise ValueError("Session lineage conflict")
                lineage_id = current_lineage
            else:
                # Authoritative creation/replacement always mints identity here,
                # never using a caller/import-supplied lineage, even on identical text.
                lineage_id = _new_lineage_id()
                if current is not None:
                    conn.execute(
                        "DELETE FROM ui_storage_meta WHERE key=?",
                        (_auto_current_key(session.session_id, current["principal_id"]),),
                    )
            if current is not None and current["principal_id"] != session.principal_id:
                # The ownership and transcript CAS checks have succeeded.
                # Carry erasures forward before validating/applying any delta
                # under the new scope, in the same rollback-safe transaction.
                self._move_transcript_scope(
                    conn, session.session_id, current["principal_id"], session.principal_id
                )
            conn.execute(
                """
                INSERT INTO ui_sessions (
                    session_id,
                    principal_id,
                    created_at,
                    updated_at,
                    status,
                    decision_json,
                    model_provider,
                    model_id,
                    title_override,
                    folder_id,
                    output_text,
                    output_updated_at,
                    files_json,
                    artifacts_json,
                    workspace_root,
                    policy_profile,
                    yolo_armed,
                    yolo_armed_at,
                    tools_state_json,
                    security_revision,
                    mode,
                    active_plan_json,
                    active_task_json,
                    auto_state_json,
                    run_stop_json,
                    plan_cancel_json,
                    artifact_tombstones_json,
                    route_options_json,
                    connected_pin_json,
                    lineage_id
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(session_id)
                DO UPDATE SET
                    principal_id=excluded.principal_id,
                    created_at=excluded.created_at,
                    updated_at=excluded.updated_at,
                    status=excluded.status,
                    decision_json=excluded.decision_json,
                    model_provider=excluded.model_provider,
                    model_id=excluded.model_id,
                    title_override=excluded.title_override,
                    folder_id=excluded.folder_id,
                    output_text=excluded.output_text,
                    output_updated_at=excluded.output_updated_at,
                    files_json=excluded.files_json,
                    artifacts_json=excluded.artifacts_json,
                    workspace_root=excluded.workspace_root,
                    policy_profile=excluded.policy_profile,
                    yolo_armed=excluded.yolo_armed,
                    yolo_armed_at=excluded.yolo_armed_at,
                    tools_state_json=excluded.tools_state_json,
                    security_revision=excluded.security_revision,
                    mode=excluded.mode,
                    active_plan_json=excluded.active_plan_json,
                    active_task_json=excluded.active_task_json,
                    auto_state_json=excluded.auto_state_json,
                    run_stop_json=excluded.run_stop_json,
                    plan_cancel_json=excluded.plan_cancel_json,
                    artifact_tombstones_json=excluded.artifact_tombstones_json,
                    route_options_json=excluded.route_options_json,
                    lineage_id=excluded.lineage_id
                """,
                (
                    session.session_id,
                    session.principal_id,
                    session.created_at,
                    session.updated_at,
                    session.status,
                    self._encode_decision(session.decision),
                    session.model_provider,
                    session.model_id,
                    session.title_override,
                    session.folder_id,
                    session.output_text,
                    session.output_updated_at,
                    self._encode_files(session.files),
                    self._encode_artifacts(session.artifacts),
                    session.workspace_root,
                    session.policy_profile,
                    1 if session.yolo_armed else 0,
                    session.yolo_armed_at,
                    self._encode_tools_state(session.tools_state),
                    session.security_revision,
                    self._normalize_mode(session.mode),
                    self._encode_json_object(session.active_plan),
                    self._encode_json_object(session.active_task),
                    self._encode_json_object(session.auto_state),
                    self._encode_json_object(session.run_stop),
                    self._encode_json_object(session.plan_cancel),
                    self._encode_artifacts(session.artifact_tombstones),
                    self._encode_route_options(session.route_options),
                    session.connected_pin.encode() if session.connected_pin else None,
                    lineage_id,
                ),
            )
            # MEM-01: delta writes. Only removed messages are deleted, only
            # changed messages are updated (keeping their DB seq), only new
            # messages are inserted (taking the next seq from the counter).
            # The whole history is no longer rewritten on every save.
            # Exception: when the incoming order of stored messages
            # disagrees with their stored seq order (a merge-import of a
            # fuller history), the history is renumbered in incoming order
            # — see _persist_messages_delta.
            if transcript_delta is None:
                prepared_messages = [
                    self._message_for_write(message) for message in session.messages
                ]
                self._persist_messages_delta(conn, session.session_id, prepared_messages)
                # An intentional full snapshot may explicitly restore an erased
                # ID. Clear only these restored identities, not other erasures.
                conn.executemany(
                    "DELETE FROM ui_storage_meta WHERE key=?",
                    [
                        (
                            _erased_message_key(
                                session.session_id, session.principal_id, str(message["message_id"])
                            ),
                        )
                        for message in prepared_messages
                    ],
                )
            else:
                self._persist_hot_transcript_delta(
                    conn, session.session_id, session.principal_id, transcript_delta
                )
            if current is not None and (
                transcript_delta is None or current["principal_id"] != session.principal_id
            ):
                self._clear_primary_session_if_target(
                    conn, current["principal_id"], session.session_id
                )
            if current is None or current["principal_id"] != session.principal_id:
                # Explicit import or ownership normalization must never turn
                # a dangling/foreign pointer into a designation of a new identity.
                self._clear_primary_session_if_target(
                    conn, session.principal_id, session.session_id
                )
            token = self._rotate_transcript_revision(conn, session.session_id, session.principal_id)
            hot_messages = (
                self._load_refill_hot_messages(conn, session.session_id, refill_hot_limit)
                if refill_hot_limit is not None
                else ()
            )
            conn.commit()
            return TranscriptCommit(token, hot_messages, lineage_id)

    def _move_transcript_scope(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        source_principal_id: str | None,
        target_principal_id: str | None,
    ) -> None:
        """Transfer only hashed erasure identities during authorized owner normalization."""
        if source_principal_id == target_principal_id:
            return
        old_prefix = _erased_message_prefix(session_id, source_principal_id)
        new_prefix = _erased_message_prefix(session_id, target_principal_id)
        # The suffix is already a message-id hash, not the original content.
        # Keep any existing target marker; absence cannot erase a tombstone.
        conn.execute(
            "INSERT INTO ui_storage_meta (key, value) "
            "SELECT ? || substr(key, ?), value FROM ui_storage_meta "
            "WHERE key >= ? AND key < ? ON CONFLICT(key) DO NOTHING",
            (new_prefix, len(old_prefix) + 1, old_prefix, old_prefix[:-1] + ";"),
        )
        self._delete_transcript_revision(conn, session_id, source_principal_id)
        conn.execute(
            "DELETE FROM ui_storage_meta WHERE key=?",
            (_auto_current_key(session_id, target_principal_id),),
        )

    def _delete_transcript_revision(
        self, conn: sqlite3.Connection, session_id: str, principal_id: str | None
    ) -> None:
        conn.execute(
            "DELETE FROM ui_storage_meta WHERE key=?",
            (_auto_current_key(session_id, principal_id),),
        )
        conn.execute(
            "DELETE FROM ui_storage_meta WHERE key = ?",
            (_transcript_revision_key(session_id, principal_id),),
        )
        prefix = _erased_message_prefix(session_id, principal_id)
        conn.execute(
            "DELETE FROM ui_storage_meta WHERE key >= ? AND key < ?",
            (prefix, prefix[:-1] + ";"),
        )

    def _rotate_transcript_revision(
        self, conn: sqlite3.Connection, session_id: str, principal_id: str | None
    ) -> str:
        # INTEGER affinity would coerce numeric-only UUID hex to a number.
        # A nonnumeric prefix preserves the opaque token byte-for-byte.
        token = f"rev:{uuid.uuid4().hex}"
        conn.execute(
            "INSERT INTO ui_storage_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (_transcript_revision_key(session_id, principal_id), token),
        )
        return token

    def _persist_hot_transcript_delta(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        principal_id: str | None,
        delta: TranscriptDelta,
    ) -> None:
        prepared = [self._message_for_write(message) for message in delta.accepted_messages]
        inserted_ids = [str(message["message_id"]) for message in prepared]
        erased_ids: set[str] = set()
        for message_id in delta.erased_message_ids:
            if not isinstance(message_id, str) or not message_id.strip():
                raise ValueError("message_id required")
            erased_ids.add(message_id.strip())
        if len(set(inserted_ids)) != len(inserted_ids) or erased_ids.intersection(inserted_ids):
            raise ValueError("Transcript message conflict")
        tables = ("chat_messages", "workspace_messages")
        replacement_seqs: dict[str, tuple[str, int]] = {}
        replacement_old_ids: set[str] = set()
        for old_id, new_id in delta.replacement_ids:
            if (
                old_id not in erased_ids
                or new_id not in inserted_ids
                or old_id in replacement_old_ids
                or new_id in replacement_seqs
            ):
                raise ValueError("Transcript message conflict")
            replacement_old_ids.add(old_id)
            for table in tables:
                row = conn.execute(
                    f"SELECT seq FROM {table} WHERE session_id=? AND message_id=?",
                    (session_id, old_id),
                ).fetchone()
                if row is not None:
                    if new_id in replacement_seqs:
                        raise ValueError("Transcript message conflict")
                    replacement_seqs[new_id] = (table, int(row["seq"]))
            if new_id not in replacement_seqs:
                raise ValueError("Transcript message conflict")
        # No late accepted identity or child of an erased parent can be
        # re-admitted, including after process restart. The write-side check
        # is in the same transaction as the existing owner/revision CAS.
        self._assert_not_erased(
            conn,
            session_id,
            principal_id,
            {
                value
                for message in prepared
                for field in ("message_id", "parent_user_message_id")
                if isinstance(value := message[field], str) and value
            },
        )
        for message_id in erased_ids:
            # Older full snapshots could contain the same ID in both lanes.
            # An ambiguous identity must not erase a second unrelated row.
            matches = [
                table
                for table in tables
                if conn.execute(
                    f"SELECT 1 FROM {table} WHERE session_id=? AND message_id=?",
                    (session_id, message_id),
                ).fetchone()
                is not None
            ]
            if len(matches) > 1:
                raise ValueError("Transcript message conflict")
            for table in matches:
                conn.execute(
                    f"DELETE FROM {table} WHERE session_id = ? AND message_id = ?",
                    (session_id, message_id),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO ui_storage_meta (key, value) VALUES (?, ?)",
                    (_erased_message_key(session_id, principal_id, message_id), "1"),
                )
        next_seq: int | None = None
        for message in prepared:
            message_id = str(message["message_id"])
            target_table = self._message_table_for_lane(message["lane"])
            fields = (
                "role",
                "content",
                "created_at",
                "trace_id",
                "parent_user_message_id",
                "attachments_json",
            )
            fingerprint = tuple(message[field] for field in fields)
            existing = False
            for table in tables:
                row = conn.execute(
                    f"SELECT session_id, {', '.join(fields)} FROM {table} WHERE message_id = ?",
                    (message_id,),
                ).fetchone()
                if row is None:
                    continue
                if (
                    existing
                    or row["session_id"] != session_id
                    or table != target_table
                    or tuple(row[field] for field in fields) != fingerprint
                ):
                    raise ValueError("Transcript message conflict")
                existing = True
            replacement = replacement_seqs.get(message_id)
            if replacement is not None:
                if existing or replacement[0] != target_table:
                    raise ValueError("Transcript message conflict")
                seq = replacement[1]
            else:
                if existing:
                    continue
                if next_seq is None:
                    next_seq = self._next_message_seq(conn)
                seq = next_seq
                next_seq += 1
            conn.execute(
                f"INSERT INTO {target_table} (message_id, session_id, role, content, "
                "created_at, trace_id, parent_user_message_id, attachments_json, seq) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (message_id, session_id, *fingerprint, seq),
            )
        if next_seq is not None:
            conn.execute(
                "INSERT INTO ui_storage_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (_MESSAGE_SEQ_KEY, next_seq - 1),
            )

    def _persist_messages_delta(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        prepared_messages: list[dict[str, str | None]],
    ) -> None:
        existing_by_table: dict[str, dict[str, tuple[int, tuple[str | None, ...]]]] = {}
        for table_name in ("chat_messages", "workspace_messages"):
            existing_by_table[table_name] = {
                str(row["message_id"]): (
                    int(row["seq"]),
                    (
                        str(row["role"]),
                        str(row["content"]),
                        str(row["created_at"]),
                        _optional_str(row["trace_id"]),
                        _optional_str(row["parent_user_message_id"]),
                        str(row["attachments_json"]),
                    ),
                )
                for row in conn.execute(
                    "SELECT message_id, seq, role, content, created_at, trace_id, "
                    "parent_user_message_id, attachments_json "
                    f"FROM {table_name} WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
            }
        # A merge-import can place new messages before already-stored ones
        # ([m1, m2] over stored [m2]). The delta save keeps stored seq
        # values and gives new messages the next counter values, which
        # would persist the old order and contradict the in-memory history
        # after a restart. Simulate the delta assignment: if the assigned
        # seq values are not strictly increasing in incoming order,
        # renumber the whole history with fresh seq values in incoming
        # order instead. A message counts as stored only in its own lane:
        # a lane change is a fresh insert in the new lane.
        probe_seq: int | None = None
        assigned_seqs: list[int] = []
        for prepared in prepared_messages:
            probe_id = str(prepared["message_id"])
            # Only a row in the message's own lane counts as stored. A
            # message that moved lanes is a fresh insert in its new lane
            # (the old row is deleted), so it takes a fresh counter value
            # — the merged cross-lane map hid that and missed the reorder
            # when the moved message preceded a stored one.
            probe_table = self._message_table_for_lane(prepared["lane"])
            stored = existing_by_table[probe_table].get(probe_id)
            if stored is not None:
                assigned_seqs.append(stored[0])
            else:
                if probe_seq is None:
                    probe_seq = self._next_message_seq(conn)
                assigned_seqs.append(probe_seq)
                probe_seq += 1
        reorder = any(
            later <= earlier
            for earlier, later in zip(assigned_seqs, assigned_seqs[1:], strict=False)
        )
        kept_ids: dict[str, set[str]] = {"chat_messages": set(), "workspace_messages": set()}
        next_seq: int | None = None
        for prepared in prepared_messages:
            table_name = self._message_table_for_lane(prepared["lane"])
            fingerprint = (
                prepared["role"],
                prepared["content"],
                prepared["created_at"],
                prepared["trace_id"],
                prepared["parent_user_message_id"],
                prepared["attachments_json"],
            )
            message_id = str(prepared["message_id"])
            kept_ids[table_name].add(message_id)
            stored = existing_by_table[table_name].get(message_id)
            if reorder:
                if next_seq is None:
                    next_seq = self._next_message_seq(conn)
                seq = next_seq
                next_seq += 1
                if stored is not None:
                    conn.execute(
                        f"UPDATE {table_name} SET role = ?, content = ?, created_at = ?, "
                        "trace_id = ?, parent_user_message_id = ?, attachments_json = ?, "
                        "seq = ? WHERE message_id = ?",
                        (*fingerprint, seq, message_id),
                    )
                else:
                    conn.execute(
                        f"INSERT INTO {table_name} (message_id, session_id, role, content, "
                        "created_at, trace_id, parent_user_message_id, attachments_json, seq) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (message_id, session_id, *fingerprint, seq),
                    )
                continue
            if stored is not None:
                stored_seq, stored_fingerprint = stored
                if stored_fingerprint == fingerprint:
                    continue
                # Content changed: update in place, the DB seq is kept.
                conn.execute(
                    f"UPDATE {table_name} SET role = ?, content = ?, created_at = ?, "
                    "trace_id = ?, parent_user_message_id = ?, attachments_json = ? "
                    "WHERE message_id = ?",
                    (*fingerprint, message_id),
                )
                continue
            if next_seq is None:
                next_seq = self._next_message_seq(conn)
            conn.execute(
                f"INSERT INTO {table_name} (message_id, session_id, role, content, "
                "created_at, trace_id, parent_user_message_id, attachments_json, seq) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (message_id, session_id, *fingerprint, next_seq),
            )
            next_seq += 1
        if next_seq is not None:
            conn.execute(
                "INSERT INTO ui_storage_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (_MESSAGE_SEQ_KEY, next_seq - 1),
            )
        for table_name in ("chat_messages", "workspace_messages"):
            kept = kept_ids[table_name]
            if kept:
                placeholders = ", ".join("?" for _ in kept)
                conn.execute(
                    f"DELETE FROM {table_name} WHERE session_id = ? "
                    f"AND message_id NOT IN ({placeholders})",
                    (session_id, *kept),
                )
            else:
                conn.execute(
                    f"DELETE FROM {table_name} WHERE session_id = ?",
                    (session_id,),
                )

    def _next_message_seq(self, conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT value FROM ui_storage_meta WHERE key = ?",
            (_MESSAGE_SEQ_KEY,),
        ).fetchone()
        current = int(row["value"]) if row is not None and row["value"] is not None else 0
        return current + 1

    def _delete_sessions_in_tx(self, conn: sqlite3.Connection, session_ids: Sequence[str]) -> None:
        if not session_ids:
            return
        placeholders = ", ".join("?" for _ in session_ids)
        affected = conn.execute(
            "SELECT session_id, principal_id FROM ui_sessions "
            f"WHERE session_id IN ({placeholders})",
            tuple(session_ids),
        ).fetchall()
        for row in affected:
            self._clear_primary_session_if_target(conn, row["principal_id"], row["session_id"])
            self._delete_transcript_revision(conn, row["session_id"], row["principal_id"])
        for table in ("chat_messages", "workspace_messages", "ui_sessions"):
            conn.execute(
                f"DELETE FROM {table} WHERE session_id IN ({placeholders})",
                tuple(session_ids),
            )

    def delete_sessions(self, session_ids: Sequence[str]) -> None:
        if not session_ids:
            return
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._delete_sessions_in_tx(conn, session_ids)
            conn.commit()

    def prune_sessions(self, candidates: dict[str, tuple[str, str | None]]) -> list[str]:
        """Automatic retention cannot erase a newly designated or replaced session."""
        removed = []
        primary_by_principal: dict[str, PrimarySessionState | None] = {}
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for session_id, (principal_id, revision) in candidates.items():
                if principal_id not in primary_by_principal:
                    try:
                        pointer = self._read_primary_session(conn, principal_id)
                        self._check_primary_scope(conn, principal_id, pointer)
                    except PrimarySessionUnavailableError:
                        primary_by_principal[principal_id] = None
                    else:
                        primary_by_principal[principal_id] = pointer
                current_primary = primary_by_principal[principal_id]
                if current_primary is None or current_primary.session_id == session_id:
                    continue
                target = conn.execute(
                    "SELECT connected_pin_json FROM ui_sessions "
                    "WHERE session_id=? AND principal_id=?",
                    (session_id, principal_id),
                ).fetchone()
                if target is None or target["connected_pin_json"] is not None:
                    continue
                try:
                    self._check_transcript_read(conn, session_id, principal_id, revision)
                except (PermissionError, TranscriptRevisionConflictError):
                    continue
                removed.append(session_id)
            self._delete_sessions_in_tx(conn, removed)
            conn.commit()
        return removed

    def load_folders(self) -> list[PersistedFolder]:
        folders: list[PersistedFolder] = []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT folder_id, name, created_at, updated_at, principal_id
                FROM ui_folders
                """,
            ).fetchall()
            for row in rows:
                folder_id = str(row["folder_id"])
                folders.append(
                    PersistedFolder(
                        folder_id=folder_id,
                        name=str(row["name"]),
                        created_at=str(row["created_at"]),
                        updated_at=str(row["updated_at"]),
                        principal_id=_optional_str(row["principal_id"]),
                    ),
                )
        return folders

    def save_folder(self, folder: PersistedFolder) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ui_folders (
                    folder_id, name, created_at, updated_at, principal_id
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(folder_id)
                DO UPDATE SET
                    name=excluded.name,
                    created_at=excluded.created_at,
                    updated_at=excluded.updated_at,
                    principal_id=excluded.principal_id
                """,
                (
                    folder.folder_id,
                    folder.name,
                    folder.created_at,
                    folder.updated_at,
                    folder.principal_id,
                ),
            )
            conn.commit()

    def delete_folders(self, folder_ids: Sequence[str]) -> None:
        if not folder_ids:
            return
        placeholders = ", ".join("?" for _ in folder_ids)
        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM ui_folders WHERE folder_id IN ({placeholders})",
                tuple(folder_ids),
            )
            conn.execute(
                f"UPDATE ui_sessions SET folder_id = NULL WHERE folder_id IN ({placeholders})",
                tuple(folder_ids),
            )
            conn.commit()

    def get_plan_quota_lock(self, principal_id: str, provider: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM ui_storage_meta WHERE key = ?",
                (_plan_quota_lock_key(principal_id, provider),),
            ).fetchone()
        if row is None or row["value"] is None:
            return None
        return str(row["value"])

    def set_plan_quota_lock(self, principal_id: str, provider: str, locked_at: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO ui_storage_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (_plan_quota_lock_key(principal_id, provider), locked_at),
            )
            conn.commit()

    def clear_plan_quota_lock(self, principal_id: str, provider: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM ui_storage_meta WHERE key = ?",
                (_plan_quota_lock_key(principal_id, provider),),
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        # Concurrent readers (two worktrees, UI + tests) wait instead of
        # failing immediately on a locked database.
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _initialize_schema(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("BEGIN IMMEDIATE")
                self._migrate_to_current(conn)
                conn.commit()
        except _UnsupportedSchemaError:
            # Only the destructive-reset opt-in discards stored sessions.
            # Every other failure (locked DB, I/O error, programming error)
            # propagates and fails the start instead.
            if not self._allow_destructive_reset:
                raise
            self.reset_to_current_schema()

    def reset_to_current_schema(self) -> None:
        """Drop all UI session data and recreate the current schema.

        Only reachable from _initialize_schema when allow_destructive_reset
        is set. Logs loudly: this destroys stored sessions.
        """
        log_event(
            logger,
            logging.WARNING,
            "ui_session_storage.schema_reset",
            "Resetting UI session storage schema; all stored sessions are discarded",
            component="ui_session_storage",
            state="reset",
            reason_code=f"destructive_reset_v{SCHEMA_VERSION_CURRENT}",
        )
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            # A foreign-key child of a known table (an extra table with
            # REFERENCES ui_sessions(session_id) and no ON DELETE CASCADE)
            # blocks dropping the parent while enforcement is on. The
            # reset discards every row anyway, so enforcement is off for
            # this connection; it must be set before BEGIN IMMEDIATE, as
            # the pragma is a no-op inside a transaction. Fresh
            # connections still enforce foreign keys.
            conn.execute("PRAGMA foreign_keys=OFF")
            conn.execute("BEGIN IMMEDIATE")
            # Drop every user object, not just the known tables: an
            # unsupported schema can carry an extra table (or a view /
            # trigger), and the reset must leave a clean supported schema
            # instead of failing the re-validation that follows.
            objects = conn.execute(
                "SELECT type, name FROM sqlite_master "
                "WHERE type IN ('table', 'view', 'trigger') "
                "AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            drop_order = {"trigger": 0, "view": 1, "table": 2}
            for obj_type, name in sorted(
                objects,
                key=lambda row: drop_order.get(str(row["type"]), 3),
            ):
                quoted = '"' + str(name).replace('"', '""') + '"'
                conn.execute(f"DROP {obj_type} IF EXISTS {quoted}")
            conn.execute("PRAGMA user_version = 0")
            self._migrate_to_current(conn)
            conn.commit()

    def _migrate_to_current(self, conn: sqlite3.Connection) -> None:
        version = self._read_schema_version(conn)
        if version == 0:
            self._adopt_v1(conn)
            version = 1
        if version == 1:
            self._ensure_v1_schema(conn)
            self._validate_v1_schema(conn)
            self._upgrade_to_v2(conn)
            version = 2
        if version == 2:
            self._ensure_v2_schema(conn)
            self._validate_v2_schema(conn)
            self._upgrade_to_v3(conn)
            version = 3
        if version == 3:
            self._ensure_v3_schema(conn)
            self._validate_v3_schema(conn)
            self._upgrade_to_v4(conn)
            version = 4
        if version == 4:
            self._ensure_v4_schema(conn)
            self._validate_v4_schema(conn)
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN connected_pin_json TEXT")
            conn.execute("PRAGMA user_version = 5")
            version = 5
        if version == 5:
            # Missing binding data is not healable: never convert a pinned project to unbound.
            self._ensure_v4_schema(conn)
            self._validate_schema_sets(conn, _V5_TABLE_COLUMNS, "v5")
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN lineage_id TEXT NOT NULL DEFAULT ''")
            conn.executemany(
                "UPDATE ui_sessions SET lineage_id=? WHERE session_id=?",
                (
                    (_new_lineage_id(), row["session_id"])
                    for row in conn.execute("SELECT session_id FROM ui_sessions").fetchall()
                ),
            )
            conn.execute("PRAGMA user_version = 6")
            version = 6
        if version == 6:
            self._ensure_v4_schema(conn)
            self._validate_schema_sets(conn, _V6_TABLE_COLUMNS, "v6")
            return
        raise _UnsupportedSchemaError(f"Unsupported UI session storage schema version: {version}")

    def _read_schema_version(self, conn: sqlite3.Connection) -> int:
        row = conn.execute("PRAGMA user_version").fetchone()
        if row is None or row[0] is None:
            return 0
        return int(row[0])

    def _adopt_v1(self, conn: sqlite3.Connection) -> None:
        """Adopt an unversioned (pre-v1) database as v1, without dropping.

        The legacy ui_messages layout is not adoptable: it fails closed
        (DB-01) unless the destructive-reset opt-in is set.
        """
        if self._requires_legacy_reset(conn):
            raise _UnsupportedSchemaError(
                "Legacy ui_messages table present; no automatic migration. "
                "Set SLAVIK_UI_STORAGE_ALLOW_DESTRUCTIVE_RESET=true to reset."
            )
        self._create_v1_tables(conn)
        self._ensure_v1_schema(conn)
        self._validate_v1_schema(conn)
        conn.execute("PRAGMA user_version = 1")

    def _create_v1_tables(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ui_sessions (
                session_id TEXT PRIMARY KEY,
                principal_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                decision_json TEXT,
                model_provider TEXT,
                model_id TEXT,
                title_override TEXT,
                folder_id TEXT,
                output_text TEXT,
                output_updated_at TEXT,
                files_json TEXT,
                artifacts_json TEXT,
                workspace_root TEXT,
                policy_profile TEXT,
                yolo_armed INTEGER NOT NULL DEFAULT 0,
                yolo_armed_at TEXT,
                tools_state_json TEXT,
                security_revision TEXT,
                mode TEXT NOT NULL DEFAULT 'ask',
                active_plan_json TEXT,
                active_task_json TEXT,
                auto_state_json TEXT,
                run_stop_json TEXT,
                plan_cancel_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ui_folders (
                folder_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                principal_id TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ui_storage_migrations (
                migration_id TEXT PRIMARY KEY
            )
            """
        )

    def _ensure_v1_schema(self, conn: sqlite3.Connection) -> None:
        """Additive normalization to the v1 layout (never drops anything)."""
        self._ensure_columns(conn)
        self._ensure_folder_columns(conn)
        self._ensure_message_columns(conn)
        self._ensure_message_indexes_v1(conn)
        self._backfill_security_revision(conn)

    def _ensure_v2_schema(self, conn: sqlite3.Connection) -> None:
        """Additive healing of a v2 database (dropped column/index/meta)."""
        self._ensure_columns(conn)
        self._ensure_folder_columns(conn)
        self._ensure_message_columns(conn)
        self._backfill_security_revision(conn)
        healed_seq = False
        for table_name in ("chat_messages", "workspace_messages"):
            columns = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                if isinstance(row, sqlite3.Row)
            }
            if "seq" not in columns:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN seq INTEGER NOT NULL DEFAULT 0")
                healed_seq = True
        tables = {
            str(row["name"])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            if isinstance(row, sqlite3.Row) and row["name"] is not None
        }
        meta_missing = "ui_storage_meta" not in tables
        conn.execute(
            "CREATE TABLE IF NOT EXISTS ui_storage_meta ("
            "key TEXT PRIMARY KEY, value INTEGER NOT NULL)"
        )
        if healed_seq or meta_missing or self._has_unsequenced_messages(conn):
            self._backfill_message_seq(conn)
        for table_name in ("chat_messages", "workspace_messages"):
            conn.execute(f"DROP INDEX IF EXISTS idx_{table_name}_session_created")
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table_name}_session_seq "
                f"ON {table_name} (session_id, seq)"
            )

    def _has_unsequenced_messages(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT 1 FROM chat_messages WHERE seq = 0 "
            "UNION ALL SELECT 1 FROM workspace_messages WHERE seq = 0 LIMIT 1"
        ).fetchone()
        return row is not None

    def _upgrade_to_v2(self, conn: sqlite3.Connection) -> None:
        """v1 -> v2: global monotonic message sequence (DB-04/DB-05).

        Idempotent by construction (ADD COLUMN guarded, backfill recomputed
        from scratch) and atomic: the version stamp lands in the same
        transaction, so a crash mid-upgrade rolls everything back and the
        next start retries from v1.
        """
        for table_name in ("chat_messages", "workspace_messages"):
            columns = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                if isinstance(row, sqlite3.Row)
            }
            if "seq" not in columns:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN seq INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS ui_storage_meta ("
            "key TEXT PRIMARY KEY, value INTEGER NOT NULL)"
        )
        self._backfill_message_seq(conn)
        for table_name in ("chat_messages", "workspace_messages"):
            conn.execute(f"DROP INDEX IF EXISTS idx_{table_name}_session_created")
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table_name}_session_seq "
                f"ON {table_name} (session_id, seq)"
            )
        conn.execute("PRAGMA user_version = 2")

    def _ensure_tombstone_column(self, conn: sqlite3.Connection) -> None:
        columns = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(ui_sessions)").fetchall()
            if isinstance(row, sqlite3.Row)
        }
        if "artifact_tombstones_json" not in columns:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN artifact_tombstones_json TEXT")

    def _ensure_v3_schema(self, conn: sqlite3.Connection) -> None:
        """Additive healing of a v3 database (dropped tombstone column)."""
        self._ensure_v2_schema(conn)
        self._ensure_tombstone_column(conn)

    def _upgrade_to_v3(self, conn: sqlite3.Connection) -> None:
        """v2 -> v3: bounded tombstones for retention-evicted artifacts.

        Additive and idempotent like the v2 upgrade; existing rows load
        with no tombstones (their evicted ids were already forgotten),
        and the version stamp lands in the same transaction.
        """
        self._ensure_tombstone_column(conn)
        conn.execute("PRAGMA user_version = 3")

    def _ensure_route_options_column(self, conn: sqlite3.Connection) -> None:
        columns = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(ui_sessions)").fetchall()
            if isinstance(row, sqlite3.Row)
        }
        if "route_options_json" not in columns:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN route_options_json TEXT")

    def _ensure_v4_schema(self, conn: sqlite3.Connection) -> None:
        """Additive healing of a v4 database (dropped options column)."""
        self._ensure_v3_schema(conn)
        self._ensure_route_options_column(conn)

    def _upgrade_to_v4(self, conn: sqlite3.Connection) -> None:
        """v3 -> v4: nullable session route options.

        Additive and idempotent like the v3 upgrade; existing rows
        load with no options (inherit), never an invented default.
        """
        self._ensure_route_options_column(conn)
        conn.execute("PRAGMA user_version = 4")

    def _backfill_message_seq(self, conn: sqlite3.Connection) -> None:
        """Assign one global seq order from (created_at, rowid, lane).

        The order is deterministic: created_at first, rowid breaks ties
        within a lane, lane breaks the remaining cross-lane ties. Re-running
        it recomputes the same assignment, so it is safe to call again after
        a healed (re-added) seq column.
        """
        rows = conn.execute(
            """
            SELECT message_id, lane FROM (
                SELECT message_id, 'chat' AS lane, created_at, rowid
                FROM chat_messages
                UNION ALL
                SELECT message_id, 'workspace' AS lane, created_at, rowid
                FROM workspace_messages
            ) ORDER BY created_at ASC, rowid ASC, lane ASC
            """
        ).fetchall()
        for index, row in enumerate(rows, start=1):
            table_name = "chat_messages" if row["lane"] == "chat" else "workspace_messages"
            conn.execute(
                f"UPDATE {table_name} SET seq = ? WHERE message_id = ?",
                (index, row["message_id"]),
            )
        conn.execute(
            "INSERT INTO ui_storage_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (_MESSAGE_SEQ_KEY, len(rows)),
        )

    def _validate_v1_schema(self, conn: sqlite3.Connection) -> None:
        self._validate_schema_sets(conn, _V1_TABLE_COLUMNS, "v1")
        for table_name in ("chat_messages", "workspace_messages"):
            indexes = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA index_list({table_name})").fetchall()
                if isinstance(row, sqlite3.Row) and row["name"] is not None
            }
            if f"idx_{table_name}_session_created" not in indexes:
                raise _UnsupportedSchemaError(
                    f"UI session storage v1 schema is missing index "
                    f"idx_{table_name}_session_created"
                )

    def _validate_v2_schema(self, conn: sqlite3.Connection) -> None:
        self._validate_schema_sets(conn, _V2_TABLE_COLUMNS, "v2")

    def _validate_v3_schema(self, conn: sqlite3.Connection) -> None:
        self._validate_schema_sets(conn, _V3_TABLE_COLUMNS, "v3")
        for table_name in ("chat_messages", "workspace_messages"):
            indexes = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA index_list({table_name})").fetchall()
                if isinstance(row, sqlite3.Row) and row["name"] is not None
            }
            if f"idx_{table_name}_session_seq" not in indexes:
                raise _UnsupportedSchemaError(
                    f"UI session storage v2 schema is missing index idx_{table_name}_session_seq"
                )

    def _validate_v4_schema(self, conn: sqlite3.Connection) -> None:
        self._validate_schema_sets(conn, _V4_TABLE_COLUMNS, "v4")
        for table_name in ("chat_messages", "workspace_messages"):
            indexes = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA index_list({table_name})").fetchall()
                if isinstance(row, sqlite3.Row) and row["name"] is not None
            }
            if f"idx_{table_name}_session_seq" not in indexes:
                raise _UnsupportedSchemaError(
                    f"UI session storage v4 schema is missing index idx_{table_name}_session_seq"
                )

    def _validate_schema_sets(
        self,
        conn: sqlite3.Connection,
        expected: dict[str, tuple[str, ...]],
        label: str,
    ) -> None:
        # Column comparison is by SET, not order: real dev databases prove
        # order varies (security_revision landed at position 19 in one DB
        # and last in another, depending on when _ensure_columns added it),
        # while every access is by name. An extra or missing column still
        # fails (DB-02); a missing column that additive normalization can
        # repair never reaches this check.
        tables = {
            str(row["name"])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if isinstance(row, sqlite3.Row) and row["name"] is not None
        }
        if tables != set(expected):
            raise _UnsupportedSchemaError(
                f"UI session storage {label} schema has unexpected tables: "
                f"extra={sorted(tables - set(expected))}, "
                f"missing={sorted(set(expected) - tables)}"
            )
        for table_name, columns in expected.items():
            actual = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                if isinstance(row, sqlite3.Row)
            }
            if actual != set(columns):
                raise _UnsupportedSchemaError(
                    f"UI session storage {label} schema table {table_name} has "
                    f"unexpected columns: extra={sorted(actual - set(columns))}, "
                    f"missing={sorted(set(columns) - actual)}"
                )

    def _backfill_security_revision(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "UPDATE ui_sessions SET security_revision = lower(hex(randomblob(16))) "
            "WHERE security_revision IS NULL"
        )

    def _requires_legacy_reset(self, conn: sqlite3.Connection) -> bool:
        existing_tables = {
            str(row["name"])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            if isinstance(row, sqlite3.Row) and row["name"] is not None
        }
        return "ui_messages" in existing_tables

    def _load_refill_hot_messages(
        self, conn: sqlite3.Connection, session_id: str, hot_limit: int
    ) -> tuple[dict[str, JSONValue], ...]:
        """Transaction-local latest rows; reject giant legacy rows before decoding.

        At most hot_limit selected messages across both lanes, with a
        per-record byte guard; the complete original archive is untouched.
        """
        candidates: list[tuple[int, str, int, int]] = []
        for table, lane in (("chat_messages", "chat"), ("workspace_messages", "workspace")):
            for row in conn.execute(
                f"SELECT seq, rowid, {_TRANSCRIPT_ROW_BYTES} AS row_bytes "
                f"FROM {table} WHERE session_id=? ORDER BY seq DESC LIMIT ?",
                (session_id, hot_limit),
            ):
                candidates.append((int(row["seq"]), lane, int(row["rowid"]), int(row["row_bytes"])))
        candidates.sort(key=lambda item: item[0])
        messages = []
        for _, lane, rowid, row_bytes in candidates[-hot_limit:]:
            if row_bytes > MAX_ORIGINAL_HISTORY_PAGE_BYTES:
                # Match restore's deliberate filter semantics: do not
                # erase an oversized original or pull deeper history in
                # its place. Unlike restore, avoid loading its content.
                continue
            table = self._message_table_for_lane(lane)
            row = conn.execute(
                f"SELECT *, '{lane}' AS lane FROM {table} WHERE session_id=? AND rowid=?",
                (session_id, rowid),
            ).fetchone()
            if row is None:
                raise RuntimeError("Transcript refill snapshot changed")
            messages.append(self._decode_message_row(row))
        return tuple(messages)

    def _load_messages(
        self,
        conn: sqlite3.Connection,
        session_id: str,
    ) -> list[dict[str, JSONValue]]:
        return self._load_messages_for_sessions(conn, [session_id]).get(session_id, [])

    def _load_messages_for_sessions(
        self,
        conn: sqlite3.Connection,
        session_ids: list[str],
        *,
        hot_limit: int | None = None,
    ) -> dict[str, list[dict[str, JSONValue]]]:
        """Load messages for many sessions with two SELECTs (DB-03).

        One SELECT per lane with `session_id IN (...)`, then a merge by the
        global seq in Python. The statement count no longer grows with the
        number of sessions. Messages come back in seq order (v2), which is
        the true interleaved order across lanes.
        """
        by_session: dict[str, list[dict[str, JSONValue]]] = {
            session_id: [] for session_id in session_ids
        }
        if not session_ids:
            return by_session
        placeholders = ", ".join("?" for _ in session_ids)
        for table_name, lane in (("chat_messages", "chat"), ("workspace_messages", "workspace")):
            if hot_limit is None:
                rows = conn.execute(
                    f"""
                    SELECT
                        message_id,
                        session_id,
                        '{lane}' AS lane,
                        role,
                        content,
                        created_at,
                        trace_id,
                        parent_user_message_id,
                        attachments_json,
                        seq
                    FROM {table_name}
                    WHERE session_id IN ({placeholders})
                    ORDER BY seq ASC
                    """,
                    tuple(session_ids),
                ).fetchall()
            else:
                # The limit applies before any content is materialized in Python.
                rows = conn.execute(
                    f"SELECT t.*, '{lane}' AS lane FROM {table_name} t JOIN ("
                    "SELECT message_id, ROW_NUMBER() OVER (PARTITION BY session_id "
                    "ORDER BY seq DESC) AS rn "
                    f"FROM {table_name} WHERE session_id IN ({placeholders})) hot "
                    "ON t.message_id = hot.message_id WHERE hot.rn <= ? ORDER BY t.seq ASC",
                    (*session_ids, hot_limit),
                ).fetchall()
            for row in rows:
                by_session[str(row["session_id"])].append(self._decode_message_row(row))
        for session_id, messages in by_session.items():
            messages.sort(key=_message_seq_key)
            if hot_limit is not None:
                by_session[session_id] = messages[-hot_limit:]
        return by_session

    def _decode_message_row(self, row: sqlite3.Row) -> dict[str, JSONValue]:
        return {
            "message_id": str(row["message_id"]),
            "lane": self._decode_lane(row["lane"]),
            "role": str(row["role"]),
            "content": str(row["content"]),
            "created_at": str(row["created_at"]),
            "trace_id": _optional_str(row["trace_id"]),
            "parent_user_message_id": _optional_str(row["parent_user_message_id"]),
            "attachments": self._decode_attachments(row["attachments_json"]),
            "seq": int(row["seq"]),
        }

    def _decode_decision(self, value: object) -> dict[str, JSONValue] | None:
        if value is None:
            return None
        if not isinstance(value, str):
            return None
        parsed = safe_json_loads(value)
        if not isinstance(parsed, dict):
            return None
        decoded: dict[str, JSONValue] = {}
        for key, item in parsed.items():
            decoded[str(key)] = item
        return decoded

    def _encode_decision(self, value: dict[str, JSONValue] | None) -> str | None:
        if value is None:
            return None
        return json.dumps(value, ensure_ascii=False)

    def _decode_files(self, value: object) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, str):
            return []
        parsed = safe_json_loads(value)
        if not isinstance(parsed, list):
            return []
        files: list[str] = []
        for item in parsed:
            if isinstance(item, str) and item.strip():
                files.append(item.strip())
        return files

    def _encode_files(self, value: list[str]) -> str:
        return json.dumps(value, ensure_ascii=False)

    def _decode_artifacts(self, value: object) -> list[dict[str, JSONValue]]:
        if value is None:
            return []
        if not isinstance(value, str):
            return []
        parsed = safe_json_loads(value)
        if not isinstance(parsed, list):
            return []
        artifacts: list[dict[str, JSONValue]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            normalized: dict[str, JSONValue] = {}
            for key, entry in item.items():
                normalized[str(key)] = entry
            artifacts.append(normalized)
        return artifacts

    def _encode_artifacts(self, value: list[dict[str, JSONValue]]) -> str:
        return json.dumps(value, ensure_ascii=False)

    def _decode_tools_state(self, value: object) -> dict[str, bool] | None:
        if not isinstance(value, str):
            return None
        return bounded_tools_state(safe_json_loads(value))

    def _decode_route_options(self, value: object) -> dict[str, JSONValue] | None:
        if not isinstance(value, str):
            return None
        return bounded_route_options(safe_json_loads(value))

    def _encode_route_options(self, value: dict[str, JSONValue] | None) -> str | None:
        normalized = bounded_route_options(value)
        if normalized is None:
            return None
        return json.dumps(normalized, ensure_ascii=False)

    def _encode_tools_state(self, value: dict[str, bool] | None) -> str | None:
        normalized = bounded_tools_state(value)
        if normalized is None:
            return None
        return json.dumps(normalized, ensure_ascii=False)

    def _ensure_columns(self, conn: sqlite3.Connection) -> None:
        existing = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(ui_sessions)").fetchall()
            if isinstance(row, sqlite3.Row)
        }
        if "model_provider" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN model_provider TEXT")
        if "principal_id" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN principal_id TEXT")
        if "model_id" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN model_id TEXT")
        if "title_override" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN title_override TEXT")
        if "folder_id" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN folder_id TEXT")
        if "output_text" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN output_text TEXT")
        if "output_updated_at" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN output_updated_at TEXT")
        if "files_json" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN files_json TEXT")
        if "artifacts_json" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN artifacts_json TEXT")
        if "workspace_root" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN workspace_root TEXT")
        if "policy_profile" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN policy_profile TEXT")
        if "yolo_armed" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN yolo_armed INTEGER NOT NULL DEFAULT 0")
        if "yolo_armed_at" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN yolo_armed_at TEXT")
        if "security_revision" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN security_revision TEXT")
        if "tools_state_json" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN tools_state_json TEXT")
        if "mode" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'ask'")
        if "active_plan_json" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN active_plan_json TEXT")
        if "active_task_json" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN active_task_json TEXT")
        if "auto_state_json" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN auto_state_json TEXT")
        if "run_stop_json" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN run_stop_json TEXT")
        if "plan_cancel_json" not in existing:
            conn.execute("ALTER TABLE ui_sessions ADD COLUMN plan_cancel_json TEXT")

    def _ensure_folder_columns(self, conn: sqlite3.Connection) -> None:
        existing = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(ui_folders)").fetchall()
            if isinstance(row, sqlite3.Row)
        }
        if "principal_id" not in existing:
            conn.execute("ALTER TABLE ui_folders ADD COLUMN principal_id TEXT")

    def _ensure_message_columns(self, conn: sqlite3.Connection) -> None:
        """Additive normalization of the message tables (DB-02).

        A table with a wrong column set is NO LONGER dropped and recreated:
        missing columns are added, a missing table is created with the
        canonical v1 DDL, and anything unrepairable (an extra column, a
        missing message_id) is left for the strict validation to reject.
        """
        for table_name in ("chat_messages", "workspace_messages"):
            existing = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                if isinstance(row, sqlite3.Row)
            }
            if not existing:
                conn.execute(_MESSAGE_TABLE_DDL_V1.format(table_name=table_name))
                existing = set(_V1_TABLE_COLUMNS[table_name])
            for column, definition in _MESSAGE_COLUMN_ADD:
                if column not in existing:
                    conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {definition}")

    def _ensure_message_indexes_v1(self, conn: sqlite3.Connection) -> None:
        for table_name in ("chat_messages", "workspace_messages"):
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table_name}_session_created "
                f"ON {table_name} (session_id, created_at)"
            )

    def _message_table_for_lane(self, lane: object) -> str:
        if lane == "workspace":
            return "workspace_messages"
        return "chat_messages"

    def _message_for_write(self, message: dict[str, JSONValue]) -> dict[str, str | None]:
        message_id = message.get("message_id")
        lane_raw = message.get("lane")
        role = message.get("role")
        content = message.get("content")
        created_at = message.get("created_at")
        trace_id_raw = message.get("trace_id")
        parent_raw = message.get("parent_user_message_id")
        attachments_raw = message.get("attachments")
        if not isinstance(message_id, str) or not message_id.strip():
            raise ValueError("message_id required")
        lane = self._normalize_lane(lane_raw)
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role required")
        if not isinstance(content, str):
            raise ValueError("content required")
        if not isinstance(created_at, str) or not created_at.strip():
            raise ValueError("created_at required")
        trace_id = trace_id_raw if isinstance(trace_id_raw, str) and trace_id_raw.strip() else None
        parent_user_message_id = (
            parent_raw if isinstance(parent_raw, str) and parent_raw.strip() else None
        )
        attachments = self._normalize_attachments_for_write(attachments_raw, role.strip())
        return {
            "message_id": message_id.strip(),
            "lane": lane,
            "role": role.strip(),
            "content": content,
            "created_at": created_at.strip(),
            "trace_id": trace_id,
            "parent_user_message_id": parent_user_message_id,
            "attachments_json": json.dumps(attachments, ensure_ascii=False),
        }

    def _decode_attachments(self, value: object) -> list[dict[str, str]]:
        if value is None:
            return []
        if not isinstance(value, str):
            return []
        parsed = safe_json_loads(value)
        if not isinstance(parsed, list):
            return []
        normalized: list[dict[str, str]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            name_raw = item.get("name")
            mime_raw = item.get("mime")
            content_raw = item.get("content")
            if (
                isinstance(name_raw, str)
                and name_raw.strip()
                and isinstance(mime_raw, str)
                and mime_raw.strip()
                and isinstance(content_raw, str)
            ):
                normalized.append(
                    {
                        "name": name_raw.strip(),
                        "mime": mime_raw.strip(),
                        "content": content_raw,
                    },
                )
        return normalized

    def _decode_mode(self, value: object) -> str:
        if isinstance(value, str):
            return self._normalize_mode(value)
        return "ask"

    def _decode_lane(self, value: object) -> MessageLane:
        return self._normalize_lane(value)

    def _normalize_lane(self, value: object) -> MessageLane:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "workspace":
                return "workspace"
            if normalized == "chat":
                return "chat"
        return "chat"

    def _normalize_mode(self, value: str) -> str:
        normalized = value.strip().lower()
        if normalized in {"ask", "plan", "act", "auto", "desktop"}:
            return normalized
        return "ask"

    def _decode_json_object(self, value: object) -> dict[str, JSONValue] | None:
        if value is None:
            return None
        if not isinstance(value, str):
            return None
        parsed = safe_json_loads(value)
        if not isinstance(parsed, dict):
            return None
        normalized: dict[str, JSONValue] = {}
        for key, item in parsed.items():
            normalized[str(key)] = item
        return normalized

    def _encode_json_object(self, value: dict[str, JSONValue] | None) -> str | None:
        if value is None:
            return None
        return json.dumps(value, ensure_ascii=False)

    def _normalize_attachments_for_write(
        self,
        value: JSONValue,
        role: str,
    ) -> list[dict[str, str]]:
        if role != "user":
            return []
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
                },
            )
        return normalized


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip()
        return normalized or None
    return None


def _normalize_legacy_lane(value: object) -> MessageLane:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "workspace":
            return "workspace"
        if normalized == "chat":
            return "chat"
    return "chat"


def _message_seq_key(message: dict[str, JSONValue]) -> int:
    seq = message.get("seq")
    return seq if isinstance(seq, int) else 0


def _message_without_legacy_lane(message: dict[str, JSONValue]) -> dict[str, JSONValue]:
    normalized = dict(message)
    normalized.pop("lane", None)
    return normalized


def _message_with_legacy_lane(
    message: dict[str, JSONValue],
    *,
    lane: MessageLane,
) -> dict[str, JSONValue]:
    normalized = dict(message)
    normalized["lane"] = lane
    return normalized
