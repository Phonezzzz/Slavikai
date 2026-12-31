from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

from core.run_state_projection import (
    MAX_TRANSITIONS,
    EvidenceRef,
    IntelligenceProjection,
    InteractionProjection,
    _project,
)
from core.run_state_stop import (
    MAX_STOP_RECORDS,
    RUN_DISPATCH_UNRESOLVED,
    RunStopCapacityError,
    RunStopCensusConflictError,
    RunStopCorruptError,
    RunStopError,
    RunStopForeignScopeError,
    RunStopResult,
    StopTargetRecord,
    StopTargetState,
    build_run_stop_result,
    validate_stop_evidence,
    validate_stop_scope,
    validate_stop_target,
)
from core.run_state_targets import (
    AuthoritativeProcessBinding,
    ReconcileAction,
    RunTargetError,
    RunTargetSettlementConflictError,
    TargetResolution,
    TargetSettlement,
    plan_restart_targets,
    validate_target_evidence,
)
from shared.models import JSONValue, LLMMessage
from shared.task_context import (
    MAX_TASK_CHECKPOINTS,
    ConnectedTaskAnchor,
    TaskAmendment,
    TaskContextCapsule,
    adapter_input_checkpoint,
    validate_adapter_input_checkpoint,
)
from shared.task_run import (
    MAX_RUN_STATE_PAYLOAD_BYTES,
    MAX_RUN_STATE_REFS,
    RUN_STATE_KINDS,
    RUN_STATE_SCHEMA_VERSION,
    ApprovalGrant,
    ApprovalGrantExpectation,
    ProducerKind,
    ProducerReport,
    RunApprovalState,
    RunContinuationState,
    RunOperatingState,
    RunOutcomeState,
    RunPolicyState,
    RunPostconditionRecord,
    RunProcessRef,
    RunScope,
    RunState,
    RunStateCorruptError,
    RunSubmission,
    RunTransition,
    TaskGoalSource,
    TaskRun,
    TaskStateProjection,
    TaskUpdateSource,
    TransitionAuthority,
    canonical_json,
    parse_task_ref,
    sha256_hex,
    task_original_ref,
)
from shared.tool_capture import (
    MAX_CAPTURE_BYTES,
    MAX_VIEW_BYTES,
    ProcessObservation,
    StoredToolObservation,
    ToolOperation,
    WorkspacePublicationEvidence,
    WorkspacePublicationMarker,
)

_ADMISSION_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS task_revisions (
        task_id TEXT NOT NULL,
        revision INTEGER NOT NULL CHECK (revision = 1),
        principal_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        request_key TEXT NOT NULL,
        goal TEXT NOT NULL,
        mode TEXT NOT NULL,
        request_fingerprint TEXT NOT NULL,
        PRIMARY KEY (task_id, revision),
        UNIQUE (principal_id, request_key)
    );""",
    """CREATE TABLE IF NOT EXISTS task_runs (
        task_run_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        task_revision INTEGER NOT NULL,
        attempt_id TEXT NOT NULL UNIQUE,
        state TEXT NOT NULL,
        version INTEGER NOT NULL CHECK (version >= 0),
        created_at TEXT NOT NULL,
        terminal_at TEXT,
        FOREIGN KEY (task_id, task_revision)
        REFERENCES task_revisions(task_id, revision)
    );""",
    """CREATE TABLE IF NOT EXISTS run_transitions (
        task_run_id TEXT NOT NULL REFERENCES task_runs(task_run_id),
        version INTEGER NOT NULL,
        prior_state TEXT,
        state TEXT NOT NULL,
        authority TEXT NOT NULL,
        reason_code TEXT NOT NULL,
        occurred_at TEXT NOT NULL,
        PRIMARY KEY (task_run_id, version)
    );""",
    """CREATE TRIGGER IF NOT EXISTS immutable_transition_update
    BEFORE UPDATE ON run_transitions
    BEGIN SELECT RAISE(ABORT, 'immutable transition'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_transition_delete
    BEFORE DELETE ON run_transitions
    BEGIN SELECT RAISE(ABORT, 'immutable transition'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_revision_update
    BEFORE UPDATE ON task_revisions
    BEGIN SELECT RAISE(ABORT, 'immutable revision'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_revision_delete
    BEFORE DELETE ON task_revisions
    BEGIN SELECT RAISE(ABORT, 'immutable revision'); END;""",
)

# E05-T04: durable operating state of a run. Append-only records: a new fact is a
# new version of its kind, never an UPDATE, and every payload carries its digest
# so a corrupted record fails the read closed instead of degrading to empty.
_RUN_STOP_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS run_stop_requests (
        principal_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        expected_targets TEXT NOT NULL,
        requested_at TEXT NOT NULL,
        PRIMARY KEY (principal_id, run_id)
    );""",
    """CREATE TABLE IF NOT EXISTS run_stop_records (
        principal_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        target TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('unconfirmed','confirmed')),
        evidence TEXT NOT NULL,
        version INTEGER NOT NULL CHECK (version >= 1),
        updated_at TEXT NOT NULL,
        PRIMARY KEY (principal_id, run_id, target),
        FOREIGN KEY (principal_id, run_id)
        REFERENCES run_stop_requests(principal_id, run_id)
    );""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_stop_request_delete
    BEFORE DELETE ON run_stop_requests
    BEGIN SELECT RAISE(ABORT, 'immutable run stop'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_stop_record_delete
    BEFORE DELETE ON run_stop_records
    BEGIN SELECT RAISE(ABORT, 'immutable run stop'); END;""",
)

# A bounded, per-run outstanding permit. It survives restart and cannot be
# cleared just because a worker died or a transport timed out. The dispatch
# UUID also names a connected executor's exact query-only receipt.
_MAX_RUN_DISPATCH_RECORDS = 4096
_RUN_DISPATCH_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS run_dispatch_evidence (
        principal_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        dispatch_id TEXT PRIMARY KEY NOT NULL,
        tool TEXT NOT NULL,
        subject_digest TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('pending','observed')),
        result_digest TEXT,
        admitted_at TEXT NOT NULL,
        settled_at TEXT,
        CHECK ((status = 'observed') = (result_digest IS NOT NULL AND settled_at IS NOT NULL))
    );""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_pending_run_dispatch
       ON run_dispatch_evidence(principal_id, run_id) WHERE status = 'pending';""",
    """CREATE INDEX IF NOT EXISTS run_dispatch_scope
       ON run_dispatch_evidence(principal_id, run_id);""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_dispatch_delete
    BEFORE DELETE ON run_dispatch_evidence
    BEGIN SELECT RAISE(ABORT, 'immutable dispatch evidence'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_dispatch_update
    BEFORE UPDATE ON run_dispatch_evidence WHEN OLD.status != 'pending'
        OR NEW.status != 'observed' OR OLD.principal_id != NEW.principal_id
        OR OLD.run_id != NEW.run_id OR OLD.dispatch_id != NEW.dispatch_id
        OR OLD.tool != NEW.tool OR OLD.subject_digest != NEW.subject_digest
        OR OLD.admitted_at != NEW.admitted_at
    BEGIN SELECT RAISE(ABORT, 'immutable dispatch evidence'); END;""",
)

# S1 strict at-wire model reservations. Known rejected attempts are charged
# conservatively; an ambiguous attempt cannot be replayed or silently refunded.
_RUN_PROVIDER_ATTEMPT_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS run_provider_attempts (
        principal_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        attempt_id TEXT PRIMARY KEY NOT NULL,
        route_digest TEXT NOT NULL,
        token_cap INTEGER NOT NULL CHECK (token_cap > 0),
        reserved_tokens INTEGER NOT NULL
            CHECK (reserved_tokens > 0 AND reserved_tokens <= token_cap),
        charged_tokens INTEGER CHECK (charged_tokens >= 0 AND charged_tokens <= reserved_tokens),
        status TEXT NOT NULL CHECK (status IN ('pending','refused','observed')),
        admitted_at TEXT NOT NULL,
        settled_at TEXT,
        CHECK ((status != 'pending') =
          (charged_tokens IS NOT NULL AND settled_at IS NOT NULL))
    );""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_pending_provider_attempt
       ON run_provider_attempts(principal_id, run_id) WHERE status = 'pending';""",
    """CREATE INDEX IF NOT EXISTS run_provider_attempt_scope
       ON run_provider_attempts(principal_id, run_id);""",
    """CREATE TRIGGER IF NOT EXISTS immutable_provider_attempt_delete
    BEFORE DELETE ON run_provider_attempts
    BEGIN SELECT RAISE(ABORT, 'immutable provider reservation'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_provider_attempt_update
    BEFORE UPDATE ON run_provider_attempts WHEN OLD.status != 'pending'
        OR NEW.status = 'pending' OR OLD.principal_id != NEW.principal_id
        OR OLD.run_id != NEW.run_id OR OLD.attempt_id != NEW.attempt_id
        OR OLD.route_digest != NEW.route_digest OR OLD.token_cap != NEW.token_cap
        OR OLD.reserved_tokens != NEW.reserved_tokens OR OLD.admitted_at != NEW.admitted_at
    BEGIN SELECT RAISE(ABORT, 'immutable provider reservation'); END;""",
)

_RUN_APPROVAL_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS run_approval_grants (
        grant_id TEXT PRIMARY KEY NOT NULL,
        principal_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        task_run_id TEXT NOT NULL REFERENCES task_runs(task_run_id),
        attempt_id TEXT NOT NULL,
        call_id TEXT NOT NULL,
        tool TEXT NOT NULL,
        subject_digest TEXT NOT NULL,
        request_sha256 TEXT NOT NULL,
        continuation_version INTEGER NOT NULL CHECK (continuation_version >= 1),
        policy_sha256 TEXT NOT NULL,
        required_categories TEXT NOT NULL,
        issued_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        consumed_at TEXT,
        revoked_at TEXT,
        UNIQUE (task_run_id, continuation_version)
    );""",
    """CREATE TRIGGER IF NOT EXISTS immutable_approval_grant_delete
    BEFORE DELETE ON run_approval_grants
    BEGIN SELECT RAISE(ABORT, 'immutable approval grant'); END;""",
)

_RUN_TARGET_SETTLEMENT_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS run_target_settlements (
        handle_id TEXT NOT NULL,
        generation INTEGER NOT NULL CHECK (generation >= 1),
        action TEXT NOT NULL CHECK (action IN ('restore','terminate')),
        resolution TEXT NOT NULL CHECK (
            resolution IN ('restored','terminated_confirmed','unconfirmed')
        ),
        evidence TEXT NOT NULL,
        process_id TEXT,
        principal_id TEXT,
        session_id TEXT,
        task_run_id TEXT,
        recorded_at TEXT NOT NULL,
        PRIMARY KEY (handle_id, generation),
        CHECK ((resolution = 'restored') = (action = 'restore')),
        CHECK (resolution != 'terminated_confirmed' OR length(evidence) > 0),
        CHECK (
            (principal_id IS NULL) = (session_id IS NULL)
            AND (session_id IS NULL) = (task_run_id IS NULL)
            AND (task_run_id IS NULL) = (process_id IS NULL)
        )
    );""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_target_settlement_delete
    BEFORE DELETE ON run_target_settlements
    BEGIN SELECT RAISE(ABORT, 'immutable target settlement'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_target_settlement_final
    BEFORE UPDATE ON run_target_settlements
    WHEN OLD.resolution = 'terminated_confirmed'
    BEGIN SELECT RAISE(ABORT, 'final target settlement'); END;""",
)

_RUN_TARGET_RECONCILIATION_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS run_target_reconciliations (
        handle_id TEXT NOT NULL,
        generation INTEGER NOT NULL CHECK (generation >= 1),
        action TEXT NOT NULL CHECK (action IN ('restore','terminate')),
        resolution TEXT NOT NULL CHECK (
            resolution IN ('restored','terminated_confirmed','unconfirmed')
        ),
        evidence TEXT NOT NULL,
        process_id TEXT,
        principal_id TEXT,
        session_id TEXT,
        task_run_id TEXT,
        recorded_at TEXT NOT NULL,
        reconciliation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        CHECK ((resolution = 'restored') = (action = 'restore')),
        CHECK (resolution != 'terminated_confirmed' OR length(evidence) > 0),
        CHECK (
            (principal_id IS NULL) = (session_id IS NULL)
            AND (session_id IS NULL) = (task_run_id IS NULL)
            AND (task_run_id IS NULL) = (process_id IS NULL)
        )
    );""",
    """CREATE INDEX IF NOT EXISTS run_target_reconciliations_key
    ON run_target_reconciliations (handle_id, generation, reconciliation_id);""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_target_reconciliation_update
    BEFORE UPDATE ON run_target_reconciliations
    BEGIN SELECT RAISE(ABORT, 'immutable target reconciliation'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_target_reconciliation_delete
    BEFORE DELETE ON run_target_reconciliations
    BEGIN SELECT RAISE(ABORT, 'immutable target reconciliation'); END;""",
)

_RUN_STATE_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS run_state_records (
        task_run_id TEXT NOT NULL REFERENCES task_runs(task_run_id),
        kind TEXT NOT NULL CHECK (
            kind IN ('policy','continuation','postconditions','approvals','processes','outcome')
        ),
        version INTEGER NOT NULL CHECK (version >= 1),
        schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
        payload TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (task_run_id, kind, version)
    );""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_state_update
    BEFORE UPDATE ON run_state_records
    BEGIN SELECT RAISE(ABORT, 'immutable run state'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_run_state_delete
    BEFORE DELETE ON run_state_records
    BEGIN SELECT RAISE(ABORT, 'immutable run state'); END;""",
)


_TASK_CONTEXT_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS task_context_capsules (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES task_runs(task_run_id),
        payload TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL
    );""",
    """CREATE TRIGGER IF NOT EXISTS immutable_task_context_update
    BEFORE UPDATE ON task_context_capsules
    BEGIN SELECT RAISE(ABORT, 'immutable task context'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_task_context_delete
    BEFORE DELETE ON task_context_capsules
    BEGIN SELECT RAISE(ABORT, 'immutable task context'); END;""",
    """CREATE TABLE IF NOT EXISTS task_context_checkpoints (
        task_run_id TEXT NOT NULL REFERENCES task_runs(task_run_id),
        sequence INTEGER NOT NULL CHECK (sequence >= 1),
        payload TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL,
        PRIMARY KEY (task_run_id, sequence)
    );""",
    """CREATE TRIGGER IF NOT EXISTS immutable_task_checkpoint_update
    BEFORE UPDATE ON task_context_checkpoints
    BEGIN SELECT RAISE(ABORT, 'immutable task checkpoint'); END;""",
    """CREATE TRIGGER IF NOT EXISTS immutable_task_checkpoint_delete
    BEFORE DELETE ON task_context_checkpoints
    BEGIN SELECT RAISE(ABORT, 'immutable task checkpoint'); END;""",
)


class RunConflictError(ValueError):
    pass


class RunAlreadyAdmittedError(RunConflictError):
    pass


class ApprovalGrantRefusedError(RunConflictError):
    """A one-time approval grant cannot authorize this resume.

    The code is stable so callers can map it to their own refusal; every code
    means no effect happened and the pause is still pending.
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class TaskStateStaleRevisionError(RunConflictError):
    """The projection compare-and-swap failed; another revision is current."""


class TaskRevisionStaleError(RunConflictError):
    """The requested canonical task revision does not exist in this scope.

    A stale or foreign revision is refused with this typed error instead of
    falling back to another revision's goal or a model-supplied summary.
    """


class TaskStateContractChangeRefusedError(RunConflictError):
    """Plan/runtime updates cannot change the task contract fields.

    The goal summary, criteria, constraints, source, original and confirmed
    references are bound to the projection revision. A confirmed change uses a
    separate new revision that names a real canonical task revision; this
    storage layer grants no permission by itself.
    """


class RunTargetsUnreconciledError(RunConflictError):
    """A run still has process targets without a final restart reconciliation."""

    code = "resume_targets_unreconciled"

    def __init__(self, code: str | None = None) -> None:
        effective = code or type(self).code
        super().__init__(effective)
        self.code = effective


def _validate_reason_code(reason_code: str) -> None:
    if (
        not reason_code
        or len(reason_code) > 128
        or not all(char.isascii() and (char.isalnum() or char == "_") for char in reason_code)
    ):
        raise ValueError("Invalid transition reason code")


def _stored_continuation_version(value: object, where: str) -> int:
    if type(value) is not int or value < 1:
        raise RunStateCorruptError(f"{where}: ожидалось целое >= 1")
    return value


def _grant_timestamp(value: object, field: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise RunStateCorruptError(f"approval_grant.{field}: некорректная временная метка") from exc
    if parsed.tzinfo is None:
        raise RunStateCorruptError(f"approval_grant.{field}: нет часового пояса")
    return parsed


def _grant_categories(value: object) -> tuple[str, ...]:
    if not isinstance(value, (str, bytes, bytearray)):
        raise RunStateCorruptError("approval_grant.required_categories: ожидался JSON-текст")
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise RunStateCorruptError("approval_grant.required_categories: некорректный JSON") from exc
    if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
        raise RunStateCorruptError("approval_grant.required_categories: ожидался список строк")
    return tuple(decoded)


def _approval_grant_from_row(row: sqlite3.Row) -> ApprovalGrant:
    """Validate every stored grant field before it can authorize a resume."""
    try:
        return ApprovalGrant(
            grant_id=row["grant_id"],
            task_run_id=row["task_run_id"],
            attempt_id=row["attempt_id"],
            call_id=row["call_id"],
            tool=row["tool"],
            subject_digest=row["subject_digest"],
            request_sha256=row["request_sha256"],
            continuation_version=_stored_continuation_version(
                row["continuation_version"], "approval_grant.continuation_version"
            ),
            policy_sha256=row["policy_sha256"],
            required_categories=_grant_categories(row["required_categories"]),
            issued_at=row["issued_at"],
            expires_at=row["expires_at"],
            consumed_at=row["consumed_at"],
            revoked_at=row["revoked_at"],
        )
    except RunStateCorruptError:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RunStateCorruptError("approval_grant: повреждённая запись") from exc


class TaskRunStore:
    """Transactional admission/transition authority; runtime adoption is a separate slice."""

    def __init__(self, path: Path, *, max_stop_records: int = MAX_STOP_RECORDS) -> None:
        if type(max_stop_records) is not int or max_stop_records < 1:
            raise ValueError("Invalid STOP fence capacity")
        self._max_stop_records = max_stop_records
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version in {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}:
                self._validate_v3_schema(
                    conn,
                    capture=version >= 4,
                    publication=version >= 5,
                    snapshot_digest=version >= 6,
                    run_state=version >= 7,
                    stop_fence=version >= 8,
                    approval_grants=version >= 9,
                    target_settlements=version >= 10,
                    target_reconciliations=version >= 11,
                    dispatch=version >= 12,
                    task_context=version >= 13,
                    provider_attempts=version >= 14,
                    task_state=version >= 16,
                )
                if version == 3:
                    self._upgrade_capture(conn)
                if version < 5:
                    self._upgrade_publication(conn)
                if version < 6:
                    self._upgrade_snapshot_digest(conn)
                if version < 7:
                    self._upgrade_run_state(conn)
                if version < 8:
                    self._upgrade_stop_fence(conn)
                if version < 9:
                    self._upgrade_approval_grants(conn)
                if version < 10:
                    self._upgrade_target_settlements(conn)
                if version < 11:
                    self._upgrade_target_reconciliations(conn)
                if version < 12:
                    self._upgrade_run_dispatch(conn)
                if version < 13:
                    self._upgrade_task_context(conn)
                if version < 14:
                    self._upgrade_provider_attempts(conn)
                if version < 15:
                    self._upgrade_task_revisions(conn)
                if version < 16:
                    self._upgrade_task_state(conn)
                return
            if version == 2:
                self._validate_v2_schema(conn)
                self._upgrade_submissions(conn)
                self._upgrade_capture(conn)
                self._upgrade_publication(conn)
                self._upgrade_snapshot_digest(conn)
                self._upgrade_run_state(conn)
                self._upgrade_stop_fence(conn)
                self._upgrade_approval_grants(conn)
                self._upgrade_target_settlements(conn)
                self._upgrade_target_reconciliations(conn)
                self._upgrade_run_dispatch(conn)
                self._upgrade_task_context(conn)
                self._upgrade_provider_attempts(conn)
                self._upgrade_task_revisions(conn)
                self._upgrade_task_state(conn)
                return
            occupied = conn.execute(
                "SELECT count(*) FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
            if version != 0 or occupied:
                raise RuntimeError("Unsupported task/run schema; no automatic migration")
            for statement in _ADMISSION_SCHEMA:
                conn.execute(statement)
            self._upgrade_submissions(conn)
            self._upgrade_capture(conn)
            self._upgrade_publication(conn)
            self._upgrade_snapshot_digest(conn)
            self._upgrade_run_state(conn)
            self._upgrade_stop_fence(conn)
            self._upgrade_approval_grants(conn)
            self._upgrade_target_settlements(conn)
            self._upgrade_target_reconciliations(conn)
            self._upgrade_run_dispatch(conn)
            self._upgrade_task_context(conn)
            self._upgrade_provider_attempts(conn)
            self._upgrade_task_revisions(conn)
            self._upgrade_task_state(conn)

    def _mark_unfinished_for_recovery(self) -> None:
        """Canonical server startup calls this under the exclusive DB lease."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            pending = conn.execute(
                "SELECT r.task_run_id, r.version, t.principal_id, t.session_id "
                "FROM task_runs r JOIN task_revisions t "
                "ON t.task_id=r.task_id AND t.revision=r.task_revision "
                "WHERE r.state IN (?, ?, ?)",
                (RunState.ADMITTED, RunState.RUNNING, RunState.RESULT_SUBMITTED),
            ).fetchall()
            now = datetime.now(UTC).isoformat()
            for row in pending:
                self._transition(
                    conn,
                    RunScope(row["principal_id"], row["session_id"]),
                    row["task_run_id"],
                    expected_version=row["version"],
                    state=RunState.RECOVERY_REQUIRED,
                    authority=TransitionAuthority.RECOVERY,
                    reason_code="server_restart_requires_reconciliation",
                    now=now,
                )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @staticmethod
    def _validate_v3_schema(
        conn: sqlite3.Connection,
        *,
        capture: bool = False,
        publication: bool = False,
        snapshot_digest: bool = False,
        run_state: bool = False,
        stop_fence: bool = False,
        approval_grants: bool = False,
        target_settlements: bool = False,
        target_reconciliations: bool = False,
        dispatch: bool = False,
        task_context: bool = False,
        provider_attempts: bool = False,
        task_state: bool = False,
    ) -> None:
        columns = {
            "task_revisions": (
                "task_id",
                "revision",
                "principal_id",
                "session_id",
                "request_key",
                "goal",
                "mode",
                "request_fingerprint",
            ),
            "task_runs": (
                "task_run_id",
                "task_id",
                "task_revision",
                "attempt_id",
                "state",
                "version",
                "created_at",
                "terminal_at",
            ),
            "run_transitions": (
                "task_run_id",
                "version",
                "prior_state",
                "state",
                "authority",
                "reason_code",
                "occurred_at",
                "submission_id",
            ),
            "run_submissions": (
                "submission_id",
                "task_run_id",
                "version",
                "payload",
                "content_digest",
                "created_at",
            ),
        }
        if capture:
            columns["tool_operations"] = (
                "operation_id",
                "tool_attempt_id",
                "task_run_id",
                "run_attempt_id",
                "run_version",
                "model_call_id",
                "request_path",
                "created_at",
                "capture_limit",
                "view_limit",
            )
            columns["tool_observations"] = (
                "result_id",
                "operation_id",
                "stdout",
                "stderr",
                "stdout_seen",
                "stderr_seen",
                "stdout_eof",
                "stderr_eof",
                "exit_code",
                "timed_out",
                "capture_error",
                "captured_at",
                "stdout_digest",
                "stderr_digest",
            )
        if publication:
            columns["tool_observations"] += ("published_cleanup_warning",)
        if snapshot_digest:
            columns["tool_observations"] += ("published_snapshot_sha256",)
        if run_state:
            columns["run_state_records"] = (
                "task_run_id",
                "kind",
                "version",
                "schema_version",
                "payload",
                "payload_sha256",
                "created_at",
            )
            if task_state:
                sql = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' "
                    "AND name='run_state_records'"
                ).fetchone()
                if sql is None or "'task_state'" not in sql[0]:
                    raise RuntimeError("Unsupported task/run current schema")
        if approval_grants:
            columns["run_approval_grants"] = (
                "grant_id",
                "principal_id",
                "session_id",
                "task_run_id",
                "attempt_id",
                "call_id",
                "tool",
                "subject_digest",
                "request_sha256",
                "continuation_version",
                "policy_sha256",
                "required_categories",
                "issued_at",
                "expires_at",
                "consumed_at",
                "revoked_at",
            )
        if target_settlements:
            columns["run_target_settlements"] = (
                "handle_id",
                "generation",
                "action",
                "resolution",
                "evidence",
                "process_id",
                "principal_id",
                "session_id",
                "task_run_id",
                "recorded_at",
            )
        if target_reconciliations:
            columns["run_target_reconciliations"] = (
                "handle_id",
                "generation",
                "action",
                "resolution",
                "evidence",
                "process_id",
                "principal_id",
                "session_id",
                "task_run_id",
                "recorded_at",
                "reconciliation_id",
            )
        if task_context:
            columns["task_context_capsules"] = ("task_run_id", "payload", "payload_sha256")
            columns["task_context_checkpoints"] = (
                "task_run_id",
                "sequence",
                "payload",
                "payload_sha256",
            )
        if stop_fence:
            columns["run_stop_requests"] = (
                "principal_id",
                "run_id",
                "expected_targets",
                "requested_at",
            )
            columns["run_stop_records"] = (
                "principal_id",
                "run_id",
                "target",
                "state",
                "evidence",
                "version",
                "updated_at",
            )
        if provider_attempts:
            columns["run_provider_attempts"] = (
                "principal_id",
                "run_id",
                "attempt_id",
                "route_digest",
                "token_cap",
                "reserved_tokens",
                "charged_tokens",
                "status",
                "admitted_at",
                "settled_at",
            )
        if dispatch:
            columns["run_dispatch_evidence"] = (
                "principal_id",
                "run_id",
                "dispatch_id",
                "tool",
                "subject_digest",
                "status",
                "result_digest",
                "admitted_at",
                "settled_at",
            )
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        triggers = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")
        }
        required = {
            "immutable_transition_update",
            "immutable_transition_delete",
            "immutable_revision_update",
            "immutable_revision_delete",
            "immutable_submission_update",
            "immutable_submission_delete",
            "submitted_result_binding",
        }
        if run_state:
            required |= {
                "immutable_run_state_update",
                "immutable_run_state_delete",
            }
        if stop_fence:
            required |= {
                "immutable_run_stop_request_delete",
                "immutable_run_stop_record_delete",
            }
        if approval_grants:
            required.add("immutable_approval_grant_delete")
        if target_settlements:
            required |= {
                "immutable_run_target_settlement_delete",
                "immutable_run_target_settlement_final",
            }
        if target_reconciliations:
            required |= {
                "immutable_run_target_reconciliation_update",
                "immutable_run_target_reconciliation_delete",
            }
        if capture:
            required |= {
                "immutable_operation_update",
                "immutable_operation_delete",
                "immutable_observation_update",
                "immutable_observation_delete",
            }
        if dispatch:
            required |= {"immutable_run_dispatch_delete", "immutable_run_dispatch_update"}
            indexes = {row[1] for row in conn.execute("PRAGMA index_list(run_dispatch_evidence)")}
            if not {"one_pending_run_dispatch", "run_dispatch_scope"} <= indexes:
                raise RuntimeError("Unsupported task/run current schema")
        if task_context:
            required |= {
                "immutable_task_context_update",
                "immutable_task_context_delete",
                "immutable_task_checkpoint_update",
                "immutable_task_checkpoint_delete",
            }
        if provider_attempts:
            required |= {"immutable_provider_attempt_delete", "immutable_provider_attempt_update"}
            indexes = {row[1] for row in conn.execute("PRAGMA index_list(run_provider_attempts)")}
            if not {"one_pending_provider_attempt", "run_provider_attempt_scope"} <= indexes:
                raise RuntimeError("Unsupported task/run current schema")
        if tables != set(columns) or not required <= triggers:
            raise RuntimeError("Unsupported task/run current schema")
        for table, names in columns.items():
            if tuple(row[1] for row in conn.execute(f"PRAGMA table_info({table})")) != names:
                raise RuntimeError("Unsupported task/run current schema")
        if conn.execute("PRAGMA user_version").fetchone()[0] == 15:
            revision_sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='task_revisions'"
            ).fetchone()[0]
            expected_sql = _ADMISSION_SCHEMA[0].replace(
                "CHECK (revision = 1)", "CHECK (revision >= 1)"
            )

            def normalize_revision_sql(sql: str) -> str:
                return " ".join(
                    sql.replace(" IF NOT EXISTS", "")
                    .replace('"task_revisions"', "task_revisions")
                    .rstrip(";")
                    .split()
                )

            if normalize_revision_sql(revision_sql) != normalize_revision_sql(expected_sql):
                raise RuntimeError("Unsupported v15 task revision schema")

    @staticmethod
    def _validate_v2_schema(conn: sqlite3.Connection) -> None:
        # Only the exact shipped admission schema is eligible for this one additive upgrade.
        def normalized(sql: str) -> str:
            return " ".join(sql.replace(" IF NOT EXISTS", "").rstrip(";").split())

        actual = {
            normalized(row[0])
            for row in conn.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
            )
        }
        if actual != {normalized(sql) for sql in _ADMISSION_SCHEMA}:
            raise RuntimeError("Unsupported task/run v2 schema")

    @staticmethod
    def _upgrade_submissions(conn: sqlite3.Connection) -> None:
        conn.execute(
            """CREATE TABLE run_submissions (
                submission_id TEXT PRIMARY KEY NOT NULL,
                task_run_id TEXT NOT NULL UNIQUE REFERENCES task_runs(task_run_id),
                version INTEGER NOT NULL,
                payload TEXT NOT NULL,
                content_digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (task_run_id, version)
                REFERENCES run_transitions(task_run_id, version) DEFERRABLE INITIALLY DEFERRED
            )"""
        )
        conn.execute(
            "ALTER TABLE run_transitions ADD COLUMN submission_id TEXT "
            "REFERENCES run_submissions(submission_id)"
        )
        for operation in ("UPDATE", "DELETE"):
            conn.execute(
                f"CREATE TRIGGER immutable_submission_{operation.lower()} "
                f"BEFORE {operation} ON run_submissions "
                "BEGIN SELECT RAISE(ABORT, 'immutable submission'); END"
            )
        conn.execute(
            """CREATE TRIGGER submitted_result_binding BEFORE INSERT ON run_transitions
            WHEN (NEW.state = 'result_submitted' AND (
                NEW.submission_id IS NULL OR NOT EXISTS (
                    SELECT 1 FROM run_submissions s
                    WHERE s.submission_id = NEW.submission_id
                    AND s.task_run_id = NEW.task_run_id AND s.version = NEW.version
                    AND s.created_at = NEW.occurred_at
                )
            )) OR (NEW.state != 'result_submitted' AND NEW.submission_id IS NOT NULL)
            BEGIN SELECT RAISE(ABORT, 'submission binding required'); END"""
        )
        conn.execute("PRAGMA user_version = 3")

    @staticmethod
    def _upgrade_capture(conn: sqlite3.Connection) -> None:
        conn.execute(
            """CREATE TABLE tool_operations (
                operation_id TEXT PRIMARY KEY NOT NULL,
                tool_attempt_id TEXT NOT NULL UNIQUE,
                task_run_id TEXT NOT NULL REFERENCES task_runs(task_run_id),
                run_attempt_id TEXT NOT NULL,
                run_version INTEGER NOT NULL,
                model_call_id TEXT NOT NULL,
                request_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                capture_limit INTEGER NOT NULL CHECK (capture_limit = 1048576),
                view_limit INTEGER NOT NULL CHECK (view_limit = 32768),
                FOREIGN KEY (task_run_id, run_version)
                REFERENCES run_transitions(task_run_id, version)
            )"""
        )
        conn.execute(
            """CREATE TABLE tool_observations (
                result_id TEXT PRIMARY KEY NOT NULL,
                operation_id TEXT NOT NULL UNIQUE REFERENCES tool_operations(operation_id),
                stdout BLOB NOT NULL CHECK (typeof(stdout) = 'blob'),
                stderr BLOB NOT NULL CHECK (typeof(stderr) = 'blob'),
                stdout_seen INTEGER NOT NULL CHECK (stdout_seen >= 0),
                stderr_seen INTEGER NOT NULL CHECK (stderr_seen >= 0),
                stdout_eof INTEGER NOT NULL CHECK (stdout_eof IN (0, 1)),
                stderr_eof INTEGER NOT NULL CHECK (stderr_eof IN (0, 1)),
                exit_code INTEGER,
                timed_out INTEGER NOT NULL CHECK (timed_out IN (0, 1)),
                capture_error TEXT,
                captured_at TEXT NOT NULL,
                stdout_digest TEXT NOT NULL,
                stderr_digest TEXT NOT NULL,
                CHECK (length(stdout) = min(stdout_seen, 1048576)),
                CHECK (length(stderr) = min(stderr_seen, 1048576))
            )"""
        )
        for name, table in (("operation", "tool_operations"), ("observation", "tool_observations")):
            for operation in ("UPDATE", "DELETE"):
                conn.execute(
                    f"CREATE TRIGGER immutable_{name}_{operation.lower()} "
                    f"BEFORE {operation} ON {table} "
                    f"BEGIN SELECT RAISE(ABORT, 'immutable {name}'); END"
                )
        conn.execute("PRAGMA user_version = 4")

    @staticmethod
    def _upgrade_publication(conn: sqlite3.Connection) -> None:
        # NULL preserves uncertainty for every historical observation.
        conn.execute(
            "ALTER TABLE tool_observations ADD COLUMN published_cleanup_warning INTEGER "
            "CHECK (published_cleanup_warning IN (0, 1))"
        )
        conn.execute("PRAGMA user_version = 5")

    @staticmethod
    def _upgrade_snapshot_digest(conn: sqlite3.Connection) -> None:
        conn.execute(
            "ALTER TABLE tool_observations ADD COLUMN published_snapshot_sha256 TEXT "
            "CHECK (published_snapshot_sha256 IS NULL OR (published_cleanup_warning IS NOT NULL "
            "AND length(published_snapshot_sha256) = 64 "
            "AND published_snapshot_sha256 NOT GLOB '*[^0-9a-f]*'))"
        )
        conn.execute("PRAGMA user_version = 6")

    @staticmethod
    def _upgrade_run_state(conn: sqlite3.Connection) -> None:
        for statement in _RUN_STATE_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 7")

    @staticmethod
    def _upgrade_stop_fence(conn: sqlite3.Connection) -> None:
        for statement in _RUN_STOP_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 8")

    @staticmethod
    def _upgrade_approval_grants(conn: sqlite3.Connection) -> None:
        for statement in _RUN_APPROVAL_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 9")

    @staticmethod
    def _upgrade_target_settlements(conn: sqlite3.Connection) -> None:
        for statement in _RUN_TARGET_SETTLEMENT_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 10")

    @staticmethod
    def _upgrade_target_reconciliations(conn: sqlite3.Connection) -> None:
        for statement in _RUN_TARGET_RECONCILIATION_SCHEMA:
            conn.execute(statement)
        conn.execute(
            "INSERT INTO run_target_reconciliations "
            "(handle_id, generation, action, resolution, evidence, process_id, "
            "principal_id, session_id, task_run_id, recorded_at) "
            "SELECT handle_id, generation, action, resolution, evidence, process_id, "
            "principal_id, session_id, task_run_id, recorded_at "
            "FROM run_target_settlements "
            "ORDER BY recorded_at, handle_id, generation"
        )
        conn.execute("PRAGMA user_version = 11")

    @staticmethod
    def _upgrade_run_dispatch(conn: sqlite3.Connection) -> None:
        for statement in _RUN_DISPATCH_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 12")

    @staticmethod
    def _upgrade_task_context(conn: sqlite3.Connection) -> None:
        for statement in _TASK_CONTEXT_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 13")

    @staticmethod
    def _upgrade_provider_attempts(conn: sqlite3.Connection) -> None:
        for statement in _RUN_PROVIDER_ATTEMPT_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 14")

    @staticmethod
    def _upgrade_task_revisions(conn: sqlite3.Connection) -> None:
        # SQLite CHECK constraints are not alterable in place. Keep the
        # old table and all dependencies until a transaction can rebuild it,
        # preserving exactly the original rows and immutable triggers.
        conn.commit()
        conn.execute("PRAGMA foreign_keys = OFF")
        try:
            conn.execute("BEGIN IMMEDIATE")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 15:
                conn.commit()
                return
            if (
                version != 14
                or conn.execute("SELECT 1 FROM task_revisions WHERE revision<>1 LIMIT 1").fetchone()
            ):
                raise RuntimeError("Unsupported task revision migration")
            if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise RuntimeError("Existing task revision foreign key violation")
            statement = (
                _ADMISSION_SCHEMA[0]
                .replace("task_revisions (", "task_revisions_v15 (")
                .replace("CHECK (revision = 1)", "CHECK (revision >= 1)")
            )
            conn.execute(statement)
            conn.execute("INSERT INTO task_revisions_v15 SELECT * FROM task_revisions")
            conn.execute("DROP TABLE task_revisions")
            conn.execute("ALTER TABLE task_revisions_v15 RENAME TO task_revisions")
            for trigger in _ADMISSION_SCHEMA[-2:]:
                conn.execute(trigger)
            if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise RuntimeError("Task revision migration foreign key violation")
            conn.execute("PRAGMA user_version = 15")
            conn.commit()
        finally:
            if conn.in_transaction:
                conn.rollback()
            conn.execute("PRAGMA foreign_keys = ON")

    @staticmethod
    def _upgrade_task_state(conn: sqlite3.Connection) -> None:
        """Provisional v15->v16 step: allow task_state kind in run_state_records.

        The number and order here are provisional for DOT integration; this is
        not a final production schema decision. Existing S1 rows, columns and
        triggers are preserved.
        """
        owns_transaction = not conn.in_transaction
        if owns_transaction:
            conn.execute("BEGIN IMMEDIATE")
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 16:
                if owns_transaction:
                    conn.commit()
                return
            if version != 15:
                raise RuntimeError("Unsupported task state migration")
            conn.execute("DROP TRIGGER immutable_run_state_update")
            conn.execute("DROP TRIGGER immutable_run_state_delete")
            conn.execute(
                """CREATE TABLE run_state_records_v16 (
                    task_run_id TEXT NOT NULL REFERENCES task_runs(task_run_id),
                    kind TEXT NOT NULL CHECK (
                        kind IN (
                            'policy','continuation','postconditions','approvals',
                            'processes','outcome','task_state'
                        )
                    ),
                    version INTEGER NOT NULL CHECK (version >= 1),
                    schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
                    payload TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (task_run_id, kind, version)
                )"""
            )
            conn.execute(
                "INSERT INTO run_state_records_v16 "
                "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
                "SELECT task_run_id, kind, version, schema_version, payload, payload_sha256, "
                "created_at FROM run_state_records "
                "ORDER BY task_run_id, kind, version"
            )
            conn.execute("DROP TABLE run_state_records")
            conn.execute("ALTER TABLE run_state_records_v16 RENAME TO run_state_records")
            conn.execute(
                "CREATE TRIGGER immutable_run_state_update "
                "BEFORE UPDATE ON run_state_records "
                "BEGIN SELECT RAISE(ABORT, 'immutable run state'); END"
            )
            conn.execute(
                "CREATE TRIGGER immutable_run_state_delete "
                "BEFORE DELETE ON run_state_records "
                "BEGIN SELECT RAISE(ABORT, 'immutable run state'); END"
            )
            conn.execute("PRAGMA user_version = 16")
            if owns_transaction:
                conn.commit()
        except BaseException:
            if owns_transaction and conn.in_transaction:
                conn.rollback()
            raise

    @staticmethod
    def _read_publication(value: object, digest: str | None) -> WorkspacePublicationEvidence | None:
        if value is None:
            return None
        if type(value) is not int or value not in (0, 1):
            raise RuntimeError("Stored workspace publication evidence is invalid")
        return WorkspacePublicationEvidence(bool(value), digest)

    def begin_tool_operation(
        self, run: TaskRun, *, model_call_id: str, request_path: str
    ) -> ToolOperation:
        for value, maximum in ((model_call_id, 4096), (request_path, 16384)):
            if not isinstance(value, str) or not value or len(value.encode("utf-8")) > maximum:
                raise ValueError("Invalid captured operation input")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._record(run.scope, self._owned_row(conn, run.scope, run.task_run_id))
            if current != run or current.state != RunState.RUNNING:
                raise RunConflictError("Capture requires the original current running admission")
            mode = conn.execute(
                "SELECT mode FROM task_revisions WHERE task_id=? AND revision=?",
                (run.task_id, run.task_revision),
            ).fetchone()[0]
            if mode != "auto":
                raise RunConflictError("Process capture requires an admitted Auto run")
            identity, attempt = str(uuid4()), str(uuid4())
            now = datetime.now(UTC).isoformat()
            conn.execute(
                "INSERT INTO tool_operations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    identity,
                    attempt,
                    run.task_run_id,
                    run.attempt_id,
                    run.version,
                    model_call_id,
                    request_path,
                    now,
                    MAX_CAPTURE_BYTES,
                    MAX_VIEW_BYTES,
                ),
            )
            return self._tool_operation(conn, run.scope, run.task_run_id, identity)

    def get_tool_operation(
        self, scope: RunScope, task_run_id: str, operation_id: str
    ) -> ToolOperation:
        """Intent без observation остаётся unresolved и не разрешает replay."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            return self._tool_operation(conn, scope, task_run_id, operation_id)

    def _tool_operation(
        self, conn: sqlite3.Connection, scope: RunScope, run_id: str, operation_id: str
    ) -> ToolOperation:
        row = conn.execute(
            "SELECT o.*, r.task_id, r.task_revision FROM tool_operations o "
            "JOIN task_runs r ON r.task_run_id=o.task_run_id AND r.attempt_id=o.run_attempt_id "
            "JOIN task_revisions t ON t.task_id=r.task_id AND t.revision=r.task_revision "
            "WHERE o.operation_id=? AND o.task_run_id=? AND t.principal_id=? AND t.session_id=?",
            (operation_id, run_id, scope.principal_id, scope.session_id),
        ).fetchone()
        if row is None:
            raise LookupError("Tool capture unavailable in this scope")
        self._owned_row(conn, scope, run_id)
        started = conn.execute(
            "SELECT state FROM run_transitions WHERE task_run_id=? AND version=?",
            (run_id, row["run_version"]),
        ).fetchone()
        if (
            started is None
            or started[0] != RunState.RUNNING
            or row["capture_limit"] != MAX_CAPTURE_BYTES
            or row["view_limit"] != MAX_VIEW_BYTES
        ):
            raise RuntimeError("Tool capture binding/policy is invalid")
        return ToolOperation(
            scope,
            row["task_id"],
            row["task_revision"],
            run_id,
            row["run_attempt_id"],
            row["run_version"],
            row["operation_id"],
            row["tool_attempt_id"],
            row["model_call_id"],
            row["request_path"],
            row["created_at"],
        )

    def record_tool_observation(
        self,
        operation: ToolOperation,
        observation: ProcessObservation,
        *,
        publication: WorkspacePublicationEvidence | None = None,
    ) -> str:
        if publication is not None and not isinstance(publication, WorkspacePublicationEvidence):
            raise ValueError("Typed workspace publication evidence required")
        if not isinstance(observation, ProcessObservation):
            raise ValueError("Typed raw process observation required")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            stored = self._tool_operation(
                conn, operation.scope, operation.task_run_id, operation.operation_id
            )
            if stored != operation:
                raise RunConflictError("Tool observation does not match its original intent")
            identity = str(uuid4())
            conn.execute(
                "INSERT INTO tool_observations (result_id, operation_id, stdout, stderr, "
                "stdout_seen, stderr_seen, stdout_eof, stderr_eof, exit_code, timed_out, "
                "capture_error, captured_at, stdout_digest, stderr_digest, "
                "published_cleanup_warning, published_snapshot_sha256) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    identity,
                    operation.operation_id,
                    sqlite3.Binary(observation.stdout),
                    sqlite3.Binary(observation.stderr),
                    observation.stdout_seen,
                    observation.stderr_seen,
                    int(observation.stdout_eof),
                    int(observation.stderr_eof),
                    observation.exit_code,
                    int(observation.timed_out),
                    observation.capture_error,
                    datetime.now(UTC).isoformat(),
                    hashlib.sha256(observation.stdout).hexdigest(),
                    hashlib.sha256(observation.stderr).hexdigest(),
                    int(publication.cleanup_warning) if publication is not None else None,
                    publication.snapshot_sha256 if publication is not None else None,
                ),
            )
            return identity

    def get_tool_observation(
        self, scope: RunScope, task_run_id: str, operation_id: str, tool_attempt_id: str
    ) -> StoredToolObservation:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            operation = self._tool_operation(conn, scope, task_run_id, operation_id)
            if operation.tool_attempt_id != tool_attempt_id:
                raise LookupError("Tool capture unavailable in this scope")
            row = conn.execute(
                "SELECT * FROM tool_observations WHERE operation_id=?", (operation_id,)
            ).fetchone()
            if row is None:
                raise LookupError("Tool capture unavailable in this scope")
            observation = ProcessObservation(
                row["stdout"],
                row["stderr"],
                row["stdout_seen"],
                row["stderr_seen"],
                bool(row["stdout_eof"]),
                bool(row["stderr_eof"]),
                row["exit_code"],
                bool(row["timed_out"]),
                row["capture_error"],
            )
            if (
                hashlib.sha256(observation.stdout).hexdigest() != row["stdout_digest"]
                or hashlib.sha256(observation.stderr).hexdigest() != row["stderr_digest"]
            ):
                raise RuntimeError("Stored raw process digest is invalid")
            return StoredToolObservation(
                operation,
                row["result_id"],
                observation,
                row["stdout_digest"],
                row["stderr_digest"],
                row["captured_at"],
                self._read_publication(
                    row["published_cleanup_warning"], row["published_snapshot_sha256"]
                ),
            )

    def submit_result(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        report: ProducerReport,
        reason_code: str,
    ) -> TaskRun:
        if not isinstance(report, ProducerReport):
            raise ValueError("Typed producer report required")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            if run.version != expected_version or run.state != RunState.RUNNING:
                raise RunConflictError("Submission requires the current running version")
            identity, now = str(uuid4()), datetime.now(UTC).isoformat()
            payload = json.dumps(
                {
                    "schema_version": 1,
                    "submission_id": identity,
                    "principal_id": scope.principal_id,
                    "session_id": scope.session_id,
                    "task_id": run.task_id,
                    "task_revision": run.task_revision,
                    "task_run_id": run.task_run_id,
                    "attempt_id": run.attempt_id,
                    "version": run.version + 1,
                    "created_at": now,
                    "producer_kind": report.kind.value,
                    "text": report.text,
                    "failure_code": report.failure_code,
                    "failure_message": report.failure_message,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            encoded = payload.encode("utf-8")
            if len(encoded) > 1024 * 1024:
                raise ValueError("Producer report exceeds submission storage limit")
            conn.execute(
                "INSERT INTO run_submissions VALUES (?, ?, ?, ?, ?, ?)",
                (
                    identity,
                    run.task_run_id,
                    run.version + 1,
                    payload,
                    hashlib.sha256(encoded).hexdigest(),
                    now,
                ),
            )
            return self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=expected_version,
                state=RunState.RESULT_SUBMITTED,
                authority=TransitionAuthority.RUNTIME,
                reason_code=reason_code,
                now=now,
                submission_id=identity,
            )

    def get_submission(self, scope: RunScope, task_run_id: str) -> RunSubmission:
        """Read the scoped producer report; absence never authorizes execution/replay."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            try:
                run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            except LookupError as exc:
                raise LookupError("Submission unavailable in this scope") from exc
            return self._read_submission(conn, run)

    @staticmethod
    def _read_submission(conn: sqlite3.Connection, run: TaskRun) -> RunSubmission:
        scope, task_run_id = run.scope, run.task_run_id
        row = conn.execute(
            "SELECT s.* FROM run_submissions s JOIN task_runs r USING(task_run_id) "
            "JOIN task_revisions t ON t.task_id=r.task_id AND t.revision=r.task_revision "
            "WHERE s.task_run_id=? AND t.principal_id=? AND t.session_id=?",
            (task_run_id, scope.principal_id, scope.session_id),
        ).fetchone()
        if row is None:
            raise LookupError("Submission unavailable in this scope")
        event = conn.execute(
            "SELECT * FROM run_transitions WHERE task_run_id=? AND version=?",
            (task_run_id, row["version"]),
        ).fetchone()
        digest = hashlib.sha256(row["payload"].encode("utf-8")).hexdigest()
        data = json.loads(row["payload"])
        expected = {
            "schema_version": 1,
            "submission_id": row["submission_id"],
            "principal_id": scope.principal_id,
            "session_id": scope.session_id,
            "task_id": run.task_id,
            "task_revision": run.task_revision,
            "task_run_id": run.task_run_id,
            "attempt_id": run.attempt_id,
            "version": row["version"],
            "created_at": row["created_at"],
        }
        if (
            digest != row["content_digest"]
            or not isinstance(data, dict)
            or set(data)
            != set(expected) | {"producer_kind", "text", "failure_code", "failure_message"}
            or any(
                data.get(key) != value or type(data.get(key)) is not type(value)
                for key, value in expected.items()
            )
            or event is None
            or event["state"] != RunState.RESULT_SUBMITTED
            or event["submission_id"] != row["submission_id"]
            or event["occurred_at"] != row["created_at"]
        ):
            raise RuntimeError("Stored submission binding/integrity is invalid")
        report = ProducerReport(
            ProducerKind(data["producer_kind"]),
            data["text"],
            data["failure_code"],
            data["failure_message"],
        )
        return RunSubmission(
            row["submission_id"],
            run.task_id,
            run.task_revision,
            run.task_run_id,
            run.attempt_id,
            scope,
            row["version"],
            row["created_at"],
            report,
            digest,
        )

    def accept_ordinary_ask(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        report: ProducerReport,
    ) -> TaskRun:
        """Accept the exact submission after browser Ask supplies no-tool evidence."""
        if (
            not isinstance(report, ProducerReport)
            or report.kind not in {ProducerKind.MODEL, ProducerKind.NATIVE_LOOP}
            or report.failure_code is not None
            or not report.text.strip()
        ):
            raise RunConflictError("An ordinary Ask result is required")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            mode = conn.execute(
                "SELECT mode FROM task_revisions WHERE task_id=? AND revision=?",
                (run.task_id, run.task_revision),
            ).fetchone()[0]
            if mode != "ask" or run.state not in {RunState.RESULT_SUBMITTED, RunState.COMPLETED}:
                raise RunConflictError("Acceptance requires a submitted Ask result")
            submission = self._read_submission(conn, run)
            if submission.version != expected_version or submission.report != report:
                raise RunConflictError("Submission evidence is stale or different")
            if run.state == RunState.COMPLETED:
                return run

            now = datetime.now(UTC).isoformat()
            accepted = self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=expected_version,
                state=RunState.ACCEPTED,
                authority=TransitionAuthority.ACCEPTANCE,
                reason_code="ordinary_ask_accepted_full",
                now=now,
                acceptance=True,
            )
            return self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=accepted.version,
                state=RunState.COMPLETED,
                authority=TransitionAuthority.ACCEPTANCE,
                reason_code="accepted_ask_completed",
                now=now,
                acceptance=True,
            )

    def admit(
        self,
        scope: RunScope,
        *,
        request_key: str,
        goal: str,
        mode: str,
        request_fingerprint: str,
        require_new: bool = False,
        context_messages: Sequence[LLMMessage] | None = None,
        connected_anchor: ConnectedTaskAnchor | None = None,
    ) -> TaskRun:
        if len(request_fingerprint) != 64 or any(
            char not in "0123456789abcdef" for char in request_fingerprint
        ):
            raise ValueError("Invalid accepted request fingerprint")
        if not request_key.strip() or len(request_key) > 128:
            raise ValueError("Invalid admission request key")
        if not goal.strip() or len(goal.encode("utf-8")) > 1024 * 1024:
            raise ValueError("Invalid accepted goal")
        if mode not in {"ask", "plan", "act", "auto", "desktop"}:
            raise ValueError("Invalid execution mode")
        context = TaskContextCapsule.capture(
            goal, context_messages, connected_anchor=connected_anchor
        )
        capsule_payload = context.payload()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM task_revisions WHERE principal_id = ? AND request_key = ?",
                (scope.principal_id, request_key),
            ).fetchone()
            if existing is not None:
                if (
                    existing["session_id"],
                    existing["goal"],
                    existing["mode"],
                    existing["request_fingerprint"],
                ) != (
                    scope.session_id,
                    goal,
                    mode,
                    request_fingerprint,
                ):
                    raise RunConflictError("Admission key already belongs to a different request")
                row = conn.execute(
                    "SELECT * FROM task_runs WHERE task_id = ? AND task_revision = ?",
                    (existing["task_id"], existing["revision"]),
                ).fetchone()
                if row is None:
                    raise RuntimeError("Admission has no run")
                record = self._record(scope, self._owned_row(conn, scope, row["task_run_id"]))
                if require_new:
                    raise RunAlreadyAdmittedError(
                        "Admission already exists; context recovery required"
                    )
                if (
                    context_messages is not None or connected_anchor is not None
                ) and self._read_task_context(conn, record) != context:
                    raise RunConflictError("Admission key already belongs to different dialogue")
                return record
            task_id, run_id, attempt_id = (str(uuid4()) for _ in range(3))
            now = datetime.now(UTC).isoformat()
            conn.execute(
                "INSERT INTO task_revisions VALUES (?, 1, ?, ?, ?, ?, ?, ?)",
                (
                    task_id,
                    scope.principal_id,
                    scope.session_id,
                    request_key,
                    goal,
                    mode,
                    request_fingerprint,
                ),
            )
            conn.execute(
                "INSERT INTO task_runs VALUES (?, ?, 1, ?, ?, 0, ?, NULL)",
                (run_id, task_id, attempt_id, RunState.ADMITTED, now),
            )
            conn.execute(
                "INSERT INTO task_context_capsules VALUES (?, ?, ?)",
                (
                    run_id,
                    capsule_payload,
                    self._task_context_digest(scope, run_id, capsule_payload, sequence=0),
                ),
            )
            conn.execute(
                "INSERT INTO run_transitions "
                "(task_run_id, version, prior_state, state, authority, reason_code, occurred_at) "
                "VALUES (?, 0, NULL, ?, ?, ?, ?)",
                (run_id, RunState.ADMITTED, TransitionAuthority.RUNTIME, "request_accepted", now),
            )
            return self._record(scope, self._owned_row(conn, scope, run_id))

    def _clarification_facts(
        self,
        conn: sqlite3.Connection,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        expected_pause_version: int,
    ) -> tuple[TaskRun, str, TaskContextCapsule, TaskAmendment, tuple[dict[str, JSONValue], ...]]:
        run = self._record(scope, self._owned_row(conn, scope, task_run_id))
        revision = conn.execute(
            "SELECT goal,mode FROM task_revisions WHERE task_id=? AND revision=?",
            (run.task_id, run.task_revision),
        ).fetchone()
        state = self._operating_state(self._latest_records(conn, task_run_id))
        pause = state.continuation
        capsule = self._read_task_context(conn, run)
        if (
            run.state != RunState.RUNNING
            or run.version != expected_version
            or run.task_revision != 1
            or revision["mode"] != "auto"
            or capsule is None
            or not capsule.complete
            or capsule.connected_anchor is None
            or not capsule.matches_goal(revision["goal"])
            or state.policy is None
            or pause is None
            or pause.history_only
            or pause.claimed
            or state.continuation_version != expected_pause_version
            or pause.pending_subject is None
            or pause.pending_subject.kind != "approval"
            or not state.approvals
            or state.approvals[-1].decision != "pending"
            or state.approvals[-1].subject != pause.pending_subject
            or pause.prior_state_changing
            or pause.prior_tool_failure
            or not pause.file_effects_complete
            or pause.touched_paths
            or state.processes
            or state.outcome is not None
            or pause.postconditions_declared
            or state.postconditions
            or pause.goal != revision["goal"]
            or pause.verifier_criterion_sha256 != capsule.connected_anchor.criterion_sha256
            or pause.model_usage is None
            or pause.model_usage[2] != 0
            or pause.max_tool_calls is None
            or pause.max_model_tokens is None
            or pause.max_files_touched is None
            or pause.started_at is None
            or pause.deadline_seconds is None
            or pause.pending_calls_remaining
            or not self._run_targets_reconciled(conn, scope, task_run_id)
        ):
            raise RunConflictError("Clarification requires an exact settled read-only pause")
        row = conn.execute(
            "SELECT * FROM run_approval_grants WHERE principal_id=? AND session_id=? "
            "AND task_run_id=? AND continuation_version=?",
            (scope.principal_id, scope.session_id, task_run_id, expected_pause_version),
        ).fetchone()
        if row is None:
            raise RunConflictError("Clarification requires the original unconsumed grant")
        grant = _approval_grant_from_row(row)
        if (
            grant.consumed_at is not None
            or grant.revoked_at is not None
            or grant.subject_digest != pause.pending_subject.digest
            or grant.policy_sha256 != state.policy.sha256
        ):
            raise RunConflictError("Original grant changed")
        records, truncated = self._dispatch_evidence_page(
            conn, scope.principal_id, task_run_id, 256
        )
        receipts = tuple(
            {
                key: record[key]
                for key in ("dispatch_id", "tool", "subject_digest", "status", "result_digest")
            }
            for record in records
        )
        if (
            truncated
            or len(receipts) >= 256
            or len(receipts) != pause.tool_calls_used
            or any(
                item["status"] != "observed"
                or item["tool"]
                not in {"workspace_read", "workspace_list", "workspace_search", "capability_lookup"}
                for item in receipts
            )
        ):
            raise RunConflictError("Clarification prefix is not provably read-only")
        usage = self._provider_budget_status(conn, scope, task_run_id)
        route = conn.execute(
            "SELECT route_digest FROM run_provider_attempts "
            "WHERE principal_id=? AND run_id=? LIMIT 1",
            (scope.principal_id, task_run_id),
        ).fetchone()
        remaining = usage.get("remaining_tokens")
        if usage.get("status") != "observed" or type(remaining) is not int or route is None:
            raise RunConflictError("Clarification provider budget is unconfirmed")
        deadline = datetime.fromisoformat(pause.started_at) + timedelta(
            seconds=pause.deadline_seconds
        )
        tool_limit = min(
            pause.max_tool_calls - pause.tool_calls_used, pause.max_iterations - pause.iteration
        )
        if deadline <= datetime.now(UTC) or remaining < 1 or tool_limit < 1:
            raise RunConflictError("Clarification has no remaining budget")
        amendment = TaskAmendment(
            parent_run_id=run.task_run_id,
            parent_revision=run.task_revision,
            parent_pause_version=expected_pause_version,
            prior_receipts_sha256=sha256_hex(canonical_json(list(receipts))),
            prior_receipt_count=len(receipts),
            policy_sha256=state.policy.sha256,
            route_sha256=route[0],
            remaining_tokens=remaining,
            remaining_tool_calls=tool_limit,
            max_files_touched=pause.max_files_touched,
            deadline_at=deadline.isoformat(),
        )
        return run, revision["goal"], capsule, amendment, receipts

    def clarification_preview(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        expected_pause_version: int,
    ) -> tuple[TaskContextCapsule, TaskAmendment, tuple[dict[str, JSONValue], ...]]:
        """Exact prior receipts for query-only device proof before an explicit amendment."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            _, _, capsule, amendment, receipts = self._clarification_facts(
                conn,
                scope,
                task_run_id,
                expected_version=expected_version,
                expected_pause_version=expected_pause_version,
            )
            return capsule, amendment, receipts

    def admit_clarification(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        expected_pause_version: int,
        request_key: str,
        supplement: str,
        proved: TaskAmendment,
    ) -> tuple[TaskRun, bool, str]:
        """Replace a fenced, exact read-only pause with an immutable new revision.

        ``proved`` is a trusted server proof token, never a client-supplied value.
        Every mutable local fact is rechecked under the same CAS transaction.
        Returns (run, newly_admitted, combined_goal); duplicate requests never launch.
        """
        supplement = supplement.strip()
        if not supplement or len(supplement.encode("utf-8")) > 8192:
            raise ValueError("Invalid clarification")
        if not request_key.strip() or len(request_key) > 128:
            raise ValueError("Invalid clarification request key")
        fingerprint = sha256_hex(
            canonical_json(
                {
                    "parent_run_id": task_run_id,
                    "expected_version": expected_version,
                    "expected_pause_version": expected_pause_version,
                    "supplement": supplement,
                }
            )
        )
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._owned_row(conn, scope, task_run_id)
            existing = conn.execute(
                "SELECT * FROM task_revisions WHERE principal_id=? AND request_key=?",
                (scope.principal_id, request_key),
            ).fetchone()
            if existing is not None:
                if (
                    existing["session_id"] != scope.session_id
                    or existing["request_fingerprint"] != fingerprint
                ):
                    raise RunConflictError("Clarification idempotency key reused")
                child = conn.execute(
                    "SELECT task_run_id FROM task_runs WHERE task_id=? AND task_revision=?",
                    (existing["task_id"], existing["revision"]),
                ).fetchone()
                if child is None:
                    raise RunConflictError("Clarification run missing")
                run = self._record(scope, self._owned_row(conn, scope, child[0]))
                capsule = self._read_task_context(conn, run)
                if capsule is None or capsule.amendment != proved:
                    raise RunConflictError("Clarification lineage mismatch")
                return run, False, existing["goal"]
            parent, goal, original, amendment, _ = self._clarification_facts(
                conn,
                scope,
                task_run_id,
                expected_version=expected_version,
                expected_pause_version=expected_pause_version,
            )
            if amendment != proved:
                raise RunConflictError("Clarification evidence changed")
            pin = original.connected_anchor
            assert pin is not None
            marker = conn.execute(
                "SELECT expected_targets FROM run_stop_requests WHERE principal_id=? AND run_id=?",
                (scope.principal_id, task_run_id),
            ).fetchone()
            stop = conn.execute(
                "SELECT target,state,evidence FROM run_stop_records "
                "WHERE principal_id=? AND run_id=?",
                (scope.principal_id, task_run_id),
            ).fetchall()
            if (
                marker is None
                or self._parse_stop_expected_targets(marker[0]) != ("connected_executor",)
                or len(stop) != 1
                or stop[0]["target"] != "connected_executor"
                or stop[0]["state"] != StopTargetState.CONFIRMED.value
                or stop[0]["evidence"] != f"device_fence:{pin.pin.binding_id}"
            ):
                raise RunConflictError("Original Run STOP is not confirmed")
            state = self._operating_state(self._latest_records(conn, task_run_id))
            revoked = conn.execute(
                "UPDATE run_approval_grants SET revoked_at=? WHERE principal_id=? AND session_id=? "
                "AND task_run_id=? AND continuation_version=? "
                "AND consumed_at IS NULL AND revoked_at IS NULL",
                (now, scope.principal_id, scope.session_id, task_run_id, expected_pause_version),
            )
            if revoked.rowcount != 1:
                raise RunConflictError("Original grant was not revoked")
            rejected = replace(state.approvals[-1], decision="rejected", recorded_at=now)
            self._append_run_state_in_transaction(
                conn, task_run_id, "approvals", {"entries": [rejected.to_payload()]}, now=now
            )
            outcome = RunOutcomeState(
                phase="terminal",
                terminal_reason="cancelled",
                disposition="none",
                verification_outcome="unknown",
                verification_source="owner_task_clarified",
                state_changing=False,
                accepted_by=None,
            )
            self._append_run_state_in_transaction(
                conn, task_run_id, "outcome", outcome.to_payload(), now=now
            )
            self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=parent.version,
                state=RunState.ABORTED,
                authority=TransitionAuthority.USER,
                reason_code="owner_task_clarified",
                now=now,
            )
            combined = (
                goal
                + "\n\nOwner supplemental requirement (preserve original constraints):\n"
                + supplement
            )
            if len(combined.encode("utf-8")) > 1024 * 1024:
                raise RunConflictError("Clarified goal exceeds accepted input limit")
            capsule = replace(
                TaskContextCapsule.capture(
                    combined,
                    [*original.dialogue, LLMMessage(role="user", content=combined)],
                    connected_anchor=pin,
                ),
                amendment=amendment,
            )
            if not capsule.complete:
                raise RunConflictError("Clarified task context incomplete")
            child_id, attempt_id = str(uuid4()), str(uuid4())
            conn.execute(
                "INSERT INTO task_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    parent.task_id,
                    parent.task_revision + 1,
                    scope.principal_id,
                    scope.session_id,
                    request_key,
                    combined,
                    "auto",
                    fingerprint,
                ),
            )
            conn.execute(
                "INSERT INTO task_runs VALUES (?, ?, ?, ?, ?, 0, ?, NULL)",
                (
                    child_id,
                    parent.task_id,
                    parent.task_revision + 1,
                    attempt_id,
                    RunState.ADMITTED,
                    now,
                ),
            )
            payload = capsule.payload()
            conn.execute(
                "INSERT INTO task_context_capsules VALUES (?, ?, ?)",
                (
                    child_id,
                    payload,
                    self._task_context_digest(scope, child_id, payload, sequence=0),
                ),
            )
            conn.execute(
                "INSERT INTO run_transitions (task_run_id, version, prior_state, "
                "state, authority, reason_code, occurred_at) "
                "VALUES (?,0,NULL,?,?,?,?)",
                (
                    child_id,
                    RunState.ADMITTED,
                    TransitionAuthority.RUNTIME,
                    "owner_clarification_accepted",
                    now,
                ),
            )
            return self._record(scope, self._owned_row(conn, scope, child_id)), True, combined

    def transition(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        state: RunState,
        authority: TransitionAuthority,
        reason_code: str,
    ) -> TaskRun:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=expected_version,
                state=state,
                authority=authority,
                reason_code=reason_code,
                now=datetime.now(UTC).isoformat(),
            )

    def _transition(
        self,
        conn: sqlite3.Connection,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        state: RunState,
        authority: TransitionAuthority,
        reason_code: str,
        now: str,
        submission_id: str | None = None,
        acceptance: bool = False,
    ) -> TaskRun:
        if not isinstance(state, RunState) or not isinstance(authority, TransitionAuthority):
            raise ValueError("Typed transition state/authority required")
        _validate_reason_code(reason_code)
        current = self._record(scope, self._owned_row(conn, scope, task_run_id))
        if current.version != expected_version:
            raise RunConflictError("Stale run version")
        allowed = {
            (RunState.ADMITTED, RunState.RUNNING, TransitionAuthority.RUNTIME),
            (RunState.ADMITTED, RunState.RECOVERY_REQUIRED, TransitionAuthority.RECOVERY),
            (RunState.RUNNING, RunState.RECOVERY_REQUIRED, TransitionAuthority.RECOVERY),
            (
                RunState.RESULT_SUBMITTED,
                RunState.RECOVERY_REQUIRED,
                TransitionAuthority.RECOVERY,
            ),
            # A restart marks every unfinished run for recovery, including the one
            # that was only waiting for a human. Its own recorded pause is the
            # reconciliation: ``resume_and_claim`` proves it in this same write.
            (RunState.RECOVERY_REQUIRED, RunState.RUNNING, TransitionAuthority.RECOVERY),
        }
        if submission_id is not None:
            allowed.add((RunState.RUNNING, RunState.RESULT_SUBMITTED, TransitionAuthority.RUNTIME))
        if acceptance:
            allowed.update(
                {
                    (RunState.RESULT_SUBMITTED, RunState.ACCEPTED, TransitionAuthority.ACCEPTANCE),
                    (RunState.ACCEPTED, RunState.COMPLETED, TransitionAuthority.ACCEPTANCE),
                }
            )
        if state == RunState.ABORTED and current.state not in {
            RunState.ABORTED,
            RunState.COMPLETED,
        }:
            valid = authority in {TransitionAuthority.USER, TransitionAuthority.RECOVERY}
        else:
            valid = (current.state, state, authority) in allowed
        if not valid:
            raise RunConflictError("Transition/authority is not permitted")
        terminal_at = now if state in {RunState.ABORTED, RunState.COMPLETED} else None
        conn.execute(
            "UPDATE task_runs SET state = ?, version = version + 1, terminal_at = ? "
            "WHERE task_run_id = ? AND version = ?",
            (state, terminal_at, task_run_id, expected_version),
        )
        conn.execute(
            "INSERT INTO run_transitions "
            "(task_run_id, version, prior_state, state, authority, reason_code, "
            "occurred_at, submission_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                task_run_id,
                current.version + 1,
                current.state,
                state,
                authority,
                reason_code,
                now,
                submission_id,
            ),
        )
        return self._record(scope, self._owned_row(conn, scope, task_run_id))

    def resume_and_claim(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        expected_continuation_version: int,
        continuation: RunContinuationState,
        approval: ApprovalGrantExpectation,
        grant_id: str | None = None,
    ) -> TaskRun | None:
        """Leave recovery and consume the pause in one transaction, or write nothing.

        Returns the run row this write produced, so the caller submits its result
        on that exact version instead of a snapshot read before the write.

        The prover read the run and its pause; both versions must still match when
        the write happens. Either the run moves ``RECOVERY_REQUIRED -> RUNNING``
        and the pause is claimed together, or neither happens: a restart can
        never see a resumed run whose pause is still replayable, and a second
        resumer loses without an effect.
        """
        text = canonical_json(continuation.to_payload())
        if len(text.encode("utf-8")) > MAX_RUN_STATE_PAYLOAD_BYTES:
            raise RunStateCorruptError(f"запись RunState больше {MAX_RUN_STATE_PAYLOAD_BYTES} байт")
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._record(scope, self._owned_row(conn, scope, task_run_id))
            if current.version != expected_version or current.state not in {
                RunState.RECOVERY_REQUIRED,
                RunState.RUNNING,
            }:
                return None
            latest = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM run_state_records "
                "WHERE task_run_id = ? AND kind = 'continuation'",
                (task_run_id,),
            ).fetchone()[0]
            if type(latest) is not int or latest < 0:
                raise RunStateCorruptError("run_state_records: повреждённая версия continuation")
            if latest != expected_continuation_version:
                return None
            if (
                conn.execute(
                    "SELECT 1 FROM run_stop_requests WHERE principal_id = ? AND run_id = ?",
                    (scope.principal_id, task_run_id),
                ).fetchone()
                is not None
            ):
                raise RunTargetsUnreconciledError()
            if not self._run_targets_reconciled(conn, scope, task_run_id):
                raise RunTargetsUnreconciledError()
            self._consume_approval_grant(
                conn,
                scope,
                task_run_id,
                expectation=approval,
                expected_continuation_version=expected_continuation_version,
                grant_id=grant_id,
                now=datetime.now(UTC),
            )
            conn.execute(
                "INSERT INTO run_state_records "
                "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
                "VALUES (?, 'continuation', ?, ?, ?, ?, ?)",
                (
                    task_run_id,
                    latest + 1,
                    RUN_STATE_SCHEMA_VERSION,
                    text,
                    sha256_hex(text),
                    now,
                ),
            )
            if current.state == RunState.RECOVERY_REQUIRED:
                self._transition(
                    conn,
                    scope,
                    task_run_id,
                    expected_version=expected_version,
                    state=RunState.RUNNING,
                    authority=TransitionAuthority.RECOVERY,
                    reason_code="paused_run_resumed_after_restart",
                    now=now,
                )
            # A run still marked RUNNING was never swept into recovery: the claim
            # alone is the reconciliation, and it is written in this transaction.
            return self._record(scope, self._owned_row(conn, scope, task_run_id))

    def find_by_request(self, scope: RunScope, request_key: str) -> TaskRun | None:
        """Read a principal/session-owned admission; absence never authorizes rerun."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT r.task_run_id FROM task_runs r JOIN task_revisions t "
                "ON t.task_id = r.task_id AND t.revision = r.task_revision "
                "WHERE t.principal_id = ? AND t.session_id = ? AND t.request_key = ?",
                (scope.principal_id, scope.session_id, request_key),
            ).fetchone()
            if row is None:
                return None
            return self._record(scope, self._owned_row(conn, scope, row["task_run_id"]))

    def recovery_runs(
        self, scope: RunScope, *, after: str = "", include_pending: bool = False
    ) -> dict[str, JSONValue]:
        """One owned page of recovery runs, optionally unresolved connected effects.

        A terminal run may retain an unknown effect/provider reservation. Listing
        it does not change run state and is never authority to resume/replay.
        Unpinned legacy consumers keep their original response shape.
        """
        if type(include_pending) is not bool:
            raise ValueError("Invalid pending recovery selector")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            pending_dispatch = (
                "EXISTS (SELECT 1 FROM run_dispatch_evidence d WHERE "
                "d.principal_id=v.principal_id AND d.run_id=r.task_run_id AND d.status='pending')"
            )
            pending_provider = (
                "(SELECT COUNT(*) FROM run_provider_attempts p WHERE "
                "p.principal_id=v.principal_id AND p.run_id=r.task_run_id AND p.status='pending')"
            )
            rows = conn.execute(
                "SELECT r.task_run_id, r.version, t.prior_state, t.occurred_at, r.state, "
                f"{pending_dispatch} AS pending_dispatch, "
                f"{pending_provider} AS pending_provider_attempts "
                "FROM task_runs r JOIN task_revisions v "
                "ON v.task_id=r.task_id AND v.revision=r.task_revision "
                "JOIN run_transitions t ON t.task_run_id=r.task_run_id AND t.version=r.version "
                "WHERE v.principal_id=? AND v.session_id=? AND "
                f"(r.state=? OR (? AND ({pending_dispatch} OR {pending_provider}>0))) "
                "AND r.task_run_id>? ORDER BY r.task_run_id LIMIT 51",
                (
                    scope.principal_id,
                    scope.session_id,
                    RunState.RECOVERY_REQUIRED,
                    include_pending,
                    after,
                ),
            ).fetchall()
            result: list[dict[str, JSONValue]] = []
            for row in rows[:50]:
                state = RunState(row["state"])
                recovery = state is RunState.RECOVERY_REQUIRED
                item: dict[str, JSONValue] = {
                    "task_run_id": row["task_run_id"],
                    "run_version": row["version"],
                    "recovery_prior_state": row["prior_state"] if recovery else None,
                    "recovery_occurred_at": row["occurred_at"] if recovery else None,
                }
                if include_pending:
                    if row["pending_provider_attempts"] not in (0, 1):
                        raise RunStateCorruptError("Invalid pending provider attempts")
                    item.update(
                        {
                            "run_state": state.value,
                            "pending_dispatch": bool(row["pending_dispatch"]),
                            "pending_provider_attempts": row["pending_provider_attempts"],
                        }
                    )
                result.append(item)
            return {
                "runs": result,
                "next_cursor": rows[49]["task_run_id"] if len(rows) > 50 else None,
            }

    @staticmethod
    def _task_context_digest(scope: RunScope, run_id: str, payload: str, *, sequence: int) -> str:
        return sha256_hex(
            canonical_json(
                [
                    "S1/task-context/v1",
                    scope.principal_id,
                    scope.session_id,
                    run_id,
                    sequence,
                    payload,
                ]
            )
        )

    @staticmethod
    def _read_task_context(conn: sqlite3.Connection, run: TaskRun) -> TaskContextCapsule | None:
        row = conn.execute(
            "SELECT payload, payload_sha256 FROM task_context_capsules WHERE task_run_id=?",
            (run.task_run_id,),
        ).fetchone()
        if row is None:
            # Pre-migration runs cannot be assumed to have had no prior dialogue.
            return None
        payload = row["payload"]
        if not isinstance(payload, str) or row[
            "payload_sha256"
        ] != TaskRunStore._task_context_digest(run.scope, run.task_run_id, payload, sequence=0):
            raise RunStateCorruptError("Invalid durable task context binding")
        value = TaskContextCapsule.from_payload(payload, sha256_hex(payload))
        if run.task_revision > 1:
            amendment = value.amendment
            if amendment is None:
                raise RunStateCorruptError("Clarified Run has no immutable lineage")
            parent = conn.execute(
                "SELECT r.task_id,r.task_revision,r.state,t.principal_id,t.session_id "
                "FROM task_runs r JOIN task_revisions t ON t.task_id=r.task_id AND "
                "t.revision=r.task_revision WHERE r.task_run_id=?",
                (amendment.parent_run_id,),
            ).fetchone()
            if (
                parent is None
                or parent["task_id"] != run.task_id
                or parent["task_revision"] != amendment.parent_revision
                or run.task_revision != amendment.parent_revision + 1
                or parent["state"] != RunState.ABORTED
                or parent["principal_id"] != run.scope.principal_id
                or parent["session_id"] != run.scope.session_id
            ):
                raise RunStateCorruptError("Clarified Run lineage invalid")
        elif value.amendment is not None:
            raise RunStateCorruptError("Unexpected amendment on original Run")
        return value

    def task_context(self, scope: RunScope, task_run_id: str) -> TaskContextCapsule | None:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            return self._read_task_context(conn, run)

    def record_task_checkpoint(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        iteration: int,
        goal: str,
        messages: Sequence[LLMMessage],
    ) -> dict[str, JSONValue]:
        """Durably record a bounded input checkpoint before an adapter call."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            if run.state != RunState.RUNNING:
                raise RunConflictError("Task checkpoint requires a running attempt")
            capsule = self._read_task_context(conn, run)
            if capsule is None or not capsule.complete or not capsule.matches_goal(goal):
                raise RunStateCorruptError("Task context unavailable for checkpoint")
            latest = self._latest_task_checkpoint(conn, run)
            sequence = 1 if latest is None else cast(int, latest["sequence"]) + 1
            if sequence > MAX_TASK_CHECKPOINTS:
                raise RunConflictError("Task checkpoint capacity reached")
            checkpoint = adapter_input_checkpoint(
                capsule, sequence=sequence, iteration=iteration, goal=goal, messages=messages
            )
            validate_adapter_input_checkpoint(checkpoint, sequence=sequence)
            payload = canonical_json(checkpoint)
            conn.execute(
                "INSERT INTO task_context_checkpoints VALUES (?, ?, ?, ?)",
                (
                    task_run_id,
                    sequence,
                    payload,
                    self._task_context_digest(scope, task_run_id, payload, sequence=sequence),
                ),
            )
            return checkpoint

    @staticmethod
    def _latest_task_checkpoint(
        conn: sqlite3.Connection, run: TaskRun
    ) -> dict[str, JSONValue] | None:
        row = conn.execute(
            "SELECT sequence, payload, payload_sha256 FROM task_context_checkpoints "
            "WHERE task_run_id=? ORDER BY sequence DESC LIMIT 1",
            (run.task_run_id,),
        ).fetchone()
        if row is None:
            return None
        sequence = row["sequence"]
        count = conn.execute(
            "SELECT COUNT(*) FROM task_context_checkpoints WHERE task_run_id=?",
            (run.task_run_id,),
        ).fetchone()[0]
        payload = row["payload"]
        if (
            type(sequence) is not int
            or sequence != count
            or not isinstance(payload, str)
            or len(payload.encode("utf-8")) > 4096
            or row["payload_sha256"]
            != TaskRunStore._task_context_digest(
                run.scope, run.task_run_id, payload, sequence=sequence
            )
        ):
            raise RunStateCorruptError("Invalid durable task checkpoint binding")
        try:
            data = json.loads(payload)
        except ValueError:
            raise RunStateCorruptError("Invalid durable task checkpoint") from None
        return validate_adapter_input_checkpoint(data, sequence=sequence)

    def recovery_evidence(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        after: str = "",
        workspace_marker: WorkspacePublicationMarker | None = None,
    ) -> dict[str, JSONValue]:
        """Read one page of recorded evidence; never classify external effects as settled."""
        page_size = 50
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            if run.state != RunState.RECOVERY_REQUIRED:
                raise LookupError("Recovery evidence unavailable")
            recovery = conn.execute(
                "SELECT reason_code, prior_state, occurred_at FROM run_transitions "
                "WHERE task_run_id=? AND version=?",
                (task_run_id, run.version),
            ).fetchone()
            try:
                submission = self._read_submission(conn, run)
            except LookupError:
                submission = None
            rows = conn.execute(
                "SELECT o.operation_id, o.tool_attempt_id, o.run_attempt_id, o.run_version, "
                "o.request_path, o.created_at, t.state AS admission_state, "
                "e.result_id, e.exit_code, e.timed_out, e.capture_error, e.captured_at, "
                "e.stdout_seen, e.stderr_seen, e.stdout_eof, e.stderr_eof, "
                "e.published_cleanup_warning, e.published_snapshot_sha256, "
                "length(e.stdout) AS stdout_retained, length(e.stderr) AS stderr_retained "
                "FROM tool_operations o "
                "LEFT JOIN run_transitions t ON t.task_run_id=o.task_run_id "
                "AND t.version=o.run_version "
                "LEFT JOIN tool_observations e ON e.operation_id=o.operation_id "
                "WHERE o.task_run_id=? AND o.operation_id>? "
                "ORDER BY o.operation_id LIMIT ?",
                (task_run_id, after, page_size + 1),
            ).fetchall()
            operations: list[dict[str, JSONValue]] = []
            for row in rows[:page_size]:
                if (
                    row["run_attempt_id"] != run.attempt_id
                    or row["admission_state"] != RunState.RUNNING
                ):
                    raise RuntimeError("Stored recovery operation binding is invalid")
                observation: dict[str, JSONValue] | None = None
                if row["result_id"] is not None:
                    observation = {
                        "result_id": row["result_id"],
                        "exit_code": row["exit_code"],
                        "timed_out": bool(row["timed_out"]),
                        "capture_error": row["capture_error"],
                        "captured_at": row["captured_at"],
                        "stdout_bytes_seen": row["stdout_seen"],
                        "stdout_bytes_retained": row["stdout_retained"],
                        "stdout_eof": bool(row["stdout_eof"]),
                        "stderr_bytes_seen": row["stderr_seen"],
                        "stderr_bytes_retained": row["stderr_retained"],
                        "stderr_eof": bool(row["stderr_eof"]),
                        "stdout_complete": bool(row["stdout_eof"])
                        and row["stdout_seen"] == row["stdout_retained"],
                        "stderr_complete": bool(row["stderr_eof"])
                        and row["stderr_seen"] == row["stderr_retained"],
                    }
                publication = self._read_publication(
                    row["published_cleanup_warning"], row["published_snapshot_sha256"]
                )
                matching_marker = (
                    workspace_marker
                    if workspace_marker is not None
                    and workspace_marker.operation_id == row["operation_id"]
                    and workspace_marker.tool_attempt_id == row["tool_attempt_id"]
                    else None
                )
                digest = publication.snapshot_sha256 if publication is not None else None
                digest_source = "observation" if digest is not None else None
                if digest is None and matching_marker is not None:
                    digest = matching_marker.snapshot_sha256
                    if digest is not None:
                        digest_source = "workspace_root_marker"
                operations.append(
                    {
                        "operation_id": row["operation_id"],
                        "tool_attempt_id": row["tool_attempt_id"],
                        "run_version": row["run_version"],
                        "request_path": row["request_path"],
                        "created_at": row["created_at"],
                        "observation": observation,
                        "publication": (
                            "published"
                            if publication is not None or matching_marker is not None
                            else "unknown"
                        ),
                        "publication_source": (
                            "observation"
                            if publication is not None
                            else "workspace_root_marker"
                            if matching_marker is not None
                            else None
                        ),
                        "publication_snapshot_sha256": digest,
                        "publication_snapshot_source": digest_source,
                        "publication_cleanup_warning": (
                            publication.cleanup_warning if publication is not None else None
                        ),
                    }
                )
            dispatch_evidence, dispatch_truncated = self._dispatch_evidence_page(
                conn, scope.principal_id, task_run_id, 128
            )
            capsule = self._read_task_context(conn, run)
            return {
                "provider_budget": self._provider_budget_status(conn, scope, task_run_id),
                "dispatch_evidence": list(dispatch_evidence),
                "dispatch_evidence_truncated": dispatch_truncated,
                "context_checkpoint": self._latest_task_checkpoint(conn, run),
                "task_context": capsule.summary()
                if capsule is not None
                else {
                    "complete": False,
                    "source": "legacy_unknown",
                    "gaps": ["not_recorded"],
                    "execution_history": "separate_evidence_required",
                },
                "task_id": run.task_id,
                "task_revision": run.task_revision,
                "task_run_id": run.task_run_id,
                "attempt_id": run.attempt_id,
                "run_version": run.version,
                "state": run.state.value,
                "recovery_reason": recovery["reason_code"],
                "recovery_prior_state": recovery["prior_state"],
                "recovery_occurred_at": recovery["occurred_at"],
                "external_effects": "unreconciled",
                "submission": (
                    {
                        "submission_id": submission.submission_id,
                        "version": submission.version,
                        "kind": submission.report.kind.value,
                        "content_digest": submission.content_digest,
                        "has_failure": submission.report.failure_code is not None,
                    }
                    if submission is not None
                    else None
                ),
                "operations": operations,
                "next_cursor": rows[page_size - 1]["operation_id"]
                if len(rows) > page_size
                else None,
            }

    def get(self, scope: RunScope, task_run_id: str) -> TaskRun:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            return self._record(scope, self._owned_row(conn, scope, task_run_id))

    def events(self, scope: RunScope, task_run_id: str) -> tuple[RunTransition, ...]:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            _, history = self._owned_history(conn, scope, task_run_id)
            return tuple(self._event(row) for row in history)

    @staticmethod
    def _event(row: sqlite3.Row) -> RunTransition:
        return RunTransition(
            version=row["version"],
            prior_state=RunState(row["prior_state"]) if row["prior_state"] else None,
            state=RunState(row["state"]),
            authority=TransitionAuthority(row["authority"]),
            reason_code=row["reason_code"],
            occurred_at=row["occurred_at"],
            submission_id=row["submission_id"],
        )

    # E05-T04: durable operating state. Every fact is appended as a new version of
    # its kind (immutable triggers make history append-only), bounded in size and
    # read back under the same RunScope with its digest verified.
    def record_policy(self, scope: RunScope, task_run_id: str, policy: RunPolicyState) -> int:
        return self._append_run_state(scope, task_run_id, "policy", policy.to_payload())

    def record_continuation(
        self, scope: RunScope, task_run_id: str, continuation: RunContinuationState
    ) -> int:
        return self._append_run_state(scope, task_run_id, "continuation", continuation.to_payload())

    def claim_pause(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        continuation: RunContinuationState,
        approval: ApprovalGrantExpectation,
        grant_id: str | None = None,
    ) -> bool:
        """Append the claimed pause only if it is still the record just read.

        A resume must never start twice: two processes that read the same pause
        both try to claim it, and exactly one wins. The claim is a compare-and-
        swap on the record's own revision inside one transaction, so a loser
        writes nothing and refuses before dispatching.
        """
        text = canonical_json(continuation.to_payload())
        if len(text.encode("utf-8")) > MAX_RUN_STATE_PAYLOAD_BYTES:
            raise RunStateCorruptError(f"запись RunState больше {MAX_RUN_STATE_PAYLOAD_BYTES} байт")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._owned_row(conn, scope, task_run_id)
            current = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM run_state_records "
                "WHERE task_run_id = ? AND kind = 'continuation'",
                (task_run_id,),
            ).fetchone()[0]
            current_version = _stored_continuation_version(
                current, "run_state_records.continuation.version"
            )
            if current_version != expected_version:
                return False
            if (
                conn.execute(
                    "SELECT 1 FROM run_stop_requests WHERE principal_id = ? AND run_id = ?",
                    (scope.principal_id, task_run_id),
                ).fetchone()
                is not None
            ):
                raise RunTargetsUnreconciledError()
            if not self._run_targets_reconciled(conn, scope, task_run_id):
                raise RunTargetsUnreconciledError()
            self._consume_approval_grant(
                conn,
                scope,
                task_run_id,
                expectation=approval,
                expected_continuation_version=expected_version,
                grant_id=grant_id,
                now=datetime.now(UTC),
            )
            conn.execute(
                "INSERT INTO run_state_records "
                "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
                "VALUES (?, 'continuation', ?, ?, ?, ?, ?)",
                (
                    task_run_id,
                    current_version + 1,
                    RUN_STATE_SCHEMA_VERSION,
                    text,
                    sha256_hex(text),
                    datetime.now(UTC).isoformat(),
                ),
            )
            return True

    def record_postconditions(
        self, scope: RunScope, task_run_id: str, records: Sequence[RunPostconditionRecord]
    ) -> int:
        payload: dict[str, object] = {
            "refs": self._bounded_list(
                [record.to_payload() for record in records], "postconditions"
            )
        }
        return self._append_run_state(scope, task_run_id, "postconditions", payload)

    def record_pause_with_grant(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        continuation: RunContinuationState,
        approval: RunApprovalState,
        grant: ApprovalGrant | None = None,
    ) -> int:
        """Write the replayable pause, its approval and its grant atomically.

        A continuation that names a pending operation is not a useful pause
        without the one-time grant that authorizes its resume. Writing them in
        separate transactions creates a pause that looks resumable but can
        never be authorized after a failed grant write. This method commits all
        three facts or none; the grant revision is assigned from the same
        transaction that wrote the continuation.
        """
        text = canonical_json(continuation.to_payload())
        approval_payload: dict[str, object] = {
            "entries": [approval.to_payload()],
        }
        approval_text = canonical_json(approval_payload)
        for payload in (text, approval_text):
            if len(payload.encode("utf-8")) > MAX_RUN_STATE_PAYLOAD_BYTES:
                raise RunStateCorruptError(
                    f"запись RunState больше {MAX_RUN_STATE_PAYLOAD_BYTES} байт"
                )
        if grant is not None and grant.task_run_id != task_run_id:
            raise ValueError("Approval grant names a different run")
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run_row = self._owned_row(conn, scope, task_run_id)
            existing = conn.execute(
                "SELECT MAX(version) FROM run_state_records "
                "WHERE task_run_id = ? AND kind = 'continuation'",
                (task_run_id,),
            ).fetchone()[0]
            version = (
                1
                if existing is None
                else _stored_continuation_version(
                    existing, "run_state_records.continuation.version"
                )
                + 1
            )
            conn.execute(
                "INSERT INTO run_state_records "
                "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
                "VALUES (?, 'continuation', ?, ?, ?, ?, ?)",
                (
                    task_run_id,
                    version,
                    RUN_STATE_SCHEMA_VERSION,
                    text,
                    sha256_hex(text),
                    now,
                ),
            )
            approval_version = conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM run_state_records "
                "WHERE task_run_id = ? AND kind = 'approvals'",
                (task_run_id,),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO run_state_records "
                "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
                "VALUES (?, 'approvals', ?, ?, ?, ?, ?)",
                (
                    task_run_id,
                    approval_version,
                    RUN_STATE_SCHEMA_VERSION,
                    approval_text,
                    sha256_hex(approval_text),
                    now,
                ),
            )
            conn.execute(
                "UPDATE run_approval_grants SET revoked_at = ? "
                "WHERE principal_id = ? AND session_id = ? AND task_run_id = ? "
                "AND consumed_at IS NULL AND revoked_at IS NULL",
                (now, scope.principal_id, scope.session_id, task_run_id),
            )
            if grant is not None:
                stored_grant = replace(grant, continuation_version=version)
                if stored_grant.attempt_id != run_row["attempt_id"]:
                    raise ValueError("Approval grant names a different run attempt")
                conn.execute(
                    "INSERT INTO run_approval_grants "
                    "(grant_id, principal_id, session_id, task_run_id, attempt_id, call_id, tool, "
                    "subject_digest, request_sha256, continuation_version, policy_sha256, "
                    "required_categories, issued_at, expires_at, consumed_at, revoked_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                    (
                        stored_grant.grant_id,
                        scope.principal_id,
                        scope.session_id,
                        task_run_id,
                        stored_grant.attempt_id,
                        stored_grant.call_id,
                        stored_grant.tool,
                        stored_grant.subject_digest,
                        stored_grant.request_sha256,
                        stored_grant.continuation_version,
                        stored_grant.policy_sha256,
                        canonical_json(list(stored_grant.required_categories)),
                        stored_grant.issued_at,
                        stored_grant.expires_at,
                    ),
                )
            return version

    def record_approvals(
        self, scope: RunScope, task_run_id: str, approvals: Sequence[RunApprovalState]
    ) -> int:
        payload: dict[str, object] = {
            "entries": self._bounded_list([a.to_payload() for a in approvals], "approvals")
        }
        return self._append_run_state(scope, task_run_id, "approvals", payload)

    def record_approval_grant(
        self, scope: RunScope, task_run_id: str, grant: ApprovalGrant
    ) -> None:
        """Persist the one authority a restart resume may consume.

        A new pause of the same run revokes every earlier unconsumed grant in
        the same transaction: an answer for an older decision cannot fall
        through to a newer pause.
        """
        if not isinstance(grant, ApprovalGrant):
            raise TypeError("ApprovalGrant required")
        if grant.task_run_id != task_run_id:
            raise ValueError("Approval grant names a different run")
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run_row = self._owned_row(conn, scope, task_run_id)
            latest = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM run_state_records "
                "WHERE task_run_id = ? AND kind = 'continuation'",
                (task_run_id,),
            ).fetchone()[0]
            _stored_continuation_version(latest, "run_state_records.continuation.version")
            if latest != grant.continuation_version:
                raise ValueError("Approval grant does not name the current pause")
            if grant.attempt_id != run_row["attempt_id"]:
                raise ValueError("Approval grant names a different run attempt")
            conn.execute(
                "UPDATE run_approval_grants SET revoked_at = ? "
                "WHERE principal_id = ? AND session_id = ? AND task_run_id = ? "
                "AND consumed_at IS NULL AND revoked_at IS NULL",
                (now, scope.principal_id, scope.session_id, task_run_id),
            )
            conn.execute(
                "INSERT INTO run_approval_grants "
                "(grant_id, principal_id, session_id, task_run_id, attempt_id, call_id, tool, "
                "subject_digest, request_sha256, continuation_version, policy_sha256, "
                "required_categories, issued_at, expires_at, consumed_at, revoked_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                (
                    grant.grant_id,
                    scope.principal_id,
                    scope.session_id,
                    task_run_id,
                    run_row["attempt_id"],
                    grant.call_id,
                    grant.tool,
                    grant.subject_digest,
                    grant.request_sha256,
                    grant.continuation_version,
                    grant.policy_sha256,
                    canonical_json(list(grant.required_categories)),
                    grant.issued_at,
                    grant.expires_at,
                ),
            )

    def approval_grant(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        continuation_version: int | None = None,
        grant_id: str | None = None,
    ) -> ApprovalGrant | None:
        """Read one grant in the run's scope without consuming it."""
        if (continuation_version is None) == (grant_id is None):
            raise ValueError("Name exactly one approval grant")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._owned_row(conn, scope, task_run_id)
            if grant_id is not None:
                row = conn.execute(
                    "SELECT * FROM run_approval_grants WHERE principal_id = ? "
                    "AND session_id = ? AND task_run_id = ? AND grant_id = ?",
                    (scope.principal_id, scope.session_id, task_run_id, grant_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM run_approval_grants WHERE principal_id = ? "
                    "AND session_id = ? AND task_run_id = ? AND continuation_version = ?",
                    (
                        scope.principal_id,
                        scope.session_id,
                        task_run_id,
                        continuation_version,
                    ),
                ).fetchone()
        if row is None:
            return None
        return _approval_grant_from_row(row)

    def revoke_approval_grant(self, scope: RunScope, task_run_id: str, grant_id: str) -> bool:
        """Revoke an unconsumed grant; a consumed, claimed or missing grant changes nothing.

        The pause claim state and the revoke share one IMMEDIATE transaction:
        either this revoke commits while the pause is unclaimed (so a later
        claim sees the revoked grant and refuses), or the pause is already
        claimed and nothing is revoked (the grant was consumed by the claim).
        """
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._owned_row(conn, scope, task_run_id)
            state = self._operating_state(self._latest_records(conn, task_run_id))
            if state.continuation is not None and state.continuation.claimed:
                return False
            cursor = conn.execute(
                "UPDATE run_approval_grants SET revoked_at = ? "
                "WHERE principal_id = ? AND session_id = ? AND task_run_id = ? "
                "AND grant_id = ? AND consumed_at IS NULL AND revoked_at IS NULL",
                (now, scope.principal_id, scope.session_id, task_run_id, grant_id),
            )
            return cursor.rowcount == 1

    def settle_rejected_auto_pause(self, scope: RunScope, task_run_id: str) -> TaskRun:
        """Close only a fenced, rejected Auto pause; never accept its effects.

        The HTTP decision CAS and existing revoke-first rejection writer are
        already complete. Recheck their durable evidence and close the Run
        with the cancellation outcome in one transaction. A claimed pause,
        unresolved STOP, or another lifecycle owner must not be overwritten.
        A repeated settlement is read-only.
        """
        from core.run_outcome import run_outcome_from_state

        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            mode = conn.execute(
                "SELECT mode FROM task_revisions WHERE task_id=? AND revision=?",
                (run.task_id, run.task_revision),
            ).fetchone()[0]
            state = self._operating_state(self._latest_records(conn, task_run_id))
            pause = state.continuation
            if (
                mode != "auto"
                or pause is None
                or pause.history_only
                or pause.claimed
                or pause.pending_subject is None
                or pause.pending_subject.kind != "approval"
                or not state.approvals
                or state.approvals[-1].subject != pause.pending_subject
                or state.approvals[-1].decision != "rejected"
            ):
                raise RunConflictError("Exact rejected Auto pause required")
            rows = conn.execute(
                "SELECT * FROM run_approval_grants WHERE principal_id=? AND session_id=? "
                "AND task_run_id=?",
                (scope.principal_id, scope.session_id, task_run_id),
            ).fetchall()
            for row in rows:
                grant = _approval_grant_from_row(row)
                if (
                    grant.attempt_id != run.attempt_id
                    or (grant.revoked_at is None and grant.consumed_at is None)
                    or (
                        grant.continuation_version == state.continuation_version
                        and (
                            grant.consumed_at is not None
                            or grant.subject_digest != pause.pending_subject.digest
                            or grant.tool != pause.pending_subject.subject_id
                        )
                    )
                ):
                    raise RunConflictError("Auto pause is not fenced")
            if run.state == RunState.ABORTED:
                # Only this exact authority is an idempotent rejection. A
                # different terminal owner (for example STOP) stays untouched
                # and must not be projected as a successful approval reject.
                transition = conn.execute(
                    "SELECT authority, reason_code FROM run_transitions "
                    "WHERE task_run_id=? AND version=?",
                    (task_run_id, run.version),
                ).fetchone()
                if (
                    transition is not None
                    and transition["authority"] == TransitionAuthority.USER
                    and transition["reason_code"] == "auto_approval_rejected"
                ):
                    return run
                raise RunConflictError("Another terminal owner settled this Run")
            if run.state not in {RunState.RUNNING, RunState.RECOVERY_REQUIRED}:
                raise RunConflictError("Auto pause lifecycle is not rejectable")
            # Rejection is not STOP. Do not claim settled processes on the basis
            # of a revoked approval, or race a durably requested STOP.
            if conn.execute(
                "SELECT 1 FROM run_stop_requests WHERE principal_id=? AND run_id=?",
                (scope.principal_id, task_run_id),
            ).fetchone() is not None or not self._run_targets_reconciled(conn, scope, task_run_id):
                raise RunConflictError("Run requires separate STOP/target reconciliation")
            # A restored target is fit to resume, not proof it stopped. A
            # paused approval may coexist with a previously launched process.
            for ref in state.processes:
                if (
                    conn.execute(
                        "SELECT 1 FROM run_target_settlements WHERE handle_id=? AND generation=? "
                        "AND principal_id=? AND session_id=? AND task_run_id=? AND process_id=? "
                        "AND action='terminate' AND resolution='terminated_confirmed'",
                        (
                            ref.handle_id,
                            ref.generation,
                            scope.principal_id,
                            scope.session_id,
                            task_run_id,
                            ref.process_id,
                        ),
                    ).fetchone()
                    is None
                ):
                    raise RunConflictError("Run process termination is not confirmed")
            if state.outcome is not None and state.outcome.phase == "terminal":
                if state.outcome.terminal_reason != "cancelled":
                    raise RunConflictError("Another terminal outcome owns this Run")
            else:
                # Restart or interruption may leave no Agent-local cancellation
                # outcome. Prior calls and incomplete effect evidence are kept
                # conservative; rejection is never successful verification.
                outcome = RunOutcomeState(
                    phase="terminal",
                    terminal_reason="cancelled",
                    disposition="none",
                    verification_outcome="unknown",
                    verification_source="auto_approval_rejected",
                    state_changing=bool(
                        pause.prior_effects
                        or pause.prior_state_changing
                        or pause.tool_calls_used
                        or pause.operation_ids
                        or pause.observation_ids
                        or state.processes
                        or not pause.file_effects_complete
                        or (state.outcome is not None and state.outcome.state_changing)
                    ),
                    accepted_by=None,
                )
                run_outcome_from_state(outcome)
                self._append_run_state_in_transaction(
                    conn, task_run_id, "outcome", outcome.to_payload(), now=now
                )
            return self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=run.version,
                state=RunState.ABORTED,
                authority=TransitionAuthority.USER,
                reason_code="auto_approval_rejected",
                now=now,
            )

    def _consume_approval_grant(
        self,
        conn: sqlite3.Connection,
        scope: RunScope,
        task_run_id: str,
        *,
        expectation: ApprovalGrantExpectation,
        expected_continuation_version: int,
        grant_id: str | None,
        now: datetime,
    ) -> None:
        if expectation.continuation_version != expected_continuation_version:
            raise ApprovalGrantRefusedError("approval_grant_mismatch")
        if grant_id is not None:
            rows = conn.execute(
                "SELECT * FROM run_approval_grants WHERE principal_id = ? "
                "AND session_id = ? AND task_run_id = ? AND grant_id = ?",
                (scope.principal_id, scope.session_id, task_run_id, grant_id),
            ).fetchall()
        else:
            # Do not filter by continuation_version in SQL: a damaged version
            # must fail as corrupt state, not look like a missing grant.
            rows = conn.execute(
                "SELECT * FROM run_approval_grants WHERE principal_id = ? "
                "AND session_id = ? AND task_run_id = ?",
                (scope.principal_id, scope.session_id, task_run_id),
            ).fetchall()
        if not rows:
            raise ApprovalGrantRefusedError("approval_grant_unavailable")
        grants = [_approval_grant_from_row(row) for row in rows]
        run_row = conn.execute(
            "SELECT attempt_id FROM task_runs WHERE task_run_id = ?",
            (task_run_id,),
        ).fetchone()
        if run_row is None:  # pragma: no cover - _owned_row already proved it
            raise ApprovalGrantRefusedError("approval_grant_unavailable")
        for grant in grants:
            if (
                grant.attempt_id != run_row["attempt_id"]
                or grant.attempt_id != expectation.attempt_id
            ):
                raise ApprovalGrantRefusedError("approval_grant_mismatch")
        if grant_id is None:
            matches = [
                grant
                for grant in grants
                if grant.continuation_version == expectation.continuation_version
            ]
            if not matches:
                raise ApprovalGrantRefusedError("approval_grant_unavailable")
            grant = matches[0]
        else:
            grant = grants[0]
        if grant.consumed_at is not None:
            raise ApprovalGrantRefusedError("approval_grant_consumed")
        if grant.revoked_at is not None:
            raise ApprovalGrantRefusedError("approval_grant_revoked")
        expires_at = _grant_timestamp(grant.expires_at, "expires_at")
        if now >= expires_at:
            raise ApprovalGrantRefusedError("approval_grant_expired")
        if (
            grant.continuation_version != expectation.continuation_version
            or grant.call_id != expectation.call_id
            or grant.tool != expectation.tool
            or grant.subject_digest != expectation.subject_digest
            or grant.request_sha256 != expectation.request_sha256
            or grant.policy_sha256 != expectation.policy_sha256
            or grant.required_categories != expectation.required_categories
        ):
            raise ApprovalGrantRefusedError("approval_grant_mismatch")
        cursor = conn.execute(
            "UPDATE run_approval_grants SET consumed_at = ? "
            "WHERE principal_id = ? AND session_id = ? AND task_run_id = ? "
            "AND grant_id = ? AND consumed_at IS NULL AND revoked_at IS NULL",
            (now.isoformat(), scope.principal_id, scope.session_id, task_run_id, grant.grant_id),
        )
        if cursor.rowcount != 1:
            raise ApprovalGrantRefusedError("approval_grant_consumed")

    def record_processes(
        self, scope: RunScope, task_run_id: str, refs: Sequence[RunProcessRef]
    ) -> int:
        payload: dict[str, object] = {
            "refs": self._bounded_list([ref.to_payload() for ref in refs], "processes")
        }
        return self._append_run_state(scope, task_run_id, "processes", payload)

    def record_process_reference(
        self, scope: RunScope, task_run_id: str, ref: RunProcessRef
    ) -> int:
        """Append one process reference to the run's ``processes`` record.

        Only the stable ``process_id`` and its owner are stored here. Process
        state, identity and output stay in ``WorkspaceProcessRegistry``. A
        repeated reference is idempotent and appends nothing.
        """
        if not isinstance(ref, RunProcessRef):
            raise RunStateCorruptError("process reference must be RunProcessRef")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._owned_row(conn, scope, task_run_id)
            row = conn.execute(
                "SELECT version, kind, schema_version, payload, payload_sha256 "
                "FROM run_state_records WHERE task_run_id = ? AND kind = 'processes' "
                "ORDER BY version DESC LIMIT 1",
                (task_run_id,),
            ).fetchone()
            existing: list[RunProcessRef] = []
            current_version = 0
            if row is not None:
                current_version = int(row["version"])
                payload_existing = self._verified_payload(row)
                existing = [
                    RunProcessRef.from_payload(item)
                    for item in self._record_items(payload_existing, "refs", "processes")
                ]
            if any(
                item.process_id == ref.process_id and item.owner == ref.owner for item in existing
            ):
                return current_version
            refs = [*existing, ref]
            payload: dict[str, object] = {
                "refs": self._bounded_list([item.to_payload() for item in refs], "processes")
            }
            text = canonical_json(payload)
            if len(text.encode("utf-8")) > MAX_RUN_STATE_PAYLOAD_BYTES:
                raise RunStateCorruptError(
                    f"запись RunState больше {MAX_RUN_STATE_PAYLOAD_BYTES} байт"
                )
            version = current_version + 1
            conn.execute(
                "INSERT INTO run_state_records "
                "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
                "VALUES (?, 'processes', ?, ?, ?, ?, ?)",
                (
                    task_run_id,
                    version,
                    RUN_STATE_SCHEMA_VERSION,
                    text,
                    sha256_hex(text),
                    datetime.now(UTC).isoformat(),
                ),
            )
            return version

    def _process_bindings_conn(
        self, conn: sqlite3.Connection
    ) -> tuple[AuthoritativeProcessBinding, ...]:
        rows = conn.execute(
            "SELECT r.task_run_id, t.principal_id, t.session_id, "
            "s.kind, s.version, s.schema_version, s.payload, s.payload_sha256 "
            "FROM task_runs r JOIN task_revisions t "
            "ON t.task_id = r.task_id AND t.revision = r.task_revision "
            "JOIN run_state_records s ON s.task_run_id = r.task_run_id "
            "AND s.kind = 'processes' "
            "JOIN (SELECT task_run_id, kind, MAX(version) AS version "
            "FROM run_state_records WHERE kind = 'processes' "
            "GROUP BY task_run_id, kind) m "
            "ON m.task_run_id = s.task_run_id AND m.version = s.version "
            "ORDER BY r.task_run_id"
        ).fetchall()
        bindings: list[AuthoritativeProcessBinding] = []
        for row in rows:
            scope = RunScope(row["principal_id"], row["session_id"])
            payload = self._verified_payload(row)
            for item in self._record_items(payload, "refs", "processes"):
                ref = RunProcessRef.from_payload(item)
                if ref.handle_id is not None and ref.generation is not None:
                    bindings.append(AuthoritativeProcessBinding(scope, row["task_run_id"], ref))
        return tuple(bindings)

    def process_bindings(self) -> tuple[AuthoritativeProcessBinding, ...]:
        """Durable run-owned process bindings: the only restart authority."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            return self._process_bindings_conn(conn)

    @staticmethod
    def _target_settlement_from_row(row: sqlite3.Row) -> TargetSettlement:
        try:
            action = ReconcileAction(row["action"])
            resolution = TargetResolution(row["resolution"])
        except ValueError as exc:
            raise RunStateCorruptError("target_settlement: повреждённое значение") from exc
        for field in ("handle_id", "evidence", "recorded_at"):
            value = row[field]
            if not isinstance(value, str):
                raise RunStateCorruptError(f"target_settlement.{field}: ожидалась строка")
        generation = row["generation"]
        if type(generation) is not int or generation < 1:
            raise RunStateCorruptError("target_settlement.generation: ожидалось целое >= 1")
        optional = ("process_id", "principal_id", "session_id", "task_run_id")
        for field in optional:
            value = row[field]
            if value is not None and not isinstance(value, str):
                raise RunStateCorruptError(f"target_settlement.{field}: ожидалась строка или null")
        return TargetSettlement(
            handle_id=row["handle_id"],
            generation=generation,
            action=action,
            resolution=resolution,
            evidence=row["evidence"],
            process_id=row["process_id"],
            principal_id=row["principal_id"],
            session_id=row["session_id"],
            task_run_id=row["task_run_id"],
            recorded_at=row["recorded_at"],
        )

    def reconcile_restart_targets(
        self,
        live_handles: object,
        confirmations: Mapping[tuple[str, int], str] | None = None,
    ) -> tuple[TargetSettlement, ...]:
        """Reconcile broker live handles with durable RunState bindings.

        Ownership comes only from the durable ``processes`` records of runs.
        A handle is restored only when its ``(handle_id, generation)`` matches
        such a record; every other handle is terminated, and its settlement is
        recorded separately only with confirmed evidence. ``unconfirmed`` rows
        remain and block the run until a repeat call supplies evidence.
        """
        if confirmations is None:
            confirmations = {}
        if not isinstance(confirmations, Mapping):
            raise RunTargetError("invalid_confirmations")
        checked_confirmations: dict[tuple[str, int], str | None] = {}
        for key, evidence in confirmations.items():
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or not isinstance(key[0], str)
                or not key[0]
                or type(key[1]) is not int
                or key[1] < 1
            ):
                raise RunTargetError("invalid_confirmations")
            checked_confirmations[key] = (
                None if evidence in (None, "") else validate_target_evidence(evidence)
            )
        if isinstance(live_handles, (str, bytes)) or not isinstance(live_handles, Iterable):
            raise RunTargetError("malformed_handle", "live handles must be an iterable of objects")
        handles = tuple(live_handles)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            bindings = self._process_bindings_conn(conn)
            actions = plan_restart_targets(handles, bindings)
            terminate_keys = {
                (action.handle_id, action.generation)
                for action in actions
                if action.action is ReconcileAction.TERMINATE
            }
            unknown = sorted(set(checked_confirmations) - terminate_keys)
            if unknown:
                raise RunTargetError(
                    "unknown_confirmation",
                    "confirmation names a handle that is not being terminated",
                )
            now = datetime.now(UTC).isoformat()
            results: list[TargetSettlement] = []
            for action in actions:
                if action.action is ReconcileAction.RESTORE:
                    resolution = TargetResolution.RESTORED
                    draft_evidence = ""
                else:
                    confirmed = checked_confirmations.get((action.handle_id, action.generation))
                    if confirmed is None:
                        resolution = TargetResolution.UNCONFIRMED
                        draft_evidence = ""
                    else:
                        resolution = TargetResolution.TERMINATED_CONFIRMED
                        draft_evidence = confirmed
                draft = TargetSettlement(
                    handle_id=action.handle_id,
                    generation=action.generation,
                    action=action.action,
                    resolution=resolution,
                    evidence=draft_evidence,
                    process_id=action.process_id,
                    principal_id=action.principal_id,
                    session_id=action.session_id,
                    task_run_id=action.task_run_id,
                    recorded_at=now,
                )
                conn.execute(
                    "INSERT INTO run_target_reconciliations "
                    "(handle_id, generation, action, resolution, evidence, process_id, "
                    "principal_id, session_id, task_run_id, recorded_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        draft.handle_id,
                        draft.generation,
                        draft.action.value,
                        draft.resolution.value,
                        draft.evidence,
                        draft.process_id,
                        draft.principal_id,
                        draft.session_id,
                        draft.task_run_id,
                        draft.recorded_at,
                    ),
                )
                existing_row = conn.execute(
                    "SELECT * FROM run_target_settlements WHERE handle_id = ? AND generation = ?",
                    (draft.handle_id, draft.generation),
                ).fetchone()
                if existing_row is not None:
                    existing = self._target_settlement_from_row(existing_row)
                    if (
                        existing.action is draft.action
                        and existing.resolution is draft.resolution
                        and existing.evidence == draft.evidence
                        and existing.process_id == draft.process_id
                        and existing.principal_id == draft.principal_id
                        and existing.session_id == draft.session_id
                        and existing.task_run_id == draft.task_run_id
                    ):
                        results.append(existing)
                        continue
                    same_identity = (
                        existing.process_id == draft.process_id
                        and existing.principal_id == draft.principal_id
                        and existing.session_id == draft.session_id
                        and existing.task_run_id == draft.task_run_id
                    )
                    if (
                        existing.resolution is TargetResolution.TERMINATED_CONFIRMED
                        and draft.resolution is TargetResolution.UNCONFIRMED
                        and existing.action is draft.action
                        and same_identity
                    ):
                        # Confirmed settlement is sticky: a repeat reconciliation
                        # without new evidence does not downgrade it.
                        results.append(existing)
                        continue
                    if (
                        existing.resolution is TargetResolution.RESTORED
                        and draft.resolution is TargetResolution.UNCONFIRMED
                        and draft.action is ReconcileAction.TERMINATE
                        and same_identity
                    ):
                        # Keep the historical restored settlement, but the
                        # current reconciliation row above is unconfirmed: the
                        # resume gate uses the latest reconciliation result, so
                        # a past restore alone no longer allows resume.
                        results.append(draft)
                        continue
                    if (
                        existing.resolution
                        in {TargetResolution.UNCONFIRMED, TargetResolution.RESTORED}
                        and draft.resolution is TargetResolution.TERMINATED_CONFIRMED
                        and draft.action is ReconcileAction.TERMINATE
                        and same_identity
                    ):
                        conn.execute(
                            "UPDATE run_target_settlements "
                            "SET action = ?, resolution = ?, evidence = ?, recorded_at = ? "
                            "WHERE handle_id = ? AND generation = ? "
                            "AND resolution IN ('unconfirmed', 'restored')",
                            (
                                ReconcileAction.TERMINATE.value,
                                draft.resolution.value,
                                draft.evidence,
                                now,
                                draft.handle_id,
                                draft.generation,
                            ),
                        )
                        updated = conn.execute(
                            "SELECT * FROM run_target_settlements "
                            "WHERE handle_id = ? AND generation = ?",
                            (draft.handle_id, draft.generation),
                        ).fetchone()
                        results.append(self._target_settlement_from_row(updated))
                        continue
                    raise RunTargetSettlementConflictError(
                        "target_settlement_conflict",
                        "a final target settlement already exists with another meaning",
                    )
                conn.execute(
                    "INSERT INTO run_target_settlements "
                    "(handle_id, generation, action, resolution, evidence, process_id, "
                    "principal_id, session_id, task_run_id, recorded_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        draft.handle_id,
                        draft.generation,
                        draft.action.value,
                        draft.resolution.value,
                        draft.evidence,
                        draft.process_id,
                        draft.principal_id,
                        draft.session_id,
                        draft.task_run_id,
                        draft.recorded_at,
                    ),
                )
                results.append(draft)
            return tuple(results)

    def unresolved_target_settlements(self) -> tuple[TargetSettlement, ...]:
        """Targets whose latest reconciliation is unconfirmed and not finally terminated."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            rows = conn.execute(
                "SELECT rec.* FROM run_target_reconciliations rec "
                "WHERE rec.resolution = 'unconfirmed' AND rec.reconciliation_id = ("
                "SELECT MAX(r2.reconciliation_id) FROM run_target_reconciliations r2 "
                "WHERE r2.handle_id = rec.handle_id AND r2.generation = rec.generation) "
                "AND NOT EXISTS (SELECT 1 FROM run_target_settlements s "
                "WHERE s.handle_id = rec.handle_id AND s.generation = rec.generation "
                "AND s.action = 'terminate' AND s.resolution = 'terminated_confirmed') "
                "ORDER BY rec.handle_id, rec.generation"
            ).fetchall()
            return tuple(self._target_settlement_from_row(row) for row in rows)

    def target_reconciliation_history(self) -> tuple[TargetSettlement, ...]:
        """Append-only history of every reconciliation outcome, oldest first."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            rows = conn.execute(
                "SELECT * FROM run_target_reconciliations ORDER BY reconciliation_id"
            ).fetchall()
            return tuple(self._target_settlement_from_row(row) for row in rows)

    def target_settlement(self, handle_id: str, generation: int) -> TargetSettlement | None:
        """Stored settlement row for one target, including historical restored."""
        if not isinstance(handle_id, str) or not handle_id:
            raise RunTargetError("malformed_handle", "handle_id is required")
        if type(generation) is not int or generation < 1:
            raise RunTargetError("malformed_handle", "generation must be a positive int")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT * FROM run_target_settlements WHERE handle_id = ? AND generation = ?",
                (handle_id, generation),
            ).fetchone()
            return None if row is None else self._target_settlement_from_row(row)

    def _latest_process_refs(
        self, conn: sqlite3.Connection, task_run_id: str
    ) -> tuple[RunProcessRef, ...]:
        row = conn.execute(
            "SELECT kind, version, schema_version, payload, payload_sha256 "
            "FROM run_state_records WHERE task_run_id = ? AND kind = 'processes' "
            "ORDER BY version DESC LIMIT 1",
            (task_run_id,),
        ).fetchone()
        if row is None:
            return ()
        payload = self._verified_payload(row)
        return tuple(
            RunProcessRef.from_payload(item)
            for item in self._record_items(payload, "refs", "processes")
        )

    def _run_targets_reconciled(
        self, conn: sqlite3.Connection, scope: RunScope, task_run_id: str
    ) -> bool:
        if self._pending_tool_dispatch(conn, scope.principal_id, task_run_id) is not None:
            return False
        if self._provider_budget_status(conn, scope, task_run_id).get("pending_attempts", 0):
            return False
        current_unconfirmed = conn.execute(
            "SELECT 1 FROM run_target_reconciliations rec "
            "WHERE rec.principal_id = ? AND rec.session_id = ? AND rec.task_run_id = ? "
            "AND rec.resolution = 'unconfirmed' AND rec.reconciliation_id = ("
            "SELECT MAX(r2.reconciliation_id) FROM run_target_reconciliations r2 "
            "WHERE r2.handle_id = rec.handle_id AND r2.generation = rec.generation) "
            "AND NOT EXISTS (SELECT 1 FROM run_target_settlements s "
            "WHERE s.handle_id = rec.handle_id AND s.generation = rec.generation "
            "AND s.action = 'terminate' AND s.resolution = 'terminated_confirmed') "
            "LIMIT 1",
            (scope.principal_id, scope.session_id, task_run_id),
        ).fetchone()
        if current_unconfirmed is not None:
            return False
        for ref in self._latest_process_refs(conn, task_run_id):
            if ref.handle_id is None or ref.generation is None:
                return False
            final = conn.execute(
                "SELECT 1 FROM run_target_settlements WHERE handle_id = ? "
                "AND generation = ? AND principal_id = ? AND session_id = ? "
                "AND task_run_id = ? AND process_id = ? "
                "AND action = 'terminate' AND resolution = 'terminated_confirmed'",
                (
                    ref.handle_id,
                    ref.generation,
                    scope.principal_id,
                    scope.session_id,
                    task_run_id,
                    ref.process_id,
                ),
            ).fetchone()
            if final is not None:
                # A confirmed termination stays settled for this run.
                continue
            latest = conn.execute(
                "SELECT * FROM run_target_reconciliations WHERE handle_id = ? "
                "AND generation = ? ORDER BY reconciliation_id DESC LIMIT 1",
                (ref.handle_id, ref.generation),
            ).fetchone()
            if latest is None:
                return False
            if latest["action"] != ReconcileAction.RESTORE.value or latest["resolution"] != (
                TargetResolution.RESTORED.value
            ):
                return False
            if (
                latest["principal_id"] != scope.principal_id
                or latest["session_id"] != scope.session_id
                or latest["task_run_id"] != task_run_id
                or latest["process_id"] != ref.process_id
            ):
                return False
        return True

    def run_targets_reconciled(self, scope: RunScope, task_run_id: str) -> bool:
        """True only when every recorded target of the run has a final settlement."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._owned_row(conn, scope, task_run_id)
            return self._run_targets_reconciled(conn, scope, task_run_id)

    def settle_live_ask_approval_rejection(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int | None,
        rejection_ref: str,
    ) -> TaskRun:
        """Abort a proved live Ask pause and record its typed cancellation.

        The live runtime owns proof of the exact pending decision and passes
        its version. A read-only retry (expected_version=None) may recognize
        only this same previously settled opaque decision/incarnation ref.
        No durable Ask continuation or authorization is created here.
        """
        from core.run_outcome import run_outcome_from_state

        if len(rejection_ref) != 64 or any(c not in "0123456789abcdef" for c in rejection_ref):
            raise ValueError("Invalid live Ask rejection ref")
        reason = "ask_approval_rejected_" + rejection_ref
        # Prior approved tools in this Run may already have changed
        # state; this settlement receives no prior-effect evidence, so
        # the durable fact stays conservative instead of claiming
        # state_changing=False after real effects.
        outcome = RunOutcomeState(
            "terminal", "cancelled", "none", "unknown", "user_rejected_live_ask", True, None
        )
        # Settlements written before this fix recorded False; an exact
        # retry of that same rejection still recognizes its receipt.
        legacy_outcome = replace(outcome, state_changing=False)
        run_outcome_from_state(outcome)
        text = canonical_json(outcome.to_payload())
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row, history = self._owned_history(conn, scope, task_run_id)
            current = self._record(scope, row)
            mode = conn.execute(
                "SELECT mode FROM task_revisions WHERE task_id=? AND revision=?",
                (current.task_id, current.task_revision),
            ).fetchone()[0]
            if mode != "ask":
                raise RunConflictError("Rejection does not belong to an Ask run")
            operating = self._operating_state(self._latest_records(conn, task_run_id))
            last = history[-1]
            if (
                current.state == RunState.ABORTED
                and last["reason_code"] == reason
                and last["authority"] == TransitionAuthority.USER
                and last["prior_state"] == RunState.RUNNING
                and operating.outcome in {outcome, legacy_outcome}
                and (expected_version is None or current.version == expected_version + 1)
            ):
                return current
            if (
                expected_version is None
                or current.state != RunState.RUNNING
                or current.version != expected_version
                or operating.outcome is not None
                or operating.continuation is not None
                or operating.approvals
                or operating.processes
            ):
                raise RunConflictError("Live Ask rejection is not proved on this version")
            # This is rejection of a live read-only continuation, not
            # STOP settlement. Never override an existing durable STOP,
            # process reconciliation, or another durable pause/grant.
            if (
                conn.execute(
                    "SELECT 1 FROM run_stop_requests WHERE principal_id=? AND run_id=?",
                    (scope.principal_id, task_run_id),
                ).fetchone()
                is not None
                or conn.execute(
                    "SELECT 1 FROM run_approval_grants WHERE principal_id=? AND session_id=? "
                    "AND task_run_id=?",
                    (scope.principal_id, scope.session_id, task_run_id),
                ).fetchone()
                is not None
                or not self._run_targets_reconciled(conn, scope, task_run_id)
            ):
                raise RunConflictError("Run requires separate STOP or pause reconciliation")
            settled = self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=expected_version,
                state=RunState.ABORTED,
                authority=TransitionAuthority.USER,
                reason_code=reason,
                now=now,
            )
            conn.execute(
                "INSERT INTO run_state_records "
                "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
                "VALUES (?, 'outcome', 1, ?, ?, ?, ?)",
                (task_run_id, RUN_STATE_SCHEMA_VERSION, text, sha256_hex(text), now),
            )
            return settled

    def task_revision_goal(self, scope: RunScope, task_id: str, revision: int) -> str:
        """Read one canonical task revision goal from this scope only.

        This is the narrow read API for the task-state writer: goal comes from
        the immutable ``task_revisions`` row named by task id and revision, not
        from a frame local or a model summary. A missing or foreign revision
        raises typed :class:`TaskRevisionStaleError`; nothing is substituted.
        """
        if not isinstance(task_id, str) or not task_id or task_id != task_id.strip():
            raise TaskStateContractChangeRefusedError("task_revision: invalid task_id")
        if type(revision) is not int or revision < 1:
            raise TaskStateContractChangeRefusedError("task_revision: invalid revision")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT goal FROM task_revisions "
                "WHERE task_id = ? AND revision = ? AND principal_id = ? AND session_id = ?",
                (task_id, revision, scope.principal_id, scope.session_id),
            ).fetchone()
        if row is None:
            raise TaskRevisionStaleError("task_state: canonical task revision unavailable in scope")
        goal = row["goal"]
        if not isinstance(goal, str) or not goal.strip():
            raise RunStateCorruptError("task_revision.goal: ожидалась непустая строка")
        return goal

    def _task_state_row(
        self, conn: sqlite3.Connection, task_run_id: str
    ) -> TaskStateProjection | None:
        row = conn.execute(
            "SELECT version, kind, schema_version, payload, payload_sha256 "
            "FROM run_state_records WHERE task_run_id = ? AND kind = 'task_state' "
            "ORDER BY version DESC LIMIT 1",
            (task_run_id,),
        ).fetchone()
        if row is None:
            return None
        return TaskStateProjection.from_payload(self._verified_payload(row))

    def _check_task_state_write(
        self,
        conn: sqlite3.Connection,
        scope: RunScope,
        task_run_id: str,
        state: TaskStateProjection,
        *,
        expected_revision: int,
    ) -> tuple[TaskRun, TaskStateProjection | None]:
        if not isinstance(state, TaskStateProjection):
            raise RunStateCorruptError("task_state: ожидалась TaskStateProjection")
        if type(expected_revision) is not int or expected_revision < 0:
            raise RunStateCorruptError("task_state.expected_revision: ожидалось целое >= 0")
        run = self._record(scope, self._owned_row(conn, scope, task_run_id))
        latest = self._task_state_row(conn, task_run_id)
        current_revision = 0 if latest is None else latest.revision
        if current_revision != expected_revision:
            raise TaskStateStaleRevisionError("task_state: stale expected_revision")
        if state.revision != expected_revision + 1:
            raise RunConflictError("task_state: revision must equal expected_revision + 1")
        expected_ref = task_original_ref(run.task_id, run.task_revision)
        if state.original_ref != expected_ref:
            raise TaskStateContractChangeRefusedError(
                "task_state: original_ref must bind the source task revision"
            )
        return run, latest

    @staticmethod
    def _check_terminal_stages(
        latest: TaskStateProjection | None, state: TaskStateProjection
    ) -> None:
        if latest is None:
            return
        new_stages = {stage.stage_id: stage for stage in state.stages}
        for previous in latest.stages:
            if previous.status.terminal and new_stages.get(previous.stage_id) != previous:
                raise RunConflictError(
                    "task_state: terminal stage cannot be removed or reopened"
                )

    @staticmethod
    def _check_confirmed_ref(
        conn: sqlite3.Connection,
        scope: RunScope,
        run: TaskRun,
        state: TaskStateProjection,
        latest: TaskStateProjection | None,
    ) -> None:
        if state.confirmed_ref is None:
            raise TaskStateContractChangeRefusedError(
                "task_state: confirmed revision requires a canonical confirmed_ref"
            )
        try:
            confirmed_task_id, confirmed_revision = parse_task_ref(state.confirmed_ref)
        except ValueError as exc:
            raise TaskStateContractChangeRefusedError(
                "task_state: confirmed_ref is not a canonical task revision"
            ) from exc
        if confirmed_task_id != run.task_id:
            raise TaskStateContractChangeRefusedError(
                "task_state: confirmed_ref must name this task"
            )
        row = conn.execute(
            "SELECT 1 FROM task_revisions "
            "WHERE task_id = ? AND revision = ? AND principal_id = ? AND session_id = ?",
            (confirmed_task_id, confirmed_revision, scope.principal_id, scope.session_id),
        ).fetchone()
        if row is None:
            raise TaskStateContractChangeRefusedError(
                "task_state: confirmed_ref does not name a canonical task revision"
            )
        if confirmed_revision <= run.task_revision:
            raise TaskStateContractChangeRefusedError(
                "task_state: confirmed revision must be newer than the source task revision"
            )
        if latest is None or latest.confirmed_ref is None:
            return
        try:
            previous_task_id, previous_revision = parse_task_ref(latest.confirmed_ref)
        except ValueError as exc:
            raise RunStateCorruptError(
                "task_state: stored confirmed_ref is not a canonical task revision"
            ) from exc
        if previous_task_id != run.task_id:
            raise RunStateCorruptError("task_state: stored confirmed_ref names another task")
        if confirmed_revision <= previous_revision:
            raise TaskStateContractChangeRefusedError(
                "task_state: confirmed revision must be newer than the previous confirmed revision"
            )

    def record_task_state(
        self,
        scope: RunScope,
        task_run_id: str,
        state: TaskStateProjection,
        *,
        expected_revision: int,
        update_source: TaskUpdateSource,
    ) -> int:
        """Append the next task-state revision only if it is still current.

        The write is a compare-and-swap on the projection revision inside one
        transaction. Plan and runtime updates may change only stages: goal
        summary, criteria, constraints, source, original and confirmed
        references, and the excerpt flag stay as they are. Completed and
        cancelled stages are terminal.
        """
        if not isinstance(update_source, TaskUpdateSource):
            raise RunStateCorruptError("task_state.update_source: неизвестный источник")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            _, latest = self._check_task_state_write(
                conn, scope, task_run_id, state, expected_revision=expected_revision
            )
            if latest is None:
                if state.goal_source is not TaskGoalSource.TASK_REVISION:
                    raise TaskStateContractChangeRefusedError(
                        "task_state: initial projection must describe the task revision"
                    )
            else:
                if (
                    state.goal != latest.goal
                    or state.goal_source != latest.goal_source
                    or state.criteria != latest.criteria
                    or state.constraints != latest.constraints
                    or state.original_ref != latest.original_ref
                    or state.confirmed_ref != latest.confirmed_ref
                    or state.goal_is_excerpt != latest.goal_is_excerpt
                ):
                    raise TaskStateContractChangeRefusedError(
                        "task_state: plan/runtime may change only stages"
                    )
            self._check_terminal_stages(latest, state)
            return self._append_run_state_in_transaction(
                conn,
                task_run_id,
                "task_state",
                state.to_payload(),
                now=datetime.now(UTC).isoformat(),
            )

    def record_confirmed_task_state(
        self,
        scope: RunScope,
        task_run_id: str,
        state: TaskStateProjection,
        *,
        expected_revision: int,
    ) -> int:
        """Append a new confirmed projection revision with contract changes.

        The caller must already have a confirmed canonical task revision. This
        storage method records the new revision, checks the compare-and-swap,
        binds ``original_ref`` to the source task revision, verifies that
        ``confirmed_ref`` names a real ``task_revisions`` row in this scope and
        is strictly newer than both the source and the previous confirmed
        revision, and keeps terminal stages closed. A repeated ``confirmed_ref``
        is always refused; stage-only updates for the same contract go through
        :meth:`record_task_state`. It grants no permission and does not verify
        who confirmed the change.
        """
        if not isinstance(state, TaskStateProjection):
            raise RunStateCorruptError("task_state: ожидалась TaskStateProjection")
        if state.goal_source is not TaskGoalSource.CONFIRMED_REVISION:
            raise TaskStateContractChangeRefusedError(
                "task_state: confirmed revision requires confirmed goal source"
            )
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run, latest = self._check_task_state_write(
                conn, scope, task_run_id, state, expected_revision=expected_revision
            )
            self._check_confirmed_ref(conn, scope, run, state, latest)
            self._check_terminal_stages(latest, state)
            return self._append_run_state_in_transaction(
                conn,
                task_run_id,
                "task_state",
                state.to_payload(),
                now=datetime.now(UTC).isoformat(),
            )

    def record_outcome(self, scope: RunScope, task_run_id: str, outcome: RunOutcomeState) -> int:
        # ADR-0002 combinations are validated by the canonical structure, not by a
        # second copy of the rules: a record that RunOutcome cannot represent is
        # refused instead of being stored and read back as a false claim.
        from core.run_outcome import run_outcome_from_state

        run_outcome_from_state(outcome)
        return self._append_run_state(scope, task_run_id, "outcome", outcome.to_payload())

    def _append_run_state(
        self,
        scope: RunScope,
        task_run_id: str,
        kind: str,
        payload: dict[str, object],
    ) -> int:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._owned_row(conn, scope, task_run_id)
            return self._append_run_state_in_transaction(
                conn, task_run_id, kind, payload, now=datetime.now(UTC).isoformat()
            )

    @staticmethod
    def _append_run_state_in_transaction(
        conn: sqlite3.Connection,
        task_run_id: str,
        kind: str,
        payload: dict[str, object],
        *,
        now: str,
    ) -> int:
        text = canonical_json(payload)
        if len(text.encode("utf-8")) > MAX_RUN_STATE_PAYLOAD_BYTES:
            raise RunStateCorruptError(f"запись RunState больше {MAX_RUN_STATE_PAYLOAD_BYTES} байт")
        version = conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM run_state_records "
            "WHERE task_run_id = ? AND kind = ?",
            (task_run_id, kind),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO run_state_records "
            "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (task_run_id, kind, version, RUN_STATE_SCHEMA_VERSION, text, sha256_hex(text), now),
        )
        return int(version)

    @staticmethod
    def _bounded_list(items: list[dict[str, object]], where: str) -> list[dict[str, object]]:
        if len(items) > MAX_RUN_STATE_REFS:
            raise RunStateCorruptError(f"{where}: больше {MAX_RUN_STATE_REFS} записей")
        return items

    @staticmethod
    def _verified_payload(row: sqlite3.Row) -> object:
        if row["kind"] not in RUN_STATE_KINDS:
            raise RunStateCorruptError(f"run_state_records: неизвестный kind {row['kind']!r}")
        if row["schema_version"] != RUN_STATE_SCHEMA_VERSION:
            raise RunStateCorruptError(
                f"run_state_records: неизвестная версия схемы {row['schema_version']!r}"
            )
        try:
            payload = json.loads(row["payload"])
        except json.JSONDecodeError as exc:
            raise RunStateCorruptError("run_state_records: payload не разбирается") from exc
        if sha256_hex(canonical_json(payload)) != row["payload_sha256"]:
            raise RunStateCorruptError("run_state_records: digest не совпадает с содержимым записи")
        return payload

    @staticmethod
    def _record_items(payload: object, key: str, where: str) -> list[object]:
        if not isinstance(payload, dict) or set(payload) != {key}:
            raise RunStateCorruptError(f"{where}: ожидался объект с ключом {key!r}")
        items = payload[key]
        if not isinstance(items, list) or len(items) > MAX_RUN_STATE_REFS:
            raise RunStateCorruptError(f"{where}: ожидался список не длиннее {MAX_RUN_STATE_REFS}")
        return items

    def run_state(self, scope: RunScope, task_run_id: str) -> RunOperatingState:
        """Read the saved operating state of one run after a restart.

        Returns the latest record of every kind, verified against its digest.
        Nothing here executes, replays or re-evaluates a run: an invalid record
        raises RunStateCorruptError instead of yielding an empty state.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._owned_row(conn, scope, task_run_id)
            rows = self._latest_records(conn, task_run_id)
        return self._operating_state(rows)

    @staticmethod
    def _latest_records(conn: sqlite3.Connection, task_run_id: str) -> list[sqlite3.Row]:
        return conn.execute(
            "SELECT kind, version, schema_version, payload, payload_sha256 "
            "FROM run_state_records JOIN ("
            "SELECT task_run_id, kind, MAX(version) AS version FROM run_state_records "
            "WHERE task_run_id = ? GROUP BY task_run_id, kind"
            ") USING (task_run_id, kind, version) ORDER BY kind",
            (task_run_id,),
        ).fetchall()

    def _operating_state(self, rows: Sequence[sqlite3.Row]) -> RunOperatingState:
        state = RunOperatingState()
        for row in rows:
            kind = row["kind"]
            payload = self._verified_payload(row)
            if kind == "policy":
                state = replace(state, policy=RunPolicyState.from_payload(payload))
            elif kind == "continuation":
                state = replace(
                    state,
                    continuation=RunContinuationState.from_payload(payload),
                    continuation_version=_stored_continuation_version(
                        row["version"], "run_state_records.continuation.version"
                    ),
                )
            elif kind == "postconditions":
                state = replace(
                    state,
                    postconditions=tuple(
                        RunPostconditionRecord.from_payload(item)
                        for item in self._record_items(payload, "refs", "postconditions")
                    ),
                )
            elif kind == "approvals":
                state = replace(
                    state,
                    approvals=tuple(
                        RunApprovalState.from_payload(item)
                        for item in self._record_items(payload, "entries", "approvals")
                    ),
                )
            elif kind == "processes":
                state = replace(
                    state,
                    processes=tuple(
                        RunProcessRef.from_payload(item)
                        for item in self._record_items(payload, "refs", "processes")
                    ),
                )
            elif kind == "task_state":
                state = replace(state, task_state=TaskStateProjection.from_payload(payload))
            else:
                state = replace(state, outcome=RunOutcomeState.from_payload(payload))
        return state

    def interaction_projection(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        after_version: int = -1,
        limit: int = MAX_TRANSITIONS,
    ) -> InteractionProjection:
        """K-7. Передать Interaction только результат. Курсор исключающий, -1 включает приём."""
        if (
            type(after_version) is not int
            or after_version < -1
            or type(limit) is not int
            or not 1 <= limit <= MAX_TRANSITIONS
        ):
            raise ValueError("K-7: недопустимый курсор или размер страницы")
        return self._projections(scope, task_run_id, after_version, limit)[0]

    def intelligence_projection(self, scope: RunScope, task_run_id: str) -> IntelligenceProjection:
        """K-7. Только факты для Intelligence. Перед зависимым действием читать заново."""
        return self._projections(scope, task_run_id, -1, 0)[1]

    def _projections(
        self, scope: RunScope, task_run_id: str, after: int, limit: int
    ) -> tuple[InteractionProjection, IntelligenceProjection]:
        # BEGIN до первой выборки фиксирует один снимок даже при конкурентном commit в WAL.
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA query_only = ON")
            conn.execute("BEGIN")
            try:
                row, history = self._owned_history(conn, scope, task_run_id)
                run = self._record(scope, row)
                goal = conn.execute(
                    "SELECT goal FROM task_revisions WHERE task_id=? AND revision=?",
                    (run.task_id, run.task_revision),
                ).fetchone()[0]
                if (
                    not isinstance(goal, str)
                    or not goal.strip()
                    or len(goal.encode()) > 1024 * 1024
                    or type(run.version) is not int
                    or str(UUID(run.attempt_id)) != run.attempt_id
                ):
                    raise RunStateCorruptError("K-7: повреждена запись Run")
                rows = self._latest_records(conn, task_run_id)
                for record in rows:
                    if (
                        type(record["version"]) is not int
                        or record["version"] < 1
                        or not isinstance(record["payload"], str)
                        or len(record["payload"].encode()) > MAX_RUN_STATE_PAYLOAD_BYTES
                    ):
                        raise RunStateCorruptError("K-7: повреждена запись состояния")
                state = self._operating_state(rows)
                try:
                    submission = self._read_submission(conn, run)
                except LookupError:
                    submission = None
                if submission is not None:
                    UUID(submission.submission_id)
                transitions = tuple(self._event(r) for r in history)
                for event in transitions:
                    _validate_reason_code(event.reason_code)
                    if datetime.fromisoformat(event.occurred_at).tzinfo is None:
                        raise RunStateCorruptError("K-7: время перехода без часового пояса")
                    if event.state == RunState.RESULT_SUBMITTED:
                        if submission is None or submission.version != event.version:
                            raise RunStateCorruptError("K-7: отсутствует результат")
                    elif event.submission_id is not None:
                        raise RunStateCorruptError("K-7: неверная привязка результата")
                refs, truncated = self._evidence_refs(conn, run)
                return _project(
                    run,
                    goal,
                    state,
                    tuple((r["kind"], r["version"], r["payload_sha256"]) for r in rows),
                    submission,
                    refs,
                    truncated,
                    transitions,
                    after,
                    limit,
                )
            except (ValueError, RuntimeError, TypeError, AttributeError, KeyError, IndexError):
                # Скрываем и данные, и внутреннюю структуру повреждённой записи.
                raise RunStateCorruptError("K-7: повреждены данные Run") from None

    @staticmethod
    def _evidence_refs(
        conn: sqlite3.Connection, run: TaskRun
    ) -> tuple[tuple[EvidenceRef, ...], bool]:
        # В continuation ссылки могут отсутствовать. Источник фактов — журнал захвата.
        rows = conn.execute(
            "SELECT o.operation_id, o.tool_attempt_id, o.run_attempt_id, "
            "t.state AS admission_state, e.result_id FROM tool_operations o "
            "LEFT JOIN run_transitions t ON t.task_run_id=o.task_run_id "
            "AND t.version=o.run_version "
            "LEFT JOIN tool_observations e ON e.operation_id=o.operation_id "
            "WHERE o.task_run_id=? ORDER BY o.rowid DESC LIMIT ?",
            (run.task_run_id, MAX_RUN_STATE_REFS + 1),
        ).fetchall()
        refs = []
        for row in rows[:MAX_RUN_STATE_REFS]:
            if (
                row["run_attempt_id"] != run.attempt_id
                or row["admission_state"] != RunState.RUNNING
            ):
                raise RunStateCorruptError("K-7: неверная привязка операции")
            result = row["result_id"]
            refs.append(
                EvidenceRef(
                    str(UUID(row["operation_id"])),
                    str(UUID(row["tool_attempt_id"])),
                    str(UUID(result)) if result is not None else None,
                )
            )
        return tuple(refs), len(rows) > MAX_RUN_STATE_REFS

    # E05-T07 / K-12: durable STOP fence keyed by (principal_id, run_id, target).
    # Records are bounded, never evicted and read back after a restart; an
    # unconfirmed target stays unconfirmed until evidence confirms it.
    @staticmethod
    def _check_stop_run_owner(conn: sqlite3.Connection, principal_id: str, run_id: str) -> None:
        row = conn.execute(
            "SELECT t.principal_id FROM task_runs r JOIN task_revisions t "
            "ON t.task_id = r.task_id AND t.revision = r.task_revision "
            "WHERE r.task_run_id = ?",
            (run_id,),
        ).fetchone()
        if row is not None and row[0] != principal_id:
            raise RunStopForeignScopeError()

    @staticmethod
    def _serialize_stop_expected_targets(expected_targets: Sequence[str]) -> str:
        validated = tuple(sorted({validate_stop_target(target) for target in expected_targets}))
        return json.dumps(list(validated), separators=(",", ":"))

    @staticmethod
    def _parse_stop_expected_targets(raw: object) -> tuple[str, ...]:
        try:
            data = json.loads(str(raw))
            if not isinstance(data, list):
                raise ValueError("expected targets must be a list")
            validated = tuple(validate_stop_target(target) for target in data)
        except RunStopError as exc:
            raise RunStopCorruptError() from exc
        except Exception as exc:  # noqa: BLE001 - any malformed row is corrupt
            raise RunStopCorruptError() from exc
        if tuple(sorted(set(validated))) != validated:
            raise RunStopCorruptError()
        return validated

    def _stop_row_count(self, conn: sqlite3.Connection, principal_id: str, run_id: str) -> int:
        return int(
            conn.execute(
                "SELECT count(*) FROM run_stop_records WHERE principal_id = ? AND run_id = ?",
                (principal_id, run_id),
            ).fetchone()[0]
        )

    @staticmethod
    def _stop_record_from_row(row: sqlite3.Row) -> StopTargetRecord:
        try:
            state = StopTargetState(str(row["state"]))
            return StopTargetRecord(
                target=str(row["target"]),
                state=state,
                evidence=str(row["evidence"]),
                version=int(row["version"]),
                updated_at=str(row["updated_at"]),
            )
        except RunStopCorruptError:
            raise
        except Exception as exc:  # noqa: BLE001 - any malformed row is corrupt
            raise RunStopCorruptError() from exc

    @staticmethod
    def _pending_tool_dispatch(
        conn: sqlite3.Connection, principal_id: str, run_id: str
    ) -> str | None:
        row = conn.execute(
            "SELECT dispatch_id FROM run_dispatch_evidence WHERE principal_id = ? AND run_id = ? "
            "AND status = 'pending'",
            (principal_id, run_id),
        ).fetchone()
        if row is None:
            return None
        value = row["dispatch_id"]
        try:
            if not isinstance(value, str) or str(UUID(value)) != value:
                raise ValueError()
        except (ValueError, TypeError) as exc:
            raise RunStopCorruptError() from exc
        return value

    def pending_tool_dispatch(self, principal_id: str, run_id: str) -> str | None:
        """Trusted reconciliation lookup; not a new dispatch authorization."""
        principal, run = validate_stop_scope(principal_id, run_id)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._check_stop_run_owner(conn, principal, run)
            return self._pending_tool_dispatch(conn, principal, run)

    @staticmethod
    def _dispatch_digest(value: object) -> str:
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise RunStopCorruptError("run_dispatch_digest_invalid")
        return value

    @classmethod
    def _dispatch_evidence_page(
        cls, conn: sqlite3.Connection, principal: str, run: str, limit: int
    ) -> tuple[tuple[dict[str, JSONValue], ...], bool]:
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("Invalid dispatch evidence page size")
        rows = conn.execute(
            "SELECT dispatch_id, tool, subject_digest, status, result_digest, "
            "admitted_at, settled_at "
            "FROM run_dispatch_evidence WHERE principal_id = ? AND run_id = ? "
            "ORDER BY rowid DESC LIMIT ?",
            (principal, run, limit + 1),
        ).fetchall()
        entries: list[dict[str, JSONValue]] = []
        for row in reversed(rows[:limit]):
            try:
                dispatch_id = row["dispatch_id"]
                if str(UUID(dispatch_id)) != dispatch_id:
                    raise ValueError()
                tool = validate_stop_target(row["tool"])
                status = row["status"]
                result = row["result_digest"]
                settled_at = row["settled_at"]
                if (
                    status not in {"pending", "observed"}
                    or (status == "pending" and (result is not None or settled_at is not None))
                    or (status == "observed" and (result is None or settled_at is None))
                ):
                    raise ValueError()
                if result is not None:
                    cls._dispatch_digest(result)
                for timestamp in (row["admitted_at"], settled_at):
                    if timestamp is not None and (
                        not isinstance(timestamp, str) or not timestamp or len(timestamp) > 64
                    ):
                        raise ValueError()
                entry: dict[str, JSONValue] = {
                    "dispatch_id": dispatch_id,
                    "tool": tool,
                    "subject_digest": cls._dispatch_digest(row["subject_digest"]),
                    "status": status,
                    "result_digest": result,
                    "admitted_at": row["admitted_at"],
                    "settled_at": settled_at,
                }
            except (ValueError, TypeError, RunStopError) as exc:
                raise RunStopCorruptError() from exc
            entries.append(entry)
        return tuple(entries), len(rows) > limit

    def run_dispatch_evidence(
        self, scope: RunScope, task_run_id: str, limit: int = 128
    ) -> tuple[dict[str, JSONValue], ...]:
        """Bounded latest dispatch facts; hashes only, never raw arguments/results."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._owned_row(conn, scope, task_run_id)
            entries, _ = self._dispatch_evidence_page(conn, scope.principal_id, task_run_id, limit)
            return entries

    def admit_tool_dispatch(
        self,
        principal_id: str,
        run_id: str,
        tool: str,
        subject_digest: str,
        *,
        session_id: str | None = None,
    ) -> str | None:
        """Commit an outstanding permit only if STOP has not won admission."""
        principal, run = validate_stop_scope(principal_id, run_id)
        tool = validate_stop_target(tool)
        subject_digest = self._dispatch_digest(subject_digest)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_stop_run_owner(conn, principal, run)
            if session_id is not None:
                current = self._record(
                    RunScope(principal, session_id),
                    self._owned_row(conn, RunScope(principal, session_id), run),
                )
                if current.state != RunState.RUNNING:
                    raise RunStopError("run_dispatch_not_running")
            if (
                conn.execute(
                    "SELECT 1 FROM run_stop_requests WHERE principal_id = ? AND run_id = ?",
                    (principal, run),
                ).fetchone()
                is not None
            ):
                return None
            if self._pending_tool_dispatch(conn, principal, run) is not None:
                raise RunStopError(RUN_DISPATCH_UNRESOLVED)
            revision = conn.execute(
                "SELECT r.task_revision,t.session_id FROM task_runs r JOIN task_revisions t "
                "ON t.task_id=r.task_id AND t.revision=r.task_revision WHERE r.task_run_id=?",
                (run,),
            ).fetchone()
            if revision is not None and revision["task_revision"] > 1:
                exact_scope = RunScope(principal, revision["session_id"])
                exact_run = self._record(exact_scope, self._owned_row(conn, exact_scope, run))
                capsule = self._read_task_context(conn, exact_run)
                amendment = capsule.amendment if capsule else None
                if (
                    session_id != exact_scope.session_id
                    or amendment is None
                    or exact_run.state != RunState.RUNNING
                    or datetime.fromisoformat(amendment.deadline_at) <= datetime.now(UTC)
                    or conn.execute(
                        "SELECT COUNT(*) FROM run_dispatch_evidence "
                        "WHERE principal_id=? AND run_id=?",
                        (principal, run),
                    ).fetchone()[0]
                    >= amendment.remaining_tool_calls
                ):
                    raise RunStopError("run_dispatch_not_running")
            if session_id is not None and self._pending_provider_count(conn, principal, run):
                raise RunStopError(RUN_DISPATCH_UNRESOLVED)
            if (
                conn.execute(
                    "SELECT COUNT(*) FROM run_dispatch_evidence "
                    "WHERE principal_id = ? AND run_id = ?",
                    (principal, run),
                ).fetchone()[0]
                >= _MAX_RUN_DISPATCH_RECORDS
            ):
                raise RunStopCapacityError()
            dispatch_id = str(uuid4())
            conn.execute(
                "INSERT INTO run_dispatch_evidence (principal_id, run_id, dispatch_id, tool, "
                "subject_digest, status, admitted_at) "
                "VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                (principal, run, dispatch_id, tool, subject_digest, datetime.now(UTC).isoformat()),
            )
            return dispatch_id

    def finish_tool_dispatch(
        self, principal_id: str, run_id: str, dispatch_id: str, result_digest: str
    ) -> None:
        """Only a trusted observed exact result may release this permit."""
        principal, run = validate_stop_scope(principal_id, run_id)
        result_digest = self._dispatch_digest(result_digest)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_stop_run_owner(conn, principal, run)
            existing = conn.execute(
                "SELECT status, result_digest FROM run_dispatch_evidence "
                "WHERE principal_id = ? AND run_id = ? AND dispatch_id = ?",
                (principal, run, dispatch_id),
            ).fetchone()
            if existing is None:
                raise RunStopError("run_dispatch_permit_mismatch")
            if existing["status"] == "observed":
                if existing["result_digest"] == result_digest:
                    return
                raise RunStopError("run_dispatch_receipt_mismatch")
            cursor = conn.execute(
                "UPDATE run_dispatch_evidence SET status = 'observed', "
                "result_digest = ?, settled_at = ? "
                "WHERE principal_id = ? AND run_id = ? AND dispatch_id = ? AND status = 'pending'",
                (result_digest, datetime.now(UTC).isoformat(), principal, run, dispatch_id),
            )
            if cursor.rowcount != 1:
                raise RunStopError("run_dispatch_permit_mismatch")

    def reserve_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        route_digest: str,
        token_cap: int,
        reserved_tokens: int,
    ) -> str:
        """Reserve before each wire attempt, including admission retries."""
        route_digest = self._dispatch_digest(route_digest)
        if (
            type(token_cap) is not int
            or type(reserved_tokens) is not int
            or not 1 <= token_cap <= 2**53 - 1
            or reserved_tokens < 1
        ):
            raise RunStopError("model_budget_route_unqualified")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._record(scope, self._owned_row(conn, scope, task_run_id))
            if current.state != RunState.RUNNING:
                raise RunStopError("model_budget_run_not_running")
            if current.task_revision > 1:
                capsule = self._read_task_context(conn, current)
                amendment = capsule.amendment if capsule else None
                if (
                    amendment is None
                    or route_digest != amendment.route_sha256
                    or token_cap > amendment.remaining_tokens
                    or datetime.fromisoformat(amendment.deadline_at) <= datetime.now(UTC)
                ):
                    raise RunStopError("model_budget_route_changed")
            if (
                conn.execute(
                    "SELECT 1 FROM run_stop_requests WHERE principal_id = ? AND run_id = ?",
                    (scope.principal_id, task_run_id),
                ).fetchone()
                is not None
            ):
                raise RunStopError("run_stop_fence_active")
            if self._pending_tool_dispatch(conn, scope.principal_id, task_run_id) is not None:
                raise RunStopError("run_dispatch_unresolved")
            rows = conn.execute(
                "SELECT route_digest, token_cap, reserved_tokens, charged_tokens, status "
                "FROM run_provider_attempts WHERE principal_id = ? AND run_id = ?",
                (scope.principal_id, task_run_id),
            ).fetchall()
            if len(rows) >= _MAX_RUN_DISPATCH_RECORDS:
                raise RunStopError("model_token_budget_exhausted")
            used = 0
            for row in rows:
                if row["route_digest"] != route_digest or row["token_cap"] != token_cap:
                    raise RunStopError("model_budget_route_changed")
                if row["status"] == "pending":
                    raise RunStopError("model_usage_unknown")
                charge = row["charged_tokens"]
                if (
                    row["status"] not in {"observed", "refused"}
                    or type(charge) is not int
                    or type(row["reserved_tokens"]) is not int
                    or not 0 <= charge <= row["reserved_tokens"] <= token_cap
                ):
                    raise RunStopCorruptError()
                used += charge
            if reserved_tokens > token_cap - used:
                raise RunStopError("model_token_budget_exhausted")
            attempt = str(uuid4())
            conn.execute(
                "INSERT INTO run_provider_attempts (principal_id, run_id, "
                "attempt_id, route_digest, "
                "token_cap, reserved_tokens, status, admitted_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)",
                (
                    scope.principal_id,
                    task_run_id,
                    attempt,
                    route_digest,
                    token_cap,
                    reserved_tokens,
                    datetime.now(UTC).isoformat(),
                ),
            )
            return attempt

    def finish_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        attempt_id: str,
        *,
        reported_tokens: int | None,
    ) -> None:
        """Settle by trustworthy usage, or charge entire reservation for known refusal."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._owned_row(conn, scope, task_run_id)
            row = conn.execute(
                "SELECT reserved_tokens, status, charged_tokens FROM run_provider_attempts "
                "WHERE principal_id = ? AND run_id = ? AND attempt_id = ?",
                (scope.principal_id, task_run_id, attempt_id),
            ).fetchone()
            if row is None:
                raise RunStopError("model_budget_attempt_mismatch")
            reserved = row["reserved_tokens"]
            if reported_tokens is not None and (
                type(reported_tokens) is not int or not 0 <= reported_tokens <= reserved
            ):
                raise RunStopError("model_usage_unknown")
            status = "refused" if reported_tokens is None else "observed"
            charged = reserved if reported_tokens is None else reported_tokens
            if row["status"] != "pending":
                if row["status"] == status and row["charged_tokens"] == charged:
                    return
                raise RunStopError("model_budget_attempt_mismatch")
            updated = conn.execute(
                "UPDATE run_provider_attempts SET status = ?, charged_tokens = ?, settled_at = ? "
                "WHERE principal_id = ? AND run_id = ? AND attempt_id = ? AND status = 'pending'",
                (
                    status,
                    charged,
                    datetime.now(UTC).isoformat(),
                    scope.principal_id,
                    task_run_id,
                    attempt_id,
                ),
            )
            if updated.rowcount != 1:
                raise RunStopError("model_budget_attempt_mismatch")

    @staticmethod
    def _pending_provider_count(conn: sqlite3.Connection, principal: str, run: str) -> int:
        pending = conn.execute(
            "SELECT COUNT(*) FROM run_provider_attempts WHERE principal_id = ? AND run_id = ? "
            "AND status = 'pending'",
            (principal, run),
        ).fetchone()[0]
        if type(pending) is not int or pending not in (0, 1):
            raise RunStopCorruptError()
        return pending

    @staticmethod
    def _provider_budget_status(
        conn: sqlite3.Connection, scope: RunScope, task_run_id: str
    ) -> dict[str, JSONValue]:
        rows = conn.execute(
            "SELECT token_cap, route_digest, reserved_tokens, charged_tokens, status "
            "FROM run_provider_attempts WHERE principal_id = ? AND run_id = ?",
            (scope.principal_id, task_run_id),
        ).fetchall()
        if not rows:
            return {"status": "not_started", "attempt_count": 0}
        cap, route = rows[0]["token_cap"], rows[0]["route_digest"]
        if type(cap) is not int or not 1 <= cap <= 2**53 - 1:
            raise RunStopCorruptError()
        TaskRunStore._dispatch_digest(route)
        reserved = reported = refused = pending = 0
        for row in rows:
            if row["token_cap"] != cap or row["route_digest"] != route:
                raise RunStopCorruptError()
            size, charge = row["reserved_tokens"], row["charged_tokens"]
            if type(size) is not int or not 1 <= size <= cap:
                raise RunStopCorruptError()
            state = row["status"]
            if state == "pending" and charge is None:
                pending += 1
                reserved += size
            elif state == "observed" and type(charge) is int and 0 <= charge <= size:
                reported += charge
            elif state == "refused" and type(charge) is int and charge == size:
                refused += size
            else:
                raise RunStopCorruptError()
        if pending > 1 or reserved + reported + refused > cap:
            raise RunStopCorruptError()
        return {
            "status": "unconfirmed" if pending else "observed",
            "attempt_count": len(rows),
            "token_cap": cap,
            "pending_attempts": pending,
            "reserved_tokens": reserved,
            "reported_tokens": reported,
            "conservatively_charged_tokens": refused,
            "remaining_tokens": cap - reserved - reported - refused,
        }

    def run_provider_budget_status(self, scope: RunScope, task_run_id: str) -> dict[str, JSONValue]:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._owned_row(conn, scope, task_run_id)
            return self._provider_budget_status(conn, scope, task_run_id)

    def request_run_stop(
        self,
        principal_id: str,
        run_id: str,
        expected_targets: Sequence[str] = (),
    ) -> bool:
        """Durably open the permanent dispatch fence and fix expected targets.

        The fence marker is always written: capacity limits target outcome
        records, not the right to close admission fail-closed.
        """
        principal, run = validate_stop_scope(principal_id, run_id)
        serialized_expected = self._serialize_stop_expected_targets(expected_targets)
        checked_expected = self._parse_stop_expected_targets(serialized_expected)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_stop_run_owner(conn, principal, run)
            if self._pending_tool_dispatch(conn, principal, run) is not None:
                # Close admission now; a fresh complete census can be fixed
                # only after the outstanding permit has been reconciled.
                checked_expected = ()
                serialized_expected = self._serialize_stop_expected_targets(())
            existing = conn.execute(
                "SELECT expected_targets FROM run_stop_requests "
                "WHERE principal_id = ? AND run_id = ?",
                (principal, run),
            ).fetchone()
            if existing is not None:
                stored_expected = self._parse_stop_expected_targets(existing["expected_targets"])
                if stored_expected and checked_expected and stored_expected != checked_expected:
                    raise RunStopCensusConflictError()
                if not stored_expected and checked_expected:
                    conn.execute(
                        "UPDATE run_stop_requests SET expected_targets = ? "
                        "WHERE principal_id = ? AND run_id = ?",
                        (serialized_expected, principal, run),
                    )
                return False
            conn.execute(
                "INSERT INTO run_stop_requests "
                "(principal_id, run_id, expected_targets, requested_at) "
                "VALUES (?, ?, ?, ?)",
                (principal, run, serialized_expected, datetime.now(UTC).isoformat()),
            )
            return True

    def record_run_stop(
        self,
        principal_id: str,
        run_id: str,
        target: str,
        state: StopTargetState,
        evidence: str,
    ) -> StopTargetRecord:
        """Record one target outcome; confirmed proof is sticky and idempotent."""
        principal, run = validate_stop_scope(principal_id, run_id)
        checked_target = validate_stop_target(target)
        if not isinstance(state, StopTargetState):
            raise RunStopCorruptError()
        checked_evidence = validate_stop_evidence(evidence)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_stop_run_owner(conn, principal, run)
            request_row = conn.execute(
                "SELECT expected_targets FROM run_stop_requests "
                "WHERE principal_id = ? AND run_id = ?",
                (principal, run),
            ).fetchone()
            if request_row is None:
                raise RunStopError("run_stop_not_requested")
            expected_targets = self._parse_stop_expected_targets(request_row["expected_targets"])
            if checked_target not in expected_targets:
                raise RunStopError("run_stop_unexpected_target")
            existing = conn.execute(
                "SELECT target, state, evidence, version, updated_at "
                "FROM run_stop_records "
                "WHERE principal_id = ? AND run_id = ? AND target = ?",
                (principal, run, checked_target),
            ).fetchone()
            needed = 1 if existing is None else 0
            if (
                needed
                and self._stop_row_count(conn, principal, run) + needed > self._max_stop_records
            ):
                raise RunStopCapacityError()
            now = datetime.now(UTC).isoformat()
            if existing is None:
                conn.execute(
                    "INSERT INTO run_stop_records "
                    "(principal_id, run_id, target, state, evidence, version, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 1, ?)",
                    (principal, run, checked_target, state.value, checked_evidence, now),
                )
                return StopTargetRecord(checked_target, state, checked_evidence, 1, now)
            previous = self._stop_record_from_row(existing)
            if previous.state == StopTargetState.CONFIRMED or previous.state == state:
                return previous
            version = previous.version + 1
            conn.execute(
                "UPDATE run_stop_records "
                "SET state = ?, evidence = ?, version = ?, updated_at = ? "
                "WHERE principal_id = ? AND run_id = ? AND target = ?",
                (state.value, checked_evidence, version, now, principal, run, checked_target),
            )
            return StopTargetRecord(checked_target, state, checked_evidence, version, now)

    def run_stop_requested(self, principal_id: str, run_id: str) -> bool:
        principal, run = validate_stop_scope(principal_id, run_id)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._check_stop_run_owner(conn, principal, run)
            row = conn.execute(
                "SELECT 1 FROM run_stop_requests WHERE principal_id = ? AND run_id = ?",
                (principal, run),
            ).fetchone()
            return row is not None

    def run_stop_records(self, principal_id: str, run_id: str) -> tuple[StopTargetRecord, ...]:
        principal, run = validate_stop_scope(principal_id, run_id)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._check_stop_run_owner(conn, principal, run)
            rows = conn.execute(
                "SELECT target, state, evidence, version, updated_at "
                "FROM run_stop_records "
                "WHERE principal_id = ? AND run_id = ? ORDER BY target",
                (principal, run),
            ).fetchall()
        return tuple(self._stop_record_from_row(row) for row in rows)

    def run_stop_status(self, principal_id: str, run_id: str) -> RunStopResult:
        principal, run = validate_stop_scope(principal_id, run_id)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._check_stop_run_owner(conn, principal, run)
            request_row = conn.execute(
                "SELECT expected_targets FROM run_stop_requests "
                "WHERE principal_id = ? AND run_id = ?",
                (principal, run),
            ).fetchone()
            requested = request_row is not None
            pending_dispatches = int(self._pending_tool_dispatch(conn, principal, run) is not None)
            pending_provider_attempts = self._pending_provider_count(conn, principal, run)
            expected_targets = (
                self._parse_stop_expected_targets(request_row["expected_targets"])
                if request_row is not None
                else ()
            )
            rows = conn.execute(
                "SELECT target, state, evidence, version, updated_at "
                "FROM run_stop_records "
                "WHERE principal_id = ? AND run_id = ? ORDER BY target",
                (principal, run),
            ).fetchall()
        records = tuple(self._stop_record_from_row(row) for row in rows)
        return build_run_stop_result(
            principal,
            run,
            requested=requested,
            expected_targets=expected_targets,
            records=records,
            pending_dispatches=pending_dispatches,
            pending_provider_attempts=pending_provider_attempts,
        )

    @staticmethod
    def _owned_row(conn: sqlite3.Connection, scope: RunScope, run_id: str) -> sqlite3.Row:
        return TaskRunStore._owned_history(conn, scope, run_id)[0]

    @staticmethod
    def _owned_history(
        conn: sqlite3.Connection, scope: RunScope, run_id: str
    ) -> tuple[sqlite3.Row, list[sqlite3.Row]]:
        row = conn.execute(
            """SELECT r.* FROM task_runs r JOIN task_revisions t
            ON t.task_id = r.task_id AND t.revision = r.task_revision
            WHERE r.task_run_id = ? AND t.principal_id = ? AND t.session_id = ?""",
            (run_id, scope.principal_id, scope.session_id),
        ).fetchone()
        if row is None:
            raise LookupError("Run unavailable in this scope")
        history = conn.execute(
            "SELECT * FROM run_transitions WHERE task_run_id = ? ORDER BY version", (run_id,)
        ).fetchall()
        previous = None
        for version, event in enumerate(history):
            if event["version"] != version or event["prior_state"] != previous:
                raise RuntimeError("Run history is inconsistent")
            previous = event["state"]
        if not history or len(history) != row["version"] + 1 or previous != row["state"]:
            raise RuntimeError("Run state has no matching history")
        if (
            history[0]["state"] != RunState.ADMITTED
            or history[0]["occurred_at"] != row["created_at"]
        ):
            raise RuntimeError("Admission history is inconsistent")
        expected_terminal = (
            history[-1]["occurred_at"]
            if previous in {RunState.ABORTED, RunState.COMPLETED}
            else None
        )
        if row["terminal_at"] != expected_terminal:
            raise RuntimeError("Terminal history is inconsistent")
        return cast(sqlite3.Row, row), history

    @staticmethod
    def _record(scope: RunScope, row: sqlite3.Row) -> TaskRun:
        return TaskRun(
            task_id=row["task_id"],
            task_revision=row["task_revision"],
            task_run_id=row["task_run_id"],
            attempt_id=row["attempt_id"],
            scope=scope,
            state=RunState(row["state"]),
            version=row["version"],
            created_at=row["created_at"],
            terminal_at=row["terminal_at"],
        )


@contextmanager
def open_task_run_server(
    path: Path, *, mark_unfinished_for_recovery: bool = True
) -> Iterator[TaskRunStore]:
    """Hold the DB inode lease through startup, serving and executor settlement.

    ``mark_unfinished_for_recovery=False`` is the effects-disabled
    verification boot seam (E08): the lease and store still open, but
    startup recovery transitions are not applied to restored state;
    the next normal boot marks unfinished runs then.
    """
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
            raise RuntimeError("TaskRunStore lease requires an owned regular DB file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("TaskRunStore is already owned by a live server") from exc
        current = path.stat(follow_symlinks=False)
        if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
            raise RuntimeError("TaskRunStore path changed while acquiring its lease")
        store = TaskRunStore(path)
        if mark_unfinished_for_recovery:
            store._mark_unfinished_for_recovery()
        yield store
    finally:
        os.close(fd)
