from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast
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
from shared.dialogue_references import (
    MAX_REFERENCE_BYTES,
    DialogueReferences,
    InputReference,
    UIGoalReference,
)
from shared.models import JSONValue
from shared.ordinary_ask import (
    OFFICIAL_ASK,
    SYNTHETIC_ASK,
    OfficialAskGrant,
    OrdinaryAskPublicationClaim,
    OrdinaryAskPublicationReceipt,
    OrdinaryAskQualification,
    checked_official_usage,
)
from shared.provider_budget import (
    MAX_PROVIDER_ATTEMPTS,
    MAX_PROVIDER_BUDGET_AMOUNT,
    ProviderAttemptOutcome,
    ProviderBudgetEnvelope,
    ProviderBudgetUnit,
    checked_provider_digest,
    checked_provider_time,
    checked_provider_uuid,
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
    TaskRun,
    TransitionAuthority,
    canonical_json,
    sha256_hex,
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

# Dormant admission metadata only. No UI resolver or raw-goal migration here.
_DIALOGUE_REFERENCE_SCHEMA = (
    f"""CREATE TABLE run_dialogue_references (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES task_runs(task_run_id),
        payload TEXT NOT NULL CHECK (length(CAST(payload AS BLOB)) <= {MAX_REFERENCE_BYTES}),
        payload_sha256 TEXT NOT NULL CHECK (length(payload_sha256) = 64)
    )""",
    """CREATE TRIGGER immutable_dialogue_reference_update
    BEFORE UPDATE ON run_dialogue_references
    BEGIN SELECT RAISE(ABORT, 'immutable dialogue reference'); END""",
    """CREATE TRIGGER immutable_dialogue_reference_delete
    BEFORE DELETE ON run_dialogue_references
    BEGIN SELECT RAISE(ABORT, 'immutable dialogue reference'); END""",
)

# Explicit origin marker, separate from legacy raw task_revisions. Absence is
# unknown provenance, including v13 dormant metadata attached to raw goals.
# The immutable marker and empty legacy goal are both safety fences. These
# storage-only guards are intentionally not an execution route or permission.
_UI_REFERENCE_ORIGIN_SCHEMA = (
    """CREATE TABLE run_ui_goal_origins (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES run_dialogue_references(task_run_id),
        kind TEXT NOT NULL CHECK (kind = 'ui_reference')
    )""",
    """CREATE TRIGGER immutable_ui_goal_origin_update
    BEFORE UPDATE ON run_ui_goal_origins
    BEGIN SELECT RAISE(ABORT, 'immutable UI goal origin'); END""",
    """CREATE TRIGGER immutable_ui_goal_origin_delete
    BEFORE DELETE ON run_ui_goal_origins
    BEGIN SELECT RAISE(ABORT, 'immutable UI goal origin'); END""",
    """CREATE TRIGGER fresh_ui_goal_origin BEFORE INSERT ON run_ui_goal_origins
    WHEN NOT EXISTS (SELECT 1 FROM task_runs r JOIN task_revisions t
        ON t.task_id=r.task_id AND t.revision=r.task_revision
        WHERE r.task_run_id=NEW.task_run_id AND r.version=0 AND r.state='admitted'
        AND t.goal='')
    BEGIN SELECT RAISE(ABORT, 'UI goal requires fresh reference-only admission'); END""",
)


def _dormant_ui_guard(run_id: str) -> str:
    # run_id expression is a fixed source constant, never caller input.
    return f"""EXISTS (SELECT 1 FROM task_runs r JOIN task_revisions t
        ON t.task_id=r.task_id AND t.revision=r.task_revision
        LEFT JOIN run_ui_goal_origins o ON o.task_run_id=r.task_run_id
        WHERE r.task_run_id={run_id} AND (o.task_run_id IS NOT NULL OR t.goal=''))"""


_UI_REFERENCE_DORMANT_GUARDS = (
    f"""CREATE TRIGGER dormant_ui_run_transition BEFORE UPDATE ON task_runs
    WHEN NEW.state NOT IN ('admitted','recovery_required','aborted')
        AND {_dormant_ui_guard("OLD.task_run_id")}
    BEGIN SELECT RAISE(ABORT, 'UI reference execution not enabled'); END""",
    f"""CREATE TRIGGER dormant_ui_run_event BEFORE INSERT ON run_transitions
    WHEN NEW.state NOT IN ('admitted','recovery_required','aborted')
        AND {_dormant_ui_guard("NEW.task_run_id")}
    BEGIN SELECT RAISE(ABORT, 'UI reference execution not enabled'); END""",
    *(
        f"""CREATE TRIGGER dormant_ui_{table} BEFORE INSERT ON {table}
    WHEN {_dormant_ui_guard(run_id)}
    BEGIN SELECT RAISE(ABORT, 'UI reference execution not enabled'); END"""
        for table, run_id in (
            ("run_state_records", "NEW.task_run_id"),
            ("run_approval_grants", "NEW.task_run_id"),
            ("run_submissions", "NEW.task_run_id"),
            ("tool_operations", "NEW.task_run_id"),
            ("run_dispatch_evidence", "NEW.run_id"),
        )
    ),
)


@dataclass(frozen=True)
class UIReferenceAdmission:
    """Trusted internal snapshot only; no text, attachments, or asserted UI ownership.

    This is not authorization. A future caller must resolve actual surviving owned
    originals and current lineage/transaction revision before constructing it.
    """

    scope: RunScope
    session_lineage_id: str
    admission_transcript_cas: str
    inputs: tuple[InputReference, ...]
    ui_goal: UIGoalReference

    def for_run(self, run: TaskRun, request_fingerprint: str) -> DialogueReferences:
        if type(self.ui_goal) is not UIGoalReference or self.scope != run.scope:
            raise RunConflictError("Explicit source-bound UI goal required")
        return DialogueReferences(
            scope=self.scope,
            task_run_id=run.task_run_id,
            task_id=run.task_id,
            task_revision=run.task_revision,
            attempt_id=run.attempt_id,
            session_lineage_id=self.session_lineage_id,
            admission_transcript_cas=self.admission_transcript_cas,
            admission_request_fingerprint=request_fingerprint,
            inputs=self.inputs,
            ui_goal=self.ui_goal,
        )


# v15 adaptation of reviewed reservation/settlement semantics: separate immutable
# budget envelope, typed integer unit and bounded attempts. No raw wire material.
_PROVIDER_BUDGET_SCHEMA = (
    f"""CREATE TABLE run_provider_budgets (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES task_runs(task_run_id),
        principal_id TEXT NOT NULL, session_id TEXT NOT NULL, run_attempt_id TEXT NOT NULL,
        route_digest TEXT NOT NULL CHECK (length(route_digest)=64),
        unit TEXT NOT NULL CHECK (unit IN ('tokens','requests','usd_micros','eur_micros')),
        amount_cap INTEGER NOT NULL CHECK (amount_cap BETWEEN 1 AND {MAX_PROVIDER_BUDGET_AMOUNT}),
        max_attempts INTEGER NOT NULL CHECK (max_attempts BETWEEN 1 AND {MAX_PROVIDER_ATTEMPTS}),
        deadline_at TEXT NOT NULL
    )""",
    f"""CREATE TABLE run_provider_attempts (
        provider_attempt_id TEXT PRIMARY KEY NOT NULL,
        task_run_id TEXT NOT NULL REFERENCES run_provider_budgets(task_run_id),
        request_nonce TEXT NOT NULL,
        ordinal INTEGER NOT NULL CHECK (ordinal BETWEEN 1 AND {MAX_PROVIDER_ATTEMPTS}),
        request_digest TEXT NOT NULL CHECK (length(request_digest)=64),
        reserved_amount INTEGER NOT NULL
            CHECK (reserved_amount BETWEEN 1 AND {MAX_PROVIDER_BUDGET_AMOUNT}),
        state TEXT NOT NULL CHECK (state IN ('pending','observed','refused')),
        charged_amount INTEGER CHECK (charged_amount BETWEEN 0 AND reserved_amount),
        receipt_digest TEXT CHECK (length(receipt_digest)=64),
        admitted_at TEXT NOT NULL, settled_at TEXT,
        UNIQUE (task_run_id, request_nonce), UNIQUE (task_run_id, ordinal),
        UNIQUE (task_run_id, receipt_digest),
        CHECK ((state='pending' AND charged_amount IS NULL AND receipt_digest IS NULL
            AND settled_at IS NULL) OR (state!='pending' AND charged_amount IS NOT NULL
            AND receipt_digest IS NOT NULL AND settled_at IS NOT NULL)),
        CHECK (state!='refused' OR charged_amount=reserved_amount)
    )""",
    """CREATE UNIQUE INDEX one_pending_provider_attempt
    ON run_provider_attempts(task_run_id) WHERE state='pending'""",
    """CREATE TRIGGER immutable_provider_budget_update BEFORE UPDATE ON run_provider_budgets
    BEGIN SELECT RAISE(ABORT, 'immutable provider budget'); END""",
    """CREATE TRIGGER immutable_provider_budget_delete BEFORE DELETE ON run_provider_budgets
    BEGIN SELECT RAISE(ABORT, 'immutable provider budget'); END""",
    """CREATE TRIGGER immutable_provider_attempt_delete BEFORE DELETE ON run_provider_attempts
    BEGIN SELECT RAISE(ABORT, 'immutable provider reservation'); END""",
    """CREATE TRIGGER immutable_provider_attempt_update BEFORE UPDATE ON run_provider_attempts
    WHEN OLD.state!='pending' OR NEW.state='pending'
        OR OLD.provider_attempt_id!=NEW.provider_attempt_id
        OR OLD.task_run_id!=NEW.task_run_id OR OLD.request_nonce!=NEW.request_nonce
        OR OLD.ordinal!=NEW.ordinal
        OR OLD.request_digest!=NEW.request_digest OR OLD.reserved_amount!=NEW.reserved_amount
        OR OLD.admitted_at!=NEW.admitted_at
    BEGIN SELECT RAISE(ABORT, 'immutable provider reservation'); END""",
    f"""CREATE TRIGGER dormant_ui_provider_budget BEFORE INSERT ON run_provider_budgets
    WHEN {_dormant_ui_guard("NEW.task_run_id")}
    BEGIN SELECT RAISE(ABORT, 'UI reference execution not enabled'); END""",
    f"""CREATE TRIGGER dormant_ui_provider_attempt BEFORE INSERT ON run_provider_attempts
    WHEN {_dormant_ui_guard("NEW.task_run_id")}
    BEGIN SELECT RAISE(ABORT, 'UI reference execution not enabled'); END""",
)

# Synthetic-only v16 exact Ask qualification. All generic effect/grant/recovery
# fences remain unchanged. The only exceptions are exact one-attempt budget,
# evidence-bound digest submission and non-resumable ordinary lifecycle.
_ORDINARY_ASK_ORIGIN_SCHEMA = (
    _UI_REFERENCE_ORIGIN_SCHEMA[0].replace(
        "kind = 'ui_reference'", "kind IN ('ui_reference','ordinary_ask')"
    ),
    *_UI_REFERENCE_ORIGIN_SCHEMA[1:],
)
_ORDINARY_ASK_TABLES = (
    """CREATE TABLE run_ordinary_ask_qualifications (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES run_ui_goal_origins(task_run_id),
        max_output_tokens INTEGER NOT NULL CHECK(max_output_tokens BETWEEN 1 AND 4096),
        input_budget_bytes INTEGER NOT NULL CHECK(input_budget_bytes BETWEEN 1 AND 65536),
        route_digest TEXT NOT NULL CHECK(length(route_digest)=64),
        request_digest TEXT NOT NULL CHECK(length(request_digest)=64),
        reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens>max_output_tokens
            AND reserved_tokens<=input_budget_bytes+max_output_tokens),
        deadline_at TEXT NOT NULL,
        assistant_message_id TEXT NOT NULL CHECK(length(assistant_message_id)=32),
        references_digest TEXT NOT NULL CHECK(length(references_digest)=64),
        qualification_kind TEXT NOT NULL CHECK(qualification_kind='synthetic_deepseek_text_v1')
    )""",
    """CREATE TABLE run_ordinary_ask_observations (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES
        run_ordinary_ask_qualifications(task_run_id),
        provider_attempt_id TEXT NOT NULL UNIQUE REFERENCES
        run_provider_attempts(provider_attempt_id),
        output_digest TEXT NOT NULL CHECK(length(output_digest)=64)
    )""",
    """CREATE TABLE run_ordinary_ask_claims (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES run_ordinary_ask_observations(task_run_id),
        submission_id TEXT UNIQUE NOT NULL, version INTEGER NOT NULL CHECK(version=2),
        created_at TEXT NOT NULL, payload TEXT NOT NULL CHECK(length(CAST(payload AS BLOB))<=4096),
        payload_sha256 TEXT NOT NULL CHECK(length(payload_sha256)=64)
    )""",
    """CREATE TABLE run_ordinary_ask_publications (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES run_ordinary_ask_claims(task_run_id),
        submission_id TEXT NOT NULL REFERENCES run_submissions(submission_id),
        persisted_transcript_cas TEXT NOT NULL CHECK(length(persisted_transcript_cas)=36),
        original_digest TEXT NOT NULL CHECK(length(original_digest)=64)
    )""",
)
_ORDINARY_ASK_NAMES = (
    "run_ordinary_ask_qualifications",
    "run_ordinary_ask_observations",
    "run_ordinary_ask_claims",
    "run_ordinary_ask_publications",
)
_ORDINARY_ASK_GUARDS = (
    *(
        f"""CREATE TRIGGER immutable_{table}_{operation.lower()}
    BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT,'immutable ordinary Ask'); END"""
        for table in _ORDINARY_ASK_NAMES
        for operation in ("UPDATE", "DELETE")
    ),
    """CREATE TRIGGER fresh_ordinary_ask_qualification BEFORE INSERT ON
        run_ordinary_ask_qualifications
    WHEN NOT EXISTS (SELECT 1 FROM run_ui_goal_origins o JOIN task_runs r USING(task_run_id)
        JOIN task_revisions t ON t.task_id=r.task_id AND t.revision=r.task_revision
        JOIN run_dialogue_references d USING(task_run_id)
        WHERE o.task_run_id=NEW.task_run_id AND o.kind='ordinary_ask' AND t.goal='' AND t.mode='ask'
        AND r.version=0 AND r.state='admitted' AND d.payload_sha256=NEW.references_digest)
    BEGIN SELECT RAISE(ABORT,'ordinary Ask requires fresh exact origin'); END""",
    """CREATE TRIGGER observed_ordinary_ask_output BEFORE INSERT ON run_ordinary_ask_observations
    WHEN NOT EXISTS (SELECT 1 FROM run_provider_attempts a JOIN run_ordinary_ask_qualifications q
        USING(task_run_id)
        WHERE a.provider_attempt_id=NEW.provider_attempt_id AND a.task_run_id=NEW.task_run_id
        AND a.request_digest=q.request_digest AND a.state='observed' AND a.ordinal=1)
    BEGIN SELECT RAISE(ABORT,'ordinary Ask observation not bound'); END""",
    """CREATE TRIGGER fresh_ordinary_ask_claim BEFORE INSERT ON run_ordinary_ask_claims
    WHEN NOT EXISTS (SELECT 1 FROM task_runs r JOIN run_ordinary_ask_observations o
        USING(task_run_id)
        JOIN task_revisions t ON t.task_id=r.task_id AND t.revision=r.task_revision
        JOIN run_ordinary_ask_qualifications q USING(task_run_id)
        JOIN run_dialogue_references d USING(task_run_id)
        JOIN run_provider_attempts a ON a.provider_attempt_id=o.provider_attempt_id
        AND a.task_run_id=r.task_run_id
        WHERE r.task_run_id=NEW.task_run_id AND r.version=1 AND r.state='running'
        AND NOT EXISTS (SELECT 1 FROM run_stop_requests f WHERE f.run_id=r.task_run_id
            AND f.principal_id=t.principal_id)
        AND NEW.payload=json_object(
            'assistant_message_id',q.assistant_message_id,'attempt_id',r.attempt_id,
            'created_at',NEW.created_at,'kind','synthetic_ordinary_ask_digest',
            'output_digest',o.output_digest,
            'parent_user_message_id',json_extract(d.payload,'$.ui_goal.message_id'),
            'principal_id',t.principal_id,'provider_attempt_id',a.provider_attempt_id,
            'receipt_digest',a.receipt_digest,'request_digest',a.request_digest,'schema_version',2,
            'session_id',t.session_id,'session_lineage_id',json_extract(d.payload,'$.session_lineage_id'),
            'source_transcript_cas',json_extract(d.payload,'$.admission_transcript_cas'),
            'submission_id',NEW.submission_id,'task_run_id',r.task_run_id,'version',NEW.version))
    BEGIN SELECT RAISE(ABORT,'ordinary Ask claim not current'); END""",
    """CREATE TRIGGER fresh_ordinary_ask_publication BEFORE INSERT ON run_ordinary_ask_publications
    WHEN NOT EXISTS (SELECT 1 FROM task_runs r JOIN run_ordinary_ask_claims c USING(task_run_id)
        JOIN run_submissions s USING(task_run_id)
        WHERE r.task_run_id=NEW.task_run_id AND r.version=2 AND r.state='result_submitted'
        AND s.submission_id=NEW.submission_id AND c.submission_id=s.submission_id
        AND NOT EXISTS (SELECT 1 FROM run_stop_requests f WHERE f.run_id=r.task_run_id))
    BEGIN SELECT RAISE(ABORT,'ordinary Ask publication not current'); END""",
)


def _ordinary_run_transition(run_id: str, prior: str, state: str, version: str) -> str:
    return f"""EXISTS (SELECT 1 FROM run_ordinary_ask_qualifications q
        WHERE q.task_run_id={run_id} AND (
        ({prior}='admitted' AND {state}='running' AND {version}=1
            AND EXISTS (SELECT 1 FROM run_provider_budgets b WHERE b.task_run_id=q.task_run_id))
        OR ({prior}='running' AND {state}='result_submitted' AND {version}=2
            AND EXISTS (SELECT 1 FROM run_submissions s JOIN run_ordinary_ask_claims c
        USING(task_run_id)
                WHERE s.task_run_id=q.task_run_id AND s.submission_id=c.submission_id))
        OR ((({prior}='result_submitted' AND {state}='accepted' AND {version}=3)
            OR ({prior}='accepted' AND {state}='completed' AND {version}=4))
            AND EXISTS (SELECT 1 FROM run_ordinary_ask_publications p WHERE
        p.task_run_id=q.task_run_id))))"""


_ORDINARY_ASK_ORIGIN_REPLACEMENTS = (
    f"""CREATE TRIGGER dormant_ui_run_transition BEFORE UPDATE ON task_runs
    WHEN NEW.state NOT IN ('admitted','recovery_required','aborted') AND
        {_dormant_ui_guard("OLD.task_run_id")}
        AND NOT
        {_ordinary_run_transition("OLD.task_run_id", "OLD.state", "NEW.state", "NEW.version")}
    BEGIN SELECT RAISE(ABORT,'UI reference execution not enabled'); END""",
    f"""CREATE TRIGGER dormant_ui_run_event BEFORE INSERT ON run_transitions
    WHEN NEW.state NOT IN ('admitted','recovery_required','aborted') AND
        {_dormant_ui_guard("NEW.task_run_id")}
        AND NOT ({
        _ordinary_run_transition("NEW.task_run_id", "NEW.prior_state", "NEW.state", "NEW.version")
    }
        AND ((NEW.state='running' AND NEW.authority='runtime' AND
        NEW.reason_code='ordinary_ask_synthetic_started')
          OR (NEW.state='result_submitted' AND NEW.authority='runtime' AND
        NEW.reason_code='ordinary_ask_digest_claimed')
          OR (NEW.state='accepted' AND NEW.authority='acceptance' AND
        NEW.reason_code='ordinary_ask_ui_accepted')
          OR (NEW.state='completed' AND NEW.authority='acceptance' AND
        NEW.reason_code='ordinary_ask_ui_completed')))
    BEGIN SELECT RAISE(ABORT,'UI reference execution not enabled'); END""",
    f"""CREATE TRIGGER dormant_ui_run_submissions BEFORE INSERT ON run_submissions
    WHEN {_dormant_ui_guard("NEW.task_run_id")}
        AND NOT EXISTS (SELECT 1 FROM run_ordinary_ask_claims c WHERE c.task_run_id=NEW.task_run_id
            AND c.submission_id=NEW.submission_id AND c.version=NEW.version AND
        c.created_at=NEW.created_at
            AND c.payload=NEW.payload AND c.payload_sha256=NEW.content_digest)
    BEGIN SELECT RAISE(ABORT,'UI reference execution not enabled'); END""",
)
_ORDINARY_ASK_PROVIDER_REPLACEMENTS = (
    f"""CREATE TRIGGER dormant_ui_provider_budget BEFORE INSERT ON run_provider_budgets
    WHEN {_dormant_ui_guard("NEW.task_run_id")}
        AND NOT EXISTS (SELECT 1 FROM run_ordinary_ask_qualifications q JOIN task_runs r
        USING(task_run_id)
            JOIN task_revisions t ON t.task_id=r.task_id AND t.revision=r.task_revision
            WHERE q.task_run_id=NEW.task_run_id AND r.version=0 AND r.state='admitted'
            AND t.principal_id=NEW.principal_id AND t.session_id=NEW.session_id AND
        r.attempt_id=NEW.run_attempt_id
            AND q.route_digest=NEW.route_digest AND q.reserved_tokens=NEW.amount_cap
            AND q.deadline_at=NEW.deadline_at AND NEW.unit='tokens' AND NEW.max_attempts=1)
    BEGIN SELECT RAISE(ABORT,'UI reference execution not enabled'); END""",
    f"""CREATE TRIGGER dormant_ui_provider_attempt BEFORE INSERT ON run_provider_attempts
    WHEN {_dormant_ui_guard("NEW.task_run_id")}
        AND NOT EXISTS (SELECT 1 FROM run_ordinary_ask_qualifications q JOIN task_runs r
        USING(task_run_id)
            WHERE q.task_run_id=NEW.task_run_id AND r.version=1 AND r.state='running'
            AND q.request_digest=NEW.request_digest AND q.reserved_tokens=NEW.reserved_amount AND
        NEW.ordinal=1)
    BEGIN SELECT RAISE(ABORT,'UI reference execution not enabled'); END""",
)


# v17 keeps every v16 synthetic fact byte-for-byte, and adds a distinct
# request-count qualification. A grant digest is consumed once across Runs.
# It is an independently verified deployment admission fact, not a balance
# or billing guarantee. No credential, wire body or output is persisted.
_ORDINARY_ASK_V17_TABLES = (
    _ORDINARY_ASK_TABLES[0]
    .replace(
        "reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens>max_output_tokens"
        "\n            AND reserved_tokens<=input_budget_bytes+max_output_tokens),",
        "reserved_tokens INTEGER,",
    )
    .replace(
        "qualification_kind TEXT NOT NULL CHECK(qualification_kind='synthetic_deepseek_text_v1')",
        """qualification_kind TEXT NOT NULL,
        grant_digest TEXT UNIQUE CHECK(grant_digest IS NULL OR length(grant_digest)=64),
        grant_binding_digest TEXT CHECK(
            grant_binding_digest IS NULL OR length(grant_binding_digest)=64),
        CHECK(
            (qualification_kind='synthetic_deepseek_text_v1'
                AND reserved_tokens IS NOT NULL AND reserved_tokens>max_output_tokens
                AND reserved_tokens<=input_budget_bytes+max_output_tokens AND grant_digest IS NULL
                AND grant_binding_digest IS NULL)
            OR (qualification_kind='official_deepseek_text_v1'
                AND reserved_tokens IS NULL AND grant_digest IS NOT NULL
                AND grant_binding_digest IS NOT NULL)
        )""",
    ),
    *_ORDINARY_ASK_TABLES[1:],
    """CREATE TABLE run_ordinary_ask_usage (
        task_run_id TEXT PRIMARY KEY NOT NULL REFERENCES
        run_ordinary_ask_qualifications(task_run_id),
        provider_attempt_id TEXT UNIQUE NOT NULL REFERENCES
        run_provider_attempts(provider_attempt_id),
        response_digest TEXT NOT NULL CHECK(length(response_digest)=64),
        prompt_tokens INTEGER NOT NULL CHECK(prompt_tokens BETWEEN 1 AND 1048576),
        completion_tokens INTEGER NOT NULL CHECK(completion_tokens BETWEEN 0 AND 4096),
        total_tokens INTEGER NOT NULL CHECK(total_tokens=prompt_tokens+completion_tokens
            AND total_tokens<=1048576)
    )""",
)
_ORDINARY_ASK_V17_NAMES = (*_ORDINARY_ASK_NAMES, "run_ordinary_ask_usage")
_ORDINARY_ASK_V17_GUARDS = (
    *(
        sql.replace(
            "'kind','synthetic_ordinary_ask_digest'",
            "'kind',CASE q.qualification_kind WHEN 'official_deepseek_text_v1' "
            "THEN 'official_ordinary_ask_digest' ELSE 'synthetic_ordinary_ask_digest' END",
        ).replace(
            "AND a.request_digest=q.request_digest AND a.state='observed' AND a.ordinal=1)",
            """AND a.request_digest=q.request_digest AND a.state='observed' AND a.ordinal=1
            AND (q.qualification_kind='synthetic_deepseek_text_v1'
                OR EXISTS (SELECT 1 FROM run_ordinary_ask_usage u WHERE u.task_run_id=q.task_run_id
                    AND u.provider_attempt_id=a.provider_attempt_id)))""",
        )
        for sql in _ORDINARY_ASK_GUARDS
    ),
    *(
        f"""CREATE TRIGGER immutable_run_ordinary_ask_usage_{operation.lower()}
    BEFORE {operation} ON run_ordinary_ask_usage
        BEGIN SELECT RAISE(ABORT,'immutable ordinary Ask'); END"""
        for operation in ("UPDATE", "DELETE")
    ),
    """CREATE TRIGGER observed_ordinary_ask_usage BEFORE INSERT ON run_ordinary_ask_usage
    WHEN NOT EXISTS (SELECT 1 FROM run_ordinary_ask_qualifications q JOIN run_provider_attempts a
        USING(task_run_id) JOIN run_provider_budgets b USING(task_run_id)
        WHERE q.task_run_id=NEW.task_run_id AND a.provider_attempt_id=NEW.provider_attempt_id
        AND q.qualification_kind='official_deepseek_text_v1' AND a.request_digest=q.request_digest
        AND a.state='observed' AND a.ordinal=1 AND a.reserved_amount=1 AND a.charged_amount=1
        AND b.unit='requests' AND b.amount_cap=1 AND b.max_attempts=1
        AND NEW.completion_tokens<=q.max_output_tokens)
    BEGIN SELECT RAISE(ABORT,'ordinary Ask usage not bound'); END""",
)
_ORDINARY_ASK_V17_ORIGIN_REPLACEMENTS = tuple(
    sql.replace(
        "NEW.reason_code='ordinary_ask_synthetic_started'",
        """NEW.reason_code=(
            SELECT CASE qualification_kind WHEN 'official_deepseek_text_v1'
                THEN 'ordinary_ask_official_started' ELSE 'ordinary_ask_synthetic_started' END
            FROM run_ordinary_ask_qualifications WHERE task_run_id=NEW.task_run_id)""",
    )
    for sql in _ORDINARY_ASK_ORIGIN_REPLACEMENTS
)
_ORDINARY_ASK_V17_PROVIDER_REPLACEMENTS = tuple(
    sql.replace(
        "q.reserved_tokens=NEW.amount_cap",
        "(CASE q.qualification_kind WHEN 'official_deepseek_text_v1' "
        "THEN 1 ELSE q.reserved_tokens END)=NEW.amount_cap",
    )
    .replace(
        "NEW.unit='tokens'",
        "NEW.unit=(CASE q.qualification_kind WHEN 'official_deepseek_text_v1' "
        "THEN 'requests' ELSE 'tokens' END)",
    )
    .replace(
        "q.reserved_tokens=NEW.reserved_amount",
        "(CASE q.qualification_kind WHEN 'official_deepseek_text_v1' "
        "THEN 1 ELSE q.reserved_tokens END)=NEW.reserved_amount",
    )
    for sql in _ORDINARY_ASK_PROVIDER_REPLACEMENTS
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
            if version in {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}:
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
                    dialogue_references=version >= 13,
                    ui_reference_origins=version >= 14,
                    provider_budget=version >= 15,
                    ordinary_ask=version >= 16,
                    official_ask=version >= 17,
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
                    self._upgrade_dialogue_references(conn)
                if version < 14:
                    self._upgrade_ui_reference_origins(conn)
                if version < 15:
                    self._upgrade_provider_budget(conn)
                if version < 16:
                    self._upgrade_ordinary_ask(conn)
                if version < 17:
                    self._upgrade_official_ask(conn)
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
                self._upgrade_dialogue_references(conn)
                self._upgrade_ui_reference_origins(conn)
                self._upgrade_provider_budget(conn)
                self._upgrade_ordinary_ask(conn)
                self._upgrade_official_ask(conn)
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
            self._upgrade_dialogue_references(conn)
            self._upgrade_ui_reference_origins(conn)
            self._upgrade_provider_budget(conn)
            self._upgrade_ordinary_ask(conn)
            self._upgrade_official_ask(conn)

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
        dialogue_references: bool = False,
        ui_reference_origins: bool = False,
        provider_budget: bool = False,
        ordinary_ask: bool = False,
        official_ask: bool = False,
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
        if dialogue_references:
            columns["run_dialogue_references"] = ("task_run_id", "payload", "payload_sha256")

            def normalize(sql: str) -> str:
                return " ".join(sql.rstrip(";").split())

            actual = {
                normalize(row[0])
                for row in conn.execute(
                    "SELECT sql FROM sqlite_master WHERE tbl_name='run_dialogue_references' "
                    "AND sql IS NOT NULL"
                )
            }
            if actual != {normalize(sql) for sql in _DIALOGUE_REFERENCE_SCHEMA}:
                raise RuntimeError("Unsupported task/run v13 dialogue reference schema")
        if ui_reference_origins:
            columns["run_ui_goal_origins"] = ("task_run_id", "kind")
            expected = _UI_REFERENCE_ORIGIN_SCHEMA + _UI_REFERENCE_DORMANT_GUARDS
            if ordinary_ask:
                expected = _ORDINARY_ASK_ORIGIN_SCHEMA + _UI_REFERENCE_DORMANT_GUARDS
                expected = tuple(
                    sql
                    for sql in expected
                    if not any(
                        sql.startswith(f"CREATE TRIGGER {name} ")
                        for name in (
                            "dormant_ui_run_transition",
                            "dormant_ui_run_event",
                            "dormant_ui_run_submissions",
                        )
                    )
                ) + (
                    _ORDINARY_ASK_V17_ORIGIN_REPLACEMENTS
                    if official_ask
                    else _ORDINARY_ASK_ORIGIN_REPLACEMENTS
                )
            origin_objects = {
                " ".join(row[0].rstrip(";").split())
                for row in conn.execute(
                    "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND "
                    "(tbl_name='run_ui_goal_origins' OR (name LIKE 'dormant_ui_%' "
                    "AND tbl_name NOT IN ('run_provider_budgets','run_provider_attempts')))"
                )
            }
            if origin_objects != {" ".join(sql.rstrip(";").split()) for sql in expected}:
                raise RuntimeError("Unsupported task/run v14 UI reference origin schema")
        if provider_budget:
            columns["run_provider_budgets"] = (
                "task_run_id",
                "principal_id",
                "session_id",
                "run_attempt_id",
                "route_digest",
                "unit",
                "amount_cap",
                "max_attempts",
                "deadline_at",
            )
            columns["run_provider_attempts"] = (
                "provider_attempt_id",
                "task_run_id",
                "request_nonce",
                "ordinal",
                "request_digest",
                "reserved_amount",
                "state",
                "charged_amount",
                "receipt_digest",
                "admitted_at",
                "settled_at",
            )
            actual = {
                " ".join(row[0].rstrip(";").split())
                for row in conn.execute(
                    "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL "
                    "AND tbl_name IN ('run_provider_budgets','run_provider_attempts')"
                )
            }
            expected_provider: tuple[str, ...] = _PROVIDER_BUDGET_SCHEMA
            if ordinary_ask:
                expected_provider = tuple(
                    sql
                    for sql in expected_provider
                    if not sql.startswith("CREATE TRIGGER dormant_ui_provider_")
                ) + (
                    _ORDINARY_ASK_V17_PROVIDER_REPLACEMENTS
                    if official_ask
                    else _ORDINARY_ASK_PROVIDER_REPLACEMENTS
                )
            if actual != {" ".join(sql.rstrip(";").split()) for sql in expected_provider}:
                raise RuntimeError("Unsupported task/run v15 provider budget schema")
        if ordinary_ask:
            columns.update(
                {
                    "run_ordinary_ask_qualifications": (
                        "task_run_id",
                        "max_output_tokens",
                        "input_budget_bytes",
                        "route_digest",
                        "request_digest",
                        "reserved_tokens",
                        "deadline_at",
                        "assistant_message_id",
                        "references_digest",
                        "qualification_kind",
                    ),
                    "run_ordinary_ask_observations": (
                        "task_run_id",
                        "provider_attempt_id",
                        "output_digest",
                    ),
                    "run_ordinary_ask_claims": (
                        "task_run_id",
                        "submission_id",
                        "version",
                        "created_at",
                        "payload",
                        "payload_sha256",
                    ),
                    "run_ordinary_ask_publications": (
                        "task_run_id",
                        "submission_id",
                        "persisted_transcript_cas",
                        "original_digest",
                    ),
                }
            )
            if official_ask:
                columns["run_ordinary_ask_qualifications"] += (
                    "grant_digest",
                    "grant_binding_digest",
                )
                columns["run_ordinary_ask_usage"] = (
                    "task_run_id",
                    "provider_attempt_id",
                    "response_digest",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                )
            actual = {
                " ".join(row[0].rstrip(";").split())
                for row in conn.execute(
                    "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL "
                    "AND tbl_name LIKE 'run_ordinary_ask_%'"
                )
            }
            if actual != {
                " ".join(sql.rstrip(";").split())
                for sql in (
                    _ORDINARY_ASK_V17_TABLES + _ORDINARY_ASK_V17_GUARDS
                    if official_ask
                    else _ORDINARY_ASK_TABLES + _ORDINARY_ASK_GUARDS
                )
            }:
                raise RuntimeError("Unsupported task/run v16 ordinary Ask schema")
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
        if tables != set(columns) or not required <= triggers:
            raise RuntimeError("Unsupported task/run current schema")
        for table, names in columns.items():
            if tuple(row[1] for row in conn.execute(f"PRAGMA table_info({table})")) != names:
                raise RuntimeError("Unsupported task/run current schema")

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
    def _upgrade_dialogue_references(conn: sqlite3.Connection) -> None:
        for statement in _DIALOGUE_REFERENCE_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 13")

    @staticmethod
    def _upgrade_ui_reference_origins(conn: sqlite3.Connection) -> None:
        for statement in _UI_REFERENCE_ORIGIN_SCHEMA + _UI_REFERENCE_DORMANT_GUARDS:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 14")

    @staticmethod
    def _upgrade_provider_budget(conn: sqlite3.Connection) -> None:
        for statement in _PROVIDER_BUDGET_SCHEMA:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 15")

    @staticmethod
    def _upgrade_ordinary_ask(conn: sqlite3.Connection) -> None:
        # Distinct immutable origin prevents activation of any prior dormant row.
        # Drop all known origin-referencing triggers before table rename; otherwise
        # SQLite rewrites their references to the temporary old table.
        for statement in (
            _UI_REFERENCE_ORIGIN_SCHEMA[1:]
            + _UI_REFERENCE_DORMANT_GUARDS
            + _PROVIDER_BUDGET_SCHEMA[-2:]
        ):
            name = statement.split()[2]
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("ALTER TABLE run_ui_goal_origins RENAME TO run_ui_goal_origins_v15")
        conn.execute(_ORDINARY_ASK_ORIGIN_SCHEMA[0])
        conn.execute("INSERT INTO run_ui_goal_origins SELECT * FROM run_ui_goal_origins_v15")
        conn.execute("DROP TABLE run_ui_goal_origins_v15")
        retained = tuple(
            sql
            for sql in _UI_REFERENCE_DORMANT_GUARDS
            if not any(
                sql.startswith(f"CREATE TRIGGER {name} ")
                for name in (
                    "dormant_ui_run_transition",
                    "dormant_ui_run_event",
                    "dormant_ui_run_submissions",
                )
            )
        )
        for statement in (
            _ORDINARY_ASK_ORIGIN_SCHEMA[1:]
            + _ORDINARY_ASK_TABLES
            + _ORDINARY_ASK_GUARDS
            + retained
            + _ORDINARY_ASK_ORIGIN_REPLACEMENTS
            + _ORDINARY_ASK_PROVIDER_REPLACEMENTS
        ):
            conn.execute(statement)
        conn.execute("PRAGMA user_version=16")

    @staticmethod
    def _upgrade_official_ask(conn: sqlite3.Connection) -> None:
        # Keep migration atomic with FK enforcement. Remove the known trigger
        # references before renaming the old four-table dependency chain.
        for statement in (
            _ORDINARY_ASK_GUARDS
            + _ORDINARY_ASK_ORIGIN_REPLACEMENTS
            + _ORDINARY_ASK_PROVIDER_REPLACEMENTS
        ):
            conn.execute(f"DROP TRIGGER {statement.split()[2]}")
        for table in _ORDINARY_ASK_NAMES:
            conn.execute(f"ALTER TABLE {table} RENAME TO {table}_v16")
        for statement in _ORDINARY_ASK_V17_TABLES:
            conn.execute(statement)
        conn.execute(
            "INSERT INTO run_ordinary_ask_qualifications SELECT *,NULL,NULL "
            "FROM run_ordinary_ask_qualifications_v16"
        )
        for table in _ORDINARY_ASK_NAMES[1:]:
            conn.execute(f"INSERT INTO {table} SELECT * FROM {table}_v16")
        for table in reversed(_ORDINARY_ASK_NAMES):
            conn.execute(f"DROP TABLE {table}_v16")
        for statement in (
            _ORDINARY_ASK_V17_GUARDS
            + _ORDINARY_ASK_V17_ORIGIN_REPLACEMENTS
            + _ORDINARY_ASK_V17_PROVIDER_REPLACEMENTS
        ):
            conn.execute(statement)
        # Do not silently migrate corrupt qualified facts. This reads only
        # exact scoped metadata, never raw UI history/provider credentials.
        for row in conn.execute(
            "SELECT q.task_run_id,t.principal_id,t.session_id "
            "FROM run_ordinary_ask_qualifications q JOIN task_runs r USING(task_run_id) "
            "JOIN task_revisions t ON t.task_id=r.task_id AND t.revision=r.task_revision"
        ):
            scope = RunScope(row["principal_id"], row["session_id"])
            run = TaskRunStore._record(
                scope, TaskRunStore._owned_row(conn, scope, row["task_run_id"])
            )
            q = TaskRunStore._ordinary_qualification(conn, run)
            env = TaskRunStore._provider_envelope(conn, run)
            if (
                q is None
                or q.qualification_kind != SYNTHETIC_ASK
                or env is None
                or env.unit is not q.unit
                or env.amount_cap != q.reserved_amount
                or env.route_digest != q.route_digest
                or env.max_attempts != 1
                or env.deadline_at != q.deadline_at
            ):
                raise RunStateCorruptError("Invalid v16 qualification")
            TaskRunStore._provider_attempt_rows(conn, env)
            if (
                conn.execute(
                    "SELECT 1 FROM run_ordinary_ask_claims WHERE task_run_id=?", (run.task_run_id,)
                ).fetchone()
                is not None
            ):
                TaskRunStore._read_ordinary_claim(conn, run)
        if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise RunStateCorruptError("Invalid v16 foreign key")
        conn.execute("PRAGMA user_version=17")

    @staticmethod
    def _check_dialogue_reference_binding(
        conn: sqlite3.Connection, scope: RunScope, run_id: str, references: DialogueReferences
    ) -> sqlite3.Row:
        row = TaskRunStore._owned_row(conn, scope, run_id)
        revision = conn.execute(
            "SELECT request_fingerprint FROM task_revisions WHERE task_id=? AND revision=?",
            (row["task_id"], row["task_revision"]),
        ).fetchone()
        if revision is None or (
            references.scope,
            references.task_run_id,
            references.task_id,
            references.task_revision,
            references.attempt_id,
            references.admission_request_fingerprint,
        ) != (scope, run_id, row["task_id"], row["task_revision"], row["attempt_id"], revision[0]):
            raise RunConflictError("Dialogue reference admission binding mismatch")
        return row

    def bind_dialogue_references(
        self,
        scope: RunScope,
        run_id: str,
        *,
        expected_version: int,
        expected_transcript_revision: str,
        expected_session_lineage_id: str,
        expected_ui_goal: UIGoalReference | None,
        references: DialogueReferences,
    ) -> None:
        """Dormant trusted-only storage seam, never a UI transcript CAS operation.

        Caller must provide the independently verified UI admission revision. This
        store compares the supplied snapshot identity and exact fresh Run binding;
        it cannot lock another database or prove that UI originals still survive.
        Existing raw goal storage remains unchanged: do not activate this seam until
        typed UI-origin admission and live resolver/erase coordination are complete.
        """
        if type(references) is not DialogueReferences:
            raise ValueError("Typed dialogue references required")
        if type(expected_version) is not int or expected_version != 0:
            raise RunConflictError("Fresh Run admission required")
        if references.admission_transcript_cas != expected_transcript_revision:
            raise RunConflictError("Dialogue reference transcript snapshot mismatch")
        if references.session_lineage_id != expected_session_lineage_id:
            raise RunConflictError("Dialogue reference session lineage mismatch")
        if expected_ui_goal is not None and type(expected_ui_goal) is not UIGoalReference:
            raise ValueError("Typed expected UI goal reference required")
        if references.ui_goal != expected_ui_goal:
            raise RunConflictError("Dialogue reference explicit UI goal mismatch")
        payload = references.to_json()
        # Roundtrip even trusted constructed values: no ambiguous storage encoding.
        if DialogueReferences.from_json(payload) != references:
            raise ValueError("Invalid dialogue references")
        checksum = sha256_hex(payload)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self._check_dialogue_reference_binding(conn, scope, run_id, references)
            if conn.execute(
                "SELECT 1 FROM run_ui_goal_origins WHERE task_run_id=?", (run_id,)
            ).fetchone():
                raise RunConflictError("UI-origin metadata must be bound at admission")
            if row["version"] != expected_version or row["state"] != RunState.ADMITTED:
                raise RunConflictError("Fresh Run admission required")
            if (
                conn.execute(
                    "SELECT 1 FROM run_stop_requests WHERE principal_id=? AND run_id=?",
                    (scope.principal_id, run_id),
                ).fetchone()
                is not None
            ):
                raise RunConflictError("Stopped Run cannot bind dialogue references")
            existing = conn.execute(
                "SELECT payload, payload_sha256 FROM run_dialogue_references WHERE task_run_id=?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                if tuple(existing) != (payload, checksum):
                    raise RunConflictError("Immutable dialogue reference mismatch")
                return
            conn.execute(
                "INSERT INTO run_dialogue_references VALUES (?, ?, ?)", (run_id, payload, checksum)
            )

    def get_dialogue_references(self, scope: RunScope, run_id: str) -> DialogueReferences | None:
        """Read exact metadata only; missing means unknown, never empty dialogue."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._owned_row(conn, scope, run_id)
            row = conn.execute(
                "SELECT payload, payload_sha256 FROM run_dialogue_references WHERE task_run_id=?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            try:
                references = DialogueReferences.from_json(row["payload"])
                if sha256_hex(row["payload"]) != row["payload_sha256"]:
                    raise ValueError("Dialogue reference digest mismatch")
                self._check_dialogue_reference_binding(conn, scope, run_id, references)
            except (ValueError, TypeError) as exc:
                raise RunStateCorruptError("Invalid stored dialogue reference metadata") from exc
            return references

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
            if self._pending_provider_count(conn, scope.principal_id, task_run_id):
                raise RunConflictError("Provider attempt unresolved")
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
        if TaskRunStore._ordinary_qualification(conn, run) is not None:
            raise LookupError("Legacy submission unavailable for reference-only Ask")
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

    @staticmethod
    def _ordinary_claim_material(
        conn: sqlite3.Connection, run: TaskRun
    ) -> tuple[OrdinaryAskQualification, DialogueReferences, sqlite3.Row]:
        qualification = TaskRunStore._ordinary_qualification(conn, run)
        if qualification is None:
            raise RunConflictError("Qualified ordinary Ask required")
        metadata = conn.execute(
            "SELECT payload FROM run_dialogue_references WHERE task_run_id=?", (run.task_run_id,)
        ).fetchone()
        refs = DialogueReferences.from_json(metadata[0])
        if refs.ui_goal is None:
            raise RunStateCorruptError("Missing ordinary Ask goal reference")
        observation = conn.execute(
            "SELECT o.output_digest,a.provider_attempt_id,a.request_digest, "
            "a.receipt_digest,a.state,a.ordinal,a.request_nonce "
            "FROM run_ordinary_ask_observations o "
            "JOIN run_provider_attempts a USING(provider_attempt_id) "
            "WHERE o.task_run_id=? AND a.task_run_id=o.task_run_id",
            (run.task_run_id,),
        ).fetchone()
        if (
            observation is None
            or observation["state"] != "observed"
            or observation["ordinal"] != 1
            or observation["request_digest"] != qualification.request_digest
        ):
            raise RunConflictError("No exact producing observation")
        env = TaskRunStore._provider_envelope(conn, run)
        if (
            env is None
            or env.route_digest != qualification.route_digest
            or env.unit is not qualification.unit
            or env.amount_cap != qualification.reserved_amount
            or env.max_attempts != 1
            or env.deadline_at != qualification.deadline_at
        ):
            raise RunStateCorruptError("Invalid ordinary Ask budget binding")
        rows, pending, _, _ = TaskRunStore._provider_attempt_rows(conn, env)
        if (
            pending
            or len(rows) != 1
            or rows[0]["provider_attempt_id"] != observation["provider_attempt_id"]
        ):
            raise RunConflictError("Ordinary Ask attempt unsettled")
        if qualification.qualification_kind == OFFICIAL_ASK:
            usage = conn.execute(
                "SELECT * FROM run_ordinary_ask_usage WHERE task_run_id=?", (run.task_run_id,)
            ).fetchone()
            try:
                if (
                    usage is None
                    or usage["provider_attempt_id"] != observation["provider_attempt_id"]
                ):
                    raise ValueError("Missing official usage")
                tokens = checked_official_usage(
                    (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]),
                    qualification.max_output_tokens,
                )
                checked_provider_digest(usage["response_digest"])
                digest = sha256_hex(
                    canonical_json(
                        {
                            "protocol": "official_text_receipt_v1",
                            "route_digest": qualification.route_digest,
                            "request_digest": qualification.request_digest,
                            "request_nonce": observation["request_nonce"],
                            "provider_attempt_id": observation["provider_attempt_id"],
                            "receipt_kind": "response",
                            "status_code": 200,
                            "response_digest": usage["response_digest"],
                            "outcome": "observed",
                            "reported_amount": 1,
                            "output_digest": observation["output_digest"],
                            "reported_tokens": list(tokens),
                        }
                    )
                )
                if digest != observation["receipt_digest"]:
                    raise ValueError("Official usage receipt mismatch")
            except (TypeError, ValueError) as exc:
                raise RunStateCorruptError("Official Ask observation corrupt") from exc
        return qualification, refs, observation

    @staticmethod
    def _make_ordinary_claim(
        run: TaskRun,
        qualification: OrdinaryAskQualification,
        refs: DialogueReferences,
        observation: sqlite3.Row,
        submission_id: str,
        created_at: str,
    ) -> OrdinaryAskPublicationClaim:
        if refs.ui_goal is None:
            raise RunStateCorruptError("Missing ordinary Ask goal reference")
        return OrdinaryAskPublicationClaim(
            run.scope,
            run.task_run_id,
            run.attempt_id,
            submission_id,
            2,
            created_at,
            refs.session_lineage_id,
            qualification.assistant_message_id,
            refs.ui_goal.message_id,
            refs.admission_transcript_cas,
            observation["provider_attempt_id"],
            observation["request_digest"],
            observation["receipt_digest"],
            observation["output_digest"],
            qualification.qualification_kind,
        )

    @staticmethod
    def _read_ordinary_claim(conn: sqlite3.Connection, run: TaskRun) -> OrdinaryAskPublicationClaim:
        row = conn.execute(
            "SELECT c.*,s.payload AS submission_payload,s.content_digest AS submission_digest,"
            "s.created_at AS submission_created_at,s.version AS submission_version, "
            "s.submission_id AS actual_submission_id "
            "FROM run_ordinary_ask_claims c JOIN run_submissions s USING(task_run_id) "
            "WHERE c.task_run_id=?",
            (run.task_run_id,),
        ).fetchone()
        if row is None:
            if (
                conn.execute(
                    "SELECT 1 FROM run_submissions WHERE task_run_id=?", (run.task_run_id,)
                ).fetchone()
                is not None
            ):
                raise RunStateCorruptError("Ordinary Ask submission has no claim")
            raise LookupError("Ordinary Ask claim unavailable")
        qualification, refs, observation = TaskRunStore._ordinary_claim_material(conn, run)
        claim = TaskRunStore._make_ordinary_claim(
            run, qualification, refs, observation, row["submission_id"], row["created_at"]
        )
        canonical = canonical_json(claim.payload())
        event = conn.execute(
            "SELECT * FROM run_transitions WHERE task_run_id=? AND version=2", (run.task_run_id,)
        ).fetchone()
        if (
            row["payload"] != canonical
            or row["payload_sha256"] != claim.content_digest
            or row["submission_payload"] != canonical
            or row["submission_digest"] != claim.content_digest
            or row["submission_created_at"] != claim.created_at
            or row["submission_version"] != 2
            or row["version"] != 2
            or row["actual_submission_id"] != claim.submission_id
            or event is None
            or event["state"] != RunState.RESULT_SUBMITTED
            or event["submission_id"] != claim.submission_id
            or event["occurred_at"] != claim.created_at
        ):
            raise RunStateCorruptError("Ordinary Ask claim integrity invalid")
        return claim

    def claim_ordinary_ask_publication(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        provider_attempt_id: str,
        request_digest: str,
        receipt_digest: str,
        output_digest: str,
        assistant_message_id: str,
    ) -> OrdinaryAskPublicationClaim:
        """One digest-only nonaccepted result; no raw text or automatic retry."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            if (
                type(expected_version) is not int
                or expected_version != 1
                or run.version != expected_version
                or run.state != RunState.RUNNING
            ):
                raise RunConflictError("Ordinary Ask claim requires fresh running version")
            qualification, refs, observation = self._ordinary_claim_material(conn, run)
            if self._provider_stop_requested(conn, run) or checked_provider_time(
                qualification.deadline_at
            ) <= datetime.now(UTC):
                raise RunStopError("ordinary_ask_publication_closed")
            claim = self._make_ordinary_claim(
                run, qualification, refs, observation, str(uuid4()), datetime.now(UTC).isoformat()
            )
            if (
                claim.provider_attempt_id,
                claim.request_digest,
                claim.receipt_digest,
                claim.output_digest,
                claim.assistant_message_id,
            ) != (
                provider_attempt_id,
                request_digest,
                receipt_digest,
                output_digest,
                assistant_message_id,
            ):
                raise RunConflictError("Ordinary Ask producing identity mismatch")
            payload = canonical_json(claim.payload())
            conn.execute(
                "INSERT INTO run_ordinary_ask_claims VALUES (?,?,?,?,?,?)",
                (
                    task_run_id,
                    claim.submission_id,
                    claim.version,
                    claim.created_at,
                    payload,
                    claim.content_digest,
                ),
            )
            conn.execute(
                "INSERT INTO run_submissions VALUES (?,?,?,?,?,?)",
                (
                    claim.submission_id,
                    task_run_id,
                    claim.version,
                    payload,
                    claim.content_digest,
                    claim.created_at,
                ),
            )
            self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=1,
                state=RunState.RESULT_SUBMITTED,
                authority=TransitionAuthority.RUNTIME,
                reason_code="ordinary_ask_digest_claimed",
                now=claim.created_at,
                submission_id=claim.submission_id,
                ordinary_ask=True,
            )
            return claim

    def _check_ordinary_ask_publication_current(
        self,
        conn: sqlite3.Connection,
        scope: RunScope,
        task_run_id: str,
        claim: OrdinaryAskPublicationClaim,
    ) -> None:
        run = self._record(scope, self._owned_row(conn, scope, task_run_id))
        qualification = self._ordinary_qualification(conn, run)
        if (
            qualification is None
            or run.state != RunState.RESULT_SUBMITTED
            or run.version != 2
            or type(claim) is not OrdinaryAskPublicationClaim
            or self._read_ordinary_claim(conn, run) != claim
        ):
            raise RunConflictError("Ordinary Ask claim unavailable")
        if self._provider_stop_requested(conn, run) or checked_provider_time(
            qualification.deadline_at
        ) <= datetime.now(UTC):
            raise RunStopError("ordinary_ask_publication_closed")

    def check_ordinary_ask_publication_pending(
        self, scope: RunScope, task_run_id: str, *, claim: OrdinaryAskPublicationClaim
    ) -> None:
        """Read-only pre-publication check; caller must preserve its independent UI/STOP fence."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            self._check_ordinary_ask_publication_current(conn, scope, task_run_id, claim)

    @contextmanager
    def hold_ordinary_ask_publication_fence(
        self, scope: RunScope, task_run_id: str, *, claim: OrdinaryAskPublicationClaim
    ) -> Iterator[None]:
        """Serialize durable STOP against the exact UI CAS publication only.

        Trusted UI caller holds its generation/Hub mutation lock. The fence
        and UI CAS must run in one synchronous worker with no dependency on
        event-loop progress or callbacks. This transaction admits no effect
        and performs no network work. A separately committed UI original
        remains historical if later Run acceptance fails.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_ordinary_ask_publication_current(conn, scope, task_run_id, claim)
            yield

    def accept_ordinary_ask_publication(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        claim: OrdinaryAskPublicationClaim,
        receipt: OrdinaryAskPublicationReceipt,
    ) -> TaskRun:
        """Accept only independently proven exact persisted UI original.

        No cross-DB atomicity or replay.
        """
        if (
            type(claim) is not OrdinaryAskPublicationClaim
            or type(receipt) is not OrdinaryAskPublicationReceipt
        ):
            raise RunConflictError("Typed ordinary Ask publication proof required")
        receipt.__post_init__()
        if (
            receipt.scope,
            receipt.session_lineage_id,
            receipt.assistant_message_id,
            receipt.parent_user_message_id,
            receipt.source_transcript_cas,
            receipt.output_digest,
        ) != (
            claim.scope,
            claim.session_lineage_id,
            claim.assistant_message_id,
            claim.parent_user_message_id,
            claim.source_transcript_cas,
            claim.output_digest,
        ):
            raise RunConflictError("Ordinary Ask UI publication mismatch")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            qualification = self._ordinary_qualification(conn, run)
            if (
                qualification is None
                or run.state != RunState.RESULT_SUBMITTED
                or run.version != 2
                or self._read_ordinary_claim(conn, run) != claim
            ):
                raise RunConflictError("Ordinary Ask publication is not current")
            if self._provider_stop_requested(conn, run) or checked_provider_time(
                qualification.deadline_at
            ) <= datetime.now(UTC):
                raise RunStopError("ordinary_ask_publication_closed")
            conn.execute(
                "INSERT INTO run_ordinary_ask_publications VALUES (?,?,?,?)",
                (
                    task_run_id,
                    claim.submission_id,
                    receipt.persisted_transcript_cas,
                    receipt.original_digest,
                ),
            )
            now = datetime.now(UTC).isoformat()
            accepted = self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=2,
                state=RunState.ACCEPTED,
                authority=TransitionAuthority.ACCEPTANCE,
                reason_code="ordinary_ask_ui_accepted",
                now=now,
                acceptance=True,
                ordinary_ask=True,
            )
            return self._transition(
                conn,
                scope,
                task_run_id,
                expected_version=accepted.version,
                state=RunState.COMPLETED,
                authority=TransitionAuthority.ACCEPTANCE,
                reason_code="ordinary_ask_ui_completed",
                now=now,
                acceptance=True,
                ordinary_ask=True,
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
                "INSERT INTO run_transitions "
                "(task_run_id, version, prior_state, state, authority, reason_code, occurred_at) "
                "VALUES (?, 0, NULL, ?, ?, ?, ?)",
                (run_id, RunState.ADMITTED, TransitionAuthority.RUNTIME, "request_accepted", now),
            )
            return self._record(scope, self._owned_row(conn, scope, run_id))

    def admit_ui_reference(
        self,
        scope: RunScope,
        *,
        request_key: str,
        mode: str,
        request_fingerprint: str,
        proof: UIReferenceAdmission,
        expected_transcript_revision: str,
        expected_session_lineage_id: str,
        expected_ui_goal: UIGoalReference,
        require_new: bool = True,
    ) -> TaskRun:
        run, _ = self._admit_ui_reference(
            scope,
            request_key=request_key,
            mode=mode,
            request_fingerprint=request_fingerprint,
            proof=proof,
            expected_transcript_revision=expected_transcript_revision,
            expected_session_lineage_id=expected_session_lineage_id,
            expected_ui_goal=expected_ui_goal,
            require_new=require_new,
        )
        return run

    def admit_qualified_ordinary_ask(
        self,
        scope: RunScope,
        *,
        request_key: str,
        request_fingerprint: str,
        proof: UIReferenceAdmission,
        expected_transcript_revision: str,
        expected_session_lineage_id: str,
        expected_ui_goal: UIGoalReference,
        qualification: OrdinaryAskQualification,
    ) -> tuple[TaskRun, ProviderBudgetEnvelope]:
        """Fresh synthetic Ask only. Trusted caller independently proves owned durable user turn."""
        if (
            type(qualification) is not OrdinaryAskQualification
            or qualification.qualification_kind != SYNTHETIC_ASK
        ):
            raise RunConflictError("Exact synthetic ordinary Ask qualification required")
        run, env = self._admit_ui_reference(
            scope,
            request_key=request_key,
            mode="ask",
            request_fingerprint=request_fingerprint,
            proof=proof,
            expected_transcript_revision=expected_transcript_revision,
            expected_session_lineage_id=expected_session_lineage_id,
            expected_ui_goal=expected_ui_goal,
            qualification=qualification,
        )
        if env is None:
            raise RunStateCorruptError("Missing qualified Ask envelope")
        return run, env

    def admit_official_ordinary_ask(
        self,
        scope: RunScope,
        *,
        request_key: str,
        request_fingerprint: str,
        proof: UIReferenceAdmission,
        expected_transcript_revision: str,
        expected_session_lineage_id: str,
        expected_ui_goal: UIGoalReference,
        qualification: OrdinaryAskQualification,
        grant: OfficialAskGrant,
    ) -> tuple[TaskRun, ProviderBudgetEnvelope]:
        """Trusted explicit one-use official admission; no ordinary fallback."""
        if (
            type(qualification) is not OrdinaryAskQualification
            or qualification.qualification_kind != OFFICIAL_ASK
            or type(grant) is not OfficialAskGrant
        ):
            raise RunConflictError("Exact official Ask grant required")
        grant.__post_init__()
        if (
            grant.scope != scope
            or grant.request_key != request_key
            or grant.request_digest != qualification.request_digest
            or grant.route_digest != qualification.route_digest
            or grant.grant_digest != qualification.grant_digest
            or grant.binding_digest != qualification.grant_binding_digest
            or checked_provider_time(grant.expires_at)
            < checked_provider_time(qualification.deadline_at)
            or checked_provider_time(grant.expires_at) <= datetime.now(UTC)
        ):
            raise RunConflictError("Official Ask grant mismatch")
        run, env = self._admit_ui_reference(
            scope,
            request_key=request_key,
            mode="ask",
            request_fingerprint=request_fingerprint,
            proof=proof,
            expected_transcript_revision=expected_transcript_revision,
            expected_session_lineage_id=expected_session_lineage_id,
            expected_ui_goal=expected_ui_goal,
            qualification=qualification,
            official_grant=grant,
        )
        if env is None:
            raise RunStateCorruptError("Missing official Ask envelope")
        return run, env

    def _admit_ui_reference(
        self,
        scope: RunScope,
        *,
        request_key: str,
        mode: str,
        request_fingerprint: str,
        proof: UIReferenceAdmission,
        expected_transcript_revision: str,
        expected_session_lineage_id: str,
        expected_ui_goal: UIGoalReference,
        require_new: bool = True,
        qualification: OrdinaryAskQualification | None = None,
        official_grant: OfficialAskGrant | None = None,
    ) -> tuple[TaskRun, ProviderBudgetEnvelope | None]:
        """Dormant trusted-only admission. No raw goal, no cross-DB CAS or execution.

        UI source proof must be obtained independently from current owned durable
        originals. This store checks its supplied identity and binds references to
        the new Run transaction; it cannot protect a different database from erase.
        """
        if (
            type(proof) is not UIReferenceAdmission
            or type(proof.scope) is not RunScope
            or proof.scope != scope
            or type(expected_ui_goal) is not UIGoalReference
            or proof.ui_goal != expected_ui_goal
            or proof.admission_transcript_cas != expected_transcript_revision
            or proof.session_lineage_id != expected_session_lineage_id
        ):
            raise RunConflictError("UI admission snapshot mismatch")
        if qualification is not None:
            if (
                type(qualification) is not OrdinaryAskQualification
                or not require_new
                or mode != "ask"
                or (qualification.qualification_kind == OFFICIAL_ASK)
                != (official_grant is not None)
            ):
                raise RunConflictError("Exact fresh ordinary Ask required")
            qualification.__post_init__()
            if (
                not proof.inputs
                or any(ref.lane != "chat" for ref in proof.inputs)
                or proof.inputs[-1].message_id != proof.ui_goal.message_id
                or proof.inputs[-1].role != "user"
                or len(proof.ui_goal.message_id) != 32
                or qualification.assistant_message_id in {ref.message_id for ref in proof.inputs}
                or checked_provider_time(qualification.deadline_at) <= datetime.now(UTC)
            ):
                raise RunConflictError("Ordinary Ask source or deadline unavailable")
        if type(require_new) is not bool:
            raise ValueError("Invalid admission replay choice")
        if (
            type(request_key) is not str
            or len(request_key) != 64
            or any(c not in "0123456789abcdef" for c in request_key)
            or type(mode) is not str
            or mode not in {"ask", "auto"}
            or type(request_fingerprint) is not str
            or len(request_fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in request_fingerprint)
        ):
            raise ValueError("Invalid UI reference admission")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM task_revisions WHERE principal_id=? AND request_key=?",
                (scope.principal_id, request_key),
            ).fetchone()
            if (
                official_grant is not None
                and conn.execute(
                    "SELECT 1 FROM run_ordinary_ask_qualifications WHERE grant_digest=?",
                    (official_grant.grant_digest,),
                ).fetchone()
                is not None
            ):
                raise RunAlreadyAdmittedError("Official grant already consumed")
            if existing is not None:
                if qualification is not None:
                    raise RunAlreadyAdmittedError(
                        "Admission already exists; no ordinary Ask replay"
                    )
                if (
                    existing["session_id"],
                    existing["goal"],
                    existing["mode"],
                    existing["request_fingerprint"],
                ) != (scope.session_id, "", mode, request_fingerprint):
                    raise RunConflictError("Admission key already belongs to a different request")
                row = conn.execute(
                    "SELECT task_run_id FROM task_runs WHERE task_id=? AND task_revision=?",
                    (existing["task_id"], existing["revision"]),
                ).fetchone()
                if row is None:
                    raise RunStateCorruptError("UI admission has no Run")
                run = self._record(scope, self._owned_row(conn, scope, row[0]))
                expected = proof.for_run(run, request_fingerprint).to_json()
                stored = conn.execute(
                    "SELECT d.payload, d.payload_sha256, o.kind FROM run_dialogue_references d "
                    "JOIN run_ui_goal_origins o ON d.task_run_id=o.task_run_id "
                    "WHERE d.task_run_id=?",
                    (run.task_run_id,),
                ).fetchone()
                if stored is None or tuple(stored) != (
                    expected,
                    sha256_hex(expected),
                    "ui_reference",
                ):
                    raise RunConflictError("UI reference admission binding mismatch")
                if require_new:
                    raise RunAlreadyAdmittedError(
                        "Admission already exists; context recovery required"
                    )
                return run, None
            task_id, run_id, attempt_id = (str(uuid4()) for _ in range(3))
            now = datetime.now(UTC).isoformat()
            candidate = TaskRun(
                task_id, 1, run_id, attempt_id, scope, RunState.ADMITTED, 0, now, None
            )
            references = proof.for_run(candidate, request_fingerprint)
            payload = references.to_json()
            if DialogueReferences.from_json(payload) != references:
                raise ValueError("Invalid UI reference admission metadata")
            conn.execute(
                "INSERT INTO task_revisions VALUES (?, 1, ?, ?, ?, '', ?, ?)",
                (
                    task_id,
                    scope.principal_id,
                    scope.session_id,
                    request_key,
                    mode,
                    request_fingerprint,
                ),
            )
            conn.execute(
                "INSERT INTO task_runs VALUES (?, ?, 1, ?, ?, 0, ?, NULL)",
                (run_id, task_id, attempt_id, RunState.ADMITTED, now),
            )
            conn.execute(
                "INSERT INTO run_transitions "
                "(task_run_id, version, prior_state, state, authority, reason_code, occurred_at) "
                "VALUES (?, 0, NULL, ?, ?, ?, ?)",
                (run_id, RunState.ADMITTED, TransitionAuthority.RUNTIME, "request_accepted", now),
            )
            conn.execute(
                "INSERT INTO run_dialogue_references VALUES (?, ?, ?)",
                (run_id, payload, sha256_hex(payload)),
            )
            conn.execute(
                "INSERT INTO run_ui_goal_origins VALUES (?,?)",
                (run_id, "ordinary_ask" if qualification is not None else "ui_reference"),
            )
            admitted = self._record(scope, self._owned_row(conn, scope, run_id))
            if qualification is None:
                return admitted, None
            env = ProviderBudgetEnvelope(
                scope,
                run_id,
                attempt_id,
                qualification.route_digest,
                qualification.unit,
                qualification.reserved_amount,
                1,
                qualification.deadline_at,
            )
            if checked_provider_time(env.deadline_at) <= datetime.now(UTC):
                raise RunStopError("model_budget_deadline_exhausted")
            conn.execute(
                "INSERT INTO run_ordinary_ask_qualifications VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    qualification.max_output_tokens,
                    qualification.input_budget_bytes,
                    qualification.route_digest,
                    qualification.request_digest,
                    qualification.reserved_tokens,
                    qualification.deadline_at,
                    qualification.assistant_message_id,
                    sha256_hex(payload),
                    qualification.qualification_kind,
                    qualification.grant_digest,
                    qualification.grant_binding_digest,
                ),
            )
            conn.execute(
                "INSERT INTO run_provider_budgets VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    scope.principal_id,
                    scope.session_id,
                    attempt_id,
                    env.route_digest,
                    env.unit.value,
                    env.amount_cap,
                    env.max_attempts,
                    env.deadline_at,
                ),
            )
            running = self._transition(
                conn,
                scope,
                run_id,
                expected_version=0,
                state=RunState.RUNNING,
                authority=TransitionAuthority.RUNTIME,
                reason_code=(
                    "ordinary_ask_synthetic_started"
                    if qualification.qualification_kind == SYNTHETIC_ASK
                    else "ordinary_ask_official_started"
                ),
                now=datetime.now(UTC).isoformat(),
                ordinary_ask=True,
            )
            return running, env

    def ui_reference_origin(self, scope: RunScope, run_id: str) -> bool:
        """Only an explicit marker proves UI origin. False means unknown, not non-UI."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            current = self._owned_row(conn, scope, run_id)
            row = conn.execute(
                "SELECT t.goal, o.kind FROM task_revisions t JOIN task_runs r "
                "ON t.task_id=r.task_id AND t.revision=r.task_revision "
                "LEFT JOIN run_ui_goal_origins o ON o.task_run_id=r.task_run_id "
                "WHERE r.task_run_id=?",
                (run_id,),
            ).fetchone()
            if row is None or (row["kind"] in {"ui_reference", "ordinary_ask"}) != (
                row["goal"] == ""
            ):
                raise RunStateCorruptError("Invalid explicit UI origin")
            if row["kind"] in {"ui_reference", "ordinary_ask"}:
                metadata = conn.execute(
                    "SELECT payload, payload_sha256 FROM run_dialogue_references "
                    "WHERE task_run_id=?",
                    (run_id,),
                ).fetchone()
                try:
                    if (
                        metadata is None
                        or sha256_hex(metadata["payload"]) != metadata["payload_sha256"]
                    ):
                        raise ValueError("Missing UI origin reference")
                    refs = DialogueReferences.from_json(metadata["payload"])
                    self._check_dialogue_reference_binding(
                        conn, scope, current["task_run_id"], refs
                    )
                    if refs.ui_goal is None:
                        raise ValueError("Missing UI goal reference")
                except (ValueError, TypeError) as exc:
                    raise RunStateCorruptError("Invalid explicit UI origin") from exc
                return True
            return False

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
        ordinary_ask: bool = False,
    ) -> TaskRun:
        if not isinstance(state, RunState) or not isinstance(authority, TransitionAuthority):
            raise ValueError("Typed transition state/authority required")
        _validate_reason_code(reason_code)
        current = self._record(scope, self._owned_row(conn, scope, task_run_id))
        if current.version != expected_version:
            raise RunConflictError("Stale run version")
        if state in {
            RunState.RUNNING,
            RunState.RESULT_SUBMITTED,
            RunState.ACCEPTED,
            RunState.COMPLETED,
        }:
            qualified = (
                conn.execute(
                    "SELECT 1 FROM run_ordinary_ask_qualifications WHERE task_run_id=?",
                    (task_run_id,),
                ).fetchone()
                is not None
            )
            if qualified != ordinary_ask:
                raise RunConflictError("Ordinary Ask requires exact lifecycle authority")
        if state is RunState.RUNNING and self._pending_provider_count(
            conn, scope.principal_id, task_run_id
        ):
            raise RunConflictError("Provider attempt unresolved")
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

    def recovery_runs(self, scope: RunScope, *, after: str = "") -> dict[str, JSONValue]:
        """Read one bounded page of owned runs awaiting reconciliation."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            rows = conn.execute(
                "SELECT r.task_run_id, r.version, t.prior_state, t.occurred_at "
                "FROM task_runs r JOIN task_revisions v "
                "ON v.task_id=r.task_id AND v.revision=r.task_revision "
                "JOIN run_transitions t ON t.task_run_id=r.task_run_id AND t.version=r.version "
                "WHERE v.principal_id=? AND v.session_id=? AND r.state=? AND r.task_run_id>? "
                "ORDER BY r.task_run_id LIMIT 51",
                (scope.principal_id, scope.session_id, RunState.RECOVERY_REQUIRED, after),
            ).fetchall()
            return {
                "runs": [
                    {
                        "task_run_id": row["task_run_id"],
                        "run_version": row["version"],
                        "recovery_prior_state": row["prior_state"],
                        "recovery_occurred_at": row["occurred_at"],
                    }
                    for row in rows[:50]
                ],
                "next_cursor": rows[49]["task_run_id"] if len(rows) > 50 else None,
            }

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
            ordinary_claim = None
            try:
                if self._ordinary_qualification(conn, run) is not None:
                    ordinary_claim = self._read_ordinary_claim(conn, run)
                    submission = None
                else:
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
            return {
                "dispatch_evidence": list(dispatch_evidence),
                "dispatch_evidence_truncated": dispatch_truncated,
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
                    else (
                        {
                            "submission_id": ordinary_claim.submission_id,
                            "version": ordinary_claim.version,
                            "kind": ordinary_claim.payload()["kind"],
                            "content_digest": ordinary_claim.content_digest,
                            "has_failure": False,
                        }
                        if ordinary_claim is not None
                        else None
                    )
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
        if self._pending_tool_dispatch(
            conn, scope.principal_id, task_run_id
        ) is not None or self._pending_provider_count(conn, scope.principal_id, task_run_id):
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
                qualification = self._ordinary_qualification(conn, run)
                if (
                    not isinstance(goal, str)
                    or (not goal.strip() and qualification is None)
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
                submission: RunSubmission | OrdinaryAskPublicationClaim | None
                ordinary_publication: Literal["claimed", "accepted"] | None = None
                try:
                    submission = (
                        self._read_ordinary_claim(conn, run)
                        if qualification is not None
                        else self._read_submission(conn, run)
                    )
                except LookupError:
                    submission = None
                if qualification is not None:
                    publication = conn.execute(
                        "SELECT * FROM run_ordinary_ask_publications WHERE task_run_id=?",
                        (run.task_run_id,),
                    ).fetchone()
                    if publication is not None:
                        if (
                            not isinstance(submission, OrdinaryAskPublicationClaim)
                            or run.state != RunState.COMPLETED
                            or publication["submission_id"] != submission.submission_id
                        ):
                            raise RunStateCorruptError("Ordinary Ask publication integrity invalid")
                        OrdinaryAskPublicationReceipt(
                            submission.scope,
                            submission.session_lineage_id,
                            submission.assistant_message_id,
                            submission.parent_user_message_id,
                            submission.source_transcript_cas,
                            publication["persisted_transcript_cas"],
                            submission.output_digest,
                            publication["original_digest"],
                        )
                        ordinary_publication = "accepted"
                    elif run.state in {RunState.ACCEPTED, RunState.COMPLETED}:
                        raise RunStateCorruptError("Ordinary Ask accepted without publication")
                    elif submission is not None:
                        ordinary_publication = "claimed"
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
                    goal_source="ui_reference" if qualification is not None else None,
                    ordinary_publication=ordinary_publication,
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
            if self._pending_provider_count(conn, principal, run):
                raise RunStopError("model_usage_unknown")
            if self._pending_tool_dispatch(conn, principal, run) is not None:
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

    @staticmethod
    def _provider_envelope(conn: sqlite3.Connection, run: TaskRun) -> ProviderBudgetEnvelope | None:
        row = conn.execute(
            "SELECT * FROM run_provider_budgets WHERE task_run_id=?", (run.task_run_id,)
        ).fetchone()
        if row is None:
            if (
                conn.execute(
                    "SELECT 1 FROM run_provider_attempts WHERE task_run_id=? LIMIT 1",
                    (run.task_run_id,),
                ).fetchone()
                is not None
            ):
                raise RunStopCorruptError("model_budget_corrupt")
            return None
        try:
            envelope = ProviderBudgetEnvelope(
                scope=RunScope(row["principal_id"], row["session_id"]),
                task_run_id=row["task_run_id"],
                run_attempt_id=row["run_attempt_id"],
                route_digest=row["route_digest"],
                unit=ProviderBudgetUnit(row["unit"]),
                amount_cap=row["amount_cap"],
                max_attempts=row["max_attempts"],
                deadline_at=row["deadline_at"],
            )
            if (envelope.scope, envelope.task_run_id, envelope.run_attempt_id) != (
                run.scope,
                run.task_run_id,
                run.attempt_id,
            ):
                raise ValueError("Foreign provider budget envelope")
        except (ValueError, TypeError, AttributeError) as exc:
            raise RunStopCorruptError("model_budget_corrupt") from exc
        return envelope

    @staticmethod
    def _ordinary_qualification(
        conn: sqlite3.Connection, run: TaskRun
    ) -> OrdinaryAskQualification | None:
        row = conn.execute(
            "SELECT q.*, t.mode, t.goal, o.kind, d.payload, d.payload_sha256 "
            "FROM run_ordinary_ask_qualifications q JOIN task_runs r USING(task_run_id) "
            "JOIN task_revisions t ON t.task_id=r.task_id AND t.revision=r.task_revision "
            "JOIN run_ui_goal_origins o USING(task_run_id) "
            "JOIN run_dialogue_references d USING(task_run_id) "
            "WHERE q.task_run_id=?",
            (run.task_run_id,),
        ).fetchone()
        if row is None:
            if (
                conn.execute(
                    "SELECT 1 FROM run_ordinary_ask_qualifications WHERE task_run_id=?",
                    (run.task_run_id,),
                ).fetchone()
                is not None
            ):
                raise RunStopCorruptError("model_budget_corrupt")
            return None
        try:
            q = OrdinaryAskQualification(
                row["max_output_tokens"],
                row["input_budget_bytes"],
                row["request_digest"],
                row["reserved_tokens"],
                row["deadline_at"],
                row["assistant_message_id"],
                row["qualification_kind"],
                row["grant_digest"],
                row["grant_binding_digest"],
            )
            refs = DialogueReferences.from_json(row["payload"])
            TaskRunStore._check_dialogue_reference_binding(conn, run.scope, run.task_run_id, refs)
            if (
                row["route_digest"] != q.route_digest
                or row["references_digest"] != row["payload_sha256"]
                or sha256_hex(row["payload"]) != row["payload_sha256"]
                or row["mode"] != "ask"
                or row["goal"] != ""
                or row["kind"] != "ordinary_ask"
                or refs.ui_goal is None
                or any(ref.lane != "chat" for ref in refs.inputs)
                or refs.inputs[-1].message_id != refs.ui_goal.message_id
                or refs.inputs[-1].role != "user"
                or len(refs.ui_goal.message_id) != 32
                or q.assistant_message_id in {ref.message_id for ref in refs.inputs}
            ):
                raise ValueError("Invalid ordinary Ask binding")
        except (ValueError, TypeError, AttributeError) as exc:
            raise RunStopCorruptError("model_budget_corrupt") from exc
        return q

    def ordinary_ask_qualification(
        self, scope: RunScope, task_run_id: str
    ) -> OrdinaryAskQualification | None:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            return self._ordinary_qualification(conn, run)

    @staticmethod
    def _provider_dormant_ui_check(
        conn: sqlite3.Connection, run: TaskRun
    ) -> OrdinaryAskQualification | None:
        qualified = TaskRunStore._ordinary_qualification(conn, run)
        if qualified is not None:
            return qualified
        row = conn.execute(
            "SELECT (t.goal='') AS empty_goal, o.kind FROM task_revisions t JOIN task_runs r "
            "ON t.task_id=r.task_id AND t.revision=r.task_revision "
            "LEFT JOIN run_ui_goal_origins o ON o.task_run_id=r.task_run_id WHERE r.task_run_id=?",
            (run.task_run_id,),
        ).fetchone()
        if row is None or row["empty_goal"] == 1 or row["kind"] is not None:
            raise RunStopError("model_budget_ui_reference_dormant")
        return None

    @staticmethod
    def _provider_stop_requested(conn: sqlite3.Connection, run: TaskRun) -> bool:
        return (
            conn.execute(
                "SELECT 1 FROM run_stop_requests WHERE principal_id=? AND run_id=?",
                (run.scope.principal_id, run.task_run_id),
            ).fetchone()
            is not None
        )

    def enroll_provider_budget(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        envelope: ProviderBudgetEnvelope,
    ) -> None:
        """Dormant trusted-only budget enrollment on exact fresh ADMITTED Run.

        This records no authorization, pricing verification or usable provider route.
        No live caller exists. A future integration must prove scope/authority and
        conservative units before calling it, independent of model/config input.
        """
        if type(envelope) is not ProviderBudgetEnvelope:
            raise ValueError("Typed provider budget required")
        envelope.__post_init__()
        if type(expected_version) is not int or expected_version != 0:
            raise RunStopError("model_budget_fresh_admission_required")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            if run.state != RunState.ADMITTED or run.version != expected_version:
                raise RunStopError("model_budget_fresh_admission_required")
            if (envelope.scope, envelope.task_run_id, envelope.run_attempt_id) != (
                run.scope,
                run.task_run_id,
                run.attempt_id,
            ):
                raise RunStopError("model_budget_attempt_mismatch")
            self._provider_dormant_ui_check(conn, run)
            if self._provider_stop_requested(conn, run):
                raise RunStopError("run_stop_fence_active")
            if self._pending_tool_dispatch(conn, scope.principal_id, task_run_id) is not None:
                raise RunStopError(RUN_DISPATCH_UNRESOLVED)
            if checked_provider_time(envelope.deadline_at) <= datetime.now(UTC):
                raise RunStopError("model_budget_deadline_exhausted")
            existing = self._provider_envelope(conn, run)
            if existing is not None:
                if existing != envelope:
                    raise RunStopError("model_budget_envelope_changed")
                return
            conn.execute(
                "INSERT INTO run_provider_budgets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    task_run_id,
                    scope.principal_id,
                    scope.session_id,
                    run.attempt_id,
                    envelope.route_digest,
                    envelope.unit.value,
                    envelope.amount_cap,
                    envelope.max_attempts,
                    envelope.deadline_at,
                ),
            )

    @staticmethod
    def _provider_attempt_rows(
        conn: sqlite3.Connection,
        envelope: ProviderBudgetEnvelope,
    ) -> tuple[list[sqlite3.Row], int, int, int]:
        rows = conn.execute(
            "SELECT * FROM run_provider_attempts WHERE task_run_id=? ORDER BY ordinal LIMIT ?",
            (envelope.task_run_id, envelope.max_attempts + 1),
        ).fetchall()
        if len(rows) > envelope.max_attempts:
            raise RunStopCorruptError("model_budget_corrupt")
        reserved = observed = refused = 0
        seen_nonces: set[str] = set()
        pending = False
        try:
            deadline = checked_provider_time(envelope.deadline_at)
            for i, row in enumerate(rows, 1):
                checked_provider_uuid(row["provider_attempt_id"])
                nonce = checked_provider_uuid(row["request_nonce"])
                checked_provider_digest(row["request_digest"])
                amount, charged, state = row["reserved_amount"], row["charged_amount"], row["state"]
                admitted = checked_provider_time(row["admitted_at"])
                if (
                    type(row["ordinal"]) is not int
                    or row["ordinal"] != i
                    or nonce in seen_nonces
                    or type(amount) is not int
                    or not 1 <= amount <= envelope.amount_cap
                    or admitted >= deadline
                    or (envelope.unit is ProviderBudgetUnit.REQUESTS and amount != 1)
                    or pending
                ):
                    raise ValueError("Invalid provider reservation")
                seen_nonces.add(nonce)
                if (
                    state == "pending"
                    and charged is None
                    and row["receipt_digest"] is None
                    and row["settled_at"] is None
                ):
                    pending = True
                    reserved += amount
                elif (
                    state in ("observed", "refused")
                    and type(charged) is int
                    and 0 <= charged <= amount
                ):
                    checked_provider_digest(row["receipt_digest"])
                    if (
                        checked_provider_time(row["settled_at"]) < admitted
                        or (state == "refused" and charged != amount)
                        or (envelope.unit is ProviderBudgetUnit.REQUESTS and charged != 1)
                    ):
                        raise ValueError("Invalid settled provider amount")
                    if state == "observed":
                        observed += charged
                    else:
                        refused += charged
                else:
                    raise ValueError("Invalid provider settlement")
                if reserved + observed + refused > envelope.amount_cap:
                    raise ValueError("Provider amount exceeds cap")
        except (ValueError, TypeError, AttributeError) as exc:
            raise RunStopCorruptError("model_budget_corrupt") from exc
        return rows, reserved, observed, refused

    def reserve_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        run_attempt_id: str,
        route_digest: str,
        unit: ProviderBudgetUnit,
        request_nonce: str,
        request_digest: str,
        reserved_amount: int,
    ) -> str:
        """Atomically reserve one unique intended attempt before any external use.

        Receipt identity is opaque. Repeating the nonce never returns a second
        permit, including after confirmed refusal; a new attempt needs a new nonce
        and budget. An ambiguous attempt remains charged and blocks further attempts.
        """
        checked_provider_uuid(run_attempt_id)
        checked_provider_uuid(request_nonce)
        checked_provider_digest(route_digest)
        checked_provider_digest(request_digest)
        if (
            type(unit) is not ProviderBudgetUnit
            or type(reserved_amount) is not int
            or reserved_amount < 1
        ):
            raise ValueError("Invalid provider reservation")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            qualification = self._provider_dormant_ui_check(conn, run)
            if qualification is not None and (
                request_digest != qualification.request_digest
                or reserved_amount != qualification.reserved_amount
                or route_digest != qualification.route_digest
                or unit is not qualification.unit
            ):
                raise RunStopError("model_budget_attempt_mismatch")
            if run.state != RunState.RUNNING or run.attempt_id != run_attempt_id:
                raise RunStopError("model_budget_run_not_running")
            envelope = self._provider_envelope(conn, run)
            if envelope is None:
                raise RunStopError("model_budget_not_enrolled")
            if envelope.route_digest != route_digest or envelope.unit is not unit:
                raise RunStopError("model_budget_route_changed")
            if self._provider_stop_requested(conn, run):
                raise RunStopError("run_stop_fence_active")
            if self._pending_tool_dispatch(conn, scope.principal_id, task_run_id) is not None:
                raise RunStopError(RUN_DISPATCH_UNRESOLVED)
            rows, reserved, observed, refused = self._provider_attempt_rows(conn, envelope)
            if reserved:
                raise RunStopError("model_usage_unknown")
            if any(row["request_nonce"] == request_nonce for row in rows):
                raise RunStopError("model_budget_attempt_already_reserved")
            if (
                len(rows) >= envelope.max_attempts
                or reserved_amount > envelope.amount_cap - observed - refused
                or (unit is ProviderBudgetUnit.REQUESTS and reserved_amount != 1)
            ):
                raise RunStopError("model_budget_exhausted")
            now = datetime.now(UTC)
            if now >= checked_provider_time(envelope.deadline_at):
                raise RunStopError("model_budget_deadline_exhausted")
            attempt = str(uuid4())
            conn.execute(
                "INSERT INTO run_provider_attempts "
                "VALUES (?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, ?, NULL)",
                (
                    attempt,
                    task_run_id,
                    request_nonce,
                    len(rows) + 1,
                    request_digest,
                    reserved_amount,
                    now.isoformat(),
                ),
            )
            return attempt

    def check_official_ask_pending_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        run_attempt_id: str,
        provider_attempt_id: str,
        request_nonce: str,
        qualification: OrdinaryAskQualification,
    ) -> None:
        """Read-only exact pending permit check immediately before official dispatch.

        Does not authorize a new attempt. STOP or deadline may still close the
        independent network boundary; the result must never bypass publication.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            q = self._ordinary_qualification(conn, run)
            env = self._provider_envelope(conn, run)
            if (
                run.state != RunState.RUNNING
                or run.attempt_id != run_attempt_id
                or q is None
                or q.qualification_kind != OFFICIAL_ASK
                or q != qualification
                or env is None
                or env.route_digest != q.route_digest
                or env.unit is not ProviderBudgetUnit.REQUESTS
                or env.amount_cap != 1
                or env.max_attempts != 1
                or env.deadline_at != q.deadline_at
                or checked_provider_time(env.deadline_at) <= datetime.now(UTC)
                or self._provider_stop_requested(conn, run)
            ):
                raise RunStopError("model_budget_attempt_mismatch")
            rows, pending, observed, refused = self._provider_attempt_rows(conn, env)
            if len(rows) != 1 or pending != 1 or observed or refused:
                raise RunStopError("model_budget_attempt_mismatch")
            row = rows[0]
            if (
                row["provider_attempt_id"] != provider_attempt_id
                or row["request_nonce"] != request_nonce
                or row["request_digest"] != q.request_digest
                or row["state"] != "pending"
                or row["reserved_amount"] != 1
            ):
                raise RunStopError("model_budget_attempt_mismatch")

    def finish_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        provider_attempt_id: str,
        *,
        run_attempt_id: str,
        route_digest: str,
        unit: ProviderBudgetUnit,
        request_nonce: str,
        request_digest: str,
        receipt_digest: str,
        outcome: ProviderAttemptOutcome,
        reported_amount: int | None,
        ordinary_receipt: tuple[str, int | None, str | None, str | None] | None = None,
        official_usage: tuple[int, int, int] | None = None,
    ) -> None:
        """Settle only exact trusted observation or explicit known refusal.

        Receipt can arrive after STOP/deadline; recording truth does not authorize
        replay or reopen STOP. Missing/unknown receipt must leave the permit pending.
        """
        for identity in (provider_attempt_id, run_attempt_id, request_nonce):
            checked_provider_uuid(identity)
        for digest in (route_digest, request_digest, receipt_digest):
            checked_provider_digest(digest)
        if type(unit) is not ProviderBudgetUnit or type(outcome) is not ProviderAttemptOutcome:
            raise ValueError("Explicit provider settlement required")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            qualification = self._provider_dormant_ui_check(conn, run)
            output_digest = None
            if qualification is not None:
                if (
                    type(ordinary_receipt) is not tuple
                    or len(ordinary_receipt) != 4
                    or request_digest != qualification.request_digest
                    or route_digest != qualification.route_digest
                    or unit is not qualification.unit
                ):
                    raise RunStopError("model_budget_attempt_mismatch")
                kind, status, response_digest, output_digest = ordinary_receipt
                try:
                    if qualification.qualification_kind == OFFICIAL_ASK:
                        if outcome is ProviderAttemptOutcome.OBSERVED:
                            tokens = checked_official_usage(
                                official_usage, qualification.max_output_tokens
                            )
                            if output_digest is not None and tokens[1] == 0:
                                raise ValueError("Official output has no completion usage")
                            if reported_amount != 1:
                                raise ValueError("Official observed charge records one request")
                        elif official_usage is not None:
                            raise ValueError("Refusal cannot report official usage")
                    elif official_usage is not None:
                        raise ValueError("Synthetic receipt cannot report official usage")
                    if response_digest is not None:
                        checked_provider_digest(response_digest)
                    if output_digest is not None:
                        checked_provider_digest(output_digest)
                    valid = (
                        outcome is ProviderAttemptOutcome.OBSERVED
                        and kind == "response"
                        and type(status) is int
                        and status == 200
                        and response_digest is not None
                        or outcome is ProviderAttemptOutcome.REFUSED
                        and output_digest is None
                        and (
                            kind in {"not_sent", "pre_call_refused"}
                            and status is None
                            and response_digest is None
                            or kind == "admission_refused"
                            and type(status) is int
                            and status in (425, 429)
                            and response_digest is not None
                        )
                    )
                    receipt_fields: dict[str, object] = {
                        "protocol": (
                            "official_text_receipt_v1"
                            if qualification.qualification_kind == OFFICIAL_ASK
                            else "synthetic_text_receipt_v1"
                        ),
                        "route_digest": route_digest,
                        "request_digest": request_digest,
                        "request_nonce": request_nonce,
                        "provider_attempt_id": provider_attempt_id,
                        "receipt_kind": kind,
                        "status_code": status,
                        "response_digest": response_digest,
                        "outcome": outcome.value,
                        "reported_amount": reported_amount,
                        "output_digest": output_digest,
                    }
                    if qualification.qualification_kind == OFFICIAL_ASK:
                        receipt_fields["reported_tokens"] = (
                            list(official_usage) if official_usage is not None else None
                        )
                    expected_digest = sha256_hex(canonical_json(receipt_fields))
                    if not valid or expected_digest != receipt_digest:
                        raise ValueError("Invalid ordinary receipt")
                except (ValueError, TypeError) as exc:
                    raise RunStopError("model_budget_attempt_mismatch") from exc
            elif ordinary_receipt is not None or official_usage is not None:
                raise RunStopError("model_budget_attempt_mismatch")
            envelope = self._provider_envelope(conn, run)
            if (
                envelope is None
                or run.attempt_id != run_attempt_id
                or envelope.route_digest != route_digest
                or envelope.unit is not unit
            ):
                raise RunStopError("model_budget_attempt_mismatch")
            rows, _, _, _ = self._provider_attempt_rows(conn, envelope)
            row = next((r for r in rows if r["provider_attempt_id"] == provider_attempt_id), None)
            if (
                row is None
                or row["request_nonce"] != request_nonce
                or row["request_digest"] != request_digest
            ):
                raise RunStopError("model_budget_attempt_mismatch")
            size = row["reserved_amount"]
            if outcome is ProviderAttemptOutcome.REFUSED:
                if reported_amount is not None:
                    raise RunStopError("model_usage_unknown")
                charged = size
            else:
                if (
                    type(reported_amount) is not int
                    or not 0 <= reported_amount <= size
                    or (unit is ProviderBudgetUnit.REQUESTS and reported_amount != 1)
                ):
                    raise RunStopError("model_usage_unknown")
                charged = reported_amount
            if row["state"] != "pending":
                if (row["state"], row["charged_amount"], row["receipt_digest"]) == (
                    outcome.value,
                    charged,
                    receipt_digest,
                ):
                    if qualification is not None:
                        observed = conn.execute(
                            "SELECT output_digest FROM run_ordinary_ask_observations "
                            "WHERE task_run_id=?",
                            (task_run_id,),
                        ).fetchone()
                        if (observed[0] if observed else None) != output_digest:
                            raise RunStopError("model_budget_attempt_mismatch")
                        if qualification.qualification_kind == OFFICIAL_ASK:
                            prior_usage = conn.execute(
                                "SELECT provider_attempt_id,response_digest,prompt_tokens,"
                                "completion_tokens,total_tokens "
                                "FROM run_ordinary_ask_usage WHERE task_run_id=?",
                                (task_run_id,),
                            ).fetchone()
                            expected_usage = (
                                (provider_attempt_id, response_digest, *official_usage)
                                if official_usage is not None
                                else None
                            )
                            if (tuple(prior_usage) if prior_usage else None) != expected_usage:
                                raise RunStopError("model_budget_attempt_mismatch")
                    return
                raise RunStopError("model_budget_attempt_mismatch")
            if any(r["receipt_digest"] == receipt_digest for r in rows):
                raise RunStopError("model_budget_receipt_reused")
            now = datetime.now(UTC)
            if now < checked_provider_time(row["admitted_at"]):
                raise RunStopError("model_usage_unknown")
            changed = conn.execute(
                "UPDATE run_provider_attempts SET state=?, charged_amount=?, "
                "receipt_digest=?, settled_at=? "
                "WHERE task_run_id=? AND provider_attempt_id=? AND state='pending'",
                (
                    outcome.value,
                    charged,
                    receipt_digest,
                    now.isoformat(),
                    task_run_id,
                    provider_attempt_id,
                ),
            )
            if changed.rowcount != 1:
                raise RunStopError("model_budget_attempt_mismatch")
            if (
                qualification is not None
                and qualification.qualification_kind == OFFICIAL_ASK
                and official_usage is not None
            ):
                conn.execute(
                    "INSERT INTO run_ordinary_ask_usage VALUES (?,?,?,?,?,?)",
                    (task_run_id, provider_attempt_id, response_digest, *official_usage),
                )
            if qualification is not None and output_digest is not None:
                conn.execute(
                    "INSERT INTO run_ordinary_ask_observations VALUES (?,?,?)",
                    (task_run_id, provider_attempt_id, output_digest),
                )

    @classmethod
    def _pending_provider_count(cls, conn: sqlite3.Connection, principal: str, run: str) -> int:
        # Absent enrollment is the unchanged legacy path. A malformed or orphan
        # ledger is never proof of settlement and cannot unblock effect admission.
        row = conn.execute(
            "SELECT principal_id, session_id FROM run_provider_budgets WHERE task_run_id=?",
            (run,),
        ).fetchone()
        if row is None:
            if (
                conn.execute(
                    "SELECT 1 FROM run_provider_attempts WHERE task_run_id=? LIMIT 1", (run,)
                ).fetchone()
                is not None
            ):
                raise RunStopCorruptError("model_budget_corrupt")
            return 0
        if row["principal_id"] != principal:
            raise RunStopCorruptError("model_budget_corrupt")
        try:
            scope = RunScope(principal, row["session_id"])
            current = cls._record(scope, cls._owned_row(conn, scope, run))
            envelope = cls._provider_envelope(conn, current)
            if envelope is None:
                raise ValueError("Missing provider budget")
        except (ValueError, TypeError, AttributeError, LookupError) as exc:
            raise RunStopCorruptError("model_budget_corrupt") from exc
        _, reserved, _, _ = cls._provider_attempt_rows(conn, envelope)
        return int(bool(reserved))

    def run_provider_budget_status(self, scope: RunScope, task_run_id: str) -> dict[str, JSONValue]:
        """Typed conservative amount facts, never provider price/authorization proof."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            run = self._record(scope, self._owned_row(conn, scope, task_run_id))
            envelope = self._provider_envelope(conn, run)
            if envelope is None:
                return {"status": "not_enrolled", "attempt_count": 0, "pending_attempts": 0}
            rows, reserved, observed, refused = self._provider_attempt_rows(conn, envelope)
            return {
                "status": "unconfirmed" if reserved else ("observed" if rows else "not_started"),
                "unit": envelope.unit.value,
                "amount_cap": envelope.amount_cap,
                "max_attempts": envelope.max_attempts,
                "attempt_count": len(rows),
                "pending_attempts": int(bool(reserved)),
                "deadline_at": envelope.deadline_at,
                "reserved_amount": reserved,
                "observed_amount": observed,
                "conservatively_charged_amount": refused,
                "remaining_amount": envelope.amount_cap - reserved - observed - refused,
            }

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
