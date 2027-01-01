"""Dormant, metadata-only references; not evidence that an original survives erase.

The producer must be trusted and bind each digest to an owned UI original. A
future resolver must verify the live lineage and surviving originals, never use
this record as a transcript or as a substitute for an erased goal. No payload
field accepts message text, attachments, summaries or non-UI goal content.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from shared.task_run import RunScope, canonical_json

MAX_INPUT_REFERENCES = 96
MAX_REFERENCE_BYTES = 48 * 1024
_MAX_SEQ = 2**63 - 1
_ID = re.compile(r"[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_SCOPE = re.compile(r"[A-Za-z0-9@._:+/-]{1,256}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
# Durable UI storage mints rev:<hex> to avoid SQLite numeric affinity.
# Do not normalize legacy readback or claim a canonical snapshot for it.
_TRANSCRIPT_CAS = re.compile(r"rev:[0-9a-f]{32}")
# The durable UI store mints prefixed UUID4 lineage, never a bare UUID.
_LINEAGE = re.compile(r"lineage:[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}")


def _check(value: object, pattern: re.Pattern[str]) -> None:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ValueError("Invalid reference identity or digest")


def _integer(value: object, minimum: int) -> None:
    if type(value) is not int or not minimum <= value <= _MAX_SEQ:
        raise ValueError("Invalid reference integer")


def _keys(value: Any, keys: set[str]) -> dict[str, Any]:
    if type(value) is not dict or set(value) != keys:
        raise ValueError("Invalid reference fields")
    return value


@dataclass(frozen=True)
class InputReference:
    message_id: str
    lane: str
    role: str
    parent_user_message_id: str | None
    sequence: int
    digest: str

    def __post_init__(self) -> None:
        _check(self.message_id, _ID)
        _check(self.digest, _DIGEST)
        _integer(self.sequence, 1)
        if self.lane not in ("chat", "workspace") or self.role not in ("user", "assistant"):
            raise ValueError("Invalid reference lane or role")
        if self.parent_user_message_id is not None:
            _check(self.parent_user_message_id, _ID)
        if self.role == "user" and self.parent_user_message_id is not None:
            raise ValueError("Invalid user parent")
        if self.role == "assistant" and (
            self.parent_user_message_id is None or self.parent_user_message_id == self.message_id
        ):
            raise ValueError("Assistant requires a distinct user parent")

    def payload(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "lane": self.lane,
            "role": self.role,
            "parent_user_message_id": self.parent_user_message_id,
            "sequence": self.sequence,
            "digest": self.digest,
        }

    @classmethod
    def parse(cls, value: Any) -> InputReference:
        return cls(
            **_keys(
                value,
                {"message_id", "lane", "role", "parent_user_message_id", "sequence", "digest"},
            )
        )


@dataclass(frozen=True)
class UIGoalReference:
    """Explicit source-bound goal; cannot represent an independent canonical goal."""

    message_id: str
    digest: str

    def __post_init__(self) -> None:
        _check(self.message_id, _ID)
        _check(self.digest, _DIGEST)


@dataclass(frozen=True)
class DialogueReferences:
    scope: RunScope
    task_run_id: str
    task_id: str
    task_revision: int
    attempt_id: str
    session_lineage_id: str
    admission_transcript_cas: str
    admission_request_fingerprint: str
    inputs: tuple[InputReference, ...]
    ui_goal: UIGoalReference | None = None

    def __post_init__(self) -> None:
        if type(self.scope) is not RunScope:
            raise ValueError("Invalid reference scope")
        for identity in (self.scope.principal_id, self.scope.session_id):
            _check(identity, _SCOPE)
        for identity in (
            self.task_run_id,
            self.task_id,
            self.attempt_id,
        ):
            _check(identity, _ID)
        _check(self.session_lineage_id, _LINEAGE)
        _check(self.admission_transcript_cas, _TRANSCRIPT_CAS)
        _integer(self.task_revision, 1)
        _check(self.admission_request_fingerprint, _DIGEST)
        if type(self.inputs) is not tuple or not 1 <= len(self.inputs) <= MAX_INPUT_REFERENCES:
            raise ValueError("Invalid input reference count")
        seen: dict[str, InputReference] = {}
        prior_sequence = 0
        for ref in self.inputs:
            if type(ref) is not InputReference:
                raise ValueError("Invalid input reference type")
            if ref.message_id in seen or ref.sequence <= prior_sequence:
                raise ValueError("Duplicate or unordered input reference")
            if ref.parent_user_message_id is not None:
                parent = seen.get(ref.parent_user_message_id)
                if parent is None or parent.role != "user" or parent.lane != ref.lane:
                    raise ValueError("Invalid input parent reference")
            seen[ref.message_id] = ref
            prior_sequence = ref.sequence
        if self.ui_goal is not None:
            if type(self.ui_goal) is not UIGoalReference:
                raise ValueError("Invalid UI goal type")
            goal = seen.get(self.ui_goal.message_id)
            if goal is None or goal.role != "user" or goal.digest != self.ui_goal.digest:
                raise ValueError("UI goal does not bind to exact input reference")

    def to_json(self) -> str:
        result = canonical_json(
            {
                "schema_version": 1,
                "principal_id": self.scope.principal_id,
                "session_id": self.scope.session_id,
                "task_run_id": self.task_run_id,
                "task_id": self.task_id,
                "task_revision": self.task_revision,
                "attempt_id": self.attempt_id,
                "session_lineage_id": self.session_lineage_id,
                "admission_transcript_cas": self.admission_transcript_cas,
                "admission_request_fingerprint": self.admission_request_fingerprint,
                "inputs": [ref.payload() for ref in self.inputs],
                "ui_goal": None
                if self.ui_goal is None
                else {
                    "message_id": self.ui_goal.message_id,
                    "digest": self.ui_goal.digest,
                },
            }
        )
        if len(result.encode()) > MAX_REFERENCE_BYTES:
            raise ValueError("Reference metadata exceeds storage limit")
        return result

    @classmethod
    def from_json(cls, text: str) -> DialogueReferences:
        if (
            type(text) is not str
            or len(text) > MAX_REFERENCE_BYTES
            or len(text.encode()) > MAX_REFERENCE_BYTES
        ):
            raise ValueError("Invalid reference metadata size")
        try:
            value = _keys(
                json.loads(text),
                {
                    "schema_version",
                    "principal_id",
                    "session_id",
                    "task_run_id",
                    "task_id",
                    "task_revision",
                    "attempt_id",
                    "session_lineage_id",
                    "admission_transcript_cas",
                    "admission_request_fingerprint",
                    "inputs",
                    "ui_goal",
                },
            )
            if type(value["schema_version"]) is not int or value.pop("schema_version") != 1:
                raise ValueError("Unknown reference version")
            refs = value.pop("inputs")
            if type(refs) is not list or not 1 <= len(refs) <= MAX_INPUT_REFERENCES:
                raise ValueError("Invalid input reference count")
            goal = value.pop("ui_goal")
            scope = RunScope(value.pop("principal_id"), value.pop("session_id"))
            result = cls(
                scope=scope,
                inputs=tuple(InputReference.parse(ref) for ref in refs),
                ui_goal=None
                if goal is None
                else UIGoalReference(**_keys(goal, {"message_id", "digest"})),
                **value,
            )
            # Canonical re-serialization rejects duplicate keys, alternate representation,
            # trailing whitespace and other ambiguous stored encodings.
            if result.to_json() != text:
                raise ValueError("Noncanonical reference metadata")
            return result
        except (TypeError, AttributeError, RecursionError, UnicodeError) as exc:
            raise ValueError("Malformed reference metadata") from exc
