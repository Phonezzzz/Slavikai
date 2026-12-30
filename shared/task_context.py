"""Bounded private dialogue snapshot at durable run admission (not shared memory).

Only user-visible dialogue is eligible. No tool transcripts, reasoning, system
messages or attachments from earlier turns are copied. The exact accepted input
is hashed, not duplicated. When a snapshot cannot be retained completely, an
explicit gap prevents a new Auto run or restart from guessing at missing context.
This record is data, never an approval or a privilege grant.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from shared.models import JSONValue, LLMMessage
from shared.project_pin import ProjectPin
from shared.task_run import RunStateCorruptError, canonical_json, sha256_hex

TASK_CONTEXT_VERSION = 1
MAX_DIALOGUE_MESSAGES = 96
MAX_DIALOGUE_BYTES = 16 * 1024
# A bounded private snapshot contains user-visible chat, not general logs. Do
# not make an additional copy of obvious credentials or attachment payloads.
# This is conservative withholding, not a claim of secret detection quality.
_WITHHELD = re.compile(
    r"(?i)(<slavik-attachments-json>|-----BEGIN [^-]*PRIVATE KEY-----|"
    r"\bBearer\s+\S+|\b(?:github_pat_|gh[pousr]_|sk-)[A-Za-z0-9_-]{12,}|"
    r"\b(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*\S+)"
)
_GAPS = frozenset({"history_limit", "non_dialogue", "withheld_content", "invalid_goal"})


@dataclass(frozen=True, slots=True)
class ConnectedTaskAnchor:
    """Immutable project/machine binding + trusted verifier criterion at admission.

    ProjectPin.binding_id covers the machine, generation, epoch and opaque root
    handle; this record never contains an OS path or a credential.
    """

    pin: ProjectPin
    criterion_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.pin, ProjectPin) or not isinstance(self.criterion_sha256, str):
            raise ValueError("Invalid connected task anchor")
        if re.fullmatch(r"[0-9a-f]{64}", self.criterion_sha256) is None:
            raise ValueError("Invalid connected task criterion")

    def summary(self) -> dict[str, JSONValue]:
        return {
            "project_id": self.pin.project_id,
            "binding_id": self.pin.binding_id,
            "criterion_sha256": self.criterion_sha256,
        }

    @classmethod
    def parse(cls, raw: object) -> ConnectedTaskAnchor:
        if not isinstance(raw, dict) or set(raw) != {
            "project_id",
            "binding_id",
            "criterion_sha256",
        }:
            raise ValueError("Invalid connected task anchor")
        return cls(ProjectPin(raw["project_id"], raw["binding_id"]), raw["criterion_sha256"])


@dataclass(frozen=True, slots=True)
class TaskAmendment:
    """Immutable lineage and reduced limits for one explicit read-only amendment."""

    parent_run_id: str
    parent_revision: int
    parent_pause_version: int
    prior_receipts_sha256: str
    prior_receipt_count: int
    policy_sha256: str
    route_sha256: str
    remaining_tokens: int
    remaining_tool_calls: int
    max_files_touched: int
    deadline_at: str

    def __post_init__(self) -> None:
        from datetime import datetime
        from uuid import UUID

        if str(UUID(self.parent_run_id)) != self.parent_run_id:
            raise ValueError("Invalid amendment parent")
        if type(self.parent_revision) is not int or self.parent_revision != 1:
            raise ValueError("Only first explicit amendment is supported")
        for value in (
            self.parent_pause_version,
            self.remaining_tokens,
            self.remaining_tool_calls,
            self.max_files_touched,
        ):
            if type(value) is not int or value < 1:
                raise ValueError("Invalid amendment budget")
        if type(self.prior_receipt_count) is not int or not 0 <= self.prior_receipt_count < 256:
            raise ValueError("Invalid amendment receipt census")
        for digest in (self.prior_receipts_sha256, self.policy_sha256, self.route_sha256):
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError("Invalid amendment digest")
        if datetime.fromisoformat(self.deadline_at).utcoffset() is None:
            raise ValueError("Invalid amendment deadline")

    def summary(self) -> dict[str, JSONValue]:
        return {
            "parent_run_id": self.parent_run_id,
            "parent_revision": self.parent_revision,
            "parent_pause_version": self.parent_pause_version,
            "prior_receipts_sha256": self.prior_receipts_sha256,
            "prior_receipt_count": self.prior_receipt_count,
            "policy_sha256": self.policy_sha256,
            "route_sha256": self.route_sha256,
            "remaining_tokens": self.remaining_tokens,
            "remaining_tool_calls": self.remaining_tool_calls,
            "max_files_touched": self.max_files_touched,
            "deadline_at": self.deadline_at,
        }

    @classmethod
    def parse(cls, raw: object) -> TaskAmendment:
        if not isinstance(raw, dict):
            raise ValueError("Invalid amendment")
        value = cls(**raw)
        if value.summary() != raw:
            raise ValueError("Invalid amendment")
        return value


@dataclass(frozen=True, slots=True)
class TaskContextCapsule:
    source: Literal["goal_only", "admitted_dialogue"]
    prior_count: int
    prior_digest: str
    current_input_digest: str
    dialogue: tuple[LLMMessage, ...]
    gaps: tuple[str, ...]
    connected_anchor: ConnectedTaskAnchor | None = None
    amendment: TaskAmendment | None = None

    @classmethod
    def capture(
        cls,
        goal: str,
        messages: Sequence[LLMMessage] | None,
        *,
        connected_anchor: ConnectedTaskAnchor | None = None,
    ) -> TaskContextCapsule:
        if messages is None:
            return cls(
                "goal_only",
                0,
                hashlib.sha256().hexdigest(),
                sha256_hex(goal.strip()),
                (),
                (),
                connected_anchor,
            )
        gaps: set[str] = set()
        prior = messages[:-1]
        current = messages[-1] if messages else None
        if current is None or current.role != "user" or not current.content.strip():
            gaps.add("invalid_goal")
        digest = hashlib.sha256()
        retained: list[LLMMessage] = []
        retained_bytes = 0
        for item in prior:
            # Hash the input shape without retaining rejected payloads. An
            # ordinal and a separator disambiguate boundaries and duplicate
            # messages without upgrading assistant claims to authority.
            payload = canonical_json([item.role, item.content]).encode("utf-8")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
            if (
                item.role not in {"user", "assistant"}
                or item.tool_calls is not None
                or item.tool_call_id is not None
                or item.reasoning_content is not None
                or item.responses_items
            ):
                gaps.add("non_dialogue")
                continue
            if _WITHHELD.search(item.content):
                gaps.add("withheld_content")
                continue
            if (
                len(retained) >= MAX_DIALOGUE_MESSAGES
                or retained_bytes + len(payload) > MAX_DIALOGUE_BYTES
            ):
                gaps.add("history_limit")
                continue
            retained.append(LLMMessage(role=item.role, content=item.content))
            retained_bytes += len(payload)
        return cls(
            "admitted_dialogue",
            len(prior),
            digest.hexdigest(),
            sha256_hex(current.content.strip() if current is not None else ""),
            tuple(retained),
            tuple(sorted(gaps)),
            connected_anchor,
        )

    @property
    def complete(self) -> bool:
        return not self.gaps and self.prior_count == len(self.dialogue)

    def matches_goal(self, goal: str) -> bool:
        # Direct/legacy single-goal call sites have no model message binding;
        # the explicit admission dialogue, however, must match exactly.
        return self.source == "goal_only" or self.current_input_digest == sha256_hex(goal.strip())

    def summary(self) -> dict[str, JSONValue]:
        return {
            "schema_version": TASK_CONTEXT_VERSION,
            "source": self.source,
            "complete": self.complete,
            "prior_count": self.prior_count,
            "retained_count": len(self.dialogue),
            "prior_digest": self.prior_digest,
            "current_input_digest": self.current_input_digest,
            "gaps": list(self.gaps),
            # Tool effects and execution progress have separate authoritative
            # ledgers. This input snapshot never proves they were reconstructed.
            "execution_history": "separate_evidence_required",
            **(
                {"connected_anchor": self.connected_anchor.summary()}
                if self.connected_anchor is not None
                else {}
            ),
            **({"amendment": self.amendment.summary()} if self.amendment is not None else {}),
        }

    def payload(self) -> str:
        return canonical_json(
            {
                **self.summary(),
                "dialogue": [[message.role, message.content] for message in self.dialogue],
            }
        )

    @classmethod
    def from_payload(cls, raw: object, digest: object) -> TaskContextCapsule:
        import json

        try:
            if (
                not isinstance(raw, str)
                or len(raw.encode("utf-8")) > MAX_DIALOGUE_BYTES + 4096
                or not isinstance(digest, str)
                or sha256_hex(raw) != digest
            ):
                raise ValueError
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError
            source = data["source"]
            if source not in {"goal_only", "admitted_dialogue"}:
                raise ValueError
            prior_count = data["prior_count"]
            if type(prior_count) is not int or prior_count < 0:
                raise ValueError
            for key in ("prior_digest", "current_input_digest"):
                if (
                    not isinstance(data[key], str)
                    or re.fullmatch(r"[0-9a-f]{64}", data[key]) is None
                ):
                    raise ValueError
            gaps = data["gaps"]
            if not isinstance(gaps, list) or not all(isinstance(item, str) for item in gaps):
                raise ValueError
            if tuple(gaps) != tuple(sorted(set(gaps))) or not set(gaps) <= _GAPS:
                raise ValueError
            if (
                not isinstance(data["dialogue"], list)
                or len(data["dialogue"]) > MAX_DIALOGUE_MESSAGES
            ):
                raise ValueError
            dialogue = []
            for item in data["dialogue"]:
                if (
                    not isinstance(item, list)
                    or len(item) != 2
                    or item[0] not in {"user", "assistant"}
                    or not isinstance(item[1], str)
                    or _WITHHELD.search(item[1])
                ):
                    raise ValueError
                dialogue.append(LLMMessage(role=item[0], content=item[1]))
            value = cls(
                cast(Literal["goal_only", "admitted_dialogue"], source),
                prior_count,
                data["prior_digest"],
                data["current_input_digest"],
                tuple(dialogue),
                tuple(gaps),
                ConnectedTaskAnchor.parse(data["connected_anchor"])
                if "connected_anchor" in data
                else None,
                TaskAmendment.parse(data["amendment"]) if "amendment" in data else None,
            )
            if value.amendment is not None and value.connected_anchor is None:
                raise ValueError
            if value.prior_count < len(value.dialogue) or (not value.gaps and not value.complete):
                raise ValueError
            if source == "goal_only" and (value.prior_count or value.gaps):
                raise ValueError
            if value.complete:
                recomputed = hashlib.sha256()
                for message in value.dialogue:
                    payload = canonical_json([message.role, message.content]).encode("utf-8")
                    recomputed.update(len(payload).to_bytes(8, "big"))
                    recomputed.update(payload)
                if recomputed.hexdigest() != value.prior_digest:
                    raise ValueError
            if value.payload() != raw:
                raise ValueError
            return value
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RunStateCorruptError("Invalid durable task context") from None


MAX_TASK_CHECKPOINTS = 512


def adapter_input_checkpoint(
    capsule: TaskContextCapsule,
    *,
    sequence: int,
    iteration: int,
    goal: str,
    messages: Sequence[LLMMessage],
) -> dict[str, JSONValue]:
    """Record only observed input facts, never provider dispatch or completion.

    Compare the exact role/content pairs in order; an assistant claim or a
    mechanical compaction stub cannot substitute for a user constraint.
    No message bodies, tool arguments, reasoning or responses_items stored.
    """
    expected = (*capsule.dialogue, LLMMessage(role="user", content=goal))
    offset = 0
    digest = hashlib.sha256()
    for message in messages:
        item = canonical_json([message.role, message.content]).encode("utf-8")
        digest.update(len(item).to_bytes(8, "big"))
        digest.update(item)
        if offset < len(expected) and (
            message.role == expected[offset].role and message.content == expected[offset].content
        ):
            offset += 1
    present = offset == len(expected)
    return {
        "schema_version": TASK_CONTEXT_VERSION,
        "sequence": sequence,
        "iteration": iteration,
        "phase": "adapter_input_prepared" if present else "adapter_input_rejected",
        "prior_dialogue_present": present,
        "message_count": len(messages),
        "tool_message_count": sum(message.role == "tool" for message in messages),
        "visible_content_digest": digest.hexdigest(),
        "generation_result": "unknown",
        "execution_history": "separate_evidence_required",
    }


def validate_adapter_input_checkpoint(payload: object, *, sequence: int) -> dict[str, JSONValue]:
    keys = {
        "schema_version",
        "sequence",
        "iteration",
        "phase",
        "prior_dialogue_present",
        "message_count",
        "tool_message_count",
        "visible_content_digest",
        "generation_result",
        "execution_history",
    }
    if not isinstance(payload, dict) or set(payload) != keys:
        raise RunStateCorruptError("Invalid task checkpoint")
    for key in ("schema_version", "sequence", "iteration", "message_count", "tool_message_count"):
        if type(payload[key]) is not int or payload[key] < 0:
            raise RunStateCorruptError("Invalid task checkpoint")
    if (
        payload["schema_version"] != TASK_CONTEXT_VERSION
        or payload["sequence"] != sequence
        or not 1 <= sequence <= MAX_TASK_CHECKPOINTS
        or payload["iteration"] < 1
        or type(payload["prior_dialogue_present"]) is not bool
        or payload["phase"]
        != (
            "adapter_input_prepared"
            if payload["prior_dialogue_present"]
            else "adapter_input_rejected"
        )
        or payload["message_count"] < 1
        or payload["tool_message_count"] > payload["message_count"]
        or not isinstance(payload["visible_content_digest"], str)
        or re.fullmatch(r"[0-9a-f]{64}", payload["visible_content_digest"]) is None
        or payload["generation_result"] != "unknown"
        or payload["execution_history"] != "separate_evidence_required"
    ):
        raise RunStateCorruptError("Invalid task checkpoint")
    return cast(dict[str, JSONValue], payload)
