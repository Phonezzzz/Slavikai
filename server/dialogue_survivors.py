"""Private, ephemeral proof of exact surviving text-only original references.

A reference is not authority, and a lineage is not a message-survival proof.
Only the trusted owned SQL transcript read may construct this result. No
provider, Run, public endpoint, or persisted copy consumes it here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from shared.dialogue_references import DialogueReferences, InputReference
from shared.task_run import RunScope, canonical_json, sha256_hex

MAX_SURVIVOR_FRAME_BYTES = 16 * 1024
_CAS = re.compile(r"rev:[0-9a-f]{32}")
SurvivorErrorCode = Literal[
    "unavailable", "malformed", "stale", "replaced", "missing", "erased", "overlong", "unsupported"
]


class SurvivorReferenceError(ValueError):
    def __init__(self, code: SurvivorErrorCode) -> None:
        super().__init__(f"Original reference resolution refused: {code}")
        self.code = code


@dataclass(frozen=True)
class SurvivorDialogueProof:
    scope: RunScope
    session_lineage_id: str = field(repr=False)
    transcript_cas: str
    references_digest: str
    frame_digest: str
    revalidated: bool
    framed_text: str = field(repr=False)


def checked_reference_digest(
    references: DialogueReferences,
    *,
    principal_id: str,
    session_id: str,
    expected_current_transcript_cas: str,
) -> str:
    """Validate metadata independently of the caller's trusted scope.

    The expected current CAS is explicit, never inferred from the old
    admission CAS; a caller refreshing proof must supply its new observation.
    """
    if type(references) is not DialogueReferences:
        raise SurvivorReferenceError("malformed")
    try:
        # Revalidate on entry even if a trusted caller somehow bypassed the
        # normal constructors; never allow loosely shaped metadata.
        references.__post_init__()
        for ref in references.inputs:
            ref.__post_init__()
        if references.ui_goal is not None:
            references.ui_goal.__post_init__()
        encoded = references.to_json()
    except (ValueError, TypeError, AttributeError, RecursionError, UnicodeError):
        raise SurvivorReferenceError("malformed") from None
    if (
        type(principal_id) is not str
        or type(session_id) is not str
        or references.scope.principal_id != principal_id
        or references.scope.session_id != session_id
    ):
        # Absent and foreign session are deliberately indistinguishable.
        raise SurvivorReferenceError("unavailable")
    if (
        type(expected_current_transcript_cas) is not str
        or _CAS.fullmatch(expected_current_transcript_cas) is None
    ):
        raise SurvivorReferenceError("malformed")
    return sha256_hex(encoded)


def survivor_frame_item(
    reference: InputReference, row: dict[str, object], *, lane: str
) -> dict[str, object]:
    """Strict canonical digest of a bounded exact durable text-only row.

    No lossy attachment decode or inferred role/lane/sequence is allowed.
    The digest binds all original metadata and text, including timestamps
    and trace identity; the ephemeral model-independent frame omits those
    two audit fields because they are not dialogue.
    """
    if (
        type(row["message_id"]) is not str
        or row["message_id"] != reference.message_id
        or lane != reference.lane
        or type(row["role"]) is not str
        or row["role"] != reference.role
        or row["parent_user_message_id"] != reference.parent_user_message_id
        or type(row["seq"]) is not int
        or row["seq"] != reference.sequence
    ):
        raise SurvivorReferenceError("replaced")
    if row["attachments_json"] != "[]":
        # A text frame cannot represent attachment-bearing originals.
        raise SurvivorReferenceError("unsupported")
    if (
        type(row["content"]) is not str
        or type(row["created_at"]) is not str
        or not row["created_at"]
        or (row["trace_id"] is not None and type(row["trace_id"]) is not str)
    ):
        raise SurvivorReferenceError("malformed")
    item: dict[str, object] = {
        "message_id": reference.message_id,
        "lane": lane,
        "role": reference.role,
        "parent_user_message_id": reference.parent_user_message_id,
        "sequence": reference.sequence,
        "content": row["content"],
    }
    try:
        digest = sha256_hex(
            canonical_json(
                {
                    "schema_version": 1,
                    **item,
                    "created_at": row["created_at"],
                    "trace_id": row["trace_id"],
                    "attachments": [],
                }
            )
        )
    except (ValueError, TypeError, UnicodeError):
        raise SurvivorReferenceError("malformed") from None
    if digest != reference.digest:
        raise SurvivorReferenceError("replaced")
    return item


def frame_surviving_dialogue(
    references: DialogueReferences,
    items: list[dict[str, object]],
    *,
    expected_current_transcript_cas: str,
    references_digest: str,
) -> SurvivorDialogueProof:
    try:
        frame = canonical_json({"schema_version": 1, "messages": items})
        if len(frame.encode("utf-8")) > MAX_SURVIVOR_FRAME_BYTES:
            raise SurvivorReferenceError("overlong")
        digest = sha256_hex(frame)
    except SurvivorReferenceError:
        raise
    except (ValueError, TypeError, UnicodeError):
        raise SurvivorReferenceError("malformed") from None
    return SurvivorDialogueProof(
        scope=references.scope,
        session_lineage_id=references.session_lineage_id,
        transcript_cas=expected_current_transcript_cas,
        references_digest=references_digest,
        frame_digest=digest,
        revalidated=expected_current_transcript_cas != references.admission_transcript_cas,
        framed_text=frame,
    )
