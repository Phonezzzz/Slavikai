"""Common metadata contract must accept only the real durable lineage format."""

from __future__ import annotations

import uuid
from dataclasses import replace

import pytest

from shared.dialogue_references import DialogueReferences, InputReference, UIGoalReference
from shared.task_run import RunScope


def test_canonical_prefixed_lineage_round_trip_and_alias_refusal() -> None:
    uid = uuid.uuid4().hex
    source = InputReference(uuid.uuid4().hex, "chat", "user", None, 1, "a" * 64)
    references = DialogueReferences(
        scope=RunScope("owner", "session"),
        task_run_id=uuid.uuid4().hex,
        task_id=uuid.uuid4().hex,
        task_revision=1,
        attempt_id=uuid.uuid4().hex,
        session_lineage_id=f"lineage:{uid}",
        admission_transcript_cas="rev:" + "1" * 32,
        admission_request_fingerprint="b" * 64,
        inputs=(source,),
        ui_goal=UIGoalReference(source.message_id, source.digest),
    )
    assert DialogueReferences.from_json(references.to_json()) == references
    for bad in (uid, f"lineage:{uid.upper()}", "lineage:" + "0" * 32, f" lineage:{uid}"):
        with pytest.raises(ValueError):
            replace(references, session_lineage_id=bad)
