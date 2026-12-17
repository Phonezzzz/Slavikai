"""Slice 27: semantic preserved-set manifest."""

from __future__ import annotations

import pytest

from llm.context_checkpoint import (
    ContextCheckpoint,
    deserialize_checkpoint,
    serialize_checkpoint,
)
from llm.context_pipeline import run_context_pipeline
from llm.context_resume import validate_resume
from llm.preserved_manifest import (
    PreservedEntry,
    PreservedManifest,
    verify_preserved_manifest,
)
from llm.prompt_assembly import assemble_context, plan_prompt_assembly
from shared.models import LLMMessage


def _manifest() -> PreservedManifest:
    return PreservedManifest.build(
        [
            ("goal", "main", "Цель: бета к Новому году"),
            ("approval", "deploy", "Owner одобрил deploy 2026-12-16"),
            ("postcondition", "tests", "CI должен быть зелёным"),
        ]
    )


def test_manifest_digest_and_duplicate_guard() -> None:
    manifest = _manifest()
    assert manifest.entries[0].digest
    assert manifest.as_dict()["version"] == 1
    with pytest.raises(ValueError):
        PreservedManifest.build([("goal", "x", "a"), ("goal", "x", "b")])
    with pytest.raises(ValueError):
        PreservedEntry(kind="goal", entry_id="x", content="a", digest="0" * 64)
    with pytest.raises(ValueError):
        PreservedManifest.build([("secret", "x", "a")])  # type: ignore[list-item]


def test_verify_requires_verbatim_presence() -> None:
    messages = [
        LLMMessage(role="system", content="Цель: бета к Новому году. Прочее."),
        LLMMessage(role="user", content="Owner одобрил deploy 2026-12-16"),
    ]
    result = verify_preserved_manifest(_manifest(), messages)
    assert not result.verified
    assert result.present == ("goal/main", "approval/deploy")
    assert result.missing == ("postcondition/tests",)


def test_pipeline_preserved_manifest_survives_compaction_and_checkpoint() -> None:
    history = [
        LLMMessage(role="system", content="Цель: бета к Новому году"),
        LLMMessage(role="user", content="начало"),
        *[
            LLMMessage(role="assistant", content=f"шум {number} " + "x" * 200)
            for number in range(20)
        ],
        LLMMessage(role="user", content="Owner одобрил deploy 2026-12-16"),
        LLMMessage(role="user", content="CI должен быть зелёным"),
    ]
    result = run_context_pipeline(
        history,
        budget_chars=600,
        preserve_indices=(0, len(history) - 2, len(history) - 1),
        preserved_manifest=_manifest(),
    )
    assert result.preserved_verification is not None
    assert result.preserved_verification.verified
    # Checkpoint roundtrip: manifest проверяется и по восстановленным.
    restored = deserialize_checkpoint(result.serialized_payload)
    assert verify_preserved_manifest(_manifest(), restored.messages).verified


def test_pipeline_reports_missing_manifest_entry_as_data() -> None:
    history = [
        LLMMessage(role="system", content="system"),
        LLMMessage(role="user", content="hello"),
    ]
    result = run_context_pipeline(history, budget_chars=10_000, preserved_manifest=_manifest())
    assert result.preserved_verification is not None
    assert not result.preserved_verification.verified
    assert len(result.preserved_verification.missing) == 3


def test_manifest_roundtrips_through_checkpoint_and_resume() -> None:
    messages = (
        LLMMessage(role="system", content="Цель: бета к Новому году"),
        LLMMessage(role="user", content="Owner одобрил deploy 2026-12-16"),
        LLMMessage(role="user", content="CI должен быть зелёным"),
    )
    checkpoint = ContextCheckpoint(messages=messages, preserved_manifest=_manifest())
    payload = serialize_checkpoint(checkpoint)
    restored = deserialize_checkpoint(payload)
    assert restored.preserved_manifest == _manifest()
    validation = validate_resume(payload)
    assert validation.ok
    assert validation.missing_preserved == ()


def test_resume_reports_missing_preserved_without_required_contents() -> None:
    checkpoint = ContextCheckpoint(
        messages=(LLMMessage(role="user", content="hello"),),
        preserved_manifest=_manifest(),
    )
    validation = validate_resume(serialize_checkpoint(checkpoint))
    assert not validation.ok
    assert validation.missing_preserved == (
        "goal/main",
        "approval/deploy",
        "postcondition/tests",
    )


def test_legacy_checkpoint_without_manifest_still_loads() -> None:
    checkpoint = ContextCheckpoint(messages=(LLMMessage(role="user", content="hello"),))
    payload = serialize_checkpoint(checkpoint)
    del payload["preserved_manifest"]
    # Digest пересчитан как у legacy-писателя Slice 7.
    import hashlib
    import json

    body = {key: value for key, value in payload.items() if key != "digest"}
    payload["digest"] = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    restored = deserialize_checkpoint(payload)
    assert restored.preserved_manifest is None
    assert validate_resume(payload).ok


def test_assemble_context_threads_manifest_to_checkpoint() -> None:
    history = [
        LLMMessage(role="system", content="Цель: бета к Новому году"),
        LLMMessage(role="user", content="Owner одобрил deploy 2026-12-16"),
        LLMMessage(role="user", content="CI должен быть зелёным"),
    ]
    plan = plan_prompt_assembly(total_budget_chars=10_000)
    result = assemble_context(
        history, plan=plan, preserve_indices=(0, 1, 2), preserved_manifest=_manifest()
    )
    assert result.pipeline is not None
    assert result.pipeline.checkpoint.preserved_manifest == _manifest()
    assert result.pipeline.preserved_verification is not None
    assert result.pipeline.preserved_verification.verified
