"""Slice 27: semantic preserved-set manifest."""

from __future__ import annotations

import pytest

from llm.context_checkpoint import deserialize_checkpoint
from llm.context_pipeline import run_context_pipeline
from llm.preserved_manifest import (
    PreservedEntry,
    PreservedManifest,
    verify_preserved_manifest,
)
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
