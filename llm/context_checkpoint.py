"""Версионированный checkpoint сжатого контекста (Intelligence, Slice 7).

Чистый формат представления (K-7/K-9): Intelligence владеет представлением
и сборкой контекста, Execution — состоянием Run и решением о resume.
Модуль НЕ подключён к runtime, не пишет в хранилища и не является
approval: сохранённый checkpoint не повышает доверие к его содержимому
(compaction/provenance не превращают retrieved-контент в инструкцию).

Что фиксирует checkpoint:
- сообщения после compaction/working-set (role/content/tool_call_id/
  tool_calls/reasoning_content; ``responses_items`` НЕ сериализуются — это
  stateless Responses-контекст одного native tool loop, не история);
- отчёты compaction/working-set, если вызывающая сторона их передала
  (бюджет в chars, over_budget — явный факт, не скрытая обрезка);
- provenance-ссылки памяти (stable_key + revision из Slice 5), на которых
  основан контекст, чтобы resume мог проверить, что ревизии не уехали;
- digest (sha256 канонического JSON payload) для обнаружения повреждения/
  подмены при загрузке. Digest — целостность формата, не подпись и не
  аутентификация: кто может переписать payload, может переписать digest.

Загрузка строгая: неизвестная версия, битый digest, лишние/отсутствующие
поля, невалидные роли/типы — ``ValueError``, а не молчаливое восстановление
части контекста.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from llm.history_compaction import COMPACTION_FORMAT_VERSION, CompactionReport
from llm.preserved_manifest import PreservedManifest
from llm.prompt_budget import message_chars
from llm.working_set import WORKING_SET_FORMAT_VERSION, WorkingSetReport
from shared.models import JSONValue, LLMMessage

CHECKPOINT_VERSION = 1
CHECKPOINT_KIND = "slavikai.context_checkpoint"

_Roles = Literal["system", "user", "assistant", "tool"]
_ROLES = {"system", "user", "assistant", "tool"}


@dataclass(frozen=True)
class MemoryProvenanceRef:
    """Ссылка на атом памяти, использованный в контексте (Slice 5)."""

    stable_key: str
    revision: str | None

    def __post_init__(self) -> None:
        if not self.stable_key.strip():
            raise ValueError("MemoryProvenanceRef.stable_key должен быть непустым")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("MemoryProvenanceRef.revision должен быть непустым или None")


@dataclass(frozen=True)
class ContextCheckpoint:
    """Checkpoint в памяти: сообщения + метаданные их получения."""

    messages: tuple[LLMMessage, ...]
    compaction: CompactionReport | None = None
    working_set: WorkingSetReport | None = None
    memory_refs: tuple[MemoryProvenanceRef, ...] = ()
    preserved_manifest: PreservedManifest | None = None
    version: int = CHECKPOINT_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", copy.deepcopy(tuple(self.messages)))
        if type(self.version) is not int or self.version != CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        messages_chars = sum(message_chars(message) for message in self.messages)
        if self.compaction is not None:
            expected = self.compaction.kept_count + (1 if self.compaction.dropped_count else 0)
            if len(self.messages) != expected:
                raise ValueError("compaction report does not match messages")
            # result_chars — размер после compaction, до working set:
            # без working_set это сами сообщения, с ним — его original.
            compaction_result = (
                self.working_set.original_chars if self.working_set is not None else messages_chars
            )
            if self.compaction.result_chars != compaction_result:
                raise ValueError("compaction report does not match messages")
        if self.working_set is not None:
            if any(
                type(i) is not int or i < 0 or i >= len(self.messages)
                for i in self.working_set.stubbed_indices
            ):
                raise ValueError("working_set stubbed index out of range")
            if self.working_set.result_chars != messages_chars:
                raise ValueError("working_set report does not match messages")


def _message_to_payload(message: LLMMessage) -> dict[str, JSONValue]:
    if message.responses_items:
        raise ValueError(
            "responses_items не сериализуются в checkpoint: это контекст "
            "одного native tool loop, а не восстанавливаемая история"
        )
    payload: dict[str, JSONValue] = {"role": message.role, "content": message.content}
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    if message.tool_calls is not None:
        payload["tool_calls"] = cast(JSONValue, copy.deepcopy(message.tool_calls))
    if message.reasoning_content is not None:
        payload["reasoning_content"] = message.reasoning_content
    return payload


def _compaction_to_payload(report: CompactionReport) -> dict[str, JSONValue]:
    return {
        "version": report.version,
        "budget_chars": report.budget_chars,
        "original_chars": report.original_chars,
        "result_chars": report.result_chars,
        "original_count": report.original_count,
        "kept_count": report.kept_count,
        "dropped_count": report.dropped_count,
        "dropped_tool_names": list(report.dropped_tool_names),
        "compacted": report.compacted,
        "over_budget": report.over_budget,
        "unit": report.unit,
    }


def _working_set_to_payload(report: WorkingSetReport) -> dict[str, JSONValue]:
    return {
        "version": report.version,
        "budget_chars": report.budget_chars,
        "original_chars": report.original_chars,
        "result_chars": report.result_chars,
        "stubbed_indices": list(report.stubbed_indices),
        "stubbed_tool_names": list(report.stubbed_tool_names),
        "over_budget": report.over_budget,
        "unit": report.unit,
    }


def _canonical_json(payload: Mapping[str, JSONValue]) -> str:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(payload: Mapping[str, JSONValue]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def serialize_checkpoint(checkpoint: ContextCheckpoint) -> dict[str, JSONValue]:
    """Checkpoint → JSON-совместимый dict с digest. Чистая функция."""
    if checkpoint.version != CHECKPOINT_VERSION:
        raise ValueError(f"неподдерживаемая версия checkpoint: {checkpoint.version}")
    payload: dict[str, JSONValue] = {
        "kind": CHECKPOINT_KIND,
        "version": checkpoint.version,
        "messages": [_message_to_payload(message) for message in checkpoint.messages],
        "compaction": (
            _compaction_to_payload(checkpoint.compaction)
            if checkpoint.compaction is not None
            else None
        ),
        "working_set": (
            _working_set_to_payload(checkpoint.working_set)
            if checkpoint.working_set is not None
            else None
        ),
        "memory_refs": [
            {"stable_key": ref.stable_key, "revision": ref.revision}
            for ref in checkpoint.memory_refs
        ],
        "preserved_manifest": (
            checkpoint.preserved_manifest.as_dict()
            if checkpoint.preserved_manifest is not None
            else None
        ),
    }
    return {**payload, "digest": _digest(payload)}


def _require_mapping(value: JSONValue, field: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise ValueError(f"checkpoint.{field} должен быть объектом")
    return value


def _require_int(value: JSONValue, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"checkpoint.{field} должен быть неотрицательным int")
    return value


def _require_bool(value: JSONValue, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"checkpoint.{field} должен быть bool")
    return value


def _require_str_list(value: JSONValue, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"checkpoint.{field} должен быть списком строк")
    return tuple(cast(list[str], value))


def _require_int_list(value: JSONValue, field: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ValueError(f"checkpoint.{field} должен быть списком int")
    return tuple(cast(list[int], value))


def _check_keys(payload: Mapping[str, JSONValue], expected: set[str], field: str) -> None:
    if set(payload) != expected:
        raise ValueError(
            f"checkpoint.{field}: ожидались поля {sorted(expected)}, получены {sorted(payload)}"
        )


def _message_from_payload(value: JSONValue) -> LLMMessage:
    payload = _require_mapping(value, "messages[]")
    allowed = {"role", "content", "tool_call_id", "tool_calls", "reasoning_content"}
    if not {"role", "content"} <= set(payload) <= allowed:
        raise ValueError(f"checkpoint.messages[]: недопустимые поля {sorted(payload)}")
    role = payload["role"]
    content = payload["content"]
    if not isinstance(role, str) or role not in _ROLES:
        raise ValueError(f"checkpoint.messages[].role недопустим: {role!r}")
    if not isinstance(content, str):
        raise ValueError("checkpoint.messages[].content должен быть str")
    tool_call_id = payload.get("tool_call_id")
    if tool_call_id is not None and not isinstance(tool_call_id, str):
        raise ValueError("checkpoint.messages[].tool_call_id должен быть str")
    reasoning = payload.get("reasoning_content")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError("checkpoint.messages[].reasoning_content должен быть str")
    tool_calls_raw = payload.get("tool_calls")
    tool_calls: list[dict[str, JSONValue]] | None = None
    if tool_calls_raw is not None:
        if not isinstance(tool_calls_raw, list) or not all(
            isinstance(call, dict) for call in tool_calls_raw
        ):
            raise ValueError("checkpoint.messages[].tool_calls должен быть списком объектов")
        tool_calls = cast(list[dict[str, JSONValue]], tool_calls_raw)
    return LLMMessage(
        role=cast(_Roles, role),
        content=content,
        tool_call_id=tool_call_id,
        tool_calls=tool_calls,
        reasoning_content=reasoning,
    )


def _compaction_from_payload(value: JSONValue) -> CompactionReport | None:
    if value is None:
        return None
    payload = _require_mapping(value, "compaction")
    _check_keys(
        payload,
        {
            "version",
            "budget_chars",
            "original_chars",
            "result_chars",
            "original_count",
            "kept_count",
            "dropped_count",
            "dropped_tool_names",
            "compacted",
            "over_budget",
            "unit",
        },
        "compaction",
    )
    if payload["unit"] != "chars":
        raise ValueError("checkpoint.compaction.unit должен быть 'chars'")
    if payload["version"] != COMPACTION_FORMAT_VERSION:
        raise ValueError("checkpoint.compaction.version не поддерживается")
    report = CompactionReport(
        version=_require_int(payload["version"], "compaction.version"),
        budget_chars=_require_int(payload["budget_chars"], "compaction.budget_chars"),
        original_chars=_require_int(payload["original_chars"], "compaction.original_chars"),
        result_chars=_require_int(payload["result_chars"], "compaction.result_chars"),
        original_count=_require_int(payload["original_count"], "compaction.original_count"),
        kept_count=_require_int(payload["kept_count"], "compaction.kept_count"),
        dropped_count=_require_int(payload["dropped_count"], "compaction.dropped_count"),
        dropped_tool_names=_require_str_list(
            payload["dropped_tool_names"], "compaction.dropped_tool_names"
        ),
        compacted=_require_bool(payload["compacted"], "compaction.compacted"),
        over_budget=_require_bool(payload["over_budget"], "compaction.over_budget"),
    )
    # Инварианты производителя: digest честно посчитан и поверх
    # бессмысленного отчёта, строгая загрузка обязана назвать его.
    if (
        report.budget_chars <= 0
        or report.kept_count + report.dropped_count != report.original_count
        or report.compacted
        != (report.dropped_count > 0 or report.result_chars < report.original_chars)
        or report.over_budget != (report.result_chars > report.budget_chars)
        or (report.compacted and report.result_chars >= report.original_chars)
        or (not report.compacted and report.result_chars != report.original_chars)
    ):
        raise ValueError("checkpoint.compaction: отчёт противоречит сам себе")
    return report


def _working_set_from_payload(value: JSONValue) -> WorkingSetReport | None:
    if value is None:
        return None
    payload = _require_mapping(value, "working_set")
    _check_keys(
        payload,
        {
            "version",
            "budget_chars",
            "original_chars",
            "result_chars",
            "stubbed_indices",
            "stubbed_tool_names",
            "over_budget",
            "unit",
        },
        "working_set",
    )
    if payload["unit"] != "chars":
        raise ValueError("checkpoint.working_set.unit должен быть 'chars'")
    if payload["version"] != WORKING_SET_FORMAT_VERSION:
        raise ValueError("checkpoint.working_set.version не поддерживается")
    report = WorkingSetReport(
        version=_require_int(payload["version"], "working_set.version"),
        budget_chars=_require_int(payload["budget_chars"], "working_set.budget_chars"),
        original_chars=_require_int(payload["original_chars"], "working_set.original_chars"),
        result_chars=_require_int(payload["result_chars"], "working_set.result_chars"),
        stubbed_indices=_require_int_list(
            payload["stubbed_indices"], "working_set.stubbed_indices"
        ),
        stubbed_tool_names=_require_str_list(
            payload["stubbed_tool_names"], "working_set.stubbed_tool_names"
        ),
        over_budget=_require_bool(payload["over_budget"], "working_set.over_budget"),
    )
    if (
        report.budget_chars <= 0
        or report.over_budget != (report.result_chars > report.budget_chars)
        or report.result_chars > report.original_chars
        or (not report.stubbed_indices and report.result_chars != report.original_chars)
        or (report.stubbed_indices and report.result_chars >= report.original_chars)
        or any(index < 0 for index in report.stubbed_indices)
        or len(set(report.stubbed_indices)) != len(report.stubbed_indices)
        or tuple(sorted(report.stubbed_indices)) != report.stubbed_indices
    ):
        raise ValueError("checkpoint.working_set: отчёт противоречит сам себе")
    return report


def deserialize_checkpoint(payload: Mapping[str, JSONValue]) -> ContextCheckpoint:
    """Строгая загрузка checkpoint; любая невалидность — ``ValueError``."""
    # Legacy payload без preserved_manifest (до Slice 39) принимается:
    # manifest там просто не записан, а не подменён пустым.
    root_keys = {
        "kind",
        "version",
        "messages",
        "compaction",
        "working_set",
        "memory_refs",
        "digest",
    }
    if set(payload) not in (root_keys, root_keys | {"preserved_manifest"}):
        raise ValueError(f"checkpoint.<root>: недопустимые поля {sorted(payload)}")
    if payload["kind"] != CHECKPOINT_KIND:
        raise ValueError(f"checkpoint.kind недопустим: {payload['kind']!r}")
    version = _require_int(payload["version"], "version")
    if version != CHECKPOINT_VERSION:
        raise ValueError(f"неподдерживаемая версия checkpoint: {version}")
    digest = payload["digest"]
    if not isinstance(digest, str):
        raise ValueError("checkpoint.digest должен быть str")
    body = {key: value for key, value in payload.items() if key != "digest"}
    try:
        actual = _digest(body)
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint payload не является каноническим JSON") from exc
    if actual != digest:
        raise ValueError("checkpoint.digest не совпадает: payload повреждён или подменён")

    messages_raw = payload["messages"]
    if not isinstance(messages_raw, list):
        raise ValueError("checkpoint.messages должен быть списком")
    refs_raw = payload["memory_refs"]
    if not isinstance(refs_raw, list):
        raise ValueError("checkpoint.memory_refs должен быть списком")
    refs: list[MemoryProvenanceRef] = []
    for item in refs_raw:
        ref = _require_mapping(item, "memory_refs[]")
        _check_keys(ref, {"stable_key", "revision"}, "memory_refs[]")
        stable_key = ref["stable_key"]
        revision = ref["revision"]
        if not isinstance(stable_key, str):
            raise ValueError("checkpoint.memory_refs[].stable_key должен быть str")
        if revision is not None and not isinstance(revision, str):
            raise ValueError("checkpoint.memory_refs[].revision должен быть str или null")
        refs.append(MemoryProvenanceRef(stable_key=stable_key, revision=revision))

    raw_manifest = payload.get("preserved_manifest")
    manifest = None if raw_manifest is None else PreservedManifest.from_dict(raw_manifest)
    return ContextCheckpoint(
        messages=tuple(_message_from_payload(item) for item in messages_raw),
        compaction=_compaction_from_payload(payload["compaction"]),
        working_set=_working_set_from_payload(payload["working_set"]),
        memory_refs=tuple(refs),
        preserved_manifest=manifest,
        version=version,
    )


def memory_refs_from_provenance(
    provenance: Sequence[Mapping[str, JSONValue]],
) -> tuple[MemoryProvenanceRef, ...]:
    """Provenance капсулы Slice 5 → ссылки checkpoint (stable_key+revision)."""
    refs: list[MemoryProvenanceRef] = []
    for entry in provenance:
        stable_key = entry.get("stable_key")
        revision = entry.get("revision")
        if not isinstance(stable_key, str) or not stable_key.strip():
            raise ValueError("provenance.stable_key должен быть непустой строкой")
        if revision is not None and not isinstance(revision, str):
            raise ValueError("provenance.revision должен быть str или None")
        refs.append(MemoryProvenanceRef(stable_key=stable_key, revision=revision))
    return tuple(refs)
