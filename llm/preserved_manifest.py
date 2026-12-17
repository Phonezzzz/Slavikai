"""Семантический preserved-set manifest (Intelligence, Slice 27).

Preserved set pipeline до сих пор задавался индексами сообщений: индекс
не говорит, ЧТО обязано пережить compaction (цель, политика, approval,
открытая postcondition, факт пользователя), и не доказывает дословность
после checkpoint/resume. Manifest — frozen записи ``kind/id/content``
с sha256-digest содержимого; проверка требует дословного присутствия
содержимого в итоговых сообщениях.

Границы:
- Manifest не является approval и не повышает доверие: запись
  ``kind="approval"`` — факт о том, что владелец Run пометил текст как
  обязательный, а не полномочие на действие.
- Проверка — дословное вхождение в ``content`` одного сообщения;
  перефразирование, stub и обрезка не засчитываются.
- Модуль чистый: без runtime wiring (transform-seam Execution, K-9),
  без хранилища (K-7).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from shared.models import JSONValue, LLMMessage

PRESERVED_MANIFEST_VERSION = 1

PreservedKind = Literal["goal", "policy", "approval", "postcondition", "user_fact"]
_KINDS = {"goal", "policy", "approval", "postcondition", "user_fact"}


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreservedEntry:
    """Одна обязательная запись preserved set."""

    kind: PreservedKind
    entry_id: str
    content: str
    digest: str

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"preserved kind недопустим: {self.kind!r}")
        if not isinstance(self.entry_id, str) or not self.entry_id.strip():
            raise ValueError("preserved entry_id должен быть непустой строкой")
        if not isinstance(self.content, str) or not self.content.strip():
            # Whitespace-only content дословно «присутствует» почти в
            # любом сообщении и ничего не доказывает.
            raise ValueError("preserved content должен быть непустой строкой")
        if self.digest != _digest(self.content):
            raise ValueError("preserved digest не совпадает с content")

    @classmethod
    def create(cls, kind: PreservedKind, entry_id: str, content: str) -> PreservedEntry:
        return cls(kind=kind, entry_id=entry_id, content=content, digest=_digest(content))

    def as_dict(self) -> dict[str, JSONValue]:
        return {
            "kind": self.kind,
            "id": self.entry_id,
            "content": self.content,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class PreservedManifest:
    """Frozen набор обязательных записей; дубли id запрещены."""

    entries: tuple[PreservedEntry, ...] = ()
    version: int = PRESERVED_MANIFEST_VERSION

    def __post_init__(self) -> None:
        if self.version != PRESERVED_MANIFEST_VERSION:
            raise ValueError(f"неподдерживаемая версия preserved manifest: {self.version}")
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, PreservedEntry) for entry in self.entries
        ):
            raise ValueError("preserved entries должен быть tuple[PreservedEntry]")
        seen: set[tuple[str, str]] = set()
        for entry in self.entries:
            key = (entry.kind, entry.entry_id)
            if key in seen:
                raise ValueError(f"дубль preserved записи: {entry.kind}/{entry.entry_id}")
            seen.add(key)

    @classmethod
    def build(cls, facts: Iterable[tuple[PreservedKind, str, str]]) -> PreservedManifest:
        return cls(
            entries=tuple(
                PreservedEntry.create(kind, entry_id, content) for kind, entry_id, content in facts
            )
        )

    def as_dict(self) -> dict[str, JSONValue]:
        return {
            "version": self.version,
            "entries": [entry.as_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, data: object) -> PreservedManifest:
        """Строгий разбор сериализованного manifest (checkpoint, Slice 39)."""
        if not isinstance(data, dict) or set(data) != {"version", "entries"}:
            raise ValueError("preserved manifest должен быть объектом version+entries")
        version = data["version"]
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("preserved manifest version должен быть int")
        raw_entries = data["entries"]
        if not isinstance(raw_entries, list):
            raise ValueError("preserved manifest entries должен быть списком")
        entries: list[PreservedEntry] = []
        for raw in raw_entries:
            if not isinstance(raw, dict) or set(raw) != {"kind", "id", "content", "digest"}:
                raise ValueError("preserved entry должен быть объектом kind/id/content/digest")
            kind, entry_id, content, digest = (
                raw["kind"],
                raw["id"],
                raw["content"],
                raw["digest"],
            )
            if not all(isinstance(value, str) for value in (kind, entry_id, content, digest)):
                raise ValueError("preserved entry поля должны быть строками")
            entries.append(
                PreservedEntry(
                    kind=cast(PreservedKind, kind),
                    entry_id=str(entry_id),
                    content=str(content),
                    digest=str(digest),
                )
            )
        return cls(entries=tuple(entries), version=version)


@dataclass(frozen=True)
class PreservedVerification:
    """Итог проверки manifest по итоговым сообщениям. Только данные."""

    present: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def verified(self) -> bool:
        return not self.missing

    def as_dict(self) -> dict[str, JSONValue]:
        return {
            "verified": self.verified,
            "present": list(self.present),
            "missing": list(self.missing),
        }


def verify_preserved_manifest(
    manifest: PreservedManifest, messages: Sequence[LLMMessage]
) -> PreservedVerification:
    """Каждая запись обязана дословно входить в content одного сообщения."""
    contents = [message.content for message in messages]
    present: list[str] = []
    missing: list[str] = []
    for entry in manifest.entries:
        label = f"{entry.kind}/{entry.entry_id}"
        if any(entry.content in content for content in contents):
            present.append(label)
        else:
            missing.append(label)
    return PreservedVerification(present=tuple(present), missing=tuple(missing))
