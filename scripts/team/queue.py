#!/usr/bin/env python3
"""Единая очередь SlavikAI на выделенной ветке репозитория.

Операционное состояние (режим, READY, блокеры, резервации) живёт только в
``docs/team/queue.yaml`` на ветке ``governance/queue``. Implementation PR не содержит
копии очереди, ``STATE.md`` на этой ветке — только проекция.

Запись очереди — compare-and-swap: коммит строится поверх ровно того commit, который
был прочитан, и публикуется обычным push без force. Если ветка ушла вперёд (другой
исполнитель или пауза), Git отклоняет push как non-fast-forward, и запись не меняет
состояние. ``updated_by`` — поле журнала, а не доказательство полномочий.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
QUEUE_FILE = "docs/team/queue.yaml"
STATE_FILE = "STATE.md"
DEFAULT_REF = "refs/heads/governance/queue"
DEFAULT_REMOTE = "origin"

VERSION = 2
STATUSES = (
    "ready",
    "in_progress",
    "in_review",
    "blocked",
    "needs_refinement",
    "paused",
    "done",
)
ACTIVE = ("in_progress", "in_review")
WORKTREE_PURPOSES = ("implementation", "integration")
WRITERS = ("buffy", "muse", "dot", "td", "owner")
# DEC-GOV-QUEUE-01-001 Q3: очередь ведёт PM/BA; Owner сохраняет edit как владелец
# репозитория, muse/dot/td меняют записи только через claim/review/close.
QUEUE_AUTHORS = ("buffy", "owner")
SHA1 = re.compile(r"^[0-9a-f]{40}$")
SCOPE_MARKER = re.compile(r"<!--\s*queue-scope:\s*([^>]*?)\s*-->")
OWNER_ORDER = {
    "pause": "[QUEUE-PAUSE]",
    "resume": "[QUEUE-RESUME]",
    "worktrees": "[QUEUE-WORKTREES]",
}
# DEC-GOV-QUEUE-01-001 Q3: whitelist полей для штатной правки незанятых записей.
EDITABLE_FIELDS = ("priority", "note", "blocker", "refinement", "depends_on", "scope", "status")
EDITABLE_STATUSES = ("ready", "needs_refinement", "blocked", "paused")
DEFAULT_RESUME_REQUIRES = (
    "Отдельное распоряжение Owner с маркером [QUEUE-RESUME] после снятия причины."
)

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "needs_refinement": frozenset({"ready", "paused", "blocked"}),
    "ready": frozenset({"in_progress", "needs_refinement", "paused", "blocked"}),
    "in_progress": frozenset({"in_review", "blocked", "ready", "paused", "needs_refinement"}),
    "in_review": frozenset({"done", "in_progress", "blocked"}),
    "blocked": frozenset({"ready", "in_progress", "needs_refinement", "paused"}),
    "paused": frozenset({"ready", "needs_refinement", "blocked"}),
    "done": frozenset(),
}


class QueueError(Exception):
    """Ошибка схемы, состояния или аргументов."""


class QueueConflict(QueueError):
    """Очередь изменилась между чтением и записью; запись отклонена."""


class PartialScope(QueueError):
    """PR принял не весь заявленный объём тикета."""


class OwnerOrderError(QueueError):
    """Распоряжение Owner не подтверждено."""


@dataclass(frozen=True)
class Ticket:
    """Один тикет очереди для проверки и проекции."""

    id: str
    title: str
    status: str
    priority: int
    worktree: str | None
    branch: str | None
    pr: int | None
    merged_sha: str | None
    refinement: str | None
    claim: dict[str, Any] | None
    blocker: dict[str, str] | None
    note: str | None
    evidence: str | None
    depends_on: tuple[str, ...]
    scope: tuple[str, ...]
    raw: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class PRInfo:
    """Факты о PR, полученные из GitHub, а не из файлов очереди."""

    number: int
    merged: bool
    head_sha: str
    merge_commit_sha: str | None
    base_ref: str
    body: str


def _mapping(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise QueueError(f"{where}: ожидался объект, получено {type(value).__name__}")
    return {str(key): item for key, item in value.items()}


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise QueueError(f"{where}: ожидалась непустая строка")
    return value


def _optional_text(value: object, where: str) -> str | None:
    if value is None:
        return None
    return _text(value, where)


def _optional_int(value: object, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueError(f"{where}: ожидалось целое число или null")
    return value


def _string_tuple(value: object, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise QueueError(f"{where}: ожидался список")
    return tuple(_text(item, where) for item in value)


def parse_queue(text: str, where: str = "queue.yaml") -> dict[str, Any]:
    """Разбирает YAML очереди и проверяет, что верхний уровень — объект."""
    try:
        raw: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise QueueError(f"{where}: некорректный YAML: {exc}") from exc
    return _mapping(raw, where)


def load_queue(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise QueueError(f"нет файла очереди: {path}")
    return parse_queue(path.read_text(encoding="utf-8"), str(path))


def _tickets(data: dict[str, Any]) -> list[Ticket]:
    raw = data.get("tickets")
    if not isinstance(raw, list) or not raw:
        raise QueueError("tickets: ожидался непустой список")
    tickets: list[Ticket] = []
    for index, item in enumerate(raw):
        where = f"tickets[{index}]"
        entry = _mapping(item, where)
        blocker_raw = entry.get("blocker")
        blocker: dict[str, str] | None = None
        if blocker_raw is not None:
            blocker = {
                key: _text(value, f"{where}.blocker.{key}")
                for key, value in _mapping(blocker_raw, f"{where}.blocker").items()
            }
        claim_raw = entry.get("claim")
        claim = None
        if claim_raw is not None:
            claim = dict(_mapping(claim_raw, f"{where}.claim"))
        tickets.append(
            Ticket(
                id=_text(entry.get("id"), f"{where}.id"),
                title=_text(entry.get("title"), f"{where}.title"),
                status=_text(entry.get("status"), f"{where}.status"),
                priority=_optional_int(entry.get("priority"), f"{where}.priority") or 0,
                worktree=_optional_text(entry.get("worktree"), f"{where}.worktree"),
                branch=_optional_text(entry.get("branch"), f"{where}.branch"),
                pr=_optional_int(entry.get("pr"), f"{where}.pr"),
                merged_sha=_optional_text(entry.get("merged_sha"), f"{where}.merged_sha"),
                refinement=_optional_text(entry.get("refinement"), f"{where}.refinement"),
                claim=claim,
                blocker=blocker,
                note=_optional_text(entry.get("note"), f"{where}.note"),
                evidence=_optional_text(entry.get("evidence"), f"{where}.evidence"),
                depends_on=_string_tuple(entry.get("depends_on"), f"{where}.depends_on"),
                scope=_string_tuple(entry.get("scope"), f"{where}.scope"),
                raw=entry,
            )
        )
    return tickets


def _check_cycles(tickets: list[Ticket]) -> list[str]:
    known = {ticket.id for ticket in tickets}
    graph = {ticket.id: [dep for dep in ticket.depends_on if dep in known] for ticket in tickets}
    errors: list[str] = []
    state: dict[str, int] = {}

    def visit(node: str, path: list[str]) -> None:
        if state.get(node) == 1:
            errors.append(f"цикл зависимостей: {' -> '.join([*path, node])}")
            return
        if state.get(node) == 2:
            return
        state[node] = 1
        for dep in graph[node]:
            visit(dep, [*path, node])
        state[node] = 2

    for ticket_id in graph:
        visit(ticket_id, [])
    return errors


def _approved_worktrees(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = data.get("worktrees")
    if raw is None:
        return {}
    return {
        name: _mapping(value, f"worktrees.{name}")
        for name, value in _mapping(raw, "worktrees").items()
    }


def _worktree_purpose(entry: dict[str, Any]) -> str:
    """Назначение дерева; отсутствие поля — implementation slot (обратно совместимо)."""
    purpose = entry.get("purpose")
    if purpose is None:
        return "implementation"
    return str(purpose)


def _evidence_names_release(evidence: str, pr: int, merged_sha: str) -> bool:
    lowered = evidence.lower()
    return merged_sha in lowered or f"#{pr}" in lowered


def _check_claim_shape(ticket: Ticket, revision: int) -> list[str]:
    errors: list[str] = []
    claim = ticket.claim
    assert claim is not None
    base_main = claim.get("base_main")
    if not isinstance(base_main, str) or not SHA1.match(base_main):
        errors.append(f"ticket {ticket.id}: claim.base_main должен быть полным 40-hex SHA")
    based_on = claim.get("queue_revision")
    if isinstance(based_on, bool) or not isinstance(based_on, int):
        errors.append(f"ticket {ticket.id}: claim.queue_revision должен быть целым числом")
    elif based_on >= revision:
        errors.append(
            f"ticket {ticket.id}: claim.queue_revision {based_on} не меньше текущей "
            f"ревизии {revision}; claim сделан по устаревшей базе"
        )
    if claim.get("by") not in WRITERS:
        errors.append(f"ticket {ticket.id}: claim.by вне списка {', '.join(WRITERS)}")
    if not isinstance(claim.get("at"), str) or not str(claim.get("at")).strip():
        errors.append(f"ticket {ticket.id}: claim.at обязателен")
    if ticket.worktree is not None and claim.get("worktree") != ticket.worktree:
        errors.append(f"ticket {ticket.id}: claim.worktree не совпадает с worktree тикета")
    if ticket.branch is not None and claim.get("branch") != ticket.branch:
        errors.append(f"ticket {ticket.id}: claim.branch не совпадает с branch тикета")
    return errors


def validate(data: dict[str, Any], root: Path = ROOT) -> list[str]:
    """Проверяет схему и инварианты очереди без сети."""
    errors: list[str] = []
    if data.get("version") != VERSION:
        errors.append(f"version: поддерживается только {VERSION}")
    revision = data.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        errors.append("revision: ожидалось целое число >= 1")
        revision = 1
    mode = data.get("mode")
    if mode not in ("active", "paused"):
        errors.append("mode: ожидалось active или paused")
    if mode == "paused":
        for name in ("mode_reason", "resume_requires"):
            if not isinstance(data.get(name), str) or not str(data.get(name)).strip():
                errors.append(f"{name}: обязателен при mode=paused")
    if data.get("updated_by") not in WRITERS:
        errors.append(f"updated_by: ожидалось одно из {', '.join(WRITERS)}")
    for name in ("mode_order", "worktrees_order"):
        order = data.get(name)
        if order is not None and not isinstance(order, dict):
            errors.append(f"{name}: ожидался объект или null")

    worktrees = _approved_worktrees(data)
    for name, entry in worktrees.items():
        _text(entry.get("path"), f"worktrees.{name}.path")
        if not isinstance(entry.get("approved"), bool):
            errors.append(f"worktrees.{name}.approved: ожидалось true/false")
        purpose = entry.get("purpose")
        if purpose is not None and purpose not in WORKTREE_PURPOSES:
            errors.append(
                f"worktrees.{name}.purpose: ожидалось одно из {', '.join(WORKTREE_PURPOSES)}"
            )

    try:
        tickets = _tickets(data)
    except QueueError as exc:
        return [*errors, str(exc)]

    known = {ticket.id for ticket in tickets}
    by_id = {ticket.id: ticket for ticket in tickets}
    seen: set[str] = set()
    busy: dict[str, str] = {}
    for ticket in tickets:
        where = f"ticket {ticket.id}"
        if ticket.id in seen:
            errors.append(f"{where}: повторяющийся id")
        seen.add(ticket.id)
        if ticket.status not in STATUSES:
            errors.append(f"{where}: неизвестный status {ticket.status!r}")
        if len(set(ticket.scope)) != len(ticket.scope):
            errors.append(f"{where}: scope содержит повторы")
        if ticket.worktree is not None:
            if ticket.worktree not in worktrees:
                errors.append(f"{where}: worktree {ticket.worktree!r} отсутствует в worktrees")
            elif worktrees[ticket.worktree].get("approved") is not True and ticket.status in (
                *ACTIVE,
                "ready",
            ):
                errors.append(
                    f"{where}: worktree {ticket.worktree} не разрешён (approved: false); "
                    "активная работа в нём недопустима — нужен blocked с решением Owner"
                )
            elif _worktree_purpose(
                worktrees[ticket.worktree]
            ) == "integration" and ticket.status in (*ACTIVE, "ready"):
                errors.append(
                    f"{where}: worktree {ticket.worktree} integration-only; "
                    "implementation-задача в нём недопустима"
                )
        if ticket.status == "blocked":
            if ticket.blocker is None:
                errors.append(f"{where}: blocked требует blocker")
            elif not ticket.blocker.get("reason") or not ticket.blocker.get("unblock"):
                errors.append(f"{where}: blocker требует reason и unblock")
            if ticket.claim is not None:
                errors.append(f"{where}: blocked не может держать claim — освободите его")
        if ticket.status == "needs_refinement" and not ticket.note and not ticket.blocker:
            errors.append(f"{where}: needs_refinement требует note или blocker с причиной")
        if ticket.status == "ready":
            if not ticket.refinement:
                errors.append(f"{where}: ready требует refinement")
            elif not (root / ticket.refinement).is_file():
                errors.append(f"{where}: нет файла пакета {ticket.refinement}")
            if ticket.blocker is not None:
                errors.append(f"{where}: ready не может иметь blocker")
            if ticket.claim is not None:
                errors.append(f"{where}: ready не может иметь claim")
            unmet = [
                dep
                for dep in ticket.depends_on
                if by_id.get(dep) is None or by_id[dep].status != "done"
            ]
            if unmet:
                errors.append(f"{where}: ready при незакрытых зависимостях {', '.join(unmet)}")
        if ticket.status == "done":
            if ticket.pr is None:
                errors.append(f"{where}: done требует pr")
            if not ticket.merged_sha or not SHA1.match(ticket.merged_sha):
                errors.append(f"{where}: done требует точный merged_sha (40 hex)")
            if not ticket.evidence:
                errors.append(f"{where}: done требует evidence")
            elif ticket.pr is not None and ticket.merged_sha and SHA1.match(ticket.merged_sha):
                if not _evidence_names_release(ticket.evidence, ticket.pr, ticket.merged_sha):
                    errors.append(f"{where}: evidence должно ссылаться на #{ticket.pr} или SHA")
            if ticket.claim is not None:
                errors.append(f"{where}: done требует освобождённый claim")
        if ticket.status in ACTIVE:
            if ticket.worktree is None or not ticket.branch:
                errors.append(f"{where}: {ticket.status} требует worktree и branch")
            if ticket.status == "in_review" and ticket.pr is None:
                errors.append(f"{where}: in_review требует номер PR")
            if ticket.claim is None:
                errors.append(
                    f"{where}: {ticket.status} требует claim — зарезервируйте тикет и worktree"
                )
            if ticket.claim is not None:
                errors.extend(_check_claim_shape(ticket, revision))
            if ticket.worktree is not None:
                if ticket.worktree in busy:
                    errors.append(
                        f"{where}: worktree {ticket.worktree} уже занят "
                        f"тикетом {busy[ticket.worktree]}"
                    )
                busy[ticket.worktree] = ticket.id
        if ticket.id in ticket.depends_on:
            errors.append(f"{where}: тикет не может зависеть от себя")
        for dep in ticket.depends_on:
            if dep not in known:
                errors.append(f"{where}: неизвестная зависимость {dep}")

    errors.extend(_check_cycles(tickets))
    return errors


def _changed_fields(before: Mapping[str, Any], after: Mapping[str, Any]) -> set[str]:
    keys = {key for key in set(before) | set(after) if key not in {"updated_at", "updated_by"}}
    return {key for key in keys if before.get(key) != after.get(key)}


def _order_is_verified(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    return all(isinstance(value.get(name), str) and value[name] for name in ("url", "author"))


def _order_url(value: object) -> str | None:
    """Источник распоряжения: новизна проверяется по url, а не по verified_at."""
    if not isinstance(value, dict):
        return None
    url = value.get("url")
    return url if isinstance(url, str) and url else None


def validate_transitions(previous: dict[str, Any], data: dict[str, Any]) -> list[str]:
    """Проверяет ревизию и переходы. Вызывается только там, где меняется очередь."""
    errors: list[str] = []
    old_revision = previous.get("revision")
    new_revision = data.get("revision")
    if isinstance(old_revision, int) and isinstance(new_revision, int):
        if new_revision != old_revision + 1:
            errors.append(
                f"revision: ожидалось {old_revision + 1} (предыдущая + 1), получено "
                f"{new_revision}; перечитайте очередь и повторите правку"
            )
    else:
        errors.append("revision: база сравнения без целочисленной ревизии")

    if previous.get("mode") != data.get("mode"):
        if not _order_is_verified(data.get("mode_order")):
            errors.append(
                "mode: смена режима требует проверяемого распоряжения Owner (mode_order.url/author)"
            )
        elif _order_url(data.get("mode_order")) == _order_url(previous.get("mode_order")):
            errors.append("mode: распоряжение Owner должно быть новым, а не прошлым")
    if previous.get("worktrees") != data.get("worktrees"):
        if not _order_is_verified(data.get("worktrees_order")):
            errors.append(
                "worktrees: изменение закрытого списка требует распоряжения Owner "
                "(worktrees_order.url/author)"
            )
        elif _order_url(data.get("worktrees_order")) == _order_url(previous.get("worktrees_order")):
            errors.append(
                "worktrees: распоряжение Owner должно быть новым, а не прошлым "
                "(нельзя повторно использовать worktrees_order)"
            )

    try:
        old_tickets = {ticket.id: ticket.raw for ticket in _tickets(previous)}
    except QueueError:
        old_tickets = {}
    try:
        new_tickets = {ticket.id: ticket for ticket in _tickets(data)}
    except QueueError:
        return errors

    for ticket_id in sorted(set(old_tickets) - set(new_tickets)):
        errors.append(f"ticket {ticket_id}: тикеты не удаляются; переведите в done или paused")

    for ticket_id, ticket in new_tickets.items():
        before = old_tickets.get(ticket_id)
        if before is None:
            continue
        changed = _changed_fields(before, ticket.raw)
        if not changed:
            continue
        if ticket.raw.get("updated_at") == before.get("updated_at"):
            errors.append(f"ticket {ticket_id}: изменение без нового updated_at (пишите ISO-время)")
        old_status = str(before.get("status"))
        if ticket.status != old_status:
            if ticket.status not in ALLOWED_TRANSITIONS.get(old_status, frozenset()):
                errors.append(
                    f"ticket {ticket_id}: переход {old_status} -> {ticket.status} недопустим"
                )
            entering = ticket.status in ACTIVE and old_status not in ACTIVE
            if entering and ticket.claim is None:
                errors.append(
                    f"ticket {ticket_id}: старт без claim; сначала зарезервируйте тикет и worktree"
                )
            if ticket.status == "done" and not ticket.merged_sha:
                errors.append(f"ticket {ticket_id}: done без merge SHA")
    return errors


def _active_table(tickets: list[Ticket]) -> list[str]:
    rows = [
        "| Тикет | Статус | PR | Claim | Worktree | Что мешает |",
        "|---|---|---|---|---|---|",
    ]
    for ticket in tickets:
        pr = f"#{ticket.pr}" if ticket.pr is not None else "—"
        claim = "зарезервирован" if ticket.claim else "—"
        worktree = ticket.worktree or "—"
        blocker = ticket.blocker["reason"] if ticket.blocker else "—"
        rows.append(f"| {ticket.id} | {ticket.status} | {pr} | {claim} | {worktree} | {blocker} |")
    return rows


def _blocker_line(ticket: Ticket) -> str:
    assert ticket.blocker is not None
    parts = [ticket.blocker["reason"].rstrip(".")]
    if ticket.blocker.get("gate"):
        parts.append(f"Гейт: {ticket.blocker['gate']}")
    parts.append(f"Снять: {ticket.blocker['unblock']}")
    parts.append(f"Решает: {ticket.blocker.get('owner', '—')}")
    return f"- **{ticket.id}** — " + ". ".join(part.rstrip(".") for part in parts) + "."


def render(data: dict[str, Any], commit: str | None = None) -> str:
    """Строит детерминированную проекцию очереди."""
    tickets = sorted(_tickets(data), key=lambda item: (item.priority, item.id))
    mode = str(data.get("mode"))
    mode_label = "PAUSED" if mode == "paused" else "ACTIVE"
    lines = [f"**Режим:** {mode_label} · ревизия {data.get('revision')}"]
    if commit:
        lines.append(f"**Commit очереди:** `{commit}`")
    if mode == "paused":
        lines.append(f"**Причина:** {data.get('mode_reason')}")
        lines.append(f"**Снятие паузы:** {data.get('resume_requires')}")
    lines.append(f"**Очередь сверена:** {data.get('updated_at')} · {data.get('updated_by')}")

    active = [ticket for ticket in tickets if ticket.status in ACTIVE]
    ready = [ticket for ticket in tickets if ticket.status == "ready"]
    blocked = [ticket for ticket in tickets if ticket.status == "blocked"]
    waiting = [ticket for ticket in tickets if ticket.status in ("needs_refinement", "paused")]

    lines.extend(["", f"### Активная работа ({len(active)})"])
    lines.extend(_active_table(active) if active else ["Нет тикетов с claim и PR."])

    lines.extend(["", f"### Следующие ({len(ready)})"])
    if ready:
        for index, ticket in enumerate(ready, start=1):
            lines.append(f"{index}. **{ticket.id}** — {ticket.title}")
    else:
        lines.append("Нет `ready` тикетов.")

    lines.extend(["", f"### Блокеры ({len(blocked)})"])
    if blocked:
        lines.extend(_blocker_line(ticket) for ticket in blocked)
    else:
        lines.append("Блокеров нет.")

    if waiting:
        lines.extend(["", f"### Ожидают пакета или решения ({len(waiting)})"])
        for ticket in waiting:
            reason = ticket.note or "пакет не готов"
            lines.append(f"- **{ticket.id}** — {reason.rstrip('.')}.")
            if ticket.blocker is not None:
                lines.append(f"  - Блокер: {ticket.blocker['reason'].rstrip('.')}")
                if ticket.blocker.get("gate"):
                    lines.append(f"  - Гейт: {ticket.blocker['gate']}")
                lines.append(f"  - Снять: {ticket.blocker['unblock']}")
                lines.append(f"  - Решает: {ticket.blocker.get('owner', '—')}")

    if mode == "paused":
        lines.extend(
            [
                "",
                "### Предупреждения",
                "- новые implementation-старты запрещены до распоряжения Owner",
            ]
        )

    counts = {
        status: sum(1 for ticket in tickets if ticket.status == status) for status in STATUSES
    }
    summary = " · ".join(f"{status}: {count}" for status, count in counts.items() if count)
    lines.extend(["", f"Всего тикетов: {len(tickets)} · {summary}"])
    return "\n".join(lines)


def state_document(data: dict[str, Any], commit: str | None = None) -> str:
    """Содержимое STATE.md на ветке очереди: только проекция, без второй копии."""
    return (
        "# SlavikAI — проекция очереди\n\n"
        "Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).\n"
        "Факты о PR, checks и merge берутся из GitHub, а не из этого файла.\n\n"
        f"{render(data, commit)}\n"
    )


def _run(
    root: Path,
    *args: str,
    env: dict[str, str] | None = None,
    allow_failure: bool = False,
) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            [*args],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
    except FileNotFoundError as exc:
        raise QueueError(f"команда недоступна: {args[0]}") from exc
    if result.returncode != 0 and not allow_failure:
        raise QueueError(f"{' '.join(args)}: {result.stderr.strip() or result.stdout.strip()}")
    return result


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    return _run(root, "git", *args, env=env).stdout.strip()


def _git_or_none(root: Path, *args: str) -> str | None:
    result = _run(root, "git", *args, allow_failure=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def fetch_queue(root: Path, remote: str, ref: str) -> tuple[dict[str, Any], str]:
    """Читает очередь с удалённой ветки и возвращает данные и commit."""
    result = _run(root, "git", "fetch", "--quiet", "--no-tags", remote, ref, allow_failure=True)
    if result.returncode != 0:
        raise QueueError(
            f"ветка очереди {ref} недоступна на {remote}: {result.stderr.strip()}; "
            "создайте её командой queue.py init"
        )
    commit = _git(root, "rev-parse", "FETCH_HEAD")
    shown = _git(root, "show", f"{commit}:{QUEUE_FILE}")
    return parse_queue(shown, f"{commit}:{QUEUE_FILE}"), commit


def queue_at(root: Path, ref: str) -> tuple[dict[str, Any], str]:
    """Читает очередь из произвольного локального ref (для --previous)."""
    commit = _git(root, "rev-parse", "--verify", ref)
    shown = _git(root, "show", f"{commit}:{QUEUE_FILE}")
    return parse_queue(shown, f"{commit}:{QUEUE_FILE}"), commit


def _write_tree(root: Path, files: Mapping[str, str], parent: str | None) -> str:
    with tempfile.TemporaryDirectory(prefix="slavikai-queue-") as tmp:
        index = Path(tmp) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(index)}
        if parent is None:
            _git(root, "read-tree", "--empty", env=env)
        else:
            _git(root, "read-tree", parent, env=env)
        for path, content in files.items():
            blob_path = Path(tmp) / ("blob-" + path.replace("/", "_"))
            blob_path.write_text(content, encoding="utf-8")
            blob_sha = _git(root, "hash-object", "-w", str(blob_path), env=env)
            _git(
                root,
                "update-index",
                "--add",
                "--cacheinfo",
                f"100644,{blob_sha},{path}",
                env=env,
            )
        return _git(root, "write-tree", env=env)


def cas_write(
    root: Path,
    data: dict[str, Any],
    parent: str,
    message: str,
    remote: str,
    ref: str,
    extra: Mapping[str, str] | None = None,
) -> str:
    """Публикует очередь поверх прочитанного commit; non-fast-forward = отказ."""
    files = {
        QUEUE_FILE: dump_queue(data),
        STATE_FILE: state_document(data),
    }
    if extra:
        files.update(extra)
    tree = _write_tree(root, files, parent)
    commit = _git(root, "commit-tree", tree, "-p", parent, "-m", message)
    result = _run(root, "git", "push", remote, f"{commit}:{ref}", allow_failure=True)
    if result.returncode != 0:
        raise QueueConflict(
            "запись отклонена: очередь уже изменена другим исполнителем или паузой; "
            f"перечитайте {ref} и повторите. git: {result.stderr.strip()}"
        )
    tip = _git(root, "ls-remote", "--heads", remote, ref).split()
    if not tip or tip[0] != commit:
        raise QueueConflict(
            f"после push {ref} указывает не на {commit}; состояние перечитано, запись не принята"
        )
    return commit


def dump_queue(data: dict[str, Any]) -> str:
    """Сериализует очередь в стабильном порядке полей."""
    payload = copy.deepcopy(data)
    tickets = payload.get("tickets")
    if isinstance(tickets, list):
        payload["tickets"] = [_ordered(_mapping(item, "ticket")) for item in tickets]
    return yaml.safe_dump(
        payload,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=100,
    )


TICKET_ORDER = (
    "id",
    "title",
    "epic",
    "stream",
    "status",
    "priority",
    "depends_on",
    "scope",
    "worktree",
    "branch",
    "pr",
    "merged_sha",
    "refinement",
    "evidence",
    "claim",
    "blocker",
    "audit",
    "note",
    "updated_by",
    "updated_at",
)


def _ordered(ticket: dict[str, Any]) -> dict[str, Any]:
    ordered = {name: ticket.get(name) for name in TICKET_ORDER if name in ticket}
    for name, value in ticket.items():
        if name not in ordered:
            ordered[name] = value
    return ordered


def _today() -> str:
    return date.today().isoformat()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _ticket_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = data.get("tickets")
    if not isinstance(raw, list):
        raise QueueError("tickets: ожидался список")
    return [_mapping(item, "ticket") for item in raw]


def _ticket(data: dict[str, Any], ticket_id: str) -> Ticket:
    for ticket in _tickets(data):
        if ticket.id == ticket_id:
            return ticket
    raise QueueError(f"нет тикета {ticket_id}")


def _eligible_ready(data: dict[str, Any]) -> list[Ticket]:
    by_id = {ticket.id: ticket for ticket in _tickets(data)}
    return sorted(
        (
            ticket
            for ticket in by_id.values()
            if ticket.status == "ready"
            and all(
                by_id.get(dep) is not None and by_id[dep].status == "done"
                for dep in ticket.depends_on
            )
            and ticket.blocker is None
        ),
        key=lambda item: (item.priority, item.id),
    )


def _require_active(data: Mapping[str, Any], action: str) -> None:
    """Под объявленной паузой любая запись очереди отклоняется закрыто."""
    if data.get("mode") != "active":
        raise QueueError(f"mode: {action} запрещён, режим не active (paused)")


def claim_plan(
    data: dict[str, Any],
    ticket_id: str,
    worktree: str,
    branch: str,
    base_main: str,
    author: str = "muse",
    root: Path = ROOT,
    now: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Строит очередь с зарезервированными тикетом и worktree. Ничего не пишет."""
    errors: list[str] = []
    if not SHA1.match(base_main):
        errors.append("base_main: ожидался полный 40-hex SHA origin/main")
    if data.get("mode") != "active":
        errors.append("mode: claim запрещён, режим не active")
    if author not in WRITERS:
        errors.append(f"by: ожидалось одно из {', '.join(WRITERS)}")
    ticket = _ticket(data, ticket_id)
    if ticket.status != "ready":
        errors.append(f"ticket {ticket_id}: claim возможен только из ready, сейчас {ticket.status}")
    if ticket.blocker is not None:
        errors.append(f"ticket {ticket_id}: claim при blocker запрещён")
    if not ticket.refinement or not (root / ticket.refinement).is_file():
        errors.append(f"ticket {ticket_id}: нет пакета {ticket.refinement}")
    worktrees = _approved_worktrees(data)
    if worktree not in worktrees:
        errors.append(f"worktree {worktree}: отсутствует в worktrees")
    elif worktrees[worktree].get("approved") is not True:
        errors.append(f"worktree {worktree}: не разрешён (approved: false)")
    elif _worktree_purpose(worktrees[worktree]) == "integration":
        errors.append(f"worktree {worktree}: integration-only — implementation claim запрещён")
    else:
        busy = [
            item.id
            for item in _tickets(data)
            if item.worktree == worktree and item.status in ACTIVE
        ]
        if busy:
            errors.append(f"worktree {worktree}: уже занят тикетом {busy[0]}")
    by_id = {item.id: item for item in _tickets(data)}
    unmet = [
        dep for dep in ticket.depends_on if by_id.get(dep) is None or by_id[dep].status != "done"
    ]
    if unmet:
        errors.append(f"ticket {ticket_id}: незакрытые зависимости {', '.join(unmet)}")
    if errors:
        raise QueueError("; ".join(errors))

    revision = int(data.get("revision", 0))
    record = {
        "base_main": base_main,
        "queue_revision": revision,
        "worktree": worktree,
        "branch": branch,
        "by": author,
        "at": now or _now(),
    }
    new_data = copy.deepcopy(data)
    new_data["revision"] = revision + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    entries = _ticket_entries(data)
    new_entries: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("id") != ticket_id:
            new_entries.append(entry)
            continue
        updated = copy.deepcopy(entry)
        updated.update(
            {
                "status": "in_progress",
                "worktree": worktree,
                "branch": branch,
                "pr": None,
                "merged_sha": None,
                "evidence": None,
                "claim": record,
                "updated_by": author,
                "updated_at": _now(),
            }
        )
        new_entries.append(updated)
    new_data["tickets"] = new_entries
    errors = validate(new_data, root)
    errors.extend(validate_transitions(data, new_data))
    if errors:
        raise QueueError("; ".join(errors))
    return new_data, record


def release_plan(
    data: dict[str, Any],
    ticket_id: str,
    status: str,
    note: str,
    author: str = "muse",
) -> dict[str, Any]:
    """Освобождает claim и слот: тикет возвращается в ready/paused/needs_refinement."""
    _require_active(data, "release")
    if status not in ("ready", "paused", "needs_refinement"):
        raise QueueError("release: status должен быть ready, paused или needs_refinement")
    if not note.strip():
        raise QueueError("release: нужна причина в note")
    if author not in WRITERS:
        raise QueueError(f"release: by вне списка {', '.join(WRITERS)}")
    _ticket(data, ticket_id)
    new_data = copy.deepcopy(data)
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    entries = _ticket_entries(data)
    new_entries: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("id") != ticket_id:
            new_entries.append(entry)
            continue
        updated = copy.deepcopy(entry)
        updated.update(
            {
                "status": status,
                "claim": None,
                "worktree": None,
                "branch": None,
                "pr": None,
                "note": note,
                "updated_by": author,
                "updated_at": _now(),
            }
        )
        new_entries.append(updated)
    new_data["tickets"] = new_entries
    errors = validate(new_data)
    errors.extend(validate_transitions(data, new_data))
    if errors:
        raise QueueError("; ".join(errors))
    return new_data


def review_plan(
    data: dict[str, Any],
    ticket_id: str,
    pr: int,
    author: str = "muse",
) -> dict[str, Any]:
    """Переводит зарезервированный тикет в in_review с номером PR."""
    _require_active(data, "review")
    if pr < 1:
        raise QueueError("review: нужен номер PR")
    if author not in WRITERS:
        raise QueueError(f"by: ожидалось одно из {', '.join(WRITERS)}")
    ticket = _ticket(data, ticket_id)
    if ticket.status != "in_progress":
        raise QueueError(f"review: тикет в статусе {ticket.status!r}, ожидался in_progress")
    new_data = copy.deepcopy(data)
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    entries = _ticket_entries(data)
    new_entries: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("id") != ticket_id:
            new_entries.append(entry)
            continue
        updated = copy.deepcopy(entry)
        updated.update(
            {
                "status": "in_review",
                "pr": pr,
                "updated_by": author,
                "updated_at": _now(),
            }
        )
        new_entries.append(updated)
    new_data["tickets"] = new_entries
    errors = validate(new_data)
    errors.extend(validate_transitions(data, new_data))
    if errors:
        raise QueueError("; ".join(errors))
    return new_data


def _parse_edit_blocker(raw: str) -> dict[str, str] | None:
    """Строит блокер из ``--set blocker=JSON``; ``none`` снимает его."""
    if raw.strip().lower() in {"none", "null"}:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise QueueError(f"edit: blocker ожидался JSON или none ({exc.msg})") from None
    mapping = _mapping(payload, "edit.blocker")
    unknown = set(mapping) - {"reason", "gate", "unblock", "owner"}
    if unknown:
        raise QueueError(f"edit: неизвестные поля blocker: {', '.join(sorted(unknown))}")
    reason = str(mapping.get("reason") or "").strip()
    unblock = str(mapping.get("unblock") or "").strip()
    if not reason or not unblock:
        raise QueueError("edit: blocker требует непустые reason и unblock")
    # None не превращается в строку "None": пустые значения просто не пишутся.
    return {
        str(key): str(value)
        for key, value in mapping.items()
        if value is not None and str(value).strip()
    }


def _edit_value(field: str, raw: str) -> Any:
    """Приводит значение ``--set`` к типу поля очереди."""
    if field == "priority":
        try:
            priority = int(raw)
        except ValueError:
            raise QueueError(f"edit: priority ожидался целым, получено {raw!r}") from None
        if priority < 1:
            raise QueueError("edit: priority должно быть >= 1")
        return priority
    if field in ("depends_on", "scope"):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if field == "blocker":
        return _parse_edit_blocker(raw)
    if field == "status":
        if raw not in EDITABLE_STATUSES:
            raise QueueError(
                "edit: status может стать только "
                f"{', '.join(EDITABLE_STATUSES)}; старт, review и done — штатные "
                "claim/review/close"
            )
        return raw
    if not raw.strip():
        raise QueueError(f"edit: {field} не может быть пустым")
    return raw


def edit_plan(
    data: dict[str, Any],
    ticket_id: str,
    changes: Mapping[str, str],
    author: str = "buffy",
    root: Path = ROOT,
) -> dict[str, Any]:
    """Штатная правка незанятой non-DONE записи (DEC-GOV-QUEUE-01-001 Q3)."""
    _require_active(data, "edit")
    errors: list[str] = []
    if author not in QUEUE_AUTHORS:
        errors.append(
            f"edit: очередь ведёт PM/BA ({', '.join(QUEUE_AUTHORS)}); роли muse/dot/td "
            "меняют записи через claim/review/close, а не edit (TEAM.md, DEC-GOV-QUEUE-01-001 Q3)"
        )
    ticket = _ticket(data, ticket_id)
    unknown = sorted(set(changes) - set(EDITABLE_FIELDS))
    if unknown:
        errors.append(
            f"ticket {ticket_id}: edit не разрешает поля {', '.join(unknown)}; "
            f"допустимы {', '.join(EDITABLE_FIELDS)}"
        )
    if ticket.claim is not None or ticket.status in ACTIVE:
        errors.append(
            f"ticket {ticket_id}: edit запрещён, пока тикет занят (сначала release или "
            "закрытие штатной операцией)"
        )
    if ticket.status == "done":
        errors.append(f"ticket {ticket_id}: edit запрещён для done")
    parsed: dict[str, Any] = {}
    for name, raw in changes.items():
        if name not in EDITABLE_FIELDS:
            continue
        try:
            parsed[name] = _edit_value(name, raw)
        except QueueError as exc:
            errors.append(str(exc))
    if "scope" in parsed and ticket.scope:
        removed = sorted(set(ticket.scope) - set(parsed["scope"]))
        if removed:
            errors.append(
                f"ticket {ticket_id}: edit не может стирать ранее принятый scope "
                f"({', '.join(removed)}); scope только дополняется "
                "(DEC-GOV-QUEUE-01-001 Q3)"
            )
    if errors:
        raise QueueError("; ".join(errors))

    new_data = copy.deepcopy(data)
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    new_entries: list[dict[str, Any]] = []
    for entry in _ticket_entries(data):
        if entry.get("id") != ticket_id:
            new_entries.append(entry)
            continue
        updated = copy.deepcopy(entry)
        updated.update(parsed)
        updated["updated_by"] = author
        updated["updated_at"] = _now()
        new_entries.append(updated)
    new_data["tickets"] = new_entries
    errors = validate(new_data, root)
    errors.extend(validate_transitions(data, new_data))
    if errors:
        raise QueueError("; ".join(errors))
    return new_data


def add_plan(
    data: dict[str, Any],
    spec: Mapping[str, Any],
    author: str = "buffy",
    root: Path = ROOT,
) -> dict[str, Any]:
    """Заводит запись в needs_refinement без claim и READY (DEC-GOV-QUEUE-01-001 Q4)."""
    _require_active(data, "add")
    errors: list[str] = []
    if author not in WRITERS:
        errors.append(f"add: by вне списка {', '.join(WRITERS)}")
    tickets = _tickets(data)
    ticket_id = str(spec.get("id") or "").strip()
    if not ticket_id:
        errors.append("add: нужен уникальный id")
    elif any(ticket.id == ticket_id for ticket in tickets):
        errors.append(f"ticket {ticket_id}: уже существует")
    for name in ("title", "epic", "stream", "note"):
        if not str(spec.get(name) or "").strip():
            errors.append(f"add: {name} обязателен и не может быть пустым")
    epics = {str(ticket.raw.get("epic")) for ticket in tickets if ticket.raw.get("epic")}
    epic = str(spec.get("epic") or "")
    if epic and epic not in epics:
        errors.append(
            f"add: epic {epic!r} не существует в очереди ({', '.join(sorted(epics))}); "
            "новый epic — решение Owner, не операция add"
        )
    streams = {str(ticket.raw.get("stream")) for ticket in tickets if ticket.raw.get("stream")}
    stream = str(spec.get("stream") or "")
    if stream and stream not in streams:
        errors.append(
            f"add: stream {stream!r} не существует в очереди ({', '.join(sorted(streams))})"
        )
    priority_raw = spec.get("priority")
    try:
        priority = int(priority_raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        errors.append(f"add: priority ожидался целым, получено {priority_raw!r}")
        priority = 0
    if priority < 1:
        errors.append("add: priority должно быть >= 1")
    if errors:
        raise QueueError("; ".join(errors))

    now = _now()
    entry: dict[str, Any] = {
        "id": ticket_id,
        "title": str(spec["title"]),
        "epic": epic,
        "stream": stream,
        "status": "needs_refinement",
        "priority": priority,
        "depends_on": [],
        "scope": [],
        "worktree": None,
        "branch": None,
        "pr": None,
        "merged_sha": None,
        "refinement": spec.get("refinement"),
        "evidence": None,
        "claim": None,
        "blocker": None,
        "audit": {"state": "none", "report": None},
        "note": str(spec["note"]),
        "updated_by": author,
        "updated_at": now,
    }
    new_data = copy.deepcopy(data)
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    new_data["tickets"] = [*_ticket_entries(data), entry]
    errors = validate(new_data, root)
    errors.extend(validate_transitions(data, new_data))
    if errors:
        raise QueueError("; ".join(errors))
    return new_data


def register_worktree_plan(
    data: dict[str, Any],
    name: str,
    path: Path,
    order: Mapping[str, str],
    purpose: str = "integration",
    stream: str | None = None,
    author: str = "buffy",
    root: Path = ROOT,
) -> dict[str, Any]:
    """Регистрирует существующее integration-дерево по распоряжению Owner."""
    _require_active(data, "worktrees")
    errors: list[str] = []
    if author not in WRITERS:
        errors.append(f"worktrees: by вне списка {', '.join(WRITERS)}")
    if purpose != "integration":
        errors.append(
            "worktrees: операция регистрирует только дерево purpose=integration; "
            "implementation-слоты — решение Owner, не операция worktrees"
        )
    worktrees = _approved_worktrees(data)
    if name in worktrees:
        errors.append(f"worktrees.{name}: уже зарегистрировано")
    if not path.is_absolute():
        errors.append(f"worktrees.{name}: путь должен быть абсолютным, получено {str(path)!r}")
    # Сравнение по каноническому пути: `..`, `.` и симлинки не должны обходить проверку.
    resolved = path.resolve()
    registered = {
        str(Path(line.removeprefix("worktree ")).resolve())
        for line in (_git_or_none(root, "worktree", "list", "--porcelain") or "").splitlines()
        if line.startswith("worktree ")
    }
    if str(resolved) not in registered:
        errors.append(
            f"worktrees.{name}: {path} нет в `git worktree list` этого репозитория "
            "— новые физические деревья этой операцией не создаются"
        )
    if stream is not None:
        streams = {
            str(ticket.raw.get("stream")) for ticket in _tickets(data) if ticket.raw.get("stream")
        }
        if stream not in streams:
            errors.append(
                f"worktrees.{name}: stream {stream!r} не существует в очереди "
                f"({', '.join(sorted(streams))})"
            )
    if errors:
        raise QueueError("; ".join(errors))

    entry: dict[str, Any] = {
        "path": str(resolved),
        "approved": True,
        "purpose": purpose,
        "note": (
            "Integration-only (JIT rebase переданных веток и fast-forward в main); "
            f"зарегистрировано по распоряжению Owner {order.get('url')}; "
            "claim под implementation отклоняется."
        ),
    }
    if stream is not None:
        entry["stream"] = stream
    new_data = copy.deepcopy(data)
    new_data["worktrees"] = {**worktrees, name: entry}
    new_data["worktrees_order"] = dict(order)
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    errors = validate(new_data, root)
    errors.extend(validate_transitions(data, new_data))
    if errors:
        raise QueueError("; ".join(errors))
    return new_data


def _mentioned(body: str, item: str) -> bool:
    """Упоминание целым токеном, без учёта регистра.

    Подстрочное сравнение принимало бы ``work`` внутри слова ``WORKTREES`` и
    ``integration`` внутри ``integration-only`` считало бы совпадением имени
    дерева. Границы — не-алфанумерические символы с обеих сторон.
    """
    # Границы — символы, из которых состоят пути и имена деревьев. Дефис,
    # подчёркивание, точка и слэш тоже считаются частью слова: иначе
    # "Slavikai-integration" подтверждало бы дерево "Slavikai", а "integration"
    # внутри "integration-only" — имя дерева.
    # Закрывающий слэш — обычная запись каталога, а не другой предмет.
    pattern = rf"(?<![0-9A-Za-z._/~-]){re.escape(item)}/?(?![0-9A-Za-z._/~-])"
    return re.search(pattern, body, re.IGNORECASE) is not None


def _github_slug(url: str) -> str | None:
    """owner/repo из GitHub-URL; None для локального пути или иного хоста."""
    match = re.search(r"github\.com(?::\d+)?[:/]([^/]+)/([^/]+?)(?:\.git)?/?$", url.strip())
    if not match:
        return None
    return f"{match.group(1)}/{match.group(2)}"


def _order_slug(url: str) -> str | None:
    """owner/repo репозитория, в котором лежит распоряжение Owner.

    Распоряжение обязано быть в том репозитории, куда идёт запись: владелец
    проверяется по логину, поэтому распоряжение из другого репозитория того же
    Owner иначе подтверждало бы чужую запись. Поддерживаются API-URL
    (``/repos/<owner>/<repo>/...``) и HTML-ссылка на комментарий.
    """
    match = re.search(r"/repos/([^/\s?#]+)/([^/\s?#]+)", url)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    match = re.search(r"github\.com[/:]([^/\s?#]+)/([^/\s?#]+?)(?:\.git)?(?:[/#?]|$)", url)
    if not match:
        return None
    return f"{match.group(1)}/{match.group(2)}"


def _remote_urls(root: Path, remote: str) -> tuple[str, ...]:
    """Адресаты записи remote: push-URL первым, затем fetch-URL.

    Запись идёт по push-URL, а fetch-URL может указывать на локальный путь
    (``git remote set-url --add --push``). Сравнение только по fetch-URL
    пропускало бы живой адресат записи, поэтому учитываются оба.
    """
    urls: list[str] = []
    for args in (
        ("remote", "get-url", "--push", remote),
        ("remote", "get-url", remote),
    ):
        configured = _git_or_none(root, *args)
        if configured and configured not in urls:
            urls.append(configured)
    return tuple(urls) or (remote,)


def _write_slug(root: Path, remote: str) -> str:
    """owner/repo адресата записи: push-URL в приоритете, иначе fetch-URL, иначе origin."""
    for candidate in _remote_urls(root, remote):
        slug = _github_slug(candidate)
        if slug:
            return slug
    return repo_slug(root)


def _live_target(root: Path, ref: str, remote: str) -> bool:
    """Запись идёт в живую очередь: default-адрес или любой GitHub-репозиторий.

    Один признак живости для всех мест, где читается тестовый источник: иначе
    правило расходится между распоряжением Owner и фактами PR (DOT P1 по #247).
    """
    if ref == DEFAULT_REF and remote == DEFAULT_REMOTE:
        return True
    return any(_github_slug(item) for item in _remote_urls(root, remote))


def _tree_spellings(root: Path, path: Path) -> tuple[str, ...]:
    """Написания дерева, которыми Owner вправе его назвать в распоряжении.

    Абсолютный путь уникален всегда; ``~``-форма удобна в тексте распоряжения; имя
    каталога допускается только при единственном дереве с таким именем, иначе
    распоряжение обязано назвать полный путь (в этом репозитории уже есть два
    дерева с именем ``Slavikai``).
    """
    resolved = path.resolve()
    spellings = [str(resolved).rstrip("/")]
    try:
        home = Path.home()
        relative: Path | None = resolved.relative_to(home)
    except (RuntimeError, KeyError, ValueError):
        # Домашняя директория не определяется (минимальный контейнер/CI) —
        # ~-форма просто не предлагается, абсолютный путь остаётся.
        relative = None
    if relative is not None:
        spellings.append(f"~/{relative}".rstrip("/"))
    listed = [
        Path(line.removeprefix("worktree "))
        for line in (_git_or_none(root, "worktree", "list", "--porcelain") or "").splitlines()
        if line.startswith("worktree ")
    ]
    same_name = [item for item in listed if item.resolve().name == resolved.name]
    if len(same_name) == 1:
        spellings.append(resolved.name)
    return tuple(spellings)


def parse_scope(body: str) -> frozenset[str]:
    match = SCOPE_MARKER.search(body)
    if not match:
        return frozenset()
    return frozenset(part.strip() for part in match.group(1).split(",") if part.strip())


def close_plan(
    data: dict[str, Any],
    ticket_id: str,
    pr_info: PRInfo,
    merged_sha: str,
    author: str = "muse",
) -> tuple[dict[str, Any], list[Ticket]]:
    """Закрывает принятый объём после merge. Частичный срез тикет не закрывает."""
    _require_active(data, "close")
    errors: list[str] = []
    if author not in WRITERS:
        errors.append(f"by: ожидалось одно из {', '.join(WRITERS)}")
    if not SHA1.match(merged_sha):
        errors.append("merged_sha: ожидался полный 40-hex SHA")
    ticket = _ticket(data, ticket_id)
    if ticket.status != "in_review":
        errors.append(f"close: тикет в статусе {ticket.status!r}, ожидался in_review")
    if ticket.pr is not None and ticket.pr != pr_info.number:
        errors.append(f"close: PR #{pr_info.number} не совпадает с тикетом (PR #{ticket.pr})")
    if not pr_info.merged:
        errors.append(f"close: PR #{pr_info.number} не влит по данным GitHub")
    if pr_info.base_ref != "main":
        errors.append(f"close: PR #{pr_info.number} направлен в {pr_info.base_ref!r}, не в main")
    if merged_sha not in {pr_info.head_sha, pr_info.merge_commit_sha}:
        errors.append(
            f"close: SHA {merged_sha} не совпадает ни с head, ни с merge SHA PR #{pr_info.number}"
        )
    if ticket.scope:
        delivered = parse_scope(pr_info.body)
        missing = sorted(set(ticket.scope) - delivered)
        if missing:
            errors.append(
                f"close: PR #{pr_info.number} принял не весь объём {ticket_id}; "
                f"нет срезов: {', '.join(missing)}"
            )
    if errors:
        if any("не весь объём" in error for error in errors):
            raise PartialScope("; ".join(errors))
        raise QueueError("; ".join(errors))

    new_data = copy.deepcopy(data)
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    entries = _ticket_entries(data)
    new_entries: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("id") != ticket_id:
            new_entries.append(entry)
            continue
        updated = copy.deepcopy(entry)
        updated.update(
            {
                "status": "done",
                "pr": pr_info.number,
                "merged_sha": merged_sha,
                "evidence": f"PR #{pr_info.number} merged at {merged_sha}",
                "claim": None,
                "blocker": None,
                "updated_by": author,
                "updated_at": _now(),
            }
        )
        new_entries.append(updated)
    new_data["tickets"] = new_entries
    errors = validate(new_data)
    errors.extend(validate_transitions(data, new_data))
    if errors:
        raise QueueError("; ".join(errors))
    return new_data, _eligible_ready(new_data)


def repo_slug(root: Path) -> str:
    url = _git(root, "remote", "get-url", "origin")
    match = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", url)
    if not match:
        raise QueueError(f"не удалось определить owner/repo из {url!r}")
    return f"{match.group(1)}/{match.group(2)}"


def _gh_api(root: Path, endpoint: str) -> dict[str, Any]:
    result = _run(root, "gh", "api", endpoint, allow_failure=True)
    if result.returncode != 0:
        raise QueueError(f"gh api {endpoint}: {result.stderr.strip()}")
    raw: Any = json.loads(result.stdout)
    return _mapping(raw, endpoint)


def github_pr(
    root: Path, pr: int, *, ref: str = DEFAULT_REF, remote: str = DEFAULT_REMOTE
) -> PRInfo:
    """Читает факты PR из GitHub; fixture используется только в тестах."""
    fixture = os.environ.get("SLAVIK_QUEUE_PR_FIXTURE")
    if fixture and _live_target(root, ref, remote):
        raise QueueError(
            "факты PR читаются только из GitHub: тестовый источник "
            "(SLAVIK_QUEUE_PR_FIXTURE) недопустим для живой очереди"
        )
    if fixture:
        raw = json.loads(Path(fixture).read_text(encoding="utf-8"))
        payload = _mapping(raw, fixture)
    else:
        payload = _gh_api(root, f"repos/{repo_slug(root)}/pulls/{pr}")
    base = payload.get("base")
    base_ref = ""
    if isinstance(base, dict):
        base_ref = str(base.get("ref", ""))
    merge_sha = payload.get("merge_commit_sha")
    return PRInfo(
        number=pr,
        merged=payload.get("merged") is True,
        head_sha=str(payload.get("head_sha") or _nested(payload, "head", "sha")),
        merge_commit_sha=str(merge_sha) if merge_sha else None,
        base_ref=base_ref,
        body=str(payload.get("body") or ""),
    )


def _nested(payload: Mapping[str, Any], key: str, sub: str) -> str:
    value = payload.get(key)
    if isinstance(value, dict):
        return str(value.get(sub, ""))
    return ""


def _directive_lines(body: str, marker: str) -> str:
    """Строки распоряжения, несущие маркер: только они задают его предмет.

    Связывание по всему тексту принимало упоминание в прозе за предмет
    распоряжения: строка «не регистрируй W9» связывала W9. Предмет обязан быть
    назван в строке маркера — там, где Owner формулирует само распоряжение.
    """
    lines = [line for line in body.splitlines() if marker in line]
    return "\n".join(lines) if lines else body


def verify_owner_order(
    root: Path,
    url: str,
    action: str,
    *,
    mentions: tuple[str, ...] = (),
    any_mention: tuple[str, ...] = (),
    ref: str = DEFAULT_REF,
    remote: str = DEFAULT_REMOTE,
) -> dict[str, str]:
    """Проверяет распоряжение Owner по GitHub-источнику, а не по updated_by.

    ``mentions`` привязывает распоряжение к конкретному предмету (дереву и его
    назначению): текст распоряжения обязан называть их явно, иначе одно общее
    распоряжение открывало бы любую последующую регистрацию. ``any_mention`` —
    альтернативные написания одного предмета: Owner может указать абсолютный путь,
    ``~``-форму или уникальное имя каталога, но хотя бы одно написание обязано
    присутствовать.

    ``SLAVIK_QUEUE_ORDER_FIXTURE`` существует только для тестов: запись в живую
    очередь с тестового источника отклоняется, а поле ``source`` честно
    фиксирует, откуда прочитано распоряжение.
    """
    marker = OWNER_ORDER[action]
    fixture = os.environ.get("SLAVIK_QUEUE_ORDER_FIXTURE")
    if fixture:
        # Живая очередь определяется не строкой CLI и не наличием origin, а тем,
        # куда идёт запись: любой GitHub-адресат — это не тест. `--remote
        # upstream` с тем же URL и удалённый origin обходили сравнение имён.
        if _live_target(root, ref, remote):
            raise OwnerOrderError(
                "распоряжение Owner читается только из GitHub: тестовый источник "
                "(SLAVIK_QUEUE_ORDER_FIXTURE) недопустим для живой очереди"
            )
    if fixture:
        payload = _mapping(json.loads(Path(fixture).read_text(encoding="utf-8")), fixture)
        owner = str(payload.get("repo_owner", ""))
        source = "fixture"
    else:
        # Распоряжение проверяется в том репозитории, куда идёт запись, а не в
        # origin: при `--remote upstream` владелец из origin был бы другим.
        slug = _write_slug(root, remote)
        order_slug = _order_slug(url)
        if order_slug is None or order_slug.lower() != slug.lower():
            raise OwnerOrderError(
                f"распоряжение {action} должно быть в репозитории записи {slug}, "
                f"а не в {order_slug or url!r}"
            )
        owner = str(_gh_api(root, f"repos/{slug}").get("owner", {}).get("login", ""))
        payload = _gh_api(root, url)
        source = "github"
    author = str(payload.get("author") or _nested(payload, "user", "login"))
    body = str(payload.get("body") or "")
    if not owner or author != owner:
        raise OwnerOrderError(f"распоряжение {action} должен подтвердить Owner, а не {author!r}")
    if marker not in body:
        raise OwnerOrderError(f"в распоряжении {action} нет маркера {marker}")
    alternatives = [item for item in any_mention if item]
    directive = _directive_lines(body, marker)
    missing = [item for item in mentions if item and not _mentioned(directive, item)]
    if missing:
        raise OwnerOrderError(
            f"распоряжение {action} не называет {', '.join(repr(item) for item in missing)}; "
            "распоряжение должно указывать конкретный предмет в строке маркера, "
            "а не общее разрешение"
        )
    if alternatives and not any(_mentioned(directive, item) for item in alternatives):
        named = ", ".join(repr(item) for item in alternatives)
        raise OwnerOrderError(
            f"распоряжение {action} не называет ни одного из {named}; "
            "распоряжение должно указывать конкретное дерево"
        )
    return {
        "url": url,
        "author": author,
        "marker": marker,
        "verified_at": _now(),
        "source": source,
    }


def set_mode_plan(
    data: dict[str, Any],
    mode: str,
    order: dict[str, str],
    reason: str | None,
    author: str = "owner",
) -> dict[str, Any]:
    if mode not in ("active", "paused"):
        raise QueueError("mode: ожидалось active или paused")
    if author not in WRITERS:
        raise QueueError(f"by: ожидалось одно из {', '.join(WRITERS)}")
    new_data = copy.deepcopy(data)
    new_data["mode"] = mode
    new_data["mode_changed_at"] = _today()
    new_data["mode_order"] = order
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    if mode == "paused":
        if not reason or not reason.strip():
            raise QueueError("pause: нужна причина --reason")
        new_data["mode_reason"] = reason
        # Явная запись: setdefault пропускает resume_requires: null (rev 6),
        # а валидатор требует непустое значение при mode=paused.
        new_data["resume_requires"] = DEFAULT_RESUME_REQUIRES
    errors = validate(new_data)
    errors.extend(validate_transitions(data, new_data))
    if errors:
        raise QueueError("; ".join(errors))
    return new_data


def commit_queue(
    root: Path,
    data: dict[str, Any],
    parent: str,
    message: str,
    remote: str,
    ref: str,
) -> str:
    return cas_write(root, data, parent, message, remote, ref)


def _read_after_write(
    root: Path, remote: str, ref: str, ticket_id: str, worktree: str
) -> dict[str, Any]:
    fresh, commit = fetch_queue(root, remote, ref)
    ticket = _ticket(fresh, ticket_id)
    if ticket.status not in ACTIVE or ticket.claim is None:
        raise QueueConflict(
            f"после записи тикет {ticket_id} не зарезервирован (commit {commit}); "
            "перечитайте очередь"
        )
    if ticket.worktree != worktree:
        raise QueueConflict(
            f"после записи worktree {ticket.worktree!r} не совпадает с {worktree!r}"
        )
    return fresh


def _error_code(exc: QueueError) -> int:
    if isinstance(exc, QueueConflict):
        return 2
    if isinstance(exc, PartialScope):
        return 3
    if isinstance(exc, OwnerOrderError):
        return 4
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Единая очередь SlavikAI")
    parser.add_argument(
        "action",
        choices=(
            "show",
            "check",
            "claim",
            "review",
            "release",
            "close",
            "mode",
            "edit",
            "add",
            "worktrees",
            "init",
        ),
    )
    parser.add_argument("ticket", nargs="?")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--remote", default=DEFAULT_REMOTE)
    parser.add_argument("--ref", default=DEFAULT_REF)
    parser.add_argument("--expect-commit", help="commit очереди, прочитанный перед записью")
    parser.add_argument("--previous", help="git-ref базы для проверки ревизии и переходов")
    parser.add_argument("--since-previous", action="store_true", help="сравнить с родителем ветки")
    parser.add_argument("--worktree")
    parser.add_argument("--branch")
    parser.add_argument("--base-main")
    parser.add_argument("--by", default="muse")
    parser.add_argument("--status")
    parser.add_argument("--note", default="")
    parser.add_argument("--pr", type=int)
    parser.add_argument("--sha")
    parser.add_argument("--order", help="GitHub API URL распоряжения Owner")
    parser.add_argument("--reason", default="")
    parser.add_argument("--pause", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--set",
        dest="changes",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="поле edit (priority/note/blocker/refinement/depends_on/scope/status)",
    )
    parser.add_argument("--priority", type=int, help="priority для add")
    parser.add_argument("--title", help="title для add")
    parser.add_argument("--epic", help="существующий epic для add")
    parser.add_argument("--stream", help="существующий stream для add/worktrees")
    parser.add_argument("--path", type=Path, help="абсолютный путь дерева для worktrees")
    parser.add_argument("--name", help="имя дерева в worktrees")
    parser.add_argument("--purpose", default="integration", help="назначение дерева")
    parser.add_argument("--from", dest="source", type=Path, help="queue.yaml для init")
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    try:
        if args.action == "init":
            if args.source is None:
                raise QueueError("init: нужен --from <queue.yaml>")
            data = load_queue(args.source)
            errors = validate(data, root)
            if errors:
                raise QueueError("; ".join(errors))
            tree = _write_tree(
                root, {QUEUE_FILE: dump_queue(data), STATE_FILE: state_document(data)}, None
            )
            commit = _git(root, "commit-tree", tree, "-m", "queue: initialize")
            result = _run(
                root, "git", "push", args.remote, f"{commit}:{args.ref}", allow_failure=True
            )
            if result.returncode != 0:
                raise QueueError(f"init: push отклонён: {result.stderr.strip()}")
            print(f"очередь создана: {args.ref} @ {commit}")
            return 0

        data, commit = fetch_queue(root, args.remote, args.ref)
        if args.expect_commit and commit != args.expect_commit:
            raise QueueConflict(
                f"очередь уже изменена: прочитан {args.expect_commit}, сейчас {commit}; "
                "перечитайте состояние и повторите"
            )

        if args.action == "show":
            print(render(data, commit))
            return 0

        if args.action == "check":
            errors = validate(data, root)
            if args.since_previous or args.previous:
                previous_ref = args.previous or f"{commit}^"
                if _git_or_none(root, "rev-parse", "--verify", previous_ref) is None:
                    print("queue: предыдущего commit нет — проверка переходов пропущена")
                else:
                    previous, _ = queue_at(root, previous_ref)
                    errors.extend(validate_transitions(previous, data))
            if errors:
                raise QueueError("; ".join(errors))
            print(f"queue: OK ({commit})")
            return 0

        if args.action == "claim":
            if not args.ticket or not args.worktree or not args.branch:
                raise QueueError("claim: нужны TICKET, --worktree и --branch")
            base_main = args.base_main or _git(root, "rev-parse", "origin/main")
            new_data, _record = claim_plan(
                data,
                args.ticket,
                args.worktree,
                args.branch,
                base_main,
                args.by,
                root,
            )
            new_commit = commit_queue(
                root,
                new_data,
                commit,
                f"queue: claim {args.ticket} on {args.worktree}",
                args.remote,
                args.ref,
            )
            fresh = _read_after_write(root, args.remote, args.ref, args.ticket, args.worktree)
            ticket = _ticket(fresh, args.ticket)
            print(f"claim принят: {args.ticket} -> in_progress, worktree {args.worktree}")
            print(f"queue commit: {new_commit} (revision {fresh.get('revision')})")
            base_main = ticket.claim["base_main"] if ticket.claim else "—"
            print(f"branch: {ticket.branch}; base_main: {base_main}")
            print("состояние перечитано; можно начинать реализацию")
            return 0

        if args.action == "review":
            if not args.ticket or args.pr is None:
                raise QueueError("review: нужны TICKET и --pr")
            new_data = review_plan(data, args.ticket, args.pr, args.by)
            new_commit = commit_queue(
                root,
                new_data,
                commit,
                f"queue: {args.ticket} in review (PR #{args.pr})",
                args.remote,
                args.ref,
            )
            print(f"тикет в review: {args.ticket} PR #{args.pr} ({new_commit})")
            return 0

        if args.action == "release":
            if not args.ticket or not args.status:
                raise QueueError("release: нужны TICKET и --status")
            new_data = release_plan(data, args.ticket, args.status, args.note, args.by)
            new_commit = commit_queue(
                root,
                new_data,
                commit,
                f"queue: release {args.ticket} -> {args.status}",
                args.remote,
                args.ref,
            )
            print(f"claim освобождён: {args.ticket} -> {args.status} ({new_commit})")
            return 0

        if args.action == "close":
            if not args.ticket or args.pr is None or not args.sha:
                raise QueueError("close: нужны TICKET, --pr и --sha")
            info = github_pr(root, args.pr, ref=args.ref, remote=args.remote)
            new_data, next_ready = close_plan(data, args.ticket, info, args.sha, args.by)
            new_commit = commit_queue(
                root,
                new_data,
                commit,
                f"queue: close {args.ticket} after PR #{args.pr}",
                args.remote,
                args.ref,
            )
            print(f"тикет закрыт: {args.ticket} -> done ({new_commit})")
            print(f"PR #{args.pr} merged at {args.sha}; слот worktree освобождён")
            if next_ready:
                print("следующие READY: " + ", ".join(ticket.id for ticket in next_ready))
            else:
                print("следующих READY нет")
            return 0

        if args.action == "edit":
            if not args.ticket or not args.changes:
                raise QueueError("edit: нужны TICKET и хотя бы один --set FIELD=VALUE")
            changes: dict[str, str] = {}
            for item in args.changes:
                field, sep, raw = item.partition("=")
                field = field.strip()
                raw = raw.strip()
                if not sep or not field:
                    raise QueueError(f"edit: ожидалось FIELD=VALUE, получено {item!r}")
                if field in changes:
                    raise QueueError(f"edit: поле {field} задано дважды")
                changes[field] = raw
            new_data = edit_plan(data, args.ticket, changes, args.by, root)
            new_commit = commit_queue(
                root,
                new_data,
                commit,
                f"queue: edit {args.ticket} ({', '.join(sorted(changes))})",
                args.remote,
                args.ref,
            )
            fresh, _fresh_commit = fetch_queue(root, args.remote, args.ref)
            ticket = _ticket(fresh, args.ticket)
            print(
                f"тикет изменён: {args.ticket} -> {ticket.status} "
                f"({new_commit}, revision {fresh.get('revision')})"
            )
            return 0

        if args.action == "add":
            if (
                not args.ticket
                or not args.title
                or not args.epic
                or not args.stream
                or args.priority is None
                or not args.note
            ):
                raise QueueError("add: нужны ID, --title, --epic, --stream, --priority и --note")
            spec = {
                "id": args.ticket,
                "title": args.title,
                "epic": args.epic,
                "stream": args.stream,
                "priority": args.priority,
                "note": args.note,
            }
            new_data = add_plan(data, spec, args.by, root)
            new_commit = commit_queue(
                root,
                new_data,
                commit,
                f"queue: add {args.ticket}",
                args.remote,
                args.ref,
            )
            fresh, _fresh_commit = fetch_queue(root, args.remote, args.ref)
            ticket = _ticket(fresh, args.ticket)
            print(
                f"тикет добавлен: {ticket.id} ({ticket.status})"
                f" [{new_commit}, revision {fresh.get('revision')}]"
            )
            return 0

        if args.action == "worktrees":
            if not args.name or args.path is None:
                raise QueueError("worktrees: нужны --name и --path")
            if not args.order:
                raise QueueError(
                    "worktrees: нужен --order со ссылкой на распоряжение Owner "
                    "с маркером [QUEUE-WORKTREES]"
                )
            order = verify_owner_order(
                root,
                args.order,
                "worktrees",
                mentions=(args.name, args.purpose),
                # Owner может назвать дерево абсолютным путём, ~-формой или
                # именем каталога — но имя принимается только когда оно
                # однозначно идентифицирует одно физическое дерево.
                any_mention=_tree_spellings(root, args.path),
                ref=args.ref,
                remote=args.remote,
            )
            new_data = register_worktree_plan(
                data,
                args.name,
                args.path,
                order,
                args.purpose,
                args.stream,
                args.by,
                root,
            )
            new_commit = commit_queue(
                root,
                new_data,
                commit,
                f"queue: register worktree {args.name} ({args.purpose})",
                args.remote,
                args.ref,
            )
            print(
                f"worktree зарегистрировано: {args.name} -> {args.path} "
                f"({new_commit}, revision {new_data.get('revision')})"
            )
            return 0

        if args.action == "mode":
            if args.pause == args.resume:
                raise QueueError("mode: укажите ровно одно из --pause/--resume")
            if not args.order:
                raise QueueError("mode: нужен --order со ссылкой на распоряжение Owner")
            action = "pause" if args.pause else "resume"
            order = verify_owner_order(root, args.order, action, ref=args.ref, remote=args.remote)
            mode = "paused" if args.pause else "active"
            new_data = set_mode_plan(data, mode, order, args.reason)
            new_commit = commit_queue(
                root,
                new_data,
                commit,
                f"queue: {action} by owner order",
                args.remote,
                args.ref,
            )
            print(f"режим: {mode} ({new_commit}); распоряжение {order['url']}")
            return 0

        raise QueueError(f"неизвестное действие {args.action}")
    except QueueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return _error_code(exc)


if __name__ == "__main__":
    raise SystemExit(main())
