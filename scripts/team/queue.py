#!/usr/bin/env python3
"""Единая очередь SlavikAI: валидация operational state и проекция блока в STATE.md.

Механизм захвата тикета — не запись в файле, а атомарное создание git-ref
`refs/heads/claims/<TICKET>` на origin. Второй претендент получает non-fast-forward
и не начинает реализацию. Запись в очереди проверяется по возрастающей ревизии
(`revision`), а изменения полей — по роли из `updated_by`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
QUEUE_PATH = ROOT / "docs" / "team" / "queue.yaml"
STATE_PATH = ROOT / "STATE.md"
CLAIMS_DIR = Path("docs") / "team" / "claims"
BEGIN = "<!-- team-queue:begin -->"
END = "<!-- team-queue:end -->"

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
WRITERS = ("buffy", "muse", "dot", "td", "owner")
SHA1 = re.compile(r"^[0-9a-f]{40}$")

# Кто вправе менять какие поля тикета. `owner` — без ограничений.
ROLE_FIELDS: dict[str, frozenset[str]] = {
    "buffy": frozenset(
        {"priority", "depends_on", "refinement", "status", "blocker", "note", "updated_at"}
    ),
    "muse": frozenset(
        {
            "worktree",
            "branch",
            "pr",
            "merged_sha",
            "evidence",
            "claim",
            "claim_legacy",
            "status",
            "blocker",
            "note",
            "updated_at",
        }
    ),
    "dot": frozenset({"audit", "blocker", "note", "updated_at"}),
    "td": frozenset({"audit", "blocker", "note", "updated_at"}),
    "owner": frozenset({"*"}),
}

# Какие статусы вправе выставлять роль.
ROLE_STATUSES: dict[str, frozenset[str]] = {
    "buffy": frozenset({"ready", "needs_refinement", "paused", "blocked"}),
    "muse": frozenset({"ready", "in_progress", "in_review", "blocked", "needs_refinement", "done"}),
    "dot": frozenset(),
    "td": frozenset(),
    "owner": frozenset(STATUSES),
}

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
    """Ошибка схемы или расхождение проекции."""


@dataclass(frozen=True)
class Ticket:
    """Один тикет очереди в том виде, в котором он нужен проверке и проекции."""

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
    claim_legacy: bool
    blocker: dict[str, str] | None
    note: str | None
    evidence: str | None
    depends_on: tuple[str, ...]
    raw: dict[str, Any] = field(default_factory=dict, compare=False)


def claim_ref(ticket_id: str) -> str:
    """Полное имя git-ref, который атомарно захватывает тикет."""
    return f"refs/heads/claims/{ticket_id}"


def _mapping(value: object, where: str) -> dict[str, object]:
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


def load_queue(path: Path = QUEUE_PATH) -> dict[str, Any]:
    """Читает queue.yaml и проверяет, что верхний уровень — объект."""
    if not path.is_file():
        raise QueueError(f"нет файла очереди: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _mapping(raw, "queue.yaml")


def _tickets(data: dict[str, Any]) -> list[Ticket]:
    raw = data.get("tickets")
    if not isinstance(raw, list) or not raw:
        raise QueueError("tickets: ожидался непустой список")
    tickets: list[Ticket] = []
    for index, item in enumerate(raw):
        where = f"tickets[{index}]"
        entry = _mapping(item, where)
        depends_raw = entry.get("depends_on")
        if depends_raw is None:
            depends: tuple[str, ...] = ()
        elif isinstance(depends_raw, list):
            depends = tuple(_text(dep, f"{where}.depends_on") for dep in depends_raw)
        else:
            raise QueueError(f"{where}.depends_on: ожидался список")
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
        legacy = entry.get("claim_legacy")
        if legacy is not None and not isinstance(legacy, bool):
            raise QueueError(f"{where}.claim_legacy: ожидалось true/false")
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
                claim_legacy=bool(legacy),
                blocker=blocker,
                note=_optional_text(entry.get("note"), f"{where}.note"),
                evidence=_optional_text(entry.get("evidence"), f"{where}.evidence"),
                depends_on=depends,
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


def _evidence_names_release(evidence: str, pr: int, merged_sha: str) -> bool:
    lowered = evidence.lower()
    return merged_sha in lowered or f"#{pr}" in lowered


def _check_claim_shape(ticket: Ticket, revision: int) -> list[str]:
    """Проверяет записи claim без сети: ref, SHA, base_main и ревизию базы."""
    errors: list[str] = []
    claim = ticket.claim
    assert claim is not None
    expected_ref = claim_ref(ticket.id)
    if claim.get("ref") != expected_ref:
        errors.append(
            f"ticket {ticket.id}: claim.ref {claim.get('ref')!r}, ожидалось {expected_ref!r}"
        )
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


def validate(
    data: dict[str, Any],
    root: Path = ROOT,
    previous: dict[str, Any] | None = None,
) -> list[str]:
    """Возвращает список ошибок; пустой список означает корректную очередь."""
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

    worktrees = _approved_worktrees(data)
    for name, entry in worktrees.items():
        _text(entry.get("path"), f"worktrees.{name}.path")
        if not isinstance(entry.get("approved"), bool):
            errors.append(f"worktrees.{name}.approved: ожидалось true/false")

    try:
        tickets = _tickets(data)
    except QueueError as exc:
        return [*errors, str(exc)]

    known = {ticket.id for ticket in tickets}
    by_id = {ticket.id: ticket for ticket in tickets}
    seen: set[str] = set()
    busy: dict[str, str] = {}
    claimed_refs: dict[str, str] = {}
    for ticket in tickets:
        where = f"ticket {ticket.id}"
        if ticket.id in seen:
            errors.append(f"{where}: повторяющийся id")
        seen.add(ticket.id)
        if ticket.status not in STATUSES:
            errors.append(f"{where}: неизвестный status {ticket.status!r}")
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
            if ticket.claim is not None or ticket.claim_legacy:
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
                    errors.append(
                        f"{where}: evidence должно ссылаться на #{ticket.pr} или merge SHA"
                    )
            if ticket.claim is not None:
                errors.append(f"{where}: done требует освобождённый claim")
        if ticket.status in ACTIVE:
            if ticket.worktree is None or not ticket.branch:
                errors.append(f"{where}: {ticket.status} требует worktree и branch")
            if ticket.status == "in_review" and ticket.pr is None:
                errors.append(f"{where}: in_review требует номер PR")
            if ticket.claim is None and not ticket.claim_legacy:
                errors.append(
                    f"{where}: {ticket.status} требует claim (ref {claim_ref(ticket.id)})"
                )
            if ticket.claim is not None and ticket.claim_legacy:
                errors.append(f"{where}: claim и claim_legacy взаимоисключающие")
            if ticket.claim is not None:
                errors.extend(_check_claim_shape(ticket, revision))
                ref = str(ticket.claim.get("ref"))
                if ref in claimed_refs and claimed_refs[ref] != ticket.id:
                    errors.append(f"{where}: claim.ref {ref} уже занят тикетом {claimed_refs[ref]}")
                claimed_refs[ref] = ticket.id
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
    if previous is not None:
        errors.extend(validate_transitions(previous, data, root))
    return errors


def _changed_fields(before: dict[str, Any], after: dict[str, Any]) -> set[str]:
    keys = {key for key in set(before) | set(after) if key not in {"updated_at", "updated_by"}}
    return {key for key in keys if before.get(key) != after.get(key)}


def validate_transitions(
    previous: dict[str, Any],
    data: dict[str, Any],
    root: Path = ROOT,
) -> list[str]:
    """Проверяет ревизию, допустимость переходов и владение полями.

    `root` не используется и оставлен для единой сигнатуры; путь пакета проверяет
    `validate`.
    """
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

    writer = str(data.get("updated_by"))
    if previous.get("mode") != data.get("mode") and writer != "owner":
        errors.append("mode: менять режим проекта вправе только Owner")
    if previous.get("worktrees") != data.get("worktrees") and writer != "owner":
        errors.append("worktrees: менять закрытый список worktrees вправе только Owner")
    if previous.get("resume_requires") != data.get("resume_requires") and writer != "owner":
        errors.append("resume_requires: условие снятия паузы задаёт Owner")

    try:
        old_tickets = {ticket.id: ticket.raw for ticket in _tickets(previous)}
    except QueueError:
        old_tickets = {}
    try:
        new_tickets = {ticket.id: ticket for ticket in _tickets(data)}
    except QueueError:
        return errors

    removed = sorted(set(old_tickets) - set(new_tickets))
    for ticket_id in removed:
        errors.append(f"ticket {ticket_id}: тикеты не удаляются; переведите в done или paused")

    for ticket_id, ticket in new_tickets.items():
        before = old_tickets.get(ticket_id)
        if before is None:
            if ticket.raw.get("updated_by") not in ("buffy", "owner"):
                errors.append(
                    f"ticket {ticket_id}: новый тикет добавляет Buffy (updated_by="
                    f"{ticket.raw.get('updated_by')!r})"
                )
            continue
        changed = _changed_fields(before, ticket.raw)
        if not changed:
            continue
        owner = ticket.raw.get("updated_by")
        if owner not in WRITERS:
            errors.append(f"ticket {ticket_id}: изменение без корректного updated_by")
            continue
        if ticket.raw.get("updated_at") == before.get("updated_at"):
            errors.append(
                f"ticket {ticket_id}: изменение без нового updated_at (пишите ISO-время, а не дату)"
            )
        if not isinstance(ticket.raw.get("updated_at"), str):
            errors.append(f"ticket {ticket_id}: updated_at обязателен")
        allowed = ROLE_FIELDS[str(owner)]
        if "*" not in allowed:
            for name in sorted(changed):
                if name not in allowed:
                    errors.append(f"ticket {ticket_id}: поле {name} не принадлежит роли {owner}")
        old_status = str(before.get("status"))
        if ticket.status != old_status:
            if ticket.status not in ROLE_STATUSES[str(owner)]:
                errors.append(
                    f"ticket {ticket_id}: роль {owner} не вправе ставить status {ticket.status!r}"
                )
            if ticket.status not in ALLOWED_TRANSITIONS.get(old_status, frozenset()):
                errors.append(
                    f"ticket {ticket_id}: переход {old_status} -> {ticket.status} недопустим"
                )
            entering = ticket.status in ACTIVE and old_status not in ACTIVE
            if entering and ticket.claim is None:
                errors.append(
                    f"ticket {ticket_id}: старт без claim; сначала атомарный claim-ref "
                    f"{claim_ref(ticket_id)}, потом реализация"
                )
            if entering and ticket.claim_legacy:
                errors.append(
                    f"ticket {ticket_id}: claim_legacy нельзя выставлять — это только "
                    "миграционная запись для PR, открытых до включения протокола"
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
        claim = (
            ticket.claim.get("ref", "—")
            if ticket.claim
            else ("legacy" if ticket.claim_legacy else "—")
        )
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


def render(data: dict[str, Any], root: Path = ROOT) -> str:
    """Строит детерминированный текст проекции между маркерами."""
    tickets = sorted(_tickets(data), key=lambda item: (item.priority, item.id))
    mode = str(data.get("mode"))
    mode_label = "PAUSED" if mode == "paused" else "ACTIVE"
    lines = [f"**Режим:** {mode_label} · ревизия {data.get('revision')}"]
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
            # Блокер не прячется за note: причина и условие снятия видны всегда.
            if ticket.blocker is not None:
                lines.append(f"  - Блокер: {ticket.blocker['reason'].rstrip('.')}")
                if ticket.blocker.get("gate"):
                    lines.append(f"  - Гейт: {ticket.blocker['gate']}")
                lines.append(f"  - Снять: {ticket.blocker['unblock']}")
                lines.append(f"  - Решает: {ticket.blocker.get('owner', '—')}")

    warnings: list[str] = []
    if mode == "paused":
        warnings.append("новые implementation-старты запрещены до распоряжения Owner")
    if warnings:
        lines.extend(["", "### Предупреждения"])
        lines.extend(f"- {warning}" for warning in warnings)

    counts = {
        status: sum(1 for ticket in tickets if ticket.status == status) for status in STATUSES
    }
    summary = " · ".join(f"{status}: {count}" for status, count in counts.items() if count)
    lines.extend(["", f"Всего тикетов: {len(tickets)} · {summary}"])
    return "\n".join(lines)


def replace_block(state_text: str, block: str) -> str:
    """Подставляет блок между маркерами, сохраняя остальной текст STATE.md."""
    if BEGIN not in state_text or END not in state_text:
        raise QueueError(f"в STATE.md нет маркеров {BEGIN} / {END}")
    head, rest = state_text.split(BEGIN, 1)
    _old, tail = rest.split(END, 1)
    return f"{head}{BEGIN}\n{block}\n{END}{tail}"


def projection_errors(data: dict[str, Any], state_text: str) -> list[str]:
    """Сверяет маркерный блок STATE.md с queue.yaml."""
    expected = replace_block(state_text, render(data))
    if expected != state_text:
        return [
            "STATE.md расходится с queue.yaml; выполните "
            "python scripts/team/queue.py write (проверка queue-check внутри make check)"
        ]
    return []


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise QueueError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout.strip()


def _git_or_none(root: Path, *args: str) -> str | None:
    try:
        return _git(root, *args)
    except (QueueError, FileNotFoundError):
        return None


def verify_claims(
    data: dict[str, Any],
    root: Path = ROOT,
    remote: str = "origin",
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[str]:
    """Сверяет claim-записи с фактическими refs удалённого репозитория.

    Ловит случай, который не видно в одном снимке файла: ref отсутствует,
    указывает на чужой коммит или claim-файл в нём не совпадает с очередью.
    """
    run = runner or subprocess.run
    result = run(
        ["git", "ls-remote", "--heads", remote, "refs/heads/claims/*"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return [f"git ls-remote {remote}: {result.stderr.strip()}"]
    refs = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2:
            refs[parts[1]] = parts[0]
    errors: list[str] = []
    try:
        tickets = _tickets(data)
    except QueueError as exc:
        return [str(exc)]
    for ticket in tickets:
        if ticket.claim is None:
            continue
        ref = claim_ref(ticket.id)
        sha = refs.get(ref)
        if sha is None:
            errors.append(f"ticket {ticket.id}: claim-ref {ref} отсутствует на {remote}")
            continue
        path = f"{CLAIMS_DIR.as_posix()}/{ticket.id}.yaml"
        try:
            shown = run(
                ["git", "show", f"{sha}:{path}"],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            errors.append(f"ticket {ticket.id}: git недоступен для проверки {ref}")
            continue
        if shown.returncode != 0:
            errors.append(f"ticket {ticket.id}: в {ref} нет {path}")
            continue
        record = _mapping(yaml.safe_load(shown.stdout), path)
        if record.get("base_main") != ticket.claim.get("base_main"):
            errors.append(f"ticket {ticket.id}: claim-ref base_main не совпадает с очередью")
        if record.get("queue_revision") != ticket.claim.get("queue_revision"):
            errors.append(f"ticket {ticket.id}: claim-ref queue_revision не совпадает с очередью")
    return errors


TICKET_ORDER = (
    "id",
    "title",
    "epic",
    "stream",
    "status",
    "priority",
    "depends_on",
    "worktree",
    "branch",
    "pr",
    "merged_sha",
    "refinement",
    "evidence",
    "claim",
    "claim_legacy",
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


def dump_queue(data: dict[str, Any]) -> str:
    """Сериализует очередь в стабильном порядке полей."""
    payload = dict(data)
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


def _today() -> str:
    from datetime import date

    return date.today().isoformat()


def _now() -> str:
    from datetime import datetime

    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _ticket_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = data.get("tickets")
    if not isinstance(raw, list):
        raise QueueError("tickets: ожидался список")
    return [_mapping(item, "ticket") for item in raw]


def claim_plan(
    data: dict[str, Any],
    ticket_id: str,
    worktree: str,
    branch: str,
    base_main: str,
    author: str = "muse",
    now: str | None = None,
    root: Path = ROOT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Строит новую очередь и claim-запись. Ничего не пишет на диск.

    Вызывать до первой строки реализации: ref публикуется отдельным push и
    именно он решает гонку двух претендентов.
    """
    errors: list[str] = []
    if not SHA1.match(base_main):
        errors.append("base_main: ожидался полный 40-hex SHA origin/main")
    if data.get("mode") != "active":
        errors.append("mode: claim запрещён, режим не active")
    entries = _ticket_entries(data)
    target = next((entry for entry in entries if entry.get("id") == ticket_id), None)
    if target is None:
        raise QueueError(f"нет тикета {ticket_id}")
    ticket = next(item for item in _tickets(data) if item.id == ticket_id)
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
    else:
        busy = [
            item.id
            for item in _tickets(data)
            if item.worktree == worktree and item.status in ACTIVE
        ]
        if busy:
            errors.append(f"worktree {worktree}: уже занят тикетом {busy[0]}")
    unmet = [
        dep
        for dep in ticket.depends_on
        if dep not in {item.id for item in _tickets(data)}
        or next(item for item in _tickets(data) if item.id == dep).status != "done"
    ]
    if unmet:
        errors.append(f"ticket {ticket_id}: незакрытые зависимости {', '.join(unmet)}")
    if errors:
        raise QueueError("; ".join(errors))

    revision = int(data.get("revision", 0))
    record = {
        "ticket": ticket_id,
        "ref": claim_ref(ticket_id),
        "base_main": base_main,
        "queue_revision": revision,
        "worktree": worktree,
        "branch": branch,
        "by": author,
        "at": now or _now(),
    }
    new_data = dict(data)
    new_data["revision"] = revision + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    new_tickets: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("id") != ticket_id:
            new_tickets.append(entry)
            continue
        updated = dict(entry)
        updated.update(
            {
                "status": "in_progress",
                "worktree": worktree,
                "branch": branch,
                "pr": None,
                "merged_sha": None,
                "evidence": None,
                "claim": record,
                "claim_legacy": False,
                "updated_by": author,
                "updated_at": _now(),
            }
        )
        new_tickets.append(updated)
    new_data["tickets"] = new_tickets
    return new_data, record


def release_plan(
    data: dict[str, Any],
    ticket_id: str,
    status: str,
    note: str,
    author: str = "muse",
) -> dict[str, Any]:
    """Освобождает claim: тикет возвращается в ready/paused с причиной."""
    if status not in ("ready", "paused", "needs_refinement"):
        raise QueueError("release: status должен быть ready, paused или needs_refinement")
    if not note.strip():
        raise QueueError("release: нужна причина в note")
    entries = _ticket_entries(data)
    if not any(entry.get("id") == ticket_id for entry in entries):
        raise QueueError(f"нет тикета {ticket_id}")
    new_data = dict(data)
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    new_tickets = []
    for entry in entries:
        if entry.get("id") != ticket_id:
            new_tickets.append(entry)
            continue
        updated = dict(entry)
        updated.update(
            {
                "status": status,
                "claim": None,
                "claim_legacy": False,
                "worktree": None,
                "branch": None,
                "pr": None,
                "note": note,
                "updated_by": author,
                "updated_at": _now(),
            }
        )
        new_tickets.append(updated)
    new_data["tickets"] = new_tickets
    return new_data


def close_plan(
    data: dict[str, Any],
    ticket_id: str,
    pr: int,
    merged_sha: str,
    evidence: str,
    author: str = "muse",
) -> dict[str, Any]:
    """Закрывает тикет после merge: done + merge SHA + evidence, claim освобождён."""
    errors: list[str] = []
    if pr < 1:
        errors.append("pr: ожидался номер PR")
    if not SHA1.match(merged_sha):
        errors.append("merged_sha: ожидался полный 40-hex SHA merge-коммита")
    if not evidence.strip():
        errors.append("evidence: обязательна ссылка на CI/review/тесты")
    elif merged_sha and pr and not _evidence_names_release(evidence, pr, merged_sha):
        errors.append("evidence: должна ссылаться на номер PR или merge SHA")
    entries = _ticket_entries(data)
    target = next((entry for entry in entries if entry.get("id") == ticket_id), None)
    if target is None:
        raise QueueError(f"нет тикета {ticket_id}")
    if target.get("status") != "in_review":
        errors.append(f"close: тикет в статусе {target.get('status')!r}, ожидался in_review")
    if target.get("claim_legacy") and target.get("claim") is None:
        pass  # миграционный PR без claim-ref: закрытие допустимо
    if errors:
        raise QueueError("; ".join(errors))
    new_data = dict(data)
    new_data["revision"] = int(data.get("revision", 0)) + 1
    new_data["updated_at"] = _today()
    new_data["updated_by"] = author
    new_tickets = []
    for entry in entries:
        if entry.get("id") != ticket_id:
            new_tickets.append(entry)
            continue
        updated = dict(entry)
        updated.update(
            {
                "status": "done",
                "pr": pr,
                "merged_sha": merged_sha,
                "evidence": evidence,
                "claim": None,
                "claim_legacy": False,
                "blocker": None,
                "updated_by": author,
                "updated_at": _now(),
            }
        )
        new_tickets.append(updated)
    new_data["tickets"] = new_tickets
    return new_data


def write_state(data: dict[str, Any], state_path: Path = STATE_PATH) -> bool:
    """Перегенерирует блок STATE.md; возвращает True, если файл изменился."""
    current = state_path.read_text(encoding="utf-8")
    expected = replace_block(current, render(data))
    if expected == current:
        return False
    state_path.write_text(expected, encoding="utf-8")
    return True


def _previous_from_ref(root: Path, ref: str) -> dict[str, Any] | None:
    shown = _git_or_none(root, "show", f"{ref}:docs/team/queue.yaml")
    if shown is None:
        return None
    raw: Any = yaml.safe_load(shown)
    return _mapping(raw, f"{ref}:docs/team/queue.yaml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Единая очередь SlavikAI")
    parser.add_argument("action", choices=("check", "write", "show", "claim", "release", "close"))
    parser.add_argument("ticket", nargs="?", help="ID тикета для claim/release/close")
    parser.add_argument("--previous", help="git-ref базы для проверки ревизии и переходов")
    parser.add_argument("--remote", help="проверить claim-ref на удалённом репозитории")
    parser.add_argument("--worktree")
    parser.add_argument("--branch")
    parser.add_argument("--base-main")
    parser.add_argument("--status")
    parser.add_argument("--note", default="")
    parser.add_argument("--pr", type=int)
    parser.add_argument("--sha")
    parser.add_argument("--evidence", default="")
    args = parser.parse_args(argv)

    try:
        data = load_queue()
        if args.action in ("claim", "release", "close"):
            if not args.ticket:
                raise QueueError(f"{args.action}: нужен ID тикета")
            if args.action == "claim":
                if not args.worktree or not args.branch:
                    raise QueueError("claim: нужны --worktree и --branch")
                base_main = args.base_main or _git(ROOT, "rev-parse", "origin/main")
                new_data, record = claim_plan(
                    data, args.ticket, args.worktree, args.branch, base_main
                )
                claim_path = ROOT / CLAIMS_DIR / f"{args.ticket}.yaml"
                claim_path.parent.mkdir(parents=True, exist_ok=True)
                claim_path.write_text(
                    yaml.safe_dump(record, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                QUEUE_PATH.write_text(dump_queue(new_data), encoding="utf-8")
                write_state(new_data)
                print(f"claim записан: {claim_path.relative_to(ROOT)}")
                print("Опубликуйте его ДО реализации:")
                print(f"  git add {claim_path.relative_to(ROOT)} docs/team/queue.yaml STATE.md")
                print(f'  git commit -m "claim {args.ticket}"')
                print(f"  git push origin HEAD:refs/heads/claims/{args.ticket}")
                print(
                    "  push отклонён (non-fast-forward) — claim проигран: не начинайте работу, "
                    "перечитайте очередь"
                )
                return 0
            if args.action == "release":
                if not args.status:
                    raise QueueError("release: нужен --status")
                new_data = release_plan(data, args.ticket, args.status, args.note)
                QUEUE_PATH.write_text(dump_queue(new_data), encoding="utf-8")
                write_state(new_data)
                print(f"claim освобождён: {args.ticket} -> {args.status}")
                print(f"  git push origin :refs/heads/claims/{args.ticket}")
                return 0
            if args.pr is None or not args.sha:
                raise QueueError("close: нужны --pr и --sha")
            new_data = close_plan(data, args.ticket, args.pr, args.sha, args.evidence)
            QUEUE_PATH.write_text(dump_queue(new_data), encoding="utf-8")
            write_state(new_data)
            print(f"тикет закрыт: {args.ticket} done ({args.sha})")
            print(f"  git push origin :refs/heads/claims/{args.ticket}")
            return 0

        errors = validate(data)
        if args.previous:
            previous = _previous_from_ref(ROOT, args.previous)
            if previous is None:
                print(
                    f"queue-check: база {args.previous} не содержит docs/team/queue.yaml — "
                    "проверка ревизии и переходов пропущена (первое введение очереди)"
                )
            else:
                errors.extend(validate_transitions(previous, data))
        if args.remote:
            errors.extend(verify_claims(data, ROOT, args.remote))
        if errors:
            for error in errors:
                print(f"ERROR: {error}", file=sys.stderr)
            return 1
        if args.action == "show":
            print(render(data))
            return 0
        if args.action == "write":
            changed = write_state(data)
            print("STATE.md обновлён" if changed else "STATE.md уже актуален")
            return 0
        state_errors = projection_errors(data, STATE_PATH.read_text(encoding="utf-8"))
        if state_errors:
            for error in state_errors:
                print(f"ERROR: {error}", file=sys.stderr)
            return 1
        print("queue.yaml и STATE.md согласованы")
    except QueueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
