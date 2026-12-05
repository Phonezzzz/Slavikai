#!/usr/bin/env python3
"""Единая очередь SlavikAI: валидация queue.yaml и проекция блока в STATE.md."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
QUEUE_PATH = ROOT / "docs" / "team" / "queue.yaml"
STATE_PATH = ROOT / "STATE.md"
BEGIN = "<!-- team-queue:begin -->"
END = "<!-- team-queue:end -->"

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
    pr: int | None
    blocker: dict[str, str] | None
    note: str | None
    evidence: str | None
    depends_on: tuple[str, ...]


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


def load_queue(path: Path = QUEUE_PATH) -> dict[str, object]:
    """Читает queue.yaml и проверяет, что верхний уровень — объект."""
    if not path.is_file():
        raise QueueError(f"нет файла очереди: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _mapping(raw, "queue.yaml")


def _tickets(data: dict[str, object]) -> list[Ticket]:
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
        tickets.append(
            Ticket(
                id=_text(entry.get("id"), f"{where}.id"),
                title=_text(entry.get("title"), f"{where}.title"),
                status=_text(entry.get("status"), f"{where}.status"),
                priority=_optional_int(entry.get("priority"), f"{where}.priority") or 0,
                worktree=_optional_text(entry.get("worktree"), f"{where}.worktree"),
                pr=_optional_int(entry.get("pr"), f"{where}.pr"),
                blocker=blocker,
                note=_optional_text(entry.get("note"), f"{where}.note"),
                evidence=_optional_text(entry.get("evidence"), f"{where}.evidence"),
                depends_on=depends,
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


def validate(data: dict[str, object], root: Path = ROOT) -> list[str]:
    """Возвращает список ошибок; пустой список означает корректную очередь."""
    errors: list[str] = []
    if data.get("version") != 1:
        errors.append("version: поддерживается только 1")
    mode = data.get("mode")
    if mode not in ("active", "paused"):
        errors.append("mode: ожидалось active или paused")
    if mode == "paused":
        for field in ("mode_reason", "resume_requires"):
            if not isinstance(data.get(field), str) or not str(data.get(field)).strip():
                errors.append(f"{field}: обязателен при mode=paused")
    if data.get("updated_by") not in WRITERS:
        errors.append(f"updated_by: ожидалось одно из {', '.join(WRITERS)}")

    worktrees_raw = data.get("worktrees")
    worktrees = _mapping(worktrees_raw, "worktrees") if worktrees_raw is not None else {}
    for name in worktrees:
        entry = _mapping(worktrees[name], f"worktrees.{name}")
        _text(entry.get("path"), f"worktrees.{name}.path")
        if not isinstance(entry.get("approved"), bool):
            errors.append(f"worktrees.{name}.approved: ожидалось true/false")

    try:
        tickets = _tickets(data)
    except QueueError as exc:
        return [*errors, str(exc)]

    seen: set[str] = set()
    busy: dict[str, str] = {}
    for ticket in tickets:
        where = f"ticket {ticket.id}"
        if ticket.id in seen:
            errors.append(f"{where}: повторяющийся id")
        seen.add(ticket.id)
        if ticket.status not in STATUSES:
            errors.append(f"{where}: неизвестный status {ticket.status!r}")
        if ticket.worktree is not None and ticket.worktree not in worktrees:
            errors.append(f"{where}: worktree {ticket.worktree!r} отсутствует в worktrees")
        if ticket.status == "blocked":
            if ticket.blocker is None:
                errors.append(f"{where}: blocked требует blocker")
            elif not ticket.blocker.get("reason") or not ticket.blocker.get("unblock"):
                errors.append(f"{where}: blocker требует reason и unblock")
        if ticket.status == "done" and (ticket.pr is None or not ticket.evidence):
            errors.append(f"{where}: done требует pr и evidence")
        if ticket.status in ACTIVE:
            if ticket.worktree is None or (ticket.pr is None and not ticket.note):
                errors.append(f"{where}: {ticket.status} требует worktree и pr (или note)")
            if ticket.worktree is not None:
                if ticket.worktree in busy:
                    errors.append(
                        f"{where}: worktree {ticket.worktree} уже занят "
                        f"тикетом {busy[ticket.worktree]}"
                    )
                busy[ticket.worktree] = ticket.id
        for dep in ticket.depends_on:
            if dep not in {other.id for other in tickets}:
                errors.append(f"{where}: неизвестная зависимость {dep}")

    # refinement проверяется по сырым данным: путь должен существовать
    raw_tickets = data.get("tickets")
    if isinstance(raw_tickets, list):
        for item in raw_tickets:
            entry = _mapping(item, "ticket")
            if entry.get("status") != "ready":
                continue
            refinement = entry.get("refinement")
            if not isinstance(refinement, str) or not refinement.strip():
                errors.append(f"ticket {entry.get('id')}: ready требует refinement")
                continue
            if not (root / refinement).is_file():
                errors.append(f"ticket {entry.get('id')}: нет файла пакета {refinement}")

    errors.extend(_check_cycles(tickets))
    return errors


def _active_table(tickets: list[Ticket]) -> list[str]:
    rows = [
        "| Тикет | Статус | PR | Worktree | Что мешает |",
        "|---|---|---|---|---|",
    ]
    for ticket in tickets:
        pr = f"#{ticket.pr}" if ticket.pr is not None else "—"
        worktree = ticket.worktree or "—"
        blocker = ticket.blocker["reason"] if ticket.blocker else "—"
        rows.append(f"| {ticket.id} | {ticket.status} | {pr} | {worktree} | {blocker} |")
    return rows


def render(data: dict[str, object], root: Path = ROOT) -> str:
    """Строит детерминированный текст проекции между маркерами."""
    tickets = sorted(_tickets(data), key=lambda item: (item.priority, item.id))
    mode = str(data.get("mode"))
    mode_label = "PAUSED" if mode == "paused" else "ACTIVE"
    lines = [f"**Режим:** {mode_label}"]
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
        for ticket in blocked:
            assert ticket.blocker is not None
            lines.append(
                f"- **{ticket.id}** — {ticket.blocker['reason'].rstrip('.')}. "
                f"Снять: {ticket.blocker['unblock']}. Решает: {ticket.blocker.get('owner', '—')}."
            )
    else:
        lines.append("Блокеров нет.")

    if waiting:
        lines.extend(["", f"### Ожидают пакета или решения ({len(waiting)})"])
        for ticket in waiting:
            reason = ticket.note
            if not reason and ticket.blocker:
                reason = ticket.blocker["reason"]
            lines.append(f"- **{ticket.id}** — {reason or 'пакет не готов'}")

    warnings: list[str] = []
    worktrees_raw = data.get("worktrees")
    if worktrees_raw is not None:
        for name, raw in _mapping(worktrees_raw, "worktrees").items():
            entry = _mapping(raw, f"worktrees.{name}")
            if entry.get("approved") is not True:
                warnings.append(
                    f"worktree `{name}` отсутствует в закрытом списке AGENTS.md — "
                    "требуется решение Owner"
                )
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Единая очередь SlavikAI")
    parser.add_argument("action", choices=("check", "write", "show"))
    args = parser.parse_args(argv)

    try:
        data = load_queue()
        errors = validate(data)
        if errors:
            for error in errors:
                print(f"ERROR: {error}", file=sys.stderr)
            return 1
        block = render(data)
        if args.action == "show":
            print(block)
            return 0
        current = STATE_PATH.read_text(encoding="utf-8")
        expected = replace_block(current, block)
        if args.action == "write":
            if expected != current:
                STATE_PATH.write_text(expected, encoding="utf-8")
                print("STATE.md обновлён")
            else:
                print("STATE.md уже актуален")
            return 0
        if expected != current:
            print(
                "ERROR: STATE.md расходится с queue.yaml; выполните queue.py write", file=sys.stderr
            )
            return 1
        print("queue.yaml и STATE.md согласованы")
    except QueueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
