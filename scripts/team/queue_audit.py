#!/usr/bin/env python3
"""Проверяемая сверка промптов, Goals и расписаний с моделью очереди.

Модель: очередь живёт только на ветке ``governance/queue``, claim/close идут
CAS-записью поверх прочитанного commit, close PR не создаётся, под паузой
запись отклоняется, а чтение и сверка остаются возможными.

Запуск::

    python scripts/team/queue_audit.py

Скрипт ничего не меняет. Код возврата 1 — только если расходятся формулировки
о механизме (их можно исправить в рамках модели). Конфликт роли Buffy с
read-only мандатом печатается как OPEN: он требует решения Owner/TD.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: str
    required: bool


ARTIFACTS: dict[str, tuple[Rule, ...]] = {
    "docs/team/prompts/buffy.md": (
        Rule("ветка очереди", r"governance/queue", True),
        Rule("CAS-запись", r"CAS", True),
        Rule("нет close PR", r"close PR", False),
        Rule("нет claim-ref", r"claim-ref", False),
        Rule("нет revision +1", r"revision\s*\+1", False),
    ),
    "docs/team/goals.md": (
        Rule("CAS-claim", r"CAS-claim", True),
        Rule("закрытие по факту GitHub", r"по факту GitHub", True),
        Rule("нет close PR", r"close PR", False),
        Rule("нет claim-ref", r"claim-ref", False),
    ),
    "docs/team/schedules.md": (
        Rule("ветка очереди", r"governance/queue", True),
        Rule("CAS-запись", r"CAS-", True),
        Rule("пауза описана", r"пауз", True),
        Rule("нет revision +1", r"revision\s*\+1", False),
        Rule("нет close PR", r"close PR", False),
    ),
}

ROLE_MARKERS = ("Project Manager / Business Analyst", "Вести `docs/team/queue.yaml`")


def line_of(text: str, pattern: str) -> int | None:
    match = re.search(pattern, text)
    if match is None:
        return None
    return text[: match.start()].count("\n") + 1


def audit_artifact(relative: str, rules: tuple[Rule, ...]) -> list[str]:
    path = ROOT / relative
    if not path.is_file():
        return [f"MISSING {relative}"]
    text = path.read_text(encoding="utf-8")
    failures: list[str] = []
    for rule in rules:
        found = re.search(rule.pattern, text) is not None
        line = line_of(text, rule.pattern)
        if rule.required and not found:
            failures.append(f"FAIL {relative}:{line or '?'} {rule.name} отсутствует")
        if not rule.required and found:
            failures.append(f"FAIL {relative}:{line} {rule.name}: устаревшая формулировка")
    return failures


def role_question() -> list[str]:
    path = ROOT / "docs/team/prompts/buffy.md"
    text = path.read_text(encoding="utf-8")
    if all(marker in text for marker in ROLE_MARKERS):
        return [
            "OPEN docs/team/prompts/buffy.md: роль PM/BA с записью очереди конфликтует "
            "с read-only мандатом; предложение правки — docs/team/pause-audit.md"
        ]
    return []


def main() -> int:
    failures: list[str] = []
    for relative, rules in ARTIFACTS.items():
        artifact_failures = audit_artifact(relative, rules)
        verdict = "PASS" if not artifact_failures else "MISMATCH"
        print(f"AUDIT {relative}: {verdict}")
        failures.extend(artifact_failures)
    for message in role_question():
        print(message)
    for message in failures:
        print(message)
    if failures:
        print(f"AUDIT FAILED: {len(failures)} расхождений")
        return 1
    print("AUDIT OK: механизм очереди согласован; вопрос роли — за Owner/TD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
