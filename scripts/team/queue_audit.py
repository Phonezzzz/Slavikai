#!/usr/bin/env python3
"""Проверяемая сверка промптов, Goals и расписаний с моделью очереди.

Модель: очередь живёт только на ветке ``governance/queue``, claim/close идут
CAS-записью поверх прочитанного commit, close PR не создаётся, под паузой
запись отклоняется, а чтение и сверка остаются возможными.

Запуск::

    python scripts/team/queue_audit.py

Скрипт ничего не меняет. Код возврата 1 — если расходятся формулировки о механизме
или в `docs/team/pause-audit.md` нет записи о решении Owner по роли Buffy.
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

ROLE_DECISION = "docs/team/pause-audit.md"
ROLE_MARKERS = ("2026-12-06", "PM/BA", "Owner")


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


def role_decision() -> list[str]:
    """Роль Buffy подтверждена Owner; проверяется запись решения, а не догадка."""
    path = ROOT / ROLE_DECISION
    if not path.is_file():
        return [f"MISSING {ROLE_DECISION}: решение Owner о роли Buffy не записано"]
    text = path.read_text(encoding="utf-8")
    missing = [marker for marker in ROLE_MARKERS if marker not in text]
    if missing:
        return [f"MISSING {ROLE_DECISION}: нет подтверждения роли Buffy ({', '.join(missing)})"]
    return []


def main() -> int:
    failures: list[str] = []
    for relative, rules in ARTIFACTS.items():
        artifact_failures = audit_artifact(relative, rules)
        verdict = "PASS" if not artifact_failures else "MISMATCH"
        print(f"AUDIT {relative}: {verdict}")
        failures.extend(artifact_failures)
    role_failures = role_decision()
    print("AUDIT docs/team/pause-audit.md: " + ("PASS" if not role_failures else "MISMATCH"))
    failures.extend(role_failures)
    for message in failures:
        print(message)
    if failures:
        print(f"AUDIT FAILED: {len(failures)} расхождений")
        return 1
    print("AUDIT OK: механизм очереди согласован; роль Buffy подтверждена Owner")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
