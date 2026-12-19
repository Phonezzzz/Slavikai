"""Numeric JSON field checks: a bool is not a number (E08).

``bool`` subclasses ``int``, so ``isinstance(True, int)`` is true and a
JSON ``true`` used to pass every integer-field check as 1 (terminal
rows/cols, triage limit, the edited-plan revision CAS, plan-edit
index, chat sampling numbers).  Every numeric field read from a JSON
body -- or from persisted JSON state -- goes through these two
checks instead of a bare ``isinstance``; an AST guard
(tests/test_json_int_fields.py) forbids the bare form under
server/http/.
"""

from __future__ import annotations

from typing import TypeGuard


def is_json_int(value: object) -> TypeGuard[int]:
    """True only for a real JSON integer, never for ``true``/``false``."""
    return type(value) is int


def is_json_number(value: object) -> TypeGuard[int | float]:
    """True only for a real JSON number, never for ``true``/``false``."""
    return type(value) in (int, float)
