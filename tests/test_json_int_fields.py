"""JSON-body integer/numeric fields as a class (E08 sixteenth slice).

``bool`` is a subclass of ``int`` in Python, so a JSON ``true`` passed
every ``isinstance(value, int)`` check as the integer 1: terminal
rows/cols, memory triage limit/counts, the edited-plan revision CAS
(True == revision 1), plan-edit insert index and chat sampling numbers
all silently accepted a boolean where the contract says a number.
"""

from __future__ import annotations

import ast
from pathlib import Path

from server.http.common.chat_request import _parse_chat_request
from server.http.common.json_numbers import is_json_int, is_json_number
from server.http.common.plan_edit import plan_apply_edit_operation
from server.http.handlers.memory import _parse_triage_plan
from server.http.handlers.terminal import _normalize_dimension

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_is_json_int_excludes_bool() -> None:
    assert is_json_int(1)
    assert is_json_int(0)
    assert is_json_int(-5)
    assert not is_json_int(True)
    assert not is_json_int(False)
    assert not is_json_int(1.0)
    assert not is_json_int("1")
    assert not is_json_int(None)


def test_is_json_number_excludes_bool() -> None:
    assert is_json_number(1)
    assert is_json_number(0.5)
    assert not is_json_number(True)
    assert not is_json_number(False)
    assert not is_json_number("0.5")
    assert not is_json_number(None)


def test_terminal_dimension_bool_falls_back_to_default() -> None:
    assert _normalize_dimension(True, default=24) == 24
    assert _normalize_dimension(False, default=80) == 80
    assert _normalize_dimension(30, default=24) == 30


def test_triage_counts_bool_dropped() -> None:
    plan = _parse_triage_plan(
        {"plan_id": "p1", "suggestions": [], "counts": {"inbox": True, "work": 3}}
    )
    assert plan.counts == {"work": 3}


def test_chat_sampling_bool_refused() -> None:
    parsed, error = _parse_chat_request(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": True,
        }
    )
    assert parsed is None
    assert "temperature" in error


def test_plan_edit_insert_bool_index_appends() -> None:
    plan: dict = {"steps": [{"step_id": "a"}, {"step_id": "b"}]}
    result = plan_apply_edit_operation(
        plan=plan,
        operation={"op": "insert_step", "index": True, "step": {"title": "new"}},
        normalize_plan_step_insert_fn=lambda raw: {"step_id": "new"},
        normalize_plan_step_changes_fn=lambda raw: {},
        utc_now_iso=lambda: "2026-12-19T00:00:00Z",
        increment_plan_revision_fn=lambda p: 2,
        validate_plan_document_fn=lambda p: None,
        plan_hash_payload_fn=lambda p: "hash",
    )
    assert [s["step_id"] for s in result["steps"]] == ["a", "b", "new"]


def test_no_bare_isinstance_int_in_server_http() -> None:
    """Guard: numeric JSON fields go through json_numbers helpers.

    ``isinstance(x, int)`` / ``isinstance(x, (int, float))`` anywhere
    under server/http/ lets bool through as 1/0.  The one legitimate
    pattern -- an explicit bool check first (chat_payload value
    passthrough) -- lives outside this scan's type tuples only if it
    checks bool in the same expression; keep the class closed by
    forbidding the bare form entirely and routing through the helper.
    """
    offenders: list[str] = []
    scanned = 0
    for path in sorted((REPO_ROOT / "server" / "http").rglob("*.py")):
        scanned += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not (isinstance(node.func, ast.Name) and node.func.id == "isinstance"):
                continue
            if len(node.args) != 2:
                continue
            type_arg = node.args[1]
            names: list[str] = []
            if isinstance(type_arg, ast.Name):
                names = [type_arg.id]
            elif isinstance(type_arg, ast.Tuple):
                names = [e.id for e in type_arg.elts if isinstance(e, ast.Name)]
            if "int" in names or "float" in names:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert scanned > 0, "empty scan"
    assert offenders == [], f"bare isinstance numeric checks: {offenders}"
