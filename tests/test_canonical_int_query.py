"""Canonical bounded integer query parameters as a class (E08).

``int()`` accepts ``1_0``, ``+5``, surrounding whitespace and
non-ASCII digits, a duplicated parameter silently resolved to its
first value, and an effects cursor above int64 reached SQLite as an
``OverflowError`` (500).  Every integer query parameter now has one
canonical spelling, one occurrence and explicit bounds.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from multidict import MultiDict

from core.bridge_effect_store import BridgeEffectStore
from server.http.common.query_params import parse_int_query_param
from server.http.common.request_identity import RequestIdentity
from server.http.handlers import effects

_NON_CANONICAL = [
    "1_0",
    "+5",
    " 5",
    "5 ",
    "٥",  # Arabic-Indic digit five
    "５",  # fullwidth digit five
    "007",
    "-0",
    "5.0",
    "0x10",
    "",
    "not-a-number",
]


def _parse(query: MultiDict[str], **overrides: object) -> int | None:
    kwargs: dict[str, object] = {"default": 50, "minimum": 1, "maximum": 200}
    kwargs.update(overrides)
    return parse_int_query_param(query, "limit", **kwargs)  # type: ignore[arg-type]


def test_absent_yields_default_and_canonical_values_parse() -> None:
    assert _parse(MultiDict()) == 50
    assert _parse(MultiDict([("limit", "1")])) == 1
    assert _parse(MultiDict([("limit", "200")])) == 200
    assert _parse(MultiDict(), default=None, minimum=0) is None
    assert _parse(MultiDict([("limit", "0")]), minimum=0) == 0


@pytest.mark.parametrize("raw", _NON_CANONICAL)
def test_non_canonical_spellings_are_rejected(raw: str) -> None:
    with pytest.raises(ValueError, match="non-canonical"):
        _parse(MultiDict([("limit", raw)]))


def test_duplicate_parameter_is_rejected_even_when_identical() -> None:
    for pairs in ([("limit", "1"), ("limit", "200")], [("limit", "5"), ("limit", "5")]):
        with pytest.raises(ValueError, match="duplicate"):
            _parse(MultiDict(pairs))


def test_out_of_range_and_oversized_are_rejected_without_conversion() -> None:
    for raw in ("0", "201", "-1", "9" * 25, "9" * 5000):
        with pytest.raises(ValueError, match="out of range"):
            _parse(MultiDict([("limit", raw)]))
    # int64 boundary itself is in range when the caller allows it.
    assert (
        _parse(
            MultiDict([("limit", "9223372036854775807")]),
            minimum=0,
            maximum=2**63 - 1,
        )
        == 2**63 - 1
    )
    with pytest.raises(ValueError, match="out of range"):
        _parse(
            MultiDict([("limit", "9223372036854775808")]),
            minimum=0,
            maximum=2**63 - 1,
        )


def test_clamp_contract_keeps_bounds_but_not_spelling() -> None:
    clamp = {"default": 12, "minimum": 0, "maximum": 12, "clamp": True}
    assert _parse(MultiDict([("limit", "999")]), **clamp) == 12
    assert _parse(MultiDict([("limit", "-5")]), **clamp) == 0
    assert _parse(MultiDict([("limit", "9" * 25)]), **clamp) == 12
    assert _parse(MultiDict([("limit", "-" + "9" * 25)]), **clamp) == 0
    with pytest.raises(ValueError, match="non-canonical"):
        _parse(MultiDict([("limit", "1_2")]), **clamp)


def test_empty_is_default_only_where_the_endpoint_already_did_that() -> None:
    assert _parse(MultiDict([("limit", "")]), empty_is_default=True) == 50
    with pytest.raises(ValueError, match="non-canonical"):
        _parse(MultiDict([("limit", "")]))
    # Whitespace was never a value, empty-is-default or not.
    with pytest.raises(ValueError, match="non-canonical"):
        _parse(MultiDict([("limit", " ")]), empty_is_default=True)


def _effects_status(store: BridgeEffectStore, query_string: str) -> tuple[int, str]:
    request = make_mocked_request(
        "GET", f"/ui/api/bridge/effects?{query_string}", app=web.Application()
    )
    request.app["bridge_effect_store"] = store
    request["principal_id"] = "owner"
    request["request_identity"] = RequestIdentity(
        principal_id="owner", role="owner", auth_method="local"
    )
    response = asyncio.run(effects.handle_bridge_effects(request))
    body = json.loads(response.text)
    code = body.get("error", {}).get("code", "") if isinstance(body, dict) else ""
    return response.status, str(code)


def test_effects_cursor_above_int64_is_typed_400_not_store_overflow(
    tmp_path: Path,
) -> None:
    store = BridgeEffectStore(tmp_path / "effects.db")
    assert _effects_status(store, "cursor=9223372036854775808") == (400, "invalid_cursor")
    assert _effects_status(store, "cursor=9223372036854775807") == (200, "")
    assert _effects_status(store, "limit=1_0") == (400, "invalid_limit")
    assert _effects_status(store, "limit=1&limit=500") == (400, "invalid_limit")
    assert _effects_status(store, "cursor=1&cursor=2") == (400, "invalid_cursor")
    assert _effects_status(store, "limit=%2B5") == (400, "invalid_limit")


def test_no_handler_parses_query_integers_with_bare_int() -> None:
    """Guard the class: a new integer query parameter must go
    through ``parse_int_query_param``, not a fresh ``int(...)`` over
    a query-derived value."""
    root = Path(__file__).resolve().parent.parent / "server" / "http"
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "query_params.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not (isinstance(node.func, ast.Name) and node.func.id == "int"):
                continue
            source = ast.unparse(node)
            if "query" in source or any(
                name in source for name in ("limit_raw", "cursor_raw", "max_depth_raw")
            ):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}: {source}")
    assert offenders == []
