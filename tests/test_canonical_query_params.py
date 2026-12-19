"""Canonical non-numeric query parameters as a class (E08).

The eleventh slice canonicalised integer query parameters and left
bool/enum parameters as an honest residual: ``summary=yes``,
``recursive=on`` and ``lane=WORKSPACE`` were accepted spellings,
garbage (``summary=banana``, ``format=tar``) silently meant "false",
and a duplicated parameter of any kind silently resolved to its
first value (``view=settings&view=x`` passed, a duplicated
``principal_id`` filter compared only the first occurrence).

Every query read in ``server/http/`` now goes through one helper:
a parameter is present at most once, bool parameters accept only
``1``/``true``/``0``/``false``, enum parameters accept only their
exact values, and anything else is the handler's typed 400 instead
of a silent default.  Free-form values (path, provider, cursor)
keep their meaning; only duplication is refused.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from multidict import CIMultiDict, MultiDict

from core.bridge_effect_store import BridgeEffectStore
from server.http.common.auth import _extract_ui_session_id, _resolve_ui_session_id_for_principal
from server.http.common.query_params import (
    parse_bool_query_param,
    parse_enum_query_param,
    single_query_value,
)
from server.http.common.request_identity import RequestIdentity
from server.http.handlers import effects
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage


def test_bool_absent_yields_default_and_canonical_spellings_parse() -> None:
    assert parse_bool_query_param(MultiDict(), "summary") is False
    assert parse_bool_query_param(MultiDict(), "summary", default=True) is True
    for raw in ("1", "true"):
        assert parse_bool_query_param(MultiDict([("summary", raw)]), "summary") is True
    for raw in ("0", "false"):
        assert parse_bool_query_param(MultiDict([("summary", raw)]), "summary") is False


@pytest.mark.parametrize(
    "raw",
    ["yes", "no", "on", "off", "TRUE", "True", " true", "true ", "", "banana", "2", "-1"],
)
def test_bool_non_canonical_spellings_are_rejected_not_false(raw: str) -> None:
    with pytest.raises(ValueError, match="non-canonical"):
        parse_bool_query_param(MultiDict([("summary", raw)]), "summary")


def test_bool_duplicate_is_rejected_even_when_identical() -> None:
    for pairs in (
        [("summary", "1"), ("summary", "0")],
        [("summary", "1"), ("summary", "1")],
    ):
        with pytest.raises(ValueError, match="duplicate"):
            parse_bool_query_param(MultiDict(pairs), "summary")


def test_enum_absent_yields_default_and_exact_values_parse() -> None:
    allowed = ("chat", "workspace")
    assert parse_enum_query_param(MultiDict(), "lane", allowed=allowed, default="chat") == "chat"
    assert (
        parse_enum_query_param(
            MultiDict([("lane", "workspace")]), "lane", allowed=allowed, default="chat"
        )
        == "workspace"
    )
    assert parse_enum_query_param(MultiDict(), "view", allowed=("settings",), default=None) is None


@pytest.mark.parametrize("raw", ["WORKSPACE", " workspace", "workspace ", "", "bad_lane"])
def test_enum_non_canonical_values_are_rejected(raw: str) -> None:
    with pytest.raises(ValueError, match="non-canonical"):
        parse_enum_query_param(
            MultiDict([("lane", raw)]),
            "lane",
            allowed=("chat", "workspace"),
            default="chat",
        )


def test_enum_duplicate_is_rejected_even_when_first_is_valid() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        parse_enum_query_param(
            MultiDict([("view", "settings"), ("view", "x")]),
            "view",
            allowed=("settings",),
            default=None,
        )


def test_single_value_absent_is_none_and_duplicate_is_rejected() -> None:
    assert single_query_value(MultiDict(), "path") is None
    assert single_query_value(MultiDict([("path", "a/b")]), "path") == "a/b"
    assert single_query_value(MultiDict([("path", "")]), "path") == ""
    for pairs in ([("path", "a"), ("path", "b")], [("path", "a"), ("path", "a")]):
        with pytest.raises(ValueError, match="duplicate"):
            single_query_value(MultiDict(pairs), "path")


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


def test_effects_bool_and_enum_query_params_are_canonical(tmp_path: Path) -> None:
    store = BridgeEffectStore(tmp_path / "effects.db")
    assert _effects_status(store, "include_gaps=true") == (200, "")
    assert _effects_status(store, "include_gaps=1") == (200, "")
    assert _effects_status(store, "include_gaps=false") == (200, "")
    # Garbage used to mean "no gaps" silently; a duplicate compared
    # only the first value.
    assert _effects_status(store, "include_gaps=yes") == (400, "invalid_include_gaps")
    assert _effects_status(store, "include_gaps=banana") == (400, "invalid_include_gaps")
    assert _effects_status(store, "include_gaps=true&include_gaps=false") == (
        400,
        "invalid_include_gaps",
    )
    assert _effects_status(store, "outcome=effect&outcome=unknown") == (400, "invalid_outcome")
    assert _effects_status(store, "outcome=EFFECT") == (400, "invalid_outcome")
    # A duplicated principal filter must not compare only the first.
    assert _effects_status(store, "principal_id=owner&principal_id=member") == (
        400,
        "invalid_principal_id",
    )
    assert _effects_status(store, "principal_id=member") == (403, "forbidden")
    assert _effects_status(store, "run_id=a&run_id=b") == (400, "invalid_run_id")


def test_duplicate_session_id_query_is_ambiguous_not_first_wins() -> None:
    # Ambiguous is an error, not "absent": absent means create a new
    # session downstream, so collapsing the two created a session
    # for a request that named two (DOT P2 on #516).
    for query in ("session_id=one&session_id=two", "session_id=one&session_id=one"):
        request = make_mocked_request("GET", f"/ui/api/sessions?{query}")
        with pytest.raises(ValueError, match="duplicate|ambiguous"):
            _extract_ui_session_id(request)
    single = make_mocked_request("GET", "/ui/api/sessions?session_id=one")
    assert _extract_ui_session_id(single) == "one"
    absent = make_mocked_request("GET", "/ui/api/sessions")
    assert _extract_ui_session_id(absent) is None


def test_conflicting_session_binding_sources_are_ambiguous() -> None:
    # Header/path/query naming different sessions used to resolve by
    # silent precedence; agreeing sources stay one binding.
    conflict = make_mocked_request(
        "GET",
        "/ui/api/sessions?session_id=query-one",
        headers={"X-Slavik-Session": "header-one"},
    )
    with pytest.raises(ValueError, match="ambiguous"):
        _extract_ui_session_id(conflict)
    agreeing = make_mocked_request(
        "GET",
        "/ui/api/sessions?session_id=same",
        headers={"X-Slavik-Session": "same"},
    )
    assert _extract_ui_session_id(agreeing) == "same"
    path_conflict = make_mocked_request("GET", "/ui/api/sessions?session_id=query-one")
    path_conflict.match_info["session_id"] = "path-one"
    with pytest.raises(ValueError, match="ambiguous"):
        _extract_ui_session_id(path_conflict)
    # A duplicated header is ambiguous too: headers.get first-wins.
    for values in (("one", "two"), ("one", "one")):
        dup_header = make_mocked_request("GET", "/ui/api/sessions")
        dup_header._headers = CIMultiDict([("X-Slavik-Session", value) for value in values])
        with pytest.raises(ValueError, match="ambiguous"):
            _extract_ui_session_id(dup_header)


def test_ambiguous_session_binding_refuses_before_creating_a_session() -> None:
    async def scenario() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        for path, headers in (
            ("/ui/api/workspace?session_id=one&session_id=two", {}),
            ("/ui/api/workspace?session_id=one&session_id=one", {}),
            (
                "/ui/api/workspace?session_id=query-one",
                {"X-Slavik-Session": "header-one"},
            ),
        ):
            request = make_mocked_request("GET", path, headers=headers)
            request["principal_id"] = "owner"
            session_id, error = await _resolve_ui_session_id_for_principal(request, hub)
            assert session_id is None
            assert error is not None
            assert error.status == 400
            assert json.loads(error.text)["error"]["code"] == "session_scope_mismatch"
            # The refusal precedes the side effect: no session record.
            assert await hub.list_sessions("owner") == []
        # Absent binding keeps its meaning: create exactly one.
        request = make_mocked_request("GET", "/ui/api/workspace")
        request["principal_id"] = "owner"
        session_id, error = await _resolve_ui_session_id_for_principal(request, hub)
        assert error is None
        assert session_id
        assert [item["session_id"] for item in await hub.list_sessions("owner")] == [session_id]

    asyncio.run(scenario())


def test_no_handler_reads_query_parameters_directly() -> None:
    """Guard the class: every query read in ``server/http/`` goes
    through ``query_params.py`` (single occurrence, canonical
    bool/enum), never a fresh ``request.query.get(...)`` that
    silently resolves duplicates to the first value."""
    root = Path(__file__).resolve().parent.parent / "server" / "http"
    offenders: list[str] = []
    scanned = 0
    for path in sorted(root.rglob("*.py")):
        if path.name == "query_params.py":
            continue
        scanned += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            # <anything>.query.get(...) / .query.getall(...)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"get", "getall"}
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "query"
            ):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}: {ast.unparse(node)}")
            # "name" in <anything>.query
            if isinstance(node, ast.Compare) and any(isinstance(op, ast.In) for op in node.ops):
                for comparator in node.comparators:
                    if isinstance(comparator, ast.Attribute) and comparator.attr == "query":
                        offenders.append(
                            f"{path.relative_to(root)}:{node.lineno}: {ast.unparse(node)}"
                        )
            # Indexing bypasses the helper just as .get does:
            # request.query["name"] / query["name"] (first-wins on
            # duplicates), and request.query_string re-parses raw.
            if isinstance(node, ast.Subscript) and (
                (isinstance(node.value, ast.Attribute) and node.value.attr == "query")
                or (isinstance(node.value, ast.Name) and node.value.id == "query")
            ):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}: {ast.unparse(node)}")
            if isinstance(node, ast.Attribute) and node.attr == "query_string":
                offenders.append(f"{path.relative_to(root)}:{node.lineno}: {ast.unparse(node)}")
            # query.get(...) where the receiver is a bare name bound
            # from request.query (effects handler alias).
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"get", "getall"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "query"
            ):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}: {ast.unparse(node)}")
    assert scanned > 0
    assert offenders == []


def test_no_handler_reads_session_header_directly() -> None:
    """Guard the class: every ``X-Slavik-Session`` read in
    ``server/http/`` goes through ``_single_session_header``
    (duplicates refused), never ``headers.get`` first-wins --
    by literal or by the ``UI_SESSION_HEADER`` constant."""
    root = Path(__file__).resolve().parent.parent / "server" / "http"
    offenders: list[str] = []
    scanned = 0
    for path in sorted(root.rglob("*.py")):
        if path.name == "auth.py":
            continue
        scanned += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"get", "getall"}
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "headers"
                and node.args
            ):
                continue
            arg = node.args[0]
            if (isinstance(arg, ast.Constant) and arg.value == "X-Slavik-Session") or (
                isinstance(arg, ast.Name) and arg.id == "UI_SESSION_HEADER"
            ):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert scanned > 0
    assert offenders == []
