"""Bounded trace/tool-call log reads (Interaction slice 96).

The writers rotate both logs at 2MB and cut records to 4096 bytes,
but the only reader read the whole file unbounded: a legacy or
planted unrotated log went entirely into memory and into the HTTP
response. Both readers now share one bounded tail read.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from server.http.common import trace_views
from server.http.common.trace_views import (
    _build_trace_groups,
    _filter_tool_calls,
    _filter_trace_events,
    _parse_trace_log,
    _trace_group_owner,
)


def _trace_line(message: str) -> str:
    return json.dumps(
        {
            "timestamp": "2026-01-01 00:00:00",
            "event": "user_input",
            "message": message,
            "meta": {},
        }
    )


def _tool_line(tool: str) -> str:
    return json.dumps(
        {
            "timestamp": "2026-01-01 00:00:00",
            "tool": tool,
            "ok": True,
            "error": None,
            "args": {},
            "meta": {},
        }
    )


def test_missing_log_reads_empty(tmp_path: Path) -> None:
    missing = tmp_path / "absent.log"
    assert _parse_trace_log(missing) == []
    assert _filter_tool_calls(path=missing, start_ts=None, end_ts=None) == []


def test_oversize_line_skipped_whole_neighbours_kept(tmp_path: Path) -> None:
    path = tmp_path / "trace.log"
    oversize = _trace_line("y" * (trace_views.MAX_LOG_LINE_BYTES + 1))
    path.write_text(
        "\n".join([_trace_line("before"), oversize, _trace_line("after")]) + "\n",
        encoding="utf-8",
    )
    records = _parse_trace_log(path)
    assert [record["message"] for record in records] == ["before", "", "after"]
    assert records[1]["event"] == trace_views.LOG_GAP_EVENT


def test_line_at_cap_kept(tmp_path: Path) -> None:
    path = tmp_path / "trace.log"
    line = _trace_line("")
    pad = trace_views.MAX_LOG_LINE_BYTES - len(line.encode("utf-8"))
    at_cap = _trace_line("x" * pad)
    assert len(at_cap.encode("utf-8")) == trace_views.MAX_LOG_LINE_BYTES
    path.write_text(at_cap + "\n", encoding="utf-8")
    records = _parse_trace_log(path)
    assert len(records) == 1
    assert records[0]["message"] == "x" * pad


def test_tail_read_keeps_newest_and_drops_partial_first_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace_views, "MAX_LOG_READ_BYTES", 4096)
    path = tmp_path / "trace.log"
    lines = [_trace_line(f"m{i:04d}-" + "x" * 100) for i in range(200)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    records = _parse_trace_log(path)
    messages = [record["message"] for record in records]
    assert messages[-1].startswith("m0199-")
    assert not any(message.startswith("m0000-") for message in messages)
    # Every kept record is whole: no truncated partial record parses.
    assert all(len(message) == len("m0000-") + 100 for message in messages)
    assert len(messages) < 200


def test_trace_record_cap_keeps_newest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trace_views, "MAX_TRACE_RECORDS", 5)
    path = tmp_path / "trace.log"
    path.write_text(
        "\n".join(_trace_line(f"m{i}") for i in range(20)) + "\n",
        encoding="utf-8",
    )
    records = _parse_trace_log(path)
    assert [record["message"] for record in records] == [
        "m15",
        "m16",
        "m17",
        "m18",
        "m19",
    ]


def test_tool_call_result_cap_keeps_newest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trace_views, "MAX_TOOL_CALL_RESULTS", 3)
    path = tmp_path / "tool_calls.log"
    path.write_text(
        "\n".join(_tool_line(f"t{i}") for i in range(10)) + "\n",
        encoding="utf-8",
    )
    results = _filter_tool_calls(path=path, start_ts=None, end_ts=None)
    assert [result["tool"] for result in results] == ["t7", "t8", "t9"]


def test_tool_call_oversize_line_skipped(tmp_path: Path) -> None:
    path = tmp_path / "tool_calls.log"
    oversize = json.dumps(
        {
            "timestamp": "2026-01-01 00:00:00",
            "tool": "big",
            "ok": True,
            "error": "e" * (trace_views.MAX_LOG_LINE_BYTES + 1),
            "args": {},
            "meta": {},
        }
    )
    path.write_text(
        "\n".join([_tool_line("before"), oversize, _tool_line("after")]) + "\n",
        encoding="utf-8",
    )
    results = _filter_tool_calls(path=path, start_ts=None, end_ts=None)
    assert [result["tool"] for result in results] == ["before", "after"]


def test_corrupt_utf8_line_does_not_raise(tmp_path: Path) -> None:
    path = tmp_path / "trace.log"
    path.write_bytes(
        _trace_line("before").encode("utf-8")
        + b"\n\xff\xfe not utf-8\n"
        + _trace_line("after").encode("utf-8")
        + b"\n"
    )
    records = _parse_trace_log(path)
    assert [record["message"] for record in records] == ["before", "", "after"]
    assert records[1]["event"] == trace_views.LOG_GAP_EVENT


def test_corrupt_utf8_inside_valid_json_line_is_a_gap(tmp_path: Path) -> None:
    # Invalid UTF-8 inside a string field of structurally valid
    # JSON must not parse with U+FFFD substituted: the line is
    # unreadable evidence and becomes a gap (DOT finding on #667).
    path = tmp_path / "trace.log"
    corrupted = (
        b'{"timestamp": "2026-01-01 00:00:00", "event": "user_input", '
        b'"message": "bad \xff byte", "meta": {}}'
    )
    path.write_bytes(
        _trace_line("before").encode("utf-8")
        + b"\n"
        + corrupted
        + b"\n"
        + _trace_line("after").encode("utf-8")
        + b"\n"
    )
    records = _parse_trace_log(path)
    assert [record["message"] for record in records] == ["before", "", "after"]
    assert records[1]["event"] == trace_views.LOG_GAP_EVENT
    assert all("\ufffd" not in record["message"] for record in records)


def test_corrupt_utf8_inside_group_breaks_attribution(tmp_path: Path) -> None:
    # The undecodable line could have been a second
    # interaction_logged with a conflicting or missing stamp:
    # the surviving alice stamp alone must not prove ownership.
    path = tmp_path / "trace.log"
    lines = _group_lines(gap=None)
    corrupted = (
        b'{"timestamp": "2026-01-01 00:00:01", '
        b'"event": "interaction_logged", "message": "bad \xff", '
        b'"meta": {"interaction_id": "t1", "principal_id": "bob"}}'
    )
    path.write_bytes(
        lines[0].encode("utf-8") + b"\n" + corrupted + b"\n" + lines[1].encode("utf-8") + b"\n"
    )
    groups = _build_trace_groups(_parse_trace_log(path))
    assert len(groups) == 1
    assert _trace_group_owner(groups[0]) is None


def test_tool_call_corrupt_utf8_inside_valid_json_skipped(tmp_path: Path) -> None:
    path = tmp_path / "tool_calls.log"
    corrupted = (
        b'{"timestamp": "2026-01-01 00:00:00", "tool": "bad \xff", '
        b'"ok": true, "error": null, "args": {}, "meta": {}}'
    )
    path.write_bytes(
        _tool_line("before").encode("utf-8")
        + b"\n"
        + corrupted
        + b"\n"
        + _tool_line("after").encode("utf-8")
        + b"\n"
    )
    results = _filter_tool_calls(path=path, start_ts=None, end_ts=None)
    assert [result["tool"] for result in results] == ["before", "after"]


def test_tail_starting_exactly_at_line_boundary_keeps_that_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = _trace_line("kept")
    tail = (kept + "\n").encode("utf-8")
    monkeypatch.setattr(trace_views, "MAX_LOG_READ_BYTES", len(tail))
    path = tmp_path / "trace.log"
    path.write_bytes(_trace_line("old").encode("utf-8") + b"\n" + tail)
    records = _parse_trace_log(path)
    assert [record["message"] for record in records] == ["kept"]


def _group_lines(*, gap: str | None) -> list[str]:
    lines = [
        _trace_line("start"),
        json.dumps(
            {
                "timestamp": "2026-01-01 00:00:01",
                "event": "interaction_logged",
                "message": "done",
                "meta": {"interaction_id": "t1", "principal_id": "alice"},
            }
        ),
    ]
    if gap is not None:
        lines.insert(1, gap)
    return lines


def test_complete_group_owner_proven_and_gap_marker_not_returned(
    tmp_path: Path,
) -> None:
    path = tmp_path / "trace.log"
    path.write_text("\n".join(_group_lines(gap=None)) + "\n", encoding="utf-8")
    groups = _build_trace_groups(_parse_trace_log(path))
    assert len(groups) == 1
    assert _trace_group_owner(groups[0]) == "alice"


def test_oversize_line_inside_group_breaks_attribution(tmp_path: Path) -> None:
    # The skipped line could have been a second interaction_logged
    # with a conflicting or missing stamp: the surviving alice
    # stamp alone must not prove ownership.
    path = tmp_path / "trace.log"
    oversize = _trace_line("y" * (trace_views.MAX_LOG_LINE_BYTES + 1))
    path.write_text("\n".join(_group_lines(gap=oversize)) + "\n", encoding="utf-8")
    groups = _build_trace_groups(_parse_trace_log(path))
    assert len(groups) == 1
    assert _trace_group_owner(groups[0]) is None
    visible = _filter_trace_events(groups[0].events, None)
    assert all(event["event"] != trace_views.LOG_GAP_EVENT for event in visible)


def test_corrupt_line_inside_group_breaks_attribution(tmp_path: Path) -> None:
    path = tmp_path / "trace.log"
    path.write_text("\n".join(_group_lines(gap="{not json")) + "\n", encoding="utf-8")
    groups = _build_trace_groups(_parse_trace_log(path))
    assert len(groups) == 1
    assert _trace_group_owner(groups[0]) is None


def test_gap_in_other_group_does_not_break_attribution(tmp_path: Path) -> None:
    path = tmp_path / "trace.log"
    lines = [_trace_line("first"), "{not json", *_group_lines(gap=None)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    groups = _build_trace_groups(_parse_trace_log(path))
    assert len(groups) == 2
    assert _trace_group_owner(groups[0]) is None
    assert _trace_group_owner(groups[1]) == "alice"


def test_tool_call_cap_keeps_principal_and_instance_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace_views, "MAX_TOOL_CALL_RESULTS", 2)
    path = tmp_path / "tool_calls.log"
    lines = []
    for i in range(6):
        lines.append(
            json.dumps(
                {
                    "timestamp": "2026-01-01 00:00:00",
                    "tool": f"t{i}",
                    "ok": True,
                    "error": None,
                    "args": {},
                    "meta": {
                        "principal_id": "alice" if i % 2 == 0 else "bob",
                        "agent_instance_id": "inst-a" if i % 2 == 0 else "inst-b",
                    },
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    results = _filter_tool_calls(
        path=path,
        start_ts=None,
        end_ts=None,
        principal_id="alice",
        instance_id="inst-a",
    )
    assert [result["tool"] for result in results] == ["t2", "t4"]
