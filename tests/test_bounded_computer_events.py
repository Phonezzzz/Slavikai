"""Bounded computer events: the per-session list was count-capped
(200) but each event was stored as supplied, so one tool call with
an unbounded path/command/error -- or any extra nested payload --
grew memory and every session snapshot/chat response without
limit, and the summary repeated the latest error whole. Events are
normalized at the single append ingress to the producer/UI
contract: unknown keys and wrong-typed values are dropped, an
oversize optional string is not recorded (never truncated), and
the event fact (kind/tool/ok/ts) always survives because the
producer is internal chat completion.
"""

from __future__ import annotations

import asyncio
import math

import pytest

from server.ui_hub import (
    MAX_COMPUTER_EVENT_COMMAND_CHARS,
    MAX_COMPUTER_EVENT_ERROR_CHARS,
    MAX_COMPUTER_EVENT_KIND_CHARS,
    MAX_COMPUTER_EVENT_PATH_CHARS,
    MAX_COMPUTER_EVENT_TOOL_CHARS,
    MAX_COMPUTER_EVENTS,
    UIHub,
)
from shared.identity import principal_id_for_email
from shared.models import JSONValue

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")


def _event(**overrides: JSONValue) -> dict[str, JSONValue]:
    event: dict[str, JSONValue] = {
        "kind": "command_started",
        "tool": "workspace_terminal_run",
        "ts": 1,
        "ok": False,
        "path": "src/app.py",
        "command": "make check",
        "error": "boom",
        "duration_ms": 12,
    }
    event.update(overrides)
    return event


def test_oversize_optional_fields_not_recorded_fact_survives() -> None:
    async def run() -> None:
        hub = UIHub()
        session_id = await hub.get_or_create_session(None, OWNER)
        await hub.append_computer_events(
            session_id,
            [
                _event(
                    path="p" * (MAX_COMPUTER_EVENT_PATH_CHARS + 1),
                    command="c" * 5_000_000,
                    error="e" * 5_000_000,
                    nested={"blob": "x" * 5_000_000},
                    extra=["y" * 1_000_000],
                )
            ],
        )
        stored = await hub.get_computer_events(session_id)
        assert stored == [
            {
                "kind": "command_started",
                "tool": "workspace_terminal_run",
                "ts": 1,
                "ok": False,
                "duration_ms": 12,
            }
        ]
        summary = await hub.get_computer_summary(session_id)
        assert summary["errors_count"] == 1
        assert summary["latest_error"] is None
        snapshot = await hub.get_session(session_id)
        assert snapshot is not None
        assert snapshot["computer_events"] == stored

    asyncio.run(run())


def test_at_cap_fields_kept_whole() -> None:
    async def run() -> None:
        hub = UIHub()
        session_id = await hub.get_or_create_session(None, OWNER)
        event = _event(
            kind="k" * MAX_COMPUTER_EVENT_KIND_CHARS,
            tool="t" * MAX_COMPUTER_EVENT_TOOL_CHARS,
            path="p" * MAX_COMPUTER_EVENT_PATH_CHARS,
            command="c" * MAX_COMPUTER_EVENT_COMMAND_CHARS,
            error="e" * MAX_COMPUTER_EVENT_ERROR_CHARS,
        )
        await hub.append_computer_events(session_id, [event])
        assert await hub.get_computer_events(session_id) == [event]

    asyncio.run(run())


def test_wrong_types_and_malformed_entries_normalized() -> None:
    async def run() -> None:
        hub = UIHub()
        session_id = await hub.get_or_create_session(None, OWNER)
        await hub.append_computer_events(
            session_id,
            [
                _event(
                    kind=7,  # type: ignore[dict-item]
                    tool=None,
                    ts=math.inf,
                    ok="yes",  # type: ignore[dict-item]
                    path=3,  # type: ignore[dict-item]
                    command="",
                    duration_ms=-5,
                ),
                "not-a-dict",  # type: ignore[list-item]
                _event(ts=True, duration_ms=math.nan),  # type: ignore[arg-type]
            ],
        )
        stored = await hub.get_computer_events(session_id)
        assert stored[0] == {
            "kind": "tool_started",
            "tool": "",
            "ts": 0,
            "error": "boom",
        }
        assert len(stored) == 2
        assert stored[1]["ts"] == 0
        assert "duration_ms" not in stored[1]

    asyncio.run(run())


def test_caller_and_reader_mutation_cannot_rewrite_stored_events() -> None:
    async def run() -> None:
        hub = UIHub()
        session_id = await hub.get_or_create_session(None, OWNER)
        event = _event()
        await hub.append_computer_events(session_id, [event])
        event["command"] = "mutated"
        stored = await hub.get_computer_events(session_id)
        assert stored[0]["command"] == "make check"
        stored[0]["command"] = "mutated-again"
        snapshot = await hub.get_session(session_id)
        assert snapshot is not None
        snapshot_events = snapshot["computer_events"]
        assert isinstance(snapshot_events, list)
        snapshot_events[0]["command"] = "mutated-thrice"
        assert (await hub.get_computer_events(session_id))[0]["command"] == "make check"

    asyncio.run(run())


def test_count_cap_and_total_text_bound_hold() -> None:
    async def run() -> None:
        hub = UIHub()
        session_id = await hub.get_or_create_session(None, OWNER)
        await hub.append_computer_events(
            session_id,
            [_event(ts=i, command="c" * 1_000_000) for i in range(MAX_COMPUTER_EVENTS + 50)],
        )
        stored = await hub.get_computer_events(session_id)
        assert len(stored) == MAX_COMPUTER_EVENTS
        assert stored[0]["ts"] == 50
        total_chars = sum(
            len(value) for item in stored for value in item.values() if isinstance(value, str)
        )
        per_event_cap = (
            MAX_COMPUTER_EVENT_KIND_CHARS
            + MAX_COMPUTER_EVENT_TOOL_CHARS
            + MAX_COMPUTER_EVENT_PATH_CHARS
            + MAX_COMPUTER_EVENT_COMMAND_CHARS
            + MAX_COMPUTER_EVENT_ERROR_CHARS
        )
        assert total_chars <= MAX_COMPUTER_EVENTS * per_event_cap

    asyncio.run(run())


def test_foreign_and_absent_sessions_stay_indistinguishable() -> None:
    async def run() -> None:
        hub = UIHub()
        session_id = await hub.get_or_create_session(None, OWNER)
        incarnation = hub._sessions[session_id].incarnation_id
        oversize = [_event(command="c" * 5_000_000)]
        # Bound append against a foreign principal or an absent
        # session refuses the same way, oversize or not, and stores
        # nothing in the owner's session.
        for target, principal in (
            (session_id, MEMBER),
            ("absent-session", OWNER),
        ):
            with pytest.raises(KeyError):
                await hub.append_computer_events(
                    target,
                    oversize,
                    principal_id=principal,
                    expected_incarnation=incarnation,
                )
        assert await hub.get_computer_events(session_id) == []
        # Unbound append to an absent session is a silent no-op and
        # does not create the session.
        await hub.append_computer_events("absent-session", oversize)
        assert await hub.get_computer_events("absent-session") == []
        assert await hub.get_session("absent-session") is None

    asyncio.run(run())
