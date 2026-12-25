from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.tracer import TRACE_LOG as _TRACE_LOG
from core.tracer import TraceRecord
from server.http.common.workflow_state import normalize_json_value
from shared.models import JSONValue
from shared.sanitize import safe_json_loads, strip_principal_stamp
from tools.tool_logger import DEFAULT_LOG_PATH as _TOOL_CALLS_LOG

TRACE_LOG: Path = _TRACE_LOG
TOOL_CALLS_LOG: Path = _TOOL_CALLS_LOG

# Bounded log reads (slice 96). The writers rotate both logs at
# 2_000_000 bytes and cut every record to 4096 bytes
# (core.tracer / tools.tool_logger / shared.sanitize), but this
# module -- the only reader -- read the whole file unbounded: a
# legacy, planted or otherwise unrotated log went entirely into
# memory and into the HTTP response on every trace/tool-calls
# request (probe: a 42MB trace log yielded 200001 records with a
# 5_000_000-char message; 200000 tool calls yielded a 421MB JSON
# body). The reader therefore mirrors the writer contract with
# headroom: only the newest MAX_LOG_READ_BYTES tail is read (twice
# the rotation size, so a legitimately rotated file is read whole;
# older history is already in the rotated backups this reader has
# never opened), a line past MAX_LOG_LINE_BYTES is skipped whole,
# never truncated into a different record, and the record/result
# counts keep the newest entries. A trace whose start fell out of
# the tail is simply not found, the same answer rotation already
# gives. Corrupt UTF-8 is decoded strictly and the whole line
# becomes a gap: replacement decoding would let invalid bytes
# inside a string field parse as U+FFFD inside structurally
# valid JSON, silently presenting unreadable evidence as a
# record (DOT finding on #667).
MAX_LOG_READ_BYTES = 4 * 1024 * 1024
MAX_LOG_LINE_BYTES = 64 * 1024
MAX_TRACE_RECORDS = 10_000
MAX_TOOL_CALL_RESULTS = 10_000

# A skipped line (oversize, corrupt, wrong shape) inside a trace
# group could have been the interaction_logged event whose stamp
# conflicts with or is missing from the rest: dropping it silently
# would let the surviving stamps "prove" an owner the full log
# does not. Skips therefore leave this gap record in place, and a
# group containing one has no provable owner (fail closed, the
# same answer as a missing or conflicting stamp). The marker is
# internal: _filter_trace_events never returns it to a reader.
LOG_GAP_EVENT = "__log_gap__"


def _read_log_lines(path: Path) -> list[str | None]:
    """The bounded newest lines of a JSON-lines log, oldest first.

    An oversize or undecodable line is a ``None`` gap marker in
    place, not a silent omission: what it held is unknown, and
    attribution over the surrounding records must fail closed.
    """
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, 2)
            start = max(0, size - MAX_LOG_READ_BYTES)
            at_line_boundary = False
            if start > 0:
                handle.seek(start - 1)
                at_line_boundary = handle.read(1) == b"\n"
            handle.seek(start)
            data = handle.read(MAX_LOG_READ_BYTES)
    except FileNotFoundError:
        return []
    if start > 0 and not at_line_boundary:
        # The tail begins mid-line: drop the partial first line
        # whole rather than parse a truncated record.
        newline = data.find(b"\n")
        if newline < 0:
            return []
        data = data[newline + 1 :]
    lines: list[str | None] = []
    for line in data.splitlines():
        if len(line) > MAX_LOG_LINE_BYTES:
            lines.append(None)
            continue
        try:
            lines.append(line.decode("utf-8"))
        except UnicodeDecodeError:
            lines.append(None)
    return lines


@dataclass(frozen=True)
class TraceGroup:
    start_ts: str
    end_ts: str | None
    interaction_id: str | None
    events: list[TraceRecord]


def _parse_trace_log(path: Path) -> list[TraceRecord]:
    records: deque[TraceRecord] = deque(maxlen=MAX_TRACE_RECORDS)
    required_keys = {"timestamp", "event", "message"}
    gap: TraceRecord = {
        "timestamp": "",
        "event": LOG_GAP_EVENT,
        "message": "",
        "meta": {},
    }
    for line in _read_log_lines(path):
        if line is not None and not line.strip():
            continue
        data = safe_json_loads(line) if line is not None else None
        if not isinstance(data, dict) or not required_keys.issubset(data):
            records.append(gap)
            continue
        meta = data.get("meta")
        if meta is not None and not isinstance(meta, dict):
            records.append(gap)
            continue
        record: TraceRecord = {
            "timestamp": str(data.get("timestamp")),
            "event": str(data.get("event")),
            "message": str(data.get("message")),
            "meta": meta or {},
        }
        records.append(record)
    return list(records)


def _trace_log_path() -> Path:
    return TRACE_LOG


def _build_trace_groups(records: list[TraceRecord]) -> list[TraceGroup]:
    groups: list[TraceGroup] = []
    current_events: list[TraceRecord] = []
    current_start: str | None = None
    for record in records:
        if record.get("event") == "user_input":
            if current_start is not None:
                groups.append(
                    TraceGroup(
                        start_ts=current_start,
                        end_ts=None,
                        interaction_id=_extract_interaction_id(current_events),
                        events=current_events,
                    )
                )
            current_start = str(record.get("timestamp", ""))
            current_events = [record]
            continue
        if current_start is not None:
            current_events.append(record)
    if current_start is not None:
        groups.append(
            TraceGroup(
                start_ts=current_start,
                end_ts=None,
                interaction_id=_extract_interaction_id(current_events),
                events=current_events,
            )
        )

    for idx, group in enumerate(groups):
        if idx + 1 < len(groups):
            next_start = groups[idx + 1].start_ts
            groups[idx] = TraceGroup(
                start_ts=group.start_ts,
                end_ts=next_start,
                interaction_id=group.interaction_id,
                events=group.events,
            )
        else:
            groups[idx] = TraceGroup(
                start_ts=group.start_ts,
                end_ts=_last_event_timestamp(group.events),
                interaction_id=group.interaction_id,
                events=group.events,
            )
    return groups


def _extract_interaction_id(events: list[TraceRecord]) -> str | None:
    for record in events:
        if record.get("event") != "interaction_logged":
            continue
        meta = record.get("meta")
        if not isinstance(meta, dict):
            continue
        raw = meta.get("interaction_id")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _meta_principal_id(meta: object) -> str | None:
    if not isinstance(meta, dict):
        return None
    raw = meta.get("principal_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _trace_group_owner(group: TraceGroup) -> str | None:
    """Principal attribution of a trace group, or None when unprovable.

    The owner is the ``meta.principal_id`` stamp on the group's
    ``interaction_logged`` events. Every such event must carry the
    same stamp: a missing stamp (legacy record) or a conflict
    (intermixed principals in one group) means no provable owner,
    never a guess from the first stamped event.
    """
    owners: set[str] = set()
    seen = False
    for record in group.events:
        if record.get("event") == LOG_GAP_EVENT:
            # A skipped line inside the group could have carried
            # the conflicting or missing stamp: attribution over
            # the survivors alone is not proof.
            return None
        if record.get("event") != "interaction_logged":
            continue
        seen = True
        principal_id = _meta_principal_id(record.get("meta"))
        if principal_id is None:
            return None
        owners.add(principal_id)
    if not seen or len(owners) != 1:
        return None
    return owners.pop()


def _filter_trace_events(
    events: list[TraceRecord],
    principal_id: str | None,
) -> list[TraceRecord]:
    """Events visible to a reader.

    ``principal_id=None`` is the admin/local lane (everything).
    Otherwise only events stamped with exactly that principal are
    visible: intermixed foreign events and legacy unstamped events
    are excluded even inside a session-owned group. An empty string
    matches nothing (no stamp is empty).
    """
    visible = [record for record in events if record.get("event") != LOG_GAP_EVENT]
    if principal_id is None:
        return visible
    return [record for record in visible if _meta_principal_id(record.get("meta")) == principal_id]


def _last_event_timestamp(events: list[TraceRecord]) -> str | None:
    for record in reversed(events):
        ts = record.get("timestamp")
        if isinstance(ts, str) and ts.strip():
            return ts
    return None


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _filter_tool_calls(
    *,
    path: Path,
    start_ts: str | None,
    end_ts: str | None,
    principal_id: str | None = None,
    instance_id: str | None = None,
) -> list[dict[str, JSONValue]]:
    # principal_id=None: admin/local lane, every call in the window.
    # instance_id, when given, additionally requires the exact
    # producing Agent instance stamp (parallel same-principal chats).
    # Otherwise only calls stamped with that principal: the time
    # window alone would leak intermixed foreign calls, and legacy
    # unstamped calls are excluded for non-admin readers. The stamp
    # itself is never returned to readers.
    start_dt = _parse_timestamp(start_ts) if start_ts else None
    end_dt = _parse_timestamp(end_ts) if end_ts else None
    results: deque[dict[str, JSONValue]] = deque(maxlen=MAX_TOOL_CALL_RESULTS)
    for line in _read_log_lines(path):
        if line is None or not line.strip():
            continue
        data = safe_json_loads(line)
        if not isinstance(data, dict):
            continue
        ts_raw = data.get("timestamp")
        if not isinstance(ts_raw, str):
            continue
        ts_dt = _parse_timestamp(ts_raw)
        if ts_dt is None:
            continue
        if start_dt and ts_dt < start_dt:
            continue
        if end_dt and ts_dt > end_dt:
            continue
        meta_raw = data.get("meta")
        meta: dict[str, JSONValue] = meta_raw if isinstance(meta_raw, dict) else {}
        if principal_id is not None and _meta_principal_id(meta) != principal_id:
            continue
        if instance_id is not None and meta.get("agent_instance_id") != instance_id:
            continue
        # The stamp is never returned, including inside a legacy
        # meta/args truncation preview that embeds it as text.
        raw_args = data.get("args")
        results.append(
            {
                "timestamp": ts_raw,
                "tool": str(data.get("tool") or ""),
                "ok": bool(data.get("ok")),
                "status": "success" if data.get("ok") else "error",
                "error": data.get("error"),
                "args": strip_principal_stamp(raw_args) if isinstance(raw_args, dict) else {},
                "meta": strip_principal_stamp(meta),
            }
        )
    return list(results)


def _tool_calls_for_trace_id(
    trace_id: str,
    *,
    trace_log: Path = TRACE_LOG,
    tool_calls_log: Path = TOOL_CALLS_LOG,
    principal_id: str | None = None,
    instance_id: str | None = None,
) -> list[dict[str, JSONValue]] | None:
    records = _parse_trace_log(trace_log)
    groups = _build_trace_groups(records)
    target: TraceGroup | None = None
    for group in groups:
        if group.interaction_id == trace_id:
            target = group
            break
    if target is None:
        return None
    return _filter_tool_calls(
        path=tool_calls_log,
        start_ts=target.start_ts,
        end_ts=target.end_ts,
        principal_id=principal_id,
        instance_id=instance_id,
    )


def _normalize_logged_path(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized:
        return None
    return normalized


def _extract_paths_from_tool_call(
    *,
    tool: str,
    args: dict[str, JSONValue],
) -> list[str]:
    if tool in {"workspace_write", "workspace_patch"}:
        path = _normalize_logged_path(args.get("path"))
        return [path] if path is not None else []

    if tool == "fs":
        op_raw = args.get("op")
        op = op_raw.strip().lower() if isinstance(op_raw, str) else ""
        if op != "write":
            return []
        path = _normalize_logged_path(args.get("path"))
        return [path] if path is not None else []

    return []


def _extract_files_from_tool_calls(tool_calls: list[dict[str, JSONValue]]) -> list[str]:
    files: list[str] = []
    seen: set[str] = set()
    for call in tool_calls:
        tool_raw = call.get("tool")
        if not isinstance(tool_raw, str):
            continue
        ok_raw = call.get("ok")
        if not isinstance(ok_raw, bool) or not ok_raw:
            continue
        args_raw = call.get("args")
        args: dict[str, JSONValue] = {}
        if isinstance(args_raw, dict):
            for key, value in args_raw.items():
                args[str(key)] = normalize_json_value(value)
        for path in _extract_paths_from_tool_call(tool=tool_raw, args=args):
            if path in seen:
                continue
            seen.add(path)
            files.append(path)
    return files
