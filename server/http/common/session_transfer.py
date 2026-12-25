from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime

from core.tracer import TraceRecord
from server.artifact_records import normalize_artifact_state
from server.ui_session_storage import PersistedSession, bounded_route_options, bounded_tools_state
from shared.models import JSONValue
from shared.sanitize import strip_principal_stamp

_MESSAGE_LANES = {"chat", "workspace"}

# Imported attachments obey exactly the live chat ingress bounds
# (server/http/common/chat_payload.py MAX_ATTACHMENTS_PER_MESSAGE /
# MAX_ATTACHMENT_CHARS / MAX_TOTAL_ATTACHMENTS_CHARS, name 255,
# mime 128): an imported session must not smuggle past the bounds
# every live message is held to, into the persisted snapshot, the
# state payload and the LLM history serialization. Literals, not an
# import: chat_payload pulls the handler layer into canonicalization.
_MAX_IMPORTED_ATTACHMENTS = 8
_MAX_IMPORTED_ATTACHMENT_CHARS = 80_000
_MAX_IMPORTED_TOTAL_ATTACHMENT_CHARS = 160_000
_MAX_IMPORTED_ATTACHMENT_NAME_CHARS = 255
_MAX_IMPORTED_ATTACHMENT_MIME_CHARS = 128
# Message identity/content bounds aligned with the live ingress
# (request body bound) and the artifact record caps.
_MAX_IMPORTED_MESSAGE_ID_CHARS = 256
_MAX_IMPORTED_MESSAGE_CONTENT_CHARS = 1_000_000
_MAX_IMPORTED_CREATED_AT_CHARS = 64
# Session-id bound aligned with the hub creation bound
# (MAX_SESSION_ID_LENGTH in server/ui_hub.py). Literal, not an
# import: ui_hub pulls the hub layer into canonicalization.
_MAX_IMPORTED_SESSION_ID_CHARS = 256


def _serialize_trace_events(
    events: list[TraceRecord],
) -> list[dict[str, JSONValue]]:
    serialized: list[dict[str, JSONValue]] = []
    for event in events:
        meta = event.get("meta")
        # The principal stamp is server-side attribution, not reader
        # payload: never expose it (own or foreign) in trace output,
        # including inside a legacy meta.preview that embeds it.
        stripped = strip_principal_stamp(meta) if isinstance(meta, dict) else {}
        public_meta: dict[str, JSONValue] = stripped if isinstance(stripped, dict) else {}
        serialized.append(
            {
                "timestamp": str(event.get("timestamp") or ""),
                "event": str(event.get("event") or ""),
                "message": str(event.get("message") or ""),
                "meta": public_meta,
            },
        )
    return serialized


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_message_lane(value: object, *, default: str) -> str:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _MESSAGE_LANES:
            return normalized
    return default


def _parse_imported_message(
    raw: object,
    *,
    default_lane: str = "chat",
) -> dict[str, JSONValue] | None:
    if not isinstance(raw, dict):
        return None
    message_id_raw = raw.get("message_id")
    role_raw = raw.get("role")
    lane_raw = raw.get("lane")
    content_raw = raw.get("content")
    created_at_raw = raw.get("created_at")
    # Trace ownership is derived from session messages, so an imported
    # trace_id must never be adopted: it would grant read access to a
    # trace that belongs to another principal.
    parent_raw = raw.get("parent_user_message_id")
    attachments_raw = raw.get("attachments")
    if (
        not isinstance(message_id_raw, str)
        or not message_id_raw.strip()
        or len(message_id_raw.strip()) > _MAX_IMPORTED_MESSAGE_ID_CHARS
    ):
        return None
    if not isinstance(role_raw, str) or role_raw not in {"user", "assistant", "system"}:
        return None
    if not isinstance(content_raw, str) or len(content_raw) > _MAX_IMPORTED_MESSAGE_CONTENT_CHARS:
        return None
    if (
        not isinstance(created_at_raw, str)
        or not created_at_raw.strip()
        or len(created_at_raw.strip()) > _MAX_IMPORTED_CREATED_AT_CHARS
    ):
        return None
    if parent_raw is not None and (
        not isinstance(parent_raw, str)
        or not parent_raw.strip()
        or len(parent_raw.strip()) > _MAX_IMPORTED_MESSAGE_ID_CHARS
    ):
        return None
    trace_id: str | None = None
    parent_user_message_id: str | None = parent_raw.strip() if isinstance(parent_raw, str) else None
    attachments: list[dict[str, str]] = []
    if attachments_raw is None:
        attachments = []
    elif isinstance(attachments_raw, list):
        if len(attachments_raw) > _MAX_IMPORTED_ATTACHMENTS:
            return None
        total_attachment_chars = 0
        for item in attachments_raw:
            if not isinstance(item, dict):
                return None
            name_raw = item.get("name")
            mime_raw = item.get("mime")
            content_item_raw = item.get("content")
            if (
                not isinstance(name_raw, str)
                or not name_raw.strip()
                or len(name_raw.strip()) > _MAX_IMPORTED_ATTACHMENT_NAME_CHARS
                or not isinstance(mime_raw, str)
                or not mime_raw.strip()
                or len(mime_raw.strip()) > _MAX_IMPORTED_ATTACHMENT_MIME_CHARS
                or not isinstance(content_item_raw, str)
                or len(content_item_raw) > _MAX_IMPORTED_ATTACHMENT_CHARS
            ):
                return None
            total_attachment_chars += len(content_item_raw)
            if total_attachment_chars > _MAX_IMPORTED_TOTAL_ATTACHMENT_CHARS:
                return None
            attachments.append(
                {
                    "name": name_raw.strip(),
                    "mime": mime_raw.strip(),
                    "content": content_item_raw,
                },
            )
    else:
        return None
    if role_raw != "assistant":
        trace_id = None
        parent_user_message_id = None
    if role_raw != "user":
        attachments = []
    return {
        "message_id": message_id_raw.strip(),
        "role": role_raw,
        "lane": _normalize_message_lane(lane_raw, default=default_lane),
        "content": content_raw,
        "created_at": created_at_raw.strip(),
        "trace_id": trace_id,
        "parent_user_message_id": parent_user_message_id,
        "attachments": attachments,
    }


_FRACTIONAL_SECONDS = re.compile(r"(\.\d{6})\d+")


def _bounded_imported_timestamp(raw: object, *, fallback: str) -> tuple[str, bool]:
    """Session stamp at the imported bound, mirroring the hub.

    A bounded stamp is kept as written; an oversize stamp that
    names an instant is canonicalized to that same instant in UTC
    (fractional seconds past microsecond precision dropped before
    parsing, range-edge overflow included in the failure set);
    anything else takes the fallback and reports True so the
    caller can count the reset in the sanitization report. Same
    semantics as ``UIHub`` import/restore (``_bounded_timestamp``),
    kept local like the bound literals above.
    """
    if isinstance(raw, str):
        normalized = raw.strip()
        if normalized and len(normalized) <= _MAX_IMPORTED_CREATED_AT_CHARS:
            return normalized, False
        if normalized:
            candidate = _FRACTIONAL_SECONDS.sub(r"\1", normalized, count=1)
            try:
                parsed = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=UTC)
                return parsed.astimezone(UTC).isoformat(), False
            except (ValueError, OverflowError):
                pass
    return fallback, isinstance(raw, str) and bool(raw.strip())


def _parse_imported_session(
    raw: object,
    *,
    principal_id: str,
    normalize_policy_profile_fn: Callable[[object], str],
    normalize_tools_state_payload_fn: Callable[[object], dict[str, bool]],
    normalize_mode_value_fn: Callable[[object], str],
    normalize_plan_payload_fn: Callable[[object], dict[str, JSONValue] | None],
    normalize_task_payload_fn: Callable[[object], dict[str, JSONValue] | None],
    normalize_auto_state_fn: Callable[[object], dict[str, JSONValue] | None],
    utc_iso_fn: Callable[[], str] = _utc_iso,
    sanitization_report: dict[str, int] | None = None,
) -> PersistedSession | None:
    if not isinstance(raw, dict):
        return None
    session_id_raw = raw.get("session_id")
    if not isinstance(session_id_raw, str) or not session_id_raw.strip():
        return None
    session_id = session_id_raw.strip()
    if len(session_id) > _MAX_IMPORTED_SESSION_ID_CHARS:
        return None
    created_at_raw = raw.get("created_at")
    updated_at_raw = raw.get("updated_at")
    # Session stamps obey the same 64-char bound as imported message
    # created_at, with the hub semantics: an oversize valid instant
    # canonicalizes to itself, oversize garbage resets like a
    # missing stamp (and is reported), never persisted and echoed
    # whole in every list and export.
    created_at, created_reset = _bounded_imported_timestamp(created_at_raw, fallback=utc_iso_fn())
    updated_at, updated_reset = _bounded_imported_timestamp(updated_at_raw, fallback=created_at)
    oversize_stamps = int(created_reset) + int(updated_reset)
    messages: list[dict[str, JSONValue]] = []
    messages_raw = raw.get("messages")
    if messages_raw is None:
        messages_raw = []
    if not isinstance(messages_raw, list):
        return None

    def _note(key: str) -> None:
        if sanitization_report is not None:
            sanitization_report[key] = sanitization_report.get(key, 0) + 1

    for _ in range(oversize_stamps):
        _note("oversize_timestamps_reset")

    def _count_stripped_trace_ids(items: list[object]) -> None:
        for entry in items:
            if isinstance(entry, dict):
                raw_trace = entry.get("trace_id")
                if isinstance(raw_trace, str) and raw_trace.strip():
                    _note("trace_ids_stripped")

    _count_stripped_trace_ids(messages_raw)
    for item in messages_raw:
        parsed_message = _parse_imported_message(item, default_lane="chat")
        if parsed_message is None:
            return None
        messages.append(parsed_message)
    workspace_messages_raw = raw.get("workspace_messages")
    if workspace_messages_raw is not None:
        if not isinstance(workspace_messages_raw, list):
            return None
        _count_stripped_trace_ids(workspace_messages_raw)
        for item in workspace_messages_raw:
            parsed_message = _parse_imported_message(item, default_lane="workspace")
            if parsed_message is None:
                return None
            messages.append(parsed_message)
    policy_raw = raw.get("policy")
    policy = policy_raw if isinstance(policy_raw, dict) else {}
    # Import must not grant host privileges: yolo is owner-gated at the
    # security endpoint, and a stored workspace_root is later used
    # without the profile checks that root/select applies. Both are
    # reset here for every importer, owner included; the root is
    # chosen again through root/select.
    policy_profile = normalize_policy_profile_fn(policy.get("profile"))
    if policy_profile == "yolo":
        policy_profile = "index"
        _note("yolo_profiles_downgraded")
    if policy.get("yolo_armed") is True:
        _note("yolo_armed_cleared")
    workspace_root_raw = raw.get("workspace_root")
    if isinstance(workspace_root_raw, str) and workspace_root_raw.strip():
        _note("workspace_roots_cleared")
    mode = normalize_mode_value_fn(raw.get("mode"))
    if mode == "desktop":
        # Desktop mode is owner-only; see the mode endpoint gate.
        mode = "ask"
        _note("desktop_modes_downgraded")
    active_plan = normalize_plan_payload_fn(raw.get("active_plan"))
    if active_plan is not None and active_plan.get("status") in {"approved", "running"}:
        # An imported approval is not the importer's approval: plan
        # execution requires status=approved, so the plan returns to
        # draft and must be approved again in this session.
        active_plan = {
            **active_plan,
            "status": "draft",
            "approved_at": None,
            "approved_by": None,
            "approvals": {"approved_categories": []},
        }
        _note("plan_approvals_cleared")
    if raw.get("active_task") is not None:
        # A task claims execution in flight (with a compiled packet);
        # nothing is running for an imported session.
        _note("active_tasks_cleared")
    if raw.get("auto_state") is not None:
        # Auto state carries a root_path and approval record for a run
        # that does not exist in this deployment.
        _note("auto_states_cleared")
    if raw.get("run_stop") is not None:
        # A host-stop settlement describes processes on the exporting
        # host; it is not a fact about this deployment.
        _note("run_stops_cleared")
    if raw.get("plan_cancel") is not None:
        # A plan-cancel settlement describes an execution on the
        # exporting host; nothing is executing for an imported
        # session, so the fact must not travel with it.
        _note("plan_cancels_cleared")
    artifacts_raw = raw.get("artifacts")
    if artifacts_raw is None:
        artifacts_raw = []
    if not isinstance(artifacts_raw, list):
        return None
    # Legacy payloads predate tombstones: absent means none were kept,
    # never that evicted ids are known. A present non-list is malformed
    # input, refused like a non-list artifacts field.
    tombstones_raw = raw.get("artifact_tombstones")
    if tombstones_raw is None:
        tombstones_raw = []
    if not isinstance(tombstones_raw, list):
        return None
    # Identity/version survive the transfer; invalid or duplicate
    # records merge/drop under the same canonical rules as restore,
    # retention bounds an imported list like any other ingress, and
    # records trimmed here -- or replaying an evicted delivery the
    # payload tombstones -- do not resurrect.
    artifacts, artifact_tombstones = normalize_artifact_state(
        artifacts_raw,
        tombstones_raw,
    )
    route_options_raw = raw.get("route_options")
    route_options = bounded_route_options(route_options_raw)
    if route_options_raw is not None and route_options is None:
        _note("route_options_dropped")
    return PersistedSession(
        session_id=session_id,
        principal_id=principal_id,
        created_at=created_at,
        updated_at=updated_at,
        status="ok",
        decision=None,
        messages=messages,
        artifacts=artifacts,
        artifact_tombstones=artifact_tombstones,
        workspace_root=None,
        policy_profile=policy_profile,
        yolo_armed=False,
        yolo_armed_at=None,
        tools_state=normalize_tools_state_payload_fn(raw.get("tools_state")),
        route_options=route_options,
        mode=mode,
        active_plan=active_plan,
        active_task=None,
        auto_state=None,
        run_stop=None,
        plan_cancel=None,
    )


def _serialize_persisted_session(
    session: PersistedSession,
    *,
    normalize_policy_profile_fn: Callable[[object], str],
    normalize_mode_value_fn: Callable[[object], str],
    normalize_plan_payload_fn: Callable[[object], dict[str, JSONValue] | None],
    normalize_task_payload_fn: Callable[[object], dict[str, JSONValue] | None],
    normalize_auto_state_fn: Callable[[object], dict[str, JSONValue] | None],
) -> dict[str, JSONValue]:
    selected_model: dict[str, JSONValue] | None = None
    if session.model_provider and session.model_id:
        selected_model = {
            "provider": session.model_provider,
            "model": session.model_id,
        }
    chat_messages: list[dict[str, JSONValue]] = []
    workspace_messages: list[dict[str, JSONValue]] = []
    for item in session.messages:
        lane = _normalize_message_lane(item.get("lane"), default="chat")
        if lane == "workspace":
            workspace_messages.append(dict(item))
        else:
            chat_messages.append(dict(item))
    exported_artifacts, exported_tombstones = normalize_artifact_state(
        session.artifacts,
        session.artifact_tombstones,
    )
    payload: dict[str, JSONValue] = {
        "session_id": session.session_id,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "status": session.status,
        "messages": chat_messages,
        "workspace_messages": workspace_messages,
        "output": {
            "content": session.output_text,
            "updated_at": session.output_updated_at,
        },
        "files": list(session.files),
        "artifacts": exported_artifacts,
        "artifact_tombstones": exported_tombstones,
        "decision": dict(session.decision) if session.decision is not None else None,
        "selected_model": selected_model,
        "route_options": bounded_route_options(session.route_options),
        "title_override": session.title_override,
        "folder_id": session.folder_id,
        "workspace_root": session.workspace_root,
        "policy": {
            "profile": normalize_policy_profile_fn(session.policy_profile),
            "yolo_armed": bool(session.yolo_armed),
            "yolo_armed_at": session.yolo_armed_at,
        },
        "tools_state": bounded_tools_state(session.tools_state),
        "mode": normalize_mode_value_fn(session.mode),
        "active_plan": (
            normalize_plan_payload_fn(session.active_plan)
            if session.active_plan is not None
            else None
        ),
        "active_task": (
            normalize_task_payload_fn(session.active_task)
            if session.active_task is not None
            else None
        ),
        "auto_state": (
            normalize_auto_state_fn(session.auto_state) if session.auto_state is not None else None
        ),
        "run_stop": dict(session.run_stop) if session.run_stop is not None else None,
        "plan_cancel": dict(session.plan_cancel) if session.plan_cancel is not None else None,
    }
    return payload
