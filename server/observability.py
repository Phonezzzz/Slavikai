"""Structured log contract for Interaction surfaces (E08).

One JSON object per line: ``ts``, ``level``, ``logger``, ``event``,
``message`` plus allowlisted structured fields. The contract mirrors
the /healthz and diagnostics style: only stable machine codes leave
the process in structured fields.

Rules:

- ``event`` is a registered stable code (``EVENT_CODES``). A record
  without an event code is legacy free-text logging and is reported
  honestly as ``event="legacy"``; a present but unregistered or
  malformed code is ``event="unknown"``, never echoed back. No call
  site under ``server/`` emits legacy records any more (guarded by
  ``tests/test_legacy_log_contract.py``); ``legacy`` now covers only
  records from outside ``server/`` (core/llm/tools, third-party
  libraries such as aiohttp) that reach the same handler.
- Structured fields are allowlisted (``component``, ``state``,
  ``reason_code``, ``run_id``, ``session_id``) and validated:
  machine codes for the first three, opaque ids for correlation.
  Everything else attached via ``extra=`` (principal ids, emails,
  remote addresses, paths, snapshots, raw error text) is dropped,
  not serialized.
- Correlation ids (``run_id``/``session_id``) are opaque runtime
  identifiers, not principal identity: they name a unit of work for
  log joining and carry no who. ``principal_id`` is deliberately not
  allowlisted, so identity never enters the log stream through this
  contract.
- ``message`` is free text and is sanitized best-effort for obvious
  secrets (emails, bearer/token/password assignments, JWTs) and
  absolute paths. That is a safety net for legacy call sites, not a
  guarantee: new Interaction call sites must keep messages static
  and put facts in validated structured fields. The message is
  bounded (``MAX_LOG_MESSAGE_CHARS``): a legacy record carrying a
  provider error body or a long opaque token must not produce an
  unbounded log line or stall the logging call in the sanitizer --
  the email pattern backtracks quadratically on a long token
  without ``@``, so the bound is applied before any regex runs and
  the pattern itself carries RFC-sized quantifier limits.
- Exceptions contribute only ``exc_type`` (the class name); the
  exception message and traceback (which embed paths and argument
  values) are not serialized. ``log_event`` sanitizes at the record:
  it attaches the allowlisted ``exc_type`` and never raw
  ``exc_info``, so an external handler with a plain formatter (when
  external logging configuration wins and our JSON formatter is not
  installed) cannot write the traceback either.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import IO, TypedDict

EVENT_CODES = frozenset(
    {
        "agent_provider.release_failed",
        "agent_provider.retirement_failed",
        "agent_provider.shutdown_deferred",
        "auth.access_denied",
        "auth.assertion_rejected",
        "auth.verification_failed",
        "automation.approval_granted",
        "browser_state.projection_failed",
        "chat.approval_pause_unbound",
        "chat.computer_activity_publish_failed",
        "chat.live_stream_failed",
        "chat.provider_close_failed",
        "chat.regeneration_acceptance_unconfirmed",
        "chat.resume_publication_failed",
        "chat.run_recovery_unconfirmed",
        "chat.send_failed",
        "chat.stop_settlement_late",
        "chat.stop_unconfirmed",
        "chat.stream_worker_failed",
        "decision.expiry_publication_failed",
        "decision.memory_save_failed",
        "decision.pause_rejection_failed",
        "diagnostics.probe_unknown",
        "host_bridge.not_configured",
        "host_bridge.read_failed",
        "host_bridge.read_malformed",
        "host_bridge.stop_failed",
        "server.cleanup_failed",
        "server.connection_limit",
        "server.connected_executor_config_validated",
        "server.connected_executor_config_invalid",
        "server.destructive_reset_enabled",
        "server.effects_disabled",
        "server.request_head_timeout",
        "server.env_loaded",
        "server.env_migration_failed",
        "server.env_missing",
        "server.starting",
        "session.context_failed",
        "session.decision_persistence_failed",
        "session.memory_confirmation_failed",
        "session.model_resolution_failed",
        "session.notice_failed",
        "session.summary_failed",
        "settings.agent_apply_failed",
        "ui.activity_publish_failed",
        "ui.assets_missing",
        "ui_hub.event_buffering_failed",
        "ui_hub.event_delivery_failed",
        "ui_session_storage.schema_reset",
        "workflow.plan_publication_failed",
        "workflow.sync_drain_failed",
        "workspace.execution_unavailable",
        "workspace.files_unavailable",
        "workspace.process_registry_unavailable",
        "workspace.tree_truncated",
        "workspace_process.stop_failed",
    }
)

_CODE_PATTERN = re.compile(r"^[a-z0-9_]{1,64}$")
_EXC_TYPE_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_OPAQUE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

_CODE_FIELDS = ("component", "state", "reason_code")
_ID_FIELDS = ("run_id", "session_id")
ALLOWED_FIELDS = frozenset(_CODE_FIELDS + _ID_FIELDS)

# Address/domain size limits double as backtracking bounds: with
# unbounded quantifiers the email pattern is quadratic on a long
# token that never reaches ``@`` (measured: 16k chars = 243 ms in
# the formatter, 100k did not finish in 30 s).
_EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]{1,320}@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,63}")
MAX_LOG_MESSAGE_CHARS = 2048
MAX_LOG_LOGGER_CHARS = 128
MAX_LOG_LEVEL_CHARS = 32
_TRUNCATED_MARKER = " [truncated]"
_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+\S+")
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(token|secret|password|passwd|api[_-]?key|authorization|cookie)\b"
    r"(\s*[:=]\s*|\s+)\S+"
)
_JWT_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_UNIX_PATH_PATTERN = re.compile(
    r"(?<![\w.-])/(?:home|root|tmp|var|etc|usr|opt|srv|mnt|media|proc|sys|run)"
    r"(?:/[^\s\"'`,;:)\]]*)?"
)
_WINDOWS_PATH_PATTERN = re.compile(r"\b[A-Za-z]:\\[^\s\"'`,;:)\]]*")
_HOME_PATH_PATTERN = re.compile(r"(?<![\w.-])~/[^\s\"'`,;:)\]]*")


def sanitize_message(message: str) -> str:
    """Best-effort redaction of obvious secrets and paths in free text.

    Bounded before any regex runs: an overlong message is cut at
    the last word boundary inside the cap (a single huge token --
    exactly the shape that stalls the sanitizer and may itself be
    a credential -- is dropped whole rather than partially
    echoed) and marked ``[truncated]``.
    """
    truncated = len(message) > MAX_LOG_MESSAGE_CHARS
    if truncated:
        head = message[: MAX_LOG_MESSAGE_CHARS - len(_TRUNCATED_MARKER)]
        cut = max(head.rfind(" "), head.rfind("\n"), head.rfind("\t"))
        message = head[:cut] if cut > 0 else ""
    text = _JWT_PATTERN.sub("[redacted]", message)
    text = _BEARER_PATTERN.sub("Bearer [redacted]", text)
    text = _SECRET_ASSIGNMENT_PATTERN.sub(r"\1=[redacted]", text)
    text = _EMAIL_PATTERN.sub("[redacted]", text)
    text = _WINDOWS_PATH_PATTERN.sub("[path]", text)
    text = _UNIX_PATH_PATTERN.sub("[path]", text)
    text = _HOME_PATH_PATTERN.sub("[path]", text)
    if truncated:
        text = f"{text}{_TRUNCATED_MARKER}" if text else _TRUNCATED_MARKER.strip()
    return text


def _validated_event(record: logging.LogRecord) -> str:
    raw = getattr(record, "event", None)
    if raw is None:
        return "legacy"
    if isinstance(raw, str) and raw in EVENT_CODES:
        return raw
    return "unknown"


class StructuredLogFormatter(logging.Formatter):
    """JSON-lines formatter enforcing the allowlist contract."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname[:MAX_LOG_LEVEL_CHARS].lower(),
            "logger": record.name[:MAX_LOG_LOGGER_CHARS],
            "event": _validated_event(record),
            "message": sanitize_message(record.getMessage()),
        }
        for field in _CODE_FIELDS:
            value = getattr(record, field, None)
            if isinstance(value, str) and _CODE_PATTERN.fullmatch(value):
                payload[field] = value
        for field in _ID_FIELDS:
            value = getattr(record, field, None)
            if isinstance(value, str) and _OPAQUE_ID_PATTERN.fullmatch(value):
                payload[field] = value
        exc_type = getattr(record, "exc_type", None)
        if isinstance(exc_type, str) and _EXC_TYPE_PATTERN.fullmatch(exc_type):
            payload["exc_type"] = exc_type
        elif record.exc_info and record.exc_info[0] is not None:
            # Legacy records that still carry raw exc_info: the type
            # name only, never the message or traceback.
            payload["exc_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def is_opaque_id(value: object) -> bool:
    """True when ``value`` may travel as a run/session correlation id.

    Dynamic ids that fail this shape are omitted from the record by
    the caller instead of raising inside an error path.
    """
    return isinstance(value, str) and _OPAQUE_ID_PATTERN.fullmatch(value) is not None


class CorrelationFields(TypedDict, total=False):
    """The only keys ``correlation_fields`` may produce."""

    session_id: str
    run_id: str


def correlation_fields(*, session_id: object = None, run_id: object = None) -> CorrelationFields:
    """Allowlisted correlation fields for dynamic ids, or nothing.

    Session/run ids arrive from payloads and stored state, so they are
    not trusted to be opaque: an id shaped like an email or a path is
    dropped here instead of raising inside an error path or entering
    the record. Spread into ``log_event(..., **correlation_fields(...))``.
    """
    fields = CorrelationFields()
    if isinstance(session_id, str) and is_opaque_id(session_id):
        fields["session_id"] = session_id
    if isinstance(run_id, str) and is_opaque_id(run_id):
        fields["run_id"] = run_id
    return fields


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str,
    *,
    exc_info: bool = False,
    exc: BaseException | None = None,
    **fields: str,
) -> None:
    """Emit one contract-conforming record; programmer errors raise.

    An unregistered event code or a non-allowlisted field is a bug at
    the call site, so it fails loudly in development instead of
    silently degrading to ``unknown``/dropped in production logs.
    """
    if event not in EVENT_CODES:
        raise ValueError(f"unregistered log event code: {event!r}")
    if exc is not None and exc_info:
        raise ValueError("log_event exc and exc_info are mutually exclusive")
    unknown_fields = set(fields) - ALLOWED_FIELDS
    if unknown_fields:
        raise ValueError(f"log fields not in allowlist: {sorted(unknown_fields)}")
    # Values are validated at the record too, not only in our
    # formatter: with external logging configuration a plain
    # formatter may print extra fields, so a path/email/free-text
    # value must fail loudly at the call site instead of entering
    # the record (same class as raw exc_info, DOT P2 2026-12-14).
    # Callers with dynamic values sanitize them to a stable code
    # first (e.g. ``stable_bridge_error_code``).
    for name, value in fields.items():
        pattern = _CODE_PATTERN if name in _CODE_FIELDS else _OPAQUE_ID_PATTERN
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise ValueError(f"log field {name!r} value is not a stable code: {value!r}")
    extra: dict[str, str] = {"event": event, **fields}
    if exc is not None:
        # A captured exception object (task.exception(), a stored apply
        # failure): only its type name may enter the record, exactly
        # like the exc_info path below. A class name that is not a
        # plain identifier is omitted rather than echoed.
        exc_name = type(exc).__name__
        if _EXC_TYPE_PATTERN.fullmatch(exc_name):
            extra["exc_type"] = exc_name
    if exc_info:
        # Sanitize at the record, not only in our formatter: with an
        # external handler the JSON formatter may not be installed,
        # and raw exc_info would let a plain formatter write the
        # traceback and exception text (DOT P2 2026-12-14).
        current = sys.exc_info()[0]
        if current is not None:
            extra["exc_type"] = current.__name__
    logger.log(level, message, extra=extra)


_HANDLER_MARKER = "_slavikai_structured_log_handler"


def install_structured_logging(
    stream: IO[str] | None = None, *, root: logging.Logger | None = None
) -> bool:
    """Install the JSON-lines handler on the root logger, once.

    External logging configuration wins: if the root logger already
    has handlers that are not ours, nothing is changed and ``False``
    is returned. If our handler is already installed, this is a
    no-op returning ``True``.

    When we do install, the root level is raised from the stdlib
    default (WARNING) to INFO so contract events are visible; an
    explicitly set non-default level is respected. aiohttp's access
    logger is pinned to WARNING when unset, preserving its previous
    effective suppression (it was below the old root WARNING level),
    so startup/health polling does not flood the structured stream.
    """
    if root is None:
        root = logging.getLogger()
    for handler in root.handlers:
        if getattr(handler, _HANDLER_MARKER, False):
            return True
    if root.handlers:
        return False
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(StructuredLogFormatter())
    setattr(handler, _HANDLER_MARKER, True)
    root.addHandler(handler)
    if root.level == logging.WARNING:
        root.setLevel(logging.INFO)
    access_logger = logging.getLogger("aiohttp.access")
    if access_logger.level == logging.NOTSET:
        access_logger.setLevel(logging.WARNING)
    return True
