"""E08 structured log contract: formatter, sanitization, install."""

from __future__ import annotations

import io
import json
import logging

import pytest

from server.observability import (
    EVENT_CODES,
    StructuredLogFormatter,
    install_structured_logging,
    log_event,
    sanitize_message,
)


def _record(message: str = "hello", *, level: int = logging.WARNING, **extra: object):
    record = logging.LogRecord(
        name="SlavikAI.HttpAPI",
        level=level,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def _format(record: logging.LogRecord) -> dict:
    return json.loads(StructuredLogFormatter().format(record))


def test_registered_event_and_allowlisted_fields() -> None:
    payload = _format(
        _record(
            "denied",
            event="auth.access_denied",
            reason_code="unauthorized",
            component="auth",
            state="denied",
            run_id="run-123_ABC",
            session_id="sess42",
        )
    )
    assert payload["event"] == "auth.access_denied"
    assert payload["reason_code"] == "unauthorized"
    assert payload["component"] == "auth"
    assert payload["state"] == "denied"
    assert payload["run_id"] == "run-123_ABC"
    assert payload["session_id"] == "sess42"
    assert payload["level"] == "warning"
    assert payload["logger"] == "SlavikAI.HttpAPI"
    assert payload["message"] == "denied"
    assert payload["ts"].endswith("+00:00")


def test_legacy_record_without_event_is_honest_legacy() -> None:
    payload = _format(_record("plain old warning"))
    assert payload["event"] == "legacy"
    assert payload["message"] == "plain old warning"


@pytest.mark.parametrize(
    "raw_event",
    ["auth.made_up", "AUTH.ACCESS_DENIED", "has space", "", 42, None.__class__],
)
def test_unregistered_or_malformed_event_is_unknown_never_echoed(raw_event) -> None:
    payload = _format(_record("x", event=raw_event))
    assert payload["event"] == "unknown"


def test_non_allowlisted_extras_are_dropped() -> None:
    payload = _format(
        _record(
            "denied",
            event="auth.access_denied",
            principal_id="principal-1",
            email="owner@example.com",
            remote="203.0.113.7",
            path="/ui/api/settings",
            settings_snapshot={"api_token": "sk-secret"},
            reason="raw failure text",
            error="boom",
        )
    )
    serialized = json.dumps(payload)
    for forbidden in (
        "principal-1",
        "owner@example.com",
        "203.0.113.7",
        "settings_snapshot",
        "sk-secret",
        "raw failure text",
    ):
        assert forbidden not in serialized


@pytest.mark.parametrize(
    "field,value",
    [
        ("reason_code", "Has Spaces And CAPS"),
        ("reason_code", "/home/ki/secret"),
        ("state", "ok; rm -rf"),
        ("component", "a" * 65),
        ("run_id", "owner@example.com"),
        ("session_id", "/tmp/session"),
        ("run_id", ""),
        ("session_id", 123),
    ],
)
def test_invalid_structured_field_values_are_omitted(field, value) -> None:
    payload = _format(_record("x", event="auth.access_denied", **{field: value}))
    assert field not in payload


@pytest.mark.parametrize(
    "message,forbidden",
    [
        ("login failed for owner@example.com", "owner@example.com"),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
        ("token=sk-live-12345 rejected", "sk-live-12345"),
        ("password: hunter2", "hunter2"),
        ("api_key = AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
        ("loaded /home/ki/Project/Slavikai/.env", "/home/ki"),
        ("wrote ~/screenshots/shot.png", "~/screenshots"),
        (r"failed C:\Users\ki\secret.txt", r"C:\Users"),
        ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart", "eyJhbGci"),
    ],
)
def test_message_sanitization_redacts_secrets_and_paths(message, forbidden) -> None:
    payload = _format(_record(message))
    assert forbidden not in payload["message"]


def test_message_sanitization_keeps_ordinary_text() -> None:
    text = "workspace execution unavailable at startup; retry scheduled"
    assert sanitize_message(text) == text


def test_exception_contributes_type_only() -> None:
    try:
        raise RuntimeError("failed reading /home/ki/secret token=abc123")
    except RuntimeError:
        import sys

        record = _record("probe failed", event="diagnostics.probe_unknown")
        record.exc_info = sys.exc_info()
    payload = _format(record)
    assert payload["exc_type"] == "RuntimeError"
    assert "secret" not in json.dumps(payload)
    assert "abc123" not in json.dumps(payload)


def test_log_event_rejects_unregistered_code_and_unknown_field() -> None:
    logger = logging.getLogger("test.observability")
    with pytest.raises(ValueError, match="unregistered"):
        log_event(logger, logging.WARNING, "auth.nope", "x")
    with pytest.raises(ValueError, match="allowlist"):
        log_event(
            logger,
            logging.WARNING,
            "auth.access_denied",
            "x",
            principal_id="p1",  # type: ignore[call-arg]
        )


def test_log_event_emits_contract_record(caplog) -> None:
    logger = logging.getLogger("test.observability.emit")
    with caplog.at_level(logging.WARNING, logger="test.observability.emit"):
        log_event(
            logger,
            logging.WARNING,
            "auth.access_denied",
            "access denied",
            reason_code="unauthorized",
            session_id="sess-1",
        )
    payload = _format(caplog.records[-1])
    assert payload["event"] == "auth.access_denied"
    assert payload["reason_code"] == "unauthorized"
    assert payload["session_id"] == "sess-1"


def test_event_codes_are_stable_machine_codes() -> None:
    import re

    pattern = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
    assert EVENT_CODES
    for code in EVENT_CODES:
        assert pattern.match(code), code


@pytest.fixture()
def fake_root():
    root = logging.Logger("test.observability.root")
    root.setLevel(logging.WARNING)
    access = logging.getLogger("aiohttp.access")
    saved_access_level = access.level
    access.setLevel(logging.NOTSET)
    yield root, access
    access.setLevel(saved_access_level)


def test_install_is_idempotent_and_writes_json_lines(fake_root) -> None:
    root, access = fake_root
    stream = io.StringIO()
    assert install_structured_logging(stream, root=root) is True
    assert install_structured_logging(stream, root=root) is True
    assert len(root.handlers) == 1
    assert root.level == logging.INFO
    assert access.level == logging.WARNING
    logger = logging.Logger("SlavikAI.HttpAPI")
    logger.parent = root
    logger.warning("denied", extra={"event": "auth.access_denied", "reason_code": "unauthorized"})
    lines = [line for line in stream.getvalue().splitlines() if line]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "auth.access_denied"


def test_install_respects_external_configuration(fake_root) -> None:
    root, _access = fake_root
    external = logging.StreamHandler(io.StringIO())
    root.addHandler(external)
    assert install_structured_logging(io.StringIO(), root=root) is False
    assert root.handlers == [external]


def test_install_respects_explicit_root_level(fake_root) -> None:
    root, _access = fake_root
    root.setLevel(logging.ERROR)
    assert install_structured_logging(io.StringIO(), root=root) is True
    assert root.level == logging.ERROR


def test_log_event_exc_info_sanitized_at_record_for_external_handler() -> None:
    """DOT P2 2026-12-14: raw exc_info must not reach any handler.

    With external logging configuration our JSON formatter is not
    installed; a plain external formatter must still be unable to
    write the traceback or exception text.
    """
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger = logging.getLogger("test.observability.external")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.WARNING)
    try:
        raise RuntimeError("failed reading /home/ki/secret token=abc123")
    except RuntimeError:
        log_event(
            logger,
            logging.WARNING,
            "diagnostics.probe_unknown",
            "probe failed",
            component="workspace_execution",
            state="unknown",
            reason_code="probe_failed",
            exc_info=True,
        )
    output = stream.getvalue()
    assert "probe failed" in output
    assert "Traceback" not in output
    assert "RuntimeError" not in output
    assert "secret" not in output
    assert "abc123" not in output


def test_formatter_reads_allowlisted_exc_type_and_drops_malformed() -> None:
    payload = _format(
        _record("probe failed", event="diagnostics.probe_unknown", exc_type="ValueError")
    )
    assert payload["exc_type"] == "ValueError"
    payload = _format(
        _record(
            "probe failed",
            event="diagnostics.probe_unknown",
            exc_type="ValueError: /home/ki/secret",
        )
    )
    assert "exc_type" not in payload
    assert "secret" not in json.dumps(payload)
