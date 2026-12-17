"""E08 residual: no legacy log call sites remain under server/.

Class guard: every stdlib log record emitted from server/ goes through
``server.observability.log_event`` with a registered event code and a
static message. Direct ``logger.*`` / ``.exception`` calls, raw
``extra=`` payloads (principal ids, paths, error text) and free-text
interpolation into the message are exactly the leak class this closes,
so the guard is syntactic and covers future call sites too.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
from pathlib import Path

import pytest

from server.observability import EVENT_CODES, StructuredLogFormatter, log_event

SERVER_ROOT = Path(__file__).resolve().parents[1] / "server"
_LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "warn", "log"}
_SECRET = "SECRET-VALUE-9f27 /home/ki/private token=abc123 owner@example.com"


def _server_sources() -> list[Path]:
    return sorted(SERVER_ROOT.rglob("*.py"))


def _formatted(records) -> list[dict]:
    formatter = StructuredLogFormatter()
    return [json.loads(formatter.format(record)) for record in records]


def _assert_secret_absent(records) -> None:
    assert records, "expected at least one log record"
    serialized = json.dumps(_formatted(records))
    assert "SECRET-VALUE-9f27" not in serialized
    assert "/home/ki" not in serialized
    assert "abc123" not in serialized
    assert "owner@example.com" not in serialized
    # The record itself must be clean too: an external plain formatter
    # (external logging configuration) reads record attributes, not our
    # JSON payload.
    for record in records:
        assert record.exc_info is None
        assert "SECRET-VALUE-9f27" not in repr(vars(record))


def test_no_direct_logger_calls_under_server() -> None:
    violations: list[str] = []
    for path in _server_sources():
        if path == SERVER_ROOT / "observability.py":
            continue  # the contract implementation itself emits the record
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in _LOG_METHODS:
                continue
            receiver = ast.unparse(node.func.value).lower()
            if "log" in receiver:
                violations.append(f"{path.relative_to(SERVER_ROOT)}:{node.lineno}")
    assert violations == []


def test_no_raw_extra_payloads_under_server() -> None:
    violations: list[str] = []
    for path in _server_sources():
        if path == SERVER_ROOT / "observability.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and any(kw.arg == "extra" for kw in node.keywords):
                violations.append(f"{path.relative_to(SERVER_ROOT)}:{node.lineno}")
    assert violations == []


def test_log_event_call_sites_are_static_and_registered() -> None:
    violations: list[str] = []
    seen_events: set[str] = set()
    for path in _server_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name != "log_event":
                continue
            where = f"{path.relative_to(SERVER_ROOT)}:{node.lineno}"
            if len(node.args) < 4:
                violations.append(f"{where}: log_event needs logger/level/event/message")
                continue
            event_node, message_node = node.args[2], node.args[3]
            if not (isinstance(event_node, ast.Constant) and isinstance(event_node.value, str)):
                violations.append(f"{where}: event code is not a static string")
            elif event_node.value not in EVENT_CODES:
                violations.append(f"{where}: unregistered event {event_node.value!r}")
            else:
                seen_events.add(event_node.value)
            if not (isinstance(message_node, ast.Constant) and isinstance(message_node.value, str)):
                violations.append(f"{where}: message is not a static string")
    assert violations == []
    assert seen_events  # the guard actually observed call sites


def test_no_print_or_stderr_writes_under_server() -> None:
    violations: list[str] = []
    for path in _server_sources():
        if path == SERVER_ROOT / "observability.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                violations.append(f"{path.relative_to(SERVER_ROOT)}:{node.lineno}")
            if isinstance(node.func, ast.Attribute) and "stderr" in ast.unparse(node.func):
                violations.append(f"{path.relative_to(SERVER_ROOT)}:{node.lineno}")
    assert violations == []


def test_log_event_exc_instance_contributes_type_only(caplog) -> None:
    logger = logging.getLogger("test.legacy_log.exc")
    with caplog.at_level(logging.WARNING, logger="test.legacy_log.exc"):
        log_event(
            logger,
            logging.WARNING,
            "agent_provider.retirement_failed",
            "Agent retirement failed",
            component="agent_provider",
            state="failed",
            exc=RuntimeError(_SECRET),
        )
    _assert_secret_absent(caplog.records)
    payload = _formatted(caplog.records)[-1]
    assert payload["event"] == "agent_provider.retirement_failed"
    assert payload["exc_type"] == "RuntimeError"


def test_log_event_rejects_exc_and_exc_info_together() -> None:
    logger = logging.getLogger("test.legacy_log.both")
    with pytest.raises(ValueError, match="exc"):
        log_event(
            logger,
            logging.WARNING,
            "agent_provider.retirement_failed",
            "x",
            exc_info=True,
            exc=RuntimeError("boom"),
        )


def test_correlation_fields_keep_only_opaque_ids() -> None:
    from server.observability import correlation_fields

    assert correlation_fields(session_id="sess-1", run_id="run_2") == {
        "session_id": "sess-1",
        "run_id": "run_2",
    }
    assert correlation_fields(session_id="owner@example.com", run_id="/home/ki/run") == {}
    assert correlation_fields(session_id=None, run_id="") == {}
    assert correlation_fields() == {}


def test_agent_retirement_failure_log_has_no_exception_text(caplog) -> None:
    from server.agent_provider import ScopedAgentProvider

    provider = ScopedAgentProvider.__new__(ScopedAgentProvider)

    class _Task:
        def cancelled(self) -> bool:
            return False

        def exception(self) -> BaseException:
            return RuntimeError(_SECRET)

    task = _Task()
    provider._retirements = {task: object()}  # type: ignore[dict-item]
    with caplog.at_level(logging.ERROR, logger="SlavikAI.AgentProvider"):
        provider._retirement_done(task)  # type: ignore[arg-type]
    _assert_secret_absent(caplog.records)
    payload = _formatted(caplog.records)[-1]
    assert payload["event"] == "agent_provider.retirement_failed"
    assert payload["exc_type"] == "RuntimeError"


def test_settings_apply_failure_log_has_no_principal_or_error_text(caplog) -> None:
    from server.agent_provider import AgentApplyFailure, AgentScope
    from server.http.handlers.settings import _log_agent_apply_failures

    failure = AgentApplyFailure(
        scope=AgentScope(principal_id=_SECRET, session_id="sess-1"),
        error=RuntimeError(_SECRET),
    )
    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        _log_agent_apply_failures("embeddings", (failure,))
    _assert_secret_absent(caplog.records)
    payload = _formatted(caplog.records)[-1]
    assert payload["event"] == "settings.agent_apply_failed"
    assert payload["session_id"] == "sess-1"
    assert payload["exc_type"] == "RuntimeError"
    assert "principal_id" not in payload


def test_chat_cleanup_failure_log_drops_error_strings(caplog) -> None:
    from server.http.app import _close_chat_generations

    class _Registry:
        async def shutdown(self) -> tuple[str, ...]:
            return (_SECRET,)

    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        asyncio.run(_close_chat_generations({"chat_cancellation_registry": _Registry()}))  # type: ignore[arg-type]
    _assert_secret_absent(caplog.records)
    payload = _formatted(caplog.records)[-1]
    assert payload["event"] == "server.cleanup_failed"
    assert payload["component"] == "chat_cancellation"
