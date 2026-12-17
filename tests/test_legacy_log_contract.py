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


_LOGGER_NAMES = {"logger", "_log", "log", "logging"}


def _is_logger_name(name: str) -> bool:
    return name in _LOGGER_NAMES or name.endswith("_logger")


def _is_log_receiver(node: ast.expr) -> bool:
    """True for logger-shaped receivers only (not catalog/dialog/...)."""
    if isinstance(node, ast.Name):
        return _is_logger_name(node.id)
    if isinstance(node, ast.Attribute):
        return _is_logger_name(node.attr)
    if isinstance(node, ast.Subscript):
        # request.app["http_api_logger"]
        return (
            isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
            and _is_logger_name(node.slice.value)
        )
    if isinstance(node, ast.Call):
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        return name == "getLogger"
    return False


def _direct_log_violations(tree: ast.Module) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr in _LOG_METHODS and _is_log_receiver(node.func.value):
            lines.append(node.lineno)
    return lines


def _extra_violations(tree: ast.Module) -> list[int]:
    """Raw ``extra=`` only on log calls; other APIs may take ``extra``."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not any(kw.arg == "extra" for kw in node.keywords):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and _is_log_receiver(func.value):
            lines.append(node.lineno)
        elif isinstance(func, ast.Name) and func.id == "log_event":
            lines.append(node.lineno)
    return lines


def _is_sys_stderr(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "stderr"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _print_stderr_violations(tree: ast.Module) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "print":
            lines.append(node.lineno)
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in {"write", "writelines"}
            and _is_sys_stderr(node.func.value)
        ):
            lines.append(node.lineno)
    return lines


def _guard_violations(check) -> list[str]:
    violations: list[str] = []
    for path in _server_sources():
        if path == SERVER_ROOT / "observability.py":
            continue  # the contract implementation itself emits the record
        tree = ast.parse(path.read_text(encoding="utf-8"))
        violations.extend(f"{path.relative_to(SERVER_ROOT)}:{line}" for line in check(tree))
    return violations


def test_no_direct_logger_calls_under_server() -> None:
    assert _guard_violations(_direct_log_violations) == []


def test_no_raw_extra_payloads_under_server() -> None:
    assert _guard_violations(_extra_violations) == []


def _log_event_violations(tree: ast.Module) -> tuple[list[str], set[str]]:
    """Static/registered check for log_event, positional or keyword form."""
    violations: list[str] = []
    seen_events: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if name != "log_event":
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        event_node = node.args[2] if len(node.args) > 2 else keywords.get("event")
        message_node = node.args[3] if len(node.args) > 3 else keywords.get("message")
        if event_node is None or message_node is None:
            violations.append(f"{node.lineno}: log_event needs logger/level/event/message")
            continue
        if not (isinstance(event_node, ast.Constant) and isinstance(event_node.value, str)):
            violations.append(f"{node.lineno}: event code is not a static string")
        elif event_node.value not in EVENT_CODES:
            violations.append(f"{node.lineno}: unregistered event {event_node.value!r}")
        else:
            seen_events.add(event_node.value)
        if not (isinstance(message_node, ast.Constant) and isinstance(message_node.value, str)):
            violations.append(f"{node.lineno}: message is not a static string")
    return violations, seen_events


def test_log_event_call_sites_are_static_and_registered() -> None:
    violations: list[str] = []
    seen_events: set[str] = set()
    for path in _server_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found, seen = _log_event_violations(tree)
        violations.extend(f"{path.relative_to(SERVER_ROOT)}:{item}" for item in found)
        seen_events |= seen
    assert violations == []
    assert seen_events  # the guard actually observed call sites


@pytest.mark.parametrize(
    "source,expected_violations",
    [
        ("log_event(logger, 20, 'server.starting', 'x')", []),
        ("log_event(logger, 20, event='server.starting', message='x')", []),
        ("log_event(logger, 20, event=code, message='x')", ["event code"]),
        ("log_event(logger, 20, 'server.starting', message=f'{x}')", ["message"]),
        ("log_event(logger, 20, 'made.up', 'x')", ["unregistered"]),
        ("log_event(logger, 20)", ["needs logger"]),
    ],
)
def test_log_event_guard_keyword_form(source, expected_violations) -> None:
    violations, _seen = _log_event_violations(ast.parse(source))
    assert len(violations) == len(expected_violations)
    for fragment in expected_violations:
        assert any(fragment in item for item in violations)


def test_no_print_or_stderr_writes_under_server() -> None:
    assert _guard_violations(_print_stderr_violations) == []


@pytest.mark.parametrize(
    "source,check,expected",
    [
        # Logger-shaped receivers are caught in every spelling used here.
        ("logger.warning('x')", _direct_log_violations, [1]),
        ("_log.exception('x')", _direct_log_violations, [1]),
        ("api.logger.info('x')", _direct_log_violations, [1]),
        ("request.app['http_api_logger'].exception('x')", _direct_log_violations, [1]),
        ("logging.getLogger(__name__).error('x')", _direct_log_violations, [1]),
        # Names merely containing "log" are not loggers.
        ("catalog.info('x')", _direct_log_violations, []),
        ("dialog.error('x')", _direct_log_violations, []),
        ("login_service.warning('x')", _direct_log_violations, []),
        # extra= is banned on log calls, not on unrelated APIs.
        ("logger.info('x', extra={'a': 1})", _extra_violations, [1]),
        ("client.post(url, extra={'a': 1})", _extra_violations, []),
        # Writing to sys.stderr is banned; reading a child's stderr is not.
        ("sys.stderr.write('x')", _print_stderr_violations, [1]),
        ("process.stderr.read()", _print_stderr_violations, []),
        ("process.stderr.readline()", _print_stderr_violations, []),
    ],
)
def test_guard_precision(source, check, expected) -> None:
    assert check(ast.parse(source)) == expected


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
