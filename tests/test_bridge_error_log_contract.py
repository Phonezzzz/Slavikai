"""E08 residual: bridge error codes are stable codes; host read logs structured.

The daemon's wire error code is an arbitrary string from the socket.
Before this slice it was republished verbatim in diagnostics /
target-state / run_stop payloads and interpolated, together with the
exception text (socket paths, daemon message), into legacy log lines
-- so an external plain formatter could write paths/tracebacks and a
hostile or broken daemon could inject arbitrary text (including
newlines) into the owner diagnostics payload and the log stream,
breaking the E08 stable-codes contract.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
from pathlib import Path

import pytest

from host_bridge import client
from host_bridge.client import BridgeClientError
from host_bridge.protocol import PROTOCOL_VERSION
from server.bridge_client import BridgeCallResult
from server.http.common.browser_state import BrowserStateReader
from server.http.common.desktop_health import DesktopHealthReader
from server.http.common.host_diag import HostDiagReader
from server.http.common.host_processes import HostProcessesReader
from server.http.common.run_stop import RunStopCaller
from server.observability import StructuredLogFormatter, log_event

HOSTILE_CODE = "/home/ki/secret token=abc123\ninjected log line"
SECRET_MESSAGE = "failed reading /home/ki/secret token=abc123"


def _serve_once(socket_path: Path, response: bytes) -> threading.Thread:
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)

    def run() -> None:
        try:
            conn, _ = server.accept()
            with conn:
                conn.settimeout(5.0)
                conn.makefile("rb").readline(65538)
                conn.sendall(response)
        finally:
            server.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def _error_frame(code: object, message: object = "nope") -> bytes:
    payload = {
        "version": PROTOCOL_VERSION,
        "request_id": "req-1",
        "ok": False,
        "error": {"code": code, "message": message},
    }
    return (json.dumps(payload) + "\n").encode()


@pytest.mark.parametrize(
    "raw_code",
    [HOSTILE_CODE, "Has Caps", "a" * 65, "", "9lives", "with-dash", 42, None],
)
def test_client_maps_unstable_wire_error_code_to_bridge_error(
    tmp_path: Path, raw_code: object
) -> None:
    socket_path = tmp_path / "fake.sock"
    thread = _serve_once(socket_path, _error_frame(raw_code))
    with pytest.raises(BridgeClientError) as excinfo:
        client.call(socket_path, "bridge.ping", request_id="req-1")
    assert excinfo.value.code == "bridge_error"
    thread.join(timeout=2.0)


def test_client_keeps_stable_wire_error_code(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    thread = _serve_once(socket_path, _error_frame("principal_required"))
    with pytest.raises(BridgeClientError) as excinfo:
        client.call(socket_path, "bridge.ping", request_id="req-1")
    assert excinfo.value.code == "principal_required"
    thread.join(timeout=2.0)


class _ErrorBridge:
    """BridgeClient stand-in raising a fixed error (or OSError)."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    async def acall(self, capability: str, **kwargs: object) -> BridgeCallResult:
        raise self._error


class _ResultBridge:
    def __init__(self, result: dict[str, object]) -> None:
        self._result = result

    async def acall(self, capability: str, **kwargs: object) -> BridgeCallResult:
        return BridgeCallResult(result=self._result, record_seq=None, outcome="not_recorded")


def _formatted_records(caplog: pytest.LogCaptureFixture) -> list[dict]:
    formatter = StructuredLogFormatter()
    return [json.loads(formatter.format(record)) for record in caplog.records]


def _assert_no_secret(caplog: pytest.LogCaptureFixture) -> None:
    for record in caplog.records:
        # The record itself must be safe for an external plain
        # formatter: no raw exc_info, no secret in the message.
        assert record.exc_info is None
        assert "secret" not in record.getMessage()
        assert "abc123" not in record.getMessage()
        assert "/home/ki" not in record.getMessage()
    serialized = json.dumps(_formatted_records(caplog))
    assert "secret" not in serialized
    assert "abc123" not in serialized
    assert "/home/ki" not in serialized


def test_host_processes_hostile_code_is_stable_and_log_structured(caplog) -> None:
    reader = HostProcessesReader(
        _ErrorBridge(BridgeClientError(HOSTILE_CODE, SECRET_MESSAGE))  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        outcome = asyncio.run(reader.read(principal_id="owner"))
    payload = outcome.to_payload()
    assert payload["state"] == "unknown"
    assert payload["error"] == "bridge_error"
    _assert_no_secret(caplog)
    events = [r for r in _formatted_records(caplog) if r["event"] != "legacy"]
    assert events and events[-1]["reason_code"] == "bridge_error"


def test_host_diag_transport_log_has_no_socket_path(caplog) -> None:
    reader = HostDiagReader(
        _ErrorBridge(OSError(2, "No such file", "/run/user/1000/secret.sock"))  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        payload = asyncio.run(reader.read(principal_id="owner"))
    for section in payload.values():
        assert section["state"] == "unknown"
        assert section["error"] == "transport"
    _assert_no_secret(caplog)
    assert "secret.sock" not in json.dumps(_formatted_records(caplog))


def test_desktop_health_malformed_log_is_structured(caplog, monkeypatch) -> None:
    def boom(result: object) -> object:
        raise RuntimeError(SECRET_MESSAGE)

    monkeypatch.setattr("server.http.common.desktop_health.interpret_desktop_health", boom)
    reader = DesktopHealthReader(_ResultBridge({}))  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        outcome = asyncio.run(reader.read())
    assert outcome.to_payload()["state"] == "unknown"
    _assert_no_secret(caplog)
    events = [r for r in _formatted_records(caplog) if r["event"] != "legacy"]
    assert events and events[-1]["reason_code"] == "malformed_result"


def test_run_stop_hostile_code_is_stable_and_log_structured(caplog) -> None:
    caller = RunStopCaller(
        _ErrorBridge(BridgeClientError(HOSTILE_CODE, SECRET_MESSAGE))  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        outcome = asyncio.run(caller.stop(principal_id="owner", run_id="run-1"))
    assert outcome.error == "bridge_error"
    assert outcome.unconfirmed is True
    _assert_no_secret(caplog)
    events = [r for r in _formatted_records(caplog) if r["event"] != "legacy"]
    assert events and events[-1]["run_id"] == "run-1"


def test_browser_state_projection_failure_log_is_structured(caplog, monkeypatch) -> None:
    def boom(principal_id: str) -> object:
        raise RuntimeError(SECRET_MESSAGE)

    monkeypatch.setattr("server.http.common.browser_state.browser_state_snapshot", boom)
    reader = BrowserStateReader()
    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        payload = reader.read(principal_id="owner", profile_class="owner")
    assert payload["state"] == "unknown"
    _assert_no_secret(caplog)
    events = [r for r in _formatted_records(caplog) if r["event"] != "legacy"]
    assert events and events[-1]["exc_type"] == "RuntimeError"


def test_log_event_rejects_invalid_field_values() -> None:
    logger = logging.getLogger("test.bridge_error_log_contract")
    with pytest.raises(ValueError, match="reason_code"):
        log_event(
            logger,
            logging.WARNING,
            "auth.access_denied",
            "x",
            reason_code="/home/ki/secret",
        )
    with pytest.raises(ValueError, match="run_id"):
        log_event(
            logger,
            logging.WARNING,
            "auth.access_denied",
            "x",
            run_id="owner@example.com",
        )


@pytest.mark.parametrize(
    "raw_code",
    ["totally_new_code", "principal_required\n", "totally_new_code\n"],
)
def test_client_maps_unregistered_wire_error_code_to_bridge_error(
    tmp_path: Path, raw_code: str
) -> None:
    # DOT P2 #455: shape alone is not registration. A formally valid
    # snake_case string the protocol never registered -- and a
    # registered code with a trailing newline, which ``$`` used to
    # let through -- must collapse at the wire boundary.
    socket_path = tmp_path / "fake.sock"
    thread = _serve_once(socket_path, _error_frame(raw_code))
    with pytest.raises(BridgeClientError) as excinfo:
        client.call(socket_path, "bridge.ping", request_id="req-1")
    assert excinfo.value.code == "bridge_error"
    thread.join(timeout=2.0)


def test_run_stop_unregistered_code_is_unknown_not_refused(caplog) -> None:
    # An unregistered STOP error proves nothing about whether the
    # tree was stopped: unknown outcome, never a confirmed refusal.
    caller = RunStopCaller(
        _ErrorBridge(BridgeClientError("totally_new_code", SECRET_MESSAGE))  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        outcome = asyncio.run(caller.stop(principal_id="owner", run_id="run-1"))
    assert outcome.error == "bridge_error"
    assert outcome.reason == "unknown_outcome"
    assert outcome.settled is False
    assert outcome.unconfirmed is True
    events = [r for r in _formatted_records(caplog) if r["event"] != "legacy"]
    assert events and events[-1]["reason_code"] == "bridge_error"


def test_host_processes_unregistered_code_collapses_in_payload_and_log(caplog) -> None:
    reader = HostProcessesReader(
        _ErrorBridge(BridgeClientError("totally_new_code", SECRET_MESSAGE))  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
        outcome = asyncio.run(reader.read(principal_id="owner"))
    payload = outcome.to_payload()
    assert payload["state"] == "unknown"
    assert payload["error"] == "bridge_error"
    events = [r for r in _formatted_records(caplog) if r["event"] != "legacy"]
    assert events and events[-1]["reason_code"] == "bridge_error"


def test_log_event_rejects_trailing_newline_reason_code() -> None:
    logger = logging.getLogger("test.bridge_error_log_contract")
    with pytest.raises(ValueError, match="reason_code"):
        log_event(
            logger,
            logging.WARNING,
            "auth.access_denied",
            "x",
            reason_code="bridge_error\n",
        )
