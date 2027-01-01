"""Model-facing workspace process tools over ``WorkspaceProcessRegistry``.

E04-T05 slice 2. ``workspace_run`` in detached mode launches a validated
workspace script, returns the stable ``process_id`` (never a raw PID or engine
identity) and records a ``RunProcessRef`` in the RunState ``processes`` record.
``workspace_poll`` and ``workspace_log`` return bounded UTF-8 views by byte
offsets; ``workspace_kill`` is idempotent for terminal records.

Authorization and approval stay with the existing policy and ``ToolGateway``:
these handlers add no permission checks of their own. The trusted
``ProcessCaller`` is derived only from ``ToolRequest.capture`` (the run's
``CaptureBinding``); tool arguments cannot set ``principal_id`` or ``run_id``.

Frame budget: each stream returns at most ``MAX_LOG_BYTES`` (2048) raw bytes.
Worst-case JSON escaping is 6 bytes per byte, so ``workspace_poll`` (two
streams) stays below ``MAX_RESPONSE_BYTES`` (32768) for the whole tool result.
"""

from __future__ import annotations

import json
from typing import Final

from core.workspace_process_registry import (
    ProcessCaller,
    ProcessLogFragment,
    ProcessRegistryError,
    ProcessSpawnUnconfirmed,
    WorkspaceProcessRegistry,
)
from core.workspace_process_service import WorkspaceProcessService
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.tool_capture import MAX_CAPTURE_BYTES, ToolCaptureContext

DEFAULT_MAX_LOG_BYTES: Final = 2048
MAX_LOG_BYTES: Final = 2048
MAX_RESPONSE_BYTES: Final = 32768

_LIMITS: Final[dict[str, JSONValue]] = {
    "max_log_bytes": MAX_LOG_BYTES,
    "max_response_bytes": MAX_RESPONSE_BYTES,
}

_REASON_MESSAGES: Final[dict[str, str]] = {
    "process_not_found": "Процесс не найден.",
    "process_unavailable": "Бэкенд процессов недоступен; состояние не подтверждено.",
    "too_many_processes": "Превышен лимит активных процессов.",
    "process_registry_full": "Реестр процессов переполнен.",
    "invalid_process_request": "Некорректный запрос к реестру процессов.",
    "process_spawn_rejected": "Запуск процесса отклонён бэкендом.",
    "process_spawn_unconfirmed": "Запуск процесса не подтверждён.",
    "process_kill_unconfirmed": "Остановка процесса не подтверждена.",
    "offset_out_of_range": "Смещение вывода больше доступного объёма.",
    "process_log_invalid": "Журнал процесса недоступен.",
    "process_registry_corrupt": "Запись реестра процессов повреждена.",
    "process_reference_store_unsupported": "Хранилище прогона не умеет писать привязку процесса.",
    "process_run_binding_failed": "Процесс запущен, но привязка к прогону не записана.",
    "process_registry_error": "Ошибка реестра процессов.",
    "workspace_process_registry_unavailable": "Реестр процессов недоступен.",
    "trusted_run_context_required": "Требуется доверенный контекст запущенного прогона.",
    "invalid_max_bytes": "Параметр max_bytes должен быть целым в пределах лимита.",
    "invalid_offset": "Смещение должно быть неотрицательным целым.",
    "invalid_process_id": "Не указан корректный process_id.",
    "invalid_stream": "Поток должен быть stdout или stderr.",
    "invalid_result_id": "Не указан корректный result_id.",
    "result_not_found": "Сохранённый результат не найден в этом прогоне.",
    "ambiguous_result_selector": "Укажите ровно один из process_id и result_id.",
}


def _failure(
    reason_code: str,
    *,
    data: dict[str, JSONValue] | None = None,
    execution_started: bool | None = False,
) -> ToolResult:
    meta: dict[str, JSONValue] = {"reason_code": reason_code}
    if execution_started is not None:
        meta["execution_started"] = execution_started
    return ToolResult.failure(
        _REASON_MESSAGES.get(reason_code, "Ошибка инструмента процессов."),
        meta=meta,
        data=data or {},
    )


def trusted_context_failure() -> ToolResult:
    return _failure("trusted_run_context_required")


def _trusted_caller(request: ToolRequest) -> ProcessCaller | None:
    capture = request.capture
    if not isinstance(capture, ToolCaptureContext):
        return None
    run = capture.binding.run
    return ProcessCaller(run.scope.principal_id, run.task_run_id)


def failure_from_registry(exc: ProcessRegistryError) -> ToolResult:
    raw_code = getattr(exc, "code", None)
    code = (
        raw_code
        if isinstance(raw_code, str) and raw_code in _REASON_MESSAGES
        else "process_registry_error"
    )
    data: dict[str, JSONValue] = {}
    if exc.process_id is not None:
        data["process_id"] = exc.process_id
    execution_started: bool | None = False
    if isinstance(exc, ProcessSpawnUnconfirmed):
        execution_started = None
    return _failure(code, data=data, execution_started=execution_started)


def detached_run_success(record: object) -> ToolResult:
    process_id = getattr(record, "process_id", None)
    state = getattr(record, "state", None)
    started_at = getattr(record, "started_at", None)
    created_at = getattr(record, "created_at", None)
    if not isinstance(process_id, str) or not isinstance(state, str):
        return _failure("process_spawn_unconfirmed", execution_started=None)
    data: dict[str, JSONValue] = {
        "process_id": process_id,
        "state": state,
        "started_at": started_at if isinstance(started_at, str) else created_at,
    }
    return ToolResult.success(data, meta={"execution_started": True})


def _parse_process_id(request: ToolRequest) -> str | None:
    value = request.args.get("process_id")
    if not isinstance(value, str) or not value or len(value) > 128 or "\x00" in value:
        return None
    return value


def _parse_offset(request: ToolRequest, key: str) -> int | None:
    value = request.args.get(key, 0)
    if type(value) is not int or value < 0:
        return None
    return value


def _parse_max_bytes(request: ToolRequest) -> int | None:
    value = request.args.get("max_bytes", DEFAULT_MAX_LOG_BYTES)
    if type(value) is not int or value < 1:
        return None
    return min(value, MAX_LOG_BYTES)


def _fragment_payload(fragment: ProcessLogFragment) -> dict[str, JSONValue]:
    return {
        "offset": fragment.offset,
        "next_offset": fragment.next_offset,
        "retained_from": fragment.retained_from,
        "total_bytes": fragment.total_bytes,
        "data": fragment.data.decode("utf-8", errors="replace"),
        "bytes": len(fragment.data),
        "truncated": fragment.truncated,
        "eof": fragment.eof,
    }


def _response_within_budget(result: ToolResult) -> bool:
    payload = {
        "ok": result.ok,
        "data": result.data,
        "error": result.error,
        "meta": result.meta,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return len(encoded) <= MAX_RESPONSE_BYTES


class WorkspaceProcessPollTool:
    def __init__(self, service: WorkspaceProcessService | None) -> None:
        self._service = service

    def handle(self, request: ToolRequest) -> ToolResult:
        service = self._service
        if not isinstance(service, WorkspaceProcessService):
            return _failure("workspace_process_registry_unavailable")
        caller = _trusted_caller(request)
        if caller is None:
            return trusted_context_failure()
        process_id = _parse_process_id(request)
        if process_id is None:
            return _failure("invalid_process_id")
        stdout_offset = _parse_offset(request, "stdout_offset")
        stderr_offset = _parse_offset(request, "stderr_offset")
        if stdout_offset is None or stderr_offset is None:
            return _failure("invalid_offset")
        max_bytes = _parse_max_bytes(request)
        if max_bytes is None:
            return _failure("invalid_max_bytes")
        try:
            poll = service.poll(
                caller,
                process_id,
                stdout_offset=stdout_offset,
                stderr_offset=stderr_offset,
                max_bytes=max_bytes,
            )
        except ProcessRegistryError as exc:
            return failure_from_registry(exc)
        data: dict[str, JSONValue] = {
            "process_id": poll.record.process_id,
            "state": poll.record.state,
            "stdout": _fragment_payload(poll.stdout),
            "stderr": _fragment_payload(poll.stderr),
            "limits": _LIMITS,
        }
        result = ToolResult.success(data, meta={"max_bytes": max_bytes})
        if not _response_within_budget(result):  # pragma: no cover - bounded by constants
            return _failure("process_log_invalid")
        return result


class WorkspaceProcessLogTool:
    def __init__(self, service: WorkspaceProcessService | None) -> None:
        self._service = service

    def _handle_result_readback(self, request: ToolRequest) -> ToolResult:
        """Addressed fragment of a stored workspace_run capture.

        The brief view (32 KiB) carries capture.result_id; this reads
        the retained capture (up to 1 MiB) in bounded slices without
        re-running or re-emitting the whole output. Scope comes only
        from the trusted capture binding (principal/session/run).
        """
        capture = request.capture
        if not isinstance(capture, ToolCaptureContext):
            return trusted_context_failure()
        result_id = request.args.get("result_id")
        if (
            not isinstance(result_id, str)
            or not result_id
            or len(result_id) > 128
            or "\x00" in result_id
        ):
            return _failure("invalid_result_id")
        stream = request.args.get("stream")
        if stream not in ("stdout", "stderr"):
            return _failure("invalid_stream")
        offset = _parse_offset(request, "offset")
        if offset is None or offset > MAX_CAPTURE_BYTES:
            return _failure("invalid_offset")
        max_bytes = _parse_max_bytes(request)
        if max_bytes is None:
            return _failure("invalid_max_bytes")
        try:
            fragment = capture.binding.store.read_tool_observation_fragment(
                capture.binding.run,
                result_id,
                stream=stream,
                offset=offset,
                max_bytes=max_bytes,
            )
        except LookupError:
            return _failure("result_not_found")
        except ValueError:
            return _failure("offset_out_of_range")
        except RuntimeError:
            return _failure("process_log_invalid")
        data: dict[str, JSONValue] = {
            "result_id": result_id,
            "operation_id": fragment.operation_id,
            "view": "bounded_text_fragment",
            "digest_verified": False,
            "stream": stream,
            "offset": fragment.offset,
            "next_offset": fragment.next_offset,
            "retained_from": 0,
            "retained_bytes": fragment.retained_bytes,
            "seen_bytes": fragment.seen_bytes,
            "data": fragment.data.decode("utf-8", errors="replace"),
            "bytes": len(fragment.data),
            "eof": fragment.eof,
            "complete": fragment.complete,
            "truncated": fragment.next_offset < fragment.retained_bytes or not fragment.complete,
            "limits": _LIMITS,
        }
        result = ToolResult.success(data, meta={"max_bytes": max_bytes})
        if not _response_within_budget(result):
            return _failure("process_log_invalid")
        return result

    def handle(self, request: ToolRequest) -> ToolResult:
        if "result_id" in request.args and "process_id" in request.args:
            return _failure("ambiguous_result_selector")
        if "result_id" in request.args:
            return self._handle_result_readback(request)
        service = self._service
        if not isinstance(service, WorkspaceProcessService):
            return _failure("workspace_process_registry_unavailable")
        caller = _trusted_caller(request)
        if caller is None:
            return trusted_context_failure()
        process_id = _parse_process_id(request)
        if process_id is None:
            return _failure("invalid_process_id")
        stream = request.args.get("stream")
        if stream not in ("stdout", "stderr"):
            return _failure("invalid_stream")
        offset = _parse_offset(request, "offset")
        if offset is None:
            return _failure("invalid_offset")
        max_bytes = _parse_max_bytes(request)
        if max_bytes is None:
            return _failure("invalid_max_bytes")
        try:
            fragment = service.log(
                caller,
                process_id,
                stream=stream,
                offset=offset,
                max_bytes=max_bytes,
            )
        except ProcessRegistryError as exc:
            return failure_from_registry(exc)
        data: dict[str, JSONValue] = {
            "process_id": process_id,
            "stream": stream,
            **_fragment_payload(fragment),
            "limits": _LIMITS,
        }
        result = ToolResult.success(data, meta={"max_bytes": max_bytes})
        if not _response_within_budget(result):  # pragma: no cover - bounded by constants
            return _failure("process_log_invalid")
        return result


class WorkspaceProcessKillTool:
    def __init__(self, service: WorkspaceProcessService | None) -> None:
        self._service = service

    def handle(self, request: ToolRequest) -> ToolResult:
        service = self._service
        if not isinstance(service, WorkspaceProcessService):
            return _failure("workspace_process_registry_unavailable")
        caller = _trusted_caller(request)
        if caller is None:
            return trusted_context_failure()
        process_id = _parse_process_id(request)
        if process_id is None:
            return _failure("invalid_process_id")
        try:
            record = service.kill(caller, process_id, reason="model_kill")
        except ProcessRegistryError as exc:
            return failure_from_registry(exc)
        confirmed = record.state in {"killed", "exited", "timed_out"}
        data: dict[str, JSONValue] = {
            "process_id": record.process_id,
            "state": record.state,
            "exit_code": record.exit_code,
            "signal": record.signal,
            "kill_confirmed": confirmed,
            "limits": _LIMITS,
        }
        return ToolResult.success(data, meta={"execution_started": False})


def process_registry_available(registry: WorkspaceProcessRegistry | None) -> bool:
    if registry is None:
        return False
    try:
        return registry.is_available()
    except Exception:  # noqa: BLE001 - a failed probe proves nothing
        return False
