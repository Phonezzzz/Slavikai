from __future__ import annotations

import json
from typing import Final

from aiohttp import web

from core.agent_response import AgentResponse
from core.auto_preset import AutoRunOutcome
from core.mwv.models import MWV_REPORT_PREFIX, VerificationStatus
from server.http.common.auth import _single_session_header
from server.http.common.json_numbers import is_json_number
from shared.models import JSONValue, LLMMessage
from shared.sanitize import safe_json_loads

MAX_ATTACHMENTS_PER_MESSAGE: Final[int] = 8
MAX_ATTACHMENT_CHARS: Final[int] = 80_000
MAX_TOTAL_ATTACHMENTS_CHARS: Final[int] = 160_000


def _extract_session_id(request: web.Request, payload: dict[str, object]) -> str | None:
    header_value = _single_session_header(request)
    if header_value:
        return header_value
    meta_raw = payload.get("slavik_meta")
    if meta_raw is None:
        return None
    if not isinstance(meta_raw, dict):
        return None
    session_raw = meta_raw.get("session_id")
    if isinstance(session_raw, str) and session_raw.strip():
        return session_raw.strip()
    runtime_session_raw = meta_raw.get("runtime_session_id")
    if isinstance(runtime_session_raw, str) and runtime_session_raw.strip():
        return runtime_session_raw.strip()
    return None


def _ui_messages_to_llm(messages: list[dict[str, JSONValue]]) -> list[LLMMessage]:
    def _message_attachments(raw: object) -> list[dict[str, str]]:
        if not isinstance(raw, list):
            return []
        normalized: list[dict[str, str]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            name_raw = item.get("name")
            mime_raw = item.get("mime")
            content_raw = item.get("content")
            if (
                isinstance(name_raw, str)
                and name_raw.strip()
                and isinstance(mime_raw, str)
                and mime_raw.strip()
                and isinstance(content_raw, str)
            ):
                normalized.append(
                    {
                        "name": name_raw.strip(),
                        "mime": mime_raw.strip(),
                        "content": content_raw,
                    },
                )
        return normalized

    def _serialize_attachments_for_llm(attachments: list[dict[str, str]]) -> str:
        if not attachments:
            return ""
        encoded = json.dumps(attachments, ensure_ascii=False)
        return f"\n\n<slavik-attachments-json>\n{encoded}\n</slavik-attachments-json>"

    parsed: list[LLMMessage] = []
    for item in messages:
        role_raw = item.get("role")
        content_raw = item.get("content")
        attachments_raw = item.get("attachments")
        role = role_raw if isinstance(role_raw, str) else None
        content = content_raw if isinstance(content_raw, str) else ""
        attachments = _message_attachments(attachments_raw)
        llm_content = content + _serialize_attachments_for_llm(attachments)
        if role == "user":
            parsed.append(LLMMessage(role="user", content=llm_content))
        elif role == "assistant":
            parsed.append(LLMMessage(role="assistant", content=llm_content))
        elif role == "system":
            parsed.append(LLMMessage(role="system", content=llm_content))
    return parsed


def _parse_ui_chat_attachments(raw: object) -> tuple[list[dict[str, str]], int]:
    if raw is None:
        return [], 0
    if not isinstance(raw, list):
        raise ValueError("attachments должен быть списком.")
    if len(raw) > MAX_ATTACHMENTS_PER_MESSAGE:
        raise OverflowError(f"attachments превышает лимит: {MAX_ATTACHMENTS_PER_MESSAGE} файлов.")
    attachments: list[dict[str, str]] = []
    total_chars = 0
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("attachments содержит не-объект.")
        name_raw = item.get("name")
        mime_raw = item.get("mime")
        content_raw = item.get("content")
        if not isinstance(name_raw, str) or not name_raw.strip():
            raise ValueError("attachments[].name должен быть непустой строкой.")
        if not isinstance(mime_raw, str) or not mime_raw.strip():
            raise ValueError("attachments[].mime должен быть непустой строкой.")
        if not isinstance(content_raw, str):
            raise ValueError("attachments[].content должен быть строкой.")
        normalized_name = name_raw.strip()
        normalized_mime = mime_raw.strip()
        if len(normalized_name) > 255:
            raise ValueError("attachments[].name слишком длинный (max 255).")
        if len(normalized_mime) > 128:
            raise ValueError("attachments[].mime слишком длинный (max 128).")
        if len(content_raw) > MAX_ATTACHMENT_CHARS:
            raise OverflowError(
                f"attachments[].content превышает лимит {MAX_ATTACHMENT_CHARS} символов."
            )
        total_chars += len(content_raw)
        attachments.append(
            {
                "name": normalized_name,
                "mime": normalized_mime,
                "content": content_raw,
            },
        )
    if total_chars > MAX_TOTAL_ATTACHMENTS_CHARS:
        raise OverflowError("Суммарный размер attachments превышает допустимый лимит.")
    return attachments, total_chars


def _extract_decision_payload(response_text: str) -> dict[str, JSONValue] | None:
    decision = safe_json_loads(response_text)
    if not isinstance(decision, dict):
        return None
    decision_id = decision.get("id")
    reason = decision.get("reason")
    summary = decision.get("summary")
    options = decision.get("options")
    if not isinstance(decision_id, str):
        return None
    if not isinstance(reason, str):
        return None
    if not isinstance(summary, str):
        return None
    if not isinstance(options, list):
        return None
    return decision


def _split_response_and_report(response_text: str) -> tuple[str, dict[str, JSONValue] | None]:
    marker_index = response_text.rfind(MWV_REPORT_PREFIX)
    if marker_index < 0:
        return response_text, None

    clean_text = response_text[:marker_index].rstrip()
    report_raw = response_text[marker_index + len(MWV_REPORT_PREFIX) :].strip()
    if not report_raw:
        return clean_text, None

    parsed_report = safe_json_loads(report_raw)
    if not isinstance(parsed_report, dict):
        return clean_text, None

    normalized_report: dict[str, JSONValue] = {}
    for key, value in parsed_report.items():
        normalized_report[str(key)] = _normalize_json_value(value)

    return clean_text, normalized_report


def _project_agent_response(response: AgentResponse) -> tuple[str, dict[str, JSONValue] | None]:
    text, report = _split_response_and_report(response.text)
    outcome = response.runtime_result
    if not isinstance(outcome, AutoRunOutcome):
        return text, report
    # Остальные поля остаются legacy UI presentation, не lifecycle authority.
    projected = dict(report) if report is not None else {}
    projected["route"] = "auto"
    canonical = outcome.canonical_outcome
    if canonical is not None:
        # Канонический статус результата и проверки — из RunOutcome, а
        # не из outcome.status и процессного verifier: COMPLETED — факт
        # остановки прогона, DONE и публикацию успеха определяет
        # RunOutcome. Успешный процессный verifier не даёт «ok» для
        # неподтверждённого результата (UNVERIFIED).
        projected["runtime_status"] = canonical.ui_label.lower()
        report_verifier = canonical.report_verification_result(
            duration_seconds=(
                outcome.verifier.duration_seconds if outcome.verifier is not None else 0.0
            )
        )
        projected["verifier"] = {
            "status": (
                "ok"
                if report_verifier.status is VerificationStatus.PASSED
                else "fail"
                if report_verifier.status is VerificationStatus.FAILED
                else "unknown"
            ),
            "duration_ms": (outcome.verifier.duration_ms if outcome.verifier is not None else None),
        }
    else:
        projected["runtime_status"] = outcome.status.value
        projected["verifier"] = (
            {
                "status": "ok" if outcome.verifier.ok else "fail",
                "duration_ms": outcome.verifier.duration_ms,
            }
            if outcome.verifier is not None
            else {"status": "unknown", "duration_ms": None}
        )
    projected["stop_reason_code"] = (
        outcome.stop_reason_code.value if outcome.stop_reason_code is not None else None
    )
    projected["next_steps"] = list(outcome.next_steps)
    return text, projected


def _normalize_trace_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _normalize_json_value(value: object) -> JSONValue:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if is_json_number(value):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        normalized_dict: dict[str, JSONValue] = {}
        for key, child in value.items():
            normalized_dict[str(key)] = _normalize_json_value(child)
        return normalized_dict
    if isinstance(value, list):
        return [_normalize_json_value(item) for item in value]
    return str(value)
