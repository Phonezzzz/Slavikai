from __future__ import annotations

import asyncio
import json
from typing import Literal, Protocol

from llm.stream_model import (
    Error,
    StreamEvent,
    ToolCallArgumentsDelta,
    ToolCallCompleted,
    ToolCallStarted,
    Usage,
)
from server.ui_hub import SessionReplacedError
from shared.models import JSONValue

CHAT_STREAM_CHUNK_SIZE = 80

# llm/route_contract TypedErrorCode values (literal mirror: this
# module must not classify, only forward a code already typed by
# the producer).
_TYPED_PROVIDER_ERROR_CODES = frozenset(
    {
        "quota_exhausted",
        "rate_limited",
        "auth_failed",
        "context_too_long",
        "provider_unavailable",
        "outcome_unknown",
        "provider_error",
    }
)
CHAT_STREAM_WARMUP_CHARS = 96


class SessionPublisher(Protocol):
    async def publish(
        self,
        session_id: str,
        event: dict[str, JSONValue],
        *,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> None: ...


async def _publish_bound(
    hub: SessionPublisher,
    session_id: str,
    event: dict[str, JSONValue],
    *,
    principal_id: str | None,
    expected_incarnation: str | None,
) -> None:
    """Publish, bound to an incarnation when one is named.

    A bound publication to a successor installed after admission
    publishes nothing: the hub refuses typed (same principal) or
    as missing (foreign/absent), and the refusal is swallowed --
    the generation this stream belongs to was admitted on the
    captured incarnation and its result is still reported to the
    requester, it just never reaches the successor's subscribers.
    """
    if expected_incarnation is None:
        await hub.publish(session_id, event)
        return
    try:
        await hub.publish(
            session_id,
            event,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
    except (SessionReplacedError, KeyError):
        return


def _split_chat_stream_chunks(content: str) -> list[str]:
    if not content:
        return []
    return [
        content[idx : idx + CHAT_STREAM_CHUNK_SIZE]
        for idx in range(0, len(content), CHAT_STREAM_CHUNK_SIZE)
    ]


def _stream_preview_ready_for_chat(preview_text: str, *, chat_stream_warmup_chars: int) -> bool:
    """Проверяет, достаточно ли текста для начала показа в чате."""
    normalized = preview_text.strip()
    if not normalized:
        return False
    if len(normalized) >= chat_stream_warmup_chars:
        return True
    if len(normalized) >= 48 and "```" not in normalized and normalized.count("\n") <= 1:
        return True
    return False


async def _publish_chat_stream_start(
    hub: SessionPublisher,
    *,
    session_id: str,
    stream_id: str,
    lane: str = "chat",
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> None:
    await _publish_bound(
        hub,
        session_id,
        {
            "type": "chat.stream.start",
            "payload": {
                "session_id": session_id,
                "stream_id": stream_id,
                "lane": lane,
            },
        },
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )


async def _publish_chat_stream_delta(
    hub: SessionPublisher,
    *,
    session_id: str,
    stream_id: str,
    delta: str,
    mode: Literal["append", "replace"] = "append",
    lane: str = "chat",
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> None:
    if not delta:
        return
    normalized_mode: Literal["append", "replace"] = "replace" if mode == "replace" else "append"
    await _publish_bound(
        hub,
        session_id,
        {
            "type": "chat.stream.delta",
            "payload": {
                "session_id": session_id,
                "stream_id": stream_id,
                "delta": delta,
                "mode": normalized_mode,
                "lane": lane,
            },
        },
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )


async def _publish_chat_stream_done(
    hub: SessionPublisher,
    *,
    session_id: str,
    stream_id: str,
    lane: str = "chat",
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> None:
    await _publish_bound(
        hub,
        session_id,
        {
            "type": "chat.stream.done",
            "payload": {
                "session_id": session_id,
                "stream_id": stream_id,
                "lane": lane,
            },
        },
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )


async def _publish_chat_protocol_event(
    hub: SessionPublisher,
    *,
    session_id: str,
    stream_id: str,
    event: StreamEvent,
    lane: str = "chat",
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> None:
    event_type: str
    payload: dict[str, JSONValue] = {
        "session_id": session_id,
        "stream_id": stream_id,
        "lane": lane,
    }
    if isinstance(event, ToolCallStarted):
        event_type = "chat.tool.started"
        payload.update(
            {
                "call_id": event.call_id,
                "name": event.name,
                "index": event.index,
            }
        )
    elif isinstance(event, ToolCallArgumentsDelta):
        event_type = "chat.tool.arguments.delta"
        payload.update(
            {
                "call_id": event.call_id,
                "delta": event.delta,
                "index": event.index,
            }
        )
    elif isinstance(event, ToolCallCompleted):
        event_type = "chat.tool.completed"
        payload.update(
            {
                "call_id": event.call.id,
                "name": event.call.name,
                "arguments": event.call.arguments,
                "result": _tool_result_payload(event),
            }
        )
    elif isinstance(event, Usage):
        event_type = "chat.stream.usage"
        payload.update(
            {
                "prompt_tokens": event.usage.prompt_tokens,
                "completion_tokens": event.usage.completion_tokens,
                "total_tokens": event.usage.total_tokens,
            }
        )
    elif isinstance(event, Error):
        event_type = "chat.stream.error"
        payload.update({"message": event.message, "code": event.code})
        # Typed contract codes travel as a typed block so the UI
        # renders quota/rate/auth/context/unavailable/outcome
        # honestly; any other code stays a plain message -- the
        # frontend must not invent a classification from text.
        typed = event.typed_error if isinstance(event.typed_error, dict) else None
        if typed is not None and typed.get("code") in _TYPED_PROVIDER_ERROR_CODES:
            # Producer-typed block, forwarded as-is (bounded to the
            # contract fields the UI parses).
            payload["typed_error"] = {
                key: typed[key]
                for key in (
                    "code",
                    "provider",
                    "retryable",
                    "dispatch_state",
                    "outcome_unknown",
                    "status_code",
                    "retry_after_seconds",
                    "provider_error_code",
                )
                if key in typed and isinstance(typed[key], (str, bool, int, float))
            }
        elif event.code in _TYPED_PROVIDER_ERROR_CODES:
            payload["typed_error"] = {"code": event.code}
    else:
        raise TypeError(f"Unsupported auxiliary stream event: {type(event).__name__}")
    await _publish_bound(
        hub,
        session_id,
        {"type": event_type, "payload": payload},
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )


def _tool_result_payload(event: ToolCallCompleted) -> dict[str, JSONValue] | None:
    result = event.result
    if result is None:
        return None
    return {
        "ok": result.ok,
        "error": result.error,
        "summary": _short_tool_result(result.data, result.error),
    }


def _short_tool_result(data: dict[str, JSONValue], error: str | None) -> str:
    if error:
        return error[:240]
    for key in ("output", "content", "result"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:240]
    serialized = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return serialized[:240]


async def _publish_chat_stream_from_text(
    hub: SessionPublisher,
    *,
    session_id: str,
    stream_id: str,
    content: str,
    lane: str = "chat",
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> None:
    await _publish_chat_stream_start(
        hub,
        session_id=session_id,
        stream_id=stream_id,
        lane=lane,
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )
    for chunk in _split_chat_stream_chunks(content):
        await _publish_chat_stream_delta(
            hub,
            session_id=session_id,
            stream_id=stream_id,
            delta=chunk,
            lane=lane,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        await asyncio.sleep(0.01)
    await _publish_chat_stream_done(
        hub,
        session_id=session_id,
        stream_id=stream_id,
        lane=lane,
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )


def _split_canvas_stream_chunks(content: str) -> list[str]:
    """Разбивает контент для Canvas-стрима на чанки.

    Использует построчное разбиение для лучшего UX.
    """
    if not content:
        return []
    lines = content.splitlines(keepends=True)
    if len(lines) <= 2:
        chunk_size = 120
        return [content[idx : idx + chunk_size] for idx in range(0, len(content), chunk_size)]
    chunks: list[str] = []
    lines_per_chunk = 4
    for start in range(0, len(lines), lines_per_chunk):
        chunks.append("".join(lines[start : start + lines_per_chunk]))
    return [chunk for chunk in chunks if chunk]


async def _publish_canvas_stream(
    hub: SessionPublisher,
    *,
    session_id: str,
    artifact_id: str,
    content: str,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> None:
    """Публикует контент в Canvas stream."""
    await _publish_bound(
        hub,
        session_id,
        {
            "type": "canvas.stream.start",
            "payload": {
                "session_id": session_id,
                "artifact_id": artifact_id,
            },
        },
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )
    chunks = _split_canvas_stream_chunks(content)
    if not chunks:
        await _publish_bound(
            hub,
            session_id,
            {
                "type": "canvas.stream.done",
                "payload": {
                    "session_id": session_id,
                    "artifact_id": artifact_id,
                },
            },
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        return
    for delta in chunks:
        await _publish_bound(
            hub,
            session_id,
            {
                "type": "canvas.stream.delta",
                "payload": {
                    "session_id": session_id,
                    "artifact_id": artifact_id,
                    "delta": delta,
                },
            },
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        await asyncio.sleep(0.02)
    await _publish_bound(
        hub,
        session_id,
        {
            "type": "canvas.stream.done",
            "payload": {
                "session_id": session_id,
                "artifact_id": artifact_id,
            },
        },
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )
