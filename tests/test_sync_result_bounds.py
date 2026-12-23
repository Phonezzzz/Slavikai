from __future__ import annotations

import pytest

from llm.deepseek_brain import _parse_tool_calls as deepseek_parse
from llm.local_http_brain import ChatResponseError, _parse_chat_result
from llm.stream_model import (
    MAX_PENDING_TOOL_CALLS,
    MAX_TOOL_ARGUMENTS_CHARS,
    MAX_TOTAL_TEXT_CHARS,
    SyncResultTooLarge,
    validate_sync_result,
)
from llm.types import ToolCall


def _call(i: int = 0, **kw: object) -> ToolCall:
    return ToolCall(id=f"c{i}", name="tool", arguments={}, raw_arguments="{}", **kw)  # type: ignore[arg-type]


def test_text_over_limit_rejected() -> None:
    with pytest.raises(SyncResultTooLarge):
        validate_sync_result("x" * (MAX_TOTAL_TEXT_CHARS + 1), None, [])


def test_text_plus_reasoning_over_limit_rejected() -> None:
    half = MAX_TOTAL_TEXT_CHARS // 2 + 1
    with pytest.raises(SyncResultTooLarge):
        validate_sync_result("x" * half, "y" * half, [])


def test_too_many_calls_rejected() -> None:
    with pytest.raises(SyncResultTooLarge):
        validate_sync_result("", None, [_call(i) for i in range(MAX_PENDING_TOOL_CALLS + 1)])


def test_identity_over_limit_rejected() -> None:
    with pytest.raises(SyncResultTooLarge):
        validate_sync_result("", None, [ToolCall(id="x" * 1025, name="t", raw_arguments="{}")])


def test_arguments_over_limit_rejected() -> None:
    big = '{"v":"' + "x" * MAX_TOOL_ARGUMENTS_CHARS + '"}'
    with pytest.raises(SyncResultTooLarge):
        validate_sync_result("", None, [ToolCall(id="c", name="t", raw_arguments=big)])


def test_at_limits_accepted() -> None:
    validate_sync_result("x" * MAX_TOTAL_TEXT_CHARS, None, [_call()])


def test_deepseek_count_checked_before_argument_parse() -> None:
    message = {
        "tool_calls": [
            {"id": str(i), "function": {"name": "t", "arguments": "not-json"}}
            for i in range(MAX_PENDING_TOOL_CALLS + 1)
        ]
    }
    with pytest.raises(RuntimeError, match="exceed limit"):
        deepseek_parse(message)  # type: ignore[arg-type]


def test_local_sync_text_over_limit_typed_error() -> None:
    data = {"choices": [{"message": {"content": "x" * (MAX_TOTAL_TEXT_CHARS + 1)}}]}
    with pytest.raises(ChatResponseError, match="exceeds limit"):
        _parse_chat_result(data)


def test_unicode_object_arguments_not_inflated() -> None:
    call = ToolCall(id="c", name="t", arguments={"content": "я" * 700000})
    validate_sync_result("", None, [call])
