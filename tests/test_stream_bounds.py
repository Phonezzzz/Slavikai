from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

import llm.stream_model as stream_model
from llm.stream_model import (
    Done,
    Error,
    OpenAIStreamEventAdapter,
    StreamLineTooLong,
    TextDelta,
    ToolCallCompleted,
    ToolCallStarted,
    iter_bounded_stream_lines,
    iter_openai_sse_events,
)


def _tool_payload(index: int, arguments: str, *, name: str = "f") -> dict:
    return {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": f"call-{index}",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ]
                }
            }
        ]
    }


def test_oversized_sse_event_is_terminal_error_without_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stream_model, "MAX_STREAM_EVENT_CHARS", 64)
    line = "data: " + json.dumps({"choices": [{"delta": {"content": "y" * 200}}]})
    events = list(iter_openai_sse_events([line, "data: [DONE]"]))
    assert [type(event) for event in events] == [Error, Done]
    assert isinstance(events[0], Error) and events[0].code == "stream_limit_exceeded"
    assert isinstance(events[1], Done) and events[1].finish_reason == "error"
    assert not any(isinstance(event, TextDelta) for event in events)


def test_accumulated_arguments_over_cap_fail_stream_without_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stream_model, "MAX_TOOL_ARGUMENTS_CHARS", 24)
    adapter = OpenAIStreamEventAdapter()
    adapter.feed(_tool_payload(0, '{"path": "aaaaaaaa'))
    events = adapter.feed(_tool_payload(0, 'bbbbbbbb"}'))
    errors = [event for event in events if isinstance(event, Error)]
    assert len(errors) == 1 and errors[0].code == "stream_limit_exceeded"
    finished = adapter.finish()
    assert not any(isinstance(event, ToolCallCompleted) for event in finished)
    assert isinstance(finished[-1], Done) and finished[-1].finish_reason == "error"
    # Терминальная ошибка: дальнейшие feed ничего не добавляют.
    assert adapter.feed(_tool_payload(0, "{}")) == []


def test_total_arguments_cap_across_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stream_model, "MAX_TOOL_ARGUMENTS_CHARS", 100)
    monkeypatch.setattr(stream_model, "MAX_TOTAL_TOOL_ARGUMENTS_CHARS", 24)
    adapter = OpenAIStreamEventAdapter()
    adapter.feed(_tool_payload(0, "x" * 16))
    events = adapter.feed(_tool_payload(1, "y" * 16))
    errors = [event for event in events if isinstance(event, Error)]
    assert len(errors) == 1 and errors[0].code == "stream_limit_exceeded"


def test_pending_tool_calls_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_model, "MAX_PENDING_TOOL_CALLS", 2)
    adapter = OpenAIStreamEventAdapter()
    adapter.feed(_tool_payload(0, "{}"))
    adapter.feed(_tool_payload(1, "{}"))
    events = adapter.feed(_tool_payload(2, "{}"))
    errors = [event for event in events if isinstance(event, Error)]
    assert len(errors) == 1 and errors[0].code == "stream_limit_exceeded"
    finished = adapter.finish()
    assert not any(isinstance(event, ToolCallCompleted) for event in finished)


def test_tool_identity_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_model, "MAX_TOOL_IDENTITY_CHARS", 8)
    adapter = OpenAIStreamEventAdapter()
    events = adapter.feed(_tool_payload(0, "{}", name="n" * 32))
    errors = [event for event in events if isinstance(event, Error)]
    assert len(errors) == 1 and errors[0].code == "stream_limit_exceeded"


def test_bool_tool_index_is_not_index_one() -> None:
    adapter = OpenAIStreamEventAdapter()
    payload = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": True,
                            "id": "call-x",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ]
                }
            }
        ]
    }
    started = [e for e in adapter.feed(payload) if isinstance(e, ToolCallStarted)]
    assert len(started) == 1 and started[0].index == 0
    finished = adapter.finish()
    completed = [event for event in finished if isinstance(event, ToolCallCompleted)]
    assert len(completed) == 1
    assert completed[0].call.id == "call-x"


def test_stream_within_bounds_still_completes() -> None:
    events = list(
        iter_openai_sse_events(
            [
                'data: {"choices":[{"delta":{"content":"A","tool_calls":'
                '[{"index":0,"id":"c1","function":{"name":"f",'
                '"arguments":"{\\"path\\": \\"README.md\\"}"}}]}}]}',
                "data: [DONE]",
            ]
        )
    )
    completed = [event for event in events if isinstance(event, ToolCallCompleted)]
    assert len(completed) == 1
    assert completed[0].call.arguments == {"path": "README.md"}
    assert isinstance(events[-1], Done) and events[-1].finish_reason is None


def test_oversized_non_data_line_is_terminal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stream_model, "MAX_STREAM_EVENT_CHARS", 64)
    events = list(iter_openai_sse_events([":" + "z" * 500, "data: [DONE]"]))
    assert [type(event) for event in events] == [Error, Done]
    assert isinstance(events[0], Error) and events[0].code == "stream_limit_exceeded"


def test_total_append_text_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_model, "MAX_TOTAL_TEXT_CHARS", 24)
    adapter = OpenAIStreamEventAdapter()
    adapter.feed({"choices": [{"delta": {"content": "a" * 16}}]})
    events = adapter.feed({"choices": [{"delta": {"content": "b" * 16}}]})
    errors = [event for event in events if isinstance(event, Error)]
    assert len(errors) == 1 and errors[0].code == "stream_limit_exceeded"
    assert not any(isinstance(event, TextDelta) for event in events)
    finished = adapter.finish()
    assert isinstance(finished[-1], Done) and finished[-1].finish_reason == "error"


def test_replace_text_is_not_summed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_model, "MAX_TOTAL_TEXT_CHARS", 24)
    adapter = OpenAIStreamEventAdapter(text_mode="replace")
    for _ in range(5):
        events = adapter.feed({"choices": [{"delta": {"content": "a" * 16}}]})
        assert not any(isinstance(event, Error) for event in events)


def test_tool_id_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_model, "MAX_TOOL_IDENTITY_CHARS", 8)
    adapter = OpenAIStreamEventAdapter()
    payload = _tool_payload(0, "{}")
    payload["choices"][0]["delta"]["tool_calls"][0]["id"] = "i" * 32
    events = adapter.feed(payload)
    errors = [event for event in events if isinstance(event, Error)]
    assert len(errors) == 1 and errors[0].code == "stream_limit_exceeded"


def test_total_stream_volume_over_cap_is_terminal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keepalive/empty events carry no text or arguments, so the
    # per-event and accumulation caps never fire; only the total
    # raw volume bound terminates such a stream.
    monkeypatch.setattr(stream_model, "MAX_STREAM_TOTAL_CHARS", 200)
    lines = [": keepalive"] * 100 + ["data: [DONE]"]
    events = list(iter_openai_sse_events(lines))
    assert [type(event) for event in events] == [Error, Done]
    assert isinstance(events[0], Error) and events[0].code == "stream_limit_exceeded"
    assert isinstance(events[1], Done) and events[1].finish_reason == "error"


def test_total_stream_volume_under_cap_still_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stream_model, "MAX_STREAM_TOTAL_CHARS", 100_000)
    line = "data: " + json.dumps({"choices": [{"delta": {"content": "hi"}}]})
    events = list(iter_openai_sse_events([line, "data: [DONE]"]))
    assert any(isinstance(event, TextDelta) and event.text == "hi" for event in events)
    assert isinstance(events[-1], Done) and events[-1].finish_reason != "error"


def test_bounded_lines_split_across_chunks_and_utf8() -> None:
    payload = 'data: {"x": "привет"}\r\ndata: [DONE]\nrest'.encode()
    chunks = [payload[i : i + 3] for i in range(0, len(payload), 3)]
    assert list(iter_bounded_stream_lines(chunks)) == [
        'data: {"x": "привет"}',
        "data: [DONE]",
        "rest",
    ]


def test_bounded_lines_endless_line_raises_before_exhausting_stream() -> None:
    consumed = 0

    def chunks():
        nonlocal consumed
        for _ in range(1000):
            consumed += 1
            yield b"x" * 64  # never a newline

    with pytest.raises(StreamLineTooLong):
        list(iter_bounded_stream_lines(chunks(), max_line_chars=128))
    # The cap fires while accumulating, not after the whole
    # endless line has been materialized.
    assert consumed < 10


def test_bounded_lines_oversized_complete_line_raises() -> None:
    with pytest.raises(StreamLineTooLong):
        list(iter_bounded_stream_lines([b"x" * 200 + b"\n"], max_line_chars=128))


def test_adapter_maps_line_too_long_to_terminal_error() -> None:
    def lines():
        yield 'data: {"choices": [{"delta": {"content": "hi"}}]}'
        raise StreamLineTooLong

    events = list(iter_openai_sse_events(lines()))
    assert [type(event) for event in events] == [TextDelta, Error, Done]
    assert isinstance(events[1], Error) and events[1].code == "stream_limit_exceeded"
    assert isinstance(events[2], Done) and events[2].finish_reason == "error"


def test_provider_http_stream_post_caps_pending_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import llm.provider_http as provider_http

    monkeypatch.setattr(provider_http, "MAX_STREAM_LINE_CHARS", 128)

    class Content:
        async def iter_any(self):
            for _ in range(100):
                yield b"x" * 64

    class Upstream:
        content = Content()

    @asynccontextmanager
    async def fake_open(*args, **kwargs):
        yield Upstream()

    monkeypatch.setattr(provider_http, "_open_post", fake_open)

    async def collect() -> list[str]:
        return [
            line
            async for line in provider_http._stream_post(
                "http://provider.invalid",
                {},
                {},
                5,
                direct=True,
                include_error_body=False,
            )
        ]

    with pytest.raises(StreamLineTooLong):
        asyncio.run(collect())


def test_bounded_lines_cr_only_framing() -> None:
    # SSE допускает одиночный CR как терминатор; прежний
    # requests.iter_lines (splitlines) такой поток разбирал.
    payload = b'data: {"a": 1}\r\rdata: [DONE]\r\r'
    assert list(iter_bounded_stream_lines([payload])) == [
        'data: {"a": 1}',
        "",
        "data: [DONE]",
        "",
    ]


def test_bounded_lines_cr_at_chunk_boundary() -> None:
    chunks = [b"data: a\r", b"\ndata: b\r", b"data: [DONE]\n"]
    assert list(iter_bounded_stream_lines(chunks)) == [
        "data: a",
        "data: b",
        "data: [DONE]",
    ]


def test_bounded_lines_cap_excludes_deferred_cr() -> None:
    line = b"x" * 128
    chunks = [line + b"\r", b"\n"]
    assert list(iter_bounded_stream_lines(chunks, max_line_chars=128)) == ["x" * 128]
