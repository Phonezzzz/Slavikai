from __future__ import annotations

import json

import pytest
import requests

from llm.deepseek_brain import DeepSeekBrain
from llm.stream_model import Done, Error, iter_openai_sse_events
from llm.strict_json import loads_strict, response_json_strict
from llm.types import ModelConfig
from shared.models import LLMMessage


def test_loads_strict_rejects_duplicate_keys_at_every_level() -> None:
    with pytest.raises(json.JSONDecodeError):
        loads_strict('{"content": "first", "content": "second"}')
    with pytest.raises(json.JSONDecodeError):
        loads_strict('{"usage": {"total_tokens": 999, "total_tokens": 1}}')
    with pytest.raises(json.JSONDecodeError):
        loads_strict('{"choices": [{"message": {"content": "a", "content": "b"}}]}')


def test_loads_strict_error_carries_no_key_or_document() -> None:
    with pytest.raises(json.JSONDecodeError) as exc_info:
        loads_strict('{"secret_field": "value-one", "secret_field": "value-two"}')
    assert "secret_field" not in str(exc_info.value)
    assert "value-one" not in str(exc_info.value)


def test_loads_strict_accepts_normal_provider_json() -> None:
    assert loads_strict('{"choices": [{"message": {"content": "hi"}}]}') == {
        "choices": [{"message": {"content": "hi"}}]
    }


def test_response_json_strict_parses_raw_body() -> None:
    response = requests.Response()
    response._content = b'{"usage": {"total_tokens": 999, "total_tokens": 1}}'
    with pytest.raises(json.JSONDecodeError):
        response_json_strict(response)


def test_response_json_strict_falls_back_without_raw_body() -> None:
    class Response:
        def json(self) -> dict[str, str]:
            return {"content": "hi"}

    assert response_json_strict(Response()) == {"content": "hi"}


def test_deepseek_generate_rejects_duplicate_content_keys(monkeypatch) -> None:
    def fake_post(url, **kwargs):  # noqa: ANN001, ANN003, ANN202
        del url, kwargs
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"choices": [{"message": {"content": "first", "content": "second"}}]}'
        return response

    monkeypatch.setattr("llm.deepseek_brain.requests.post", fake_post)
    brain = DeepSeekBrain(
        api_key="test-key",
        default_config=ModelConfig(provider="deepseek", model="test-model"),
    )
    with pytest.raises(json.JSONDecodeError):
        brain.generate([LLMMessage(role="user", content="ping")])


def test_stream_event_rejects_duplicate_keys() -> None:
    events = list(
        iter_openai_sse_events(['data: {"choices": [{"delta": {"content": "a", "content": "b"}}]}'])
    )
    assert isinstance(events[0], Error)
    assert events[0].code == "invalid_stream_json"
    assert isinstance(events[-1], Done)
    assert events[-1].finish_reason == "error"


def test_loads_strict_rejects_non_finite_numbers() -> None:
    for raw in (
        '{"amount": NaN}',
        '{"amount": Infinity}',
        '{"amount": -Infinity}',
        '{"amount": 1e999}',
        '{"amount": -1e999}',
        '{"nested": [{"usage": NaN}]}',
    ):
        with pytest.raises(json.JSONDecodeError):
            loads_strict(raw)


def test_loads_strict_non_finite_error_carries_no_document() -> None:
    with pytest.raises(json.JSONDecodeError) as exc_info:
        loads_strict('{"secret_field": NaN}')
    assert "secret_field" not in str(exc_info.value)


def test_loads_strict_accepts_finite_floats() -> None:
    assert loads_strict('{"a": 1.5, "b": -2.5e10, "c": 0.0, "d": 1e308}') == {
        "a": 1.5,
        "b": -2.5e10,
        "c": 0.0,
        "d": 1e308,
    }


def test_deepseek_tool_arguments_reject_nan() -> None:
    from llm.deepseek_brain import _parse_tool_arguments

    with pytest.raises(RuntimeError, match="invalid tool arguments"):
        _parse_tool_arguments('{"amount": NaN}')


def test_loads_strict_rejects_lone_surrogates() -> None:
    for raw in (
        '{"x": "\\ud800"}',
        '{"x": "\\udfff"}',
        '{"\\ud800": 1}',
        '{"x": ["ok", "\\udc00"]}',
        '"\\ud800"',
    ):
        with pytest.raises(json.JSONDecodeError):
            loads_strict(raw)


def test_loads_strict_lone_surrogate_error_carries_no_document() -> None:
    with pytest.raises(json.JSONDecodeError) as exc_info:
        loads_strict('{"secret_field": "\\ud800"}')
    assert "secret_field" not in str(exc_info.value)


def test_loads_strict_accepts_valid_surrogate_pair() -> None:
    assert loads_strict('{"x": "\\ud83d\\ude00"}') == {"x": "\U0001f600"}


def test_loads_strict_bounds_nesting_depth() -> None:
    from llm.strict_json import MAX_JSON_DEPTH

    ok = "[" * MAX_JSON_DEPTH + "1" + "]" * MAX_JSON_DEPTH
    assert loads_strict(ok) is not None
    too_deep = "[" * (MAX_JSON_DEPTH + 1) + "1" + "]" * (MAX_JSON_DEPTH + 1)
    with pytest.raises(json.JSONDecodeError):
        loads_strict(too_deep)
    # Far beyond the parser recursion limit: still the typed error,
    # never a bare RecursionError escaping provider error paths.
    with pytest.raises(json.JSONDecodeError):
        loads_strict("[" * 10000 + "1" + "]" * 10000)


def test_deepseek_tool_arguments_reject_lone_surrogate() -> None:
    from llm.deepseek_brain import _parse_tool_arguments

    with pytest.raises(RuntimeError, match="invalid tool arguments"):
        _parse_tool_arguments('{"path": "\\ud800"}')


def test_loads_strict_huge_int_is_json_decode_error() -> None:
    # Past the int conversion digit limit the scanner raises bare
    # ValueError; typed paths catch JSONDecodeError.
    with pytest.raises(json.JSONDecodeError):
        loads_strict('{"total_tokens": ' + "1" * 5000 + "}")
    with pytest.raises(json.JSONDecodeError):
        loads_strict(b"{\xff}")
