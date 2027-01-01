"""Synthetic regression for the inert OpenAI-compatible tool protocol probe.

No network: a fake brain replays scripted sync/stream results. The probe
must reject text-only models, wrong tool arguments and broken role=tool
continuation, and accept fragmented streaming arguments.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from llm.local_http_brain import LocalHttpBrain
from llm.qualification import ProtocolQualificationError, run_inert_qualification
from llm.stream_model import Done, TextDelta, ToolCallCompleted
from llm.types import LLMResult, ModelConfig, ToolCall

CUSTOM = "custom-" + "2" * 32
CONFIG = ModelConfig(
    provider=CUSTOM,
    model="opaque-model",
    base_url="https://fixture.invalid/v1/chat/completions",
)


class FakeBrain(LocalHttpBrain):
    """Scripted brain: handlers receive (messages, tools) and return results."""

    def __init__(self, sync_handler, stream_handler):
        super().__init__(CONFIG, api_key="fixture")
        self._sync_handler = sync_handler
        self._stream_handler = stream_handler
        self.sync_calls = []
        self.stream_calls = []

    def generate_cancellable(
        self, messages, config=None, tools=None, cancellation_token=None, max_attempts=3
    ):
        self.sync_calls.append(messages)
        return self._sync_handler(messages, tools)

    def generate_stream_events(self, messages, config=None, tools=None, cancellation_token=None):
        self.stream_calls.append(messages)
        yield from self._stream_handler(messages, tools)


def _nonce(tools):
    return tools[0].parameters_schema["properties"]["nonce"]["enum"][0]


def _good_sync(messages, tools):
    nonce = _nonce(tools)
    if messages[-1].role == "user":
        return LLMResult(
            text="",
            tool_calls=[
                ToolCall(
                    id="call-1",
                    name="inert_fixture",
                    arguments={"nonce": nonce},
                    raw_arguments=json.dumps({"nonce": nonce}),
                )
            ],
        )
    assert messages[-1].role == "tool"
    assert messages[-1].tool_call_id == "call-1"
    return LLMResult(text=messages[-1].content)


def _good_stream(messages, tools):
    nonce = _nonce(tools)
    if messages[-1].role == "user":
        yield ToolCallCompleted(
            call=ToolCall(
                id="call-1",
                name="inert_fixture",
                arguments={"nonce": nonce},
                raw_arguments=json.dumps({"nonce": nonce}),
            )
        )
        yield Done(finish_reason="tool_calls")
    else:
        yield TextDelta(text=messages[-1].content)
        yield Done(finish_reason="stop")


def _run(brain):
    run_inert_qualification(brain, CONFIG, asyncio.Event(), lambda: True)


def test_probe_accepts_sync_and_stream_tool_protocol():
    brain = FakeBrain(_good_sync, _good_stream)
    _run(brain)
    assert len(brain.sync_calls) == 2
    assert len(brain.stream_calls) == 2


def test_probe_rejects_text_only_model():
    def text_only(messages, tools):
        return LLMResult(text="I cannot call tools.")

    brain = FakeBrain(text_only, _good_stream)
    with pytest.raises(ProtocolQualificationError):
        _run(brain)
    assert len(brain.sync_calls) == 1
    assert brain.stream_calls == []


def test_probe_rejects_wrong_tool_arguments():
    def wrong_args(messages, tools):
        return LLMResult(
            text="",
            tool_calls=[ToolCall(id="call-1", name="inert_fixture", arguments={"nonce": "wrong"})],
        )

    brain = FakeBrain(wrong_args, _good_stream)
    with pytest.raises(ProtocolQualificationError):
        _run(brain)
    assert len(brain.sync_calls) == 1


def test_probe_rejects_broken_tool_continuation():
    def broken_continuation(messages, tools):
        if messages[-1].role == "user":
            return _good_sync(messages, tools)
        return LLMResult(text="not the nonce")

    brain = FakeBrain(broken_continuation, _good_stream)
    with pytest.raises(ProtocolQualificationError):
        _run(brain)
    assert len(brain.sync_calls) == 2
    assert brain.stream_calls == []


def test_probe_rejects_stream_continuation_with_extra_tool_call():
    def stream_extra_call(messages, tools):
        if messages[-1].role == "user":
            yield from _good_stream(messages, tools)
        else:
            nonce = _nonce(tools)
            yield ToolCallCompleted(
                call=ToolCall(id="call-2", name="inert_fixture", arguments={"nonce": nonce})
            )
            yield Done(finish_reason="tool_calls")

    brain = FakeBrain(_good_sync, stream_extra_call)
    with pytest.raises(ProtocolQualificationError):
        _run(brain)
    assert len(brain.stream_calls) == 2
