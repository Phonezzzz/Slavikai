"""Synthetic native Ollama response, independent of production parser."""

import json
from copy import deepcopy


def native_reply(message, prompt=200, completion=20, reason="stop"):
    body = deepcopy(message)
    body["role"] = "assistant"
    for call in body.get("tool_calls", []):
        call.pop("type", None)
        fn = call["function"]
        if isinstance(fn["arguments"], str):
            fn["arguments"] = json.loads(fn["arguments"])
    return {
        "model": "qwen3:8b",
        "message": body,
        "done": True,
        "done_reason": reason,
        "prompt_eval_count": prompt,
        "eval_count": completion,
    }
