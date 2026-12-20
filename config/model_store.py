from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from config.private_json import write_private_json
from llm.types import ModelConfig, is_chatgpt_plan_provider

MODEL_CONFIG_PATH = Path("config/model_config.json")

logger = logging.getLogger("SlavikAI.ModelConfig")


def model_config_to_dict(config: ModelConfig) -> dict[str, Any]:
    data = {**config.__dict__, "extra_headers": dict(config.extra_headers)}
    return {k: v for k, v in data.items() if v is not None}


_KNOWN_KEYS = {
    "provider",
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "base_url",
    "api_key",
    "extra_headers",
    "system_prompt",
    "mode",
    "thinking_enabled",
    "reasoning_effort",
    "reasoning_summary",
    "reasoning_summary_wait",
    "diffusing",
    "web_search_enabled",
    "context_limit_tokens",
    "input_budget_chars",
    "context_limit_source",
}


def model_config_from_dict(data: dict[str, Any]) -> ModelConfig:
    if not isinstance(data, dict):
        raise ValueError("model config must be an object")
    unknown = set(data) - _KNOWN_KEYS
    if unknown:
        raise ValueError(f"unknown model config keys: {sorted(unknown)}")
    web_search_enabled = data.get("web_search_enabled", False)
    if not isinstance(web_search_enabled, bool):
        raise ValueError("web_search_enabled must be a boolean")
    return ModelConfig(
        provider=data["provider"],
        model=data["model"],
        temperature=data.get("temperature", 0.7),
        top_p=data.get("top_p"),
        max_tokens=data.get("max_tokens"),
        base_url=data.get("base_url"),
        api_key=data.get("api_key"),
        extra_headers=data.get("extra_headers", {}),
        system_prompt=data.get("system_prompt"),
        mode=data.get("mode", "default"),
        thinking_enabled=data.get("thinking_enabled", False),
        reasoning_effort=data.get("reasoning_effort"),
        reasoning_summary=data.get("reasoning_summary"),
        reasoning_summary_wait=data.get("reasoning_summary_wait"),
        diffusing=data.get("diffusing"),
        web_search_enabled=web_search_enabled,
        context_limit_tokens=data.get("context_limit_tokens"),
        input_budget_chars=data.get("input_budget_chars"),
        context_limit_source=data.get("context_limit_source"),
    )


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate model config key: {key}")
        result[key] = value
    return result


def load_model_configs(path: Path = MODEL_CONFIG_PATH) -> ModelConfig | None:
    if not path.exists():
        return None
    try:
        data = json.loads(
            path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=_object_without_duplicates,
        )
        if not isinstance(data, dict):
            raise ValueError("model config file must contain an object")
        unknown = set(data) - {"main"}
        if unknown:
            raise ValueError(f"unknown model config file keys: {sorted(unknown)}")
        if "main" in data:
            return model_config_from_dict(data["main"])
        return None
    except (ValueError, KeyError, TypeError, OSError) as exc:
        # Callers degrade to "no saved config"; without this signal a
        # corrupt file is indistinguishable from a missing one and the
        # route silently stays observe-only. Type only: the message
        # may name operator keys, values must never reach the log.
        logger.warning(
            "model config file %s is present but unusable (%s); treating as no saved model config",
            path,
            type(exc).__name__,
        )
        raise


def save_model_configs(main: ModelConfig | None, path: Path = MODEL_CONFIG_PATH) -> None:
    payload: dict[str, Any] = {}
    if main:
        if is_chatgpt_plan_provider(main.provider):
            raise ValueError("ChatGPT subscription is available only for an owner session.")
        payload["main"] = model_config_to_dict(main)
    write_private_json(path, payload)


def _cli_example() -> None:  # pragma: no cover
    """Пример использования из CLI."""
    sample = {
        "main": {
            "provider": "openrouter",
            "model": "gpt-4o-mini",
            "temperature": 0.4,
        }
    }
    save_model_configs(model_config_from_dict(sample["main"]))
