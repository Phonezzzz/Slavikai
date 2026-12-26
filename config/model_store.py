from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config.private_json import write_private_json
from config.state_paths import LEGACY_MODEL_CONFIG_PATH, migrate_legacy_state_file
from config.state_paths import MODEL_CONFIG_PATH as _STATE_MODEL_CONFIG_PATH
from llm.strict_json import loads_strict, read_bounded_text_file
from llm.types import ModelConfig, is_chatgpt_plan_provider

# Persistent state (.run/), absolute: the old cwd-relative
# "config/model_config.json" both vanished on deploy (fresh code
# tree) and silently pointed elsewhere when cwd was not the root.
MODEL_CONFIG_PATH = _STATE_MODEL_CONFIG_PATH


def _migrate_if_default(path: Path) -> None:
    if path == MODEL_CONFIG_PATH:
        migrate_legacy_state_file(MODEL_CONFIG_PATH, LEGACY_MODEL_CONFIG_PATH)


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


def load_model_configs(path: Path = MODEL_CONFIG_PATH) -> ModelConfig | None:
    _migrate_if_default(path)
    if not path.exists():
        return None
    try:
        data = loads_strict(
            read_bounded_text_file(path, encoding="utf-8-sig"),
            duplicate_key_prefix="duplicate model config key",
        )
        if not isinstance(data, dict):
            raise ValueError("model config file must contain an object")
        unknown = set(data) - {"main", "fallback_routes"}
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


def load_fallback_route_configs(
    path: Path = MODEL_CONFIG_PATH,
) -> tuple[ModelConfig, ...]:
    """Явный список маршрутов fallback из конфига; нет списка — нет fallback.

    ``fallback_routes`` — список полных объектов маршрута в порядке
    перехода. Отсутствие ключа и пустой список одинаково означают
    «fallback выключен». Битый список — ValueError, а не тихий
    fallback на что попало и не молчаливое отключение: оператор
    должен видеть, что его список не применился. Дубли provider/model
    и chatgpt-plan маршруты отклоняются (plan доступен только owner
    session, как и main).
    """
    _migrate_if_default(path)
    if not path.exists():
        return ()
    try:
        data = loads_strict(
            read_bounded_text_file(path, encoding="utf-8-sig"),
            duplicate_key_prefix="duplicate model config key",
        )
        if not isinstance(data, dict):
            raise ValueError("model config file must contain an object")
        unknown = set(data) - {"main", "fallback_routes"}
        if unknown:
            raise ValueError(f"unknown model config file keys: {sorted(unknown)}")
        raw_routes = data.get("fallback_routes", [])
        if not isinstance(raw_routes, list):
            raise ValueError("fallback_routes must be a list of route objects")
        routes: list[ModelConfig] = []
        seen: set[tuple[str, str]] = set()
        for item in raw_routes:
            if not isinstance(item, dict):
                raise ValueError("fallback_routes entries must be route objects")
            route = model_config_from_dict(item)
            if is_chatgpt_plan_provider(route.provider):
                raise ValueError("ChatGPT subscription is available only for an owner session.")
            key = (route.provider, route.model)
            if key in seen:
                raise ValueError("fallback_routes must not repeat provider/model")
            seen.add(key)
            routes.append(route)
        return tuple(routes)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        logger.warning(
            "model config file %s fallback_routes unusable (%s)",
            path,
            type(exc).__name__,
        )
        if isinstance(exc, ValueError):
            raise
        # Единый тип отказа для вызывающих: битый список — ValueError,
        # детали полей оператора в сообщение не попадают.
        raise ValueError("fallback_routes in model config is unusable") from exc


def save_model_configs(main: ModelConfig | None, path: Path = MODEL_CONFIG_PATH) -> None:
    _migrate_if_default(path)
    payload: dict[str, Any] = {}
    if main:
        if is_chatgpt_plan_provider(main.provider):
            raise ValueError("ChatGPT subscription is available only for an owner session.")
        payload["main"] = model_config_to_dict(main)
    # Явный список fallback оператора не теряется при сохранении main:
    # save переписывает файл целиком, поэтому существующий список
    # переносится как есть. Битый существующий файл не затирается
    # молча — ошибка чтения пробрасывается вызывающему.
    existing_routes = load_fallback_route_configs(path)
    if existing_routes:
        payload["fallback_routes"] = [model_config_to_dict(route) for route in existing_routes]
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
