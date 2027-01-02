from __future__ import annotations

import math
from dataclasses import replace

from llm.types import ModelConfig
from server.http.common.json_numbers import is_json_int, is_json_number
from shared.models import JSONValue


def _documented_sampling_effects(config: ModelConfig | None) -> dict[str, JSONValue]:
    """Known provider documentation, distinct from adapter serialization.

    Only the exact official DeepSeek Flash route is covered here:
    https://api-docs.deepseek.com/guides/thinking_mode/#input-and-output-parameters
    Unknown model IDs or endpoint overrides are not qualified by analogy.
    Not a live compatibility result, and not a runtime payload instruction.
    """
    if (
        config is None
        or config.provider != "deepseek"
        or config.model != "deepseek-flash"
        or config.base_url is not None
    ):
        return {}
    result: dict[str, JSONValue] = {
        "basis": "provider_documentation",
        "profile": "deepseek_flash",
        "thinking": config.thinking_enabled,
    }
    if config.thinking_enabled:
        result["temperature"] = {"kind": "ignored"}
        result["top_p"] = {"kind": "range", "min": 0.95, "max": 1.0}
    else:
        result["top_p"] = {"kind": "fixed", "value": 1.0}
    return result


def editable_generation_option_fields(config: ModelConfig | None) -> dict[str, JSONValue]:
    """Ordinary sampling fields serialized by the supported default adapters.

    This is a conservative edit surface, not a provider/model capability test.
    Unknown routes, credential-bound custom/plan routes and xAI Responses
    web search are not editable here. Exact DeepSeek Flash thinking mode
    exposes only its documented effective Top P range; Temperature is
    documented as ignored there. Budget fields and route options are separate.
    """
    if config is None or config.provider not in {
        "local",
        "openrouter",
        "xai",
        "inception",
        "deepseek",
    }:
        return {}
    if config.provider == "deepseek" and config.thinking_enabled:
        documented = _documented_sampling_effects(config)
        if documented.get("top_p") == {"kind": "range", "min": 0.95, "max": 1.0}:
            return {"top_p": {"min": 0.95, "max": 1, "nullable": True}}
        return {}
    if config.provider == "xai" and config.web_search_enabled:
        return {}
    fields: dict[str, JSONValue] = {
        "temperature": {"min": 0, "max": 2, "nullable": False},
        "top_p": {"min": 0, "max": 1, "nullable": True},
    }
    # Flash in the saved non-thinking mode ignores top_p. Preserve any
    # previously stored value, but do not offer a futile new edit.
    documented = _documented_sampling_effects(config)
    if documented.get("top_p") == {"kind": "fixed", "value": 1.0}:
        del fields["top_p"]
    return fields


def apply_generation_options(config: ModelConfig, raw: object) -> ModelConfig:
    """Patch only explicitly allowed sampling values on this exact config."""
    fields = editable_generation_option_fields(config)
    if not isinstance(raw, dict) or not raw or set(raw) - fields.keys():
        raise ValueError("Invalid or noneditable generation options.")
    temperature = raw.get("temperature", config.temperature)
    top_p = raw.get("top_p", config.top_p)
    if "temperature" in raw and not (is_json_number(temperature) and 0 <= temperature <= 2):
        raise ValueError("temperature must be a number between 0 and 2.")
    if "top_p" in raw and top_p is not None:
        spec = fields["top_p"]
        assert isinstance(spec, dict)
        minimum, maximum = spec["min"], spec["max"]
        if not (
            is_json_number(top_p)
            and isinstance(minimum, (int, float))
            and isinstance(maximum, (int, float))
            and minimum <= top_p <= maximum
        ):
            raise ValueError(f"top_p must be a number between {minimum} and {maximum} or null.")
    return replace(config, temperature=temperature, top_p=top_p)


def build_model_config_snapshot(
    config: ModelConfig | None, *, include_generation_editability: bool = False
) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {
        "basis": "loaded_default_model_at_refresh",
        "source": "Saved default model configuration with loader defaults",
        "state": "unavailable" if config is None else "available",
    }
    if include_generation_editability:
        result["editable_generation_options"] = {
            "basis": "adapter_serialization",
            "fields": editable_generation_option_fields(config),
        }
        documented = _documented_sampling_effects(config)
        if documented:
            result["documented_sampling_effects"] = documented
    if config is None:
        return result
    values: dict[str, JSONValue] = {}
    unavailable: list[JSONValue] = []
    for key in ("temperature", "top_p", "max_tokens"):
        raw = getattr(config, key)
        valid = (
            is_json_number(raw)
            and abs(raw) <= 2**53 - 1
            and math.isfinite(raw)
            and (key != "max_tokens" or is_json_int(raw))
        )
        values[key] = raw if valid else None
        if raw is not None and not valid:
            unavailable.append(key)
    for key, allowed in [
        ("mode", {"default", "planner"}),
        ("reasoning_effort", {"instant", "low", "medium", "high", "max"}),
    ]:
        raw = getattr(config, key)
        valid = isinstance(raw, str) and raw in allowed
        values[key] = raw if valid else None
        if raw is not None and not valid:
            unavailable.append(key)
    for key in (
        "thinking_enabled",
        "reasoning_summary",
        "reasoning_summary_wait",
        "diffusing",
        "web_search_enabled",
    ):
        raw = getattr(config, key)
        values[key] = raw if isinstance(raw, bool) else None
        if not isinstance(raw, bool) and (raw is not None or key == "web_search_enabled"):
            unavailable.append(key)
    presence: dict[str, JSONValue] = {}
    for key in ("api_key", "base_url", "system_prompt"):
        raw = getattr(config, key)
        presence[key] = (
            bool(raw.strip()) if isinstance(raw, str) else False if raw is None else None
        )
    presence["extra_headers"] = (
        bool(config.extra_headers) if isinstance(config.extra_headers, dict) else None
    )
    if (
        config.context_limit_tokens is not None
        and config.context_limit_source == "verified_capability"
    ):
        context_capability: dict[str, JSONValue] = {
            "status": "verified",
            "context_limit_tokens": config.context_limit_tokens,
            "source": "verified_capability",
        }
    elif config.context_limit_tokens is not None:
        context_capability = {
            "status": "configured",
            "context_limit_tokens": config.context_limit_tokens,
            "source": config.context_limit_source,
        }
    else:
        context_capability = {
            "status": "unknown",
            "context_limit_tokens": None,
            "source": None,
        }
    result.update(
        {
            "context_capability": context_capability,
            "identity": {"provider": config.provider, "model": config.model},
            "values": values,
            "presence": presence,
            "unavailable_fields": unavailable,
            "unsupported_fields": [],
        }
    )
    return result
