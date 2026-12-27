"""HTTP surface for session route options (Interaction).

Consumes the Intelligence contract in ``llm/route_contract.py``
without changing its semantics: parse/validate the session options
object, apply it to a ``ModelConfig``, and serialize
requested-vs-effective facts for the UI. Unknown stays unknown;
quota is never fabricated.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from config.model_store import load_fallback_route_configs
from llm.route_contract import (
    REASONING_EFFORTS,
    SessionRouteOptions,
    apply_session_options,
    effective_route_options,
    usage_visibility,
)
from llm.types import ModelConfig
from server.http.common import ui_settings
from server.ui_session_storage import bounded_route_options
from shared.models import JSONValue

_OPTION_KEYS = frozenset({"reasoning_effort", "thinking_enabled", "reasoning_summary"})


class InvalidRouteOptionsError(ValueError):
    """Typed client error for a malformed options object."""


def parse_route_options_payload(value: object) -> SessionRouteOptions | None:
    """Validate an explicit ``options`` value; ``None`` resets to inherit.

    Absence is handled by the caller (preserve). A present value must
    be an object with only known keys, a valid effort or null, and
    boolean-or-null toggles -- anything else is a typed 400, never a
    silent drop.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise InvalidRouteOptionsError("options должен быть объектом или null.")
    unknown = set(value) - _OPTION_KEYS
    if unknown:
        raise InvalidRouteOptionsError(
            f"Неизвестные поля options: {', '.join(sorted(str(k) for k in unknown))}."
        )
    effort = value.get("reasoning_effort")
    if effort is not None and effort not in REASONING_EFFORTS:
        raise InvalidRouteOptionsError(
            "reasoning_effort должен быть instant, low, medium, high, max или null."
        )
    for name in ("thinking_enabled", "reasoning_summary"):
        item = value.get(name)
        if item is not None and not isinstance(item, bool):
            raise InvalidRouteOptionsError(f"{name} должен быть boolean или null.")
    try:
        return SessionRouteOptions(
            reasoning_effort=effort,
            thinking_enabled=value.get("thinking_enabled"),
            reasoning_summary=value.get("reasoning_summary"),
        )
    except ValueError as exc:
        raise InvalidRouteOptionsError(str(exc)) from exc


def options_to_dict(options: SessionRouteOptions | None) -> dict[str, JSONValue] | None:
    if options is None:
        return None
    data: dict[str, JSONValue] = {
        "reasoning_effort": options.reasoning_effort,
        "thinking_enabled": options.thinking_enabled,
        "reasoning_summary": options.reasoning_summary,
    }
    if all(item is None for item in data.values()):
        return None
    return data


def options_from_dict(value: object) -> SessionRouteOptions | None:
    bounded = bounded_route_options(value)
    if bounded is None:
        return None
    return SessionRouteOptions(
        reasoning_effort=bounded.get("reasoning_effort"),  # type: ignore[arg-type]
        thinking_enabled=bounded.get("thinking_enabled"),  # type: ignore[arg-type]
        reasoning_summary=bounded.get("reasoning_summary"),  # type: ignore[arg-type]
    )


def apply_route_options(
    config: ModelConfig, options: SessionRouteOptions | dict[str, JSONValue] | None
) -> ModelConfig:
    parsed = options if isinstance(options, SessionRouteOptions) else options_from_dict(options)
    return apply_session_options(config, parsed)


def config_for_route_identity(
    *,
    provider: str,
    model: str,
    configured: ModelConfig | None,
    build_config: Callable[[str, str], ModelConfig],
    options: SessionRouteOptions | dict[str, JSONValue] | None = None,
) -> ModelConfig:
    """Retain operator limits and provider-specific config only on exact identity.

    The configured default is the authoritative route (including egress and
    budget), not just a model-id label. Never carry it to another provider/model.
    Key delegation is still checked at each dispatch against this resolved config.
    """
    base = (
        configured
        if configured is not None and (configured.provider, configured.model) == (provider, model)
        else build_config(provider, model)
    )
    return apply_route_options(base, options)


def fallback_payload() -> dict[str, JSONValue]:
    """Configured fallback routes, provider/model only, read-only.

    No keys, no base URLs, no headers. A broken operator list is
    reported as unusable instead of silently reading as disabled.
    """
    try:
        routes = load_fallback_route_configs(ui_settings.MODEL_CONFIG_PATH)
    except (ValueError, OSError):
        return {"enabled": False, "routes": [], "error": "fallback_config_unusable"}
    return {
        "enabled": bool(routes),
        "routes": [{"provider": route.provider, "model": route.model} for route in routes],
    }


def route_options_payload(
    *,
    session_id: str,
    config: ModelConfig | None,
    options: SessionRouteOptions | None,
    quota_locked: bool = False,
) -> dict[str, JSONValue]:
    requested = options_to_dict(options)
    if config is None:
        discrepancies: list[JSONValue] = (
            ["option_capability_unknown"] if requested is not None else []
        )
        return {
            "session_id": session_id,
            "provider": None,
            "model": None,
            "requested": requested,
            "effective": {
                "reasoning_effort": None,
                "thinking": "unknown",
                "thinking_enabled": None,
                "reasoning_summary": None,
            },
            "capabilities": {
                "effort": "unknown",
                "thinking": "unknown",
                "summary": "unknown",
                "effort_default": None,
                "effort_levels": [],
                "summary_default": None,
            },
            "discrepancies": discrepancies,
            "matches_request": not discrepancies,
            "usage": {
                "provider": None,
                "model": None,
                "usage": None,
                "quota": "exhausted" if quota_locked else "unknown",
            },
            "plan_quota_locked": quota_locked,
            "fallback": fallback_payload(),
        }
    effective = effective_route_options(config, options)
    caps = effective.capabilities
    return {
        "session_id": session_id,
        "provider": config.provider,
        "model": config.model,
        "requested": requested,
        "effective": {
            "reasoning_effort": effective.effective_effort,
            "thinking": effective.effective_thinking,
            "thinking_enabled": effective.effective_thinking_enabled,
            "reasoning_summary": effective.effective_summary,
        },
        "capabilities": {
            "effort": caps.effort,
            "thinking": caps.thinking,
            "summary": caps.summary,
            "effort_default": caps.effort_default,
            "effort_levels": list(caps.effort_levels),
            "summary_default": caps.summary_default,
        },
        "discrepancies": list(effective.discrepancies),
        "matches_request": effective.matches_request,
        "usage": {
            **cast(dict[str, JSONValue], usage_visibility(config, None).to_ui_dict()),
            # Exhausted only from a producer-proven quota error
            # (the persisted lock); otherwise unknown, never a
            # fabricated remainder/reset.
            "quota": "exhausted" if quota_locked else "unknown",
        },
        "plan_quota_locked": quota_locked,
        "fallback": fallback_payload(),
    }
