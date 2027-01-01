from __future__ import annotations

import difflib
import os
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final, Literal
from urllib.parse import urlsplit, urlunsplit

import requests

from config.api_keys import (
    DEFAULT_API_KEYS_PATH,
    load_api_keys,
    save_api_keys,
)
from config.model_store import load_model_configs, save_model_configs
from config.private_json import write_private_json
from config.state_paths import (
    LEGACY_WEB_SEARCH_KEY_PATH,
    WEB_SEARCH_KEY_PATH,
    migrate_legacy_state_file,
)
from config.state_paths import MODEL_CONFIG_PATH as _STATE_MODEL_CONFIG_PATH
from config.state_paths import UI_SETTINGS_PATH as _STATE_UI_SETTINGS_PATH
from config.tools_config import (
    DEFAULT_TOOLS_STATE,
    ToolsConfig,
    load_tools_config,
    save_tools_config,
)
from config.tts_config import TtsConfig
from config.ui_embeddings_settings import (
    UIEmbeddingsSettings,
    assert_ui_settings_replaceable,
    load_ui_embeddings_settings,
    load_ui_settings_for_update,
    save_ui_embeddings_settings,
)
from config.ui_embeddings_settings import (
    UiSettingsUnreadableError as UiSettingsUnreadableError,
)
from llm.local_http_brain import DEFAULT_LOCAL_ENDPOINT
from llm.provider_http import is_loopback_url, proxies_for_provider_url
from llm.strict_json import read_bounded_text_file
from llm.types import (
    CUSTOM_PROVIDER_ID_PATTERN,
    ModelConfig,
    is_chatgpt_plan_provider,
)
from llm.types import (
    CUSTOM_PROVIDER_PREFIX as CUSTOM_PROVIDER_PREFIX,
)
from server.http.common.key_delegation import (
    KeyAccessContext,
    KeyPurpose,
    ProviderKeyDelegationRequired,
)
from server.http.common.outbound_response import (
    close_response_quietly,
    read_bounded_json,
)
from shared.models import JSONValue

SUPPORTED_MODEL_PROVIDERS: Final[set[str]] = {"xai", "openrouter", "local", "inception", "deepseek"}
API_KEY_SETTINGS_PROVIDERS: Final[set[str]] = {
    "xai",
    "openrouter",
    "local",
    "inception",
    "openai",
    "deepseek",
}
PROVIDER_API_KEY_ENV: Final[dict[str, str]] = {
    "xai": "XAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "local": "LOCAL_LLM_API_KEY",
    "inception": "INCEPTION_API_KEY",
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    # Agent-internal tool providers (ADR-0007 route audit): the web
    # search tool spends these keys, so they are owner credentials
    # gated by the same resolver instead of tool-local env reads.
    "serper": "SERPER_API_KEY",
    "serpapi": "SERPAPI_API_KEY",
}
# Legacy key sources the agent-internal tools used to read themselves.
# They stay owner credentials: the resolver reads them live (rotation
# and revocation apply on the next request) and only after the
# delegation gate. The STT alias is purpose-scoped so a legacy STT key
# never becomes a chat/catalog credential.
STT_LEGACY_API_KEY_ENV: Final[str] = "STT_API_KEY"
# Persistent state (.run/); the in-tree config/ location is a
# read-once migration source only (see config/state_paths.py).
WEB_SEARCH_LEGACY_API_KEY_PATH: Final[Path] = WEB_SEARCH_KEY_PATH
_MAX_LEGACY_API_KEY_BYTES: Final[int] = 64 * 1024
XAI_MODELS_ENDPOINT: Final[str] = "https://api.x.ai/v1/models"
OPENROUTER_MODELS_ENDPOINT: Final[str] = "https://openrouter.ai/api/v1/models"
DEEPSEEK_MODELS_ENDPOINT: Final[str] = "https://api.deepseek.com/models"
OPENAI_MODELS_ENDPOINT: Final[str] = "https://api.openai.com/v1/models"
INCEPTION_DEFAULT_API_BASE: Final[str] = "https://api.inceptionlabs.ai/v1"
OPENAI_STT_ENDPOINT: Final[str] = "https://api.openai.com/v1/audio/transcriptions"
OPENAI_TTS_ENDPOINT: Final[str] = "https://api.openai.com/v1/audio/speech"
MODEL_FETCH_TIMEOUT: Final[int] = 20

# Outbound catalog bounds: a provider /models answer is untrusted input
# (custom base_url, local endpoint, compromised upstream). Legitimate
# catalogs are hundreds of models and well under a megabyte; the
# ceilings keep generous headroom while bounding memory and parse CPU.
MODELS_CATALOG_MAX_BYTES: Final[int] = 4 * 1024 * 1024
MODELS_CATALOG_MAX_MODELS: Final[int] = 10000
MODEL_ID_MAX_CHARS: Final[int] = 512
# Bounded custom provider instances (E08 slice 81), same persisted
# class as the folder/session/desktop-rule caps: every save rewrites
# the whole settings blob and the model list re-reads and re-parses
# it per instance, so an unbounded count (or an unbounded
# display_name/base_url in one record) makes settings and model
# listing quadratic in owner-supplied text. Capacity refusal is
# explicit and never evicts a saved instance; legacy records beyond
# the caps stay readable and are never silently dropped -- only new
# records are refused.
MAX_CUSTOM_PROVIDER_INSTANCES: Final[int] = 64
MAX_PROVIDER_DISPLAY_NAME_CHARS: Final[int] = 200
MAX_PROVIDER_BASE_URL_CHARS: Final[int] = 2048


class ProviderInstanceCapacityError(RuntimeError):
    """A new custom provider instance exceeds its budget."""


UI_SETTINGS_PATH: Final[Path] = _STATE_UI_SETTINGS_PATH
API_KEYS_PATH: Final[Path] = DEFAULT_API_KEYS_PATH
MODEL_CONFIG_PATH: Final[Path] = _STATE_MODEL_CONFIG_PATH
DEFAULT_UI_TONE: Final[str] = "balanced"
INDEX_ENABLED_ENV: Final[str] = "SLAVIK_INDEX_ENABLED"
DEFAULT_LONG_PASTE_TO_FILE_ENABLED: Final[bool] = True
DEFAULT_LONG_PASTE_THRESHOLD_CHARS: Final[int] = 12_000
MIN_LONG_PASTE_THRESHOLD_CHARS: Final[int] = 1_000
MAX_LONG_PASTE_THRESHOLD_CHARS: Final[int] = 80_000
APPEARANCE_THEMES: Final[set[str]] = {"default", "oled", "warm"}
DEFAULT_APPEARANCE_THEME: Final[str] = "default"
POLICY_PROFILES: Final[set[str]] = {"sandbox", "index", "yolo"}
DEFAULT_POLICY_PROFILE: Final[str] = "sandbox"
UI_SETTINGS_USER_ALLOWED_TOP_LEVEL_KEYS: Final[set[str]] = {
    "personalization",
    "composer",
    "appearance",
    "memory",
    "model",
    "providers",
}
UI_SETTINGS_CONTROL_TOP_LEVEL_KEYS: Final[set[str]] = {
    "tools",
    "policy",
    "risk",
    "security",
    "risk_categories",
    "security_categories",
    "approval_categories",
    "approved_categories",
    "safe_mode",
}
INCEPTION_DOCS_MODELS: Final[list[str]] = ["mercury-2"]


def _normalize_openai_base_url(raw: str) -> str:
    value = raw.strip().rstrip("/")
    if re.search(r"\s", value):
        raise ValueError("Base URL не должен содержать пробелы или управляющие символы.")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Некорректный Base URL.") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or (port is not None and port == 0)
    ):
        raise ValueError("Base URL должен быть HTTP(S) URL без credentials, query и fragment.")
    if parsed.scheme == "http":
        if not is_loopback_url(value):
            raise ValueError(
                "Удалённый Base URL должен использовать HTTPS; HTTP разрешён только для loopback."
            )
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _load_provider_instances(*, ui_settings_path: Path | None = None) -> dict[str, dict[str, str]]:
    path = ui_settings_path or UI_SETTINGS_PATH
    raw = _load_ui_settings_blob(ui_settings_path=path).get("provider_instances")
    return _parse_provider_instances(raw)


def _parse_provider_instances(raw: object) -> dict[str, dict[str, str]]:
    if not isinstance(raw, dict):
        return {}
    instances: dict[str, dict[str, str]] = {}
    for provider_id, item in raw.items():
        if (
            not isinstance(provider_id, str)
            or CUSTOM_PROVIDER_ID_PATTERN.fullmatch(provider_id) is None
        ):
            continue
        if not isinstance(item, dict):
            continue
        name, base_url = item.get("display_name"), item.get("base_url")
        if (
            isinstance(name, str)
            and name.strip()
            and isinstance(base_url, str)
            and base_url.strip()
        ):
            try:
                normalized_url = _normalize_openai_base_url(base_url)
            except ValueError:
                continue
            instances[provider_id] = {
                "display_name": name,
                "base_url": normalized_url,
            }
    return instances


def _parse_provider_instances_strict(
    payload: Mapping[str, object],
) -> dict[str, dict[str, str]]:
    """Registry membership for the API-key mutation path only.

    The permissive parser above serves reads and the instance
    writers: it drops records it cannot interpret. Reusing it to
    filter the whole key store would turn a syntactically valid
    document with an invalid registry structure (a non-object
    ``provider_instances``, a malformed record, an unusable
    base_url) into "empty membership" and silently erase every
    custom-provider key on an ordinary save. Here any structure
    that cannot be interpreted exactly refuses typed, before any
    write; the message carries no file content or key material.

    Absent key (absent file, or a document that never registered
    an instance) and a valid empty object are real empty
    membership: orphan custom keys filter out as before. A
    present-but-null or otherwise malformed registry is not.
    Legacy overlong display_name/base_url records stay readable,
    matching the permissive load; field caps belong to creation.
    """
    if "provider_instances" not in payload:
        return {}
    raw = payload["provider_instances"]
    if not isinstance(raw, dict):
        raise UiSettingsUnreadableError(
            "ui_settings.json provider_instances is not an object; refusing to rewrite API keys"
        )
    instances: dict[str, dict[str, str]] = {}
    for provider_id, item in raw.items():
        if (
            not isinstance(provider_id, str)
            or CUSTOM_PROVIDER_ID_PATTERN.fullmatch(provider_id) is None
            or not isinstance(item, dict)
        ):
            raise UiSettingsUnreadableError(
                "ui_settings.json provider_instances contains an invalid "
                "record; refusing to rewrite API keys"
            )
        name, base_url = item.get("display_name"), item.get("base_url")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(base_url, str)
            or not base_url.strip()
        ):
            raise UiSettingsUnreadableError(
                "ui_settings.json provider_instances contains an invalid "
                "record; refusing to rewrite API keys"
            )
        try:
            normalized_url = _normalize_openai_base_url(base_url)
        except ValueError:
            raise UiSettingsUnreadableError(
                "ui_settings.json provider_instances contains an invalid "
                "record; refusing to rewrite API keys"
            ) from None
        instances[provider_id] = {
            "display_name": name,
            "base_url": normalized_url,
        }
    return instances


def _load_provider_instance(
    provider: str, *, ui_settings_path: Path | None = None
) -> dict[str, str] | None:
    return _load_provider_instances(ui_settings_path=ui_settings_path).get(provider)


def _save_provider_instance(
    *, display_name: str, base_url: str, ui_settings_path: Path | None = None
) -> str:
    # The field caps live here, not only in the HTTP handler, so no
    # caller can persist an overlong record; the load path keeps
    # legacy overlong records readable instead of dropping them.
    if len(display_name) > MAX_PROVIDER_DISPLAY_NAME_CHARS:
        raise ValueError(
            f"display_name должен быть не длиннее {MAX_PROVIDER_DISPLAY_NAME_CHARS} символов."
        )
    if len(base_url) > MAX_PROVIDER_BASE_URL_CHARS:
        raise ValueError(f"Base URL не должен быть длиннее {MAX_PROVIDER_BASE_URL_CHARS} символов.")
    path = ui_settings_path or UI_SETTINGS_PATH
    provider_id = f"{CUSTOM_PROVIDER_PREFIX}{uuid.uuid4().hex}"
    # One strict snapshot for payload and instances alike: a second
    # permissive read could degrade to {} and drop every instance.
    payload = _load_ui_settings_blob_for_update(ui_settings_path=path)
    instances = _parse_provider_instances(payload.get("provider_instances"))
    if len(instances) >= MAX_CUSTOM_PROVIDER_INSTANCES:
        raise ProviderInstanceCapacityError("custom provider instance capacity exceeded")
    instances[provider_id] = {
        "display_name": display_name,
        "base_url": base_url,
    }
    payload["provider_instances"] = instances
    _save_ui_settings_blob(payload, ui_settings_path=path)
    return provider_id


def _delete_provider_instance(provider: str, *, ui_settings_path: Path | None = None) -> None:
    path = ui_settings_path or UI_SETTINGS_PATH
    payload = _load_ui_settings_blob_for_update(ui_settings_path=path)
    instances = _parse_provider_instances(payload.get("provider_instances"))
    instances.pop(provider, None)
    payload["provider_instances"] = instances
    _save_ui_settings_blob(payload, ui_settings_path=path)


def _probe_openai_models(
    base_url: str, api_key: str, *, discovery_only: bool = False
) -> tuple[list[str], str, str | None]:
    try:
        response = requests.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=MODEL_FETCH_TIMEOUT,
            allow_redirects=False,
            # Loopback providers must not go through a system proxy: the
            # Authorization key would leak to the proxy in cleartext.
            proxies=proxies_for_provider_url(base_url),
            stream=True,
        )
        if response.status_code == 401:
            close_response_quietly(response)
            return [], "invalid_api_key", "API-ключ отклонён провайдером."
        if response.status_code == 403:
            close_response_quietly(response)
            return (
                [],
                "models_unavailable",
                "Доступ к /models запрещён. Можно ввести model ID вручную.",
            )
        try:
            response.raise_for_status()
        except Exception:
            close_response_quietly(response)
            raise
        models = _parse_models_payload(
            read_bounded_json(response, max_bytes=MODELS_CATALOG_MAX_BYTES),
            discovery_only=discovery_only,
        )
        if models or discovery_only:
            return models, "ready", None
        return [], "models_unavailable", "Список моделей пуст. Можно ввести model ID вручную."
    except (requests.ConnectionError, requests.Timeout):
        return (
            [],
            "provider_unavailable",
            "Провайдер сейчас недоступен. Проверьте Base URL; model ID можно ввести вручную.",
        )
    except requests.RequestException:
        return (
            [],
            "models_unavailable",
            "Не удалось получить /models. Можно ввести model ID вручную.",
        )
    except ValueError:
        return (
            [],
            "models_unavailable",
            "Некорректный ответ /models. Можно ввести model ID вручную.",
        )


def _normalize_provider(raw_provider: str) -> str | None:
    normalized = raw_provider.strip().lower()
    if normalized in SUPPORTED_MODEL_PROVIDERS:
        return normalized
    if _load_provider_instance(normalized) is not None:
        return normalized
    return None


def _build_model_config(
    provider: str,
    model_id: str,
    *,
    catalog_capabilities: dict[str, dict[str, JSONValue]] | None = None,
) -> ModelConfig:
    """Effective config for a selected route.

    ``catalog_capabilities`` is server-only evidence from the trusted
    catalog fetch performed by the same request that selects the
    model; it is never accepted from the client. Only the exact
    official DeepSeek Flash entry with a proven integer context
    becomes a verified route limit. Output capability is not copied
    into ``max_tokens`` (the manual output reserve stays separate),
    and nonthinking/tool support is not inferred from it.
    """
    if is_chatgpt_plan_provider(provider):
        return ModelConfig(provider=provider, model=model_id)
    instance = _load_provider_instance(provider)
    if instance is not None:
        return ModelConfig(
            provider=provider,
            model=model_id,
            base_url=f"{instance['base_url']}/chat/completions",
        )
    if provider == "xai":
        return ModelConfig(provider="xai", model=model_id)
    if provider == "openrouter":
        return ModelConfig(provider="openrouter", model=model_id)
    if provider == "local":
        return ModelConfig(provider="local", model=model_id)
    if provider == "inception":
        return ModelConfig(provider="inception", model=model_id)
    if provider == "deepseek":
        entry = (catalog_capabilities or {}).get(DEEPSEEK_FLASH_MODEL_ID)
        context = entry.get("context_limit_tokens") if isinstance(entry, dict) else None
        if (
            model_id == DEEPSEEK_FLASH_MODEL_ID
            and isinstance(entry, dict)
            and entry.get("basis") == "provider_catalog"
            and isinstance(context, int)
            and not isinstance(context, bool)
            and context > 0
        ):
            return ModelConfig(
                provider="deepseek",
                model=model_id,
                context_limit_tokens=context,
                context_limit_source="verified_capability",
            )
        return ModelConfig(provider="deepseek", model=model_id)
    raise ValueError(f"Неизвестный провайдер: {provider}")


def _apply_fresh_catalog_context(
    config: ModelConfig,
    catalog_capabilities: dict[str, dict[str, JSONValue]] | None,
) -> ModelConfig:
    """Bind fresh catalog proof to an exact official default route.

    Session selection of the configured default route retains the
    operator config (manual reserve/params) and never calls
    ``_build_model_config``, so the same-request trusted catalog
    proof would be discarded. Only the exact official
    ``deepseek-flash`` route without an endpoint/header override and
    without a manual context limit receives the freshly validated
    context. A fresh unambiguous catalog proof supersedes previously
    saved verified evidence of any magnitude; a fresh catalog answer
    that does not verify the context (conflict/unknown) drops it
    instead of presenting it as live. Manual (route_configuration)
    limits are untouched.
    """
    if (
        config.provider != "deepseek"
        or config.model != DEEPSEEK_FLASH_MODEL_ID
        or config.base_url is not None
        or config.extra_headers
        or not catalog_capabilities
    ):
        return config
    entry = catalog_capabilities.get(DEEPSEEK_FLASH_MODEL_ID)
    if not isinstance(entry, dict) or entry.get("basis") != "provider_catalog":
        return config
    context = entry.get("context_limit_tokens")
    if isinstance(context, int) and not isinstance(context, bool) and context > 0:
        if config.context_limit_source == "route_configuration":
            return config
        return replace(
            config,
            context_limit_tokens=context,
            context_limit_source="verified_capability",
        )
    if config.context_limit_source == "verified_capability":
        return replace(config, context_limit_tokens=None, context_limit_source=None)
    return config


def _load_default_model(*, model_config_path: Path = MODEL_CONFIG_PATH) -> ModelConfig | None:
    try:
        return load_model_configs(model_config_path)
    except (ValueError, KeyError, TypeError, OSError):
        # Malformed saved config is unavailable, not a 500 and not echoed.
        return None


def _save_default_model(
    config: ModelConfig,
    *,
    model_config_path: Path = MODEL_CONFIG_PATH,
) -> None:
    save_model_configs(config, model_config_path)


def _closest_model_suggestion(model_id: str, candidates: list[str]) -> str | None:
    if not candidates:
        return None
    matches = difflib.get_close_matches(model_id, candidates, n=1, cutoff=0.4)
    if not matches:
        return None
    return matches[0]


def _local_models_endpoint() -> str:
    base_url = os.getenv("LOCAL_LLM_URL", DEFAULT_LOCAL_ENDPOINT).strip()
    if not base_url:
        base_url = DEFAULT_LOCAL_ENDPOINT
    if base_url.endswith("/chat/completions"):
        return f"{base_url.removesuffix('/chat/completions')}/models"
    return f"{base_url.rstrip('/')}/models"


def _inception_models_endpoint() -> str:
    base_url = os.getenv("INCEPTION_API_URL", INCEPTION_DEFAULT_API_BASE).strip()
    if not base_url:
        base_url = INCEPTION_DEFAULT_API_BASE
    if base_url.endswith("/chat/completions"):
        return f"{base_url.removesuffix('/chat/completions')}/models"
    return f"{base_url.rstrip('/')}/models"


def _provider_models_endpoint(provider: str) -> str:
    if provider == "xai":
        return XAI_MODELS_ENDPOINT
    if provider == "openrouter":
        return OPENROUTER_MODELS_ENDPOINT
    if provider == "local":
        return _local_models_endpoint()
    if provider == "inception":
        return _inception_models_endpoint()
    if provider == "deepseek":
        return DEEPSEEK_MODELS_ENDPOINT
    raise ValueError(f"Неизвестный провайдер: {provider}")


def _provider_auth_headers(
    provider: str,
    *,
    access: KeyAccessContext,
    api_keys_path: Path = API_KEYS_PATH,
) -> tuple[dict[str, str], str | None]:
    if provider == "xai":
        api_key = _resolve_provider_api_key(
            "xai", access=access, purpose="catalog", api_keys_path=api_keys_path
        )
        if not api_key:
            return {}, "Не задан XAI_API_KEY или сохранённый xAI API-ключ."
        return {"Authorization": f"Bearer {api_key}"}, None
    if provider == "openrouter":
        api_key = _resolve_provider_api_key(
            "openrouter", access=access, purpose="catalog", api_keys_path=api_keys_path
        )
        if not api_key:
            return {}, "Не задан OPENROUTER_API_KEY или сохранённый OpenRouter API-ключ."
        return {"Authorization": f"Bearer {api_key}"}, None
    if provider == "local":
        api_key = _resolve_provider_api_key(
            "local", access=access, purpose="catalog", api_keys_path=api_keys_path
        )
        if not api_key:
            return {}, None
        return {"Authorization": f"Bearer {api_key}"}, None
    if provider == "inception":
        api_key = _resolve_provider_api_key(
            "inception", access=access, purpose="catalog", api_keys_path=api_keys_path
        )
        if not api_key:
            return {}, "Не задан INCEPTION_API_KEY или сохранённый Inception API-ключ."
        return {"Authorization": f"Bearer {api_key}"}, None
    if provider == "deepseek":
        api_key = _resolve_provider_api_key(
            "deepseek", access=access, purpose="catalog", api_keys_path=api_keys_path
        )
        if not api_key:
            return {}, "Не задан DEEPSEEK_API_KEY или сохранённый DeepSeek API-ключ."
        return {"Authorization": f"Bearer {api_key}"}, None
    return {}, f"Неизвестный провайдер: {provider}"


def _parse_models_payload(payload: object, *, discovery_only: bool = False) -> list[str]:
    if not isinstance(payload, dict):
        if discovery_only:
            raise ValueError("Некорректный формат каталога моделей.")
        return []
    data = payload.get("data")
    if not isinstance(data, list):
        if discovery_only:
            raise ValueError("Некорректный формат каталога моделей.")
        return []
    if len(data) > MODELS_CATALOG_MAX_MODELS:
        # An over-cap catalog is unusable as a whole, in both modes:
        # silently truncating it would present a partial catalog as
        # the provider's answer.
        raise ValueError("Каталог моделей провайдера превышает допустимый размер.")
    models: list[str] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            if discovery_only:
                raise ValueError("Некорректная запись каталога моделей.")
            continue
        model_id = item.get("id")
        if (
            isinstance(model_id, str)
            and model_id.strip()
            and len(model_id.strip()) <= MODEL_ID_MAX_CHARS
        ):
            stripped = model_id.strip()
            if stripped not in seen:
                seen.add(stripped)
                models.append(stripped)
        elif discovery_only:
            raise ValueError("Некорректная запись каталога моделей.")
    return models


# Capability metadata is preserved only for the exact official
# DeepSeek Flash model and only from the fixed DeepSeek catalog
# endpoint (see _fetch_provider_catalog). A legacy alias entry, a
# custom/local endpoint, or a documented list never qualifies by
# analogy: without provider evidence every field stays "unknown"
# instead of an invented context/output/nonthinking claim.
DEEPSEEK_FLASH_MODEL_ID: Final[str] = "deepseek-flash"
_CATALOG_CONTEXT_KEYS: Final[tuple[str, ...]] = (
    "context_limit_tokens",
    "context_length",
    "max_context_length",
)
_CATALOG_OUTPUT_KEYS: Final[tuple[str, ...]] = (
    "output_limit_tokens",
    "max_output_tokens",
    "max_completion_tokens",
)
_CATALOG_NONTHINKING_KEYS: Final[tuple[str, ...]] = (
    "supports_nonthinking",
    "nonthinking_supported",
)


def _catalog_int_field(sources: list[dict[str, object]], keys: tuple[str, ...]) -> int | str:
    values: set[int] = set()
    for source in sources:
        for key in keys:
            if key not in source:
                continue
            value = source[key]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= 2**53 - 1:
                return "unknown"
            values.add(value)
    # Conflicting aliases are not evidence for either value.
    return values.pop() if len(values) == 1 else "unknown"


def _catalog_nonthinking_field(sources: list[dict[str, object]]) -> str:
    values: set[bool] = set()
    for source in sources:
        for key in _CATALOG_NONTHINKING_KEYS:
            if key not in source:
                continue
            value = source[key]
            if not isinstance(value, bool):
                return "unknown"
            values.add(value)
    if len(values) != 1:
        return "unknown"
    return "supported" if values.pop() else "unsupported"


def _parse_model_capabilities(payload: object, *, provider: str) -> dict[str, dict[str, JSONValue]]:
    """Bounded capability metadata from a trusted catalog answer.

    Only the exact ``deepseek-flash`` entry of the official DeepSeek
    provider is preserved; any other provider/model (including legacy
    aliases) yields no entry at all rather than a substituted claim.
    """
    if provider != "deepseek" or not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    if not isinstance(data, list) or len(data) > MODELS_CATALOG_MAX_MODELS:
        return {}
    # Every exact row counts: identical duplicates are one
    # confirmation, while conflicting duplicates degrade the field
    # to "unknown" regardless of row order (the field helpers reject
    # more than one distinct value). Taking the first row would let
    # catalog ordering manufacture a verified claim.
    sources: list[dict[str, object]] = []
    for item in data:
        if not isinstance(item, dict) or item.get("id") != DEEPSEEK_FLASH_MODEL_ID:
            continue
        sources.append(item)
        nested = item.get("capabilities")
        if isinstance(nested, dict):
            sources.append(nested)
    if not sources:
        return {}
    return {
        DEEPSEEK_FLASH_MODEL_ID: {
            "basis": "provider_catalog",
            "context_limit_tokens": _catalog_int_field(sources, _CATALOG_CONTEXT_KEYS),
            "output_limit_tokens": _catalog_int_field(sources, _CATALOG_OUTPUT_KEYS),
            "nonthinking": _catalog_nonthinking_field(sources),
        }
    }


def _fetch_provider_catalog(
    provider: str,
    *,
    access: KeyAccessContext,
    api_keys_path: Path = API_KEYS_PATH,
    allow_local_fallback: bool = True,
    discovery_only: bool = False,
) -> tuple[list[str], dict[str, dict[str, JSONValue]], str | None]:
    """Models plus preserved capability metadata for one provider.

    Metadata is non-empty only on the fixed official DeepSeek
    endpoint path below; custom instances, documented lists and the
    local fallback return no capability claim.
    """
    instance = _load_provider_instance(provider)
    if instance is not None:
        try:
            key = _resolve_provider_api_key(
                provider, access=access, purpose="catalog", api_keys_path=api_keys_path
            )
        except ProviderKeyDelegationRequired:
            # Catalog use of the owner key needs its own grant; the row
            # error stays explicit without revealing key configuration.
            return [], {}, "Каталог провайдера недоступен без делегирования ключа владельца."
        if not key:
            return [], {}, "Для провайдера не сохранён API-ключ."
        models, status, error = _probe_openai_models(
            instance["base_url"], key, discovery_only=discovery_only
        )
        return models, {}, error if status != "ready" else None
    if provider == "inception" and not discovery_only:
        return list(INCEPTION_DOCS_MODELS), {}, None

    try:
        url = _provider_models_endpoint(provider)
    except ValueError as exc:
        return [], {}, str(exc)
    try:
        headers, auth_error = _provider_auth_headers(
            provider, access=access, api_keys_path=api_keys_path
        )
    except ProviderKeyDelegationRequired:
        return [], {}, "Каталог провайдера недоступен без делегирования ключа владельца."
    if auth_error:
        return [], {}, auth_error
    try:
        response = requests.get(url, headers=headers, timeout=MODEL_FETCH_TIMEOUT, stream=True)
        try:
            response.raise_for_status()
        except Exception:
            close_response_quietly(response)
            raise
        # The streaming read is part of the transport outcome: a
        # connection dropped or timed out mid-body must land in the
        # same catalog-error / local-fallback path as a failed get,
        # not escape as an unhandled requests exception.
        payload = read_bounded_json(response, max_bytes=MODELS_CATALOG_MAX_BYTES)
    except ValueError:
        # Malformed or oversize catalog body: same outcome the old
        # response.json() ValueError had below.
        if not discovery_only:
            raise
        return [], {}, f"Некорректный каталог моделей провайдера {provider}."
    except Exception as exc:  # noqa: BLE001
        if provider == "local" and allow_local_fallback and not discovery_only:
            fallback = os.getenv("LOCAL_LLM_DEFAULT_MODEL", "local-default").strip()
            if fallback:
                return [fallback], {}, None
        return [], {}, f"Не удалось получить список моделей провайдера {provider}: {exc}"
    try:
        models = _parse_models_payload(payload, discovery_only=discovery_only)
    except ValueError:
        if not discovery_only:
            raise
        return [], {}, f"Некорректный каталог моделей провайдера {provider}."
    if not models and provider == "local" and allow_local_fallback and not discovery_only:
        fallback = os.getenv("LOCAL_LLM_DEFAULT_MODEL", "local-default").strip()
        if fallback:
            models = [fallback]
    # Trusted path only: this branch fetched the fixed provider
    # endpoint; the parser itself gates provider + exact model ID.
    capabilities = _parse_model_capabilities(payload, provider=provider) if models else {}
    return models, capabilities, None


def _fetch_provider_models(
    provider: str,
    *,
    access: KeyAccessContext,
    api_keys_path: Path = API_KEYS_PATH,
    allow_local_fallback: bool = True,
    discovery_only: bool = False,
) -> tuple[list[str], str | None]:
    models, _capabilities, error = _fetch_provider_catalog(
        provider,
        access=access,
        api_keys_path=api_keys_path,
        allow_local_fallback=allow_local_fallback,
        discovery_only=discovery_only,
    )
    return models, error


def _load_ui_settings_blob(
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> dict[str, object]:
    # Permissive read, same mechanism as the config reader of this
    # file: bounded + strict (oversize/duplicate/non-finite degrade
    # to {} defaults, never a truncated config; a duplicated key
    # must not silently switch security posture last-wins), and a
    # non-regular file (FIFO/device/dir) is never opened. Writers
    # must not build on this; they use the strict load below.
    try:
        return load_ui_settings_for_update(ui_settings_path)
    except UiSettingsUnreadableError:
        return {}


def _load_ui_settings_blob_for_update(
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> dict[str, object]:
    # The snapshot every read-modify-write writer in this module
    # (provider instances, policy, runtime checks, legacy drop)
    # builds its mutation on: an existing but unreadable file
    # refuses typed instead of degrading to {} defaults that the
    # save would then write over every other stored setting.
    return load_ui_settings_for_update(ui_settings_path)


def _save_ui_settings_blob(
    payload: dict[str, object],
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> None:
    # Final guard at the single write choke point, for payloads not
    # built from the strict load above (generic blob save).
    assert_ui_settings_replaceable(ui_settings_path)
    write_private_json(ui_settings_path, payload)


def _load_embeddings_settings(
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> UIEmbeddingsSettings:
    return load_ui_embeddings_settings(path=ui_settings_path)


def _save_embeddings_settings(
    settings: UIEmbeddingsSettings,
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> None:
    save_ui_embeddings_settings(settings, path=ui_settings_path)


def _user_plane_forbidden_settings_key(payload: Mapping[str, object]) -> str | None:
    invalid = sorted(
        {
            normalized
            for key in payload
            if (
                (normalized := str(key).strip()) in UI_SETTINGS_CONTROL_TOP_LEVEL_KEYS
                or normalized not in UI_SETTINGS_USER_ALLOWED_TOP_LEVEL_KEYS
            )
        }
    )
    if not invalid:
        return None
    return invalid[0]


def _normalize_policy_profile(value: object) -> str:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in POLICY_PROFILES:
            return normalized
    return DEFAULT_POLICY_PROFILE


def _load_policy_settings(
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> tuple[str, bool, str | None]:
    payload = _load_ui_settings_blob(ui_settings_path=ui_settings_path)
    policy_raw = payload.get("policy")
    if not isinstance(policy_raw, dict):
        return DEFAULT_POLICY_PROFILE, False, None
    profile = _normalize_policy_profile(policy_raw.get("profile"))
    yolo_armed_raw = policy_raw.get("yolo_armed")
    yolo_armed = yolo_armed_raw if isinstance(yolo_armed_raw, bool) else False
    yolo_armed_at_raw = policy_raw.get("yolo_armed_at")
    yolo_armed_at = (
        yolo_armed_at_raw.strip()
        if isinstance(yolo_armed_at_raw, str) and yolo_armed_at_raw.strip()
        else None
    )
    if not yolo_armed:
        yolo_armed_at = None
    return profile, yolo_armed, yolo_armed_at


def _save_policy_settings(
    *,
    profile: str,
    yolo_armed: bool,
    yolo_armed_at: str | None,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> None:
    payload = _load_ui_settings_blob_for_update(ui_settings_path=ui_settings_path)
    payload["policy"] = {
        "profile": _normalize_policy_profile(profile),
        "yolo_armed": yolo_armed,
        "yolo_armed_at": yolo_armed_at if yolo_armed else None,
    }
    _save_ui_settings_blob(payload, ui_settings_path=ui_settings_path)


def _tools_state_for_profile(profile: str, current: dict[str, bool]) -> dict[str, bool]:
    normalized = _normalize_policy_profile(profile)
    if normalized == "sandbox":
        return {
            **current,
            "fs": True,
            "project": False,
            "shell": False,
            "web": False,
            "safe_mode": True,
        }
    if normalized == "index":
        return {
            **current,
            "fs": True,
            "project": True,
            "shell": False,
            "web": False,
            "safe_mode": True,
        }
    return {
        **current,
        "safe_mode": True,
    }


def _load_tools_state() -> dict[str, bool]:
    try:
        return load_tools_config().to_dict()
    except Exception:  # noqa: BLE001
        return dict(DEFAULT_TOOLS_STATE)


def _save_tools_state(state: dict[str, bool]) -> None:
    payload: dict[str, object] = {key: value for key, value in state.items()}
    save_tools_config(ToolsConfig.from_dict(payload))


def _load_provider_api_keys(
    *,
    api_keys_path: Path = API_KEYS_PATH,
) -> dict[str, str]:
    return load_api_keys(path=api_keys_path)


def _save_provider_api_keys(
    api_keys: dict[str, str],
    *,
    api_keys_path: Path = API_KEYS_PATH,
    ui_settings_path: Path | None = None,
) -> None:
    # Filtering the whole key set through the permissive registry
    # read would silently drop every custom-provider key whenever
    # that read degrades to {} (a transient failure or a corrupt
    # ui_settings.json looks exactly like "no such instance"), and
    # save_api_keys then rewrites the store without them. One
    # strict snapshot decides membership for the whole set: an
    # existing but unreadable registry refuses typed before any
    # write, so the key store stays byte-identical. A save carrying
    # no non-builtin key never consults the registry, so builtin
    # saves keep working while ui_settings.json awaits repair.
    if any(
        provider not in API_KEY_SETTINGS_PROVIDERS and api_key.strip()
        for provider, api_key in api_keys.items()
    ):
        payload = _load_ui_settings_blob_for_update(
            ui_settings_path=ui_settings_path or UI_SETTINGS_PATH
        )
        # Strict structure too, not only strict syntax: a valid
        # JSON document whose registry shape cannot be interpreted
        # exactly must refuse here instead of reading as empty
        # membership and dropping custom keys (see
        # _parse_provider_instances_strict).
        instances = _parse_provider_instances_strict(payload)
    else:
        instances = {}
    supported = {
        provider: api_key
        for provider, api_key in api_keys.items()
        if provider in API_KEY_SETTINGS_PROVIDERS or provider in instances
    }
    save_api_keys(supported, path=api_keys_path)


def _drop_legacy_provider_api_keys(
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> bool:
    payload = _load_ui_settings_blob_for_update(ui_settings_path=ui_settings_path)
    if "providers" not in payload:
        return False
    payload.pop("providers", None)
    _save_ui_settings_blob(payload, ui_settings_path=ui_settings_path)
    return True


def _load_provider_runtime_checks(
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> dict[str, dict[str, JSONValue]]:
    payload = _load_ui_settings_blob(ui_settings_path=ui_settings_path)
    checks_raw = payload.get("provider_runtime_checks")
    if not isinstance(checks_raw, dict):
        return {}
    checks: dict[str, dict[str, JSONValue]] = {}
    for provider in API_KEY_SETTINGS_PROVIDERS:
        item_raw = checks_raw.get(provider)
        if not isinstance(item_raw, dict):
            continue
        valid_raw = item_raw.get("api_key_valid")
        error_raw = item_raw.get("last_check_error")
        checked_at_raw = item_raw.get("last_checked_at")
        checks[provider] = {
            "api_key_valid": valid_raw if isinstance(valid_raw, bool) else None,
            "last_check_error": error_raw if isinstance(error_raw, str) else None,
            "last_checked_at": checked_at_raw if isinstance(checked_at_raw, str) else None,
        }
    return checks


def _save_provider_runtime_checks(
    checks: dict[str, dict[str, JSONValue]],
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
) -> None:
    payload = _load_ui_settings_blob_for_update(ui_settings_path=ui_settings_path)
    serialized: dict[str, object] = {}
    for provider in sorted(API_KEY_SETTINGS_PROVIDERS):
        item = checks.get(provider)
        if not isinstance(item, dict):
            continue
        valid_raw = item.get("api_key_valid")
        error_raw = item.get("last_check_error")
        checked_at_raw = item.get("last_checked_at")
        serialized[provider] = {
            "api_key_valid": valid_raw if isinstance(valid_raw, bool) else None,
            "last_check_error": error_raw if isinstance(error_raw, str) else None,
            "last_checked_at": checked_at_raw if isinstance(checked_at_raw, str) else None,
        }
    if serialized:
        payload["provider_runtime_checks"] = serialized
    else:
        payload.pop("provider_runtime_checks", None)
    _save_ui_settings_blob(payload, ui_settings_path=ui_settings_path)


def _load_provider_env_api_key(provider: str) -> str | None:
    env_name = PROVIDER_API_KEY_ENV.get(provider)
    if env_name is None:
        return None
    key_raw = os.getenv(env_name, "")
    normalized = key_raw.strip()
    return normalized or None


def _load_legacy_tool_api_key(provider: str, purpose: KeyPurpose) -> str | None:
    """Legacy agent-internal tool key sources, read live per resolve."""
    if provider == "openai" and purpose == "stt":
        normalized = os.getenv(STT_LEGACY_API_KEY_ENV, "").strip()
        return normalized or None
    if provider in {"serper", "serpapi"}:
        migrate_legacy_state_file(WEB_SEARCH_KEY_PATH, LEGACY_WEB_SEARCH_KEY_PATH)
        try:
            # Bounded like every other credential file read: a
            # substituted oversize key file must not materialize
            # whole per resolve; oversize/undecodable fails closed
            # to no legacy key instead of propagating or truncating
            # a credential into a different one.
            normalized = read_bounded_text_file(
                WEB_SEARCH_LEGACY_API_KEY_PATH,
                encoding="utf-8-sig",
                limit=_MAX_LEGACY_API_KEY_BYTES,
            ).strip()
        except (OSError, ValueError):
            return None
        return normalized or None
    return None


def _resolve_provider_api_key(
    provider: str,
    *,
    access: KeyAccessContext,
    purpose: KeyPurpose = "chat",
    embedded_api_key: str | None = None,
    settings_api_keys: dict[str, str] | None = None,
    api_keys_path: Path = API_KEYS_PATH,
) -> str | None:
    """Resolve an owner provider key for one principal and purpose.

    ADR-0007: the owner principal may use its configured key; any
    other principal needs an explicit bounded delegation for exactly
    this provider and purpose, otherwise the refusal is explicit
    (:class:`ProviderKeyDelegationRequired`), never a silent owner
    key and never a bare ``None`` that a brain would refill from the
    process environment. Credential-backed providers are gated
    whether or not a key is currently configured, so the refusal does
    not oracle key presence. The local provider and unknown providers
    carry no owner credential by themselves: they are gated only when
    a key actually exists (env, saved, or embedded in the persisted
    model config), which is then an owner credential like any other.
    """
    if is_chatgpt_plan_provider(provider):
        # No provider key exists on this route; the subscription grant
        # is owner-checked separately (require_chatgpt_plan).
        return None
    if provider in PROVIDER_API_KEY_ENV and provider != "local":
        access.require(provider, purpose)
    env_key = _load_provider_env_api_key(provider)
    if env_key is not None:
        access.require(provider, purpose)
        return env_key
    legacy_key = _load_legacy_tool_api_key(provider, purpose)
    if legacy_key is not None:
        access.require(provider, purpose)
        return legacy_key
    saved = (
        settings_api_keys
        if settings_api_keys is not None
        else _load_provider_api_keys(api_keys_path=api_keys_path)
    )
    saved_key = saved.get(provider, "").strip()
    if saved_key:
        access.require(provider, purpose)
        return saved_key
    embedded = (embedded_api_key or "").strip()
    if embedded:
        access.require(provider, purpose)
        return embedded
    return None


def _provider_key_handle(
    provider: str,
    *,
    access: KeyAccessContext,
    purpose: KeyPurpose = "chat",
    embedded_api_key: str | None = None,
    api_keys_path: Path = API_KEYS_PATH,
) -> Callable[[], str | None]:
    """Bounded credential handle: re-resolve (and re-gate) per use.

    Long-lived consumers (a scoped Agent's brain, its embeddings
    index) hold this callable instead of the raw key, so an expired
    or revoked delegation stops working at the next provider request
    instead of lasting until the Agent is rebuilt (ADR-0007: the rule
    is checked on each use or via a bounded handle). Key rotation is
    picked up the same way. The initial resolve at issuance is the
    caller's job, so construction-time refusal stays explicit.
    """

    def _handle() -> str | None:
        return _resolve_provider_api_key(
            provider,
            access=access,
            purpose=purpose,
            embedded_api_key=embedded_api_key,
            api_keys_path=api_keys_path,
        )

    return _handle


def _provider_api_key_source(
    provider: str,
    *,
    settings_api_keys: dict[str, str] | None = None,
    api_keys_path: Path = API_KEYS_PATH,
) -> Literal["env", "file", "missing"]:
    if _load_provider_env_api_key(provider) is not None:
        return "env"
    if provider == "openai" and os.getenv(STT_LEGACY_API_KEY_ENV, "").strip():
        # The resolver accepts the legacy STT env key for openai
        # (purpose-scoped to STT); presence reporting must agree or
        # Settings shows "no key" while STT works.
        return "env"
    saved = (
        settings_api_keys
        if settings_api_keys is not None
        else _load_provider_api_keys(api_keys_path=api_keys_path)
    )
    if saved.get(provider, "").strip():
        return "file"
    return "missing"


def _validate_provider_api_key(provider: str, api_key: str) -> str | None:
    normalized_key = api_key.strip()
    if provider not in API_KEY_SETTINGS_PROVIDERS:
        return f"Неизвестный provider: {provider}."
    if not normalized_key:
        return f"API-ключ для {provider} не должен быть пустым."
    try:
        endpoint = (
            OPENAI_MODELS_ENDPOINT if provider == "openai" else _provider_models_endpoint(provider)
        )
        # Only the status is judged; stream + close so an unbounded
        # body is never downloaded for a check that reads none of it.
        response = requests.get(
            endpoint,
            headers={"Authorization": f"Bearer {normalized_key}"},
            timeout=MODEL_FETCH_TIMEOUT,
            stream=True,
        )
        try:
            response.raise_for_status()
        finally:
            close_response_quietly(response)
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else None
        status_suffix = f" (HTTP {status_code})" if status_code is not None else ""
        return f"API-ключ для {provider} отклонён провайдером{status_suffix}."
    except requests.RequestException as exc:
        return f"Не удалось проверить API-ключ для {provider}: {exc}."
    return None


def _provider_settings_payload(
    *,
    ui_settings_path: Path = UI_SETTINGS_PATH,
    api_keys_path: Path = API_KEYS_PATH,
    include_custom_providers: bool = True,
) -> list[dict[str, JSONValue]]:
    local_endpoint = (
        os.getenv("LOCAL_LLM_URL", DEFAULT_LOCAL_ENDPOINT).strip() or DEFAULT_LOCAL_ENDPOINT
    )
    saved_api_keys = _load_provider_api_keys(api_keys_path=api_keys_path)
    runtime_checks = _load_provider_runtime_checks(ui_settings_path=ui_settings_path)

    def _runtime_status(provider: str, source: str) -> dict[str, JSONValue]:
        item = runtime_checks.get(provider, {})
        valid_raw = item.get("api_key_valid")
        error_raw = item.get("last_check_error")
        checked_raw = item.get("last_checked_at")
        # A runtime check describes a key that was present when it
        # ran. If the key is now missing (e.g. it lived in a code
        # tree a deploy replaced), the check is stale history, not a
        # current "key valid": suppress the verdict and say so
        # explicitly instead of showing valid + missing together.
        stale = source == "missing" and (
            isinstance(valid_raw, bool) or isinstance(checked_raw, str)
        )
        return {
            "api_key_valid": (
                None if stale else valid_raw if isinstance(valid_raw, bool) else None
            ),
            "api_key_check_stale": stale,
            "api_key_missing": source == "missing",
            "last_check_error": error_raw if isinstance(error_raw, str) else None,
            "last_checked_at": checked_raw if isinstance(checked_raw, str) else None,
        }

    def _source(provider: str) -> str:
        return _provider_api_key_source(
            provider,
            settings_api_keys=saved_api_keys,
            api_keys_path=api_keys_path,
        )

    def _key_status(provider: str) -> dict[str, JSONValue]:
        # Presence metadata for the owner/admin settings surface only;
        # the key itself is never materialized for a payload.
        source = _source(provider)
        return {
            "api_key_set": source != "missing",
            "api_key_stored": bool(saved_api_keys.get(provider, "").strip()),
            "api_key_source": source,
        }

    builtins: list[dict[str, JSONValue]] = [
        {
            "provider": "xai",
            "api_key_env": "XAI_API_KEY",
            **_key_status("xai"),
            "endpoint": XAI_MODELS_ENDPOINT,
            **_runtime_status("xai", _source("xai")),
        },
        {
            "provider": "openrouter",
            "api_key_env": "OPENROUTER_API_KEY",
            **_key_status("openrouter"),
            "endpoint": OPENROUTER_MODELS_ENDPOINT,
            **_runtime_status("openrouter", _source("openrouter")),
        },
        {
            "provider": "local",
            "api_key_env": "LOCAL_LLM_API_KEY",
            **_key_status("local"),
            "endpoint": local_endpoint,
            **_runtime_status("local", _source("local")),
        },
        {
            "provider": "inception",
            "api_key_env": "INCEPTION_API_KEY",
            **_key_status("inception"),
            "endpoint": _inception_models_endpoint(),
            **_runtime_status("inception", _source("inception")),
        },
        {
            "provider": "deepseek",
            "api_key_env": "DEEPSEEK_API_KEY",
            **_key_status("deepseek"),
            "endpoint": DEEPSEEK_MODELS_ENDPOINT,
            **_runtime_status("deepseek", _source("deepseek")),
        },
        {
            "provider": "openai",
            "api_key_env": "OPENAI_API_KEY",
            **_key_status("openai"),
            "endpoint": OPENAI_STT_ENDPOINT,
            **_runtime_status("openai", _source("openai")),
        },
    ]
    if include_custom_providers:
        for provider_id, instance in _load_provider_instances(
            ui_settings_path=ui_settings_path
        ).items():
            builtins.append(
                {
                    "provider": provider_id,
                    "display_name": instance["display_name"],
                    "base_url": instance["base_url"],
                    "api_key_env": "",
                    **_key_status(provider_id),
                    "endpoint": f"{instance['base_url']}/models",
                    **_runtime_status(provider_id, _source(provider_id)),
                }
            )
    return builtins


def _tts_settings_payload(*, api_keys_path: Path = API_KEYS_PATH) -> dict[str, JSONValue]:
    config = TtsConfig()
    api_key_source = _provider_api_key_source("openai", api_keys_path=api_keys_path)
    model = config.resolve_model()
    voice = config.resolve_voice()
    format_value = config.resolve_format()
    return {
        "provider": "openai",
        "api_key_env": "OPENAI_API_KEY",
        "api_key_set": api_key_source != "missing",
        "endpoint": OPENAI_TTS_ENDPOINT,
        "model": model,
        "voice": voice,
        "format": format_value,
        "api_key_source": api_key_source,
    }
