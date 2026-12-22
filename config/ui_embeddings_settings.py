from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

from config.api_keys import DEFAULT_API_KEYS_PATH, load_api_keys
from config.private_json import write_private_json
from llm.strict_json import loads_strict, read_bounded_text_file

EmbeddingsProvider = Literal["local", "openai"]

DEFAULT_UI_SETTINGS_PATH: Final[Path] = (
    Path(__file__).resolve().parent.parent / ".run" / "ui_settings.json"
)
DEFAULT_EMBEDDINGS_PROVIDER: Final[EmbeddingsProvider] = "local"
DEFAULT_LOCAL_EMBEDDINGS_MODEL: Final[str] = "all-MiniLM-L6-v2"
DEFAULT_OPENAI_EMBEDDINGS_MODEL: Final[str] = "text-embedding-3-small"


@dataclass(frozen=True)
class UIEmbeddingsSettings:
    provider: EmbeddingsProvider = DEFAULT_EMBEDDINGS_PROVIDER
    local_model: str = DEFAULT_LOCAL_EMBEDDINGS_MODEL
    openai_model: str = DEFAULT_OPENAI_EMBEDDINGS_MODEL


def _load_ui_settings_blob(path: Path = DEFAULT_UI_SETTINGS_PATH) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        # Strict: a duplicated provider key must not silently switch
        # embeddings from local to a remote provider (last-wins);
        # rejection degrades to the local defaults below.
        raw = loads_strict(
            read_bounded_text_file(path, encoding="utf-8-sig"),
            duplicate_key_prefix="duplicate ui settings key",
        )
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(raw, dict):
        return {}
    return raw


def _save_ui_settings_blob(
    payload: dict[str, object],
    path: Path = DEFAULT_UI_SETTINGS_PATH,
) -> None:
    write_private_json(path, payload)


def _normalize_provider(value: object) -> EmbeddingsProvider:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"local", "openai"}:
            return cast(EmbeddingsProvider, normalized)
    return DEFAULT_EMBEDDINGS_PROVIDER


def _normalize_model(value: object, *, default: str) -> str:
    if isinstance(value, str):
        normalized = value.strip()
        if normalized:
            return normalized
    return default


def load_ui_embeddings_settings(path: Path = DEFAULT_UI_SETTINGS_PATH) -> UIEmbeddingsSettings:
    payload = _load_ui_settings_blob(path)
    memory_raw = payload.get("memory")
    if not isinstance(memory_raw, dict):
        return UIEmbeddingsSettings()

    embeddings_raw = memory_raw.get("embeddings")
    if isinstance(embeddings_raw, dict):
        provider = _normalize_provider(embeddings_raw.get("provider"))
        local_model = _normalize_model(
            embeddings_raw.get("local_model"),
            default=DEFAULT_LOCAL_EMBEDDINGS_MODEL,
        )
        openai_model = _normalize_model(
            embeddings_raw.get("openai_model"),
            default=DEFAULT_OPENAI_EMBEDDINGS_MODEL,
        )
        return UIEmbeddingsSettings(
            provider=provider,
            local_model=local_model,
            openai_model=openai_model,
        )

    # Backward compatibility with legacy settings.memory.embeddings_model
    legacy_model = _normalize_model(
        memory_raw.get("embeddings_model"),
        default=DEFAULT_LOCAL_EMBEDDINGS_MODEL,
    )
    return UIEmbeddingsSettings(
        provider="local",
        local_model=legacy_model,
        openai_model=DEFAULT_OPENAI_EMBEDDINGS_MODEL,
    )


def save_ui_embeddings_settings(
    settings: UIEmbeddingsSettings,
    path: Path = DEFAULT_UI_SETTINGS_PATH,
) -> None:
    payload = _load_ui_settings_blob(path)
    memory_raw = payload.get("memory")
    memory_payload: dict[str, object]
    if isinstance(memory_raw, dict):
        memory_payload = dict(memory_raw)
    else:
        memory_payload = {}
    memory_payload["embeddings"] = {
        "provider": settings.provider,
        "local_model": settings.local_model,
        "openai_model": settings.openai_model,
    }
    memory_payload.pop("embeddings_model", None)
    payload["memory"] = memory_payload
    _save_ui_settings_blob(payload, path)


def resolve_openai_api_key(
    path: Path = DEFAULT_UI_SETTINGS_PATH,
    *,
    api_keys_path: Path = DEFAULT_API_KEYS_PATH,
) -> str | None:
    del path
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    return load_api_keys(path=api_keys_path).get("openai")
