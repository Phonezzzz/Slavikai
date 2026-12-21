from __future__ import annotations

import json
from pathlib import Path

from config.private_json import write_private_json

DEFAULT_API_KEYS_PATH = Path(__file__).resolve().parent / "api_keys.json"


class ApiKeyStoreError(RuntimeError):
    """Raised when the on-disk API key store cannot be read safely."""


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            # Duplicate provider entries must not silently replace the
            # credential actually used (last-wins). Name no values.
            raise ValueError(f"duplicate api_keys key: {key}")
        result[key] = value
    return result


def load_api_keys(*, path: Path = DEFAULT_API_KEYS_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        raw: object = json.loads(
            path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=_object_without_duplicates,
        )
    except (OSError, ValueError) as exc:
        raise ApiKeyStoreError(f"Не удалось прочитать хранилище API-ключей: {exc}") from exc
    if not isinstance(raw, dict):
        raise ApiKeyStoreError("Хранилище API-ключей должно содержать JSON-объект.")

    api_keys: dict[str, str] = {}
    for provider, value in raw.items():
        if not isinstance(provider, str) or not isinstance(value, str):
            raise ApiKeyStoreError("Хранилище API-ключей содержит некорректную запись.")
        normalized_provider = provider.strip().lower()
        normalized_key = value.strip()
        if normalized_provider and normalized_key:
            if normalized_provider in api_keys:
                # "OpenAI" and " openai " are the same provider after
                # normalization; keeping the last silently would swap
                # the credential in use. Blank entries above keep the
                # existing skip semantics and never collide.
                raise ApiKeyStoreError(
                    "Хранилище API-ключей содержит дублирующегося провайдера "
                    f"после нормализации: {normalized_provider}"
                )
            api_keys[normalized_provider] = normalized_key
    return api_keys


def save_api_keys(api_keys: dict[str, str], *, path: Path = DEFAULT_API_KEYS_PATH) -> None:
    normalized: dict[str, str] = {}
    for provider, value in api_keys.items():
        normalized_provider = provider.strip().lower()
        normalized_key = value.strip()
        if not normalized_provider or not normalized_key:
            # Blank entries keep the existing skip semantics and
            # never collide, exactly as on the load side.
            continue
        if normalized_provider in normalized:
            # Same rule as load_api_keys: "OpenAI" and " openai " are
            # one provider after normalization; writing the last
            # silently would swap the credential in use. Reject
            # before touching the file. Name no key values.
            raise ApiKeyStoreError(
                "Хранилище API-ключей содержит дублирующегося провайдера "
                f"после нормализации: {normalized_provider}"
            )
        normalized[normalized_provider] = normalized_key
    # Preserve the pre-write_private_json error semantics (DOT P3 on #484):
    # a parent-directory creation failure surfaces as the raw OSError, not
    # wrapped in ApiKeyStoreError. write_private_json re-runs this mkdir
    # with exist_ok=True, so it is a no-op once this call succeeds.
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_private_json(path, normalized, sort_keys=True)
    except OSError as exc:
        raise ApiKeyStoreError(f"Не удалось сохранить API-ключи: {exc}") from exc
