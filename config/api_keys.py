from __future__ import annotations

import logging
import stat
from pathlib import Path

from config.private_json import write_private_json
from config.state_paths import API_KEYS_PATH, LEGACY_API_KEYS_PATH
from llm.strict_json import loads_strict, read_bounded_text_file

logger = logging.getLogger("SlavikAI.ApiKeys")

# Persistent state (.run/), not the code tree: a deploy unpacks a
# fresh tree and only .run survives (see config/state_paths.py).
DEFAULT_API_KEYS_PATH = API_KEYS_PATH


class ApiKeyStoreError(RuntimeError):
    """Raised when the on-disk API key store cannot be read safely."""


def migrate_legacy_api_keys(
    *,
    state_path: Path = DEFAULT_API_KEYS_PATH,
    legacy_path: Path = LEGACY_API_KEYS_PATH,
) -> bool:
    """Merge legacy in-tree keys into persistent state, once.

    Providers already in state win; legacy-only providers are carried
    over (keys entered under different deploys ended up scattered
    across trees). The legacy file is unlinked after a successful
    merge so deleting a key in state cannot resurrect it. A symlinked
    legacy file is refused. Values are never logged.
    """
    try:
        legacy_stat = legacy_path.lstat()
    except FileNotFoundError:
        return False
    if legacy_path.is_symlink() or not stat.S_ISREG(legacy_stat.st_mode):
        logger.warning("refusing to migrate non-regular legacy api_keys.json")
        return False
    legacy_keys = _read_api_keys(legacy_path)
    if not legacy_keys:
        return False
    state_keys = _read_api_keys(state_path) if state_path.exists() else {}
    merged = {**legacy_keys, **state_keys}
    if merged != state_keys:
        _write_api_keys(merged, path=state_path)
    try:
        legacy_path.unlink()
    except OSError:
        logger.warning("migrated api_keys.json but could not remove the legacy copy")
    logger.info(
        "migrated legacy api_keys.json providers=%s into persistent state",
        sorted(legacy_keys),
    )
    return True


def load_api_keys(*, path: Path = DEFAULT_API_KEYS_PATH) -> dict[str, str]:
    if path == DEFAULT_API_KEYS_PATH:
        migrate_legacy_api_keys()
    return _read_api_keys(path)


def _read_api_keys(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        # Strict: duplicate provider entries must not silently replace
        # the credential actually used (last-wins), a lone-surrogate
        # credential would crash UTF-8 use far from here, and deep
        # nesting must stay inside ApiKeyStoreError, not RecursionError.
        raw: object = loads_strict(
            read_bounded_text_file(path, encoding="utf-8-sig"),
            duplicate_key_prefix="duplicate api_keys key",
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
    if path == DEFAULT_API_KEYS_PATH:
        # Carry legacy-only providers over before this save replaces
        # the file, so a save cannot silently drop them.
        migrate_legacy_api_keys()
    _write_api_keys(api_keys, path=path)


def _write_api_keys(api_keys: dict[str, str], *, path: Path) -> None:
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
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        write_private_json(path, normalized, sort_keys=True)
    except OSError as exc:
        raise ApiKeyStoreError(f"Не удалось сохранить API-ключи: {exc}") from exc
