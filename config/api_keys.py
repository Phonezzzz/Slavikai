from __future__ import annotations

import hashlib
import hmac
import logging
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from config.private_json import write_private_json
from config.state_paths import API_KEYS_PATH, LEGACY_API_KEYS_PATH
from llm.strict_json import MAX_JSON_FILE_BYTES, loads_strict, read_bounded_text_file

logger = logging.getLogger("SlavikAI.ApiKeys")

# Persistent state (.run/), not the code tree: a deploy unpacks a
# fresh tree and only .run survives (see config/state_paths.py).
DEFAULT_API_KEYS_PATH = API_KEYS_PATH


class ApiKeyStoreError(RuntimeError):
    """Raised when the on-disk API key store cannot be read safely."""


def migrate_legacy_api_keys(
    *,
    state_path: Path | None = None,
    legacy_path: Path | None = None,
) -> bool:
    """Merge legacy in-tree keys into persistent state, once.

    Providers already in state win; legacy-only providers are carried
    over (keys entered under different deploys ended up scattered
    across trees). The legacy file is unlinked after a successful
    merge so deleting a key in state cannot resurrect it. A symlinked
    legacy file is refused. Values are never logged.
    """
    migrated, _legacy_only = _migrate_legacy_api_keys(
        state_path=DEFAULT_API_KEYS_PATH if state_path is None else state_path,
        legacy_path=LEGACY_API_KEYS_PATH if legacy_path is None else legacy_path,
    )
    return migrated


def _migrate_legacy_api_keys(
    *,
    state_path: Path,
    legacy_path: Path,
) -> tuple[bool, dict[str, str]]:
    """As ``migrate_legacy_api_keys``, plus the legacy-only providers.

    The second element is exactly the providers this migration
    carried into state that were not already there -- the set a
    caller that never loaded state could not have seen.
    """
    try:
        legacy_stat = legacy_path.lstat()
    except FileNotFoundError:
        return False, {}
    if legacy_path.is_symlink() or not stat.S_ISREG(legacy_stat.st_mode):
        logger.warning("refusing to migrate non-regular legacy api_keys.json")
        return False, {}
    legacy_keys = _read_api_keys(legacy_path)
    if not legacy_keys:
        return False, {}
    state_keys = _read_api_keys(state_path) if state_path.exists() else {}
    legacy_only = {
        provider: key for provider, key in legacy_keys.items() if provider not in state_keys
    }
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
    return True, legacy_only


def load_api_keys(*, path: Path | None = None) -> dict[str, str]:
    resolved = DEFAULT_API_KEYS_PATH if path is None else path
    if resolved == DEFAULT_API_KEYS_PATH:
        migrate_legacy_api_keys()
    return _read_api_keys(resolved)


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
    return _parse_api_keys(raw)


def _parse_api_keys(raw: object) -> dict[str, str]:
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


# This deliberately does not alter ordinary credential resolution/migration.
# A bounded paid authorization names the private saved DeepSeek key revision
# only, with no silent env fallback or ambiguous legacy migration.
@dataclass(frozen=True, repr=False)
class SavedDeepSeekKeyBinding:
    path: Path
    legacy_path: Path
    _identity: tuple[int, ...] = field(repr=False)
    _bearer: str = field(repr=False)
    revision: str = field(default_factory=lambda: hashlib.sha256(uuid4().bytes).hexdigest())

    def current(self) -> bool:
        return self.bearer() is not None

    def bearer(self) -> str | None:
        try:
            identity, value = _read_saved_deepseek_key(self.path, self.legacy_path)
        except (ApiKeyStoreError, OSError, ValueError):
            return None
        if identity != self._identity or not hmac.compare_digest(value, self._bearer):
            return None
        return value


def _key_file_identity(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_uid,
        info.st_mode,
        info.st_nlink,
    )


def _read_saved_deepseek_key(path: Path, legacy_path: Path) -> tuple[tuple[int, ...], str]:
    if os.getenv("DEEPSEEK_API_KEY", "").strip() or os.path.lexists(legacy_path):
        raise ApiKeyStoreError("Bounded provider credential source ambiguous")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_nlink != 1
                or not 1 <= info.st_size <= MAX_JSON_FILE_BYTES
            ):
                raise ApiKeyStoreError("Bounded saved provider credential unavailable")
            identity = _key_file_identity(info)
            raw = handle.read(MAX_JSON_FILE_BYTES + 1)
            if (
                len(raw) != info.st_size
                or _key_file_identity(os.fstat(handle.fileno())) != identity
                or _key_file_identity(path.lstat()) != identity
                or os.getenv("DEEPSEEK_API_KEY", "").strip()
                or os.path.lexists(legacy_path)
            ):
                raise ApiKeyStoreError("Bounded saved provider credential changed")
        keys = _parse_api_keys(loads_strict(raw.decode("utf-8-sig")))
        value = keys.get("deepseek")
        if (
            not isinstance(value, str)
            or not 1 <= len(value) <= 4096
            or not all(c.isascii() and (c.isalnum() or c in "-._~+/=") for c in value)
        ):
            raise ApiKeyStoreError("Bounded saved provider credential unavailable")
        return identity, value
    except (OSError, ValueError, UnicodeError, ApiKeyStoreError):
        # Do not echo raw parser exceptions: a credential-bearing store is
        # never a diagnostic/log surface.
        raise ApiKeyStoreError("Bounded saved provider credential unavailable") from None


def capture_saved_deepseek_key(
    *, path: Path | None = None, legacy_path: Path | None = None
) -> SavedDeepSeekKeyBinding:
    resolved = DEFAULT_API_KEYS_PATH if path is None else path
    legacy = LEGACY_API_KEYS_PATH if legacy_path is None else legacy_path
    identity, value = _read_saved_deepseek_key(resolved, legacy)
    return SavedDeepSeekKeyBinding(resolved, legacy, identity, value)


def save_api_keys(api_keys: dict[str, str], *, path: Path | None = None) -> None:
    resolved = DEFAULT_API_KEYS_PATH if path is None else path
    if resolved == DEFAULT_API_KEYS_PATH:
        # Merge the caller's keys over the state left by migration
        # for legacy-only providers: a save that happens before any
        # load never saw them, and replacing the file with only the
        # caller's dict would silently drop the keys migration just
        # carried over. Providers already in state before migration
        # keep authoritative-save semantics (omission deletes, as
        # the settings handler relies on), and a provider the caller
        # names explicitly -- blank meaning delete -- always wins
        # over the preserved legacy value.
        _migrated, legacy_only = _migrate_legacy_api_keys(
            state_path=resolved,
            legacy_path=LEGACY_API_KEYS_PATH,
        )
        if legacy_only:
            explicit = {provider.strip().lower() for provider in api_keys if provider.strip()}
            preserved = {
                provider: key for provider, key in legacy_only.items() if provider not in explicit
            }
            api_keys = {**preserved, **api_keys}
    _write_api_keys(api_keys, path=resolved)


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
