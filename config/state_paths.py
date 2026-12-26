"""Single definition of persistent user-state locations.

Deployments unpack each release into a fresh code tree
(``~/.local/opt/slavikai-<sha>``) and symlink ``.run`` to the
persistent state directory. Anything user-owned written inside the
code tree (``config/api_keys.json``, ``config/model_config.json``,
``.env``) therefore vanished on the next deploy while runtime-check
flags in ``.run/ui_settings.json`` survived -- the UI showed "no key"
and "key valid" at the same time. All mutable user state lives under
``STATE_DIR`` (``<root>/.run``); the ``config/`` locations are legacy
read-once migration sources only.

``STATE_DIR`` is deliberately not resolved: on origin ``.run`` is a
symlink to the persistent directory and writes must go through it.
"""

from __future__ import annotations

import logging
import os
import stat
import tempfile
from pathlib import Path
from typing import Final

logger = logging.getLogger("SlavikAI.StatePaths")

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
STATE_DIR: Final[Path] = PROJECT_ROOT / ".run"
LEGACY_CONFIG_DIR: Final[Path] = PROJECT_ROOT / "config"

UI_SETTINGS_PATH: Final[Path] = STATE_DIR / "ui_settings.json"
API_KEYS_PATH: Final[Path] = STATE_DIR / "api_keys.json"
LEGACY_API_KEYS_PATH: Final[Path] = LEGACY_CONFIG_DIR / "api_keys.json"
MODEL_CONFIG_PATH: Final[Path] = STATE_DIR / "model_config.json"
LEGACY_MODEL_CONFIG_PATH: Final[Path] = LEGACY_CONFIG_DIR / "model_config.json"
TOOLS_CONFIG_PATH: Final[Path] = STATE_DIR / "tools.json"
LEGACY_TOOLS_CONFIG_PATH: Final[Path] = LEGACY_CONFIG_DIR / "tools.json"
MEMORY_CONFIG_PATH: Final[Path] = STATE_DIR / "memory.json"
LEGACY_MEMORY_CONFIG_PATH: Final[Path] = LEGACY_CONFIG_DIR / "memory.json"
WEB_SEARCH_KEY_PATH: Final[Path] = STATE_DIR / "web_search_api_key.txt"
LEGACY_WEB_SEARCH_KEY_PATH: Final[Path] = LEGACY_CONFIG_DIR / "web_search_api_key.txt"
STATE_DOTENV_PATH: Final[Path] = STATE_DIR / ".env"
LEGACY_DOTENV_PATH: Final[Path] = PROJECT_ROOT / ".env"

_MAX_MIGRATION_BYTES: Final[int] = 1024 * 1024


def migrate_legacy_state_file(state_path: Path, legacy_path: Path) -> bool:
    """Move a legacy in-tree state file into persistent state, once.

    No-op (``False``) when the state file already exists or the legacy
    file is absent. A symlinked or non-regular legacy file is refused
    (fail-closed, logged by name only): following it could copy a
    foreign secret into state. The copy is atomic and ``0600``
    regardless of the legacy mode; the legacy file is unlinked after
    the state copy is durable so a later delete in state cannot be
    resurrected by re-migration. Content is never logged.
    """
    if state_path.exists() or state_path.is_symlink():
        return False
    try:
        legacy_stat = legacy_path.lstat()
    except FileNotFoundError:
        return False
    if legacy_path.is_symlink() or not stat.S_ISREG(legacy_stat.st_mode):
        logger.warning("refusing to migrate non-regular legacy state file %s", legacy_path.name)
        return False
    if legacy_stat.st_size > _MAX_MIGRATION_BYTES:
        logger.warning("refusing to migrate oversize legacy state file %s", legacy_path.name)
        return False
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(legacy_path, flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or opened.st_size > _MAX_MIGRATION_BYTES:
            logger.warning("refusing to migrate non-regular legacy state file %s", legacy_path.name)
            return False
        chunks: list[bytes] = []
        remaining = _MAX_MIGRATION_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    if len(data) > _MAX_MIGRATION_BYTES:
        logger.warning("refusing to migrate oversize legacy state file %s", legacy_path.name)
        return False
    state_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=state_path.parent,
            prefix=f".{state_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            os.fchmod(handle.fileno(), 0o600)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        # Re-check under the publish step: never overwrite state that
        # appeared while we were copying.
        if state_path.exists() or state_path.is_symlink():
            return False
        os.replace(temp_path, state_path)
        replaced = True
    finally:
        if not replaced and temp_path is not None:
            temp_path.unlink(missing_ok=True)
    try:
        legacy_path.unlink()
    except OSError:
        logger.warning(
            "migrated %s into persistent state but could not remove the legacy copy",
            legacy_path.name,
        )
    logger.info("migrated legacy state file %s into persistent state", legacy_path.name)
    return True
