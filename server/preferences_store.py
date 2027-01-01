from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from shared.identity import principal_subject
from shared.models import JSONValue

PERSONAL_FIELDS = frozenset(
    {"personalization", "appearance", "composer", "manual_speech", "reset_preferences"}
)

APPEARANCE_THEMES = ("default", "oled", "warm")
# Legacy named bubble tones remain valid alongside exact RGB colors.
USER_MESSAGE_COLORS = ("graphite", "brown", "warm-gray", "olive", "burgundy")
DEFAULT_USER_MESSAGE_COLOR = "graphite"

# The store holds every principal's personal system prompt in one
# SQLite file under ``.run/``.  It is opened by pathname on every
# get/update, so the pathname itself is part of the trust boundary:
# a pre-planted symlink at the file or a SQLite sidecar
# (-journal/-wal/-shm) must never redirect reads, writes, or the
# mode-tightening chmod to a foreign target.  The parent directory
# itself may be a symlink -- the origin deployment points ``.run``
# at a persistent state directory outside the code tree -- but only
# when both the link and its resolved target are qualified: owned
# by the effective user, a real directory, and not group/other
# writable.  A symlink to a foreign, widely writable, dangling, or
# non-directory target is refused exactly like a planted file link.
# A stored row that this code could not have written (foreign schema,
# planted trigger, non-canonical revision/payload) is corruption,
# not data to interpret leniently.  Qualification runs before every
# connect, not only at construction, because the file can be swapped
# after the store is built.  The remaining race -- swapping the
# pathname between qualification and sqlite3.connect -- is not
# claimed closed: SQLite opens by pathname, so the guarantee is
# against pre-planted entries, like the browser profile pathname
# handed to Chromium.  Ancestors above the parent directory are not
# qualified.
_MAX_DATABASE_BYTES = 16 * 1024 * 1024
_MAX_STORED_PAYLOAD_CHARS = 262_144
_MAX_REVISION = 2**62
_SIDECAR_SUFFIXES = ("-journal", "-wal", "-shm")
_EXPECTED_COLUMNS = [
    ("principal_id", "TEXT", 1),
    ("revision", "INTEGER", 0),
    ("payload", "TEXT", 0),
]


class PreferencesConflictError(Exception):
    pass


class PreferencesStorageError(ValueError):
    """The on-disk preferences store is not the file this code owns."""


@dataclass(frozen=True)
class Preferences:
    tone: str = "balanced"
    system_prompt: str = ""
    theme: str = "default"
    user_message_color: str = DEFAULT_USER_MESSAGE_COLOR
    long_paste_to_file_enabled: bool = True
    long_paste_threshold_chars: int = 12_000
    manual_listen_enabled: bool = False
    manual_voice: str | None = None

    def to_dict(self) -> dict[str, JSONValue]:
        manual_speech: dict[str, JSONValue] = {"listen_enabled": self.manual_listen_enabled}
        if self.manual_voice is not None:
            manual_speech["voice"] = self.manual_voice
        return {
            "personalization": {"tone": self.tone, "system_prompt": self.system_prompt},
            "appearance": {
                "theme": self.theme,
                "user_message_color": self.user_message_color,
            },
            "manual_speech": manual_speech,
            "composer": {
                "long_paste_to_file_enabled": self.long_paste_to_file_enabled,
                "long_paste_threshold_chars": self.long_paste_threshold_chars,
            },
        }

    def patched(self, payload: dict[str, object]) -> Preferences:
        if not payload or set(payload) - PERSONAL_FIELDS:
            raise ValueError("Нужны только личные настройки.")
        if "reset_preferences" in payload:
            if set(payload) != {"reset_preferences"} or payload["reset_preferences"] is not True:
                raise ValueError("Сброс личных настроек выполняется отдельным запросом.")
            return Preferences()
        result = self
        for group, value in payload.items():
            if not isinstance(value, dict):
                raise ValueError(f"{group} должен быть объектом.")
            fields = {
                "personalization": {"tone", "system_prompt"},
                "appearance": {"theme", "user_message_color"},
                "composer": {"long_paste_to_file_enabled", "long_paste_threshold_chars"},
                "manual_speech": {"listen_enabled", "voice"},
            }[group]
            if not value or set(value) - fields:
                raise ValueError(f"Неизвестные или отсутствующие поля {group}.")
            for name, item in value.items():
                if name == "tone":
                    if not isinstance(item, str) or not item.strip() or len(item) > 64:
                        raise ValueError("tone должен быть непустой строкой до 64 символов.")
                    result = replace(result, tone=item.strip())
                elif name == "system_prompt":
                    if not isinstance(item, str) or len(item) > 32_000:
                        raise ValueError("system_prompt должен быть строкой до 32000 символов.")
                    result = replace(result, system_prompt=item)
                elif name == "theme":
                    if item not in APPEARANCE_THEMES:
                        raise ValueError("theme должен быть default, oled или warm.")
                    result = replace(result, theme=cast(str, item))
                elif name == "user_message_color":
                    if not isinstance(item, str) or (
                        item not in USER_MESSAGE_COLORS
                        and re.fullmatch(r"#[0-9A-Fa-f]{6}", item) is None
                    ):
                        raise ValueError(
                            "user_message_color должен быть допустимым цветом или #RRGGBB."
                        )
                    result = replace(result, user_message_color=item)
                elif name == "listen_enabled":
                    if not isinstance(item, bool):
                        raise ValueError("listen_enabled должен быть bool.")
                    result = replace(result, manual_listen_enabled=item)
                elif name == "voice":
                    if item is not None and (
                        not isinstance(item, str)
                        or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", item) is None
                    ):
                        raise ValueError(
                            "voice должен быть идентификатором до 64 ASCII-символов или null."
                        )
                    result = replace(result, manual_voice=item)
                elif name == "long_paste_to_file_enabled":
                    if not isinstance(item, bool):
                        raise ValueError("long_paste_to_file_enabled должен быть bool.")
                    result = replace(result, long_paste_to_file_enabled=item)
                else:
                    if (
                        isinstance(item, bool)
                        or not isinstance(item, int)
                        or not 1000 <= item <= 80000
                    ):
                        raise ValueError(
                            "long_paste_threshold_chars должен быть int в 1000..80000."
                        )
                    result = replace(result, long_paste_threshold_chars=item)
        return result


@dataclass(frozen=True)
class PreferencesSnapshot:
    value: Preferences
    revision: int
    principal_id: str

    @property
    def subject(self) -> str:
        return principal_subject(self.principal_id)

    @property
    def etag(self) -> str:
        return f'"preferences-{self.subject}-{self.revision}"'


def _canonical_principal(principal_id: str) -> str:
    if not isinstance(principal_id, str):
        raise ValueError("principal_id обязателен.")
    canonical = principal_id.strip()
    if (
        not canonical
        or len(canonical) > 512
        or any(ord(char) < 32 or ord(char) == 127 for char in canonical)
    ):
        raise ValueError("principal_id обязателен.")
    return canonical


def _qualify_parent(parent: Path) -> None:
    try:
        info = parent.lstat()
    except FileNotFoundError:
        try:
            parent.mkdir(parents=True, mode=0o700)
        except FileExistsError:
            # Raced with another creator: fall through and qualify
            # whatever now sits at the pathname instead of trusting
            # the earlier absence.
            info = parent.lstat()
        except OSError:
            raise PreferencesStorageError("Каталог личных настроек недоступен.") from None
        else:
            # Tighten through an O_NOFOLLOW fd: a pathname chmod
            # could be redirected if the fresh directory were
            # swapped for a symlink in between.
            try:
                fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            except OSError:
                raise PreferencesStorageError(
                    "Каталог личных настроек не является каталогом."
                ) from None
            try:
                os.fchmod(fd, 0o700)
            finally:
                os.close(fd)
            info = parent.lstat()
    if stat.S_ISLNK(info.st_mode):
        # The origin deployment symlinks ``.run`` to its persistent
        # state directory.  The link itself must be ours; the target
        # is qualified through the fd below, which resolves the
        # whole chain at open time, so a dangling link, a loop, or a
        # link to a file fails the open and is refused.
        if info.st_uid != os.geteuid():
            raise PreferencesStorageError("Каталог личных настроек принадлежит другому владельцу.")
    elif not stat.S_ISDIR(info.st_mode):
        raise PreferencesStorageError("Каталог личных настроек не является каталогом.")
    try:
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        raise PreferencesStorageError("Каталог личных настроек не является каталогом.") from None
    try:
        target = os.fstat(fd)
    finally:
        os.close(fd)
    if not stat.S_ISDIR(target.st_mode):
        raise PreferencesStorageError("Каталог личных настроек не является каталогом.")
    if target.st_uid != os.geteuid():
        raise PreferencesStorageError("Каталог личных настроек принадлежит другому владельцу.")
    if target.st_mode & 0o022:
        raise PreferencesStorageError("Каталог личных настроек доступен для записи другим.")


def _qualify_file(path: Path, *, create: bool) -> None:
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC
    if create:
        flags |= os.O_CREAT
    try:
        fd = os.open(path, flags, 0o600)
    except FileNotFoundError:
        raise PreferencesStorageError("Файл личных настроек отсутствует.") from None
    except OSError:
        raise PreferencesStorageError("Файл личных настроек недоступен.") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PreferencesStorageError("Файл личных настроек не является обычным файлом.")
        if info.st_uid != os.geteuid():
            raise PreferencesStorageError("Файл личных настроек принадлежит другому владельцу.")
        if info.st_nlink != 1:
            raise PreferencesStorageError("Файл личных настроек имеет дополнительные ссылки.")
        # No size refusal here: an existing valid database over the
        # write limit must stay readable for every principal.  The
        # limit is enforced in update() before commit instead.
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)


def _qualify_sidecars(path: Path) -> None:
    for suffix in _SIDECAR_SUFFIXES:
        sidecar = Path(f"{path}{suffix}")
        # A rollback journal is created and deleted by every SQLite
        # commit, so a sidecar vanishing between discovery and open
        # is the normal end of a concurrent write, not corruption.
        # Open directly with O_NOFOLLOW (no lstat-then-open window)
        # and treat a vanished sidecar as absent; a pre-planted
        # symlink still fails the open and is refused.
        try:
            fd = os.open(sidecar, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        except OSError:
            raise PreferencesStorageError("Служебный файл личных настроек подменён.") from None
        try:
            info = os.fstat(fd)
            # st_nlink == 0: the concurrent commit already unlinked
            # the journal after our open; it is unreachable by
            # pathname and equally not corruption.
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_nlink not in (0, 1)
            ):
                raise PreferencesStorageError("Служебный файл личных настроек подменён.")
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)


def _validate_schema(conn: sqlite3.Connection, *, require_table: bool) -> None:
    try:
        objects = conn.execute(
            "SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_autoindex_%'"
        ).fetchall()
        columns = [
            (row[1], row[2].upper(), row[5])
            for row in conn.execute("PRAGMA table_info(preferences)").fetchall()
        ]
    except sqlite3.OperationalError:
        raise
    except sqlite3.DatabaseError:
        raise PreferencesStorageError("Повреждены сохранённые личные настройки.") from None
    if not objects and not require_table:
        return
    if objects != [("table", "preferences")] or columns != _EXPECTED_COLUMNS:
        raise PreferencesStorageError("Повреждены сохранённые личные настройки.")


def _parse_stored_payload(raw: object) -> Preferences:
    if not isinstance(raw, str) or len(raw) > _MAX_STORED_PAYLOAD_CHARS:
        raise PreferencesStorageError("Повреждены сохранённые личные настройки.")

    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise PreferencesStorageError("Повреждены сохранённые личные настройки.")
            result[key] = value
        return result

    def reject_constant(_value: str) -> object:
        raise PreferencesStorageError("Повреждены сохранённые личные настройки.")

    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except PreferencesStorageError:
        raise
    except (json.JSONDecodeError, RecursionError):
        raise PreferencesStorageError("Повреждены сохранённые личные настройки.") from None
    if not isinstance(parsed, dict):
        raise PreferencesStorageError("Повреждены сохранённые личные настройки.")
    try:
        value = Preferences().patched(parsed)
    except ValueError:
        raise PreferencesStorageError("Повреждены сохранённые личные настройки.") from None
    # Only the canonical document update() writes is data; a partial
    # patch, a reset marker, or a value patched() would normalize
    # (unstripped tone) was not written by this store.  One legacy
    # shape stays readable: profiles written before user_message_color
    # existed carry appearance without it and read back with the
    # default. Older rows also omit manual speech, which must default off;
    # explicit false is also accepted from earlier consent-aware writers.
    canonical = dict(parsed)
    if "manual_speech" not in canonical:
        canonical["manual_speech"] = {"listen_enabled": False}
    appearance = canonical.get("appearance")
    if isinstance(appearance, dict) and "user_message_color" not in appearance:
        canonical["appearance"] = {**appearance, "user_message_color": DEFAULT_USER_MESSAGE_COLOR}
    if value.to_dict() != canonical:
        raise PreferencesStorageError("Повреждены сохранённые личные настройки.")
    return value


def _database_bytes(conn: sqlite3.Connection) -> int:
    page_count = conn.execute("PRAGMA page_count").fetchone()[0]
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    return int(page_count) * int(page_size)


class PreferencesStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        _qualify_parent(path.parent)
        _qualify_file(path, create=True)
        _qualify_sidecars(path)
        with closing(self._connect()) as conn, conn:
            _validate_schema(conn, require_table=False)
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS preferences "
                    "(principal_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, "
                    "payload TEXT NOT NULL)"
                )
            except sqlite3.OperationalError:
                raise
            except sqlite3.DatabaseError:
                raise PreferencesStorageError("Повреждены сохранённые личные настройки.") from None
            _validate_schema(conn, require_table=True)

    def _connect(self) -> sqlite3.Connection:
        _qualify_parent(self._path.parent)
        _qualify_file(self._path, create=False)
        _qualify_sidecars(self._path)
        conn = sqlite3.connect(self._path, timeout=30.0, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    @staticmethod
    def _read(conn: sqlite3.Connection, principal_id: str) -> PreferencesSnapshot:
        canonical = _canonical_principal(principal_id)
        _validate_schema(conn, require_table=True)
        row = conn.execute(
            "SELECT revision, payload FROM preferences WHERE principal_id = ?", (canonical,)
        ).fetchone()
        if row is None:
            return PreferencesSnapshot(Preferences(), 0, canonical)
        revision = row[0]
        if (
            isinstance(revision, bool)
            or not isinstance(revision, int)
            or not 0 <= revision < _MAX_REVISION
        ):
            raise PreferencesStorageError("Повреждены сохранённые личные настройки.")
        return PreferencesSnapshot(_parse_stored_payload(row[1]), revision, canonical)

    def get(self, principal_id: str) -> PreferencesSnapshot:
        with closing(self._connect()) as conn:
            return self._read(conn, principal_id)

    def update(
        self, principal_id: str, *, expected_etag: str, payload: Mapping[str, object]
    ) -> PreferencesSnapshot:
        canonical = _canonical_principal(principal_id)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._read(conn, canonical)
            if current.etag != expected_etag:
                raise PreferencesConflictError("Настройки изменились или сменился пользователь.")
            updated = PreferencesSnapshot(
                current.value.patched(dict(payload)), current.revision + 1, canonical
            )
            # Keep disabled rows without a saved voice readable by pre-consent readers.
            # The HTTP representation still exposes explicit false; only disk omits it.
            stored_payload = updated.value.to_dict()
            if not updated.value.manual_listen_enabled and updated.value.manual_voice is None:
                del stored_payload["manual_speech"]
            conn.execute(
                "INSERT INTO preferences VALUES (?, ?, ?) ON CONFLICT(principal_id) DO UPDATE "
                "SET revision = excluded.revision, payload = excluded.payload",
                (
                    canonical,
                    updated.revision,
                    json.dumps(stored_payload, ensure_ascii=False),
                ),
            )
            after = _database_bytes(conn)
            if after > _MAX_DATABASE_BYTES:
                # Rollback via the connection context: the previous
                # settings of every principal stay intact.  A write
                # that would leave the database over the limit is
                # refused before commit instead of bricking the next
                # open; reads of an already-oversized valid database
                # are never blocked by the limit.
                raise PreferencesStorageError("Файл личных настроек превышает допустимый размер.")
            return updated
