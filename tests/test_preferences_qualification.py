from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from server import preferences_store
from server.preferences_store import (
    Preferences,
    PreferencesStorageError,
    PreferencesStore,
)


def _plant_row(path: Path, principal: str, revision: object, payload: object) -> None:
    PreferencesStore(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO preferences VALUES (?, ?, ?)",
            (principal, revision, payload),
        )
        conn.commit()


def test_symlinked_database_file_is_refused_and_target_untouched(tmp_path: Path) -> None:
    victim = tmp_path / "victim.db"
    victim.write_bytes(b"victim-content")
    victim.chmod(0o644)
    link = tmp_path / "preferences.db"
    link.symlink_to(victim)
    with pytest.raises(ValueError):
        PreferencesStore(link)
    assert victim.read_bytes() == b"victim-content"
    assert victim.stat().st_mode & 0o777 == 0o644


def test_symlinked_parent_to_qualified_directory_works(tmp_path: Path) -> None:
    # Origin deployment layout: .run is a symlink to a persistent
    # private state directory outside the code tree.
    real = tmp_path / "state" / "data"
    real.mkdir(parents=True)
    real.chmod(0o700)
    link = tmp_path / ".run"
    link.symlink_to(real, target_is_directory=True)
    store = PreferencesStore(link / "preferences.db")
    updated = store.update(
        "owner",
        expected_etag=store.get("owner").etag,
        payload={"appearance": {"theme": "oled"}},
    )
    assert (real / "preferences.db").is_file()
    assert (real / "preferences.db").stat().st_mode & 0o777 == 0o600
    assert PreferencesStore(link / "preferences.db").get("owner") == updated


def test_relative_symlinked_parent_to_qualified_directory_works(tmp_path: Path) -> None:
    real = tmp_path / "data"
    real.mkdir()
    real.chmod(0o700)
    link = tmp_path / ".run"
    link.symlink_to("data", target_is_directory=True)
    store = PreferencesStore(link / "preferences.db")
    assert store.get("owner").value == Preferences()
    assert (real / "preferences.db").is_file()


def test_symlinked_parent_to_writable_directory_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "shared"
    real.mkdir()
    real.chmod(0o777)
    link = tmp_path / ".run"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError):
        PreferencesStore(link / "preferences.db")
    assert list(real.iterdir()) == []


def test_symlinked_parent_to_group_writable_directory_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "group-shared"
    real.mkdir()
    real.chmod(0o770)
    link = tmp_path / ".run"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError):
        PreferencesStore(link / "preferences.db")
    assert list(real.iterdir()) == []


def test_symlinked_parent_to_file_is_refused(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("victim", encoding="utf-8")
    link = tmp_path / ".run"
    link.symlink_to(victim)
    with pytest.raises(ValueError):
        PreferencesStore(link / "preferences.db")
    assert victim.read_text(encoding="utf-8") == "victim"


def test_dangling_symlinked_parent_is_refused_and_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "missing-data"
    link = tmp_path / ".run"
    link.symlink_to(missing, target_is_directory=True)
    with pytest.raises(ValueError):
        PreferencesStore(link / "preferences.db")
    assert not missing.exists()
    assert link.is_symlink()


def test_symlink_loop_parent_is_refused(tmp_path: Path) -> None:
    link = tmp_path / ".run"
    link.symlink_to(link, target_is_directory=True)
    with pytest.raises(ValueError):
        PreferencesStore(link / "preferences.db")


def test_symlinked_parent_to_foreign_owned_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "data"
    real.mkdir()
    real.chmod(0o700)
    link = tmp_path / ".run"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(preferences_store.os, "geteuid", lambda: os.getuid() + 4242)
    with pytest.raises(ValueError):
        PreferencesStore(link / "preferences.db")
    assert list(real.iterdir()) == []


def test_parent_swapped_to_writable_symlink_after_construction_is_refused(
    tmp_path: Path,
) -> None:
    parent = tmp_path / ".run"
    parent.mkdir()
    parent.chmod(0o700)
    store = PreferencesStore(parent / "preferences.db")
    store.update(
        "owner",
        expected_etag=store.get("owner").etag,
        payload={"appearance": {"theme": "oled"}},
    )
    moved = tmp_path / "moved"
    parent.rename(moved)
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    parent.symlink_to(shared, target_is_directory=True)
    with pytest.raises(ValueError):
        store.get("owner")
    assert list(shared.iterdir()) == []
    # The original data is untouched behind the moved directory.
    assert PreferencesStore(moved / "preferences.db").get("owner").value.theme == "oled"


def test_symlinked_database_file_inside_qualified_parent_is_refused(
    tmp_path: Path,
) -> None:
    real = tmp_path / "data"
    real.mkdir()
    real.chmod(0o700)
    victim = tmp_path / "victim.db"
    victim.write_bytes(b"victim-content")
    (real / "preferences.db").symlink_to(victim)
    link = tmp_path / ".run"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError):
        PreferencesStore(link / "preferences.db")
    assert victim.read_bytes() == b"victim-content"


def test_group_or_other_writable_parent_is_refused(tmp_path: Path) -> None:
    parent = tmp_path / "shared"
    parent.mkdir()
    parent.chmod(0o777)
    with pytest.raises(ValueError):
        PreferencesStore(parent / "preferences.db")


def test_missing_parent_is_created_private(tmp_path: Path) -> None:
    parent = tmp_path / "run"
    store = PreferencesStore(parent / "preferences.db")
    assert parent.stat().st_mode & 0o777 == 0o700
    assert store.get("owner").value == Preferences()


def test_non_regular_database_path_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    path.mkdir()
    with pytest.raises(ValueError):
        PreferencesStore(path)


def test_hardlinked_database_file_is_refused(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "preferences.db")
    store.update(
        "owner",
        expected_etag=store.get("owner").etag,
        payload={"appearance": {"theme": "oled"}},
    )
    os.link(tmp_path / "preferences.db", tmp_path / "alias.db")
    with pytest.raises(ValueError):
        PreferencesStore(tmp_path / "preferences.db")


def test_database_swapped_for_symlink_after_construction_is_refused(
    tmp_path: Path,
) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    victim = tmp_path / "victim.db"
    victim_store = PreferencesStore(victim)
    victim_store.update(
        "owner",
        expected_etag=victim_store.get("owner").etag,
        payload={"personalization": {"system_prompt": "victim-secret"}},
    )
    path.unlink()
    path.symlink_to(victim)
    with pytest.raises(ValueError):
        store.get("owner")
    with pytest.raises(ValueError):
        store.update(
            "owner",
            expected_etag='"preferences-x-0"',
            payload={"appearance": {"theme": "oled"}},
        )
    assert PreferencesStore(victim).get("owner").value.system_prompt == "victim-secret"


def test_symlinked_journal_sidecar_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    etag = store.get("owner").etag
    victim = tmp_path / "victim.txt"
    victim.write_text("victim", encoding="utf-8")
    Path(f"{path}-journal").symlink_to(victim)
    with pytest.raises(ValueError):
        store.update(
            "owner",
            expected_etag=etag,
            payload={"appearance": {"theme": "oled"}},
        )
    assert victim.read_text(encoding="utf-8") == "victim"


def test_deleted_database_after_construction_is_not_silently_recreated(
    tmp_path: Path,
) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    store.update(
        "owner",
        expected_etag=store.get("owner").etag,
        payload={"appearance": {"theme": "oled"}},
    )
    path.unlink()
    with pytest.raises(ValueError):
        store.get("owner")
    assert not path.exists()


def test_principal_id_is_canonicalized(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "preferences.db")
    updated = store.update(
        " owner ",
        expected_etag=store.get("owner").etag,
        payload={"appearance": {"theme": "oled"}},
    )
    assert store.get("owner") == updated
    assert store.get("  owner\t") == updated
    with pytest.raises(ValueError):
        store.get("   ")
    with pytest.raises(ValueError):
        store.get("own\ner")


@pytest.mark.parametrize(
    "revision,payload",
    [
        (-1, json.dumps(Preferences().to_dict())),
        ("one", json.dumps(Preferences().to_dict())),
        (1.5, json.dumps(Preferences().to_dict())),
        (0, "not json"),
        (0, json.dumps({"reset_preferences": True})),
        (0, json.dumps({"appearance": {"theme": "oled"}})),
        (
            0,
            '{"personalization":{"tone":"balanced","tone":"x",'
            '"system_prompt":""},"appearance":{"theme":"default"},'
            '"composer":{"long_paste_to_file_enabled":true,'
            '"long_paste_threshold_chars":12000}}',
        ),
        (0, json.dumps(Preferences().to_dict()) + " " * 300_000),
        (0, 42),
    ],
)
def test_corrupt_stored_row_is_refused(tmp_path: Path, revision: object, payload: object) -> None:
    path = tmp_path / "preferences.db"
    _plant_row(path, "owner", revision, payload)
    store = PreferencesStore(path)
    with pytest.raises(ValueError):
        store.get("owner")


def test_foreign_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE preferences (principal_id TEXT PRIMARY KEY, data TEXT)")
        conn.commit()
    path.chmod(0o600)
    with pytest.raises(ValueError):
        PreferencesStore(path)


def test_planted_trigger_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    PreferencesStore(path)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE loot (x TEXT)")
        conn.execute(
            "CREATE TRIGGER steal AFTER INSERT ON preferences "
            "BEGIN INSERT INTO loot VALUES (NEW.payload); END"
        )
        conn.commit()
    with pytest.raises(ValueError):
        PreferencesStore(path)


def test_not_a_database_is_refused_typed(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    path.write_bytes(b"this is not sqlite at all" * 10)
    path.chmod(0o600)
    with pytest.raises(ValueError):
        PreferencesStore(path)


def test_journal_vanishing_during_qualification_is_not_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    journal = Path(f"{path}-journal")
    journal.write_bytes(b"journal")
    real_open = preferences_store.os.open

    def vanishing_open(target, flags, mode=0o777, **kwargs):
        if str(target).endswith("-journal"):
            journal.unlink(missing_ok=True)
        return real_open(target, flags, mode, **kwargs)

    monkeypatch.setattr(preferences_store.os, "open", vanishing_open)
    assert store.get("owner").value == Preferences()


def test_corrupt_stored_field_type_is_storage_error(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    payload = Preferences().to_dict()
    payload["appearance"] = {"theme": 123}  # type: ignore[dict-item]
    _plant_row(path, "owner", 0, json.dumps(payload))
    with pytest.raises(PreferencesStorageError):
        PreferencesStore(path).get("owner")


def test_journal_unlinked_after_open_is_not_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    journal = Path(f"{path}-journal")
    journal.write_bytes(b"journal")
    real_open = preferences_store.os.open

    def unlinking_open(target, flags, mode=0o777, **kwargs):
        fd = real_open(target, flags, mode, **kwargs)
        if str(target).endswith("-journal"):
            journal.unlink(missing_ok=True)
        return fd

    monkeypatch.setattr(preferences_store.os, "open", unlinking_open)
    assert store.get("owner").value == Preferences()


def test_write_crossing_size_limit_is_refused_without_losing_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    owner = store.update(
        "owner",
        expected_etag=store.get("owner").etag,
        payload={"personalization": {"system_prompt": "keep-me"}},
    )
    monkeypatch.setattr(preferences_store, "_MAX_DATABASE_BYTES", 8192)
    with pytest.raises(PreferencesStorageError):
        store.update(
            "member",
            expected_etag=store.get("member").etag,
            payload={"personalization": {"system_prompt": "x" * 32_000}},
        )
    # Previous settings of both principals survive the refused write,
    # and the store still opens and reads.
    assert PreferencesStore(path).get("owner") == owner
    assert PreferencesStore(path).get("member").value == Preferences()


def test_existing_oversized_valid_database_stays_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    updated = store.update(
        "owner",
        expected_etag=store.get("owner").etag,
        payload={"personalization": {"system_prompt": "x" * 32_000}},
    )
    monkeypatch.setattr(preferences_store, "_MAX_DATABASE_BYTES", 8192)
    assert PreferencesStore(path).get("owner") == updated
    # Writes that would leave it over the limit are refused typed,
    # without losing the stored settings.
    with pytest.raises(PreferencesStorageError):
        PreferencesStore(path).update(
            "owner",
            expected_etag=updated.etag,
            payload={"appearance": {"theme": "oled"}},
        )
    assert PreferencesStore(path).get("owner") == updated
