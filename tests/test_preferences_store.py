import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from server.preferences_store import Preferences, PreferencesConflictError, PreferencesStore


def test_principal_defaults_and_restart(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "preferences.db")
    assert (tmp_path / "preferences.db").stat().st_mode & 0o777 == 0o600
    owner = store.get("owner")
    member = store.get("member")
    assert owner.etag != member.etag
    updated = store.update(
        "owner", expected_etag=owner.etag, payload={"personalization": {"system_prompt": "private"}}
    )
    assert updated.value.system_prompt == "private"
    restored = PreferencesStore(tmp_path / "preferences.db")
    assert restored.get("owner") == updated
    assert restored.get("member").value == Preferences()
    with pytest.raises(PreferencesConflictError):
        store.update(
            "member", expected_etag=updated.etag, payload={"appearance": {"theme": "oled"}}
        )
    assert store.get("member") == member


def test_atomic_validation_reset_and_stale_cas(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "preferences.db")
    first = store.get("owner")
    with pytest.raises(ValueError):
        store.update(
            "owner",
            expected_etag=first.etag,
            payload={
                "appearance": {"theme": "oled"},
                "composer": {"long_paste_threshold_chars": True},
            },
        )
    assert store.get("owner") == first
    updated = store.update(
        "owner", expected_etag=first.etag, payload={"appearance": {"theme": "oled"}}
    )
    reset = store.update("owner", expected_etag=updated.etag, payload={"reset_preferences": True})
    assert reset.value == Preferences()
    assert reset.revision == 2
    with pytest.raises(PreferencesConflictError):
        store.update("owner", expected_etag=first.etag, payload={"appearance": {"theme": "oled"}})


def test_concurrent_writers_preserve_principal_isolation(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "preferences.db")
    etag = store.get("same").etag

    def update(theme):
        try:
            store.update("same", expected_etag=etag, payload={"appearance": {"theme": theme}})
            return "ok"
        except PreferencesConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(update, ["oled", "default"])) == ["conflict", "ok"]
    assert store.get("same").revision == 1
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                store.update,
                p,
                expected_etag=store.get(p).etag,
                payload={"personalization": {"system_prompt": p}},
            )
            for p in ["a", "b"]
        ]
        assert [f.result().value.system_prompt for f in futures] == ["a", "b"]


def test_appearance_theme_and_user_message_color(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "preferences.db")
    first = store.get("owner")
    assert first.value.theme == "default"
    assert first.value.user_message_color == "graphite"
    updated = store.update(
        "owner",
        expected_etag=first.etag,
        payload={"appearance": {"theme": "warm", "user_message_color": "burgundy"}},
    )
    assert updated.value.theme == "warm"
    assert updated.value.user_message_color == "burgundy"
    assert updated.value.to_dict()["appearance"] == {
        "theme": "warm",
        "user_message_color": "burgundy",
    }
    # A partial appearance patch keeps the other field.
    recolored = store.update(
        "owner",
        expected_etag=updated.etag,
        payload={"appearance": {"user_message_color": "olive"}},
    )
    assert recolored.value.theme == "warm"
    assert recolored.value.user_message_color == "olive"
    for payload in (
        {"appearance": {"theme": "sepia"}},
        {"appearance": {"user_message_color": "#3A2A2"}},
        {"appearance": {"user_message_color": "#00000000"}},
        {"appearance": {"user_message_color": "#123456\n"}},
        {"appearance": {"user_message_color": ["#123456"]}},
        {"appearance": {"user_message_color": "blue"}},
    ):
        with pytest.raises(ValueError):
            store.update("owner", expected_etag=recolored.etag, payload=payload)
    assert store.get("owner") == recolored
    custom = store.update(
        "owner",
        expected_etag=recolored.etag,
        payload={"appearance": {"user_message_color": "#fE019A"}},
    )
    assert custom.value.user_message_color == "#fE019A"
    assert custom.value.theme == "warm"
    assert PreferencesStore(tmp_path / "preferences.db").get("owner") == custom
    assert store.get("another").value.user_message_color == "graphite"


def test_legacy_payload_without_user_message_color_is_readable(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    legacy = Preferences(theme="oled").to_dict()
    del legacy["appearance"]["user_message_color"]  # type: ignore[index]
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO preferences VALUES (?, ?, ?)",
            ("owner", 3, json.dumps(legacy)),
        )
    restored = store.get("owner")
    assert restored.revision == 3
    assert restored.value.theme == "oled"
    assert restored.value.user_message_color == "graphite"
    # The next update rewrites the row in canonical form.
    updated = store.update(
        "owner",
        expected_etag=restored.etag,
        payload={"appearance": {"user_message_color": "brown"}},
    )
    assert store.get("owner") == updated
    with sqlite3.connect(path) as conn:
        stored = json.loads(
            conn.execute("SELECT payload FROM preferences WHERE principal_id = 'owner'").fetchone()[
                0
            ]
        )
    assert stored == updated.value.to_dict()
