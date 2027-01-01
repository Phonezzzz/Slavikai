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
    assert stored == {
        key: value for key, value in updated.value.to_dict().items() if key != "manual_speech"
    }


def test_legacy_without_manual_speech_defaults_off_and_persists(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)
    legacy = Preferences(theme="warm").to_dict()
    del legacy["manual_speech"]
    with sqlite3.connect(path) as conn:
        conn.execute("INSERT INTO preferences VALUES (?, ?, ?)", ("owner", 7, json.dumps(legacy)))
    restored = store.get("owner")
    assert restored.revision == 7
    assert restored.value.theme == "warm"
    assert restored.value.manual_listen_enabled is False
    updated = store.update(
        "owner", expected_etag=restored.etag, payload={"manual_speech": {"listen_enabled": True}}
    )
    assert PreferencesStore(path).get("owner") == updated
    assert updated.value.manual_listen_enabled is True
    assert not store.get("other").value.manual_listen_enabled
    with pytest.raises(PreferencesConflictError):
        store.update(
            "owner",
            expected_etag=restored.etag,
            payload={"manual_speech": {"listen_enabled": False}},
        )


def test_manual_speech_storage_is_legacy_compatible_until_explicit_consent(tmp_path: Path) -> None:
    path = tmp_path / "preferences.db"
    store = PreferencesStore(path)

    def stored_payload() -> dict:
        with sqlite3.connect(path) as conn:
            return json.loads(
                conn.execute(
                    "SELECT payload FROM preferences WHERE principal_id = 'owner'"
                ).fetchone()[0]
            )

    initial = store.get("owner")
    assert initial.value.to_dict()["manual_speech"] == {"listen_enabled": False}
    updated = store.update(
        "owner", expected_etag=initial.etag, payload={"appearance": {"theme": "warm"}}
    )
    assert "manual_speech" not in stored_payload()
    assert PreferencesStore(path).get("owner") == updated
    enabled = store.update(
        "owner", expected_etag=updated.etag, payload={"manual_speech": {"listen_enabled": True}}
    )
    assert stored_payload()["manual_speech"] == {"listen_enabled": True}
    assert PreferencesStore(path).get("owner") == enabled
    enabled_other_save = store.update(
        "owner", expected_etag=enabled.etag, payload={"appearance": {"theme": "oled"}}
    )
    assert stored_payload()["manual_speech"] == {"listen_enabled": True}
    revoked = store.update(
        "owner",
        expected_etag=enabled_other_save.etag,
        payload={"manual_speech": {"listen_enabled": False}},
    )
    assert "manual_speech" not in stored_payload()
    assert PreferencesStore(path).get("owner") == revoked
    assert revoked.value.to_dict()["manual_speech"] == {"listen_enabled": False}


def test_manual_voice_is_optional_strict_scoped_and_persistent(tmp_path: Path) -> None:
    db = tmp_path / "preferences.db"
    store = PreferencesStore(db)
    owner = store.get("owner")
    assert owner.value.to_dict()["manual_speech"] == {"listen_enabled": False}
    selected = store.update(
        "owner", expected_etag=owner.etag, payload={"manual_speech": {"voice": "nova"}}
    )
    assert selected.value.to_dict()["manual_speech"] == {"listen_enabled": False, "voice": "nova"}
    assert PreferencesStore(db).get("owner") == selected
    assert store.get("other").value.to_dict()["manual_speech"] == {"listen_enabled": False}
    for bad in ("", " nova", "nova\n", "x" * 65, "https://example.com", 1, [], True):
        with pytest.raises(ValueError):
            store.update(
                "owner", expected_etag=selected.etag, payload={"manual_speech": {"voice": bad}}
            )
    with pytest.raises(PreferencesConflictError):
        store.update(
            "other", expected_etag=selected.etag, payload={"manual_speech": {"voice": "alloy"}}
        )
    assert store.get("owner") == selected
    cleared = store.update(
        "owner", expected_etag=selected.etag, payload={"manual_speech": {"voice": None}}
    )
    assert cleared.value.to_dict()["manual_speech"] == {"listen_enabled": False}
    assert PreferencesStore(db).get("owner") == cleared
    selected_again = store.update(
        "owner", expected_etag=cleared.etag, payload={"manual_speech": {"voice": "nova"}}
    )
    reset = store.update(
        "owner", expected_etag=selected_again.etag, payload={"reset_preferences": True}
    )
    assert PreferencesStore(db).get("owner") == reset
    assert reset.value == Preferences()
