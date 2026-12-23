"""Mutation ingress must not overwrite an unreadable ui_settings.json (slice 100).

The read path degrades an existing but unreadable file (duplicate
keys, non-finite numbers, oversize, corrupt, non-object) to the same
{} defaults as an absent file. Every read-modify-write writer built
on those defaults would then silently destroy all other stored
settings. Writers now build their mutation on a strict
load-for-update snapshot and refuse with UiSettingsUnreadableError
-- including when only the first read fails transiently and a
re-check before the write would already see a readable file --
and the original bytes survive; absent and readable files behave
as before. A non-regular file (FIFO/directory) is never opened.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

import config.ui_embeddings_settings as embeddings_settings
from config.ui_embeddings_settings import (
    UIEmbeddingsSettings,
    UiSettingsUnreadableError,
    load_ui_embeddings_settings,
    save_ui_embeddings_settings,
)
from llm.strict_json import MAX_JSON_FILE_BYTES
from server.http.common.ui_settings import (
    _delete_provider_instance,
    _drop_legacy_provider_api_keys,
    _load_ui_settings_blob,
    _save_policy_settings,
    _save_provider_instance,
    _save_provider_runtime_checks,
    _save_ui_settings_blob,
)

Writer = Callable[[Path], object]

WRITERS: dict[str, Writer] = {
    "policy": lambda p: _save_policy_settings(
        profile="balanced", yolo_armed=False, yolo_armed_at=None, ui_settings_path=p
    ),
    "provider_instance_save": lambda p: _save_provider_instance(
        display_name="X", base_url="http://127.0.0.1:9", ui_settings_path=p
    ),
    "provider_instance_delete": lambda p: _delete_provider_instance(
        "custom:gone", ui_settings_path=p
    ),
    "runtime_checks": lambda p: _save_provider_runtime_checks(
        {"openai": {"api_key_valid": True, "last_check_error": None, "last_checked_at": None}},
        ui_settings_path=p,
    ),
    "embeddings": lambda p: save_ui_embeddings_settings(UIEmbeddingsSettings(provider="openai"), p),
    "generic_blob": lambda p: _save_ui_settings_blob({"policy": {}}, ui_settings_path=p),
}

UNREADABLE: dict[str, bytes] = {
    "duplicate": b'{"policy": {"profile": "strict"}, "dup": 1, "dup": 2}',
    "non_finite": b'{"policy": {"profile": "strict"}, "x": NaN}',
    "corrupt": b'{"policy": {"profile": "strict"},',
    "non_object": b'[{"policy": "strict"}]',
    "undecodable": b'\xff\xfe{"policy": "strict"}',
    "empty": b"",
}


@pytest.mark.parametrize("writer_name", sorted(WRITERS))
@pytest.mark.parametrize("variant", sorted(UNREADABLE))
def test_writer_refuses_unreadable_file_and_preserves_bytes(
    tmp_path: Path, writer_name: str, variant: str
) -> None:
    path = tmp_path / "ui_settings.json"
    path.write_bytes(UNREADABLE[variant])
    with pytest.raises(UiSettingsUnreadableError):
        WRITERS[writer_name](path)
    assert path.read_bytes() == UNREADABLE[variant]


def test_writer_refuses_oversize_file_and_preserves_bytes(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    original = json.dumps({"x": "A" * (MAX_JSON_FILE_BYTES + 1)}).encode()
    path.write_bytes(original)
    with pytest.raises(UiSettingsUnreadableError):
        WRITERS["policy"](path)
    assert path.read_bytes() == original


def test_legacy_drop_on_unreadable_refuses_preserving_bytes(tmp_path: Path) -> None:
    # The drop is a read-modify-write writer like the others: on an
    # unreadable file it refuses typed and writes nothing, instead
    # of silently no-oping on {} defaults.
    path = tmp_path / "ui_settings.json"
    path.write_bytes(UNREADABLE["duplicate"])
    with pytest.raises(UiSettingsUnreadableError):
        _drop_legacy_provider_api_keys(ui_settings_path=path)
    assert path.read_bytes() == UNREADABLE["duplicate"]


def test_read_still_degrades_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    path.write_bytes(UNREADABLE["duplicate"])
    assert _load_ui_settings_blob(ui_settings_path=path) == {}


def test_absent_file_still_created(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    WRITERS["policy"](path)
    assert json.loads(path.read_text())["policy"]["profile"] == "sandbox"
    other = tmp_path / "other.json"
    WRITERS["embeddings"](other)
    assert json.loads(other.read_text())["memory"]["embeddings"]["provider"] == "openai"


def test_readable_file_other_keys_preserved(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    path.write_text(
        json.dumps(
            {
                "provider_instances": {
                    "custom:x": {"display_name": "X", "base_url": "http://127.0.0.1:9"}
                },
                "policy": {"profile": "strict", "yolo_armed": False, "yolo_armed_at": None},
            }
        )
    )
    WRITERS["embeddings"](path)
    saved = json.loads(path.read_text())
    assert saved["provider_instances"]["custom:x"]["display_name"] == "X"
    assert saved["policy"]["profile"] == "strict"
    WRITERS["policy"](path)
    saved = json.loads(path.read_text())
    assert saved["provider_instances"]["custom:x"]["display_name"] == "X"
    assert saved["memory"]["embeddings"]["provider"] == "openai"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are Unix-only")
def test_writer_refuses_fifo_without_blocking(tmp_path: Path) -> None:
    # Both modules: the embeddings writer/readers must not open the
    # FIFO either (config reader used exists() instead of is_file()).
    path = tmp_path / "ui_settings.json"
    os.mkfifo(path)
    for writer_name in ("policy", "embeddings"):
        with pytest.raises(UiSettingsUnreadableError):
            WRITERS[writer_name](path)
    assert _load_ui_settings_blob(ui_settings_path=path) == {}
    assert load_ui_embeddings_settings(path) == UIEmbeddingsSettings()


def test_writer_refuses_directory(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    path.mkdir()
    for writer_name in ("policy", "embeddings"):
        with pytest.raises(UiSettingsUnreadableError):
            WRITERS[writer_name](path)
    assert _load_ui_settings_blob(ui_settings_path=path) == {}
    assert load_ui_embeddings_settings(path) == UIEmbeddingsSettings()


# Every read-modify-write writer (generic_blob excluded: its payload
# provenance is the caller's, the final guard covers a persistently
# unreadable file above).
RMW_WRITERS = {
    **{name: WRITERS[name] for name in WRITERS if name != "generic_blob"},
    "legacy_drop": lambda p: _drop_legacy_provider_api_keys(ui_settings_path=p),
}


@pytest.mark.parametrize("writer_name", sorted(RMW_WRITERS))
def test_first_failed_read_refuses_even_if_reread_would_succeed(
    tmp_path: Path, writer_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT residual on #669: the first read fails transiently, every
    # later read would return the valid document. A guard that only
    # re-reads before the write would wave through a payload built
    # on {} defaults and destroy the stored settings; the strict
    # load-for-update must refuse at the first read instead.
    path = tmp_path / "ui_settings.json"
    original = json.dumps(
        {
            "policy": {"profile": "strict", "yolo_armed": False, "yolo_armed_at": None},
            "provider_instances": {
                "custom:x": {"display_name": "X", "base_url": "http://127.0.0.1:9"}
            },
        }
    ).encode()
    path.write_bytes(original)
    real_read = embeddings_settings.read_bounded_text_file
    calls = {"count": 0}

    def flaky_read(read_path: Path, **kwargs: object) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("transient read failure")
        return real_read(read_path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(embeddings_settings, "read_bounded_text_file", flaky_read)
    with pytest.raises(UiSettingsUnreadableError):
        RMW_WRITERS[writer_name](path)
    assert path.read_bytes() == original
