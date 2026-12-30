import json
from pathlib import Path

import pytest


def test_provision_is_explicit_private_and_non_overwriting(tmp_path: Path) -> None:
    from executor.__main__ import load_config, provision

    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    config = state / "config.json"
    config.write_text(
        json.dumps(
            {
                "binding": {
                    "principal_id": "owner",
                    "project_id": "project",
                    "machine_id": "home",
                    "generation": "generation",
                    "epoch": 1,
                    "root_handle": "root-handle",
                },
                "root": str(root),
                "server_url": "wss://example.invalid/executor/v1/connect",
                "writable": False,
                "max_changed_paths": 10,
            }
        )
    )
    config.chmod(0o600)
    prepared = load_config(config)
    registration = provision(prepared)
    assert set(registration) == {"machine_id", "generation", "ledger_id", "public_key_hex"}
    key_before = (state / "device.key").read_bytes()
    assert len(key_before) == 32 and (state / "device.key").stat().st_mode & 0o077 == 0
    assert (state / "device.db").stat().st_mode & 0o077 == 0
    assert all(value != key_before.hex() for value in registration.values())
    with pytest.raises(FileExistsError):
        provision(prepared)
    assert (state / "device.key").read_bytes() == key_before
    config.chmod(0o644)
    with pytest.raises(ValueError):
        load_config(config)
