from __future__ import annotations

import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from server.connected_executor_config import load_connected_executor
from shared.executor_protocol import ExecutorBinding


def test_trusted_config_no_implicit_ledger_reset(tmp_path):
    binding = ExecutorBinding("owner", "work", "home", "gen", 1, "root")
    public = (
        Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    )
    config = tmp_path / "connected.json"
    ledger = tmp_path / "ledger.db"
    data = {
        "version": 1,
        "bindings": [binding.wire()],
        "devices": [
            {
                "machine_id": "home",
                "generation": "gen",
                "ledger_id": "ledger",
                "public_key_hex": public,
            }
        ],
    }
    config.write_text(json.dumps(data))
    config.chmod(0o600)
    with pytest.raises((ValueError, OSError)):
        load_connected_executor(config, ledger)
    router = load_connected_executor(config, ledger, initialize=True)
    assert router.projects("owner") == (binding,)
    assert load_connected_executor(config, ledger).projects("owner") == (binding,)
    # The control-plane fence identity cannot be replaced by editing config.
    data["bindings"][0]["epoch"] = 2
    config.write_text(json.dumps(data))
    with pytest.raises((ValueError, OSError)):
        load_connected_executor(config, ledger)
    config.chmod(0o666)
    with pytest.raises(ValueError):
        load_connected_executor(config, ledger)


def test_configuration_cli_logs_static_success_and_private_failure(monkeypatch, caplog):
    import logging
    import sys

    from server import connected_executor_config as cli

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate",
            "--config",
            "/secret/private-config.json",
            "--ledger",
            "/secret/private-ledger.db",
        ],
    )
    calls = []

    def load(config, ledger, *, initialize):
        calls.append((config, ledger, initialize))

    monkeypatch.setattr(cli, "load_connected_executor", load)
    with caplog.at_level(logging.INFO, logger="SlavikAI.ConnectedExecutorConfig"):
        cli.main()
    assert len(calls) == 1 and calls[0][2] is False
    assert caplog.records[-1].event == "server.connected_executor_config_validated"
    assert caplog.records[-1].getMessage() == "Connected executor configuration validated"

    def fail(*args, **kwargs):
        raise ValueError("secret config /secret/private-config.json token=do-not-log")

    monkeypatch.setattr(cli, "load_connected_executor", fail)
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code == 1
    record = caplog.records[-1]
    assert record.event == "server.connected_executor_config_invalid"
    assert record.exc_type == "ValueError"
    assert record.exc_info is None
    assert "/secret/" not in repr(vars(record))
    assert "do-not-log" not in repr(vars(record))
