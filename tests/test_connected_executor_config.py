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
