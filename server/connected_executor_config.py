"""Explicit local control-plane provisioning; no auto pairing or ledger reset."""

from __future__ import annotations

import argparse
import json
import logging
import os
import stat
from pathlib import Path
from typing import Any

from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from server.observability import install_structured_logging, log_event
from shared.executor_protocol import ExecutorBinding

_MAX_CONFIG_BYTES = 64 * 1024


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicated executor configuration key")
    return obj


def load_connected_executor(
    config_path: Path, ledger_path: Path, *, initialize: bool = False
) -> ConnectedExecutorRouter:
    fd = os.open(config_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
            or info.st_size > _MAX_CONFIG_BYTES
        ):
            raise ValueError("Executor configuration must be a private owned regular file")
        contents = stream.read(_MAX_CONFIG_BYTES + 1)
    if len(contents) > _MAX_CONFIG_BYTES:
        raise ValueError("Executor configuration too large")
    data = json.loads(contents, object_pairs_hook=_unique_object)
    if (
        not isinstance(data, dict)
        or not {"version", "bindings", "devices"} <= set(data)
        or set(data) - {"version", "bindings", "devices", "verifier_criteria"}
        or not isinstance(data.get("verifier_criteria", {}), dict)
        or type(data["version"]) is not int
        or data["version"] != 1
        or not isinstance(data["bindings"], list)
        or not isinstance(data["devices"], list)
        or not 1 <= len(data["bindings"]) <= 64
        or not 1 <= len(data["devices"]) <= 64
    ):
        raise ValueError("Unsupported executor configuration")
    try:
        bindings = tuple(ExecutorBinding(**item) for item in data["bindings"])
        devices = tuple(DeviceRegistration(**item) for item in data["devices"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid executor configuration entries") from exc
    return ConnectedExecutorRouter(
        bindings,
        devices,
        ledger_path,
        initialize=initialize,
        verifier_criteria=data.get("verifier_criteria"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument(
        "--initialize", action="store_true", help="Create a new ledger only; never reset"
    )
    args = parser.parse_args()
    install_structured_logging()
    logger = logging.getLogger("SlavikAI.ConnectedExecutorConfig")
    try:
        load_connected_executor(args.config, args.ledger, initialize=args.initialize)
    except Exception as exc:
        # This CLI handles private paths and configuration contents. Preserve the
        # nonzero exit contract without leaking exception messages or arguments.
        log_event(
            logger,
            logging.ERROR,
            "server.connected_executor_config_invalid",
            "Connected executor configuration validation failed",
            component="connected_executor",
            state="failed",
            exc=exc,
        )
        raise SystemExit(1) from None
    log_event(
        logger,
        logging.INFO,
        "server.connected_executor_config_validated",
        "Connected executor configuration validated",
        component="connected_executor",
        state="ready",
    )


if __name__ == "__main__":
    main()
