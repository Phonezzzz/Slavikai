"""Entry point: ``python -m host_bridge`` (systemd user service, ADR-0013)."""

from __future__ import annotations

import os
import signal
import sys
import threading
import types

from host_bridge.broker_client import (
    BrokerClient,
    broker_socket_path,
    parse_broker_env,
)
from host_bridge.confinement import parse_confinement_env
from host_bridge.daemon import (
    BridgeConfigError,
    HostBridgeDaemon,
    _qualify_socket_dir,
    resolve_socket_path,
)
from host_bridge.desktop import build_desktop_service
from host_bridge.fs import HostFsService, load_registry
from host_bridge.process import build_process_service


def main() -> int:
    try:
        socket_path = resolve_socket_path()
        # Qualify the socket directory before building services
        # that create state inside it (E03-T11): a symlinked socket
        # directory is refused, never followed.
        os.close(_qualify_socket_dir(socket_path.parent))
        # Roots config is read once at startup; changing roots requires
        # a daemon restart (no protocol surface for roots, E03-T04).
        registry = load_registry(env=os.environ, socket_dir=socket_path.parent)
        # Worker confinement (E03-T11 split §9.1): DEFAULT-ON since
        # the §9.3 owner-live proof (2026-12-19/20); explicit opt-out
        # SLAVIK_HOST_BRIDGE_CONFINEMENT=disabled, invalid value is a
        # config error, unavailable Landlock refuses startup typed.
        worker_confinement = parse_confinement_env(os.environ)
        # Broker (E03-T11 split §9.2): also DEFAULT-ON, explicit
        # opt-out SLAVIK_HOST_BRIDGE_BROKER=disabled. The broker is a
        # separate user service; the worker connects before restrict
        # and an unavailable broker refuses startup (fail-closed).
        broker_enabled = parse_broker_env(os.environ)
    except BridgeConfigError as exc:
        print(f"host-bridge: {exc}", file=sys.stderr)
        return 2
    if (
        worker_confinement
        and not broker_enabled
        and (registry.has_process_profiles or registry.desktop_raw)
    ):
        # Confined + configured spawn without the broker refuses
        # typed instead of degrading desktop/process silently.
        print(
            "host-bridge: worker confinement is enabled but process "
            "profiles or a desktop section are configured; spawn "
            "surfaces require the broker (E03-T11 split, broker not enabled)",
            file=sys.stderr,
        )
        return 2
    broker_client = BrokerClient(broker_socket_path(socket_path.parent)) if broker_enabled else None
    try:
        fs_service = HostFsService(registry)
        process_service = build_process_service(
            registry,
            fs_service,
            runtime_dir=socket_path.parent,
            # The reaper thread must not exist at restrict time; the
            # daemon starts it after confinement is applied.
            autostart_reaper=not worker_confinement,
            broker_client=broker_client,
        )
    except BridgeConfigError as exc:
        # A bad process_profiles section is a config error like a bad
        # roots section: the daemon refuses to start (fail-closed).
        print(f"host-bridge: {exc}", file=sys.stderr)
        return 2
    try:
        desktop_service = build_desktop_service(registry, broker_client=broker_client)
    except BridgeConfigError as exc:
        # A bad desktop section is a config error like a bad
        # roots or profiles section: the daemon refuses to
        # start (fail-closed).
        print(f"host-bridge: {exc}", file=sys.stderr)
        return 2
    try:
        daemon = HostBridgeDaemon(
            socket_path,
            fs_service=fs_service,
            process_service=process_service,
            desktop_service=desktop_service,
            worker_confinement=worker_confinement,
            broker_client=broker_client,
        )
    except BridgeConfigError as exc:
        print(f"host-bridge: {exc}", file=sys.stderr)
        return 2
    stop = threading.Event()

    def _request_stop(signum: int, frame: types.FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    try:
        daemon.start()
    except BridgeConfigError as exc:
        print(f"host-bridge: {exc}", file=sys.stderr)
        return 2
    if process_service.has_profiles():
        probe = process_service.probe()
        if probe.available:
            print(f"host-bridge: process probe ok: {probe.checks}", file=sys.stderr)
        else:
            print(
                f"host-bridge: process probe failed ({probe.reason}); "
                "process capabilities are hidden",
                file=sys.stderr,
            )
    server_thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    server_thread.start()
    stop.wait()
    daemon.shutdown()
    server_thread.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
