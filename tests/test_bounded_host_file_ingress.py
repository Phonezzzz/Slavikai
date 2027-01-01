"""Slice 102: bounded+qualified host-bridge local file ingress.

The spawn spec (argv/env/grants/cwd/timeout) and the pinned desktop
binary are security documents read from local paths. Before this
slice the spec was plain ``json.loads(read_text())`` -- duplicate
grants widened last-wins, NaN timeouts parsed, a 64 MiB spec was
read whole, and a FIFO blocked the helper before any check -- and
the load-time binary pin hashed ``read_bytes()`` whole (a 512 MiB
sparse binary cost 526 MiB RSS; a FIFO or /dev/zero never
returned), while the two spawn-time re-verifications streamed but
opened blocking with no regular-file qualification or size bound.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from host_bridge.desktop import DesktopConfig, _check_binary
from host_bridge.protocol import BridgeConfigError
from host_bridge.spawn_helper import _MAX_SPEC_BYTES, _BadSpec, _read_spec
from host_bridge.spawn_helper import main as spawn_main


def _config(binary: Path, sha256: str) -> DesktopConfig:
    return DesktopConfig(
        backend="cul",
        binary=binary,
        sha256=sha256,
        allowlist=(),
        screenshots_dir=binary.parent,
        screenshots_root_id="root",
    )


def _write_spec(tmp_path: Path, raw: str) -> Path:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(raw, encoding="utf-8")
    return spec_path


# --- spawn spec: strict ---


def test_plain_json_would_widen_duplicate_grants_last_wins() -> None:
    """Negative control: the pre-slice parse accepted the widening."""
    raw = (
        '{"version":1,"grants":[{"path":"/safe","mode":"ro"}],"grants":[{"path":"/","mode":"rw"}]}'
    )
    assert json.loads(raw)["grants"] == [{"path": "/", "mode": "rw"}]


@pytest.mark.parametrize(
    "raw",
    [
        # duplicate grants: ro then rw must not widen last-wins
        '{"version":1,"grants":[{"path":"/safe","mode":"ro"}],"grants":[{"path":"/","mode":"rw"}]}',
        '{"version":1,"timeout_s":5,"timeout_s":9999}',
        '{"version":1,"timeout_s":NaN}',
        '{"version":1,"timeout_s":Infinity}',
        '{"version":1,"timeout_s":1e999}',
        '{"version":1,"cwd":"\\ud800"}',
        '{"version":1,"pad":' + "[" * 150 + "]" * 150 + "}",
        '{"version":1',
        "not json",
    ],
)
def test_spec_strict_refusals(tmp_path: Path, raw: str) -> None:
    spec_path = _write_spec(tmp_path, raw)
    with pytest.raises(_BadSpec):
        _read_spec(spec_path)


def test_spec_duplicate_refusal_is_bad_spec_status_without_unlink(tmp_path: Path) -> None:
    raw = (
        '{"version":1,"process_id":"p1",'
        '"grants":[{"path":"/safe","mode":"ro"}],'
        '"grants":[{"path":"/","mode":"rw"}]}'
    )
    spec_path = _write_spec(tmp_path, raw)
    assert spawn_main(["spawn_helper", str(spec_path)]) == 1
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "spawn_failed"
    assert status["error"] == "bad_spec:duplicate key"
    # The refused spec is not consumed as if it had been accepted.
    assert spec_path.exists()


def test_valid_spec_still_parses(tmp_path: Path) -> None:
    spec_path = _write_spec(
        tmp_path,
        json.dumps({"version": 1, "process_id": "p1", "timeout_s": 5, "grants": []}),
    )
    spec = _read_spec(spec_path)
    assert isinstance(spec, dict)
    assert spec["timeout_s"] == 5


# --- spawn spec: bounded + qualified ---


def test_spec_exact_cap_accepted_and_one_byte_over_refused(tmp_path: Path) -> None:
    overhead = len(json.dumps({"version": 1, "pad": ""}))
    exact = json.dumps({"version": 1, "pad": "x" * (_MAX_SPEC_BYTES - overhead)})
    assert len(exact.encode()) == _MAX_SPEC_BYTES
    assert isinstance(_read_spec(_write_spec(tmp_path, exact)), dict)
    over = json.dumps({"version": 1, "pad": "x" * (_MAX_SPEC_BYTES - overhead + 1)})
    with pytest.raises(_BadSpec, match="exceeds"):
        _read_spec(_write_spec(tmp_path, over))


def test_spec_symlink_and_directory_refused(tmp_path: Path) -> None:
    target = _write_spec(tmp_path, '{"version":1}')
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        _read_spec(link)
    with pytest.raises(_BadSpec):
        _read_spec(tmp_path)


def test_spec_fifo_refused_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "spec.json"
    os.mkfifo(fifo)
    code = (
        "from pathlib import Path;"
        "from host_bridge.spawn_helper import main;"
        f"raise SystemExit(main(['spawn_helper', {str(fifo)!r}]))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], timeout=10, capture_output=True, text=True
    )
    assert completed.returncode == 1
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["error"] == "bad_spec:spec is not a regular file"


# --- pinned binary: qualified streaming hash, all three readers ---


def test_check_binary_accepts_matching_and_refuses_mismatch(tmp_path: Path) -> None:
    binary = tmp_path / "cul"
    binary.write_bytes(b"fake-cul-binary" * 100_000)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    _check_binary(_config(binary, digest))
    with pytest.raises(BridgeConfigError, match="mismatch"):
        _check_binary(_config(binary, "0" * 64))


def test_check_binary_symlink_to_regular_stays_legitimate(tmp_path: Path) -> None:
    binary = tmp_path / "cul-real"
    binary.write_bytes(b"fake-cul-binary")
    link = tmp_path / "cul"
    link.symlink_to(binary)
    _check_binary(_config(link, hashlib.sha256(b"fake-cul-binary").hexdigest()))


@pytest.mark.parametrize("kind", ["fifo", "directory", "dev_zero"])
def test_check_binary_non_regular_refused_without_blocking(tmp_path: Path, kind: str) -> None:
    if kind == "fifo":
        binary = tmp_path / "cul"
        os.mkfifo(binary)
    elif kind == "directory":
        binary = tmp_path
    else:
        binary = Path("/dev/zero")
    code = (
        "from pathlib import Path;"
        "from host_bridge.desktop import DesktopConfig, _check_binary;"
        f"cfg = DesktopConfig(backend='cul', binary=Path({str(binary)!r}),"
        f" sha256={'0' * 64!r}, allowlist=(),"
        f" screenshots_dir=Path({str(tmp_path)!r}), screenshots_root_id='r');"
        "_check_binary(cfg)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], timeout=10, capture_output=True, text=True
    )
    assert completed.returncode != 0
    assert "not a regular file" in completed.stderr


def test_spawn_time_binary_readers_refuse_fifo(tmp_path: Path) -> None:
    """cul_mcp and broker re-verifications share the qualified helper."""
    fifo = tmp_path / "cul"
    os.mkfifo(fifo)
    config = _config(fifo, "0" * 64)
    code = (
        "from pathlib import Path;"
        "from host_bridge.broker_server import BrokerServer;"
        "from host_bridge.desktop import DesktopConfig;"
        f"cfg = DesktopConfig(backend='cul', binary=Path({str(fifo)!r}),"
        f" sha256={'0' * 64!r}, allowlist=(),"
        f" screenshots_dir=Path({str(tmp_path)!r}), screenshots_root_id='r');"
        "BrokerServer._open_verified_binary(cfg)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], timeout=10, capture_output=True, text=True
    )
    assert completed.returncode != 0
    assert "not a regular file" in completed.stderr
    cul_code = (
        "from pathlib import Path;"
        "from host_bridge.cul_mcp import CulMcpBackend;"
        "from host_bridge.desktop import DesktopConfig;"
        f"cfg = DesktopConfig(backend='cul', binary=Path({str(fifo)!r}),"
        f" sha256={'0' * 64!r}, allowlist=(),"
        f" screenshots_dir=Path({str(tmp_path)!r}), screenshots_root_id='r');"
        "CulMcpBackend(cfg)._open_verified_binary()"
    )
    completed = subprocess.run(
        [sys.executable, "-c", cul_code], timeout=10, capture_output=True, text=True
    )
    assert completed.returncode != 0
    assert "not a regular file" in completed.stderr
    assert config.binary == fifo


def test_binary_growth_during_check_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that grows past its fstat size is not hashed as a moving target."""
    binary = tmp_path / "cul"
    binary.write_bytes(b"x" * 2048)
    real_read = os.read
    grown = False

    def growing_read(fd: int, count: int) -> bytes:
        nonlocal grown
        chunk = real_read(fd, count)
        if not grown:
            grown = True
            with binary.open("ab") as handle:
                handle.write(b"y")
        return chunk

    monkeypatch.setattr("host_bridge.desktop.os.read", growing_read)
    with pytest.raises(BridgeConfigError, match="changed size"):
        _check_binary(_config(binary, "0" * 64))


# --- split layout: bad_spec routes to the real run dir (DOT P2 #674) ---


def test_split_layout_bad_spec_status_lands_in_run_dir(tmp_path: Path) -> None:
    from host_bridge.broker_server import _write_spec_run_dir_locator

    private = tmp_path / ".broker"
    private.mkdir()
    run_dir = tmp_path / "host-bridge-proc" / "p1"
    run_dir.mkdir(parents=True)
    neighbor = tmp_path / "host-bridge-proc" / "p2"
    neighbor.mkdir()
    (neighbor / "status.json").write_text('{"state":"running"}', encoding="utf-8")
    spec_path = private / "spec-p1.json"
    spec_path.write_text(
        '{"version":1,"process_id":"p1","grants":[],"grants":[{"path":"/","mode":"rw"}]}',
        encoding="utf-8",
    )
    _write_spec_run_dir_locator(spec_path, run_dir)
    assert spawn_main(["spawn_helper", str(spec_path)]) == 1
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["error"] == "bad_spec:duplicate key"
    # No unbound shared status in the private dir, neighbor untouched.
    assert not (private / "status.json").exists()
    assert (neighbor / "status.json").read_text(encoding="utf-8") == '{"state":"running"}'


def test_split_layout_spec_run_dir_mismatch_refused_to_locator(tmp_path: Path) -> None:
    from host_bridge.broker_server import _write_spec_run_dir_locator

    private = tmp_path / ".broker"
    private.mkdir()
    run_dir = tmp_path / "host-bridge-proc" / "p1"
    run_dir.mkdir(parents=True)
    other = tmp_path / "elsewhere" / "p1"
    other.mkdir(parents=True)
    spec_path = private / "spec-p1.json"
    spec_path.write_text(
        json.dumps({"version": 1, "process_id": "p1", "run_dir": str(other)}),
        encoding="utf-8",
    )
    _write_spec_run_dir_locator(spec_path, run_dir)
    assert spawn_main(["spawn_helper", str(spec_path)]) == 1
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["error"] == "bad_spec:spec run_dir does not match broker locator"
    assert not (other / "status.json").exists()


def test_locator_writer_refuses_planted_file(tmp_path: Path) -> None:
    from host_bridge.broker_server import _write_spec_run_dir_locator

    spec_path = tmp_path / "spec-p1.json"
    spec_path.write_text('{"version":1}', encoding="utf-8")
    planted = tmp_path / "spec-p1.json.run_dir"
    planted.write_text("/attacker/p1", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _write_spec_run_dir_locator(spec_path, tmp_path / "p1")
    assert planted.read_text(encoding="utf-8") == "/attacker/p1"
