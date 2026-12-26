"""Deployment defaults stay loopback and fail-closed (E08).

The fast path in Makefile/docs must never prescribe a wildcard bind:
the origin sits behind Cloudflare Access (tunnel/TLS proxy) on
loopback, and an external bind is an explicit operator opt-in.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WILDCARD = "0.0.0.0"


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_makefile_prod_host_defaults_to_loopback() -> None:
    makefile = _read("Makefile")
    assert "PROD_HOST ?= 127.0.0.1" in makefile
    assert WILDCARD not in makefile


@pytest.mark.parametrize(
    "relative",
    ["README.md", "docs/for-humans/DEPLOYMENT.md", ".env.example"],
)
def test_fast_path_docs_do_not_prescribe_wildcard_bind(relative: str) -> None:
    assert WILDCARD not in _read(relative)


PINS = {
    "SLAVIK_HTTP_HOST": "127.0.0.1",
    "SLAVIK_HTTP_PORT": "8000",
    "SLAVIK_ALLOW_UNAUTH_LOCAL": "false",
    "SLAVIK_BROWSER_AUTH": "cloudflare",
}


def test_systemd_example_pins_auth_mode_and_umask() -> None:
    unit = _read("deploy/slavikai.service.example")
    for name, value in PINS.items():
        assert f"Environment={name}={value}" in unit
    assert "UMask=0077" in unit


def test_systemd_example_has_no_environment_file() -> None:
    # B1: systemd applies EnvironmentFile over Environment= regardless
    # of directive order, so an EnvironmentFile would let a stray
    # bypass/host/port in .env override every pin above. The pins are
    # only real while the unit has no EnvironmentFile and the app
    # loads .env itself with override=False (next test).
    unit = _read("deploy/slavikai.service.example")
    directives = [
        line.strip()
        for line in unit.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert not any(line.startswith("EnvironmentFile") for line in directives)
    # WorkingDirectory is the project root the app resolves .env from.
    assert "WorkingDirectory=/opt/slavikai" in directives


def test_app_dotenv_load_cannot_override_unit_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mechanism guard: _load_project_dotenv loads the persistent
    # state .env (.run/.env, survives deploys) first and the legacy
    # tree .env as fallback, both with override=False before config
    # resolution, so values systemd already placed in the process
    # environment (the unit pins) win and .env only fills unset
    # secrets. If override flips to True, the state file stops being
    # first, or python-dotenv leaves the prod requirements, this fails.
    app_source = _read("server/http/app.py")
    assert "_load_dotenv(env_path, override=False)" in app_source
    assert "STATE_DOTENV_PATH" in app_source
    assert "LEGACY_DOTENV_PATH" in app_source
    assert app_source.index('("state", STATE_DOTENV_PATH)') < app_source.index(
        '("tree", LEGACY_DOTENV_PATH)'
    )
    assert "python-dotenv" in _read("requirements.txt")

    from dotenv import load_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text(
        "SLAVIK_HTTP_HOST=0.0.0.0\n"
        "SLAVIK_HTTP_PORT=9999\n"
        "SLAVIK_ALLOW_UNAUTH_LOCAL=true\n"
        "SLAVIK_BROWSER_AUTH=off\n"
        "SLAVIK_API_TOKEN=from-dotenv\n",
        encoding="utf-8",
    )
    for name, value in PINS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("SLAVIK_API_TOKEN", raising=False)
    assert load_dotenv(env_file, override=False)
    import os

    for name, value in PINS.items():
        assert os.environ[name] == value
    assert os.environ["SLAVIK_API_TOKEN"] == "from-dotenv"
