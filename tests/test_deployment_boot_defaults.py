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


def test_systemd_example_pins_auth_mode_and_umask() -> None:
    unit = _read("deploy/slavikai.service.example")
    assert "Environment=SLAVIK_HTTP_HOST=127.0.0.1" in unit
    assert "Environment=SLAVIK_ALLOW_UNAUTH_LOCAL=false" in unit
    assert "Environment=SLAVIK_BROWSER_AUTH=cloudflare" in unit
    assert "UMask=0077" in unit
