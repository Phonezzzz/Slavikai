from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.http_server_config import (
    DEFAULT_HOST,
    DEFAULT_MAX_REQUEST_BYTES,
    DEFAULT_PORT,
    HttpAuthConfig,
    HttpServerConfig,
    ensure_http_auth_boot_config,
    is_loopback_host,
    load_http_server_config,
    resolve_http_auth_config,
    resolve_http_server_config,
)


def test_load_http_server_config_defaults(tmp_path: Path) -> None:
    path = tmp_path / "http_server.json"
    config = load_http_server_config(path)
    assert config.host == DEFAULT_HOST
    assert config.port == DEFAULT_PORT
    assert config.max_request_bytes == DEFAULT_MAX_REQUEST_BYTES


def test_load_http_server_config_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "http_server.json"
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_http_server_config(path)


def test_load_http_server_config_invalid_types(tmp_path: Path) -> None:
    path = tmp_path / "http_server.json"
    path.write_text(json.dumps(["oops"]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_http_server_config(path)

    path.write_text(
        json.dumps({"host": "", "port": 8000, "max_request_bytes": 100}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_http_server_config(path)

    path.write_text(
        json.dumps({"host": "127.0.0.1", "port": "8000", "max_request_bytes": 100}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_http_server_config(path)

    path.write_text(
        json.dumps({"host": "127.0.0.1", "port": 8000, "max_request_bytes": "x"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_http_server_config(path)


def test_resolve_http_server_config_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "http_server.json"
    config = HttpServerConfig(host="0.0.0.0", port=9000, max_request_bytes=123)
    path.write_text(json.dumps(config.to_dict()), encoding="utf-8")

    monkeypatch.setenv("SLAVIK_HTTP_HOST", "localhost")
    monkeypatch.setenv("SLAVIK_HTTP_PORT", "7001")
    monkeypatch.setenv("SLAVIK_HTTP_MAX_REQUEST_BYTES", "2048")

    resolved = resolve_http_server_config(path)
    assert resolved.host == "localhost"
    assert resolved.port == 7001
    assert resolved.max_request_bytes == 2048


def test_resolve_http_server_config_env_invalid_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "http_server.json"
    path.write_text(json.dumps(HttpServerConfig().to_dict()), encoding="utf-8")

    monkeypatch.setenv("SLAVIK_HTTP_PORT", "oops")
    with pytest.raises(ValueError):
        resolve_http_server_config(path)


def test_resolve_http_server_config_env_invalid_max_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "http_server.json"
    path.write_text(json.dumps(HttpServerConfig().to_dict()), encoding="utf-8")

    monkeypatch.setenv("SLAVIK_HTTP_MAX_REQUEST_BYTES", "oops")
    with pytest.raises(ValueError):
        resolve_http_server_config(path)


def test_server_fails_start_without_api_token_when_local_unauth_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SLAVIK_API_TOKEN", raising=False)
    monkeypatch.delenv("SLAVIK_ALLOW_UNAUTH_LOCAL", raising=False)

    with pytest.raises(RuntimeError):
        ensure_http_auth_boot_config()


def test_cloudflare_auth_config_requires_complete_verified_identity_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLAVIK_API_TOKEN", "automation-token")
    monkeypatch.setenv("SLAVIK_BROWSER_AUTH", "cloudflare")
    monkeypatch.setenv(
        "SLAVIK_CLOUDFLARE_ACCESS_TEAM_DOMAIN",
        "team.cloudflareaccess.com",
    )
    monkeypatch.setenv("SLAVIK_CLOUDFLARE_ACCESS_AUD", "application-aud")
    monkeypatch.setenv("SLAVIK_OWNER_EMAIL", "Owner@Slavikai.Test")

    resolved = ensure_http_auth_boot_config(resolve_http_auth_config())

    assert resolved.cloudflare_access_issuer == "https://team.cloudflareaccess.com"
    assert resolved.owner_email == "owner@slavikai.test"


def test_cloudflare_browser_auth_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLAVIK_BROWSER_AUTH", raising=False)

    assert HttpAuthConfig(api_token="automation-token").browser_auth_mode == "cloudflare"
    assert resolve_http_auth_config().browser_auth_mode == "cloudflare"


def test_explicit_local_bypass_does_not_require_cloudflare_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = HttpAuthConfig(
        api_token="automation-token",
        allow_unauth_local=True,
        browser_auth_mode="cloudflare",
        cloudflare_access_issuer="https://team.cloudflareaccess.com",
        cloudflare_access_aud="application-aud",
        owner_email="owner@slavikai.test",
    )

    assert ensure_http_auth_boot_config(config, host="127.0.0.1") == config


def test_token_browser_mode_is_rejected_for_server_boot() -> None:
    config = HttpAuthConfig(
        api_token="automation-token",
        browser_auth_mode="token",
    )

    with pytest.raises(RuntimeError, match="not supported"):
        ensure_http_auth_boot_config(config)


@pytest.mark.parametrize("owner_email", ["@example.com", "owner@", "   "])
def test_cloudflare_auth_config_rejects_invalid_owner_email(owner_email: str) -> None:
    config = HttpAuthConfig(
        api_token="automation-token",
        browser_auth_mode="cloudflare",
        cloudflare_access_issuer="https://team.cloudflareaccess.com",
        cloudflare_access_aud="application-aud",
        owner_email=owner_email,
    )

    with pytest.raises(RuntimeError, match="must be a valid email"):
        ensure_http_auth_boot_config(config)


def _bypass_config() -> HttpAuthConfig:
    return HttpAuthConfig(api_token="", allow_unauth_local=True)


def _cloudflare_config(**overrides: str) -> HttpAuthConfig:
    fields = {
        "api_token": "automation-token",
        "browser_auth_mode": "cloudflare",
        "cloudflare_access_issuer": "https://team.cloudflareaccess.com",
        "cloudflare_access_aud": "application-aud",
        "owner_email": "owner@slavikai.test",
    }
    fields.update(overrides)
    return HttpAuthConfig(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "host",
    ["0.0.0.0", "::", "192.168.1.10", "10.0.0.5", "example.com", "myhost.local", "", "   "],
)
def test_local_bypass_refuses_non_loopback_bind(host: str) -> None:
    with pytest.raises(RuntimeError, match="only allowed on a loopback"):
        ensure_http_auth_boot_config(_bypass_config(), host=host)


def test_local_bypass_refuses_when_host_is_not_proven() -> None:
    with pytest.raises(RuntimeError, match="only allowed on a loopback"):
        ensure_http_auth_boot_config(_bypass_config())


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "127.0.0.2", "127.255.0.9", "::1", "localhost", "LOCALHOST"]
)
def test_local_bypass_allows_loopback_bind(host: str) -> None:
    config = _bypass_config()
    assert ensure_http_auth_boot_config(config, host=host) == config
    assert is_loopback_host(host)


@pytest.mark.parametrize(
    "host",
    [None, 123, "0.0.0.0", "::", "localhost.evil.test", "[::1]", " localhost ", "127.0.0.1 "],
)
def test_is_loopback_host_fails_closed(host: object) -> None:
    assert not is_loopback_host(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "example.com"])
def test_cloudflare_mode_allows_explicit_external_bind(host: str) -> None:
    config = _cloudflare_config()
    assert ensure_http_auth_boot_config(config, host=host) == config


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"cloudflare_access_issuer": "https://your-team.cloudflareaccess.com"},
            "TEAM_DOMAIN still holds",
        ),
        ({"cloudflare_access_aud": "your-access-application-aud"}, "AUD still holds"),
        ({"owner_email": "owner@example.com"}, "OWNER_EMAIL still holds"),
        ({"owner_email": "Owner@Example.COM"}, "OWNER_EMAIL still holds"),
    ],
)
def test_cloudflare_boot_refuses_documentation_placeholders(
    overrides: dict[str, str], match: str
) -> None:
    with pytest.raises(RuntimeError, match=match):
        ensure_http_auth_boot_config(_cloudflare_config(**overrides), host="127.0.0.1")


def test_placeholder_team_domain_via_env_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLAVIK_API_TOKEN", "automation-token")
    monkeypatch.setenv("SLAVIK_BROWSER_AUTH", "cloudflare")
    monkeypatch.delenv("SLAVIK_ALLOW_UNAUTH_LOCAL", raising=False)
    monkeypatch.setenv("SLAVIK_CLOUDFLARE_ACCESS_TEAM_DOMAIN", "your-team.cloudflareaccess.com")
    monkeypatch.setenv("SLAVIK_CLOUDFLARE_ACCESS_AUD", "your-access-application-aud")
    monkeypatch.setenv("SLAVIK_OWNER_EMAIL", "owner@example.com")

    with pytest.raises(RuntimeError, match="placeholder"):
        ensure_http_auth_boot_config(resolve_http_auth_config(), host="127.0.0.1")


@pytest.mark.parametrize("port", [0, -1, 65536, True, False])
def test_http_server_config_rejects_out_of_range_port(port: object) -> None:
    with pytest.raises(ValueError, match="port"):
        HttpServerConfig(port=port)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_bytes", [0, -100, True, False])
def test_http_server_config_rejects_non_positive_max_request_bytes(
    max_bytes: object,
) -> None:
    with pytest.raises(ValueError, match="max_request_bytes"):
        HttpServerConfig(max_request_bytes=max_bytes)  # type: ignore[arg-type]


@pytest.mark.parametrize("host", ["", "   "])
def test_http_server_config_rejects_empty_host(host: str) -> None:
    with pytest.raises(ValueError, match="host"):
        HttpServerConfig(host=host)


@pytest.mark.parametrize(
    "payload",
    [
        {"host": "127.0.0.1", "port": 0, "max_request_bytes": 100},
        {"host": "127.0.0.1", "port": 65536, "max_request_bytes": 100},
        {"host": "127.0.0.1", "port": True, "max_request_bytes": 100},
        {"host": "127.0.0.1", "port": 8000, "max_request_bytes": 0},
        {"host": "127.0.0.1", "port": 8000, "max_request_bytes": True},
    ],
)
def test_load_http_server_config_rejects_out_of_range_numbers(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    path = tmp_path / "http_server.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_http_server_config(path)


@pytest.mark.parametrize(
    ("env_name", "value"),
    [
        ("SLAVIK_HTTP_PORT", "0"),
        ("SLAVIK_HTTP_PORT", "65536"),
        ("SLAVIK_HTTP_PORT", "-1"),
        ("SLAVIK_HTTP_MAX_REQUEST_BYTES", "0"),
        ("SLAVIK_HTTP_MAX_REQUEST_BYTES", "-5"),
    ],
)
def test_resolve_http_server_config_rejects_out_of_range_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_name: str, value: str
) -> None:
    path = tmp_path / "http_server.json"
    path.write_text(json.dumps(HttpServerConfig().to_dict()), encoding="utf-8")
    monkeypatch.setenv(env_name, value)
    with pytest.raises(ValueError):
        resolve_http_server_config(path)


@pytest.mark.parametrize(
    "issuer",
    [
        "https://your-team.cloudflareaccess.com:443",
        "https://your-team.cloudflareaccess.com.",
        "https://your-team.cloudflareaccess.com/some/path",
        "https://YOUR-TEAM.cloudflareaccess.com:8443/",
    ],
)
def test_cloudflare_boot_refuses_dressed_up_placeholder_issuer(issuer: str) -> None:
    with pytest.raises(RuntimeError, match="TEAM_DOMAIN still holds"):
        ensure_http_auth_boot_config(
            _cloudflare_config(cloudflare_access_issuer=issuer), host="127.0.0.1"
        )


@pytest.mark.parametrize("host", [" 127.0.0.1", "127.0.0.1 ", " localhost "])
def test_http_server_config_rejects_whitespace_host(host: str) -> None:
    with pytest.raises(ValueError, match="host"):
        HttpServerConfig(host=host)


@pytest.mark.parametrize(
    "placeholder",
    [
        "replace-with-a-long-random-token",
        "REPLACE_WITH_YOUR_TOKEN",
        "your-token-here",
        "your token",
        "your api token",
        "change-me-before-use",
        "changeme",
        "CHANGEME",
        "example token",
        "insert token",
        "placeholder-token",
        "example-token-value",
    ],
)
def test_boot_refuses_placeholder_api_token(
    placeholder: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SLAVIK_ADMIN_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="SLAVIK_API_TOKEN still holds") as excinfo:
        ensure_http_auth_boot_config(_cloudflare_config(api_token=placeholder), host="127.0.0.1")
    # The refusal names the variable, never echoes the credential.
    assert placeholder not in str(excinfo.value)


def test_boot_refuses_placeholder_admin_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "replace-with-a-long-random-token")
    with pytest.raises(RuntimeError, match="SLAVIK_ADMIN_TOKEN still holds"):
        ensure_http_auth_boot_config(_cloudflare_config(), host="127.0.0.1")


def test_local_bypass_still_refuses_placeholder_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The bypass grants owner identity without a credential, but a
    # placeholder Bearer/admin token left in the environment is still a
    # publicly known credential for the automation/admin lanes.
    monkeypatch.delenv("SLAVIK_ADMIN_TOKEN", raising=False)
    config = HttpAuthConfig(
        api_token="replace-with-a-long-random-token",
        allow_unauth_local=True,
        browser_auth_mode="cloudflare",
    )
    with pytest.raises(RuntimeError, match="SLAVIK_API_TOKEN still holds"):
        ensure_http_auth_boot_config(config, host="127.0.0.1")

    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "change-me-before-use")
    with pytest.raises(RuntimeError, match="SLAVIK_ADMIN_TOKEN still holds"):
        ensure_http_auth_boot_config(_bypass_config(), host="127.0.0.1")


def test_boot_accepts_non_placeholder_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret-value")
    config = _cloudflare_config(api_token="automation-token")
    assert ensure_http_auth_boot_config(config, host="127.0.0.1") == config


def test_documented_token_placeholders_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every SLAVIK_*_TOKEN value printed in the operator docs is a
    placeholder by construction; boot must refuse each verbatim copy.
    Parsing the docs keeps the guard honest when a placeholder is
    reworded: a new wording without a known marker fails here."""
    import re

    monkeypatch.delenv("SLAVIK_ADMIN_TOKEN", raising=False)
    repo_root = Path(__file__).resolve().parents[1]
    documented: list[tuple[str, str]] = []
    for relative in ("README.md", "docs/for-humans/DEPLOYMENT.md", ".env.example"):
        text = (repo_root / relative).read_text(encoding="utf-8")
        for name, value in re.findall(r"SLAVIK_(API|ADMIN)_TOKEN=([^\s`]+)", text):
            cleaned = value.strip("\"'")
            if cleaned:
                documented.append((name, cleaned))
    assert len(documented) >= 2, "docs no longer print token placeholders"
    for name, value in documented:
        if name == "API":
            with pytest.raises(RuntimeError, match="SLAVIK_API_TOKEN still holds"):
                ensure_http_auth_boot_config(_cloudflare_config(api_token=value), host="127.0.0.1")
        else:
            monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", value)
            with pytest.raises(RuntimeError, match="SLAVIK_ADMIN_TOKEN still holds"):
                ensure_http_auth_boot_config(_cloudflare_config(), host="127.0.0.1")
            monkeypatch.delenv("SLAVIK_ADMIN_TOKEN", raising=False)
