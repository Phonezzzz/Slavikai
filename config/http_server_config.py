from __future__ import annotations

import ipaddress
import os
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from llm.strict_json import loads_strict, read_bounded_text_file
from shared.identity import normalize_email

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MAX_REQUEST_BYTES = 1_000_000
DEFAULT_PATH = Path("config/http_server.json")
DEFAULT_ALLOW_UNAUTH_LOCAL = False
BrowserAuthMode = Literal["token", "cloudflare"]

EFFECTS_DISABLED_ENV = "SLAVIK_EFFECTS_DISABLED"

# Placeholder values copied verbatim from the deployment docs
# (docs/for-humans/DEPLOYMENT.md, README.md, .env.example). Booting with
# them yields a healthy-looking server whose browser login can never
# succeed, so boot refuses them instead of starting degraded-silently.
_PLACEHOLDER_ISSUER_HOSTS = frozenset({"your-team.cloudflareaccess.com"})
_PLACEHOLDER_AUDS = frozenset({"your-access-application-aud"})
_PLACEHOLDER_OWNER_EMAILS = frozenset({"owner@example.com"})

# The same docs print placeholder Bearer credentials
# (``SLAVIK_API_TOKEN=replace-with-...``). Unlike the Cloudflare
# placeholders above, a copied token placeholder does not break login:
# it boots a healthy server whose automation/admin credential is
# publicly known. Boot therefore refuses token values carrying a
# documentation placeholder marker. This is a marker check, not an
# entropy judge: a weak but non-placeholder token is the operator's
# choice and is not second-guessed here. The guard test
# ``test_documented_token_placeholders_are_refused`` parses the docs
# and fails if a reworded placeholder carries no known marker.
_PLACEHOLDER_TOKEN_PATTERN = re.compile(
    r"replace[-_ ]|placeholder|change[-_ ]?me|your[-_ ][a-z0-9_ -]*token"
    r"|example[-_ ]?token|insert[-_ ]?token"
)


@dataclass(frozen=True)
class HttpServerConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES

    def __post_init__(self) -> None:
        # Every construction path (JSON file, env overrides, direct)
        # gets the same fail-closed shape: an empty host would make
        # aiohttp bind all interfaces, bool is not an int here, and
        # out-of-range numbers must refuse boot, not bind weirdly.
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("http_server.host должен быть непустой строкой.")
        if self.host != self.host.strip():
            # aiohttp cannot bind a host with surrounding whitespace;
            # refuse at config time instead of crashing on bind.
            raise ValueError("http_server.host не должен содержать пробелы по краям.")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("http_server.port должен быть int в диапазоне 1..65535.")
        if type(self.max_request_bytes) is not int or self.max_request_bytes <= 0:
            raise ValueError("http_server.max_request_bytes должен быть int > 0.")

    def to_dict(self) -> dict[str, object]:
        return {
            "host": self.host,
            "port": self.port,
            "max_request_bytes": self.max_request_bytes,
        }


@dataclass(frozen=True)
class HttpAuthConfig:
    api_token: str
    allow_unauth_local: bool = DEFAULT_ALLOW_UNAUTH_LOCAL
    browser_auth_mode: BrowserAuthMode = "cloudflare"
    cloudflare_access_issuer: str = ""
    cloudflare_access_aud: str = ""
    owner_email: str = ""


def load_http_server_config(path: Path = DEFAULT_PATH) -> HttpServerConfig:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return HttpServerConfig()
    try:
        # Strict: a duplicated host/port key must not silently
        # rebind the server (last-wins), and deep nesting or a lone
        # surrogate must stay inside the RuntimeError below.
        data = loads_strict(
            read_bounded_text_file(path, encoding="utf-8-sig"),
            duplicate_key_prefix="duplicate http_server config key",
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Ошибка чтения http_server.json: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("http_server.json должен содержать объект.")
    host = data.get("host", DEFAULT_HOST)
    port = data.get("port", DEFAULT_PORT)
    max_request_bytes = data.get("max_request_bytes", DEFAULT_MAX_REQUEST_BYTES)
    if not isinstance(host, str):
        raise ValueError("http_server.host должен быть непустой строкой.")
    return HttpServerConfig(
        host=host.strip(),
        port=port,
        max_request_bytes=max_request_bytes,
    )


def resolve_http_server_config(path: Path = DEFAULT_PATH) -> HttpServerConfig:
    config = load_http_server_config(path)
    host_raw = os.getenv("SLAVIK_HTTP_HOST")
    port_raw = os.getenv("SLAVIK_HTTP_PORT")
    max_bytes_raw = os.getenv("SLAVIK_HTTP_MAX_REQUEST_BYTES")

    host = config.host
    if isinstance(host_raw, str) and host_raw.strip():
        host = host_raw.strip()

    port = config.port
    if isinstance(port_raw, str) and port_raw.strip():
        try:
            port = int(port_raw.strip())
        except ValueError as exc:
            raise ValueError("SLAVIK_HTTP_PORT должен быть int.") from exc

    max_bytes = config.max_request_bytes
    if isinstance(max_bytes_raw, str) and max_bytes_raw.strip():
        try:
            max_bytes = int(max_bytes_raw.strip())
        except ValueError as exc:
            raise ValueError("SLAVIK_HTTP_MAX_REQUEST_BYTES должен быть int.") from exc

    return HttpServerConfig(host=host, port=port, max_request_bytes=max_bytes)


def resolve_effects_disabled() -> bool:
    """Strict opt-in for the effects-disabled verification boot (E08).

    Unset/empty means effects are enabled (the normal boot). Only the
    literal ``true``/``false`` (case-insensitive, surrounding space
    ignored) are accepted: a typo such as ``yes`` or ``1`` must refuse
    boot instead of silently booting with effects enabled while the
    operator believes the restored instance is inert.
    """
    raw = os.getenv(EFFECTS_DISABLED_ENV, "")
    normalized = raw.strip().lower()
    if normalized in {"", "false"}:
        return False
    if normalized == "true":
        return True
    raise ValueError(f"{EFFECTS_DISABLED_ENV} must be true or false, refusing to boot on {raw!r}.")


def resolve_http_auth_config() -> HttpAuthConfig:
    api_token_raw = os.getenv("SLAVIK_API_TOKEN", "")
    allow_unauth_raw = os.getenv("SLAVIK_ALLOW_UNAUTH_LOCAL", "")
    allow_unauth_local = allow_unauth_raw.strip().lower() == "true"
    browser_auth_raw = os.getenv("SLAVIK_BROWSER_AUTH", "cloudflare").strip().lower()
    browser_auth_mode: BrowserAuthMode
    if browser_auth_raw == "token":
        browser_auth_mode = "token"
    elif browser_auth_raw == "cloudflare":
        browser_auth_mode = "cloudflare"
    else:
        raise ValueError("SLAVIK_BROWSER_AUTH должен быть token|cloudflare.")
    team_domain = os.getenv("SLAVIK_CLOUDFLARE_ACCESS_TEAM_DOMAIN", "").strip()
    issuer = _cloudflare_issuer(team_domain)
    return HttpAuthConfig(
        api_token=api_token_raw.strip(),
        allow_unauth_local=allow_unauth_local,
        browser_auth_mode=browser_auth_mode,
        cloudflare_access_issuer=issuer,
        cloudflare_access_aud=os.getenv("SLAVIK_CLOUDFLARE_ACCESS_AUD", "").strip(),
        owner_email=os.getenv("SLAVIK_OWNER_EMAIL", "").strip().casefold(),
    )


def is_loopback_host(host: object) -> bool:
    """True only for a provably loopback bind host, fail-closed.

    127.0.0.0/8, ::1 and the literal name ``localhost`` qualify.
    Everything else -- wildcard binds, LAN/public addresses, other
    hostnames (never resolved: DNS answers are not a boot-time proof),
    empty or non-string values -- is not loopback. Forms aiohttp
    cannot bind at all (bracketed ``[::1]``, surrounding whitespace)
    are not loopback either: classification matches the actual bind,
    so refusal is a clear boot error, not a bind crash. Config
    loading strips whitespace before this check on normal paths.
    """
    if not isinstance(host, str):
        return False
    if host.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_placeholder_issuer(issuer: str) -> bool:
    """True for the documentation team domain in any URL dressing.

    Compares the parsed hostname, so :443, a trailing dot or a path
    cannot dress the placeholder up as a real issuer. A real team
    domain never equals the placeholder host, so legitimate config
    is unaffected.
    """
    hostname = urllib.parse.urlparse(issuer.strip()).hostname
    return hostname is not None and hostname.rstrip(".").casefold() in _PLACEHOLDER_ISSUER_HOSTS


def _is_placeholder_token(value: str) -> bool:
    """True for a documentation placeholder credential, any dressing.

    Case and separator dressing do not disguise the marker
    (``REPLACE_WITH_...`` is the same copied placeholder). The value
    itself is never echoed into the refusal message.
    """
    return _PLACEHOLDER_TOKEN_PATTERN.search(value.strip().casefold()) is not None


def _refuse_placeholder_tokens(resolved: HttpAuthConfig) -> None:
    """Refuse publicly known placeholder Bearer credentials at boot.

    Covers both inbound token lanes: ``SLAVIK_API_TOKEN`` (resolved
    into the config) and ``SLAVIK_ADMIN_TOKEN`` (read from the
    environment by the auth layer at request time, so boot validates
    the same environment value). Runs in every mode, including the
    local bypass: the bypass needs no credential, but a placeholder
    token left in the environment is still a known credential for the
    automation/admin lanes.
    """
    if _is_placeholder_token(resolved.api_token):
        raise RuntimeError(
            "SLAVIK_API_TOKEN still holds the documentation placeholder; set a real random token."
        )
    admin_token = os.getenv("SLAVIK_ADMIN_TOKEN", "")
    if _is_placeholder_token(admin_token):
        raise RuntimeError(
            "SLAVIK_ADMIN_TOKEN still holds the documentation placeholder; "
            "set a real random token or unset it."
        )


def ensure_http_auth_boot_config(
    auth_config: HttpAuthConfig | None = None,
    *,
    host: str | None = None,
) -> HttpAuthConfig:
    """Validate auth config before bind; refuse unsafe combinations.

    ``host`` is the address the server is about to bind. The local
    unauthenticated bypass grants owner identity, so it is accepted
    only on a provably loopback host; a missing host proves nothing
    and is refused the same way. Cloudflare mode may bind externally
    as an explicit operator opt-in (TLS proxy/tunnel in front).
    """
    resolved = auth_config or resolve_http_auth_config()
    _refuse_placeholder_tokens(resolved)
    if resolved.allow_unauth_local:
        if not is_loopback_host(host):
            raise RuntimeError(
                "SLAVIK_ALLOW_UNAUTH_LOCAL=true is only allowed on a loopback "
                f"host, refusing to boot on {host!r}. Bind 127.0.0.1/::1 or "
                "disable the bypass and configure Cloudflare Access."
            )
        return resolved
    if not resolved.api_token:
        raise RuntimeError("SLAVIK_API_TOKEN is required unless SLAVIK_ALLOW_UNAUTH_LOCAL=true.")
    if resolved.browser_auth_mode != "cloudflare":
        raise RuntimeError(
            "SLAVIK_BROWSER_AUTH=token is not supported for server boot; "
            "use Cloudflare Access browser auth."
        )
    if not resolved.cloudflare_access_issuer:
        raise RuntimeError("SLAVIK_CLOUDFLARE_ACCESS_TEAM_DOMAIN is required.")
    if _is_placeholder_issuer(resolved.cloudflare_access_issuer):
        raise RuntimeError(
            "SLAVIK_CLOUDFLARE_ACCESS_TEAM_DOMAIN still holds the documentation "
            "placeholder; set the real Cloudflare Access team domain."
        )
    if not resolved.cloudflare_access_aud:
        raise RuntimeError("SLAVIK_CLOUDFLARE_ACCESS_AUD is required.")
    if resolved.cloudflare_access_aud.strip().casefold() in _PLACEHOLDER_AUDS:
        raise RuntimeError(
            "SLAVIK_CLOUDFLARE_ACCESS_AUD still holds the documentation "
            "placeholder; set the real Access application AUD."
        )
    if normalize_email(resolved.owner_email) is None:
        raise RuntimeError("SLAVIK_OWNER_EMAIL is required and must be a valid email.")
    if normalize_email(resolved.owner_email) in _PLACEHOLDER_OWNER_EMAILS:
        raise RuntimeError(
            "SLAVIK_OWNER_EMAIL still holds the documentation placeholder; "
            "set the real owner email."
        )
    return resolved


def _cloudflare_issuer(team_domain: str) -> str:
    normalized = team_domain.strip().rstrip("/")
    if not normalized:
        return ""
    if normalized.startswith("https://"):
        return normalized
    if "://" in normalized:
        raise ValueError("Cloudflare Access team domain должен использовать https.")
    return f"https://{normalized}"
