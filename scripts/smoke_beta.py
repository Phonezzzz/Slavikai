#!/usr/bin/env python3
"""Post-start smoke check for a production SlavikAI server.

Beyond liveness this verifies the auth boundary shape: the Bearer
automation token must not open the browser UI API, and the owner
diagnostics/metrics surfaces must refuse unauthenticated requests.
A server booted with the local unauthenticated bypass (or otherwise
misconfigured) fails here instead of looking healthy. It does not
prove browser login works -- that needs a real Cloudflare Access
sign-in, which no smoke script can perform for the operator.
"""

from __future__ import annotations

import ipaddress
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message
from typing import IO

from dotenv import load_dotenv


def _is_loopback_host(hostname: str | None) -> bool:
    # Mirrors config.http_server_config.is_loopback_host; duplicated
    # because this script runs standalone (scripts/ on sys.path).
    if not hostname:
        return False
    if hostname.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow redirects: the Bearer token must stay on base_url."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        return None


# ProxyHandler({}) is load-bearing: build_opener otherwise honours
# http_proxy/https_proxy from the environment (load_dotenv can pull
# them from .env) and urllib does not bypass proxies even for
# 127.0.0.1, which would send the Bearer token in plaintext to the
# proxy and let it fabricate smoke answers. Smoke talks to the
# origin directly, never through a proxy.
_OPENER = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))


def _get(
    base_url: str, path: str, token: str | None = None
) -> tuple[int, dict[str, object] | None]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"{base_url}{path}", headers=headers)  # noqa: S310
    try:
        with _OPENER.open(request, timeout=10) as response:
            status = response.status
            raw = response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, None
    try:
        body = raw.decode("utf-8")
    except UnicodeDecodeError:
        # A non-UTF8 body is a failed check, not a traceback.
        return status, None
    try:
        payload = json.loads(body)
    except ValueError:
        return status, None
    return status, payload if isinstance(payload, dict) else None


def main() -> int:
    load_dotenv(override=False)
    base_url = os.getenv("SLAVIK_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    token = os.getenv("SLAVIK_API_TOKEN", "").strip()
    if not token:
        print("ERROR: set SLAVIK_API_TOKEN before running smoke-prod", file=sys.stderr)
        return 2
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "https" and not _is_loopback_host(parsed.hostname):
        # Same rule as the provider-URL guard: plaintext HTTP is a
        # loopback-only lane; never send the Bearer token over it to
        # a remote host.
        print(
            "ERROR: refusing to send SLAVIK_API_TOKEN over plaintext HTTP "
            f"to non-loopback host {parsed.hostname!r}; use https:// or a "
            "loopback SLAVIK_BASE_URL",
            file=sys.stderr,
        )
        return 2
    try:
        health_status, health = _get(base_url, "/healthz")
        models_status, models = _get(base_url, "/v1/models", token)
        settings_status, _ = _get(base_url, "/ui/api/settings", token)
        diagnostics_status, _ = _get(base_url, "/ui/api/diagnostics")
        metrics_status, _ = _get(base_url, "/ui/api/metrics")
    except OSError as exc:
        print(f"ERROR: beta smoke check failed: {exc}", file=sys.stderr)
        return 1
    failures: list[str] = []
    if health_status != 200 or health is None or health.get("status") != "ok":
        failures.append(f"/healthz did not report status=ok (HTTP {health_status})")
    elif "version" in health or "build_sha" in health:
        failures.append("/healthz leaks version/build_sha; build identity is owner-only")
    if models_status != 200 or models is None or "data" not in models:
        failures.append(f"/v1/models with Bearer token failed (HTTP {models_status})")
    if settings_status != 401:
        failures.append(
            "Bearer token must not authenticate /ui/api/settings "
            f"(expected 401, got HTTP {settings_status}); the browser lane "
            "is Cloudflare Access only -- is the local bypass enabled?"
        )
    for path, status in (
        ("/ui/api/diagnostics", diagnostics_status),
        ("/ui/api/metrics", metrics_status),
    ):
        if status != 401:
            failures.append(
                f"unauthenticated {path} must return 401 (got HTTP {status}); "
                "owner surfaces require a verified identity"
            )
    if failures:
        for failure in failures:
            print(f"ERROR: beta smoke check: {failure}", file=sys.stderr)
        return 1
    print(
        f"OK: SlavikAI is healthy at {base_url} (status=ok; /healthz "
        "deliberately reports no version); the authenticated models "
        "endpoint is ready and the browser/owner auth boundaries refuse "
        "Bearer and unauthenticated requests. Browser login itself "
        "still needs a real Cloudflare Access sign-in check."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
