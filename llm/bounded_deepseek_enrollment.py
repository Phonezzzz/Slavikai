"""Owner-initiated read-only DeepSeek enrollment metadata, no client grants.

The catalog parser is the authoritative provider capability parser injected by
trusted composition. No fallback or guessed model limit. The durable ledger
counts requests, not dollars; the conservative funding check uses the current
published peak price/model envelope and is not an invoice or spend guarantee.
"""

from __future__ import annotations

import asyncio
import hashlib
import ssl
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal, Protocol

import aiohttp
from requests.utils import DEFAULT_CA_BUNDLE_PATH

from config.api_keys import SavedDeepSeekKeyBinding
from llm.diagnostic_deepseek_auto import (
    CONTEXT_LIMIT,
    MAX_OUTPUT,
    MAX_REQUESTS,
    MODEL,
    DiagnosticRefused,
    _body,
)
from llm.official_deepseek_auto_http import CATALOG_MAX_OUTPUT, _contains_bearer
from llm.strict_json import loads_strict

MetadataEndpoint = Literal["models", "balance"]
_METADATA_URLS = {
    "models": "https://api.deepseek.com/models",
    "balance": "https://api.deepseek.com/user/balance",
}
MAX_METADATA_BYTES = 128 * 1024
# Exact model's publicly documented peak uncached input and output prices.
# Full catalog context per request is conservative independently of serialized
# bytes/tokenizer; output counted separately. No chars→tokens conversion.
FUNDING_THRESHOLD = (
    Decimal(MAX_REQUESTS)
    * (Decimal(CONTEXT_LIMIT) * Decimal("0.30") + Decimal(MAX_OUTPUT) * Decimal("1.20"))
    / Decimal(1000000)
)


@dataclass(frozen=True)
class CatalogProof:
    model: str
    context_window: int
    max_output_tokens: int
    nonthinking: Literal["supported", "unsupported", "unknown"]


@dataclass(frozen=True)
class MetadataReply:
    status: int
    body: bytes = field(repr=False)


class MetadataTransport(Protocol):
    async def __call__(
        self, endpoint: MetadataEndpoint, *, api_key: str, current: Callable[[], Awaitable[bool]]
    ) -> MetadataReply: ...


async def fetch_official_deepseek_metadata(
    endpoint: MetadataEndpoint, *, api_key: str, current: Callable[[], Awaitable[bool]]
) -> MetadataReply:
    """One direct HTTPS GET on a closed allowlist, no redirects/proxy/retry."""
    if endpoint not in _METADATA_URLS or await current() is not True:
        raise DiagnosticRefused("diagnostic_authorization_unavailable")
    try:
        async with asyncio.timeout(12):
            resolver = aiohttp.AsyncResolver(timeout=12)
            try:
                ssl_context = ssl.create_default_context(cafile=DEFAULT_CA_BUNDLE_PATH)
                async with aiohttp.TCPConnector(
                    resolver=resolver, force_close=True, limit=1
                ) as conn:
                    async with aiohttp.ClientSession(
                        connector=conn,
                        trust_env=False,
                        auto_decompress=False,
                        timeout=aiohttp.ClientTimeout(total=12),
                        raise_for_status=False,
                    ) as session:
                        if await current() is not True:
                            raise ValueError
                        async with session.get(
                            _METADATA_URLS[endpoint],
                            allow_redirects=False,
                            headers={
                                "Authorization": f"Bearer {api_key}",
                                "Accept": "application/json",
                                "Accept-Encoding": "identity",
                            },
                            proxy=None,
                            ssl=ssl_context,
                        ) as response:
                            if (
                                response.status != 200
                                or response.content_type != "application/json"
                                or response.headers.get("Content-Encoding", "identity").lower()
                                != "identity"
                                or (
                                    response.content_length is not None
                                    and response.content_length > MAX_METADATA_BYTES
                                )
                            ):
                                return MetadataReply(response.status, b"")
                            raw = bytearray()
                            async for chunk in response.content.iter_chunked(8192):
                                if (
                                    len(raw) + len(chunk) > MAX_METADATA_BYTES
                                    or await current() is not True
                                ):
                                    raise ValueError
                                raw.extend(chunk)
                            if await current() is not True or _contains_bearer(bytes(raw), api_key):
                                raise ValueError
                            return MetadataReply(200, bytes(raw))
            finally:
                await resolver.close()
    except (Exception, asyncio.CancelledError):
        raise DiagnosticRefused("diagnostic_authorization_unavailable") from None


@dataclass(frozen=True, repr=False)
class VerifiedBoundedMetadata:
    credential_revision: str
    capability_digest: str
    funding_digest: str
    expires_at: datetime
    binding: SavedDeepSeekKeyBinding = field(repr=False)
    scope_current: Callable[[], bool] = field(repr=False)

    def current(self) -> bool:
        try:
            return (
                datetime.now(UTC) < self.expires_at
                and self.scope_current() is True
                and self.binding.current()
            )
        except Exception:
            return False


def _funding(data: object) -> tuple[str, ...]:
    if not isinstance(data, dict) or data.get("is_available") is not True:
        raise ValueError
    rows = data.get("balance_infos")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
        raise ValueError
    usd = [row for row in rows if isinstance(row, dict) and row.get("currency") == "USD"]
    if len(usd) != 1:
        raise ValueError
    values = []
    for key in ("total_balance", "granted_balance", "topped_up_balance"):
        raw = usd[0].get(key)
        if not isinstance(raw, str) or not 1 <= len(raw) <= 30:
            raise ValueError
        try:
            value = Decimal(raw)
        except InvalidOperation:
            raise ValueError from None
        exponent = value.as_tuple().exponent
        if (
            not value.is_finite()
            or not 0 <= value <= Decimal("1000000")
            or not isinstance(exponent, int)
            or exponent < -12
        ):
            raise ValueError
        values.append(value)
    if values[0] <= FUNDING_THRESHOLD or values[0] != values[1] + values[2]:
        raise ValueError
    return tuple(str(value) for value in values)


async def verify_bounded_metadata(
    binding: SavedDeepSeekKeyBinding,
    *,
    catalog_parser: Callable[[object], CatalogProof | None],
    current: Callable[[], bool],
    transport: MetadataTransport = fetch_official_deepseek_metadata,
    scope_check_async: Callable[[], Awaitable[bool]] | None = None,
) -> VerifiedBoundedMetadata:
    """Fresh catalog/funding on the same saved revision, never an ambient key.

    Caller must already prove verified Owner, explicit ordinary send, exact
    live session/security/root and idempotent admission. This is not a grant.
    """

    async def live() -> bool:
        try:
            scope_live = await scope_check_async() if scope_check_async is not None else current()
            return scope_live is True and binding.current()
        except Exception:
            return False

    async def get(endpoint: MetadataEndpoint) -> object:
        key = binding.bearer()
        if key is None or not await live():
            raise ValueError
        reply = await transport(endpoint, api_key=key, current=live)
        if (
            type(reply) is not MetadataReply
            or reply.status != 200
            or type(reply.body) is not bytes
            or not 1 <= len(reply.body) <= MAX_METADATA_BYTES
            or _contains_bearer(reply.body, key)
            or not await live()
        ):
            raise ValueError
        return loads_strict(reply.body.decode("utf-8"))

    try:
        catalog = catalog_parser(await get("models"))
        if (
            type(catalog) is not CatalogProof
            or catalog.model != MODEL
            or type(catalog.context_window) is not int
            or catalog.context_window != CONTEXT_LIMIT
            or type(catalog.max_output_tokens) is not int
            or catalog.max_output_tokens != CATALOG_MAX_OUTPUT
            or catalog.nonthinking not in {"supported", "unknown"}
        ):
            raise ValueError
        observed_at = datetime.now(UTC)
        funded = _funding(await get("balance"))
        if not await live():
            raise ValueError
        capability = hashlib.sha256(
            _body(
                {
                    "source": _METADATA_URLS["models"],
                    "model": MODEL,
                    "context_window": catalog.context_window,
                    "max_output_tokens": catalog.max_output_tokens,
                    "catalog_nonthinking": catalog.nonthinking,
                    "documented_tool_calls_nonthinking": "https://api-docs.deepseek.com/quick_start/pricing/",
                    "revision": binding.revision,
                    "observed_at": observed_at.isoformat(),
                }
            )
        ).hexdigest()
        funding = hashlib.sha256(
            _body(
                {
                    "source": _METADATA_URLS["balance"],
                    "currency": "USD",
                    "values": list(funded),
                    "revision": binding.revision,
                    "observed_at": datetime.now(UTC).isoformat(),
                }
            )
        ).hexdigest()
        return VerifiedBoundedMetadata(
            binding.revision,
            capability,
            funding,
            observed_at + timedelta(seconds=120),
            binding,
            current,
        )
    except (Exception, asyncio.CancelledError):
        raise DiagnosticRefused("diagnostic_authorization_unavailable") from None
