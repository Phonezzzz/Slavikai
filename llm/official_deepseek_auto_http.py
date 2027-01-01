"""Explicit one-POST transport for the scoped diagnostic DeepSeek Auto route.

The earlier official ordinary-text sender rejects tools. Its low-level direct
TLS HTTP lifecycle is retained here, with a different narrow canonical wire
validator for the diagnostic read-only tool subset. No default sender,
credential discovery, grant minting route, or provider activation.
"""

from __future__ import annotations

import asyncio
import math
import ssl
import threading
from _thread import LockType
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Protocol
from uuid import UUID

import aiohttp
from requests.utils import DEFAULT_CA_BUNDLE_PATH

from llm.deepseek_brain import DEEPSEEK_ENDPOINT as BRAIN_ENDPOINT
from llm.diagnostic_deepseek_auto import (
    MAX_INPUT_BYTES,
    MAX_REPLY_BYTES,
    MODEL,
    TOOLS,
    DiagnosticBinding,
    DiagnosticRefused,
    DiagnosticReply,
    Ledger,
    SyntheticDeepSeekAutoGate,
    _body,
    qualified,
)
from llm.strict_json import loads_strict
from llm.types import ModelConfig
from shared.provider_budget import checked_provider_digest
from shared.task_run import RunScope, TaskRun

ENDPOINT = "https://api.deepseek.com/chat/completions"
CATALOG_MAX_OUTPUT = 393_216


def _valid_key(key: object) -> bool:
    # Bearer token alphabet, no header whitespace or escaping.
    return (
        type(key) is str
        and 1 <= len(key) <= 4096
        and all(c.isascii() and (c.isalnum() or c in "-._~+/=") for c in key)
    )


def _contains_bearer(raw: bytes, api_key: str) -> bool:
    key = api_key.encode("ascii")
    if key in raw:
        return True
    # Normalize JSON escapes before checking. Unparseable JSON is not a
    # qualified reply and will never reach either receipt or result digest.
    try:
        return key in _body(loads_strict(raw.decode("utf-8")))
    except (ValueError, UnicodeError, RecursionError, TypeError):
        return True


def _remaining(deadline_monotonic: float, deadline: datetime) -> float:
    return min(deadline_monotonic - monotonic(), (deadline - datetime.now(UTC)).total_seconds())


def _require_wire(body: bytes, config: ModelConfig) -> None:
    if type(body) is not bytes or not 1 <= len(body) <= MAX_INPUT_BYTES or not qualified(config):
        raise ValueError("Invalid diagnostic wire")
    try:
        data = loads_strict(body.decode("ascii"))
        if (
            type(data) is not dict
            or set(data)
            - {
                "model",
                "messages",
                "thinking",
                "temperature",
                "top_p",
                "max_tokens",
                "stream",
                "tools",
                "tool_choice",
            }
            or _body(data) != body
            or data.get("model") != MODEL
            or data.get("thinking") != {"type": "disabled"}
            or data.get("stream") is not False
            or type(data.get("max_tokens")) is not int
            or data["max_tokens"] != config.max_tokens
            or type(data.get("temperature")) not in (int, float)
            or data["temperature"] != config.temperature
            or (("top_p" in data) != (config.top_p is not None))
            or (
                "top_p" in data
                and (type(data["top_p"]) not in (int, float) or data["top_p"] != config.top_p)
            )
        ):
            raise ValueError
        messages = data.get("messages")
        if type(messages) is not list or not 1 <= len(messages) <= 128:
            raise ValueError
        tools = data.get("tools")
        if tools is None:
            if "tools" in data or "tool_choice" in data:
                raise ValueError
        else:
            if (
                type(tools) is not list
                or not 1 <= len(tools) <= len(TOOLS)
                or data.get("tool_choice") != "auto"
            ):
                raise ValueError
            names: set[str] = set()
            for item in tools:
                if (
                    type(item) is not dict
                    or set(item) != {"type", "function"}
                    or item["type"] != "function"
                ):
                    raise ValueError
                fn = item["function"]
                if (
                    type(fn) is not dict
                    or set(fn) != {"name", "description", "parameters"}
                    or type(fn["name"]) is not str
                    or fn["name"] not in TOOLS
                    or fn["name"] in names
                    or type(fn["description"]) is not str
                    or type(fn["parameters"]) is not dict
                ):
                    raise ValueError
                names.add(fn["name"])
        # Native assistant/tool observations are local read-only evidence.
        # Reject arbitrary roles, attachments, command fields, server calls,
        # reasoning, or a historical tool name outside this route.
        for msg in messages:
            if type(msg) is not dict or type(msg.get("content")) is not str:
                raise ValueError
            role = msg.get("role")
            if role in ("system", "user"):
                if set(msg) != {"role", "content"}:
                    raise ValueError
            elif role == "tool":
                if (
                    set(msg) != {"role", "content", "tool_call_id"}
                    or type(msg["tool_call_id"]) is not str
                    or not msg["tool_call_id"]
                ):
                    raise ValueError
            elif role == "assistant":
                if set(msg) - {"role", "content", "tool_calls"}:
                    raise ValueError
                if "tool_calls" in msg:
                    calls = msg["tool_calls"]
                    if type(calls) is not list or not 1 <= len(calls) <= 8:
                        raise ValueError
                    for call in calls:
                        if (
                            type(call) is not dict
                            or set(call) != {"id", "type", "function"}
                            or call["type"] != "function"
                            or type(call["id"]) is not str
                            or not call["id"]
                        ):
                            raise ValueError
                        fn = call["function"]
                        if (
                            type(fn) is not dict
                            or set(fn) != {"name", "arguments"}
                            or type(fn["name"]) is not str
                            or fn["name"] not in TOOLS
                            or type(fn["arguments"]) is not str
                            or not isinstance(loads_strict(fn["arguments"]), dict)
                        ):
                            raise ValueError
            else:
                raise ValueError
        if messages[-1]["role"] not in ("user", "tool", "system"):
            raise ValueError
    except (ValueError, UnicodeError, RecursionError, TypeError):
        raise ValueError("Invalid diagnostic wire") from None


class OfficialSender(Protocol):
    async def __call__(
        self,
        body: bytes,
        *,
        config: ModelConfig,
        api_key: str,
        deadline_monotonic: float,
        deadline: datetime,
        cancelled: Callable[[], bool],
    ) -> DiagnosticReply: ...


async def send_official_deepseek_auto_http_once(
    body: bytes,
    *,
    config: ModelConfig,
    api_key: str,
    deadline_monotonic: float,
    deadline: datetime,
    cancelled: Callable[[], bool],
) -> DiagnosticReply:
    """One direct HTTPS POST; explicit caller only, no implicit retries."""
    _require_wire(body, config)
    if BRAIN_ENDPOINT != ENDPOINT or not _valid_key(api_key) or _contains_bearer(body, api_key):
        raise ValueError("Official diagnostic route unavailable")
    remaining = _remaining(deadline_monotonic, deadline)
    if not math.isfinite(remaining) or not 0 < remaining <= 120 or cancelled() is not False:
        raise TimeoutError("Official diagnostic dispatch closed")
    try:
        async with asyncio.timeout(remaining):
            resolver = aiohttp.AsyncResolver(timeout=remaining)
            try:
                ssl_context = ssl.create_default_context(cafile=DEFAULT_CA_BUNDLE_PATH)
                async with aiohttp.TCPConnector(
                    resolver=resolver, force_close=True, limit=1
                ) as connector:
                    async with aiohttp.ClientSession(
                        connector=connector,
                        trust_env=False,
                        auto_decompress=False,
                        raise_for_status=False,
                        timeout=aiohttp.ClientTimeout(
                            total=remaining,
                            connect=remaining,
                            sock_connect=remaining,
                            sock_read=remaining,
                        ),
                    ) as session:
                        if (
                            _remaining(deadline_monotonic, deadline) <= 0
                            or cancelled() is not False
                        ):
                            raise TimeoutError("Official diagnostic dispatch closed")
                        async with session.post(
                            ENDPOINT,
                            data=body,
                            headers={
                                "Content-Type": "application/json",
                                "Accept": "application/json",
                                "Accept-Encoding": "identity",
                                "Authorization": f"Bearer {api_key}",
                            },
                            allow_redirects=False,
                            proxy=None,
                            ssl=ssl_context,
                        ) as response:
                            if (
                                response.headers.get("Content-Encoding", "identity").lower()
                                != "identity"
                                or (
                                    response.content_length is not None
                                    and response.content_length > MAX_REPLY_BYTES
                                )
                                or response.content_type != "application/json"
                            ):
                                raise ValueError("Official diagnostic response unavailable")
                            raw = bytearray()
                            async for chunk in response.content.iter_chunked(8 * 1024):
                                if (
                                    len(raw) + len(chunk) > MAX_REPLY_BYTES
                                    or _remaining(deadline_monotonic, deadline) <= 0
                                    or cancelled() is not False
                                ):
                                    raise ValueError("Official diagnostic response unavailable")
                                raw.extend(chunk)
                            if (
                                _remaining(deadline_monotonic, deadline) <= 0
                                or cancelled() is not False
                            ):
                                raise TimeoutError("Official diagnostic dispatch closed")
                            # A misbehaving service must not echo the bearer into
                            # the response digest, result, tool arguments, or log.
                            if _contains_bearer(bytes(raw), api_key):
                                raise ValueError("Official diagnostic response unavailable")
                            return DiagnosticReply(response.status, bytes(raw))
            finally:
                await resolver.close()
    except (Exception, asyncio.CancelledError):
        raise RuntimeError("Official diagnostic outcome unknown") from None


@dataclass(frozen=True)
class BoundDiagnosticCredential:
    """Ephemeral credential result from the trusted owner binding resolver."""

    scope: RunScope
    provider: str
    binding_digest: str
    bearer: str = field(repr=False, compare=False)


@dataclass(frozen=True)
class VerifiedDiagnosticAuthorization:
    """Trusted in-process owner preflight facts, never parsed from HTTP/model data.

    The caller must attest the actual official capability observation, funded
    account and current opaque credential binding. Digests refer to those
    records, never the bearer bytes. This object cannot authenticate itself;
    the trusted current-proof callback verifies the same local authorization
    facts without network I/O. It must independently remain true. The grant
    is one process-local object, never reconstructed on restart or replay.
    """

    grant_id: str
    scope: RunScope
    session_incarnation: str
    workspace_root: Path
    config: ModelConfig
    capability_evidence_digest: str
    funding_evidence_digest: str
    credential_binding_digest: str
    catalog_max_output: int
    expires_at: datetime
    current: Callable[[], bool] = field(repr=False, compare=False)
    credential: Callable[[], BoundDiagnosticCredential | None] = field(repr=False, compare=False)
    _used: threading.Event = field(
        default_factory=threading.Event, repr=False, compare=False, init=False
    )
    _lock: LockType = field(default_factory=threading.Lock, repr=False, compare=False, init=False)

    def __post_init__(self) -> None:
        if (
            str(UUID(self.grant_id)) != self.grant_id
            or type(self.scope) is not RunScope
            or not self.scope.principal_id
            or not self.scope.session_id
            or not self.session_incarnation
            or not self.workspace_root.is_absolute()
            or not qualified(self.config)
            or type(self.catalog_max_output) is not int
            or self.catalog_max_output != CATALOG_MAX_OUTPUT
            or self.expires_at.tzinfo is None
            or self.expires_at <= datetime.now(UTC)
        ):
            raise ValueError("Unqualified diagnostic authorization")
        for digest in (
            self.capability_evidence_digest,
            self.funding_evidence_digest,
            self.credential_binding_digest,
        ):
            checked_provider_digest(digest)

    def live(self) -> bool:
        try:
            return datetime.now(UTC) < self.expires_at and self.current() is True
        except Exception:
            return False

    def claim(self) -> None:
        if not self.live():
            raise DiagnosticRefused("diagnostic_authorization_unavailable")
        with self._lock:
            if self._used.is_set():
                raise DiagnosticRefused("diagnostic_authorization_unavailable")
            self._used.set()


class OfficialDeepSeekAutoGate(SyntheticDeepSeekAutoGate):
    """No production construction path; explicitly injected grant and sender."""

    def __init__(
        self, authorization: VerifiedDiagnosticAuthorization, *, sender: OfficialSender
    ) -> None:
        if type(authorization) is not VerifiedDiagnosticAuthorization or not callable(sender):
            raise ValueError("Diagnostic authorization unavailable")
        self.authorization = authorization
        self._sender = sender
        super().__init__(
            scope=authorization.scope,
            session_incarnation=authorization.session_incarnation,
            config=authorization.config,
            workspace_root=authorization.workspace_root,
            transport=self._send,
        )

    def preflight(self) -> bool:
        return (
            super().preflight()
            and self.authorization.live()
            and not self.authorization._used.is_set()
        )

    def _deadline(self) -> datetime:
        return min(super()._deadline(), self.authorization.expires_at).astimezone(UTC)

    def _route_evidence(self) -> dict[str, object]:
        grant = self.authorization
        return {
            "protocol": "official_deepseek_auto_requests_v1",
            "grant": grant.grant_id,
            "capability": grant.capability_evidence_digest,
            "funding": grant.funding_evidence_digest,
            "credential_binding": grant.credential_binding_digest,
            "catalog_max_output": grant.catalog_max_output,
        }

    def enroll(
        self,
        store: Ledger,
        run: TaskRun,
        session_incarnation: str,
        config: ModelConfig,
        workspace_root: Path,
        *,
        current: Callable[[], bool],
    ) -> DiagnosticBinding:
        if not self.eligible(run.scope, session_incarnation, config, workspace_root):
            raise DiagnosticRefused("diagnostic_authorization_unavailable")
        self.authorization.claim()
        return super().enroll(
            store,
            run,
            session_incarnation,
            config,
            workspace_root,
            current=lambda: current() and self.authorization.live(),
        )

    def _send(
        self, body: bytes, *, deadline: datetime, cancelled: Callable[[], bool]
    ) -> DiagnosticReply:
        # This synchronous adapter is called in the existing native Auto worker.
        # Refuse if someone tries to use it on an already running async loop.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise DiagnosticRefused("diagnostic_worker_required")
        grant = self.authorization
        _require_wire(body, grant.config)
        if not grant.live() or cancelled():
            raise DiagnosticRefused("diagnostic_authorization_unavailable")
        deadline = min(deadline, grant.expires_at)
        try:
            credential = grant.credential()
        except Exception:
            raise DiagnosticRefused("diagnostic_credential_unavailable") from None
        if (
            type(credential) is not BoundDiagnosticCredential
            or credential.scope != grant.scope
            or credential.provider != "deepseek"
            or credential.binding_digest != grant.credential_binding_digest
            or not _valid_key(credential.bearer)
        ):
            raise DiagnosticRefused("diagnostic_credential_unavailable")
        key = credential.bearer
        del credential
        try:
            remaining = (deadline - datetime.now(UTC)).total_seconds()
            if remaining <= 0 or not grant.live() or cancelled() or _contains_bearer(body, key):
                raise DiagnosticRefused("diagnostic_authorization_unavailable")
            deadline_monotonic = monotonic() + min(remaining, 120)

            async def invoke(bound_key: str) -> DiagnosticReply:
                async with asyncio.timeout(min(remaining, 120)):
                    return await self._sender(
                        body,
                        config=grant.config,
                        api_key=bound_key,
                        deadline_monotonic=deadline_monotonic,
                        deadline=deadline,
                        cancelled=lambda: cancelled() or not grant.live(),
                    )

            reply = asyncio.run(invoke(key))
            if (
                type(reply) is not DiagnosticReply
                or type(reply.body) is not bytes
                or len(reply.body) > MAX_REPLY_BYTES
                or _contains_bearer(reply.body, key)
            ):
                raise RuntimeError("Official diagnostic outcome unknown")
            return reply
        except (Exception, asyncio.CancelledError):
            raise RuntimeError("Official diagnostic outcome unknown") from None
        finally:
            del key
