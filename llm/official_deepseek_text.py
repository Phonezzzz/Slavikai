"""One-shot official text transport for a separately qualified ordinary Ask.

No Run admission, grants, tool loop, retries, provider selection, credentials
lookup or runtime wiring lives here. The composer supplies an existing bounded
credential handle and exactly one reserved request. The network sender is an
explicit injection; importing this module does not activate it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import ssl
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import monotonic
from typing import Literal, Protocol

import aiohttp
from requests.utils import DEFAULT_CA_BUNDLE_PATH

from llm.deepseek_brain import DEEPSEEK_ENDPOINT as BRAIN_DEEPSEEK_ENDPOINT
from llm.strict_json import loads_strict
from shared.models import LLMMessage
from shared.ordinary_ask import checked_official_usage, official_route_digest
from shared.provider_budget import checked_provider_digest, checked_provider_time

# Neither config aliases nor generic Brain route changes widen this narrow
# qualification. A disagreement with the established official endpoint fails
# before network setup rather than redirecting to another provider address.
DEEPSEEK_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-flash"
MAX_REPLY_BYTES = 128 * 1024
MAX_INPUT_BYTES = 65_536
MAX_TEXT_OUTPUT_BYTES = 12 * 1024
MAX_MESSAGE_COUNT = 96


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _remaining(deadline_monotonic: float, deadline_at: str) -> float:
    if type(deadline_monotonic) not in (int, float) or not math.isfinite(deadline_monotonic):
        raise ValueError("Invalid deadline")
    wall = (checked_provider_time(deadline_at) - datetime.now(UTC)).total_seconds()
    return min(deadline_monotonic - monotonic(), wall)


@dataclass(frozen=True)
class OfficialDeepSeekRoute:
    max_output_tokens: int
    input_budget_bytes: int

    def __post_init__(self) -> None:
        official_route_digest(self.max_output_tokens, self.input_budget_bytes)

    @property
    def route_digest(self) -> str:
        return official_route_digest(self.max_output_tokens, self.input_budget_bytes)


@dataclass(frozen=True)
class PreparedOfficialText:
    body: bytes = field(repr=False)
    request_digest: str
    route_digest: str


def _canonical_body(route: OfficialDeepSeekRoute, messages: list[dict[str, str]]) -> bytes:
    if not 1 <= len(messages) <= MAX_MESSAGE_COUNT:
        raise ValueError("Invalid ordinary text input")
    content_chars = 0
    for message in messages:
        if (
            type(message) is not dict
            or set(message) != {"role", "content"}
            or type(message["role"]) is not str
            or message["role"] not in ("system", "user", "assistant")
            or type(message["content"]) is not str
        ):
            raise ValueError("Invalid ordinary text input")
        content_chars += len(message["content"])
        if content_chars > route.input_budget_bytes:
            raise ValueError("Ordinary text input over budget")
        try:
            message["content"].encode("utf-8", errors="strict")
        except UnicodeError:
            raise ValueError("Invalid ordinary text input") from None
    if messages[-1]["role"] != "user" or not messages[-1]["content"].strip():
        raise ValueError("Invalid ordinary text input")
    raw = json.dumps(
        {
            "model": DEEPSEEK_MODEL,
            "messages": messages,
            "thinking": {"type": "disabled"},
            "max_tokens": route.max_output_tokens,
            "stream": False,
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    if len(raw) > route.input_budget_bytes:
        raise ValueError("Ordinary text input over budget")
    return raw


def prepare_official_deepseek_text(
    route: OfficialDeepSeekRoute,
    messages: tuple[LLMMessage, ...],
) -> PreparedOfficialText:
    if type(route) is not OfficialDeepSeekRoute:
        raise ValueError("Unqualified ordinary text route")
    route.__post_init__()
    if type(messages) is not tuple or not 1 <= len(messages) <= MAX_MESSAGE_COUNT:
        raise ValueError("Invalid ordinary text input")
    copied: list[dict[str, str]] = []
    for msg in messages:
        if (
            type(msg) is not LLMMessage
            or type(msg.role) is not str
            or type(msg.content) is not str
            or msg.tool_call_id is not None
            or msg.tool_calls is not None
            or msg.reasoning_content is not None
            or type(msg.responses_items) is not tuple
            or msg.responses_items
        ):
            raise ValueError("Invalid ordinary text input")
        copied.append({"role": msg.role, "content": msg.content})
    body = _canonical_body(route, copied)
    return PreparedOfficialText(body, _digest(body), route.route_digest)


def _require_exact_wire(
    route: OfficialDeepSeekRoute,
    prepared: PreparedOfficialText,
    expected_request_digest: str,
    expected_route_digest: str,
) -> None:
    checked_provider_digest(expected_request_digest)
    checked_provider_digest(expected_route_digest)
    if (
        type(prepared) is not PreparedOfficialText
        or type(prepared.body) is not bytes
        or len(prepared.body) > route.input_budget_bytes
        or prepared.route_digest != route.route_digest
        or expected_route_digest != route.route_digest
        or prepared.request_digest != expected_request_digest
        or _digest(prepared.body) != expected_request_digest
    ):
        raise ValueError("Ordinary text wire mismatch")
    # Revalidate immutable bytes independently, not just their hash. An
    # asserted digest cannot turn an arbitrary JSON body into this route.
    try:
        body = loads_strict(prepared.body.decode("ascii"))
        if type(body) is not dict or type(body.get("messages")) is not list:
            raise ValueError
        if _canonical_body(route, body["messages"]) != prepared.body:
            raise ValueError
    except (ValueError, UnicodeError, RecursionError, TypeError):
        raise ValueError("Ordinary text wire mismatch") from None


def _require_narrow_http_body(body: bytes) -> None:
    # Defense in depth for the explicit low-level sender: arbitrary raw
    # bytes may not turn it into the generic Brain/tool API. The outer
    # one-shot boundary separately binds the trusted route/request digest.
    if type(body) is not bytes or not 1 <= len(body) <= MAX_INPUT_BYTES:
        raise ValueError("Invalid official wire")
    try:
        data = loads_strict(body.decode("ascii"))
        if type(data) is not dict or type(data.get("messages")) is not list:
            raise ValueError
        max_tokens = data.get("max_tokens")
        if type(max_tokens) is not int:
            raise ValueError
        route = OfficialDeepSeekRoute(max_tokens, len(body))
        if _canonical_body(route, data["messages"]) != body:
            raise ValueError
    except (ValueError, UnicodeError, RecursionError, TypeError):
        raise ValueError("Invalid official wire") from None


def _valid_key(api_key: object) -> bool:
    return (
        type(api_key) is str
        and 1 <= len(api_key) <= 4096
        and all(33 <= ord(char) <= 126 for char in api_key)
    )


@dataclass(frozen=True)
class RawOfficialReply:
    status_code: int
    body: bytes = field(repr=False)


class OfficialDeepSeekHTTPTransport(Protocol):
    async def __call__(
        self,
        body: bytes,
        *,
        api_key: str,
        deadline_monotonic: float,
        deadline_at: str,
        cancelled: Callable[[], bool],
    ) -> RawOfficialReply: ...


@dataclass(frozen=True)
class OfficialTextObserved:
    request_digest: str
    response_digest: str
    usage: tuple[int, int, int]
    text: str | None = field(repr=False)
    output_digest: str | None
    status_code: Literal[200] = 200
    receipt_kind: Literal["response"] = "response"
    # This is an observed request count, not a token/currency charge.
    reported_amount: Literal[1] = 1
    billed_amount: None = None


@dataclass(frozen=True)
class OfficialTextRefused:
    request_digest: str | None
    reason_code: str
    receipt_kind: Literal["pre_call_refused", "admission_refused"]
    status_code: int | None = None
    response_digest: str | None = None
    output_digest: None = None
    usage: None = None
    reported_amount: None = None
    billed_amount: None = None


@dataclass(frozen=True)
class OfficialTextUnknown:
    request_digest: str | None
    reason_code: str
    # A complete, independently verified response never reached the caller.
    # No settlement/retry permission or inferred cost in this outcome.
    billed_amount: None = None


OfficialTextOutcome = OfficialTextObserved | OfficialTextRefused | OfficialTextUnknown


def _qualified_output(data: dict[str, object], usage: tuple[int, int, int]) -> str | None:
    choices = data.get("choices")
    if type(choices) is not list or len(choices) != 1:
        return None
    choice = choices[0]
    if (
        type(choice) is not dict
        or set(choice) - {"index", "finish_reason", "message", "logprobs"}
        or type(choice.get("index")) is not int
        or choice.get("index") != 0
        or choice.get("finish_reason") != "stop"
    ):
        return None
    message = choice.get("message")
    if (
        type(message) is not dict
        or set(message)
        - {"role", "content", "reasoning_content", "tool_calls", "server_tool_calls"}
        or message.get("role") != "assistant"
        or message.get("reasoning_content") not in (None, "")
        or message.get("tool_calls") not in (None, [])
        or message.get("server_tool_calls") not in (None, [])
    ):
        return None
    # Provider-reported thinking also disqualifies a supposed nonthinking
    # answer, even if the message hides its reasoning text.
    usage_raw = data.get("usage")
    if type(usage_raw) is dict:
        details = usage_raw.get("completion_tokens_details")
        if details is not None and (
            type(details) is not dict
            or (
                "reasoning_tokens" in details
                and (
                    type(details["reasoning_tokens"]) is not int or details["reasoning_tokens"] != 0
                )
            )
        ):
            return None
    content = message.get("content")
    if type(content) is not str or not content.strip() or usage[1] == 0:
        return None
    try:
        if len(content.encode("utf-8", errors="strict")) > MAX_TEXT_OUTPUT_BYTES:
            return None
    except UnicodeError:
        return None
    return content


def _read_qualified_usage(
    raw: RawOfficialReply, route: OfficialDeepSeekRoute
) -> tuple[dict[str, object], tuple[int, int, int]]:
    try:
        data = loads_strict(raw.body.decode("utf-8", errors="strict"))
        if (
            type(data) is not dict
            or data.get("object") != "chat.completion"
            or data.get("model") != DEEPSEEK_MODEL
            or "error" in data
        ):
            raise ValueError
        usage = data.get("usage")
        if type(usage) is not dict:
            raise ValueError
        counts = checked_official_usage(
            (usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens")),
            route.max_output_tokens,
        )
        return data, counts
    except (ValueError, UnicodeError, RecursionError, TypeError):
        raise ValueError("Official response unknown") from None


def _not_cancelled() -> bool:
    return False


class OfficialDeepSeekOneShot:
    """One already-reserved request, explicit injected sender and key handle.

    The first invocation consumes this process-local instance even when the
    result is unknown. The durable Run ledger owns cross-instance uniqueness.
    Neither an unknown result nor a refused dispatch authorizes another call.
    """

    def __init__(
        self,
        route: OfficialDeepSeekRoute,
        *,
        api_key_provider: Callable[[], str | None],
        transport: OfficialDeepSeekHTTPTransport,
        cancelled: Callable[[], bool] = _not_cancelled,
    ) -> None:
        if type(route) is not OfficialDeepSeekRoute:
            raise ValueError("Unqualified ordinary text route")
        self._route = route
        self._api_key_provider = api_key_provider
        self._transport = transport
        self._cancelled = cancelled
        self._lock = threading.Lock()
        self._consumed = False

    def _live(self, deadline_monotonic: float, deadline_at: str) -> bool:
        try:
            return self._cancelled() is False and _remaining(deadline_monotonic, deadline_at) > 0
        except Exception:
            return False

    async def send(
        self,
        prepared: PreparedOfficialText,
        *,
        expected_request_digest: str,
        expected_route_digest: str,
        deadline_monotonic: float,
        deadline_at: str,
    ) -> OfficialTextOutcome:
        try:
            digest: str | None = checked_provider_digest(expected_request_digest)
        except ValueError:
            digest = None
        with self._lock:
            if self._consumed:
                return OfficialTextUnknown(digest, "attempt_already_consumed")
            self._consumed = True
        try:
            _require_exact_wire(
                self._route, prepared, expected_request_digest, expected_route_digest
            )
        except ValueError:
            return OfficialTextRefused(digest, "invalid_wire", "pre_call_refused")
        if not self._live(deadline_monotonic, deadline_at):
            return OfficialTextRefused(digest, "dispatch_closed", "pre_call_refused")
        try:
            api_key = self._api_key_provider()
        except Exception:
            return OfficialTextRefused(digest, "credential_unavailable", "pre_call_refused")
        if not _valid_key(api_key) or api_key is None:
            return OfficialTextRefused(digest, "credential_unavailable", "pre_call_refused")
        # A bounded credential handle can take time or be revoked while the
        # request waits. Recheck both absolute clocks and STOP before handing
        # the exact bytes and ephemeral key to the sole HTTP invocation.
        if not self._live(deadline_monotonic, deadline_at):
            return OfficialTextRefused(digest, "dispatch_closed", "pre_call_refused")
        remaining = _remaining(deadline_monotonic, deadline_at)
        if remaining <= 0:
            return OfficialTextRefused(digest, "dispatch_closed", "pre_call_refused")
        try:
            async with asyncio.timeout(remaining):
                reply = await self._transport(
                    prepared.body,
                    api_key=api_key,
                    deadline_monotonic=deadline_monotonic,
                    deadline_at=deadline_at,
                    cancelled=self._cancelled,
                )
        except (Exception, asyncio.CancelledError):
            return OfficialTextUnknown(digest, "transport_unknown")
        finally:
            # No raw credential is installed on the sender or in the outcome.
            del api_key
        if (
            type(reply) is not RawOfficialReply
            or type(reply.status_code) is not int
            or not 100 <= reply.status_code <= 599
            or type(reply.body) is not bytes
            or len(reply.body) > MAX_REPLY_BYTES
        ):
            return OfficialTextUnknown(digest, "response_unknown")
        response_digest = _digest(reply.body)
        if reply.status_code in (425, 429):
            return OfficialTextRefused(
                digest,
                "provider_admission_refused",
                "admission_refused",
                reply.status_code,
                response_digest,
            )
        if reply.status_code != 200:
            return OfficialTextUnknown(digest, "response_unknown")
        try:
            data, usage = _read_qualified_usage(reply, self._route)
        except ValueError:
            return OfficialTextUnknown(digest, "response_unknown")
        # A fully observed response still reports its usage if its text is
        # unqualified or the independent publication deadline/STOP closed.
        # No content claim is emitted in either case.
        text = _qualified_output(data, usage)
        if not self._live(deadline_monotonic, deadline_at):
            text = None
        assert digest is not None
        return OfficialTextObserved(
            digest,
            response_digest,
            usage,
            text,
            _digest(text.encode("utf-8")) if text is not None else None,
        )


async def send_official_deepseek_http_once(
    body: bytes,
    *,
    api_key: str,
    deadline_monotonic: float,
    deadline_at: str,
    cancelled: Callable[[], bool],
) -> RawOfficialReply:
    """Explicit, direct production transport. No runtime caller here.

    Unlike the generic Brain retry path, this opens one fresh verified TLS
    connection, performs one POST with exact bytes and no redirect/proxy,
    and reads a bounded identity-encoded response under the same deadline.
    It is intentionally not a default of OfficialDeepSeekOneShot.
    """
    _require_narrow_http_body(body)
    if BRAIN_DEEPSEEK_ENDPOINT != DEEPSEEK_ENDPOINT:
        raise ValueError("Official endpoint mismatch")
    if not _valid_key(api_key):
        raise ValueError("Official credential unavailable")
    remaining = _remaining(deadline_monotonic, deadline_at)
    if remaining <= 0 or cancelled() is not False:
        raise TimeoutError("Official request closed")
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
                    if _remaining(deadline_monotonic, deadline_at) <= 0 or cancelled() is not False:
                        raise TimeoutError("Official request closed")
                    async with session.post(
                        DEEPSEEK_ENDPOINT,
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
                            or (
                                response.status == 200
                                and response.content_type != "application/json"
                            )
                        ):
                            raise ValueError("Official response unqualified")
                        raw = bytearray()
                        async for chunk in response.content.iter_chunked(8 * 1024):
                            if (
                                len(raw) + len(chunk) > MAX_REPLY_BYTES
                                or _remaining(deadline_monotonic, deadline_at) <= 0
                                or cancelled() is not False
                            ):
                                raise ValueError("Official response unavailable")
                            raw.extend(chunk)
                        if (
                            _remaining(deadline_monotonic, deadline_at) <= 0
                            or cancelled() is not False
                        ):
                            raise TimeoutError("Official request closed")
                        return RawOfficialReply(response.status, bytes(raw))
        finally:
            await resolver.close()
