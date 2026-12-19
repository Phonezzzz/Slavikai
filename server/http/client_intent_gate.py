"""Closed declared-client-intent contract for machine routes (E08).

Slice 31 closed the precondition nobody evaluates.  The mirror
residual is the declared processing intent nobody evaluates:
``Prefer``, ``Expect`` and the request ``Cache-Control`` were read
nowhere in ``server/`` (``Cache-Control`` is only ever emitted as
``no-store``), and no route ever emitted ``Preference-Applied``.
A client that declared ``Prefer: return=minimal``, ``wait=N``,
``handling=strict`` or ``respond-async`` therefore got synchronous
full execution and the full representation while believing the
server had applied its preference; an ``Expect`` other than
``100-continue`` was refused by the aiohttp transport before auth
with a bare ``text/plain`` 417 that echoed the declared value back;
and ``Cache-Control: only-if-cached`` silently got a fresh
origin response although this API keeps no cache and RFC 9111
requires 504.

The contract is therefore closed by registry, and closed by
default: no matched machine route evaluates a preference, so any
declared one is refused with a typed 400
``unsupported_preference`` before the handler runs, hence before
any side effect.  An ``Expect`` that is not exactly one
``100-continue`` is a typed 417 ``expectation_failed``, and
``only-if-cached`` is a typed 504 ``only_if_cached_unsatisfied``.
Refusing ``Prefer`` outright is stricter than RFC 7240's advisory
model, deliberately, the same stance as the conditional slice: a
declared intent this API does not evaluate is an explicit refusal,
never a silent divergence between what the client asked and what
ran.

Honestly outside the refusal: ``Expect: 100-continue`` itself (the
aiohttp transport answers it when the handler reads the body), the
other request ``Cache-Control`` directives (``no-cache``,
``no-store``, ``max-age`` and friends are already satisfied --
machine responses are fresh and ``no-store``, and browser fetch
cache modes must keep working), and the headers browsers send on
their own (``Accept-Language``, ``Priority``).  Document and
static-asset surfaces are outside the class, and unmatched paths
keep the router's 404/405.

Auth, the effects-disabled gate, the unknown-query gate, the
unexpected-body gate, the Accept gate and the conditional gate
run before this gate (middleware order in ``create_app``), so an
unauthenticated caller gets the same 401 as before and learns
nothing about the contract, and the 503/400/406 classifications
are preserved exactly.  The refusal never echoes any part of the
client-supplied header.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web, web_urldispatcher

from server.http.common.responses import error_response
from server.http.router_errors import classification_path
from server.metrics import increment_metric

UNSUPPORTED_PREFERENCE_CODE = "unsupported_preference"
EXPECTATION_FAILED_CODE = "expectation_failed"
ONLY_IF_CACHED_CODE = "only_if_cached_unsatisfied"

_MACHINE_PREFIXES = ("/ui/api/", "/v1/", "/slavik/")
_MACHINE_PATHS = frozenset({"/ui/api", "/v1", "/slavik", "/healthz"})


def _is_machine_path(path: str) -> bool:
    classified = classification_path(path)
    return classified in _MACHINE_PATHS or classified.startswith(_MACHINE_PREFIXES)


def _is_single_100_continue(values: list[str]) -> bool:
    return len(values) == 1 and values[0].strip().lower() == "100-continue"


async def _machine_expect_handler(request: web.Request) -> None:
    """Defer the Expect judgement to the gate, after auth.

    aiohttp's default expect handler answers an ``Expect`` other
    than ``100-continue`` before every middleware -- hence before
    auth -- with a bare ``text/plain`` 417 that echoes the declared
    value.  On machine routes this handler replaces it: exactly
    one ``100-continue`` is answered as the transport would, and
    anything else is left for ``client_intent_middleware`` to
    refuse typed, counted, and after the auth/effects/query/body/
    Accept/conditional precedence.
    """
    if _is_single_100_continue(request.headers.getall("Expect", [])):
        if request.version.major == 1 and request.version.minor == 1:
            await request.writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            request.writer.output_size = 0


class _DeferredExpectMatchInfoError(web_urldispatcher.MatchInfoError):
    """Router refusal whose Expect judgement is deferred likewise.

    An unmatched machine path or a wrong method keeps the router's
    typed 404/405; the transport's pre-auth 417 must not pre-empt
    it, so the expect handler is the deferring one above (the gate
    itself passes unmatched paths through to that refusal).
    """

    @property
    def expect_handler(self):  # type: ignore[no-untyped-def]
        return _machine_expect_handler


class ClientIntentUrlDispatcher(web.UrlDispatcher):
    """UrlDispatcher that keeps Expect judgement behind the gates.

    Machine routes are registered with the deferring expect
    handler, and a router refusal on a machine path is re-wrapped
    so its expect handling defers too.  ``add_get`` is overridden
    alongside ``add_route`` because aiohttp's ``add_get`` registers
    its GET/HEAD routes on the resource directly; every other
    ``add_*`` shortcut funnels through ``add_route``.  Document
    and static paths keep the transport's own 417, outside this
    class.
    """

    def add_route(self, method, path, handler, *, name=None, expect_handler=None):  # type: ignore[no-untyped-def]
        if expect_handler is None and _is_machine_path(path):
            expect_handler = _machine_expect_handler
        return super().add_route(method, path, handler, name=name, expect_handler=expect_handler)

    def add_get(self, path, handler, *, name=None, allow_head=True, **kwargs):  # type: ignore[no-untyped-def]
        if "expect_handler" not in kwargs and _is_machine_path(path):
            kwargs["expect_handler"] = _machine_expect_handler
        return super().add_get(path, handler, name=name, allow_head=allow_head, **kwargs)

    async def resolve(self, request: web.Request):  # type: ignore[no-untyped-def]
        match_info = await super().resolve(request)
        if (
            isinstance(match_info, web_urldispatcher.MatchInfoError)
            and _is_machine_path(request.path)
            and "Expect" in request.headers
        ):
            return _DeferredExpectMatchInfoError(match_info.http_exception)
        return match_info


def _surface(path: str) -> str:
    if path == "/healthz":
        return "health"
    if path.startswith("/ui/api/"):
        return "ui_api"
    return "automation"


def _refusal(canonical: str, *, status: int, code: str, message: str, reason: str) -> web.Response:
    increment_metric("client_intent_denials_total", surface=_surface(canonical), reason=reason)
    return error_response(
        status=status,
        message=message,
        error_type="invalid_request_error",
        code=code,
    )


def _directive_names(value: str) -> list[str]:
    """Directive names of one Cache-Control field value.

    The list is split on commas outside quoted-string values
    (RFC 9110 list rule): a comma inside ``extension="a,b"`` is
    value text, not a separator, and a quoted-pair escape does
    not end the string.  An unterminated quote swallows the rest
    of the value into that directive, so nothing after it can be
    mistaken for a directive of its own.
    """
    names: list[str] = []
    start = 0
    in_quotes = False
    index = 0
    while index < len(value):
        char = value[index]
        if in_quotes and char == "\\":
            index += 2
            continue
        if char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            names.append(value[start:index].split("=", 1)[0].strip().lower())
            start = index + 1
        index += 1
    names.append(value[start:].split("=", 1)[0].strip().lower())
    return names


def _only_if_cached(values: list[str]) -> bool:
    """True when any Cache-Control directive is only-if-cached.

    Duplicate header lines are one directive list (RFC 9110 field
    combination); directive names are case-insensitive tokens and
    a value after ``=`` does not change the declared name.
    """
    return any(name == "only-if-cached" for value in values for name in _directive_names(value))


@web.middleware
async def client_intent_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Refuse a declared client intent nobody evaluates.

    Classification uses the matched route's canonical path, never
    the raw request path, the same rule as the query, body, Accept
    and conditional gates.  Unmatched paths and wrong methods have
    no resource and keep the router's 404/405; document and static
    routes are outside the class.  Exactly one ``Expect:
    100-continue`` passes through untouched: the transport answers
    it when the handler reads the body.
    """
    route = request.match_info.route
    resource = route.resource if route is not None else None
    if resource is None:
        return await handler(request)
    canonical = resource.canonical
    if canonical != "/healthz" and not canonical.startswith(_MACHINE_PREFIXES):
        return await handler(request)
    if "Prefer" in request.headers:
        return _refusal(
            canonical,
            status=400,
            code=UNSUPPORTED_PREFERENCE_CODE,
            message="This endpoint does not evaluate the declared preference.",
            reason="unsupported_preference",
        )
    expectations = request.headers.getall("Expect", [])
    if expectations and not _is_single_100_continue(expectations):
        return _refusal(
            canonical,
            status=417,
            code=EXPECTATION_FAILED_CODE,
            message="This endpoint does not support the declared expectation.",
            reason="unsupported_expectation",
        )
    if _only_if_cached(request.headers.getall("Cache-Control", [])):
        return _refusal(
            canonical,
            status=504,
            code=ONLY_IF_CACHED_CODE,
            message="This endpoint keeps no cache to answer from.",
            reason="only_if_cached",
        )
    return await handler(request)
