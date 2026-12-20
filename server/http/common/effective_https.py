"""One judgement of whether a request arrived over effective HTTPS.

The deployment terminates TLS at the reverse proxy (Cloudflare
Access in front, plain HTTP to this process), so ``request.secure``
alone is false for every real browser request.  The proxy states
the client-facing scheme in ``X-Forwarded-Proto``; it is a list
header (one entry per hop, client-facing hop first), so the first
element is the scheme the browser actually used and later elements
describe hops behind it.  That first-element judgement used to live
only in the auth handler, deciding the ``Secure`` flag of the UI
auth cookie; HSTS emission needs exactly the same answer, so both
consumers share this one predicate instead of drifting copies.

Trust boundary, stated honestly: the header is believed as
presented, the same trust the secure-cookie flag already placed in
it -- the process is reachable only through the proxy in the
target deployment, and a client that can reach it directly can
already speak plain HTTP to it.  A spoofed ``https`` claim on a
plain-HTTP connection still cannot pin a browser: user agents
ignore the HSTS header received over insecure
transport, and a ``Secure`` cookie set over plain HTTP is simply
not sent back over plain HTTP.
"""

from __future__ import annotations

from collections.abc import Mapping

from aiohttp import web


def request_is_effectively_https(request: web.Request) -> bool:
    """True when the browser-facing scheme of ``request`` is HTTPS.

    Either this process terminated TLS itself (``request.secure``)
    or the first ``X-Forwarded-Proto`` list element says the
    client-facing hop did.  Case and surrounding whitespace in
    that element are tolerated; anything else (``http``, garbage,
    an empty first element, no header) is not HTTPS.
    """
    return headers_are_effectively_https(request.secure, request.headers)


def headers_are_effectively_https(secure: bool, headers: Mapping[str, str]) -> bool:
    """The same judgement from the raw facts, without a Request.

    Parser-error answers are built before routing from a
    ``BaseRequest``; the HSTS decision for them must be this one
    predicate, not a second copy of the forwarded-proto rule.
    """
    forwarded_proto = headers.get("X-Forwarded-Proto", "").split(",", 1)[0].strip()
    return secure or forwarded_proto.lower() == "https"
