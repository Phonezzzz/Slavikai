from __future__ import annotations

import hashlib
import re
from email.utils import parsedate_to_datetime
from urllib.parse import quote

from aiohttp import web

from shared.models import JSONValue


def json_response(payload: dict[str, JSONValue], *, status: int = 200) -> web.Response:
    return web.json_response(payload, status=status)


def error_response(
    *,
    status: int,
    message: str,
    error_type: str,
    code: str,
    trace_id: str | None = None,
    details: dict[str, JSONValue] | None = None,
) -> web.Response:
    error_payload: dict[str, JSONValue] = {
        "message": message,
        "type": error_type,
        "code": code,
        "trace_id": trace_id,
        "details": details or {},
    }
    return json_response({"error": error_payload}, status=status)


_DISPOSITIONS = frozenset({"attachment", "inline"})
# RFC 5987 attr-char: the only characters left unescaped in filename*.
_ATTR_CHAR_SAFE = "!#$&+-.^_`|~"
# Filesystems cap one name component at 255 bytes; stay well under it
# so the decoded name is saveable as-is, extension included.
_MAX_FILENAME_BYTES = 200
# BIDI controls (embeddings, overrides, isolates, marks) spoof the
# displayed extension -- "evil\u202egnp.exe" renders as a document --
# so they are neutralised like other header-breaking characters.
_BIDI_CONTROLS = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


def _clean_download_filename(filename: str | None) -> str:
    """One saveable name component: no separators, controls or quotes.

    Callers pass an already-sanitised basename (session/artifact
    downloads) or a tool-returned basename (TTS readback); this is the
    last boundary before the header, so it neutralises the characters
    that could break the header or the saved path in either form --
    including the RFC 5987 form, whose decoded value the UI uses as
    the download name verbatim.
    """
    if not isinstance(filename, str):
        return "download"
    basename = filename.strip().replace("\\", "/").rsplit("/", 1)[-1].strip()
    cleaned = "".join(
        "_" if ch in '";' or ord(ch) < 0x20 or ord(ch) == 0x7F or ch in _BIDI_CONTROLS else ch
        for ch in basename
    ).rstrip(". ")
    if not cleaned:
        return "download"
    if cleaned.startswith("."):
        # Extension-only / dotfile names (".pdf", ".hidden") save as
        # hidden files; give them a visible stem, keeping the rest.
        rest = cleaned.lstrip(". ")
        cleaned = f"download.{rest}" if rest else "download"
    if len(cleaned.encode("utf-8")) <= _MAX_FILENAME_BYTES:
        return cleaned
    stem, dot, ext = cleaned.rpartition(".")
    suffix = f".{ext}" if dot and 0 < len(ext) <= 12 else ""
    budget = _MAX_FILENAME_BYTES - len(suffix.encode("utf-8"))
    truncated = (stem if suffix else cleaned).encode("utf-8")[:budget]
    result = truncated.decode("utf-8", errors="ignore").rstrip(". ") + suffix
    if not result:
        return "download"
    # Truncation must not resurrect a dotfile either.
    return f"download{result}" if result.startswith(".") else result


def content_disposition(disposition: str, filename: str | None) -> str:
    """Build a ``Content-Disposition`` value (RFC 6266) for a download.

    Plain-ASCII names keep the legacy ``filename="..."`` form byte for
    byte. A non-ASCII name (Cyrillic file names are the common case)
    additionally carries ``filename*=UTF-8''...`` percent-encoding --
    the form the UI already prefers -- because header bytes are read
    as latin-1 by browsers/fetch and a raw UTF-8 name saves as
    mojibake; ``filename=`` then holds an ASCII fallback with the
    extension preserved for clients without RFC 5987 support.
    """
    if disposition not in _DISPOSITIONS:
        raise ValueError(f"unknown content disposition: {disposition!r}")
    cleaned = _clean_download_filename(filename)
    fallback = "".join(ch if 0x20 <= ord(ch) < 0x7F else "_" for ch in cleaned)
    value = f'{disposition}; filename="{fallback}"'
    if fallback != cleaned:
        value += f"; filename*=UTF-8''{quote(cleaned, safe=_ATTR_CHAR_SAFE)}"
    return value


INVALID_RANGE_CODE = "invalid_range"
INVALID_IF_RANGE_CODE = "invalid_if_range"
RANGE_NOT_SATISFIABLE_CODE = "range_not_satisfiable"

# A range bound with more digits than this is larger than any body
# this server holds; it is judged by that fact alone, never by
# converting an unbounded digit string (which Python refuses past
# its int-conversion limit) into a number.
_MAX_RANGE_DIGITS = 18


class _InvalidRange(ValueError):
    """The Range header does not declare one honourable byte range."""


class _UnsatisfiableRange(ValueError):
    """The declared range selects no byte of this representation."""


def _range_bound(raw: str) -> int | None:
    """One decimal bound, ``None`` when the side is open.

    Anything that is not a plain non-negative decimal integer is
    refused rather than reinterpreted; a bound too large to matter
    saturates instead of raising.
    """
    if not raw:
        return None
    if not raw.isascii() or not raw.isdigit():
        raise _InvalidRange("bad range bound")
    # Leading zeros carry no magnitude: strip them before the
    # length judgement, or a small bound padded past the digit cap
    # would saturate into a different range than declared.
    significant = raw.lstrip("0")
    if len(significant) > _MAX_RANGE_DIGITS:
        return 1_000_000_000_000_000_000
    return int(significant) if significant else 0


def _parse_byte_range(value: str, length: int) -> tuple[int, int]:
    """The (first, last) byte positions ``value`` selects.

    Exactly one ``bytes`` range is honoured -- closed, open-ended
    or suffix.  A multi-range declaration, an unknown unit and
    anything malformed raise :class:`_InvalidRange`: answering a
    silent full body to a client that declared ranges would let a
    resuming download splice the whole representation onto its
    partial file.  A well-formed range that selects nothing
    raises :class:`_UnsatisfiableRange`.
    """
    unit, equals, spec = value.strip(" \t").partition("=")
    if not equals or unit.lower() != "bytes":
        raise _InvalidRange("unknown range unit")
    if "," in spec:
        raise _InvalidRange("multi-range is not honoured")
    first_raw, dash, last_raw = spec.partition("-")
    if not dash or "-" in last_raw:
        raise _InvalidRange("bad byte range")
    first = _range_bound(first_raw)
    last = _range_bound(last_raw)
    if first is None:
        if last is None:
            raise _InvalidRange("empty byte range")
        # Suffix range: the last ``last`` bytes.
        if last == 0:
            raise _InvalidRange("zero suffix range")
        if length == 0:
            raise _UnsatisfiableRange
        return (max(0, length - last), length - 1)
    if last is not None and last < first:
        raise _InvalidRange("range end before start")
    if first >= length:
        raise _UnsatisfiableRange
    return (first, length - 1 if last is None else min(last, length - 1))


# The three HTTP-date spellings a recipient must parse (RFC 9110
# section 5.6.7): IMF-fixdate, RFC 850 and asctime.  Full-match
# only -- a date followed by anything else is not a validator.
_DAY_NAME = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_DAY_NAME_L = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_TIME_OF_DAY = r"[0-9]{2}:[0-9]{2}:[0-9]{2}"
_HTTP_DATE = re.compile(
    rf"(?:{_DAY_NAME}, [0-9]{{2}} {_MONTH} [0-9]{{4}} {_TIME_OF_DAY} GMT"
    rf"|{_DAY_NAME_L}, [0-9]{{2}}-{_MONTH}-[0-9]{{2}} {_TIME_OF_DAY} GMT"
    rf"|{_DAY_NAME} {_MONTH} (?:[0-9]{{2}}| [0-9]) {_TIME_OF_DAY} [0-9]{{4}})"
)


class _InvalidIfRange(ValueError):
    """The If-Range header declares no honourable validator."""


def _download_etag(body: bytes) -> str:
    """Strong validator of the exact bytes being served.

    Domain-separated SHA-256 of the materialised body: the same
    bytes always carry the same validator (the download-all zip is
    byte-deterministic, so its validator is stable across
    generations), and any change to the file, artifact or archive
    set changes it.  The routes serving it are principal-scoped
    and the caller receives the bytes themselves, so the digest
    discloses nothing the response does not.
    """
    digest = hashlib.sha256(b"slavikai-download-etag\x00" + body).hexdigest()
    return f'"{digest}"'


def _if_range_matches(value: str, etag: str) -> bool:
    """Whether an ``If-Range`` validator names the current bytes.

    Exactly one validator is honourable (RFC 9110 section 13.1.5):
    a strong entity-tag matches only byte-for-byte, a weak
    entity-tag never matches a range condition, and an HTTP-date
    never matches because no download emits ``Last-Modified`` for
    it to name -- both answer the full representation, which is
    the safe resume outcome.  Anything else (an unquoted token,
    ``*``, a list, a malformed date) declares a condition nobody
    can evaluate and raises, the same closed stance as a malformed
    ``Range``.
    """
    declared = value.strip(" \t")
    weak = declared.startswith("W/")
    opaque = declared[2:] if weak else declared
    if len(opaque) >= 2 and opaque[0] == '"' and opaque[-1] == '"':
        inner = opaque[1:-1]
        # etagc: printable ASCII except the quote itself.
        if all(0x21 <= ord(char) <= 0x7E and char != '"' for char in inner):
            return not weak and declared == etag
        raise _InvalidIfRange("bad entity-tag")
    if weak:
        raise _InvalidIfRange("bad weak entity-tag")
    if _HTTP_DATE.fullmatch(declared) is None:
        raise _InvalidIfRange("not an entity-tag or HTTP-date")
    try:
        # The grammar above bounds every field, so this only judges
        # calendar validity (day 99, 30 February) -- a malformed
        # validator, not a server error.  parsedate_to_datetime
        # alone would be a prefix parser: it accepts a valid date
        # followed by junk, including a second date a proxy folded
        # into the same header.
        parsedate_to_datetime(declared)
    except (TypeError, ValueError, OverflowError):
        raise _InvalidIfRange("not an entity-tag or HTTP-date") from None
    return False


def download_response(
    request: web.Request,
    *,
    body: bytes,
    content_type: str,
    filename: str | None,
) -> web.Response:
    """One download representation, range-honouring as a class.

    Every attachment download (session file, artifact, artifacts
    download-all) is built here, so the three routes cannot drift:
    a full answer advertises ``Accept-Ranges: bytes``, one
    satisfiable declared range answers 206 with exactly those
    bytes, an unsatisfiable one a typed 416 and a malformed or
    multi-range declaration a typed 400 -- the declared value is
    never echoed.  A duplicated ``Range`` header is ambiguous even
    when both occurrences agree, the same rule as the singleton
    headers.  The body is already fully materialised by the
    handler (bounded reads, generated zip), so honouring a range
    is a slice, not a second read path.

    Every answer that carries the representation (200, 206, 416)
    also carries its strong ``ETag`` -- a digest of the exact
    bytes -- and ``If-Range`` is evaluated against it: a resume
    conditioned on the validator it started from is honoured only
    while the bytes are unchanged; a stale, weak or date validator
    answers the full current representation instead of splicing
    two versions together (RFC 9110 section 13.1.5).  A malformed
    or duplicated ``If-Range`` is a typed 400
    ``invalid_if_range``, judged even without a ``Range`` -- a
    declared condition this API cannot evaluate is refused, never
    silently dropped.  The conditional gate admits ``If-Range``
    only on these download routes; everywhere else it stays the
    typed refusal it was.
    """
    etag = _download_etag(body)
    if_range_values = request.headers.getall("If-Range", [])
    if_range_matches: bool | None = None
    if len(if_range_values) > 1:
        return error_response(
            status=400,
            message="The If-Range header is malformed.",
            error_type="invalid_request_error",
            code=INVALID_IF_RANGE_CODE,
        )
    if if_range_values:
        try:
            if_range_matches = _if_range_matches(if_range_values[0], etag)
        except _InvalidIfRange:
            return error_response(
                status=400,
                message="The If-Range header is malformed.",
                error_type="invalid_request_error",
                code=INVALID_IF_RANGE_CODE,
            )
    values = request.headers.getall("Range", [])
    if not values or if_range_matches is False:
        # No range declared, or the declared validator does not
        # name the current bytes: the full representation answers
        # and the range declaration is ignored whole, as RFC 9110
        # requires for a non-matching If-Range.
        response = web.Response(body=body, content_type=content_type)
        response.headers["Accept-Ranges"] = "bytes"
        response.headers["ETag"] = etag
        response.headers["Content-Disposition"] = content_disposition("attachment", filename)
        return response
    if len(values) > 1:
        return error_response(
            status=400,
            message="The Range header is malformed.",
            error_type="invalid_request_error",
            code=INVALID_RANGE_CODE,
        )
    try:
        first, last = _parse_byte_range(values[0], len(body))
    except _InvalidRange:
        return error_response(
            status=400,
            message="The Range header is malformed.",
            error_type="invalid_request_error",
            code=INVALID_RANGE_CODE,
        )
    except _UnsatisfiableRange:
        response = error_response(
            status=416,
            message="The Range header selects no byte of this download.",
            error_type="invalid_request_error",
            code=RANGE_NOT_SATISFIABLE_CODE,
        )
        response.headers["Content-Range"] = f"bytes */{len(body)}"
        response.headers["Accept-Ranges"] = "bytes"
        response.headers["ETag"] = etag
        return response
    response = web.Response(body=body[first : last + 1], status=206, content_type=content_type)
    response.headers["Content-Range"] = f"bytes {first}-{last}/{len(body)}"
    response.headers["Accept-Ranges"] = "bytes"
    response.headers["ETag"] = etag
    response.headers["Content-Disposition"] = content_disposition("attachment", filename)
    return response
