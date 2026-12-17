from __future__ import annotations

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
