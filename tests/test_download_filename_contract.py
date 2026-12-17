"""E08 residual: download filenames are RFC 6266 encoded as a class.

The UI already prefers ``filename*=UTF-8''...`` when naming a download
(``extractFilenameFromDisposition``), but the server never emitted it:
``_sanitize_download_filename`` keeps Unicode alphanumerics, so a
Cyrillic name went into ``Content-Disposition`` raw and browsers /
``fetch`` read the header bytes as latin-1 -- the saved file name was
mojibake. The TTS readback interpolated the tool-returned basename
into the header with no sanitisation at all, so a quote or CRLF in
that name broke (or injected into) the header.

Contract: every ``Content-Disposition`` value in ``server/`` is built
by the single ``content_disposition`` helper -- ASCII fallback in
``filename=``, RFC 5987 ``filename*=UTF-8''`` percent-encoding when
the name is not plain ASCII, and quote/backslash/control/path
separators neutralised in both forms so the decoded name is safe to
save. The guard is syntactic and covers future call sites too.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

from server.http.common.responses import content_disposition
from server.http.common.ui_artifacts import _sanitize_download_filename

SERVER_ROOT = Path(__file__).resolve().parents[1] / "server"
HELPER_MODULE = SERVER_ROOT / "http" / "common" / "responses.py"

# Header parameter names are case-insensitive and whitespace around
# "=" is legal (``FileName =``, ``filename *=``), so the guard must
# match those spellings too, not only the canonical lowercase form.
_RAW_FILENAME_PARAM = re.compile(r"filename\*?\s*=", re.IGNORECASE)


def _decoded_utf8_name(header: str) -> str:
    marker = "filename*=UTF-8''"
    assert marker in header, header
    return unquote(header.split(marker, 1)[1].strip())


def test_ascii_name_is_byte_identical_to_legacy_form() -> None:
    assert content_disposition("attachment", "clock.py") == 'attachment; filename="clock.py"'
    assert content_disposition("inline", "tts-1.mp3") == 'inline; filename="tts-1.mp3"'


def test_cyrillic_name_gets_rfc5987_encoding_and_ascii_fallback() -> None:
    header = content_disposition("attachment", "отчёт.pdf")
    header.encode("ascii")  # header bytes must be ASCII on the wire
    assert _decoded_utf8_name(header) == "отчёт.pdf"
    fallback = header.split('filename="', 1)[1].split('"', 1)[0]
    assert fallback.endswith(".pdf")
    assert "отчёт" not in fallback


def test_sanitized_cyrillic_session_file_name_round_trips() -> None:
    # The exact pipeline of the session-file download handler.
    safe_name = _sanitize_download_filename("папка/отчёт за май.pdf")
    header = content_disposition("attachment", safe_name)
    header.encode("ascii")
    assert _decoded_utf8_name(header) == safe_name


@pytest.mark.parametrize(
    "hostile",
    [
        'evil".mp3',
        "evil\r\nInjected: 1.mp3",
        "evil\n.mp3",
        "evil\\.mp3",
        "../evil.mp3",
        "a/b.mp3",
        "evil\x00\x7f.mp3",
        "evil\u202egnp.exe",
        "evil\u2066pdf\u2069.exe",
        "\u200eevil.mp3",
    ],
)
def test_hostile_name_cannot_break_or_inject_header(hostile: str) -> None:
    header = content_disposition("inline", hostile)
    header.encode("ascii")
    assert "\r" not in header and "\n" not in header
    # Exactly the two structural quotes of filename="..." (plus none
    # smuggled from the name itself).
    assert header.count('"') == 2
    if "filename*=" in header:
        decoded = _decoded_utf8_name(header)
        assert not any(ch in decoded for ch in '"\\/\r\n\x00\x7f')
        assert not any(
            ch in decoded
            for ch in "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
        )


def test_bidi_controls_cannot_spoof_extension() -> None:
    # RLO would render "evil\u202egnp.exe" as a document name; the
    # control is neutralised in both the fallback and RFC 5987 form.
    assert (
        content_disposition("attachment", "evil\u202egnp.exe")
        == 'attachment; filename="evil_gnp.exe"'
    )
    header = content_disposition("attachment", "отчёт\u2066.pdf")
    assert _decoded_utf8_name(header) == "отчёт_.pdf"


def test_empty_or_separator_only_name_falls_back() -> None:
    assert content_disposition("attachment", "") == 'attachment; filename="download"'
    assert content_disposition("attachment", "///") == 'attachment; filename="download"'
    assert content_disposition("attachment", None) == 'attachment; filename="download"'


def test_overlong_name_is_bounded_and_keeps_extension() -> None:
    header = content_disposition("attachment", "я" * 300 + ".pdf")
    header.encode("ascii")
    decoded = _decoded_utf8_name(header)
    assert decoded.endswith(".pdf")
    assert len(decoded.encode("utf-8")) <= 200
    fallback = header.split('filename="', 1)[1].split('"', 1)[0]
    assert fallback.endswith(".pdf")
    assert len(fallback) <= 200


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (".pdf", "download.pdf"),
        (".hidden", "download.hidden"),
        ("..pdf", "download.pdf"),
        (" .pdf", "download.pdf"),
        ("a/ .pdf", "download.pdf"),
        ("a/  ..hidden", "download.hidden"),
        (". .pdf", "download.pdf"),
    ],
)
def test_extension_only_name_is_not_a_dotfile(name: str, expected: str) -> None:
    assert content_disposition("attachment", name) == f'attachment; filename="{expected}"'


def test_non_ascii_dotfile_name_gets_visible_stem() -> None:
    header = content_disposition("attachment", "..отчёт.pdf")
    assert _decoded_utf8_name(header) == "download.отчёт.pdf"


def test_unknown_disposition_is_refused() -> None:
    with pytest.raises(ValueError, match="disposition"):
        content_disposition("form-data", "clock.py")


def test_no_raw_content_disposition_outside_helper() -> None:
    offenders: list[str] = []
    for path in sorted(SERVER_ROOT.rglob("*.py")):
        if path == HELPER_MODULE:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Constructing the value (filename=...) outside the
                # helper is the defect; naming the header is not.
                if _RAW_FILENAME_PARAM.search(node.value):
                    offenders.append(f"{path.relative_to(SERVER_ROOT)}:{node.lineno}")
    assert offenders == [], (
        "Content-Disposition values must be built by "
        f"server.http.common.responses.content_disposition, found raw: {offenders}"
    )


@pytest.mark.parametrize(
    "raw",
    [
        'attachment; filename="x.pdf"',
        'attachment; FileName="x.pdf"',
        'attachment; filename = "x.pdf"',
        "attachment; FILENAME*=UTF-8''x.pdf",
        "attachment; filename* = UTF-8''x.pdf",
    ],
)
def test_guard_pattern_catches_case_and_whitespace_variants(raw: str) -> None:
    assert _RAW_FILENAME_PARAM.search(raw)


@pytest.mark.parametrize(
    "benign",
    ["Content-Disposition", "the filename is derived from the session", "filename"],
)
def test_guard_pattern_ignores_mere_mentions(benign: str) -> None:
    assert not _RAW_FILENAME_PARAM.search(benign)
