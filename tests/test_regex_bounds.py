"""Bounded regex surfaces: log sanitizer and filename markers.

Regression class: a backtracking pattern over a long token without
the terminator it seeks is quadratic -- the email pattern in the
log sanitizer (16k chars = 243 ms in the formatter, 100k did not
finish in 30 s) and the filename-marker pattern on chat input
(16k chars = 217 ms, on the event loop). The huge-token cases
below hang on the pre-fix code; on the fixed code they are
milliseconds, so no wall-clock assertion is needed.
"""

from __future__ import annotations

import json
import logging

from server.http.common.ui_artifacts import (
    _extract_named_file_markers,
    _request_likely_canvas,
)
from server.observability import (
    MAX_LOG_LOGGER_CHARS,
    MAX_LOG_MESSAGE_CHARS,
    StructuredLogFormatter,
    sanitize_message,
)

HUGE_TOKEN = "x" * 100_000


def test_sanitize_huge_token_is_dropped_whole() -> None:
    assert sanitize_message(HUGE_TOKEN) == "[truncated]"


def test_sanitize_long_message_truncates_at_word_boundary() -> None:
    message = " ".join(["word"] * 2000)
    result = sanitize_message(message)
    assert len(result) <= MAX_LOG_MESSAGE_CHARS
    assert result.endswith(" [truncated]")
    assert "word word" in result


def test_sanitize_at_cap_is_unchanged() -> None:
    message = "a " * (MAX_LOG_MESSAGE_CHARS // 2)
    assert len(message) == MAX_LOG_MESSAGE_CHARS
    assert sanitize_message(message) == message


def test_sanitize_email_still_redacted_including_long_local_part() -> None:
    assert "owner@example.com" not in sanitize_message("login owner@example.com failed")
    long_local = "a" * 100 + "@example.com"
    result = sanitize_message(f"login {long_local} failed")
    assert "a" * 50 not in result
    assert "@example.com" not in result


def test_formatter_bounds_message_and_logger() -> None:
    record = logging.LogRecord(
        name="L" * 5000,
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg=HUGE_TOKEN,
        args=(),
        exc_info=None,
    )
    payload = json.loads(StructuredLogFormatter().format(record))
    assert payload["message"] == "[truncated]"
    assert len(payload["logger"]) == MAX_LOG_LOGGER_CHARS


def test_filename_markers_normal_cases() -> None:
    assert _extract_named_file_markers("create app.py please") == ["app.py"]
    assert _extract_named_file_markers("create app.py.") == ["app.py"]
    assert _extract_named_file_markers("edit `src/main.ts` now") == ["src/main.ts"]
    assert _extract_named_file_markers("see https://example.com/app.py") == []
    assert _extract_named_file_markers("app.py.backup") == []
    assert _extract_named_file_markers("no files here") == []


def test_filename_markers_huge_token() -> None:
    assert _extract_named_file_markers(HUGE_TOKEN) == []
    assert _extract_named_file_markers(HUGE_TOKEN + ".py") == []
    assert _extract_named_file_markers(HUGE_TOKEN + " app.py") == ["app.py"]


def test_request_likely_canvas_huge_input() -> None:
    assert _request_likely_canvas(HUGE_TOKEN) is False
    assert _request_likely_canvas(HUGE_TOKEN + " create app.py") is True


def test_filename_markers_escaped_newline_boundary() -> None:
    # Literal backslash-n between the name and a code fence: the
    # old regex stopped its extension match at the backslash.
    assert _extract_named_file_markers("app.py\\n```python") == ["app.py"]
    # A probable whole token stays whole, as with the old regex.
    assert _extract_named_file_markers("app.py\\nmore.py") == ["app.py\\nmore.py"]
    # A Windows path separator is not an escape boundary.
    assert _extract_named_file_markers(r"src\app.py") == [r"src\app.py"]
    # The \\n inside \\new.py is a path separator, not an escape.
    assert _extract_named_file_markers("src\\new.py\\n```python") == ["src\\new.py"]
