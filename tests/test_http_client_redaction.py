from __future__ import annotations

from tools.http_client import _redact_text, _redact_url


def test_redact_url_strips_sensitive_query_param() -> None:
    url = "https://serpapi.com/search.json?engine=google&q=hello&api_key=SECRETKEY"
    redacted = _redact_url(url)
    assert "SECRETKEY" not in redacted
    # Safe representation: every query value is dropped, not only the
    # recognized secret names (q=hello goes too).
    assert redacted == "https://serpapi.com/search.json?[redacted]"


def test_redact_url_drops_unknown_query_fragment_and_userinfo() -> None:
    redacted = _redact_url("https://user:pw@example.test/cb?xyzzy=magic-1#frag-secret")
    assert redacted == "https://example.test/cb?[redacted]#[redacted]"
    text = _redact_text("GET https://example.test/cb?xyzzy=magic-2 failed")
    assert "magic-2" not in text


def test_redact_text_strips_sensitive_urls() -> None:
    text = "500 Server Error for url: https://serpapi.com/search.json?q=hello&api_key=SECRETKEY"
    redacted = _redact_text(text)
    assert "SECRETKEY" not in redacted


def test_redact_url_strips_passwd_query_param() -> None:
    redacted = _redact_url("https://example.test/login?passwd=hunter2&next=/home")
    assert "hunter2" not in redacted


def test_redact_url_masks_path_segment_secret() -> None:
    # E02 residual: the token sits in the path, not the query; the
    # http_client log/error representation is the same safe URL.
    redacted = _redact_url("https://example.test/reset/path-secret-1")
    assert redacted == "https://example.test/reset/[redacted]"
    text = _redact_text("GET https://example.test/auth/magic/path-secret-2 failed")
    assert "path-secret" not in text
    assert text == "GET https://example.test/auth/magic/[redacted] failed"
