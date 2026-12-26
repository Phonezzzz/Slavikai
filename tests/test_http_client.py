from __future__ import annotations

from tools.http_client import HttpClient, HttpConfig


class DummyResponse:
    def __init__(self, text: str, status_code: int = 200) -> None:
        self._text = text
        self.status_code = status_code
        self.headers = {}

    def iter_content(self, chunk_size=4096, decode_unicode=True):  # noqa: ANN001
        yield self._text

    def raise_for_status(self) -> None:
        return None


def test_http_client_json_limit(monkeypatch) -> None:
    payload = "{" + '"k":"v"' * 600_000 + "}"
    response = DummyResponse(payload)

    def fake_request(method, url, timeout, stream, **kwargs):  # noqa: ANN001
        return response

    monkeypatch.setattr("tools.http_client.requests.request", fake_request)
    client = HttpClient(HttpConfig(max_json_bytes=1024))
    result = client.post_json("https://example.com")
    assert not result.ok
    assert result.error == "payload_too_large"


def test_http_client_json_ok(monkeypatch) -> None:
    response = DummyResponse('{"ok": true}')

    def fake_request(method, url, timeout, stream, **kwargs):  # noqa: ANN001
        return response

    monkeypatch.setattr("tools.http_client.requests.request", fake_request)
    client = HttpClient()
    result = client.post_json("https://example.com")
    assert result.ok
    assert isinstance(result.data, dict)


class HtmlErrorResponse:
    def __init__(self, status_code: int = 401) -> None:
        self.status_code = status_code
        self.headers = {"Content-Type": "text/html; charset=utf-8"}

    def iter_content(self, chunk_size=4096, decode_unicode=True):  # noqa: ANN001
        yield "<!DOCTYPE html><html><body>Sign in</body></html>"

    def raise_for_status(self) -> None:
        raise AssertionError("client must read the body instead of discarding it")


def test_http_client_preserves_status_headers_and_body_on_http_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "tools.http_client.requests.request",
        lambda **kwargs: HtmlErrorResponse(401),
    )
    result = HttpClient().post_json("https://example.com/v1/audio/transcriptions")
    assert not result.ok
    assert result.status_code == 401
    assert result.headers == {"Content-Type": "text/html; charset=utf-8"}
    assert result.raw_body is not None
    assert "DOCTYPE html" in str(result.raw_body)


def test_http_client_preserves_body_on_json_decode_error(monkeypatch) -> None:
    response = DummyResponse("<!DOCTYPE html><html>login</html>", status_code=200)
    response.headers = {"Content-Type": "text/html"}
    monkeypatch.setattr("tools.http_client.requests.request", lambda **kwargs: response)
    result = HttpClient().post_json("https://example.com/v1/audio/transcriptions")
    assert not result.ok
    assert result.status_code == 200
    assert result.raw_body is not None
    assert "DOCTYPE html" in str(result.raw_body)
