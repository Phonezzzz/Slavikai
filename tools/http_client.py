from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

import requests

from shared.models import JSONValue
from shared.sanitize import redact_url_secrets, redact_urls_in_text

logger = logging.getLogger("SlavikAI.HTTPClient")


def _redact_url(url: str) -> str:
    # Same safe representation as model-visible browser URLs: query
    # values, fragment and userinfo never reach logs or error results,
    # whatever the parameter is called.
    return redact_url_secrets(url)


def _redact_text(text: str) -> str:
    return redact_urls_in_text(text)


@dataclass
class HttpConfig:
    timeout: int = 15
    max_bytes: int = 500_000
    max_json_bytes: int = 1_000_000


@dataclass(frozen=True)
class HttpResult:
    ok: bool
    data: JSONValue | None
    status_code: int | None
    error: str | None = None
    headers: dict[str, str] | None = None
    meta: dict[str, JSONValue] | None = None
    # Raw body exactly as read (bounded by HttpConfig), kept on HTTP
    # errors and JSON decode failures too: callers that diagnose the
    # upstream (speech HTML login page vs JSON) need the body, status
    # and content-type together, not a bare parse/HTTP error string.
    raw_body: bytes | str | None = None


class HttpClient:
    def __init__(self, config: HttpConfig | None = None) -> None:
        self.config = config or HttpConfig()

    def get_text(self, url: str, **kwargs: Any) -> HttpResult:
        return self._request("GET", url, expect_json=False, as_bytes=False, **kwargs)

    def post_json(self, url: str, **kwargs: Any) -> HttpResult:
        return self._request("POST", url, expect_json=True, as_bytes=False, **kwargs)

    def post_bytes(self, url: str, **kwargs: Any) -> HttpResult:
        return self._request("POST", url, expect_json=False, as_bytes=True, **kwargs)

    def _request(
        self, method: str, url: str, expect_json: bool, as_bytes: bool, **kwargs: Any
    ) -> HttpResult:
        timeout = kwargs.pop("timeout", self.config.timeout)
        try:
            response = requests.request(
                method=method,
                url=url,
                timeout=timeout,
                stream=True,
                **kwargs,
            )
            status = response.status_code
        except requests.Timeout:
            logger.error("HTTP %s timeout for %s", method, _redact_url(url))
            return HttpResult(ok=False, data=None, status_code=None, error="timeout")
        except requests.RequestException as exc:
            redacted_url = _redact_url(url)
            redacted_error = _redact_text(str(exc))
            logger.error("HTTP %s error for %s: %s", method, redacted_url, redacted_error)
            # A transport failure may still carry the response that
            # was received (redirect loop, chunked decode): keep its
            # status/headers instead of reporting status=None, which
            # callers read as "retryable, unknown".
            failed_response = getattr(exc, "response", None)
            failed_status = getattr(failed_response, "status_code", None)
            failed_headers = getattr(failed_response, "headers", None)
            return HttpResult(
                ok=False,
                data=None,
                status_code=failed_status if isinstance(failed_status, int) else None,
                error=redacted_error,
                headers=dict(failed_headers) if failed_headers else None,
            )
        except Exception as exc:  # noqa: BLE001
            redacted_url = _redact_url(url)
            redacted_error = _redact_text(str(exc))
            logger.error(
                "HTTP %s unexpected error for %s: %s",
                method,
                redacted_url,
                redacted_error,
            )
            return HttpResult(ok=False, data=None, status_code=None, error=redacted_error)

        # No raise_for_status(): it discarded the body and (via the
        # RequestException handler) the status itself, so an HTML
        # login page on 401/403 reached callers as a bare error
        # string with status_code=None. Read the bounded body first,
        # then report the HTTP failure with body/status/headers.
        try:
            body_raw, truncated = self._read_limited(response, as_bytes=as_bytes)
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - closing must not mask the outcome
                    pass
        meta: dict[str, JSONValue] = {"truncated": truncated, "status_code": status}
        if status >= 400:
            logger.error("HTTP %s status %s for %s", method, status, _redact_url(url))
            return HttpResult(
                ok=False,
                data=None,
                status_code=status,
                error=f"http_error: status={status}",
                headers=dict(response.headers),
                meta=meta,
                raw_body=body_raw,
            )

        if expect_json:
            if as_bytes and isinstance(body_raw, bytes):
                body_str = body_raw.decode("utf-8", errors="ignore")
            else:
                body_str = cast(str, body_raw)
            if truncated:
                logger.error(
                    "HTTP %s JSON body truncated for %s (payload too large)",
                    method,
                    _redact_url(url),
                )
                return HttpResult(
                    ok=False,
                    data=None,
                    status_code=status,
                    error="payload_too_large",
                    headers=dict(response.headers),
                    meta=meta,
                )
            if len(body_str.encode("utf-8")) > self.config.max_json_bytes:
                logger.error(
                    "HTTP %s JSON exceeds max_json_bytes for %s",
                    method,
                    _redact_url(url),
                )
                return HttpResult(
                    ok=False,
                    data=None,
                    status_code=status,
                    error="payload_too_large",
                    headers=dict(response.headers),
                    meta=meta,
                )
            try:
                import json

                parsed = json.loads(body_str)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "HTTP %s JSON decode error for %s: %s",
                    method,
                    _redact_url(url),
                    _redact_text(str(exc)),
                )
                return HttpResult(
                    ok=False,
                    data=None,
                    status_code=status,
                    error=f"json_decode_error: {exc}",
                    headers=dict(response.headers),
                    meta=meta,
                    raw_body=body_str,
                )
            return HttpResult(
                ok=True,
                data=parsed,
                status_code=status,
                headers=dict(response.headers),
                meta=meta,
                raw_body=body_str,
            )

        return HttpResult(
            ok=True,
            data=cast(JSONValue | None, body_raw),
            status_code=status,
            headers=dict(response.headers),
            meta=meta,
            raw_body=body_raw,
        )

    def _read_limited(
        self, response: requests.Response, as_bytes: bool
    ) -> tuple[str, bool] | tuple[bytes, bool]:
        total = 0
        truncated = False
        if as_bytes:
            collected_bytes: list[bytes] = []
            for chunk in response.iter_content(chunk_size=4096, decode_unicode=False):
                if chunk is None:
                    continue
                total += len(chunk)
                if total > self.config.max_bytes:
                    collected_bytes.append(b"\n...[response truncated]")
                    truncated = True
                    break
                collected_bytes.append(chunk)
            return b"".join(collected_bytes), truncated

        collected_str: list[str] = []
        for chunk in response.iter_content(chunk_size=4096, decode_unicode=True):
            if chunk is None:
                continue
            encoded = str(chunk).encode("utf-8")
            total += len(encoded)
            if total > self.config.max_bytes:
                collected_str.append("\n...[response truncated]")
                truncated = True
                break
            collected_str.append(str(chunk))
        return "".join(collected_str), truncated
