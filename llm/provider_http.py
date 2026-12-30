from __future__ import annotations

import asyncio
import codecs
import ipaddress
import ssl
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Generator
from contextlib import asynccontextmanager
from time import monotonic
from urllib.parse import urlsplit

import aiohttp
import requests
from requests.utils import DEFAULT_CA_BUNDLE_PATH, select_proxy

from llm.cancellation import GenerationCancelled, bind_cancellation_resource, cancellation_requested
from llm.retry import ProviderRequestError, RetryPolicy
from llm.run_budget_guard import ModelBudgetRefused
from llm.stream_model import MAX_STREAM_LINE_CHARS, StreamLineTooLong
from llm.strict_json import MAX_PROVIDER_RESPONSE_BYTES, ResponseBodyTooLarge
from shared.models import JSONValue


def is_loopback_url(url: str) -> bool:
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def proxies_for_provider_url(url: str) -> dict[str, str] | None:
    # Пустые значения блокируют scheme proxy и ALL_PROXY fallback requests.
    if is_loopback_url(url):
        return {"http": "", "https": "", "all": ""}
    return None


class _ProviderOperation:
    """Один request scope: task cancellation и прерываемое ожидание retry."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.stopped = threading.Event()
        self.task: asyncio.Task[object] | None = None

    def close(self) -> None:
        self.stopped.set()
        try:
            self.loop.call_soon_threadsafe(self._cancel_task)
        except RuntimeError:
            # Cancel может получить ресурс непосредственно перед закрытием loop.
            if not self.loop.is_closed():
                raise

    def _cancel_task(self) -> None:
        if self.task is not None and not self.task.cancelling():
            self.task.cancel()

    def run[T](self, coroutine: Coroutine[object, object, T]) -> T:
        task = self.loop.create_task(coroutine)
        self.task = task
        if self.stopped.is_set():
            task.cancel()
        try:
            return self.loop.run_until_complete(task)
        except asyncio.CancelledError as exc:
            raise GenerationCancelled("Provider request cancelled") from exc

    def sleep(self, delay: float) -> None:
        self.stopped.wait(delay)


@asynccontextmanager
async def _open_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, JSONValue],
    timeout: int,
    *,
    streaming: bool = False,
    direct: bool = False,
    include_error_body: bool = False,
) -> AsyncIterator[aiohttp.ClientResponse]:
    # Dedicated resolver принадлежит попытке; blocking getaddrinfo/executor нет.
    resolver = aiohttp.AsyncResolver(timeout=timeout)
    try:
        async with aiohttp.TCPConnector(resolver=resolver) as connector:
            # Сохраняем разрешённую remote proxy policy requests, но не наследуем
            # env повторно в aiohttp и не разрешаем loopback proxy fallback.
            proxy = None
            verify = None
            if not direct:
                with requests.Session() as settings_session:
                    settings = settings_session.merge_environment_settings(
                        url, proxies_for_provider_url(url) or {}, False, True, None
                    )
                proxy = select_proxy(url, settings["proxies"]) or None
                verify = settings["verify"]
            ssl_context = ssl.create_default_context(
                cafile=verify if isinstance(verify, str) else DEFAULT_CA_BUNDLE_PATH
            )
            async with aiohttp.ClientSession(
                connector=connector,
                trust_env=False,
                timeout=aiohttp.ClientTimeout(
                    total=None if streaming else timeout,
                    connect=timeout,
                    sock_connect=timeout,
                    sock_read=timeout,
                ),
            ) as session:
                async with session.post(
                    url,
                    json=payload,
                    headers=headers,
                    allow_redirects=False,
                    proxy=proxy,
                    ssl=ssl_context,
                ) as upstream:
                    response = _response_metadata(upstream, url)
                    # SIWC reports typed admission errors from a bounded body, without retry.
                    if include_error_body and response.status_code >= 400:
                        response._content = await _error_body_despite_cancel(upstream)
                    response.raise_for_status()
                    if 300 <= response.status_code < 400:
                        raise requests.HTTPError("Provider redirect rejected", response=response)
                    yield upstream
    except aiohttp.ConnectionTimeoutError as exc:
        # Connect-фаза: HTTP-запрос провайдеру не ушёл, повтор допустим.
        raise requests.ConnectTimeout("Provider connect timed out") from exc
    except TimeoutError as exc:
        # Read/total timeout: запрос мог быть обработан — unknown, без повтора.
        raise requests.ReadTimeout("Provider request timed out") from exc
    except aiohttp.ClientConnectorCertificateError as exc:
        raise requests.exceptions.SSLError("Provider certificate verification failed") from exc
    except aiohttp.ClientSSLError as exc:
        # TLS handshake до HTTP: запрос не отправлен, повтор с тем же
        # TLS бессмысленен (retry классифицирует SSLError как not_sent
        # без повтора), а не generic connector retry.
        raise requests.exceptions.SSLError("Provider TLS handshake failed") from exc
    except aiohttp.ClientConnectorError as exc:
        # DNS/connect/TLS до отправки HTTP-запроса.
        error = requests.ConnectionError("Provider transport failed")
        error.dispatch_state = "not_sent"  # type: ignore[attr-defined]
        raise error from exc
    except aiohttp.InvalidUrlClientError as exc:
        raise requests.exceptions.InvalidURL("Provider URL is invalid") from exc
    except aiohttp.ClientError as exc:
        # Disconnect/reset/payload и прочее после возможной отправки:
        # исход неизвестен, автоматический повтор запрещён (K-13).
        error = requests.ConnectionError("Provider transport failed")
        error.dispatch_state = "unknown_sent"  # type: ignore[attr-defined]
        raise error from exc
    finally:
        await resolver.close()


async def _error_body_despite_cancel(response: aiohttp.ClientResponse) -> bytes:
    """Error-body при уже известном статусе: отмена не прячет 408/5xx.

    Статус получен до чтения тела; CancelledError во время bounded read
    не должен заменять известный HTTPError на GenerationCancelled.
    """
    task = asyncio.ensure_future(_bounded_error_body(response))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        return await task


async def _bounded_error_body(response: aiohttp.ClientResponse) -> bytes:
    limit = 8192
    try:
        async with asyncio.timeout(2):
            await response.content.readexactly(limit + 1)
    except asyncio.IncompleteReadError as exc:
        return exc.partial
    except (aiohttp.ClientError, TimeoutError):
        pass
    return b""


def _response_metadata(upstream: aiohttp.ClientResponse, url: str) -> requests.Response:
    response = requests.Response()
    # No raw stream behind this synthetic response: an explicit empty
    # body until the caller assigns the bounded error/success body,
    # so a redirect/error read cannot crash inside requests.
    response._content = b""
    response._content_consumed = True  # type: ignore[attr-defined]
    response.status_code = upstream.status
    response.headers.update(upstream.headers)
    response.url = url
    return response


async def _post(
    url: str, headers: dict[str, str], payload: dict[str, JSONValue], timeout: int
) -> requests.Response:
    async with _open_post(url, headers, payload, timeout) as upstream:
        response = _response_metadata(upstream, url)
        # Bounded materialization: upstream.read() would accumulate a
        # huge/endless sync body whole before any parse boundary.
        # readexactly(limit + 1) succeeding proves oversize; the
        # incomplete-read partial is the complete body within bound.
        try:
            await upstream.content.readexactly(MAX_PROVIDER_RESPONSE_BYTES + 1)
        except asyncio.IncompleteReadError as exc:
            response._content = exc.partial
            return response
        raise ResponseBodyTooLarge("provider response body too large")


async def _stream_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, JSONValue],
    timeout: int,
    *,
    direct: bool,
    include_error_body: bool,
) -> AsyncGenerator[str, None]:
    async with _open_post(
        url,
        headers,
        payload,
        timeout,
        streaming=True,
        direct=direct,
        include_error_body=include_error_body,
    ) as upstream:
        decoder = codecs.getincrementaldecoder("utf-8")()
        pending = ""
        # Framing не зависит от aiohttp readline limit: большой tool delta
        # может занимать одну SSE строку. Сам протокол разбирает stream_model.
        async for chunk in upstream.content.iter_any():
            incoming = pending + decoder.decode(chunk)
            # A CR at the chunk boundary may be the first byte of CRLF.
            suffix = "\r" if incoming.endswith("\r") else ""
            if suffix:
                incoming = incoming[:-1]
            lines = incoming.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            pending = lines.pop() + suffix
            for line in lines:
                if len(line) > MAX_STREAM_LINE_CHARS:
                    raise StreamLineTooLong
                yield line + "\n"
            # Незавершённая строка не накапливается без предела:
            # адаптер видит только завершённые строки, поэтому
            # граница события сама по себе память не ограничивает.
            # Отложенный CR на границе чанка — не содержимое строки.
            if len(pending) - len(suffix) > MAX_STREAM_LINE_CHARS:
                raise StreamLineTooLong
        pending += decoder.decode(b"", final=True)
        if len(pending.removesuffix("\r")) > MAX_STREAM_LINE_CHARS:
            raise StreamLineTooLong
        if pending:
            yield pending


async def _next_line(stream: AsyncIterator[str], token: asyncio.Event | None) -> str:
    if cancellation_requested(token):
        raise GenerationCancelled("Provider request cancelled")
    return await anext(stream)


def post_stream_lines(
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, JSONValue],
    timeout: int,
    cancellation_token: asyncio.Event | None,
    direct: bool = False,
    include_error_body: bool = False,
) -> Generator[str, None, None]:
    # Один запрос без replay/retry после начала SSE; тот же generation worker.
    with asyncio.Runner() as runner:
        operation = _ProviderOperation(runner.get_loop())
        with bind_cancellation_resource(cancellation_token, operation):
            stream = _stream_post(
                url, headers, payload, timeout, direct=direct, include_error_body=include_error_body
            )
            try:
                while True:
                    try:
                        line = operation.run(_next_line(stream, cancellation_token))
                    except StopAsyncIteration:
                        return
                    yield line
            finally:
                runner.run(stream.aclose())


async def _post_until_deadline(
    url: str,
    headers: dict[str, str],
    payload: dict[str, JSONValue],
    timeout: int,
    attempt_deadline: float | None,
) -> requests.Response:
    if attempt_deadline is None:
        return await _post(url, headers, payload, timeout)
    remaining = attempt_deadline - monotonic()
    if remaining <= 0:
        # Coroutine entered only after deadline; no transport dispatched.
        raise requests.ConnectTimeout("Run deadline elapsed before transport")
    try:
        # In addition to aiohttp's rounded timeout, bound the whole coroutine
        # by the remaining original wall deadline. Cancellation after dispatch
        # leaves an unknown outcome, not a safe automatic retry.
        async with asyncio.timeout(remaining):
            return await _post(url, headers, payload, timeout)
    except TimeoutError as exc:
        raise requests.ReadTimeout("Run deadline elapsed during transport") from exc


def post_plain_completion(
    *,
    url: str,
    headers_provider: Callable[[], dict[str, str]],
    payload: dict[str, JSONValue],
    provider: str,
    timeout: int,
    cancellation_token: asyncio.Event,
    max_attempts: int = 3,
    before_attempt: Callable[[], int | None] | None = None,
    attempt_failed: Callable[[requests.RequestException], None] | None = None,
    attempt_deadline: float | None = None,
) -> requests.Response:
    # Вызов выполняется в существующем generation worker, новый worker не нужен.
    with asyncio.Runner() as runner:
        operation = _ProviderOperation(runner.get_loop())
        with bind_cancellation_resource(cancellation_token, operation):

            def attempt() -> requests.Response:
                if cancellation_requested(cancellation_token):
                    raise GenerationCancelled("Provider request cancelled")
                # Headers built per attempt so a bounded credential
                # handle re-gates delegation before every retry.
                headers = headers_provider()
                attempt_timeout = timeout
                if before_attempt is not None:
                    # Optional shorter/qualified bound from the trusted
                    # admission callback; defaults and retry semantics stay.
                    override = before_attempt()
                    if override is not None:
                        if type(override) is not int or override <= 0:
                            raise ValueError("provider attempt timeout must be a positive int")
                        attempt_timeout = override
                try:
                    return operation.run(
                        _post_until_deadline(
                            url, headers, payload, attempt_timeout, attempt_deadline
                        )
                    )
                except requests.RequestException as exc:
                    if attempt_failed is not None:
                        attempt_failed(exc)
                    raise

            try:
                return RetryPolicy(max_attempts=max_attempts).run(
                    attempt,
                    provider=provider,
                    sleep=operation.sleep,
                    stop_requested=cancellation_token.is_set,
                )
            except Exception as exc:
                if isinstance(exc, ModelBudgetRefused):
                    raise
                if isinstance(exc, ProviderRequestError) and exc.outcome_unknown:
                    # Случившийся unknown не маскируется отменой: вызывающий
                    # обязан видеть, что генерация могла выполниться.
                    raise
                if cancellation_requested(cancellation_token):
                    raise GenerationCancelled("Provider request cancelled") from exc
                raise
