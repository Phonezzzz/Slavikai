from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Protocol

import requests

from llm.stream_model import Done, Error


class ClosableResource(Protocol):
    def close(self) -> object: ...


class GenerationCancelled(RuntimeError):
    """Внутренний сигнал отмены блокирующего вызова провайдера."""


_EventResources = weakref.WeakKeyDictionary[asyncio.Event, list[ClosableResource]]
_resources: _EventResources = weakref.WeakKeyDictionary()
_resources_lock = threading.RLock()


def cancellation_requested(token: asyncio.Event | None) -> bool:
    return token is not None and token.is_set()


@contextmanager
def bind_cancellation_resource(
    token: asyncio.Event | None,
    resource: ClosableResource,
) -> Iterator[ClosableResource]:
    """Связывает закрываемый provider-resource с токеном на время запроса."""
    if token is not None:
        with _resources_lock:
            _resources.setdefault(token, []).append(resource)
    try:
        yield resource
    finally:
        if token is not None:
            with _resources_lock:
                resources = _resources.get(token)
                if resources is not None:
                    _resources[token] = [item for item in resources if item is not resource]
                    if not _resources[token]:
                        del _resources[token]
        close = getattr(resource, "close", None)
        if callable(close):
            close()


def cancel_generation(token: asyncio.Event) -> list[str]:
    """Устанавливает токен и немедленно закрывает активные provider-resources."""
    token.set()
    with _resources_lock:
        resources = list(_resources.get(token, ()))
    errors: list[str] = []
    for resource in resources:
        try:
            close = getattr(resource, "close", None)
            if callable(close):
                close()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(resource).__name__}: {exc}")
    return errors


def outcome_unknown(exc: BaseException) -> bool:
    """Случившийся unknown нельзя маскировать отменой (K-13).

    Duck-typing вместо импорта llm.retry: retry импортирует этот модуль.
    Покрывает ProviderRequestError.outcome_unknown, сырой HTTPError
    стриминговых путей с 408/5xx и transport-ошибки фазы unknown_sent
    тем же правилом, что классификация retry: read/generic timeout,
    chunked, обрыв/reset и неклассифицируемый ConnectionError — unknown;
    DNS/connect/connect-timeout и TLS/сертификат до HTTP — not_sent.
    """
    if getattr(exc, "outcome_unknown", False) is True:
        return True
    if getattr(exc, "dispatch_state", None) == "unknown_sent":
        return True
    if getattr(exc, "dispatch_state", None) == "not_sent":
        return False
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if status_code == 408 or (isinstance(status_code, int) and 500 <= status_code <= 599):
        return True
    if isinstance(exc, requests.ConnectTimeout):
        return False
    if isinstance(exc, requests.Timeout):
        return True
    if isinstance(exc, requests.exceptions.ChunkedEncodingError):
        return True
    if isinstance(exc, requests.ConnectionError):
        causes = _cause_names(exc)
        if causes & {
            "ReadTimeoutError",
            "ProtocolError",
            "ResponseError",
            "DecodeError",
            "HeaderParsingError",
        }:
            return True
        if isinstance(exc, requests.exceptions.SSLError) or causes & {
            "SSLError",
            "CertificateError",
        }:
            return False
        if causes & {"NewConnectionError", "NameResolutionError", "ConnectTimeoutError"}:
            return False
        return True
    return False


def _cause_names(exc: BaseException) -> set[str]:
    names: set[str] = set()
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        names.add(type(current).__name__)
        reason = getattr(current, "reason", None)
        if isinstance(reason, BaseException):
            names.add(type(reason).__name__)
        current = current.__cause__ or current.__context__
    return names


def iter_cancellable[T](
    items: Iterable[T],
    *,
    cancellation_token: asyncio.Event | None,
) -> Iterator[T | Done]:
    """Останавливает синхронный поток и нормализует close-error в Done(cancelled)."""
    iterator = iter(items)
    try:
        while True:
            if cancellation_requested(cancellation_token):
                yield Done(finish_reason="cancelled")
                return
            try:
                item = next(iterator)
            except StopIteration:
                return
            except Exception as exc:  # noqa: BLE001
                if outcome_unknown(exc):
                    raise
                if cancellation_requested(cancellation_token):
                    yield Done(finish_reason="cancelled")
                    return
                raise exc
            # Полученный item отдаётся до проверки отмены: terminal
            # Error/Done — известное доказательство исхода, delta —
            # started-факт; отмена сработает на следующей итерации.
            yield item
            if isinstance(item, (Done, Error)):
                return
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()
