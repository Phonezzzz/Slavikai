"""Повторы provider-запросов без повтора неизвестного исхода (K-13).

Автоматический повтор допустим только когда запрос доказуемо не был
обработан провайдером:

- ``not_sent`` — DNS/connect до отправки HTTP-запроса (TLS/сертификат
  тоже ``not_sent``, но без повтора: тот же сертификат даст тот же отказ);
- ``responded`` с admission-отказом 425/429 — провайдер явно не принял
  запрос к обработке.

Redirect не следует ни один вызывающий: 3xx — явный отказ ``responded``
без повтора, иначе connect-ошибка на redirect-hop выглядела бы как
``not_sent`` при уже дошедшем до origin POST.

Read timeout, обрыв после отправки, неклассифицируемая транспортная
ошибка (``unknown_sent``), а также 408/5xx означают, что генерация могла
выполниться и оплатиться: повтор запрещён, исход помечается
``outcome_unknown``, usage не синтезируется. Отмена до первой попытки —
ноль dispatch; отмена в backoff — нет следующей попытки; отмена не
маскирует уже случившийся unknown.
"""

from __future__ import annotations

import logging
import math
import random
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import requests

from llm.cancellation import GenerationCancelled
from llm.chatgpt_plan import ChatGPTPlanError
from llm.strict_json import response_json_strict

ProviderErrorKind = Literal["network", "timeout", "model"]
DispatchState = Literal["not_sent", "responded", "unknown_sent"]

logger = logging.getLogger("SlavikAI.LLMRetry")


class ProviderRequestError(RuntimeError):
    def __init__(
        self,
        *,
        provider: str,
        kind: ProviderErrorKind,
        status_code: int | None,
        retryable: bool,
        attempts: int,
        dispatch_state: DispatchState = "unknown_sent",
        retry_after_seconds: float | None = None,
        provider_error_code: str | None = None,
    ) -> None:
        self.provider = provider
        self.kind = kind
        self.status_code = status_code
        self.retryable = retryable
        self.attempts = attempts
        self.dispatch_state = dispatch_state
        # Доказательства от провайдера для типизированного контракта UI
        # (llm.route_contract): Retry-After как дал провайдер и машинный
        # код ошибки из тела отказа. Отсутствие — честный None.
        self.retry_after_seconds = retry_after_seconds
        self.provider_error_code = provider_error_code
        super().__init__(self.user_message)

    @property
    def code(self) -> str:
        return {
            "network": "provider_network_error",
            "timeout": "provider_timeout",
            "model": "provider_model_error",
        }[self.kind]

    @property
    def outcome_unknown(self) -> bool:
        """Провайдер мог обработать запрос; повтор может продублировать генерацию."""
        if self.dispatch_state == "unknown_sent":
            return True
        return self.status_code == 408 or (
            self.status_code is not None and 500 <= self.status_code <= 599
        )

    @property
    def user_message(self) -> str:
        if self.outcome_unknown:
            return (
                f"Результат запроса к провайдеру {self.provider} неизвестен: "
                "запрос мог быть обработан, автоматический повтор не выполнен."
            )
        if self.kind == "timeout":
            return f"Таймаут при обращении к провайдеру {self.provider}. Повторите запрос."
        if self.kind == "network":
            return f"Сетевая ошибка при обращении к провайдеру {self.provider}. Повторите запрос."
        if self.status_code is not None:
            return f"Провайдер {self.provider} отклонил запрос (HTTP {self.status_code})."
        return f"Провайдер {self.provider} вернул ошибку модели."


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 8.0
    jitter_ratio: float = 0.2

    def run[T](
        self,
        operation: Callable[[], T],
        *,
        provider: str,
        sleep: Callable[[float], None] = time.sleep,
        random_value: Callable[[], float] = random.random,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        stop_requested: Callable[[], bool] | None = None,
        final_failure_hook: Callable[[requests.RequestException], None] | None = None,
    ) -> T:
        attempts = max(1, self.max_attempts)
        for attempt in range(1, attempts + 1):
            if stop_requested is not None and stop_requested():
                logger.info(
                    "provider_request_cancelled_before_dispatch",
                    extra={"provider": provider, "attempt": attempt},
                )
                raise GenerationCancelled("Provider request cancelled before dispatch")
            logger.info(
                "provider_request_attempt",
                extra={"provider": provider, "attempt": attempt, "max_attempts": attempts},
            )
            try:
                return operation()
            except requests.RequestException as exc:
                failure = _classify_request_error(exc)
                if failure.retryable and stop_requested is not None and stop_requested():
                    # Предыдущая попытка доказуемо не обработана; отмена
                    # просто запрещает следующую. Unknown сюда не попадает:
                    # он не маскируется отменой и уходит ниже как факт.
                    logger.info(
                        "provider_request_retry_cancelled",
                        extra={"provider": provider, "attempt": attempt},
                    )
                    raise GenerationCancelled("Provider request cancelled before retry") from exc
                if not failure.retryable or attempt >= attempts:
                    if final_failure_hook is not None:
                        # Только финальный отказ: ретраящийся admission
                        # отказ тело не читает (Slice 127), код ошибки
                        # провайдера нужен типизации финальной ошибки.
                        final_failure_hook(exc)
                    logger.error(
                        "provider_request_failed",
                        extra={
                            "provider": provider,
                            "attempt": attempt,
                            "max_attempts": attempts,
                            "kind": failure.kind,
                            "status_code": failure.status_code,
                            "retryable": failure.retryable,
                            "dispatch_state": failure.dispatch_state,
                        },
                    )
                    raise ProviderRequestError(
                        provider=provider,
                        kind=failure.kind,
                        status_code=failure.status_code,
                        retryable=failure.retryable,
                        attempts=attempt,
                        dispatch_state=failure.dispatch_state,
                        retry_after_seconds=_retry_after_seconds(exc, now=now),
                        provider_error_code=getattr(exc, "provider_error_code", None),
                    ) from exc
                retry_after = _retry_after_seconds(exc, now=now)
                delay = (
                    retry_after
                    if retry_after is not None
                    else self._backoff_seconds(attempt, random_value=random_value)
                )
                delay = min(max(0.0, delay), max(0.0, self.max_delay_seconds))
                logger.warning(
                    "provider_request_retry",
                    extra={
                        "provider": provider,
                        "attempt": attempt,
                        "next_attempt": attempt + 1,
                        "kind": failure.kind,
                        "status_code": failure.status_code,
                        "delay_seconds": delay,
                    },
                )
                sleep(delay)
                if stop_requested is not None and stop_requested():
                    logger.info(
                        "provider_request_retry_cancelled",
                        extra={"provider": provider, "attempt": attempt},
                    )
                    raise GenerationCancelled("Provider request cancelled before retry") from exc
        raise AssertionError("retry loop must return or raise")

    def _backoff_seconds(
        self,
        attempt: int,
        *,
        random_value: Callable[[], float],
    ) -> float:
        base: float = min(
            max(0.0, self.max_delay_seconds),
            max(0.0, self.base_delay_seconds) * (2.0 ** max(0, attempt - 1)),
        )
        ratio = max(0.0, self.jitter_ratio)
        jitter: float = base * ratio * ((2 * min(max(random_value(), 0.0), 1.0)) - 1)
        return max(0.0, base + jitter)


@dataclass(frozen=True, slots=True)
class _RequestFailure:
    kind: ProviderErrorKind
    status_code: int | None
    retryable: bool
    dispatch_state: DispatchState


# Причины urllib3, доказывающие, что HTTP-запрос не ушёл провайдеру.
_NOT_SENT_CAUSES = frozenset(
    {
        "NewConnectionError",
        "NameResolutionError",
        "ConnectTimeoutError",
    }
)
# Причины, при которых запрос мог дойти и обработаться.
_UNKNOWN_CAUSES = frozenset(
    {
        "ReadTimeoutError",
        "ProtocolError",
        "ResponseError",
        "DecodeError",
        "HeaderParsingError",
    }
)


def _cause_names(exc: BaseException) -> set[str]:
    names: set[str] = set()
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        names.add(type(current).__name__)
        # urllib3 MaxRetryError несёт исходную причину в .reason.
        reason = getattr(current, "reason", None)
        if isinstance(reason, BaseException):
            names.add(type(reason).__name__)
        current = current.__cause__ or current.__context__
    return names


def _classify_request_error(exc: requests.RequestException) -> _RequestFailure:
    # Явная фаза от provider_http (aiohttp): requests-исключение помечено
    # атрибутом, потому что тип сам по себе фазу не сохраняет.
    marked = getattr(exc, "dispatch_state", None)
    if marked in ("not_sent", "unknown_sent"):
        kind: ProviderErrorKind = "timeout" if isinstance(exc, requests.Timeout) else "network"
        return _RequestFailure(
            kind=kind,
            status_code=None,
            retryable=marked == "not_sent",
            dispatch_state=marked,
        )
    if isinstance(exc, requests.HTTPError):
        status_code = exc.response.status_code if exc.response is not None else None
        return _RequestFailure(
            kind="model",
            status_code=status_code,
            # Только явный admission-отказ: 408/5xx могли обработать запрос.
            retryable=status_code in {425, 429},
            dispatch_state="responded",
        )
    if isinstance(exc, requests.ConnectTimeout):
        return _RequestFailure(
            kind="timeout", status_code=None, retryable=True, dispatch_state="not_sent"
        )
    if isinstance(exc, requests.ReadTimeout):
        return _RequestFailure(
            kind="timeout", status_code=None, retryable=False, dispatch_state="unknown_sent"
        )
    if isinstance(exc, requests.Timeout):
        # Фаза неизвестна: generic Timeout мог случиться после отправки.
        return _RequestFailure(
            kind="timeout", status_code=None, retryable=False, dispatch_state="unknown_sent"
        )
    if isinstance(exc, requests.ConnectionError):
        causes = _cause_names(exc)
        if causes & _UNKNOWN_CAUSES:
            # Обрыв после отправки важнее TLS-причины в той же цепочке:
            # SSLError+ProtocolError мог случиться после обработки.
            return _RequestFailure(
                kind="network", status_code=None, retryable=False, dispatch_state="unknown_sent"
            )
        if isinstance(exc, requests.exceptions.SSLError) or causes & {
            "SSLError",
            "CertificateError",
        }:
            # TLS handshake до HTTP: запрос не отправлен, но повтор с тем же
            # сертификатом бессмысленен — видимая ошибка конфигурации.
            return _RequestFailure(
                kind="network", status_code=None, retryable=False, dispatch_state="not_sent"
            )
        if causes & _NOT_SENT_CAUSES:
            return _RequestFailure(
                kind="network", status_code=None, retryable=True, dispatch_state="not_sent"
            )
        # Обрыв/reset/неклассифицируемое: запрос мог дойти.
        return _RequestFailure(
            kind="network", status_code=None, retryable=False, dispatch_state="unknown_sent"
        )
    if isinstance(exc, requests.exceptions.InvalidURL) or isinstance(
        exc, requests.exceptions.MissingSchema
    ):
        return _RequestFailure(
            kind="network", status_code=None, retryable=False, dispatch_state="not_sent"
        )
    if isinstance(exc, requests.exceptions.TooManyRedirects):
        return _RequestFailure(
            kind="network", status_code=None, retryable=False, dispatch_state="responded"
        )
    # ChunkedEncodingError и всё остальное: фаза не доказана.
    return _RequestFailure(
        kind="network", status_code=None, retryable=False, dispatch_state="unknown_sent"
    )


def _retry_after_seconds(
    exc: requests.RequestException,
    *,
    now: Callable[[], datetime],
) -> float | None:
    if not isinstance(exc, requests.HTTPError) or exc.response is None:
        return None
    raw = exc.response.headers.get("Retry-After")
    if raw is None or not raw.strip():
        return None
    normalized = raw.strip()
    try:
        seconds = float(normalized)
    except ValueError:
        pass
    else:
        # inf/nan от провайдера — не задержка и не число для UI/JSON.
        return max(0.0, seconds) if math.isfinite(seconds) else None
    try:
        parsed = parsedate_to_datetime(normalized)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    seconds = (parsed - now()).total_seconds()
    return max(0.0, seconds) if math.isfinite(seconds) else None


def visible_provider_error(exc: Exception) -> tuple[str, str, ProviderErrorKind]:
    if isinstance(exc, ChatGPTPlanError):
        return exc.code, str(exc), "model"
    if isinstance(exc, ProviderRequestError):
        return exc.code, exc.user_message, exc.kind
    if isinstance(exc, requests.RequestException):
        failure = _classify_request_error(exc)
        if (
            failure.dispatch_state == "unknown_sent"
            or failure.status_code == 408
            or (failure.status_code is not None and 500 <= failure.status_code <= 599)
        ):
            code = {
                "timeout": "provider_timeout",
                "network": "provider_network_error",
                "model": "provider_model_error",
            }[failure.kind]
            return (
                code,
                "Результат запроса к провайдеру неизвестен: запрос мог быть "
                "обработан, автоматический повтор не выполнен.",
                failure.kind,
            )
        if failure.kind == "timeout":
            return (
                "provider_timeout",
                "Таймаут при обращении к провайдеру. Повторите запрос.",
                "timeout",
            )
        if failure.kind == "network":
            return (
                "provider_network_error",
                "Сетевая ошибка при обращении к провайдеру. Повторите запрос.",
                "network",
            )
        if failure.status_code is not None:
            return (
                "provider_model_error",
                f"Провайдер отклонил запрос (HTTP {failure.status_code}).",
                "model",
            )
    return "provider_model_error", f"Ошибка модели: {exc}", "model"


def response_json_or_unknown(response: requests.Response, *, provider: str) -> Any:
    """Parse a sync response body under the provider-error contract.

    The status was already classified by ``request_with_retry`` and
    the provider has processed the request: a transport failure
    while reading the body (TLS record error, reset, read timeout)
    is an unknown outcome, never a retryable network error — the
    raw exception alone would classify e.g. a mid-body SSLError as
    ``not_sent`` and invite a duplicate generation. Parse/oversize
    ``ValueError`` passes through unchanged (typed at callers),
    including an empty body, whose requests ``JSONDecodeError``
    is a ``ValueError`` as well as a ``RequestException``.
    """
    try:
        return response_json_strict(response)
    except ValueError:
        # Parse/oversize, including an empty body: requests'
        # JSONDecodeError is both a RequestException and a
        # ValueError, and a body that arrived whole but does not
        # parse is a malformed payload, not an unknown outcome.
        raise
    except requests.RequestException as exc:
        attempts = getattr(response, "_dispatch_attempts", 1)
        if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
            attempts = 1
        raise ProviderRequestError(
            provider=provider,
            kind="timeout" if isinstance(exc, requests.Timeout) else "network",
            status_code=getattr(response, "status_code", None),
            retryable=False,
            attempts=attempts,
            dispatch_state="unknown_sent",
        ) from exc


def stream_events_or_unknown[T](
    events: Iterable[T],
    *,
    provider: str,
    status_code: int | None = None,
) -> Iterator[T]:
    """Iterate an accepted provider stream under the unknown contract.

    Callers wrap the event stream only after ``raise_for_status``:
    the provider has accepted and may already have processed (and
    partially delivered) the generation, so a transport failure
    while reading the body — including a TLS record error, which
    alone would classify as ``not_sent`` — is an unknown outcome,
    never a retryable network error inviting a duplicate
    generation. Parse/limit ``ValueError`` passes through unchanged.
    """
    try:
        yield from events
    except ValueError:
        raise
    except requests.RequestException as exc:
        raise ProviderRequestError(
            provider=provider,
            kind="timeout" if isinstance(exc, requests.Timeout) else "network",
            status_code=status_code,
            retryable=False,
            attempts=1,
            dispatch_state="unknown_sent",
        ) from exc


def reject_redirect(response: requests.Response) -> None:
    """3xx — отказ, а не повод следовать redirect с тем же POST.

    Следование redirect прячет факт, что origin уже получил запрос:
    connect-ошибка на следующем hop классифицировалась бы как
    ``not_sent`` и авто-повтор продублировал бы генерацию.
    """
    if 300 <= response.status_code < 400:
        response.close()
        raise requests.HTTPError("Provider redirect rejected", response=response)


_PROVIDER_CODE_PATTERN = re.compile(r"[a-z0-9][a-z0-9_.\-]{0,127}")


def sanitize_provider_error_code(raw: object) -> str | None:
    """Код ошибки провайдера как доказательство, а не свободный текст.

    Принимается только короткий машинный идентификатор; всё остальное
    (сообщения, эхо промпта, surrogates) — None, в UI и логи не едет.
    """
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    if _PROVIDER_CODE_PATTERN.fullmatch(normalized) is None:
        return None
    return normalized


# Статусы, где машинный код ошибки провайдера меняет типизацию для UI
# (quota vs rate limit, context vs общий отказ, auth). Для остальных
# тело отказа не читается вовсе.
_ERROR_CODE_STATUSES = frozenset({400, 401, 403, 413, 422, 429})
_MAX_ERROR_BODY_BYTES = 16 * 1024


def _extract_provider_error_code(response: requests.Response) -> str | None:
    """Машинный код ошибки из bounded начала тела отказа, или None.

    Читается не больше ``_MAX_ERROR_BODY_BYTES`` и только поле
    ``error.code``/``error.type``/``code`` строгим JSON-парсером;
    сообщение провайдера (может эхо-отражать промпт) не извлекается.
    Любая проблема чтения/парсинга — None: классификация по статусу
    честнее выдуманной причины, а отказ уже классифицирован.
    """
    if response.status_code not in _ERROR_CODE_STATUSES:
        return None
    try:
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=4096):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total > _MAX_ERROR_BODY_BYTES:
                return None
        raw = b"".join(chunks)
    except Exception:
        return None
    if not raw:
        return None
    try:
        from llm.strict_json import loads_strict

        data = loads_strict(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    candidates: list[object] = []
    error = data.get("error")
    if isinstance(error, dict):
        candidates.extend([error.get("code"), error.get("type")])
    candidates.append(data.get("code"))
    for candidate in candidates:
        code = sanitize_provider_error_code(candidate)
        if code is not None:
            return code
    return None


def request_with_retry(
    operation: Callable[[], requests.Response],
    *,
    provider: str,
    policy: RetryPolicy | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> requests.Response:
    dispatches = 0
    refused: list[requests.Response] = []

    def _close_refused() -> None:
        while refused:
            refused.pop().close()

    def checked_request() -> requests.Response:
        nonlocal dispatches
        # Предыдущий отказ, после которого retry продолжился, закрывается
        # без чтения тела: admission refusal не скачивает error body.
        _close_refused()
        dispatches += 1
        response = operation()
        try:
            # Status classification precedes any body read: sync
            # callers post with stream=True, so an admission refusal
            # (425/429) is retried without downloading a possibly
            # huge error body on every attempt.
            response.raise_for_status()
            reject_redirect(response)
        except requests.HTTPError:
            # Тело отказа не читается здесь: машинный код ошибки
            # провайдера извлекается bounded только на финальном
            # отказе (final_failure_hook), ретраящиеся попытки тело
            # не трогают.
            refused.append(response)
            raise
        # Carry the real dispatch count to the body-parse boundary:
        # an unknown outcome after admission retries must not
        # report attempts=1.
        try:
            response._dispatch_attempts = dispatches  # type: ignore[attr-defined]
        except AttributeError:
            pass
        return response

    def _final_failure(exc: requests.RequestException) -> None:
        if refused:
            code = _extract_provider_error_code(refused[-1])
            if code is not None:
                exc.provider_error_code = code  # type: ignore[attr-defined]
        _close_refused()

    try:
        return (policy or RetryPolicy()).run(
            checked_request,
            provider=provider,
            stop_requested=stop_requested,
            final_failure_hook=_final_failure,
        )
    finally:
        # Отмена в backoff и любой другой выход не оставляют тело
        # отказа открытым.
        _close_refused()
