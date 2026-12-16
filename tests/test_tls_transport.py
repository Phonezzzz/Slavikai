"""Slice 30: TLS handshake failure через настоящий транспортный слой.

DOT obligation по #412: существующий тест проверял готовый
requests SSLError и классификацию, но не то, что транспорт
действительно преобразует aiohttp ClientSSLError в него. Здесь
локальный TCP-сервер отвечает plain HTTP на TLS ClientHello:
handshake обязан упасть до HTTP, ровно одна попытка, исход —
not_sent без повтора и без outcome_unknown.
"""

from __future__ import annotations

import asyncio
import socket
import threading

import pytest

from llm.provider_http import post_plain_completion
from llm.retry import ProviderRequestError


class _PlainHttpServer:
    """Принимает соединения и отвечает plain HTTP вместо TLS."""

    def __init__(self) -> None:
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind(("127.0.0.1", 0))
        self._socket.listen(5)
        self._socket.settimeout(0.2)
        self.port = int(self._socket.getsockname()[1])
        self.accepts = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _PlainHttpServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._socket.close()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._socket.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.accepts += 1
            with conn:
                conn.settimeout(2)
                try:
                    conn.recv(4096)
                except OSError:
                    pass
                try:
                    conn.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                except OSError:
                    pass


def test_tls_handshake_failure_is_not_sent_without_retry() -> None:
    with _PlainHttpServer() as server:
        with pytest.raises(ProviderRequestError) as raised:
            post_plain_completion(
                url=f"https://127.0.0.1:{server.port}/v1/chat/completions",
                headers_provider=lambda: {"Content-Type": "application/json"},
                payload={"model": "test", "messages": []},
                provider="test",
                timeout=5,
                cancellation_token=asyncio.Event(),
                max_attempts=3,
            )

    error = raised.value
    assert error.dispatch_state == "not_sent"
    assert error.outcome_unknown is False
    assert error.retryable is False
    assert error.attempts == 1
    # Ровно одна попытка: повтор с тем же TLS бессмысленен.
    assert server.accepts == 1
