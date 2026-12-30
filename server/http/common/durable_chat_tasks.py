"""Application-owned bounded UI sends, independent of the client transport.

Only a parsed, already authenticated request enters this registry. The original
handler still owns admission, idempotency, session generation/STOP and durable
settlement. Disconnecting the TCP client cancels its wait, not that task.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from typing import Any, cast

from aiohttp import web

from server.http.common.responses import error_response

_LOG = logging.getLogger(__name__)
MAX_DURABLE_CHAT_TASKS = 64
DURABLE_CHAT_TASKS_KEY = "durable_chat_tasks"


class DurableChatTasks:
    def __init__(self, *, capacity: int = MAX_DURABLE_CHAT_TASKS) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Invalid chat task capacity")
        self._capacity = capacity
        self._closing = False
        self._tasks: set[asyncio.Task[web.Response]] = set()

    def begin_serving(self) -> None:
        # aiohttp can restart a clean Application in the same process. Never
        # reopen admission while a previous serving lifetime owns work.
        if self._tasks:
            raise RuntimeError("Previous durable chat tasks are not settled")
        self._closing = False

    def begin_shutdown(self) -> None:
        self._closing = True

    def _finished(self, task: asyncio.Task[web.Response]) -> None:
        if task not in self._tasks:
            return
        self._tasks.remove(task)
        if not task.cancelled() and task.exception() is not None:
            # Even a detached task's exception is observed. No request/body,
            # traceback, provider error text or credentials in this log.
            _LOG.warning("Detached chat task failed")

    async def run(self, factory: Callable[[], Coroutine[Any, Any, web.Response]]) -> web.Response:
        # Loop-owned: no await between admission check and task registration.
        if self._closing or len(self._tasks) >= self._capacity:
            return error_response(
                status=503,
                message="Сервер не принимает новые задачи. Повтори отправку позже.",
                error_type="configuration_error",
                code="chat_task_capacity_unavailable",
            )
        task = asyncio.create_task(factory())
        self._tasks.add(task)
        task.add_done_callback(self._finished)
        # Cancellation of the HTTP waiter is never a cancellation authority.
        # Explicit STOP remains in the underlying ChatCancellationRegistry.
        return await asyncio.shield(task)

    async def close(self) -> None:
        self.begin_shutdown()
        pending = tuple(self._tasks)
        # Called after ChatCancellationRegistry.shutdown has signalled active
        # providers and waited for their normal STOP/finish paths. Remaining
        # handlers must unwind before agent/workspace resources are closed.
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            # Completion callbacks can still be queued on the loop even if
            # gather has returned. Settle the ownership registry explicitly.
            for task in pending:
                self._finished(task)


async def begin_durable_chat_serving(app: web.Application) -> None:
    cast(DurableChatTasks, app[DURABLE_CHAT_TASKS_KEY]).begin_serving()


async def begin_durable_chat_shutdown(app: web.Application) -> None:
    cast(DurableChatTasks, app[DURABLE_CHAT_TASKS_KEY]).begin_shutdown()


async def close_durable_chat_tasks(app: web.Application) -> None:
    await cast(DurableChatTasks, app[DURABLE_CHAT_TASKS_KEY]).close()
