import asyncio

import pytest
from aiohttp import web

from server.http.common.durable_chat_tasks import DurableChatTasks


def test_detached_chat_capacity_and_cancelled_waiter_not_cancelled_worker():
    async def run():
        tasks = DurableChatTasks(capacity=1)
        running = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def work():
            running.set()
            await release.wait()
            finished.set()
            return web.Response(text="done")

        waiter = asyncio.create_task(tasks.run(work))
        await running.wait()
        refused = await tasks.run(work)
        assert refused.status == 503
        tasks.begin_shutdown()
        with pytest.raises(RuntimeError, match="not settled"):
            tasks.begin_serving()
        assert (await tasks.run(work)).status == 503
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        assert not finished.is_set()
        release.set()
        await asyncio.wait_for(finished.wait(), 1)
        await tasks.close()
        assert (await tasks.run(work)).status == 503
        tasks.begin_serving()
        assert (await tasks.run(work)).text == "done"
        await tasks.close()

    asyncio.run(run())
