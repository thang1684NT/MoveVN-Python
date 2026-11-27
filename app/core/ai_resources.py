"""Event-loop-local connection pools, owned and closed by the API lifespan.

Outside a managed lifespan (short scripts/tests), preserve scoped connections.
Only transports are reused: responses, authorization headers and live facts are not cached.
"""
from contextlib import asynccontextmanager
import asyncio
from weakref import WeakKeyDictionary

import httpx


class AiResources:
    def __init__(self):
        self.clients = {}
        self.pools = {}
        self.pool_lock = asyncio.Lock()
        self.inflight = {}

    def client(self, timeout):
        client = self.clients.get(timeout)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(
                max_connections=100, max_keepalive_connections=20, keepalive_expiry=60))
            self.clients[timeout] = client
        return client

    async def database_pool(self, driver, dsn):
        async with self.pool_lock:
            pool = self.pools.get(dsn)
            if pool is None or pool.is_closing():
                pool = await driver.create_pool(dsn, min_size=1, max_size=4, timeout=5,
                    max_inactive_connection_lifetime=120)
                self.pools[dsn] = pool
            return pool

    async def close(self):
        try:
            pending = list(self.inflight.values())
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for pool in self.pools.values():
                try:
                    async with asyncio.timeout(5):
                        await pool.close()
                except TimeoutError:
                    pool.terminate()
                except asyncio.CancelledError:
                    pool.terminate()
                    raise
        finally:
            await asyncio.gather(*(client.aclose() for client in self.clients.values()))


_resources = WeakKeyDictionary()


async def shared_ai_request(key, operation):
    """Coalesce identical work in progress, never cache failures or cancel another caller's work."""
    resources = _resources.get(asyncio.get_running_loop())
    if resources is None:
        return await operation()
    task = resources.inflight.get(key)
    if task is None or task.done():
        task = asyncio.create_task(operation())
        resources.inflight[key] = task

        def finished(done):
            if resources.inflight.get(key) is done:
                resources.inflight.pop(key, None)
            if not done.cancelled():
                done.exception()  # Also consume a failure if every waiting request was cancelled.

        task.add_done_callback(finished)
    return await asyncio.shield(task)


@asynccontextmanager
async def ai_resources():
    loop = asyncio.get_running_loop()
    existing = _resources.get(loop)
    if existing is not None:
        yield existing
        return
    resources = AiResources()
    _resources[loop] = resources
    try:
        yield resources
    finally:
        _resources.pop(loop, None)
        await resources.close()


@asynccontextmanager
async def ai_http_client(timeout=30, *, transport=None):
    resources = _resources.get(asyncio.get_running_loop())
    if resources is None or transport is not None:
        options = {"timeout": timeout}
        if transport is not None:
            options["transport"] = transport
        async with httpx.AsyncClient(**options) as client:
            yield client
    else:
        yield resources.client(timeout)


@asynccontextmanager
async def vehicle_search_connection(driver, dsn):
    resources = _resources.get(asyncio.get_running_loop())
    if resources is None:
        connection = await driver.connect(dsn)
        try:
            yield connection
        finally:
            await connection.close()
    else:
        pool = await resources.database_pool(driver, dsn)
        async with pool.acquire(timeout=5) as connection:
            yield connection
