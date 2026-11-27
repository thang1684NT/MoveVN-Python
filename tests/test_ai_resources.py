import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.core.ai_resources import ai_resources, ai_http_client, vehicle_search_connection


def test_http_connections_are_reused_without_sharing_authorization(monkeypatch):
    original = httpx.AsyncClient
    created = []
    requests = []

    def factory(**options):
        client = original(transport=httpx.MockTransport(lambda request: (
            requests.append(request) or httpx.Response(200, json={"ok": True}))), **options)
        created.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", factory)

    async def run():
        async with ai_resources():
            for key in ["first-key", "second-key", "third-key"]:
                async with ai_http_client(timeout=7) as client:
                    await client.post("https://provider.invalid/complete", headers={"Authorization": key})
                assert not client.is_closed
            assert len(created) == 1
            assert "Authorization" not in client.headers
            assert client.timeout.read == 7
        assert created[0].is_closed

    asyncio.run(run())
    assert [request.headers["Authorization"] for request in requests] == ["first-key", "second-key", "third-key"]


def test_timeouts_are_isolated_and_scoped_scripts_close_clients(monkeypatch):
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **options: original(transport=httpx.MockTransport(
        lambda request: httpx.Response(200)), **options))

    async def run():
        async with ai_resources():
            async with ai_http_client(3) as first, ai_http_client(10) as second:
                assert first is not second
                assert first.timeout.read == 3
                assert second.timeout.read == 10
        assert first.is_closed and second.is_closed
        async with ai_http_client(3) as standalone:
            pass
        assert standalone.is_closed

    asyncio.run(run())


def fake_database():
    connection = SimpleNamespace(fetch=AsyncMock(side_effect=[["old"], ["new"]]))
    released = []

    @asynccontextmanager
    async def lease(**options):
        try:
            yield connection
        finally:
            released.append(connection)

    pool = SimpleNamespace(acquire=lease, is_closing=lambda: False, close=AsyncMock(), terminate=MagicMock())
    driver = SimpleNamespace(create_pool=AsyncMock(return_value=pool), connect=AsyncMock())
    return driver, pool, connection, released


def test_database_pool_is_created_once_but_every_search_reads_live_data():
    driver, pool, connection, released = fake_database()

    async def read():
        async with vehicle_search_connection(driver, "test-dsn") as db:
            return await db.fetch("SELECT current_facts")

    async def run():
        async with ai_resources():
            results = await asyncio.gather(read(), read())
            assert results == [["old"], ["new"]]
            driver.create_pool.assert_awaited_once()
            assert len(released) == 2
            pool.close.assert_not_awaited()
        pool.close.assert_awaited_once()
        driver.connect.assert_not_awaited()
        assert connection.fetch.await_count == 2

    asyncio.run(run())


def test_failed_queries_release_the_connection_and_nested_lifespans_do_not_close_it():
    driver, pool, connection, released = fake_database()

    async def run():
        async with ai_resources() as outer:
            async with ai_resources() as inner:
                assert outer is inner
                with pytest.raises(ValueError):
                    async with vehicle_search_connection(driver, "test-dsn"):
                        raise ValueError("query failed")
            assert len(released) == 1
            pool.close.assert_not_awaited()
            async with vehicle_search_connection(driver, "test-dsn") as db:
                assert db is connection
        pool.close.assert_awaited_once()

    asyncio.run(run())


def test_exhausted_pool_does_not_open_unbounded_extra_connections():
    driver, pool, _, _ = fake_database()

    @asynccontextmanager
    async def busy(**options):
        raise TimeoutError("pool exhausted")
        yield

    pool.acquire = busy

    async def run():
        async with ai_resources():
            with pytest.raises(TimeoutError):
                async with vehicle_search_connection(driver, "test-dsn"):
                    pytest.fail("must not acquire an extra connection")
            driver.connect.assert_not_awaited()
        pool.close.assert_awaited_once()

    asyncio.run(run())


def test_api_lifespan_shares_transports_between_requests_and_closes_them_on_shutdown():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.main import lifespan

    application = FastAPI(lifespan=lifespan)
    clients = []

    @application.get("/transport")
    async def transport():
        async with ai_http_client(3) as client:
            clients.append(client)
            return {"identity": id(client)}

    with TestClient(application) as client:
        assert client.get("/transport").json() == client.get("/transport").json()
        assert not clients[0].is_closed
    assert clients[0] is clients[1]
    assert clients[0].is_closed
