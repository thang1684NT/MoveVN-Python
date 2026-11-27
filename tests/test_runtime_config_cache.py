import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.core.ai_resources import ai_resources
from app.services import ai_runtime_config_service as module


@pytest.fixture
def runtime(monkeypatch):
    module._runtime_config_cache.clear()

    async def get(url, *, headers):
        return httpx.Response(200, request=httpx.Request("GET", url), json={
            "data": {"model": url, "apiKey": headers["X-API-Key"], "configs": [{"temperature": .1}]}})

    client = SimpleNamespace(get=AsyncMock(side_effect=get))

    @asynccontextmanager
    async def connection(**options):
        yield client

    monkeypatch.setattr(module, "ai_http_client", connection)

    def service(url="https://first.invalid", key="test-key"):
        return module.AiRuntimeConfigService(SimpleNamespace(ai_runtime_config_base_url=url,
            ai_runtime_config_api_key=key, internal_api_key="test-key", request_timeout_seconds=1,
            ai_runtime_config_cache_seconds=60))

    yield service, client
    module._runtime_config_cache.clear()


@pytest.mark.anyio
async def test_concurrent_cold_config_requests_share_one_fetch_and_return_independent_copies(runtime):
    service, client = runtime
    async with ai_resources():
        results = await asyncio.gather(*(service().get("vehicle_chatbot") for _ in range(10)))
        client.get.assert_awaited_once()
        results[0]["configs"][0]["temperature"] = .9
        assert results[1]["configs"][0]["temperature"] == .1
        assert (await service().get("vehicle_chatbot"))["configs"][0]["temperature"] == .1


@pytest.mark.anyio
async def test_runtime_cache_is_isolated_by_backend_credential_and_task(runtime):
    service, client = runtime
    async with ai_resources():
        await service().get("embedding")
        await service(url="https://second.invalid").get("embedding")
        changed_key = await service(key="another-key").get("embedding")
        await service().get("vehicle_chatbot")
        assert changed_key["apiKey"] == "another-key"
        assert client.get.await_count == 4
        assert "another-key" not in repr(list(module._runtime_config_cache))


@pytest.mark.anyio
async def test_admin_bypass_and_failed_lookups_do_not_reuse_cached_or_failed_responses(runtime):
    service, client = runtime
    async with ai_resources():
        await service().get("embedding")
        await service().get("embedding", use_cache=False)
        assert client.get.await_count == 2
        client.get.side_effect = httpx.ConnectError("offline")
        assert await service().get("new-task") is None
        assert await service().get("new-task") is None
        assert client.get.await_count == 4
