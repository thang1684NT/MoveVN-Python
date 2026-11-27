from unittest.mock import AsyncMock

import pytest

from app.core.config import get_settings
from app.schemas.ai import EmbedResponse, VehicleSearchRequest, ParsedVehicleQuery
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.ai_search_service import AiSearchService
from app.core.ai_resources import ai_resources
import asyncio


@pytest.fixture
def embedding(monkeypatch):
    VehicleEmbeddingService._cache.clear()
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_embedding_cache_max_entries", 2)
    monkeypatch.setattr(settings, "ai_embedding_cache_ttl_seconds", 600)
    monkeypatch.setattr(settings, "ai_embedding_dimension", 2)
    config = AsyncMock()
    config.get.return_value = {"provider": "gemini", "model": "test", "apiKey": "test-only", "baseUrl": "https://example.test"}
    provider = AsyncMock()
    provider.embed_with_gemini.return_value = EmbedResponse(model="test", dimension=2, embedding=[1, 0])
    service = VehicleEmbeddingService(config, provider)
    yield service
    VehicleEmbeddingService._cache.clear()


@pytest.mark.anyio
async def test_repeat_across_service_instances_uses_cache_and_returns_a_copy(embedding):
    result = await embedding.embed("Toyota")
    result.embedding[0] = 999
    second = VehicleEmbeddingService(embedding._runtime_config_service, embedding._provider_service)
    cached = await second.embed("Toyota")
    assert cached.embedding == [1, 0]
    assert second.last_cache_status == "hit"
    embedding._provider_service.embed_with_gemini.assert_awaited_once()


@pytest.mark.anyio
async def test_simultaneous_identical_embeddings_share_work_without_cancelling_other_callers(embedding):
    started, release = asyncio.Event(), asyncio.Event()

    async def generate(**kwargs):
        started.set()
        await release.wait()
        return EmbedResponse(model="test", dimension=2, embedding=[1, 0])

    embedding._provider_service.embed_with_gemini.side_effect = generate
    async with ai_resources():
        requests = [asyncio.create_task(VehicleEmbeddingService(embedding._runtime_config_service,
            embedding._provider_service).embed("Toyota")) for _ in range(10)]
        await started.wait()
        requests[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await requests[0]
        release.set()
        results = await asyncio.gather(*requests[1:])
        assert all(result.embedding == [1, 0] for result in results)
        results[0].embedding[0] = 999
        assert results[1].embedding == [1, 0]
    embedding._provider_service.embed_with_gemini.assert_awaited_once()


@pytest.mark.anyio
async def test_a_failed_shared_embedding_is_not_reused_on_retry(embedding):
    embedding._provider_service.embed_with_gemini.return_value = None
    async with ai_resources():
        results = await asyncio.gather(*(embedding.embed("Toyota") for _ in range(8)), return_exceptions=True)
        assert all(isinstance(result, RuntimeError) for result in results)
        assert not VehicleEmbeddingService._cache
        embedding._provider_service.embed_with_gemini.assert_awaited_once()
        embedding._provider_service.embed_with_gemini.return_value = EmbedResponse(model="test", dimension=2, embedding=[1, 0])
        assert (await embedding.embed("Toyota")).embedding == [1, 0]
        assert embedding._provider_service.embed_with_gemini.await_count == 2


@pytest.mark.parametrize("change", ["model", "dimension", "provider_key", "base_url", "text"])
@pytest.mark.anyio
async def test_changed_identity_or_query_does_not_reuse_vector(embedding, monkeypatch, change):
    await embedding.embed("Toyota")
    config = embedding._runtime_config_service.get.return_value
    text = "Toyota"
    if change == "model": config["model"] = "new-model"
    elif change == "dimension": monkeypatch.setattr(get_settings(), "ai_embedding_dimension", 3)
    elif change == "provider_key": config["apiKey"] = "other-test-key"
    elif change == "base_url": config["baseUrl"] = "https://other.example.test"
    else: text = "toyota"
    await embedding.embed(text)
    assert embedding._provider_service.embed_with_gemini.await_count == 2


@pytest.mark.anyio
async def test_expired_entries_are_refreshed(embedding, monkeypatch):
    import app.services.vehicle_embedding_service as module
    now = [1000.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    await embedding.embed("Toyota")
    now[0] += 601
    await embedding.embed("Toyota")
    assert embedding._provider_service.embed_with_gemini.await_count == 2


@pytest.mark.anyio
async def test_lru_cache_is_bounded(embedding):
    for text in ("A", "B", "A", "C", "B"):
        await embedding.embed(text)
    assert embedding._provider_service.embed_with_gemini.await_count == 4
    assert len(VehicleEmbeddingService._cache) == 2


@pytest.mark.anyio
async def test_failed_provider_result_is_not_cached(embedding):
    embedding._provider_service.embed_with_gemini.return_value = None
    for _ in range(2):
        with pytest.raises(RuntimeError, match="AI_EMBEDDING_UNAVAILABLE"):
            await embedding.embed("Toyota")
    assert not VehicleEmbeddingService._cache
    assert embedding._provider_service.embed_with_gemini.await_count == 2


@pytest.mark.anyio
async def test_cache_can_be_disabled(embedding, monkeypatch):
    monkeypatch.setattr(get_settings(), "ai_embedding_cache_max_entries", 0)
    await embedding.embed("Toyota")
    await embedding.embed("Toyota")
    assert embedding.last_cache_status == "disabled"
    assert embedding._provider_service.embed_with_gemini.await_count == 2


@pytest.mark.anyio
async def test_repeated_search_caches_vector_but_queries_database_again(embedding):
    service = AiSearchService(embedding_service=embedding)
    service._search_candidates = AsyncMock(return_value=([], "vector"))
    service._get_runtime_config = AsyncMock(return_value=None)
    request = VehicleSearchRequest(query="Toyota", parsed=ParsedVehicleQuery(semantic_query="Toyota"))
    first = await service.search_vehicles(request)
    second = await service.search_vehicles(request)
    assert first.provider_trace["embedding_cache"] == "miss"
    assert second.provider_trace["embedding_cache"] == "hit"
    assert service._search_candidates.await_count == 2
    embedding._provider_service.embed_with_gemini.assert_awaited_once()
