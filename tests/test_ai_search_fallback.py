import copy
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.core.config import get_settings
from app.schemas.ai import ModelTestRequest, ParsedVehicleQuery, VehicleRerankRequest
from app.services.ai_model_test_service import AiModelTestService
from app.services.ai_provider_service import AiProviderService
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.vehicle_query_parser_service import VehicleQueryParserService
from app.services.vehicle_rerank_service import VehicleRerankService


def config(id=1, keys=(11, 12), **changes):
    return {"taskConfigId": id, "priority": id, "provider": "gemini", "model": "same-model",
            "apiKey": f"secret-{keys[0]}", "baseUrl": "https://provider.invalid/v1",
            "apiKeys": [{"id": key, "apiKey": f"secret-{key}"} for key in keys], **changes}


@pytest.fixture
def setup(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_runtime_config_base_url", None)
    monkeypatch.setattr(settings, "ai_embedding_dimension", 2)
    monkeypatch.setattr(settings, "ai_embedding_cache_max_entries", 0)
    monkeypatch.setattr(settings, "ai_vehicle_rerank_mode", "llm")
    VehicleEmbeddingService._cache.clear()
    calls = []

    def install(stage, failure, failed_keys=("secret-11",)):
        def handler(request):
            key = request.headers.get("x-goog-api-key") or request.headers["Authorization"].removeprefix("Bearer ")
            calls.append((key, json.loads(request.content)))
            if key in failed_keys:
                if failure == "timeout":
                    raise httpx.ReadTimeout("mock timeout", request=request)
                if failure == "invalid_response":
                    return httpx.Response(200, json={})
                return httpx.Response(failure, json={"error": {"details": [{"reason": "API_KEY_INVALID"}]}})
            if stage == "embedding":
                return httpx.Response(200, json={"embedding": {"values": [1, 0]}})
            content = json.dumps({"filters": {}, "semantic_query": "backup result"} if stage == "parser" else
                                 {"selected": [{"vehicle_id": 1, "rank": 1, "match_score": .9, "reason": "backup result"}]})
            if "x-goog-api-key" in request.headers:
                return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": content}]}}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        @asynccontextmanager
        async def connection(**options):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                yield client

        monkeypatch.setattr("app.services.ai_provider_service.ai_http_client", connection)
    return calls, install


async def search_stage(stage, runtime):
    runtime_service = SimpleNamespace(get=AsyncMock(return_value=runtime))
    if stage == "parser":
        service = VehicleQueryParserService(runtime_service)
        result = await service.parse("comfortable family trip")
    elif stage == "reranker":
        service = VehicleRerankService(runtime_service)
        result = await service.rerank(VehicleRerankRequest(query="comfortable family trip",
            parsed=ParsedVehicleQuery(semantic_query="comfortable family trip"),
            candidates=[{"vehicle_id": 1, "vector_score": .7, "vehicle": {}}]))
    else:
        service = VehicleEmbeddingService(runtime_service)
        result = await service.embed("comfortable family trip")
    return service, result


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["parser", "reranker", "embedding"])
@pytest.mark.parametrize("failure", [400, 401, 429, 500, "timeout", "invalid_response"])
async def test_search_rotates_keys_on_provider_failure_without_retrying_the_failed_key(setup, stage, failure):
    calls, install = setup
    install(stage, failure)
    runtime = config()
    runtime.update(providerKeyId=11, providerKeyName="Primary key")
    before = copy.deepcopy(runtime)
    service, _ = await search_stage(stage, runtime)
    assert [key for key, _ in calls] == ["secret-11", "secret-12"]
    assert service.last_runtime_config["providerKeyId"] == 12
    assert service.last_runtime_config["providerKeyName"] is None
    assert runtime == before


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["parser", "reranker", "embedding"])
async def test_search_exhausts_keys_before_trying_backup_config_and_records_the_actual_provider(setup, stage):
    calls, install = setup
    install(stage, 401, ("secret-11", "secret-12"))
    backup = config(2, (21,), provider="gemini" if stage == "embedding" else "orcarouter")
    service, result = await search_stage(stage, {**config(), "configs": [config(), backup]})
    assert [key for key, _ in calls] == ["secret-11", "secret-12", "secret-21"]
    assert service.last_runtime_config["taskConfigId"] == 2
    if stage == "embedding":
        assert result.model == "same-model" and result.embedding == [1, 0]
    else:
        assert service.last_runtime_config["provider"] == "orcarouter"


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["parser", "reranker", "embedding"])
async def test_rejected_model_skips_sibling_keys_and_uses_configured_backup(setup, stage):
    calls, install = setup
    install(stage, 404)
    service, _ = await search_stage(stage, {**config(), "configs": [config(), config(2, (21,))]})
    assert [key for key, _ in calls] == ["secret-11", "secret-21"]
    assert service.last_runtime_config["taskConfigId"] == 2


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["parser", "reranker", "embedding"])
async def test_search_only_uses_rule_based_after_exhaustion_and_embedding_fails_explicitly(setup, stage):
    calls, install = setup
    install(stage, 401, ("secret-11", "secret-12", "secret-21"))
    runtime = {**config(), "configs": [config(), config(2, (21,))]}
    if stage == "embedding":
        with pytest.raises(RuntimeError, match="AI_EMBEDDING_UNAVAILABLE"):
            await search_stage(stage, runtime)
    else:
        service, _ = await search_stage(stage, runtime)
        assert service.last_runtime_config["provider"] == "rule_based"
    assert [key for key, _ in calls] == ["secret-11", "secret-12", "secret-21"]


@pytest.mark.anyio
async def test_embedding_never_substitutes_an_incompatible_vector_model(setup):
    calls, install = setup
    install("embedding", 401)
    primary = config(keys=(11,))
    runtime = {**primary, "configs": [primary, config(2, (21,), model="different-vector-space"), config(3, (31,))]}
    service, result = await search_stage("embedding", runtime)
    assert [key for key, _ in calls] == ["secret-11", "secret-31"]
    assert service.last_runtime_config["taskConfigId"] == 3
    assert result.model == "same-model"


@pytest.mark.anyio
@pytest.mark.parametrize("purpose,stage", [("query_parser", "parser"), ("vehicle_reranker", "reranker"), ("embedding", "embedding")])
async def test_admin_can_simulate_primary_config_failure_for_search_tasks(setup, purpose, stage):
    calls, install = setup
    install(stage, 401)
    runtime = {**config(), "configs": [config(), config(2, (21,))]}
    result = await AiModelTestService(AiProviderService()).test(ModelTestRequest(
        purpose=purpose, provider="gemini", model="same-model", runtime_config=runtime, simulate_primary_failure=True))
    assert result.ok and result.model == "same-model"
    assert "Fallback -> config 2" in result.message
    assert [key for key, _ in calls] == ["secret-21"]


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["parser", "reranker", "embedding"])
async def test_config_without_active_admin_keys_cannot_silently_use_an_environment_key(setup, stage):
    calls, install = setup
    install(stage, 401)
    primary = {**config(), "apiKey": None, "apiKeys": []}
    service, _ = await search_stage(stage, {**primary, "configs": [primary, config(2, (21,))]})
    assert [key for key, _ in calls] == ["secret-21"]
    assert service.last_runtime_config["taskConfigId"] == 2
