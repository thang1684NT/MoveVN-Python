import json
import logging
import asyncio
from unittest.mock import AsyncMock

import pytest

from app.schemas.ai import EmbedResponse, ParsedVehicleQuery, VehicleSearchItem, VehicleSearchRequest, VehicleRerankRequest
from app.core.config import Settings, get_settings
from app.services.ai_search_service import AiSearchService
from app.services.vehicle_rerank_service import VehicleRerankService


@pytest.mark.anyio
async def test_search_traces_do_not_refetch_runtime_config_or_call_an_unused_reranker(monkeypatch):
    monkeypatch.setattr(get_settings(), "ai_embedding_provider", "local")
    runtime = AsyncMock()
    runtime.get.return_value = None
    service = AiSearchService(runtime_config_service=runtime)
    service._search_candidates = AsyncMock(return_value=([], "vector"))
    parsed = ParsedVehicleQuery(semantic_query="car")
    result = await service.search_vehicles(VehicleSearchRequest(query="car", parsed=parsed))
    assert result.items == []
    assert result.provider_trace["rerank_mode"] == "empty"
    assert [call.args[0] for call in runtime.get.await_args_list] == ["embedding"]


def search_service():
    service = AiSearchService()
    service.parse_query = AsyncMock(return_value=ParsedVehicleQuery(semantic_query="Toyota 7 seats"))
    service.embed = AsyncMock(return_value=EmbedResponse(model="test-embedding", dimension=2, embedding=[1, 0]))
    service._search_candidates = AsyncMock(return_value=([], "vector"))
    service.rerank = AsyncMock(return_value=[])
    service._get_runtime_config = AsyncMock(return_value=None)
    return service


@pytest.mark.anyio
async def test_timing_trace_keeps_embedding_and_database_stages(caplog):
    service = search_service()
    with caplog.at_level(logging.INFO):
        result = await service.search_vehicles(VehicleSearchRequest(query="private query"))
    timings = json.loads(result.provider_trace["timings_ms"])
    assert set(timings) == {"parse", "embedding", "database", "rerank"}
    assert all(value >= 0 for value in timings.values())
    assert result.provider_trace["request_id"] in caplog.text
    assert "private query" not in caplog.text
    service.embed.assert_awaited_once_with("Toyota 7 seats")
    assert service._search_candidates.call_args.args[2] == [1, 0]


@pytest.mark.anyio
async def test_failed_stage_is_timed_without_logging_question(caplog):
    service = search_service()
    service.embed.side_effect = RuntimeError("test")
    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError):
        await service.search_vehicles(VehicleSearchRequest(query="private query"))
    entry = next(record.message for record in caplog.records if "vehicle_search_timing" in record.message)
    payload = json.loads(entry.split(" ", 1)[1])
    assert payload["status"] == "failed"
    assert "embedding" in payload["stages_ms"]
    assert "private query" not in entry
    service._search_candidates.assert_not_awaited()


def rerank_request(query="Tìm xe Toyota 7 chỗ dưới 1 triệu tại Đà Nẵng", semantic=None):
    return VehicleRerankRequest(
        query=query,
        parsed=ParsedVehicleQuery(semantic_query=semantic or query, filters={"seats_min": 7, "price_max": 1_000_000}),
        candidates=[
            {"vehicle_id": 1, "vector_score": 0.9, "vehicle": {"brand_name": "Toyota", "seat_count": 4, "price_per_day": 500_000}},
            {"vehicle_id": 2, "vector_score": 0.8, "vehicle": {"brand_name": "Toyota", "seat_count": 7, "price_per_day": 800_000}},
            {"vehicle_id": 3, "vector_score": 0.7, "vehicle": {"brand_name": "Toyota", "seat_count": 7, "price_per_day": 2_000_000}},
        ],
    )


def rerank_service(monkeypatch, mode="adaptive"):
    monkeypatch.setattr(get_settings(), "ai_vehicle_rerank_mode", mode)
    service = VehicleRerankService()
    service._runtime_config_service.get = AsyncMock(return_value={"provider": "groq", "model": "test"})
    service._rerank_with_llm = AsyncMock(return_value=[])
    return service


@pytest.mark.anyio
async def test_simple_search_keeps_vector_scores_and_filters_without_llm(monkeypatch):
    service = rerank_service(monkeypatch)
    result = await service.rerank(rerank_request())
    service._rerank_with_llm.assert_not_awaited()
    assert [item.vehicle_id for item in result] == [2]
    assert result[0].vector_score == 0.8
    assert service.last_mode == "rule_based"


@pytest.mark.parametrize("query", [
    "Tìm xe Toyota 7 chỗ dưới 1 triệu tại Đà Nẵng",
    "Find Toyota automatic 7 seats under 1000000 in Da Nang",
    "Cho mình thuê xe máy tay ga 150cc tại TP HCM",
])
def test_simple_vietnamese_and_english_requests(query):
    assert VehicleRerankService.is_simple_request(rerank_request(query))


@pytest.mark.parametrize("query", [
    "Tìm xe không phải Toyota",
    "Xe cho gia đình, ưu tiên tiết kiệm xăng và đi đèo tốt",
    "Compare Toyota with Honda for a mountain trip",
    "Not Toyota, find the most comfortable option",
])
@pytest.mark.anyio
async def test_unknown_preferences_and_negations_keep_llm_even_if_parser_simplifies(monkeypatch, query):
    service = rerank_service(monkeypatch)
    await service.rerank(rerank_request(query, semantic="Toyota 7 seats"))
    service._rerank_with_llm.assert_awaited_once()


@pytest.mark.anyio
async def test_llm_timeout_falls_back_to_filtered_vector_results(monkeypatch):
    service = rerank_service(monkeypatch)
    monkeypatch.setattr(get_settings(), "ai_vehicle_rerank_timeout_seconds", 0.01)
    async def slow(*args):
        await asyncio.sleep(10)
    service._rerank_with_llm.side_effect = slow
    result = await service.rerank(rerank_request("Xe đi đèo cho gia đình"))
    assert [item.vehicle_id for item in result] == [2]
    assert service.last_mode == "rule_based_timeout"


def test_rerank_default_timeout_is_ten_seconds():
    assert Settings(_env_file=None).ai_vehicle_rerank_timeout_seconds == 10


@pytest.mark.anyio
async def test_rerank_does_not_cancel_a_healthy_slow_key_to_reserve_time_for_other_keys(monkeypatch):
    service = rerank_service(monkeypatch, "llm")
    monkeypatch.setattr(get_settings(), "ai_vehicle_rerank_timeout_seconds", 0.12)
    service._runtime_config_service.get.return_value = {
        "provider": "groq", "model": "test", "timeoutSeconds": 30,
        "apiKeys": [{"id": i, "apiKey": f"test-{i}"} for i in range(5)],
    }
    selected = VehicleSearchItem(vehicle_id=2, rank=1, match_score=.9, vector_score=.8,
                                reason="Suitable", vehicle={})

    async def healthy(*args):
        await asyncio.sleep(0.05)
        return [selected]

    service._rerank_with_llm.side_effect = healthy
    result = await service.rerank(rerank_request("Comfortable family trip"))
    assert result == [selected]
    assert service.last_mode == "llm"
    service._rerank_with_llm.assert_awaited_once()


@pytest.mark.anyio
async def test_rerank_timeout_advances_to_a_backup_with_a_fresh_attempt_limit(monkeypatch):
    service = rerank_service(monkeypatch, "llm")
    monkeypatch.setattr(get_settings(), "ai_vehicle_rerank_timeout_seconds", 0.08)
    service._runtime_config_service.get.return_value = {
        "provider": "groq", "model": "test", "timeoutSeconds": 30,
        "apiKeys": [{"id": 1, "apiKey": "slow"}, {"id": 2, "apiKey": "healthy"}],
    }
    selected = VehicleSearchItem(vehicle_id=2, rank=1, match_score=.9, vector_score=.8,
                                reason="Suitable", vehicle={})

    async def respond(request, config):
        await asyncio.sleep(1 if config["providerKeyId"] == 1 else 0.04)
        return [selected]

    service._rerank_with_llm.side_effect = respond
    result = await service.rerank(rerank_request("Comfortable family trip"))
    assert result == [selected]
    assert service.last_mode == "llm"
    assert service.last_runtime_config["providerKeyId"] == 2
    assert service._rerank_with_llm.await_count == 2


@pytest.mark.anyio
async def test_llm_mode_restores_old_rerank_routing(monkeypatch):
    service = rerank_service(monkeypatch, "llm")
    await service.rerank(rerank_request())
    service._rerank_with_llm.assert_awaited_once()


@pytest.mark.anyio
async def test_empty_results_do_not_call_llm(monkeypatch):
    service = rerank_service(monkeypatch)
    request = rerank_request()
    request.candidates = []
    assert await service.rerank(request) == []
    service._runtime_config_service.get.assert_not_awaited()
    service._rerank_with_llm.assert_not_awaited()
