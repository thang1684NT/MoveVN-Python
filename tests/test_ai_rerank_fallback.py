import json
from unittest.mock import AsyncMock

import pytest

from app.core.config import get_settings
from app.schemas.ai import ParsedVehicleQuery, VehicleRerankRequest
from app.services.vehicle_rerank_service import VehicleRerankService


class EmptyLlmRerankService(VehicleRerankService):
    async def _rerank_with_llm(self, request, runtime_config=None):  # type: ignore[override]
        return []


@pytest.mark.anyio
async def test_rerank_falls_back_when_llm_returns_empty(monkeypatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_vehicle_reranker_provider", "groq")

    result = await EmptyLlmRerankService().rerank(
        VehicleRerankRequest(
            query="xe dep",
            parsed=ParsedVehicleQuery(filters={}, semantic_query="xe dep"),
            candidates=[
                {
                    "vehicle_id": 1,
                    "vector_score": 0.8,
                    "vehicle": {"brand_name": "Toyota", "features": []},
                }
            ],
            limit=10,
        )
    )

    assert len(result) == 1
    assert result[0].vehicle_id == 1


@pytest.mark.anyio
async def test_llm_rerank_omits_display_fields_but_keeps_full_vehicle(monkeypatch) -> None:
    service = VehicleRerankService()
    completion = AsyncMock(return_value='{"selected":[{"vehicle_id":1,"rank":1,"match_score":0.9,"reason":"Phu hop"}]}')
    monkeypatch.setattr(service._provider_service, "chat_completion", completion)
    vehicle = {
        "brand_name": "Toyota",
        "description": "SUV rong rai",
        "province": "Da Nang",
        "featured_image": "https://example.com/car.jpg",
        "address": "504 Nui Thanh",
        "deposit_percent": 20,
    }

    result = await service._rerank_with_llm(
        VehicleRerankRequest(
            query="xe rong rai",
            parsed=ParsedVehicleQuery(filters={}, semantic_query="xe rong rai"),
            candidates=[{"vehicle_id": 1, "vector_score": 0.8, "vehicle": vehicle}],
            limit=20,
        ),
        runtime_config={"provider": "groq", "model": "test-model"},
    )

    sent = json.loads(completion.call_args.kwargs["messages"][1]["content"])
    sent_vehicle = sent["candidates"][0]["vehicle"]
    assert sent["limit"] == 20
    assert sent_vehicle == {
        "brand_name": "Toyota",
        "description": "SUV rong rai",
        "province": "Da Nang",
    }
    assert result is not None
    assert result[0].vehicle == vehicle
