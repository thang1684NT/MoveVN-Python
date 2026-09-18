import pytest

from app.schemas.ai import ParsedVehicleQuery, VehicleRerankRequest
from app.services import ai_search_service
from app.services.ai_search_service import AiSearchService


class EmptyLlmRerankService(AiSearchService):
    async def _rerank_with_llm(self, request, runtime_config=None):  # type: ignore[override]
        return []


@pytest.mark.anyio
async def test_rerank_falls_back_when_llm_returns_empty(monkeypatch) -> None:
    settings = ai_search_service.get_settings()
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
