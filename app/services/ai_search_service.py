from __future__ import annotations

from typing import Any
import json
import logging
import time
import uuid

from app.core.config import get_settings
from app.schemas.ai import (
    EmbedResponse,
    ModelTestRequest,
    ModelTestResponse,
    ParsedVehicleQuery,
    VehicleBatchReindexRequest,
    VehicleBatchReindexResponse,
    VehicleReindexResponse,
    VehicleRerankRequest,
    VehicleSearchItem,
    VehicleSearchRequest,
    VehicleSearchResponse,
)
from app.services.ai_model_test_service import AiModelTestService
from app.services.ai_provider_service import AiProviderService
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.vehicle_query_parser_service import VehicleQueryParserService
from app.services.vehicle_rerank_service import VehicleRerankService
from app.services.vehicle_search_repository import SearchCandidate, VehicleSearchRepository
from app.services.vehicle_filter_values import normalize_filters

logger = logging.getLogger(__name__)


async def _measure(stage, operation, timings):
    started = time.perf_counter()
    try:
        return await operation
    finally:
        timings[stage] = round((time.perf_counter() - started) * 1000, 2)


class AiSearchService:
    """Facade that coordinates the independent vehicle AI search components."""

    def __init__(
        self,
        runtime_config_service: AiRuntimeConfigService | None = None,
        provider_service: AiProviderService | None = None,
        query_parser_service: VehicleQueryParserService | None = None,
        embedding_service: VehicleEmbeddingService | None = None,
        rerank_service: VehicleRerankService | None = None,
        search_repository: VehicleSearchRepository | None = None,
        model_test_service: AiModelTestService | None = None,
    ) -> None:
        self._runtime_config_service = runtime_config_service or AiRuntimeConfigService()
        self._provider_service = provider_service or AiProviderService()
        self._query_parser_service = query_parser_service or VehicleQueryParserService(
            self._runtime_config_service,
            self._provider_service,
        )
        self._embedding_service = embedding_service or VehicleEmbeddingService(
            self._runtime_config_service,
            self._provider_service,
        )
        self._rerank_service = rerank_service or VehicleRerankService(
            self._runtime_config_service,
            self._provider_service,
        )
        self._search_repository = search_repository or VehicleSearchRepository()
        self._model_test_service = model_test_service or AiModelTestService(self._provider_service)

    async def search_vehicles(self, request: VehicleSearchRequest) -> VehicleSearchResponse:
        request_id = uuid.uuid4().hex
        timings = {}
        started = time.perf_counter()
        status = "failed"
        try:
            result = await self._search_vehicles_measured(request, timings)
            status = "success"
            result.provider_trace["request_id"] = request_id
            result.provider_trace["timings_ms"] = json.dumps(timings)
            return result
        finally:
            logger.info("vehicle_search_timing %s", json.dumps({
                "request_id": request_id, "status": status, "stages_ms": timings,
                "rerank_mode": self._rerank_service.last_mode,
                "embedding_cache": self._embedding_service.last_cache_status,
                "total_ms": round((time.perf_counter() - started) * 1000, 2),
            }))

    async def _search_vehicles_measured(self, request, timings) -> VehicleSearchResponse:
        settings = get_settings()
        parsed = request.parsed or await _measure("parse", self.parse_query(request.query), timings)
        parsed = parsed.model_copy(update={"filters": normalize_filters(parsed.filters)})
        embedding = await _measure("embedding", self.embed(parsed.semantic_query), timings)
        candidates, search_trace = await _measure("database", self._search_candidates(
            request,
            parsed,
            embedding.embedding,
            embedding.model,
        ), timings)
        reranked = await _measure("rerank", self.rerank(
            VehicleRerankRequest(
                query=request.query,
                parsed=parsed,
                candidates=[
                    {
                        "vehicle_id": candidate.vehicle_id,
                        "vector_score": candidate.vector_score,
                        "vehicle": candidate.vehicle,
                    }
                    for candidate in candidates
                ],
                limit=request.limit,
            )
        ), timings)
        # Report the exact config used by each stage, without additional HTTP lookups.
        # In particular, a failed config lookup must not be retried just to label a trace.
        query_parser_config = None if request.parsed else self._query_parser_service.last_runtime_config
        embedding_config = self._embedding_service.last_runtime_config
        reranker_config = self._rerank_service.last_runtime_config

        return VehicleSearchResponse(
            parsed=parsed,
            items=reranked,
            provider_trace={
                "query_parser": (
                    "provided"
                    if request.parsed
                    else self._format_runtime_trace(
                        "query_parser",
                        query_parser_config,
                        f"{settings.ai_query_parser_provider}:{settings.ai_query_parser_model}",
                    )
                ),
                "embedding": self._format_runtime_trace(
                    "embedding",
                    embedding_config,
                    f"{settings.ai_embedding_provider}:{embedding.model}",
                ),
                "embedding_cache": self._embedding_service.last_cache_status,
                "vehicle_search": search_trace,
                "rerank_mode": self._rerank_service.last_mode,
                "vehicle_reranker": self._format_runtime_trace(
                    "vehicle_reranker",
                    reranker_config,
                    f"{settings.ai_vehicle_reranker_provider}:{settings.ai_vehicle_reranker_model}",
                ),
            },
        )

    async def parse_query(self, query: str) -> ParsedVehicleQuery:
        return await self._query_parser_service.parse(query)

    async def embed(self, text: str, model: str | None = None) -> EmbedResponse:
        return await self._embedding_service.embed(text, model)

    async def rerank(self, request: VehicleRerankRequest) -> list[VehicleSearchItem]:
        return await self._rerank_service.rerank(request)

    async def test_model(self, request: ModelTestRequest) -> ModelTestResponse:
        return await self._model_test_service.test(request)

    async def reindex_vehicle(self, vehicle_id: int) -> VehicleReindexResponse:
        return await self._embedding_service.reindex_vehicle(vehicle_id)

    async def reindex_vehicles(
        self,
        request: VehicleBatchReindexRequest,
    ) -> VehicleBatchReindexResponse:
        return await self._embedding_service.reindex_vehicles(request)

    async def _get_runtime_config(self, task_code: str) -> dict[str, Any] | None:
        return await self._runtime_config_service.get(task_code)

    @staticmethod
    def _format_runtime_trace(
        task_code: str,
        runtime_config: dict[str, Any] | None,
        fallback: str,
    ) -> str:
        return AiRuntimeConfigService.format_trace(task_code, runtime_config, fallback)

    async def _search_candidates(
        self,
        request: VehicleSearchRequest,
        parsed: ParsedVehicleQuery,
        embedding: list[float],
        embedding_model: str,
    ) -> tuple[list[SearchCandidate], str]:
        return await self._search_repository.search_candidates(
            request,
            parsed,
            embedding,
            embedding_model,
        )
