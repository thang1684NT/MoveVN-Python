from fastapi import APIRouter, Depends, HTTPException

from app.core.config import get_settings
from app.core.security import verify_internal_api_key
from app.api.assistant import AssistantSearchRoute
from app.schemas.ai import (
    EmbedRequest,
    EmbedResponse,
    ModelTestRequest,
    ModelTestResponse,
    QueryParseRequest,
    ParsedVehicleQuery,
    VehicleDescriptionSuggestionRequest,
    VehicleDescriptionSuggestionResponse,
    VehicleBatchReindexRequest,
    VehicleBatchReindexResponse,
    VehicleReindexResponse,
    VehicleRerankRequest,
    VehicleSearchItem,
    VehicleSearchRequest,
    VehicleSearchResponse,
)
from app.services.ai_search_service import AiSearchService
from app.services.vehicle_description_service import (
    AiGenerationError,
    AiRuntimeConfigurationError,
    VehicleDescriptionService,
)

router = APIRouter(
    prefix="/ai",
    tags=["ai-search"],
    route_class=AssistantSearchRoute,
    dependencies=[Depends(verify_internal_api_key)],
)


@router.post("/search/vehicles", response_model=VehicleSearchResponse)
async def search_vehicles(request: VehicleSearchRequest) -> VehicleSearchResponse:
    service = AiSearchService()
    try:
        return await service.search_vehicles(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="AI_SEARCH_INVALID_FILTER") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI vehicle search failed: {exc}") from exc


@router.post("/query/parse", response_model=ParsedVehicleQuery)
async def parse_query(request: QueryParseRequest) -> ParsedVehicleQuery:
    service = AiSearchService()
    return await service.parse_query(request.query)


@router.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest) -> EmbedResponse:
    service = AiSearchService()
    return await service.embed(request.text, request.model)


@router.post("/rerank/vehicles", response_model=list[VehicleSearchItem])
async def rerank_vehicles(request: VehicleRerankRequest) -> list[VehicleSearchItem]:
    service = AiSearchService()
    return await service.rerank(request)


@router.post("/vehicles/description-suggestion", response_model=VehicleDescriptionSuggestionResponse)
async def generate_vehicle_description(
    request: VehicleDescriptionSuggestionRequest,
) -> VehicleDescriptionSuggestionResponse:
    service = VehicleDescriptionService()
    try:
        return await service.generate(request)
    except AiRuntimeConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AiGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/vehicles/{vehicle_id}/reindex", response_model=VehicleReindexResponse)
async def reindex_vehicle(vehicle_id: int) -> VehicleReindexResponse:
    service = AiSearchService()
    return await service.reindex_vehicle(vehicle_id)


@router.post("/vehicles/reindex-batch", response_model=VehicleBatchReindexResponse)
async def reindex_vehicles(request: VehicleBatchReindexRequest) -> VehicleBatchReindexResponse:
    service = AiSearchService()
    return await service.reindex_vehicles(request)


@router.post("/admin/models/test", response_model=ModelTestResponse)
async def test_model(request: ModelTestRequest) -> ModelTestResponse:
    service = AiSearchService()
    return await service.test_model(request)


@router.get("/admin/health")
async def ai_health() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.service_name,
        "version": settings.service_version,
    }
