from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class VehicleSearchFilters(BaseModel):
    pickup_city: str | None = None
    province: str | None = None
    district: str | None = None
    from_date: datetime | None = None
    to_date: datetime | None = None
    customer_lat: float | None = None
    customer_lng: float | None = None
    radius_km: float | None = None


class VehicleSearchRequest(BaseModel):
    user_id: int | None = None
    query: str
    filters: VehicleSearchFilters = Field(default_factory=VehicleSearchFilters)
    parsed: "ParsedVehicleQuery | None" = None
    limit: int = Field(default=10, ge=1, le=50)


class ParsedVehicleQuery(BaseModel):
    filters: dict[str, Any] = Field(default_factory=dict)
    semantic_query: str


class VehicleSearchItem(BaseModel):
    vehicle_id: int
    rank: int
    match_score: float
    vector_score: float | None = None
    reason: str
    vehicle: dict[str, Any] = Field(default_factory=dict)


class VehicleSearchResponse(BaseModel):
    parsed: ParsedVehicleQuery
    items: list[VehicleSearchItem]
    provider_trace: dict[str, str | None] = Field(default_factory=dict)


class QueryParseRequest(BaseModel):
    query: str


class EmbedRequest(BaseModel):
    text: str
    model: str | None = None


class EmbedResponse(BaseModel):
    model: str
    dimension: int
    embedding: list[float]


class VehicleRerankRequest(BaseModel):
    query: str
    parsed: ParsedVehicleQuery
    candidates: list[dict[str, Any]]
    limit: int = Field(default=10, ge=1, le=50)


class VehicleDescriptionSuggestionRequest(BaseModel):
    brand_name: str = Field(min_length=1, max_length=100)
    model_name: str = Field(min_length=1, max_length=150)
    variant_name: str | None = Field(default=None, max_length=150)
    vehicle_type: str = Field(min_length=1, max_length=50)
    year: int = Field(ge=1900, le=2100)
    odometer_km: int | None = Field(default=None, ge=0)
    seat_count: int | None = Field(default=None, ge=1)
    transmission: str | None = Field(default=None, max_length=50)
    fuel_type: str | None = Field(default=None, max_length=50)
    body_type: str | None = Field(default=None, max_length=50)
    bike_type: str | None = Field(default=None, max_length=50)
    engine_capacity: str | None = Field(default=None, max_length=50)
    features: list[str] = Field(default_factory=list, max_length=30)
    address: str | None = Field(default=None, max_length=500)
    area_name: str | None = Field(default=None, max_length=250)
    existing_description: str | None = Field(default=None, max_length=2000)


class VehicleDescriptionSuggestionResponse(BaseModel):
    description: str = Field(min_length=1, max_length=1500)


class ModelTestRequest(BaseModel):
    runtime_config: dict | None = None
    simulate_primary_failure: bool = False
    output_schema: str | None = None
    timeout_seconds: int = 30
    system_prompt: str | None = None
    user_prompt_template: str | None = None
    purpose: str
    provider: str
    model: str
    prompt: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    stop_sequences: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class ModelTestResponse(BaseModel):
    ok: bool
    purpose: str
    provider: str
    model: str
    latency_ms: int
    message: str


class VehicleReindexResponse(BaseModel):
    ok: bool
    vehicle_id: int
    embedding_model: str
    content_hash: str | None = None
    message: str


class VehicleBatchReindexRequest(BaseModel):
    vehicle_ids: list[int] = Field(default_factory=list)
    limit: int = Field(default=100, ge=1, le=500)
    offset: int = Field(default=0, ge=0)
    include_all_statuses: bool = False
    status: str | None = "Approved"


class VehicleBatchReindexResponse(BaseModel):
    total: int
    indexed: int
    failed: int
    items: list[VehicleReindexResponse]
