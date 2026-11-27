from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.services.vehicle_filter_values import normalize_filters, category_mentions
from app.services.vehicle_search_repository import VehicleSearchRepository
from app.services.vehicle_rerank_service import VehicleRerankService
from app.schemas.ai import VehicleSearchRequest, ParsedVehicleQuery, VehicleRerankRequest


@pytest.mark.parametrize("field,raw,expected", [
    ("vehicleType", " XE Ô TÔ ", "Car"),
    ("fuel_type", "XĂNG", "Gasoline"),
    ("fuelType", "EV", "Electric"),
    ("fuel_type", "PLUG_IN_HYBRID", "Plug-in Hybrid"),
    ("transmission", "số tự động", "Automatic,CVT,DCT"),
    ("transmission", "cvt", "CVT"),
    ("transmission", "MT", "Manual"),
    ("bodyType", " mpv / minivan ", "MPV/Minivan"),
    ("body_type", "bán tải", "Pickup"),
    ("fuel_type", "petrol,EV,gasoline", "Gasoline,Electric"),
])
def test_aliases_use_catalog_values_including_camelcase_fields(field, raw, expected):
    values = normalize_filters({field: raw})
    assert list(values.values()) == [expected]


@pytest.mark.parametrize("filters", [
    {"fuel_type": "solar"}, {"transmission": "space drive"}, {"body_type": "spacious"},
    {"seat_count": 0}, {"seats_min": 99}, {"price_max": -1}, {"price_max": "NaN"},
    {"price_min": 900000, "price_max": 500000}, {"unknown_hard_filter": "whatever"},
    {"start_date": "tomorrow"}, {"start_date": "2026-12-04", "end_date": "2026-12-03"},
    {"seat_count": 5, "seats_min": 7},
])
def test_invalid_constraints_are_not_empty_vehicle_results(filters):
    with pytest.raises(ValueError):
        normalize_filters(filters)


def test_exact_seats_and_minimum_seats_keep_different_meanings():
    assert normalize_filters({"seatCount": "5 chỗ"}) == {"seat_count": 5}
    assert normalize_filters({"seat_count": ">= 5 seats"}) == {"seats_min": 5}


def test_field_evidence_respects_negation_longest_alias_and_english_prepositions():
    assert category_mentions("SUV chạy dầu", "fuel_type") == {"Diesel"}
    assert category_mentions("hybrid sạc điện", "fuel_type") == {"Plug-in Hybrid"}
    assert category_mentions("không xe điện, chọn xăng", "fuel_type") == {"Gasoline"}
    assert category_mentions("find a car at Da Nang", "transmission") == set()


def test_planner_cannot_substitute_gasoline_for_an_explicit_diesel_request():
    from app.schemas.assistant import Plan, PlanRequest
    from pydantic import ValidationError
    request = PlanRequest(history=[{"role": "user", "content": "tôi muốn SUV chạy dầu"}])
    payload = {"query": "SUV", "tools": [{"name": "vehicles.search", "arguments": {
        "type": "Car", "bodyType": "SUV", "fuelType": "Gasoline"}}]}
    with pytest.raises(ValidationError, match="Catalog filter disagrees"):
        Plan.model_validate(payload, context={"request": request})
    payload["tools"][0]["arguments"]["fuelType"] = "Diesel"
    assert Plan.model_validate(payload, context={"request": request}).tools[0].arguments["fuelType"] == "Diesel"


def test_novel_wording_is_not_rejected_just_for_being_outside_the_alias_list():
    from app.schemas.assistant import Plan, PlanRequest
    request = PlanRequest(history=[{"role": "user", "content": "gợi ý ô tô chạy bằng pin"}])
    plan = Plan.model_validate({"query": "ô tô chạy bằng pin", "tools": [{"name": "vehicles.search", "arguments": {
        "type": "Car", "fuelType": "Electric"}}]}, context={"request": request})
    assert plan.tools[0].name == "vehicles.search"


@pytest.mark.anyio
async def test_vector_repository_enforces_exact_seats_body_and_transmission_sets(monkeypatch):
    import app.services.vehicle_search_repository as module
    connection = AsyncMock()
    connection.fetch.return_value = []
    monkeypatch.setattr(module, "get_db_dsn", lambda: ("test", None))
    monkeypatch.setattr(module.asyncpg, "connect", AsyncMock(return_value=connection))
    filters = {"seat_count": 5, "fuel_type": "petrol", "transmission": "automatic", "body_type": "suv"}
    await VehicleSearchRepository().search_candidates(VehicleSearchRequest(query="family car"),
        ParsedVehicleQuery(filters=filters, semantic_query="family car"), [1, 0], "test-model")
    query, *args = connection.fetch.call_args.args
    assert "vmv.seat_count =" in query
    assert "vmv.body_type = ANY" in query
    assert ["Gasoline"] in args
    assert ["Automatic", "CVT", "DCT"] in args
    assert ["SUV"] in args
    connection.close.assert_awaited_once()


@pytest.mark.anyio
async def test_llm_reranker_never_receives_candidates_violating_hard_filters(monkeypatch):
    from app.core.config import get_settings
    monkeypatch.setattr(get_settings(), "ai_vehicle_rerank_mode", "llm")
    service = VehicleRerankService()
    service._runtime_config_service.get = AsyncMock(return_value={"provider": "groq"})
    service._rerank_with_llm = AsyncMock(return_value=[])
    request = VehicleRerankRequest(query="comfortable SUV",
        parsed=ParsedVehicleQuery(semantic_query="comfortable SUV", filters={"seat_count": 5, "fuel_type": "electric", "transmission": "cvt"}),
        candidates=[
            {"vehicle_id": 1, "vehicle": {"seat_count": 5, "fuel_type": "Electric", "transmission": "CVT"}},
            {"vehicle_id": 2, "vehicle": {"seat_count": 7, "fuel_type": "Electric", "transmission": "CVT"}},
            {"vehicle_id": 3, "vehicle": {"seat_count": 5, "fuel_type": "Gasoline", "transmission": "CVT"}},
            {"vehicle_id": 4, "vehicle": {"seat_count": 5, "fuel_type": "Electric", "transmission": "Automatic"}},
        ])
    result = await service.rerank(request)
    sent = service._rerank_with_llm.call_args.args[0]
    assert [row["vehicle_id"] for row in sent.candidates] == [1]
    assert [row.vehicle_id for row in result] == [1]


def test_invalid_filter_http_response_is_actionable_not_a_500(monkeypatch):
    from app.api import ai
    from app.core.security import verify_internal_api_key
    service = SimpleNamespace(search_vehicles=AsyncMock(side_effect=ValueError("bad category")))
    monkeypatch.setattr(ai, "AiSearchService", lambda: service)
    app = FastAPI()
    app.include_router(ai.router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    with TestClient(app) as client:
        response = client.post("/ai/search/vehicles", json={"query": "test"})
    assert response.status_code == 422
    assert response.json()["detail"] == "AI_SEARCH_INVALID_FILTER"
