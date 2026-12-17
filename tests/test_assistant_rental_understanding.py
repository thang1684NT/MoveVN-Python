"""Semantic proposal boundary, not a substitute for model-quality evaluation."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.schemas.assistant import Plan, PlanRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantService


def request(text="Tạo lịch đặt xe 8h 6/12 tới 8h 7/12"):
    return PlanRequest(history=[{"role": "user", "content": text, "receivedAt": "2026-12-05T18:30:00Z"}],
                       state={"focusVehicleId": 24, "selectedVehicle": {"id": 24, "name": "Lexus NX"},
                              "bookingProgress": {"vehicleId": 24, "pickupDate": "2026-12-06"}})


def plan(req, **slots):
    return {"query": req.history[-1].content, "intent": "BOOKING_REQUEST",
            "tools": [{"name": "vehicles.detail", "arguments": {"id": 24}}],
            "rentalUpdate": {key: {"value": value, "evidence": req.history[-1].content} for key, value in slots.items()}}


def test_planner_understands_dates_in_the_existing_call_and_uses_accepted_vietnam_date():
    req = request()
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps(plan(req,
        pickupDate="2026-12-06", returnDate="2026-12-07", pickupTime="08:00", returnTime="08:00")))
    service = AssistantService(provider=provider, runtime_config={"provider": "cerebras", "model": "gpt-oss-120b",
        "apiKey": "test-only", "baseUrl": "https://cerebras.test/v1", "timeoutSeconds": 30})
    result = asyncio.run(service.plan(req))
    assert provider.chat_completion_result.await_count == 1
    assert result.rental_update.return_time.value == "08:00"
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["CURRENT_DATE"] == "2026-12-06"  # Vietnam is already past midnight.
    assert context["state"]["bookingProgress"]["pickupDate"] == "2026-12-06"


def test_sparse_proposal_preserves_omitted_slots_and_allows_an_evidenced_clear():
    req = request("bỏ giờ trả, để tôi chọn lại")
    result = Plan.model_validate(plan(req, returnTime=None), context={"request": req})
    assert result.rental_update.model_fields_set == {"return_time"}
    assert result.rental_update.return_time.value is None


def test_understood_clock_continues_the_known_booking_when_the_model_omits_tool_routing():
    req = request("8h đi")
    payload = plan(req, returnTime="08:00") | {"tools": [], "intent": None}
    result = Plan.model_validate(payload, context={"request": req})
    assert result.intent == "BOOKING_REQUEST"
    assert result.tools[0].name == "vehicles.detail"
    assert result.tools[0].arguments == {"id": 24}
    payload["policyQuery"] = "giấy tờ cần để thuê xe"
    assert Plan.model_validate(payload, context={"request": req}).tools == []


def test_pending_clock_is_exposed_without_requiring_the_model_to_reconstruct_the_old_question():
    req = request("8h đi")
    req.state["bookingProgress"].update(returnDate="2026-12-07", pickupTime="08:00")
    context = AssistantService._history_context(req)
    assert context["rentalContext"]["pendingField"] == "returnTime"
    assert context["rentalContext"]["selectedVehicleId"] == 24


@pytest.mark.parametrize("field,value", [("pickupDate", "2026-02-30"), ("returnDate", "6/12"),
    ("pickupTime", "08:07:00"), ("returnTime", "25:00"), ("pickupMode", "default")])
def test_invalid_normalized_values_fail_before_crossing_the_internal_boundary(field, value):
    req = request()
    with pytest.raises(ValidationError):
        Plan.model_validate(plan(req, **{field: value}), context={"request": req})


def test_prior_history_cannot_supply_evidence_for_a_new_slot_change():
    req = request("xe này cần bằng gì")
    payload = plan(req, pickupDate="2026-12-06")
    payload["rentalUpdate"]["pickupDate"]["evidence"] = "nhận xe ngày 6/12"
    with pytest.raises(ValidationError):
        Plan.model_validate(payload, context={"request": req})


def test_delivery_address_and_promo_are_sparse_text_proposals_without_model_coordinates():
    req = request("giao ở 72 Núi Thành, Hòa Cường, Đà Nẵng, dùng mã FAMILY10")
    result = Plan.model_validate(plan(req, pickupAddress="72 Núi Thành, Hòa Cường, Đà Nẵng", pickupMode="delivery", promoCode="FAMILY10"), context={"request": req})
    assert result.rental_update.pickup_address.value == "72 Núi Thành, Hòa Cường, Đà Nẵng"
    assert result.rental_update.promo_code.value == "FAMILY10"
    payload = plan(req, pickupLatitude="16.1")
    with pytest.raises(ValidationError):
        Plan.model_validate(payload, context={"request": req})


def test_location_confirmation_is_known_after_a_policy_detour_but_addresses_stay_out_of_compacted_state():
    req = request("đổi giờ trả thành 10h")
    req.state["bookingProgress"].update(pickupAddress="72 Núi Thành", pickupLatitude=16.1, pickupLongitude=108.2)
    context = AssistantService._history_context(req)
    assert context["rentalContext"]["pickupLocationConfirmed"] is True
    assert "pickupAddress" not in context["state"]["bookingProgress"]


def test_continuing_a_confirmed_address_requires_a_real_plan_decision_without_rewriting_the_trip():
    req = request("Tiếp tục đặt xe với địa chỉ vừa xác nhận")
    req.state["bookingProgress"].update(pickupAddress="72 Núi Thành", pickupLatitude=16.1, pickupLongitude=108.2)
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [
        ChatCompletionResult(json.dumps({"query": req.history[-1].content, "tools": [], "intent": None})),
        ChatCompletionResult(json.dumps({"query": req.history[-1].content, "intent": "BOOKING_REQUEST",
            "tools": [{"name": "vehicles.detail", "arguments": {"id": 24}}]})),
    ]
    service = AssistantService(provider=provider, runtime_config={"provider": "cerebras", "model": "gpt-oss-120b",
        "apiKey": "test-only", "baseUrl": "https://cerebras.test/v1", "timeoutSeconds": 30})
    result = asyncio.run(service.plan(req))
    assert provider.chat_completion_result.await_count == 2
    assert result.intent == "BOOKING_REQUEST" and result.tools[0].arguments == {"id": 24}
    assert result.rental_update is None
    assert req.state["bookingProgress"]["pickupLatitude"] == 16.1
