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
    assert context["rentalContext"] == {"pendingField": "returnTime", "selectedVehicleId": 24}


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
