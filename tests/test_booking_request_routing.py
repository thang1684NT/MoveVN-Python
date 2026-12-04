import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from app.schemas.assistant import Plan, PlanRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantService


def test_booking_request_cannot_fall_through_to_policy_without_a_vehicle_lookup():
    with pytest.raises(ValidationError, match="Booking request requires"):
        Plan.model_validate({"query": "book car", "intent": "BOOKING_REQUEST", "tools": []})


@pytest.mark.parametrize("name", ["Lexus NX", "Toyota Vios", "VinFast VF 9", "BMW 320i", "Honda Air Blade"])
def test_booking_plan_repair_retains_the_selected_catalog_vehicle(name):
    provider = AsyncMock()
    invalid = {"query": name, "intent": "BOOKING_REQUEST", "tools": []}
    valid = {**invalid, "policyQuery": None, "tools": [{"name": "vehicles.detail", "arguments": {"id": 42}}]}
    provider.chat_completion_result.side_effect = [ChatCompletionResult(json.dumps(invalid)), ChatCompletionResult(json.dumps(valid))]
    service = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "test-only"})
    request = PlanRequest.model_validate({"history": [{"role": "user", "content": f"tôi đặt chiếc {name} vào hôm nay"}], "state": {"focusVehicleId": 42}})
    plan = asyncio.run(service.plan(request))
    assert plan.intent == "BOOKING_REQUEST"
    assert plan.tools[0].arguments == {"id": 42}
    assert plan.policy_query is None
    assert provider.chat_completion_result.await_count == 2


def test_persistent_vehicle_and_partial_schedule_survive_a_long_history_window():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps({"query": "selected vehicle", "intent": "VEHICLE_DETAIL", "tools": [{"name": "vehicles.detail", "arguments": {"id": 42}}]}))
    service = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "test-only"})
    state = {"selectedVehicle": {"id": 42, "name": "Lexus NX"}, "focusVehicleId": 42,
             "bookingProgress": {"vehicleId": 42, "pickupDate": "2090-01-01", "returnDate": "2090-01-03", "pickupTime": "12:00"}}
    history = [{"role": "user", "content": "earlier unrelated question " + str(index)} for index in range(20)]
    history.append({"role": "user", "content": "Cái xe tôi chọn thì sao?"})
    plan = asyncio.run(service.plan(PlanRequest.model_validate({"history": history, "state": state})))
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["state"]["selectedVehicle"] == state["selectedVehicle"]
    assert context["state"]["bookingProgress"] == state["bookingProgress"]
    assert len(context["history"]) <= 7
    assert plan.tools[0].arguments["id"] == 42
