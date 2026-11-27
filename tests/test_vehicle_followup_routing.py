import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.schemas.assistant import Plan, PlanRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantService
from scripts.check_vehicle_followup_routing import CASES, request_for


def test_declared_search_intent_cannot_silently_fall_through_to_policy():
    with pytest.raises(ValidationError, match="Vehicle search intent requires"):
        Plan.model_validate({"query": "xe rộng rãi", "intent": "VEHICLE_SEARCH", "tools": []})


def test_bad_search_plan_is_repaired_with_the_same_dialogue_and_filters():
    provider = AsyncMock()
    invalid = {"query": "xe rộng rãi", "intent": "VEHICLE_SEARCH", "tools": []}
    valid = {**invalid, "policyQuery": None, "tools": [{"name": "vehicles.search", "arguments": {"type": "Car"}}]}
    provider.chat_completion_result.side_effect = [ChatCompletionResult(json.dumps(invalid)), ChatCompletionResult(json.dumps(valid))]
    service = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "test-only"})
    case = json.loads(CASES.read_text(encoding="utf-8"))[0]
    result = asyncio.run(service.plan(request_for(case)))
    assert result.tools[0].name == "vehicles.search"
    assert result.policy_query is None
    calls = provider.chat_completion_result.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["messages"][:2] == calls[1].kwargs["messages"][:2]
    context = json.loads(calls[1].kwargs["messages"][1]["content"])
    assert context["history"][-1]["content"] == case["message"]
    assert context["state"]["activeFilters"]["type"] == "Car"
    assert "MISSING_CATALOG_LOOKUP" in calls[1].kwargs["messages"][-1]["content"]


def test_a_real_policy_question_can_still_use_policy_only_routing():
    plan = Plan.model_validate({"query": "giấy tờ thuê xe", "policyQuery": "giấy tờ thuê xe", "tools": []})
    assert plan.tools == []
    assert plan.policy_query


def seat_plan():
    return {"query": "car", "intent": "VEHICLE_SEARCH", "tools": [
        {"name": "vehicles.search", "arguments": {"type": "Car", "seatCount": "7"}}]}


def test_seat_counts_in_displayed_cars_do_not_become_customer_constraints():
    case = json.loads(CASES.read_text(encoding="utf-8"))[0]
    request = request_for(case)
    with pytest.raises(ValidationError, match="Unproven seat count"):
        Plan.model_validate(seat_plan(), context={"request": request})


@pytest.mark.parametrize("message", ["xe 7 chỗ", "xe bảy chỗ", "seven seats", "7-seater car"])
def test_explicit_seat_requirements_are_still_allowed(message):
    request = PlanRequest(history=[{"role": "user", "content": message}])
    assert Plan.model_validate(seat_plan(), context={"request": request}).tools[0].arguments["seatCount"] == "7"


def test_existing_seat_filter_survives_a_spaciousness_followup():
    request = PlanRequest(history=[{"role": "user", "content": "rộng rãi hơn"}], state={"activeFilters": {"seatsMin": 7}})
    assert Plan.model_validate(seat_plan(), context={"request": request}).tools[0].arguments["seatCount"] == "7"
