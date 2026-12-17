"""Planner boundary regressions. Mocks do not measure model language quality.

Run scripts/evaluate_nlu.py for live Vietnamese semantic evaluations.
"""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from app.schemas.assistant import PlanRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantService


def planner(payload):
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps(payload))
    return AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "m", "apiKey": "test"}), provider


@pytest.mark.parametrize("question", [
    "thuê xe cần mang gì", "mai còn xe ko", "không cần mã giảm giá", "đổi ngày 8",
    "tôi không muốn thuê xe nữa", "xe có giao tới nhà ko", "6-8/10", "7 chỗ thì sao",
])
def test_keywords_do_not_override_semantic_plan_or_invent_dates(question):
    assistant, _ = planner({"query": "clarification", "tools": []})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": question}])))
    assert result.tools == []


@pytest.mark.parametrize("name,vehicle_type", [("Mazda 3", "Car"), ("Honda Air Blade", "Motorbike"), ("Honda", None)])
def test_browse_named_vehicle_preserves_semantic_class_without_dates_or_raw_sentence_backfill(name, vehicle_type):
    arguments = {"keyword": name}
    if vehicle_type:
        arguments["type"] = vehicle_type
    assistant, _ = planner({"query": name, "tools": [{"name": "vehicles.search", "arguments": arguments}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": f"có {name} ko"}])))
    assert result.tools[0].arguments == arguments


def test_partial_date_is_not_fabricated_by_fallback():
    assistant, _ = planner({"query": "xe tự lái ngày mai", "tools": [
        {"name": "vehicles.search", "arguments": {}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "mai còn xe ko"}])))
    # No date or class was supplied by the semantic planner. Cars and motorbikes
    # are both supported, so an ambiguous request must leave both options open.
    assert result.tools[0].arguments == {}


def test_mixed_request_keeps_both_semantic_policy_query_and_vehicle_lookup():
    assistant, _ = planner({"query": "Mazda 3", "policyQuery": "giấy tờ thuê ô tô tự lái",
                            "tools": [{"name": "vehicles.search", "arguments": {"keyword": "Mazda 3"}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "có mazda3 ko và cần mang gì"}])))
    assert result.policy_query == "giấy tờ thuê ô tô tự lái"
    assert result.tools[0].name == "vehicles.search"


def test_context_and_semantic_date_edit_are_preserved():
    history = [{"role": "user", "content": "6/10 tới 8/10 xe 5 chỗ tự động"},
               {"role": "assistant", "content": "Đã tìm thấy xe."},
               {"role": "user", "content": "7 chỗ thì sao"}]
    expected = {"startDate": "2026-10-06T08:00:00+07:00", "endDate": "2026-10-08T08:00:00+07:00",
                "seatCount": "7", "transmission": "Automatic", "type": "Car"}
    assistant, provider = planner({"query": "ô tô tự lái", "tools": [{"name": "vehicles.search", "arguments": expected}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=history)))
    assert result.tools[0].arguments == expected
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["history"] == history
