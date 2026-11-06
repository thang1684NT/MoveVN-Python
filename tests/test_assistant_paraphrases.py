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


def test_browse_named_car_without_dates_and_without_raw_sentence_backfill():
    assistant, _ = planner({"query": "Mazda 3", "tools": [
        {"name": "vehicles.search", "arguments": {"keyword": "Mazda 3"}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "có Mazda 3 ko"}])))
    assert result.tools[0].arguments == {"keyword": "Mazda 3", "type": "Car"}


def test_partial_date_is_not_fabricated_by_fallback():
    assistant, _ = planner({"query": "xe tự lái ngày mai", "tools": [
        {"name": "vehicles.search", "arguments": {}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "mai còn xe ko"}])))
    assert result.tools[0].arguments == {"type": "Car"}


def test_known_pickup_day_is_retained_for_form_prefill_when_search_cannot_check_a_partial_range(monkeypatch):
    monkeypatch.setattr("app.services.assistant_service.vietnam_reference_date", lambda: "2026-10-28")
    assistant, _ = planner({"query": "xe 7 chỗ", "rentalPeriod": {
        "startAt": "2026-10-29", "startEvidence": "ngày mai"}, "tools": [{"name": "vehicles.search", "arguments": {
        "startDate": "2026-10-29T08:00:00+07:00", "seatCount": "7"}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Xe 7 chỗ ngày mai"}])))
    assert result.rental_period == {"startAt": "2026-10-29", "startEvidence": "ngày mai"}
    assert "startDate" not in result.tools[0].arguments
    assert "endDate" not in result.tools[0].arguments


@pytest.mark.parametrize("proof,expected", [("ngày mai", "2026-10-29"), ("8h ngày mai", "2026-10-29T08:00:00+07:00")])
def test_form_prefill_does_not_turn_a_model_default_clock_into_a_customer_supplied_time(proof, expected, monkeypatch):
    monkeypatch.setattr("app.services.assistant_service.vietnam_reference_date", lambda: "2026-10-28")
    assistant, _ = planner({"query": "xe", "tools": [], "rentalPeriod": {
        "startAt": "2026-10-29T08:00:00+07:00", "startEvidence": proof}})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": f"Nhận {proof}"}])))
    assert result.rental_period["startAt"] == expected


def test_model_identified_relative_day_is_not_lost_when_its_iso_value_is_null(monkeypatch):
    monkeypatch.setattr("app.services.assistant_service.vietnam_reference_date", lambda: "2026-10-28")
    assistant, _ = planner({"query": "xe", "tools": [], "rentalPeriod": {"startAt": None, "startEvidence": "ngày mai"}})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Xe ngày mai"}])))
    assert result.rental_period["startAt"] == "2026-10-29"


@pytest.mark.parametrize("query", ["", None])
def test_valid_structured_filters_do_not_retry_models_just_because_catalog_query_is_empty(query):
    assistant, provider = planner({"query": query, "tools": [{"name": "vehicles.search", "arguments": {
        "seatCount": "7", "dailyPriceTo": 2000000}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Xe 7 chỗ 2 triệu mỗi ngày"}])))
    assert result.query == "xe"
    assert result.tools[0].arguments == {"type": "Car", "seatCount": "7", "dailyPriceTo": 2000000}
    assert provider.chat_completion_result.await_count == 1


def test_clock_is_retained_when_date_evidence_omits_it_but_the_customer_explicitly_supplied_it():
    assistant, _ = planner({"query": "xe", "tools": [{"name": "vehicles.search", "arguments": {
        "startDate": "2026-10-29T08:00:00+07:00", "endDate": "2026-10-30T18:00:00+07:00"}}],
        "rentalPeriod": {"startAt": "2026-10-29", "endAt": "2026-10-30", "startEvidence": "ngày mai", "endEvidence": "ngày kia"}})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Nhận 8h ngày mai, trả 18h ngày kia"}])))
    assert result.rental_period["startAt"] == "2026-10-29T08:00:00+07:00"
    assert result.rental_period["endAt"] == "2026-10-30T18:00:00+07:00"


def test_a_supplied_return_clock_cannot_justify_an_invented_pickup_clock():
    assistant, _ = planner({"query": "xe", "tools": [], "rentalPeriod": {
        "startAt": "2026-10-29T08:00:00+07:00", "startEvidence": "ngày mai"}})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Nhận ngày mai, trả 18h ngày kia"}])))
    assert result.rental_period["startAt"] == "2026-10-29"


@pytest.mark.parametrize("date_key", ["startDate", "endDate"])
def test_model_partial_date_cannot_be_sent_as_an_invalid_availability_range(date_key):
    assistant, _ = planner({"query": "rental cars", "tools": [{"name": "vehicles.search", "arguments": {
        date_key: "2026-10-29T08:00:00+07:00", "seatCount": "7", "dailyPriceTo": 1000000}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Find a seven seat car tomorrow"}])))
    assert result.tools[0].arguments == {"type": "Car", "seatCount": "7", "dailyPriceTo": 1000000}


@pytest.mark.parametrize("end", ["2026-10-29T08:00:00+07:00", "2026-10-28T08:00:00+07:00"])
def test_same_or_reversed_model_dates_never_reach_the_booking_availability_tool(end):
    assistant, _ = planner({"query": "rental cars", "tools": [{"name": "vehicles.search", "arguments": {
        "startDate": "2026-10-29T08:00:00+07:00", "endDate": end, "seatCount": "4", "dailyPriceTo": 1000000}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Change to four seats and keep the budget"}])))
    assert result.tools[0].arguments == {"type": "Car", "seatCount": "4", "dailyPriceTo": 1000000}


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
                "seatCount": "7", "transmission": "Automatic"}
    assistant, provider = planner({"query": "ô tô tự lái", "tools": [{"name": "vehicles.search", "arguments": expected}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=history)))
    assert result.tools[0].arguments == {"seatCount": "7", "transmission": "Automatic", "type": "Car"}
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["history"] == history


def test_date_only_range_prefills_both_days_without_claiming_availability_at_invented_8am():
    assistant, _ = planner({"query": "xe 7 chỗ", "tools": [{"name": "vehicles.search", "arguments": {
        "seatCount": "7", "startDate": "2026-11-04T08:00:00+07:00", "endDate": "2026-11-06T08:00:00+07:00"}}],
        "rentalPeriod": {"startAt": "2026-11-04T08:00:00+07:00", "endAt": "2026-11-06T08:00:00+07:00",
                         "startEvidence": "4/11", "endEvidence": "6/11"}})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Tôi muốn đặt từ ngày 4/11 đến 6/11"}])))
    assert result.tools[0].arguments == {"seatCount": "7", "type": "Car"}
    assert result.rental_period["startAt"] == "2026-11-04"
    assert result.rental_period["endAt"] == "2026-11-06"


def test_date_edit_keeps_separately_evidenced_user_clocks_and_existing_budget():
    assistant, _ = planner({"query": "xe", "tools": [{"name": "vehicles.search", "arguments": {"dailyPriceTo": 2000000}}],
        "rentalPeriod": {"startAt": "2026-11-06", "endAt": "2026-11-08", "startEvidence": "6/11", "endEvidence": "8/11",
                         "startTimeEvidence": "nhận 9h", "endTimeEvidence": "trả 18h"}})
    result = asyncio.run(assistant.plan(PlanRequest(history=[
        {"role": "user", "content": "Ngày 4 đến 6 tháng 11, nhận 9h trả 18h, 2 triệu/ngày"},
        {"role": "assistant", "content": "Bạn muốn thay đổi gì?"},
        {"role": "user", "content": "Đổi ngày nhận sang 6/11, trả 8/11, giờ và ngân sách giữ nguyên"}])))
    assert result.rental_period["startAt"] == "2026-11-06T09:00:00+07:00"
    assert result.rental_period["endAt"] == "2026-11-08T18:00:00+07:00"
    assert result.tools[0].arguments == {"type": "Car", "dailyPriceTo": 2000000, "startDate": result.rental_period["startAt"], "endDate": result.rental_period["endAt"]}


def test_clock_evidence_from_an_assistant_does_not_fill_a_customer_clock():
    assistant, _ = planner({"query": "xe", "tools": [], "rentalPeriod": {"startAt": "2026-11-06", "startEvidence": "6/11", "startTimeEvidence": "nhận 9h"}})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "assistant", "content": "nhận 9h"}, {"role": "user", "content": "Tôi muốn nhận ngày 6/11"}])))
    assert result.rental_period["startAt"] == "2026-11-06"


def test_budget_followup_keeps_explicit_daily_basis_and_seats_in_model_context():
    history = [{"role": "user", "content": "Tìm xe 7 chỗ ngày mai, ngân sách 1 triệu mỗi ngày"},
               {"role": "assistant", "content": "Danh sách chưa có xe phù hợp; lịch trống chưa được kiểm tra."},
               {"role": "user", "content": "2 triệu thì sao"}]
    assistant, provider = planner({"query": "xe 7 chỗ", "tools": [{"name": "vehicles.search", "arguments": {
        "seatCount": "7", "dailyPriceTo": 2000000}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=history)))
    assert result.tools[0].arguments == {"type": "Car", "seatCount": "7", "dailyPriceTo": 2000000}
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["history"] == history  # semantic interpretation is tested separately with the live model


@pytest.mark.parametrize("model,expected", [("openai/gpt-oss-120b", "low"), ("llama-3.3-70b-versatile", None)])
def test_only_supported_assistant_reasoning_models_receive_low_effort(model, expected):
    assistant, provider = planner({"query": "xe", "tools": []})
    assistant.runtime_config["model"] = model
    asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "Tìm xe"}])))
    assert provider.chat_completion_result.call_args.kwargs.get("reasoning_effort") == expected
