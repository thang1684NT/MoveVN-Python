"""Offline planner regressions. Runtime, replies and transport are all local doubles."""
import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.assistant import router, service
from app.core.security import verify_internal_api_key
from app.schemas.assistant import CompletionRequest, Plan, PlanRequest, SEARCH_ARGUMENTS
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_plan_prompt import BOOKING_PLAN_PROMPT, PLAN_PROMPT
from app.services.assistant_service import AssistantError, AssistantService
from app.services.assistant_usage import call_budget_scope, remaining_chat_calls, reserve_calls


PRIMARY = {"provider": "cerebras", "model": "gpt-oss-120b", "taskConfigId": 1,
           "apiKeys": [{"id": 1, "apiKey": "private-key-one"}, {"id": 2, "apiKey": "private-key-two"}],
           "baseUrl": "https://primary.test/v1"}
BACKUP = {"provider": "groq", "model": "test", "taskConfigId": 2,
          "apiKey": "private-backup", "baseUrl": "https://backup.test/v1"}
SEARCH = {"query": "vf3", "tools": [{"name": "vehicles.search", "arguments": {"keyword": "vf3"}}]}
INVALID = {"query": "private-output", "tools": [], "rentalUpdate": {"private-key@address.test": "private-value"}}


def draft():
    return PlanRequest(history=[{"role": "user", "content": "Đổi sang xe khác ở đây có vf3 không"}],
        currentUtc="2026-12-14T09:35:00Z", state={"focusVehicleId": 24,
        "selectedVehicle": {"id": 24, "name": "Toyota Fortuner"}, "bookingProgress": {
            "vehicleId": 24, "pickupDate": "2026-12-21", "returnDate": "2026-12-23", "pickupTime": "09:00",
            "returnTime": "10:00", "pickupMode": "delivery", "pickupAddress": "private-address",
            "pickupLatitude": 16.123, "pickupLongitude": 108.123,
            "evidence": {"pickupAddress": {"sourceMessageId": "transport-only", "evidenceText": "private-address"}}
        }})


def test_shared_prompt_has_one_search_contract_and_conditional_draft_instructions():
    assert BOOKING_PLAN_PROMPT.startswith(PLAN_PROMPT)
    assert "rentalContext.pendingField" not in PLAN_PROMPT
    assert "rentalContext.pendingField" in BOOKING_PLAN_PROMPT
    assert BOOKING_PLAN_PROMPT.count(", ".join(SEARCH_ARGUMENTS)) == 1
    assert len(PLAN_PROMPT.encode()) < 4000 and len(BOOKING_PLAN_PROMPT.encode()) < 4500


def test_unseen_model_with_an_interrupted_delivery_and_one_search_needs_no_repair():
    request = draft()
    original = request.model_dump()
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps(SEARCH))
    result = asyncio.run(AssistantService(provider=provider, runtime_config=PRIMARY).plan(request))
    assert result.intent == "VEHICLE_SEARCH" and result.rental_update is None
    assert [item.model_dump() for item in result.tools] == SEARCH["tools"]
    assert request.model_dump() == original
    provider.chat_completion_result.assert_awaited_once()
    messages = provider.chat_completion_result.call_args.kwargs["messages"]
    assert messages[0]["content"].startswith(BOOKING_PLAN_PROMPT)
    data = json.loads(messages[1]["content"])
    assert data["rentalContext"]["pickupLocationConfirmed"] is True
    assert data["state"]["bookingProgress"]["pickupMode"] == "delivery"
    assert data["state"]["selectedVehicle"]["id"] == 24
    assert all(value not in messages[1]["content"] for value in ("private-address", "transport-only", "16.123"))


@pytest.mark.parametrize("patch", [{"rentalUpdate": {"pickupMode": {"value": "delivery", "evidence": "vf3"}}},
    {"policyQuery": "insurance"}, {"tools": [{"name": "vehicles.detail", "arguments": {"id": 24}}]},
    {"tools": []}, {"tools": SEARCH["tools"] * 2}])
def test_ambiguous_plans_still_require_intent(patch):
    with pytest.raises(ValidationError, match="explicit intent"):
        Plan.model_validate(SEARCH | patch, context={"request": draft(), "require_intent": True})


def test_no_budget_skips_config_and_provider_but_allows_local_routes():
    runtime, provider = AsyncMock(), AsyncMock()
    assistant = AssistantService(runtime=runtime, provider=provider)
    with call_budget_scope(1), reserve_calls(1):
        assert remaining_chat_calls() == 0
        with pytest.raises(AssistantError, match="AI_CALL_BUDGET_EXCEEDED"):
            asyncio.run(assistant.plan(draft()))
        req = PlanRequest(history=[{"role": "user", "content": "Cho tôi biết thêm về xe này"}], state={"focusVehicleId": 24})
        assert asyncio.run(assistant.plan(req)).intent == "VEHICLE_DETAIL"
    assert remaining_chat_calls() is None
    runtime.get.assert_not_called()
    provider.chat_completion_result.assert_not_called()


def run_http_plan(monkeypatch, replies, *, limit, backup=True):
    calls = []
    def handler(request):
        calls.append((request.url.host, json.loads(request.content)["messages"]))
        reply = replies[len(calls) - 1]
        if isinstance(reply, int):
            return httpx.Response(reply, json={})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}],
                                         "usage": {"total_tokens": 15}})

    @asynccontextmanager
    async def client(**kwargs):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            yield transport
    monkeypatch.setattr("app.services.ai_provider_service.ai_http_client", client)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    runtime = {"configs": [PRIMARY, BACKUP] if backup else [PRIMARY]}
    app.dependency_overrides[service] = lambda: AssistantService(runtime_config=runtime)
    with TestClient(app) as browser:
        result = browser.post("/assistant/plan", json=draft().model_dump(by_alias=True), headers={
            "X-Assistant-Calls-Remaining": str(limit), "X-Assistant-Request-Id": "turn-123"})
    assert int(result.headers["X-Assistant-Model-Calls"]) == len(calls) <= limit
    measured = sum(not isinstance(reply, int) for reply in replies[:len(calls)])
    assert int(result.headers["X-Assistant-Tokens"]) == measured * 15
    assert result.headers["X-Assistant-Usage-Complete"] == str(measured == len(calls)).lower()
    return result, calls


def events(caplog, key):
    return [json.loads(record.message.split(" ", 1)[1]) for record in caplog.records if record.message.startswith(key + " ")]


@pytest.mark.parametrize("backup", [False, True])
def test_last_call_repairs_with_real_backup_or_same_model_and_sanitized_feedback(monkeypatch, caplog, backup):
    with caplog.at_level("INFO"):
        response, calls = run_http_plan(monkeypatch, [INVALID, SEARCH], limit=2, backup=backup)
    assert response.status_code == 200 and response.json()["intent"] == "VEHICLE_SEARCH"
    assert calls[0][0] == "primary.test"
    assert calls[1][0] == ("backup.test" if backup else "primary.test")
    assert calls[0][1] == calls[1][1][:2]
    feedback = calls[1][1][-1]["content"]
    assert "extra_forbidden at rentalUpdate.*" in feedback and "keyword" in feedback
    failures = events(caplog, "assistant_plan_validation_failure")
    assert failures == [{"turn_id": "turn-123", "errors": [{"type": "extra_forbidden", "loc": ["rentalUpdate", "*"]}]}]
    for secret in ("private-", "address.test", "Đổi sang", "Toyota Fortuner", "Plan MoveVN"):
        assert secret not in caplog.text and secret not in feedback


def test_no_phantom_fallback_on_exhausted_budget(monkeypatch, caplog):
    with caplog.at_level("INFO"):
        response, calls = run_http_plan(monkeypatch, [INVALID], limit=1)
    assert response.status_code == 502 and response.json()["detail"] == "AI_CALL_BUDGET_EXCEEDED"
    attempts = events(caplog, "ai_task_attempt")
    assert len(attempts) == len(calls) == 1
    assert attempts[0]["fallback_to"] is None
    assert attempts[0]["error_type"] == "AI_INVALID_RESPONSE"
    assert len(events(caplog, "assistant_plan_validation_failure")) == 1


def test_only_one_schema_repair_across_multiple_keys_and_providers(monkeypatch, caplog):
    with caplog.at_level("INFO"):
        response, calls = run_http_plan(monkeypatch, [INVALID] * 3, limit=6)
    assert response.status_code == 502 and response.json()["detail"] == "AI_INVALID_RESPONSE"
    assert [host for host, _ in calls] == ["primary.test", "primary.test", "backup.test"]
    assert [len(messages) for _, messages in calls] == [2, 3, 2]
    assert len(events(caplog, "assistant_plan_validation_failure")) == 3
    assert [event["reason"] for event in events(caplog, "ai_model_call")] == ["initial", "schema_repair", "fallback"]


def test_auth_failure_still_rotates_sibling_keys(monkeypatch):
    response, calls = run_http_plan(monkeypatch, [401, SEARCH], limit=2)
    assert response.status_code == 200 and [host for host, _ in calls] == ["primary.test", "primary.test"]


def test_summary_drops_only_search_copy_and_keeps_order_filters_and_detail():
    item = {"id": 11, "modelName": "VF 3", "features": ["ABS"], "description": "marketing", "pricePerDay": 500000}
    request = CompletionRequest(history=draft().history, sources=[], toolResults=[
        {"name": "vehicles.search", "data": {"items": [item], "relaxedFilters": ["district"]}},
        {"name": "vehicles.detail", "data": item}])
    search, detail = AssistantService._completion_context(request)["toolResults"]
    assert search["data"]["items"][0] == {key: value for key, value in item.items() if key != "description"}
    assert search["data"]["relaxedFilters"] == ["district"]
    assert detail["data"] == item and request.tool_results[0].data["items"][0] == item
