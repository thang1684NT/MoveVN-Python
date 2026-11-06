import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from app.schemas.assistant import CompletionRequest, PlanRequest
from app.services.assistant_service import AssistantService, AssistantError
from app.services.ai_provider_service import ChatCompletionResult
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.policy_index_service import chunks


@pytest.mark.parametrize("completion,tight", [(False, False), (True, False), (True, True)])
def test_rental_request_survives_several_short_followups(completion, tight):
    history = [{"role": "user", "content": "Xe 7 chỗ, tự động, 1 triệu mỗi ngày, nhận ngày mai"}]
    for question in ["có xe nào", "ở Đà Nẵng nhé", "có mã giảm giá không", "giữ ngày cũ", "2 triệu thì sao"]:
        history.extend([{"role": "assistant", "content": "Thông tin tham khảo, cần kiểm tra lại."},
                        {"role": "user", "content": question}])
    if completion:
        context = AssistantService._completion_context(CompletionRequest(history=history, sources=[], toolResults=[]), tight=tight)
    else:
        context = AssistantService._history_context(PlanRequest(history=history))
    assert [item for item in context["history"] if item["role"] == "user"] == [item for item in history if item["role"] == "user"]


def test_context_pressure_removes_old_assistant_prose_before_customer_constraints(monkeypatch):
    monkeypatch.setattr("app.services.assistant_service.get_settings", lambda: type("Settings", (), {"assistant_context_bytes": 4096})())
    history = [{"role": "user", "content": "Xe 7 chỗ số tự động ở Đà Nẵng"},
               {"role": "assistant", "content": "old prose " * 1200},
               {"role": "user", "content": "2 triệu mỗi ngày"},
               {"role": "assistant", "content": "recent prose " * 500},
               {"role": "user", "content": "giữ ngày cũ"}]
    context = AssistantService._history_context(PlanRequest(history=history))
    assert [item for item in context["history"] if item["role"] == "user"] == [item for item in history if item["role"] == "user"]
    assert context["contextLimited"] is True


def test_nested_vehicle_values_are_not_replaced_by_truncation():
    data = {"items": [{"id": 19, "pricePerDay": 450000, "seatCount": 7,
                      "featuredImage": "private-url", "features": ["ABS"], "documents": ["secret"]}],
            "appliedFilters": {"startDate": "2026-10-01T01:00:00Z"}, "lookupStatus": "success"}
    result = AssistantService._tool_data(data)
    assert result["items"][0] == {"id": 19, "pricePerDay": 450000, "seatCount": 7, "features": ["ABS"]}
    assert result["appliedFilters"] == data["appliedFilters"]


def test_full_current_question_is_preserved_and_oversized_evidence_fails_safely(monkeypatch):
    monkeypatch.setattr("app.services.assistant_service.get_settings", lambda: type("Settings", (), {"assistant_context_bytes": 4096})())
    request = CompletionRequest(history=[{"role": "user", "content": "x" * 2000}], sources=[], toolResults=[])
    assert AssistantService._completion_context(request)["history"][0]["content"] == "x" * 2000
    request.tool_results = []
    with pytest.raises(AssistantError, match="AI_INPUT_TOO_LARGE"):
        AssistantService._fit_context({"history": [{"role": "user", "content": "x" * 8000}]})


def test_gemini_failure_does_not_return_hash_labeled_as_gemini():
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "gemini", "model": "embedding", "apiKey": "fake", "baseUrl": "https://example.invalid"}
    provider = AsyncMock()
    provider.embed_with_gemini.return_value = None
    with pytest.raises(RuntimeError, match="AI_EMBEDDING_UNAVAILABLE"):
        asyncio.run(VehicleEmbeddingService(runtime, provider).embed("text"))


def test_policy_chunks_are_exact_substrings():
    original = "First requirement.\n\nSecond requirement with an exception.\n\nThird paragraph."
    result = list(chunks(original))
    assert len(result) == 3
    assert all(text in original for text in result)
    assert result[1] == "Second requirement with an exception."


def test_document_question_is_not_overridden_by_vehicle_keywords():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult('{"query":"giay to thue o to tu lai","tools":[]}')
    service = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "fake"})
    plan = asyncio.run(service.plan(PlanRequest(history=[{"role": "user", "content": "thue xe can mang gi"}])))
    assert plan.tools == []


def test_invalid_schema_retries_once_with_same_evidence():
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [ChatCompletionResult('{"wrong":true}'),
        ChatCompletionResult('{"content":"Hello","sources":[],"suggestHandoff":false}')]
    service = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "fake"})
    result = asyncio.run(service.complete(CompletionRequest(history=[{"role": "user", "content": "Hello"}], sources=[], toolResults=[])))
    assert result.content == "Hello"
    assert provider.chat_completion_result.await_count == 2
    assert provider.chat_completion_result.call_args_list[0].kwargs["messages"][:2] == provider.chat_completion_result.call_args_list[1].kwargs["messages"][:2]
