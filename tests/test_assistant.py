import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.assistant import router, service
from app.core.config import Settings, get_settings
from app.schemas.assistant import CompletionRequest, PlanRequest, RetrievalRequest
from app.services.ai_provider_service import AiProviderService, ChatCompletionResult
from app.services.assistant_service import AssistantError, AssistantService
from app.services.ai_model_test_service import AiModelTestService
from app.schemas.ai import ModelTestRequest


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    config = Settings(_env_file=None, internal_api_key="test-internal", ai_groq_api_key="env-key-must-not-be-used",
                      ai_runtime_config_base_url=None)
    monkeypatch.setattr("app.services.ai_provider_service.get_settings", lambda: config)
    monkeypatch.setattr("app.core.security.get_settings", lambda: config)
    return config


def make_service(payload):
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps(payload))
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "groq", "model": "openai/gpt-oss-120b", "apiKey": "test-provider",
                                "temperature": 0.2, "topP": 0.8, "maxTokens": 4096, "timeoutSeconds": 30}
    return AssistantService(provider=provider, runtime=runtime), provider


def completion_request(**overrides):
    return CompletionRequest.model_validate({"history": [{"role": "user", "content": "policy?"}],
                                            "sources": [], "toolResults": [], **overrides})


def test_plan_uses_existing_provider_and_fixed_tool_contract():
    assistant, provider = make_service({"query": "rental", "tools": [{"name": "bookings.mine", "arguments": {}}]})
    result = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "my bookings"}])))
    assert result.tools[0].name == "bookings.mine"
    arguments = provider.chat_completion_result.call_args.kwargs
    assert arguments["provider"] == "groq"
    assert arguments["model"] == "openai/gpt-oss-120b"
    assert arguments["api_key"] == "test-provider"
    assert arguments["temperature"] == 0.2
    assert arguments["top_p"] == 0.8
    # Plan JSON is tiny: capped for speed.
    assert arguments["max_tokens"] == 800
    assert "Never add userId, SQL or URLs" in arguments["messages"][0]["content"]
    assert "test-provider" not in json.dumps(arguments["messages"])


def test_completion_keeps_vietnamese_rule_for_english_customer():
    assistant, provider = make_service({"content": "Bạn muốn thuê xe ở đâu?", "sources": [], "suggestHandoff": False})
    asyncio.run(assistant.complete(completion_request(history=[{"role": "user", "content": "hello, find me a car"}])))
    prompt = provider.chat_completion_result.call_args.kwargs["messages"][0]["content"]
    assert "Always answer in natural Vietnamese" in prompt
    assert "even when the customer writes in English" in prompt


@pytest.mark.parametrize("payload", [
    {"query": " ", "tools": []}, {"query": "x", "tools": None},
    {"query": "x", "tools": [{"name": "bookings.cancel", "arguments": {"id": 1}}]},
    {"query": "x", "tools": [{"name": "bookings.mine", "arguments": {"userId": 2}}]},
    {"query": "x", "tools": [{"name": "bookings.mine", "arguments": {}}] * 4},
])
def test_invalid_plan_is_rejected(payload):
    assistant, _ = make_service(payload)
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "hi"}])))


def test_retrieval_matches_vietnamese_and_returns_exact_versioned_excerpt():
    text = "Kh\u00e1ch thu\u00ea c\u1ea7n gi\u1ea5y ph\u00e9p l\u00e1i xe h\u1ee3p l\u1ec7."
    request = RetrievalRequest(query="giay phep lai xe", documents=[
        {"id": 7, "version": 3, "title": "Giay to", "content": text},
        {"id": 8, "version": 1, "title": "Unrelated", "content": "Other content"}])
    hits = AssistantService.retrieve(request)
    assert [hit.model_dump() for hit in hits] == [{"id": 7, "version": 3, "excerpt": text}]
    assert AssistantService.retrieve(request.model_copy(update={"query": "xin chao"})) == []


def test_retrieval_caps_results_and_keeps_best_ranked_chunks():
    request = RetrievalRequest(query="rental refund", limit=6, documents=[
        {"id": i, "version": 1, "title": "Policy", "content": "rental"} for i in range(1, 10)] +
        [{"id": 10, "version": 2, "title": "rental refund", "content": "rental refund"}])
    hits = AssistantService.retrieve(request)
    assert len(hits) == 6
    assert hits[0].id == 10
    assert hits[0].version == 2


def test_completion_and_handoff_suggestion_preserve_contract():
    assistant, _ = make_service({"content": "Please confirm staff handoff.", "sources": [], "suggestHandoff": True})
    result = asyncio.run(assistant.complete(completion_request()))
    assert result.model_dump(by_alias=True) == {
        "content": "Please confirm staff handoff.", "sources": [], "suggestHandoff": True}


def test_completion_accepts_json_wrapped_in_a_markdown_fence_but_keeps_schema_validation():
    assistant, provider = make_service({})
    provider.chat_completion_result.return_value = ChatCompletionResult(
        '```json\n{"content":"Hello","sources":[],"suggestHandoff":false}\n```')

    result = asyncio.run(assistant.complete(completion_request()))

    assert result.content == "Hello"
    assert result.suggest_handoff is False


@pytest.mark.parametrize("citation", [{"id": 9, "version": 2}, {"id": 1, "version": 99}])
def test_fabricated_or_stale_citations_are_rejected(citation):
    assistant, _ = make_service({"content": "Policy", "sources": [citation], "suggestHandoff": False})
    request = completion_request(sources=[{"id": 1, "version": 2, "title": "Policy", "slug": "policy", "excerpt": "Verified"}])
    with pytest.raises(AssistantError, match="AI_INVALID_SOURCE"):
        asyncio.run(assistant.complete(request))


def test_policy_answer_requires_a_citation():
    assistant, _ = make_service({"content": "Policy", "sources": [], "suggestHandoff": False})
    request = completion_request(sources=[{"id": 1, "version": 2, "title": "Policy", "slug": "policy", "excerpt": "Verified"}])
    with pytest.raises(AssistantError, match="AI_MISSING_SOURCES"):
        asyncio.run(assistant.complete(request))


def test_valid_citations_and_tool_results_reach_the_model():
    assistant, provider = make_service({"content": "Policy", "sources": [{"id": 1, "version": 2}], "suggestHandoff": False})
    request = completion_request(sources=[{"id": 1, "version": 2, "title": "Policy", "slug": "policy", "excerpt": "Verified"}],
                                 toolResults=[{"name": "bookings.mine", "data": {"items": [{"id": 31}]}}])
    result = asyncio.run(assistant.complete(request))
    assert result.sources[0].version == 2
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["toolResults"][0]["data"]["items"][0]["id"] == 31
    assert context["sources"][0]["excerpt"] == "Verified"


def test_completion_context_is_bounded_but_keeps_latest_question_and_source_identity():
    assistant, provider = make_service({"content": "Answer", "sources": [{"id": 1, "version": 2}], "suggestHandoff": False})
    history = [{"role": "user", "content": f"old-{index}-" + "x" * 63000} for index in range(20)]
    history.append({"role": "user", "content": "latest-question-" + "y" * 4000})
    sources = [{"id": index, "version": 2, "title": "Policy", "slug": f"policy-{index}", "excerpt": "z" * 4000}
               for index in range(1, 7)]
    request = completion_request(history=history, sources=sources,
                                 toolResults=[{"name": "vehicles.search", "data": {"items": ["a" * 4000] * 20}}])

    asyncio.run(assistant.complete(request))

    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert len(context["history"]) >= 1
    assert context["history"][-1]["content"].startswith("latest-question-")
    # Old history/evidence may shrink; the latest request keeps every constraint.
    assert context["history"][-1]["content"] == history[-1]["content"]
    assert context["sources"][0]["id"] == 1
    assert context["sources"][0]["version"] == 2
    assert len(context["sources"][0]["excerpt"]) == 1000
    assert len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= 24000


def test_completion_rejects_citation_to_a_source_omitted_from_bounded_context():
    assistant, _ = make_service({"content": "Policy", "sources": [{"id": 6, "version": 2}], "suggestHandoff": False})
    # Excerpts are pre-truncated to 1000 chars so all 6 sources fit;
    # citing an id outside the supplied set must still be rejected.
    request = completion_request(sources=[{"id": index, "version": 2, "title": "Policy", "slug": f"policy-{index}", "excerpt": "x" * 4000}
                                          for index in range(1, 6)])

    with pytest.raises(AssistantError, match="AI_INVALID_SOURCE"):
        asyncio.run(assistant.complete(request))


@pytest.mark.parametrize("payload", [
    {"content": " ", "sources": [], "suggestHandoff": False},
    {"content": "x" * 8001, "sources": [], "suggestHandoff": False},
    {"content": "x", "sources": [], "suggestHandoff": "false"},
    {"content": "x", "sources": [], "suggestHandoff": False, "evidenceFree": True},
])
def test_bad_completions_are_rejected(payload):
    assistant, _ = make_service(payload)
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(assistant.complete(completion_request()))


def test_missing_key_does_not_call_provider(settings):
    assistant, provider = make_service({})
    assistant.runtime.get.return_value["apiKey"] = None
    with pytest.raises(AssistantError, match="AI_UNAVAILABLE"):
        asyncio.run(assistant.complete(completion_request()))
    provider.chat_completion_result.assert_not_awaited()


def test_runtime_model_configuration_is_used_when_enabled(settings):
    assistant, provider = make_service({"query": "hello", "tools": []})
    assistant.runtime = AsyncMock()
    assistant.runtime.get.return_value = {"provider": "openrouter", "model": "configured-model", "apiKey": "runtime-secret"}
    asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "hello"}])))
    assistant.runtime.get.assert_awaited_once_with("vehicle_chatbot", use_cache=True)
    arguments = provider.chat_completion_result.call_args.kwargs
    assert arguments["model"] == "configured-model"
    assert arguments["api_key"] == "runtime-secret"
    assert "runtime-secret" not in json.dumps(arguments["messages"])


def test_runtime_mode_does_not_silently_fallback(settings):
    assistant, provider = make_service({})
    assistant.runtime = AsyncMock()
    assistant.runtime.get.return_value = None
    with pytest.raises(AssistantError, match="AI_UNAVAILABLE"):
        asyncio.run(assistant.complete(completion_request()))
    provider.chat_completion_result.assert_not_awaited()


@pytest.mark.parametrize("error", [TimeoutError(), httpx.ReadTimeout("private URL")])
def test_timeout_has_safe_error_code(error):
    assistant, provider = make_service({})
    provider.chat_completion_result.side_effect = error
    with pytest.raises(AssistantError, match="^AI_TIMEOUT$"):
        asyncio.run(assistant.complete(completion_request()))


@pytest.mark.parametrize("content", ["not json", "[]", "null"])
def test_invalid_json_is_rejected(content):
    assistant, provider = make_service({})
    provider.chat_completion_result.return_value = ChatCompletionResult(content)
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(assistant.complete(completion_request()))


@pytest.mark.parametrize("code,status", [("AI_UNAVAILABLE", 503), ("AI_INVALID_KEY", 502),
                                       ("AI_RATE_LIMITED", 429), ("AI_TIMEOUT", 504), ("AI_INVALID_RESPONSE", 502)])
def test_http_errors_do_not_expose_provider_messages(code, status):
    assistant, provider = make_service({})
    provider.chat_completion_result.return_value = ChatCompletionResult(None, "SECRET private provider body", code)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[service] = lambda: assistant
    with TestClient(app) as client:
        response = client.post("/assistant/complete", headers={"X-API-Key": "test-internal"},
                               json=completion_request().model_dump(by_alias=True))
    assert response.status_code == status
    assert response.json() == {"detail": code}


@pytest.mark.parametrize("path", ["plan", "retrieve", "complete"])
def test_routes_require_internal_key(path):
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        assert client.post(f"/assistant/{path}", json={}).status_code == 401
        assert client.post(f"/assistant/{path}", headers={"X-API-Key": "wrong"}, json={}).status_code == 401


def test_http_contract_matches_csharp_camelcase():
    assistant, provider = make_service({"query": "rental policy", "tools": []})
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[service] = lambda: assistant
    headers = {"X-API-Key": "test-internal"}
    history = [{"role": "user", "content": "rental policy?"}]
    with TestClient(app) as client:
        plan = client.post("/assistant/plan", headers=headers, json={"taskCode": "vehicle_chatbot", "history": history})
        assert plan.status_code == 200
        assert plan.json() == {"query": "rental policy", "tools": [], "policyQuery": None}
        hits = client.post("/assistant/retrieve", headers=headers, json={"query": plan.json()["query"], "limit": 6,
            "documents": [{"id": 4, "version": 2, "title": "Policy", "content": "Rental policy content"}]})
        assert hits.status_code == 200
        assert hits.json() == [{"id": 4, "version": 2, "excerpt": "Rental policy content"}]
        provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps({
            "content": "Rental policy content", "sources": [{"id": 4, "version": 2}], "suggestHandoff": False}))
        result = client.post("/assistant/complete", headers=headers, json={"taskCode": "vehicle_chatbot", "history": history,
            "sources": [{**hits.json()[0], "title": "Policy", "slug": "policy"}], "toolResults": []})
        assert result.status_code == 200
        assert result.json() == {"content": "Rental policy content", "sources": [{"id": 4, "version": 2}], "suggestHandoff": False}
        assert client.post("/assistant/plan", headers=headers, json={"history": []}).status_code == 422


@pytest.mark.parametrize("status,code", [(401, "AI_INVALID_KEY"), (413, "AI_INPUT_TOO_LARGE"),
                                           (429, "AI_RATE_LIMITED"), (503, "AI_PROVIDER_ERROR")])
def test_existing_provider_maps_http_failures(monkeypatch, status, code):
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(status, text="sensitive provider error"))
    monkeypatch.setattr("app.services.ai_provider_service.httpx.AsyncClient",
                        lambda **kwargs: real_client(transport=transport, **kwargs))
    result = asyncio.run(AiProviderService().chat_completion_result("groq", "test-model", [], 0.1))
    assert result.error_code == code
    assert result.content is None


def test_admin_chatbot_test_checks_actual_answer_schema_and_uses_selected_key():
    provider = AsyncMock()
    request = ModelTestRequest(purpose="vehicle_chatbot", provider="groq", model="openai/gpt-oss-120b",
                               api_key="admin-key", temperature=0.3, max_tokens=4096, prompt="Xin chao")
    provider.chat_completion_result.return_value = ChatCompletionResult('{"ok":true}')
    result = asyncio.run(AiModelTestService(provider).test(request))
    assert not result.ok
    assert result.message == "AI_INVALID_RESPONSE"
    provider.chat_completion_result.return_value = ChatCompletionResult('{"content":"Xin chao!","sources":[],"suggestHandoff":false}')
    result = asyncio.run(AiModelTestService(provider).test(request))
    assert result.ok
    assert result.message == "Xin chao!"
    assert provider.chat_completion_result.call_args.kwargs["api_key"] == "admin-key"


def test_admin_model_changes_are_read_on_the_next_call_without_environment_fallback():
    assistant, provider = make_service({"content": "Hello", "sources": [], "suggestHandoff": False})
    asyncio.run(assistant.complete(completion_request()))
    assistant.runtime.get.return_value["model"] = "openai/gpt-oss-20b"
    assistant.runtime.get.return_value["apiKey"] = "replacement-key"
    asyncio.run(assistant.complete(completion_request()))
    assert provider.chat_completion_result.call_args.kwargs["model"] == "openai/gpt-oss-20b"
    assert provider.chat_completion_result.call_args.kwargs["api_key"] == "replacement-key"
    assert assistant.runtime.get.await_count == 2


def test_admin_prompt_controls_answer_style_but_keeps_contract_rules():
    assistant, provider = make_service({"content": "Hello", "sources": [], "suggestHandoff": False})
    assistant.runtime.get.return_value["systemPrompt"] = "Keep answers concise."
    asyncio.run(assistant.complete(completion_request()))
    prompt = provider.chat_completion_result.call_args.kwargs["messages"][0]["content"]
    assert "Keep answers concise." in prompt
    assert '"suggestHandoff":false' in prompt
    assert "Never claim that a ticket" in prompt
