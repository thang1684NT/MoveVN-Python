import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.assistant import router, service, agent_service
from app.core.config import Settings
from app.core.security import verify_internal_api_key
from app.services.ai_provider_service import AiProviderService, ChatCompletionResult
from app.services.assistant_service import AssistantService
from app.services.agent_service import AgentService


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    config = Settings(_env_file=None, internal_api_key="test-only")
    monkeypatch.setattr("app.services.ai_provider_service.get_settings", lambda: config)
    monkeypatch.setattr("app.services.assistant_service.get_settings", lambda: config)
    monkeypatch.setattr("app.core.security.get_settings", lambda: config)


def setup_service(results):
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = results
    svc = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "synthetic"})
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[service] = lambda: svc
    return app, svc, provider


BODY = {"history": [{"role": "user", "content": "hello"}], "sources": [], "toolResults": []}
VALID = '{"content":"Hello","sources":[],"suggestHandoff":false}'


def test_schema_repair_tokens_are_accumulated_in_response_headers():
    app, _, _ = setup_service([ChatCompletionResult("bad-json", tokens=11), ChatCompletionResult(VALID, tokens=17)])
    with TestClient(app) as client:
        response = client.post("/assistant/complete", json=BODY)
    assert response.status_code == 200
    assert response.headers["X-Assistant-Tokens"] == "28"
    assert response.headers["X-Assistant-Usage-Complete"] == "true"


def test_missing_usage_is_unknown_not_a_measured_zero():
    app, _, _ = setup_service([ChatCompletionResult("bad-json"), ChatCompletionResult(VALID, tokens=17)])
    with TestClient(app) as client:
        response = client.post("/assistant/complete", json=BODY)
    assert response.headers["X-Assistant-Tokens"] == "17"
    assert response.headers["X-Assistant-Usage-Complete"] == "false"


@pytest.mark.parametrize("tokens,complete", [(None, "false"), (-1, "false"), (True, "false"), (1.5, "false"), ("20", "false"), (0, "true")])
def test_unknown_or_invalid_usage_is_distinct_from_explicit_measured_zero(tokens, complete):
    app, _, _ = setup_service([ChatCompletionResult(VALID, tokens=tokens)])
    with TestClient(app) as client:
        response = client.post("/assistant/complete", json=BODY)
    assert response.headers["X-Assistant-Tokens"] == "0"
    assert response.headers["X-Assistant-Usage-Complete"] == complete


def test_provider_fallback_and_expected_error_both_keep_token_headers():
    app, svc, _ = setup_service([ChatCompletionResult(None, error_code="AI_PROVIDER_ERROR", tokens=3), ChatCompletionResult(VALID, tokens=5)])
    svc.runtime_config = {"configs": [{"provider": "groq", "model": "first", "apiKey": "synthetic", "priority": 1},
        {"provider": "openrouter", "model": "backup", "apiKey": "synthetic", "priority": 2}]}
    with TestClient(app) as client:
        response = client.post("/assistant/complete", json=BODY)
    assert response.status_code == 200 and response.headers["X-Assistant-Tokens"] == "8"
    assert response.headers["X-Assistant-Usage-Complete"] == "true"
    app, _, _ = setup_service([ChatCompletionResult("bad-json", tokens=6)] * 2)
    with TestClient(app) as client:
        response = client.post("/assistant/complete", json=BODY)
    assert response.status_code == 502 and response.headers["X-Assistant-Tokens"] == "12"
    assert response.headers["X-Assistant-Usage-Complete"] == "true"


def test_usage_ledgers_are_isolated_between_concurrent_requests():
    app, _, provider = setup_service([])
    started = 0
    both_started = asyncio.Event()
    async def respond(**kwargs):
        nonlocal started
        started += 1
        if started == 2: both_started.set()
        await both_started.wait()
        context = json.loads(kwargs["messages"][1]["content"])
        return ChatCompletionResult(VALID, tokens=13 if context["history"][-1]["content"] == "A" else 29)
    provider.chat_completion_result.side_effect = respond
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await asyncio.gather(*(client.post("/assistant/complete", json=BODY | {"history": [{"role": "user", "content": message}]}) for message in ("A", "B")))
    responses = asyncio.run(run())
    assert [response.headers["X-Assistant-Tokens"] for response in responses] == ["13", "29"]
    assert all(response.headers["X-Assistant-Usage-Complete"] == "true" for response in responses)


def test_native_agent_accounts_size_retry_response_and_missing_error_usage():
    calls = []
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "groq", "model": "test", "apiKey": "synthetic"}
    def handler(request):
        calls.append(request)
        if len(calls) == 1: return httpx.Response(413, json={"usage": {"total_tokens": 4}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"type":"final","content":"Hello"}'}}], "usage": {"total_tokens": 8}})
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[agent_service] = lambda: AgentService(runtime=runtime, transport=httpx.MockTransport(handler))
    body = {"now": "2026-10-27T00:00:00Z", "userRole": "Customer", "state": {}, "messages": BODY["history"], "tools": [], "iteration": 1}
    with TestClient(app) as client:
        response = client.post("/assistant/step", json=body)
    assert response.status_code == 200 and response.headers["X-Assistant-Tokens"] == "12"
    assert response.headers["X-Assistant-Usage-Complete"] == "true"


@pytest.mark.parametrize("provider,payload,tokens", [
    ("groq", {"choices": [{"message": {"content": VALID}}], "usage": {"total_tokens": 21}}, 21),
    ("openrouter", {"choices": [{"message": {"content": VALID}}], "usage": {"total_tokens": 31}}, 31),
    ("gemini", {"candidates": [{"content": {"parts": [{"text": VALID}]}}], "usageMetadata": {"totalTokenCount": 41}}, 41),
    ("gemini", {"candidates": [], "usageMetadata": {"totalTokenCount": 51}}, 51),
])
def test_provider_adapter_extracts_usage_even_without_valid_content(monkeypatch, provider, payload, tokens):
    original = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    monkeypatch.setattr("app.services.ai_provider_service.httpx.AsyncClient", lambda **kwargs: original(transport=transport, **kwargs))
    result = asyncio.run(AiProviderService().chat_completion_result(provider, "test", [{"role": "user", "content": "hello"}], .1,
        api_key="synthetic", base_url="https://test.invalid", retry_rate_limit=False))
    assert result.tokens == tokens


def test_auth_validation_and_timeout_errors_have_explicit_usage_status():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        unauthenticated = client.post("/assistant/complete", json=BODY)
        invalid = client.post("/assistant/complete", headers={"X-API-Key": "test-only"}, json={})
    for response in (unauthenticated, invalid):
        assert response.headers["X-Assistant-Tokens"] == "0"
        assert response.headers["X-Assistant-Usage-Complete"] == "true"  # no LLM attempt
    app, _, provider = setup_service([])
    provider.chat_completion_result.side_effect = TimeoutError()
    with TestClient(app) as client:
        timed_out = client.post("/assistant/complete", json=BODY)
    assert timed_out.status_code == 504 and timed_out.headers["X-Assistant-Usage-Complete"] == "false"
