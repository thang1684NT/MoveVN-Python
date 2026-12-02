import json
from unittest.mock import AsyncMock

import httpx
import pytest

from app.core.config import get_settings
from app.schemas.ai import ModelTestRequest
from app.services.agent_service import AgentService
from app.services.ai_model_test_service import AiModelTestService
from app.services.ai_provider_service import AiProviderService
from app.services.ai_task_executor import AssistantError
from tests.test_agent import request, response
from tests.test_ai_search_fallback import search_stage
from tests.test_orcarouter_chatbot import config, http, run_chat


def cerebras_config(**changes):
    return {**config(provider="cerebras", model="qwen-3.8-27b", stepModel="qwen-3.8-27b",
                     baseUrl="https://api.cerebras.ai/v1/"), **changes}


def answer(stage):
    if stage == "agent":
        return response({"content": '{"type":"final","content":"Xin chào bạn!"}'})
    if stage == "completion":
        return response({"content": '{"content":"Xin chào bạn!","sources":[],"suggestHandoff":false}'})
    if stage == "parser":
        return response({"content": '{"filters":{},"semantic_query":"comfortable family trip"}'})
    return response({"content": '{"selected":[{"vehicle_id":1,"rank":1,"match_score":0.9,"reason":"Suitable"}]}'})


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["agent", "completion", "parser", "reranker"])
@pytest.mark.parametrize("model,effort", [("qwen-3.8-27b", "none"), ("gpt-oss-120b", "low")])
async def test_cerebras_connects_chatbot_and_ai_search_using_admin_key_and_fast_json(http, monkeypatch, stage, model, effort):
    calls, install = http
    monkeypatch.setattr(get_settings(), "ai_vehicle_rerank_mode", "llm")
    transport = install(lambda req: answer(stage))
    runtime = cerebras_config(model=model, maxTokens=1200)
    if stage in {"agent", "completion"}:
        result = await run_chat(stage, runtime, transport)
        assert result.content == "Xin chào bạn!"
    else:
        service, result = await search_stage(stage, runtime)
        assert result and service.last_runtime_config["provider"] == "cerebras"
    assert len(calls) == 1
    req = calls[0]
    body = json.loads(req.content)
    assert str(req.url) == "https://api.cerebras.ai/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer test-key-11"
    assert body["model"] == model and body["max_completion_tokens"] == 1200
    assert "max_tokens" not in body
    assert body["reasoning_effort"] == effort and body["stream"] is False
    assert body["response_format"] == {"type": "json_object"}
    assert "test-key-11" not in json.dumps(body)


@pytest.mark.anyio
@pytest.mark.parametrize("model,effort", [("qwen-3.8-27b", "none"), ("gpt-oss-120b", "low")])
async def test_cerebras_agent_sends_native_tool_calls_without_json_mode(http, model, effort):
    calls, install = http
    transport = install(lambda req: response({"tool_calls": [{"id": "c1", "function": {
        "name": "vehicles_search", "arguments": '{"province":"Đà Nẵng"}'}}]}))
    runtime = AsyncMock()
    runtime.get.return_value = cerebras_config(stepModel=model)
    result = await AgentService(runtime=runtime, transport=transport).step(request())
    assert result.calls[0].name == "vehicles.search" and result.calls[0].args == {"province": "Đà Nẵng"}
    body = json.loads(calls[0].content)
    assert body["tools"][0]["function"]["name"] == "vehicles_search"
    assert body["tool_choice"] == "auto" and body["parallel_tool_calls"] is True
    assert "response_format" not in body
    assert body["model"] == model and body["reasoning_effort"] == effort and body["stream"] is False


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["agent", "completion", "parser", "reranker"])
@pytest.mark.parametrize("failure", [401, 429, 500, "timeout", "invalid_response"])
async def test_cerebras_rotates_keys_for_chatbot_and_search_failures(http, monkeypatch, stage, failure):
    calls, install = http
    monkeypatch.setattr(get_settings(), "ai_vehicle_rerank_mode", "llm")
    runtime = cerebras_config(apiKeys=[{"id": 11, "apiKey": "test-key-11"}, {"id": 12, "apiKey": "test-key-12"}])
    def handler(req):
        if req.headers["Authorization"] == "Bearer test-key-11":
            if failure == "timeout":
                raise httpx.ReadTimeout("mock timeout", request=req)
            return httpx.Response(200 if failure == "invalid_response" else failure, json={})
        return answer(stage)
    transport = install(handler)
    if stage in {"agent", "completion"}:
        await run_chat(stage, runtime, transport)
    else:
        service, _ = await search_stage(stage, runtime)
        assert service.last_runtime_config["providerKeyId"] == 12
    assert [req.headers["Authorization"] for req in calls] == ["Bearer test-key-11", "Bearer test-key-12"]


@pytest.mark.anyio
@pytest.mark.parametrize("primary,backup", [("cerebras", "groq"), ("groq", "cerebras")])
@pytest.mark.parametrize("stage", ["agent", "completion", "parser", "reranker"])
async def test_cerebras_can_be_primary_or_backup_without_losing_context(http, monkeypatch, primary, backup, stage):
    calls, install = http
    monkeypatch.setattr(get_settings(), "ai_vehicle_rerank_mode", "llm")
    def selected(provider, id):
        return cerebras_config(taskConfigId=id, priority=id) if provider == "cerebras" else config(id, provider=provider)
    runtime = {"configs": [selected(primary, 1), selected(backup, 2)]}
    def handler(req):
        if ("cerebras" in req.url.host) == (primary == "cerebras"):
            return httpx.Response(429)
        return answer(stage)
    transport = install(handler)
    if stage in {"agent", "completion"}:
        await run_chat(stage, runtime, transport)
    else:
        service, _ = await search_stage(stage, runtime)
        assert service.last_runtime_config["provider"] == backup
    assert len(calls) == 2
    bodies = [json.loads(req.content) for req in calls]
    assert bodies[0]["messages"] == bodies[1]["messages"]


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["agent", "completion"])
@pytest.mark.parametrize("changes", [
    {"baseUrl": None}, {"baseUrl": ""}, {"baseUrl": "/relative/v1"},
    {"apiKey": None, "apiKeys": [{"id": 11, "apiKey": None}]},
])
async def test_cerebras_never_uses_environment_credentials_or_another_endpoint(http, stage, changes):
    calls, install = http
    transport = install(lambda req: pytest.fail("No HTTP expected for incomplete Admin configuration"))
    with pytest.raises(AssistantError, match="AI_UNAVAILABLE"):
        await run_chat(stage, cerebras_config(**changes), transport)
    assert calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("purpose", ["vehicle_chatbot", "query_parser", "vehicle_reranker"])
@pytest.mark.parametrize("model,effort", [("qwen-3.8-27b", "none"), ("gpt-oss-120b", "low")])
async def test_admin_can_test_cerebras_for_chatbot_and_search(http, purpose, model, effort):
    calls, install = http
    install(lambda req: answer("completion"))
    result = await AiModelTestService().test(ModelTestRequest(
        purpose=purpose, provider="cerebras", model=model, api_key="test-key-11",
        base_url="https://api.cerebras.ai/v1"))
    assert result.ok and result.provider == "cerebras"
    assert result.model == model and json.loads(calls[0].content)["reasoning_effort"] == effort


@pytest.mark.anyio
async def test_admin_does_not_mistake_qwen_chat_completion_for_an_embedding(http):
    calls, install = http
    install(lambda req: pytest.fail("Qwen chat must not generate a vector"))
    result = await AiModelTestService().test(ModelTestRequest(
        purpose="embedding", provider="cerebras", model="qwen-3.8-27b", api_key="test-key-11",
        base_url="https://api.cerebras.ai/v1"))
    assert not result.ok and "embedding provider" in result.message
    assert calls == []
