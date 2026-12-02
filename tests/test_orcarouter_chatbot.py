import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import httpx
import pytest

from app.schemas.ai import ModelTestRequest
from app.schemas.assistant import CompletionRequest
from app.services.agent_service import AgentService
from app.services.ai_model_test_service import AiModelTestService
from app.services.ai_provider_service import AiProviderService
from app.services.ai_task_executor import AssistantError
from app.services.assistant_service import AssistantService
from tests.test_agent import request, response


def config(id=1, provider="orcarouter", keys=(11,), **changes):
    return {"taskConfigId": id, "priority": id, "provider": provider, "model": "test-completion",
            "stepModel": "test-step", "supportsTools": True, "responseFormat": "json_object",
            "apiKey": f"test-key-{keys[0]}", "baseUrl": f"https://{provider}.invalid/v1/",
            "apiKeys": [{"id": key, "apiKey": f"test-key-{key}"} for key in keys], **changes}


@pytest.fixture
def http(monkeypatch):
    calls = []

    def install(handler):
        def record(req):
            calls.append(req)
            return handler(req)
        transport = httpx.MockTransport(record)

        @asynccontextmanager
        async def connection(**kwargs):
            async with httpx.AsyncClient(transport=transport) as client:
                yield client
        monkeypatch.setattr("app.services.ai_provider_service.ai_http_client", connection)
        return transport
    return calls, install


async def run_chat(stage, runtime, transport):
    if stage == "agent":
        source = AsyncMock()
        source.get.return_value = runtime
        return await AgentService(runtime=source, transport=transport).step(request(forceFinal=True))
    return await AssistantService(runtime_config=runtime).complete(CompletionRequest(
        history=[{"role": "user", "content": "Xin chào"}], sources=[], toolResults=[]))


def final_response():
    return response({"content": json.dumps({"type": "final", "content": "Xin chào bạn!",
        "sources": [], "suggestHandoff": False})})


@pytest.mark.anyio
@pytest.mark.parametrize("iteration,model", [(1, "test-step"), (2, "test-completion")])
async def test_orcarouter_agent_sends_native_tools_to_the_admin_endpoint_with_the_selected_model(http, iteration, model):
    calls, install = http
    transport = install(lambda req: response({"tool_calls": [{"id": "c1", "function": {
        "name": "vehicles_search", "arguments": '{"province":"Đà Nẵng"}'}}]}))
    source = AsyncMock()
    source.get.return_value = config()
    result = await AgentService(runtime=source, transport=transport).step(request(iteration=iteration))
    assert result.calls[0].name == "vehicles.search" and result.calls[0].args == {"province": "Đà Nẵng"}
    body = json.loads(calls[0].content)
    assert str(calls[0].url) == "https://orcarouter.invalid/v1/chat/completions"
    assert calls[0].headers["Authorization"] == "Bearer test-key-11"
    assert body["model"] == model and body["tool_choice"] == "auto"
    assert body["tools"][0]["function"]["name"] == "vehicles_search"
    assert "max_tokens" in body and "max_completion_tokens" not in body
    assert "reasoning_effort" not in body and "response_format" not in body


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["agent", "completion"])
async def test_orcarouter_chatbot_completes_with_json_using_admin_credentials(http, stage):
    calls, install = http
    transport = install(lambda req: final_response() if stage == "agent" else
        response({"content": '{"content":"Xin chào bạn!","sources":[],"suggestHandoff":false}'}))
    result = await run_chat(stage, config(maxTokens=750), transport)
    assert result.content == "Xin chào bạn!"
    body = json.loads(calls[0].content)
    assert body["model"] == "test-completion" and body["max_tokens"] == 750
    assert body["response_format"] == {"type": "json_object"} and "tools" not in body
    assert str(calls[0].url) == "https://orcarouter.invalid/v1/chat/completions"
    assert calls[0].headers["Authorization"] == "Bearer test-key-11"
    assert "test-key-11" not in json.dumps(body)


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["agent", "completion"])
@pytest.mark.parametrize("failure", [401, 429, 500, "timeout", "invalid_response"])
async def test_orcarouter_chatbot_rotates_keys_on_provider_failures(http, stage, failure):
    calls, install = http
    def handler(req):
        if req.headers["Authorization"] == "Bearer test-key-11":
            if failure == "timeout":
                raise httpx.ReadTimeout("mock timeout", request=req)
            return httpx.Response(200 if failure == "invalid_response" else failure, json={})
        return final_response() if stage == "agent" else response({"content": '{"content":"Xin chào bạn!","sources":[],"suggestHandoff":false}'})
    result = await run_chat(stage, config(keys=(11, 12)), install(handler))
    assert result.content == "Xin chào bạn!"
    assert [req.headers["Authorization"] for req in calls] == ["Bearer test-key-11", "Bearer test-key-12"]


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["agent", "completion"])
@pytest.mark.parametrize("primary,backup", [("groq", "orcarouter"), ("orcarouter", "groq")])
async def test_chatbot_preserves_context_when_falling_back_to_or_from_orcarouter(http, stage, primary, backup):
    calls, install = http
    def handler(req):
        if req.url.host == f"{primary}.invalid":
            return httpx.Response(429)
        return final_response() if stage == "agent" else response({"content": '{"content":"Xin chào bạn!","sources":[],"suggestHandoff":false}'})
    runtime = {"configs": [config(provider=primary), config(2, provider=backup, keys=(21,))]}
    result = await run_chat(stage, runtime, install(handler))
    assert result.content == "Xin chào bạn!"
    assert [req.url.host for req in calls] == [f"{primary}.invalid", f"{backup}.invalid"]
    bodies = [json.loads(req.content) for req in calls]
    assert bodies[0]["messages"] == bodies[1]["messages"]
    assert bodies[0]["response_format"] == bodies[1]["response_format"]


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["agent", "completion"])
@pytest.mark.parametrize("base_url", [None, "", "/relative/v1", "ftp://orcarouter.invalid/v1"])
async def test_orcarouter_without_an_admin_http_endpoint_never_calls_another_provider(http, stage, base_url):
    calls, install = http
    transport = install(lambda req: pytest.fail("An invalid OrcaRouter endpoint must not send HTTP requests"))
    with pytest.raises(AssistantError, match="AI_UNAVAILABLE"):
        await run_chat(stage, config(baseUrl=base_url), transport)
    assert calls == []


@pytest.mark.anyio
async def test_orcarouter_agent_does_not_bypass_tool_capability_checks(http):
    calls, install = http
    source = AsyncMock()
    source.get.return_value = config(supportsTools=False)
    with pytest.raises(AssistantError, match="AI_TOOLS_UNSUPPORTED"):
        await AgentService(runtime=source, transport=install(lambda req: pytest.fail("No HTTP expected"))).step(request())
    assert calls == []


@pytest.mark.anyio
async def test_admin_model_test_accepts_orcarouter_and_validates_the_chatbot_answer(http):
    calls, install = http
    install(lambda req: response({"content": '{"content":"Xin chào bạn!","sources":[],"suggestHandoff":false}'}))
    result = await AiModelTestService(AiProviderService()).test(ModelTestRequest(
        purpose="vehicle_chatbot", provider="orcarouter", model="test-completion", api_key="test-key-11",
        base_url="https://orcarouter.invalid/v1", prompt="Xin chào"))
    assert result.ok and result.provider == "orcarouter" and result.model == "test-completion"
    assert calls[0].headers["Authorization"] == "Bearer test-key-11"
