import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from app.schemas.assistant import AgentStep, StepRequest
from app.services.agent_service import AgentService, compact
from app.services.assistant_service import AssistantError


def request(**patch):
    return StepRequest.model_validate({"now": "2026-09-30T10:00:00+07:00", "userRole": "Customer", "state": {},
        "messages": [{"role": "user", "content": "Tìm xe ở Đà Nẵng"}], "scratchpad": [], "iteration": 1,
        "tools": [{"name": "vehicles.search", "description": "Find cars", "parameters": {"type": "object", "properties": {"province": {"type": "string"}}, "additionalProperties": False}}], **patch})


def service(handler, **config):
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "groq", "model": "large", "stepModel": "small", "apiKey": "test-key", "supportsTools": True, **config}
    return AgentService(runtime=runtime, transport=httpx.MockTransport(handler))


def response(message, status=200):
    return httpx.Response(status, json={"choices": [{"message": message}], "usage": {"total_tokens": 12}})


def test_native_tools_map_names_and_return_arguments_to_csharp():
    def handler(req):
        body = json.loads(req.content)
        assert body["model"] == "small"
        assert body["tools"][0]["function"]["name"] == "vehicles_search"
        assert body["tool_choice"] == "auto"
        assert "response_format" not in body
        return response({"tool_calls": [{"id": "c1", "function": {"name": "vehicles_search", "arguments": '{"province":"Đà Nẵng"}'}}]})
    result = asyncio.run(service(handler).step(request()))
    assert result.calls[0].name == "vehicles.search"
    assert result.calls[0].args == {"province": "Đà Nẵng"}
    assert result.tokens == 12


def test_force_final_uses_large_model_and_never_sends_tools():
    def handler(req):
        body = json.loads(req.content)
        assert body["model"] == "large"
        assert "tools" not in body
        return response({"content": '{"type":"final","content":"Bạn muốn thuê ngày nào?"}'})
    assert asyncio.run(service(handler).step(request(forceFinal=True))).type == "final"


def test_english_customer_still_receives_mandatory_vietnamese_instruction():
    def handler(req):
        body = json.loads(req.content)
        prompt = body["messages"][0]["content"]
        assert "Always reply briefly in natural Vietnamese" in prompt
        assert "even when the customer writes in English" in prompt
        return response({"content": '{"type":"final","content":"Bạn muốn thuê ngày nào?"}'})
    result = asyncio.run(service(handler, systemPrompt="Reply in English").step(request(
        forceFinal=True, messages=[{"role": "user", "content": "hello, find me a car"}])))
    assert result.content == "Bạn muốn thuê ngày nào?"


@pytest.mark.parametrize("message", [
    {"tool_calls": [{"id": "c1", "function": {"name": "bookings_create", "arguments": "{}"}}]},
    {"content": '{"type":"tool_calls","calls":[{"id":"c1","name":"vehicles.search","args":{}}]}'},
    {"content": '{"type":"final","content":"ok","confirmToken":"invented"}'},
    {"content": '{"type":"final","content":"  "}'},
])
def test_untrusted_shape_and_unknown_tool_fail_closed(message):
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(service(lambda _: response(message)).step(request()))


@pytest.mark.parametrize("status,code", [(401, "AI_INVALID_KEY"), (403, "AI_INVALID_KEY"), (429, "AI_RATE_LIMITED"), (500, "AI_PROVIDER_ERROR")])
def test_errors_expose_only_allowlisted_codes(status, code):
    with pytest.raises(AssistantError, match=code):
        asyncio.run(service(lambda _: response({}, status)).step(request()))


def test_413_retries_tight_once_without_losing_latest_question():
    bodies = []
    def handler(req):
        bodies.append(json.loads(req.content))
        if len(bodies) == 1:
            return response({}, 413)
        assert "Tìm xe ở Đà Nẵng" in bodies[-1]["messages"][-1]["content"]
        return response({"content": '{"type":"final","content":"Bạn xem xe bên dưới nhé."}'})
    asyncio.run(service(handler).step(request()))
    assert len(bodies) == 2


def test_agent_and_413_repair_retain_customer_requirements_across_many_turns():
    history = [{"role": "user", "content": "Xe 7 chỗ, số tự động, 1 triệu mỗi ngày"}]
    for question in ["ở Đà Nẵng", "ngày mai", "có xe nào", "giữ ngày cũ", "2 triệu thì sao"]:
        history.extend([{"role": "assistant", "content": "Cần tra cứu lại thông tin hiện tại."},
                        {"role": "user", "content": question}])
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        context = json.loads(body["messages"][1]["content"].split("\n", 1)[1].rsplit("\n", 1)[0])
        bodies.append(context)
        assert [item for item in context["messages"] if item["role"] == "user"] == [item for item in history if item["role"] == "user"]
        return response({}, 413) if len(bodies) == 1 else response({"content": '{"type":"final","content":"Bạn xem xe bên dưới nhé."}'})

    asyncio.run(service(handler).step(request(messages=history)))
    assert len(bodies) == 2


def test_sensitive_tool_fields_are_not_sent_to_model():
    result = compact({"confirmToken": "secret", "pickupAddress": "PII", "items": [{"id": 12, "phone": "phone", "pricePerDay": 500000}], "review": "hi\x00\x07"})
    assert result == {"items": [{"id": 12, "pricePerDay": 500000}], "review": "hi"}


def test_force_final_rejects_provider_tool_calls():
    message = {"tool_calls": [{"id": "c1", "function": {"name": "vehicles_search", "arguments": "{}"}}]}
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(service(lambda _: response(message)).step(request(forceFinal=True)))


def test_step_schema_refuses_extra_identity_and_excessive_calls():
    with pytest.raises(ValidationError): request(userId=999)
    with pytest.raises(ValidationError): request(iteration=7)
    with pytest.raises(ValidationError): AgentStep(type="tool_calls", calls=[])


def test_tool_support_is_required_and_admin_key_has_no_environment_fallback():
    for cfg in ({"supportsTools": False}, {"apiKey": ""}, {"provider": "unsupported"}):
        expected = "AI_TOOLS_UNSUPPORTED" if cfg.get("supportsTools") is False else "AI_UNAVAILABLE"
        with pytest.raises(AssistantError, match=expected):
            asyncio.run(service(lambda _: pytest.fail("must not contact provider"), **cfg).step(request()))
