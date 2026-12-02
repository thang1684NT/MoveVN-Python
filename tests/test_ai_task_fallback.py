import asyncio
import json
import logging
from unittest.mock import AsyncMock

import httpx
import pytest

from app.schemas.assistant import Completion, CompletionRequest, StepRequest
from app.schemas.ai import ModelTestRequest
from app.services.ai_model_test_service import AiModelTestService
from app.services.ai_provider_service import ChatCompletionResult
from app.services.ai_task_executor import AssistantError, execute_ai_task, response_error, response_exception
from app.services.assistant_service import AssistantService
from app.services.agent_service import AgentService

# Monotonic timestamps are floats; allow sub-microsecond subtraction rounding.
CLOCK_TOLERANCE = 1e-6


def request():
    return StepRequest.model_validate({"now": "2026-10-02T10:00:00+07:00", "userRole": "Customer",
        "state": {}, "messages": [{"role": "user", "content": "Find a car"}], "scratchpad": [], "iteration": 1,
        "tools": [{"name": "vehicles.search", "description": "Find cars", "parameters":
                   {"type": "object", "properties": {}, "additionalProperties": False}}]})


def response(message):
    return httpx.Response(200, json={"choices": [{"message": message}], "usage": {"total_tokens": 12}})


def config(id=1, priority=1, provider="groq", keys=(11, 12), **extra):
    return {"taskConfigId": id, "priority": priority, "provider": provider, "model": f"model-{id}",
            "apiKey": f"secret-{keys[0]}", "supportsTools": True, "timeoutSeconds": 5,
            "apiKeys": [{"id": k, "apiKey": f"secret-{k}"} for k in keys], **extra}


def runtime():
    return {"configs": [config(2, 2, "gemini", (21, 22), systemPrompt="BACKUP MUST NOT REPLACE PROMPT"),
                        config(systemPrompt="Primary style") ]}


def run(coro):
    return asyncio.run(coro)


def test_keys_are_exhausted_before_next_config_and_logs_never_contain_secrets(caplog):
    calls = []
    async def invoke(c):
        calls.append((c["taskConfigId"], c["providerKeyId"]))
        if c["providerKeyId"] != 21:
            raise AssistantError("AI_RATE_LIMITED")
        return "ok"
    with caplog.at_level(logging.INFO):
        assert run(execute_ai_task("vehicle_chatbot", runtime(), invoke)) == "ok"
    assert calls == [(1, 11), (1, 12), (2, 21)]
    assert "secret-" not in caplog.text
    logs = [json.loads(r.message.split("ai_task_attempt ")[1]) for r in caplog.records]
    assert logs[0]["fallback_to"] == 1 and logs[1]["fallback_to"] == 2
    assert logs[2]["status"] == "success"
    assert {"task", "task_config_id", "priority", "provider", "model", "api_key_id",
            "attempt", "response_time", "status", "error_type", "fallback_to"} <= logs[0].keys()


@pytest.mark.parametrize("code", ["AI_TIMEOUT", "AI_INVALID_KEY", "AI_RATE_LIMITED", "AI_PROVIDER_ERROR",
                                  "AI_UNAVAILABLE", "AI_INVALID_RESPONSE"])
def test_allowed_errors_fallback_and_return_immediately(code):
    calls = []
    async def invoke(c):
        calls.append(c["providerKeyId"])
        if len(calls) == 1:
            raise AssistantError(code)
        return "success"
    assert run(execute_ai_task("vehicle_chatbot", runtime(), invoke)) == "success"
    assert calls == [11, 12]


@pytest.mark.parametrize("code", ["AI_INPUT_TOO_LARGE", "AI_INVALID_SOURCE",
                                  "AI_MISSING_SOURCES", "AI_INVALID_TOOL"])
def test_other_errors_do_not_fallback(code):
    invoke = AsyncMock(side_effect=AssistantError(code))
    with pytest.raises(AssistantError, match=code):
        run(execute_ai_task("vehicle_chatbot", runtime(), invoke))
    assert invoke.call_count == 1


def test_rejected_request_skips_sibling_keys_but_keeps_configured_backup(caplog):
    calls = []

    async def invoke(config):
        calls.append((config["taskConfigId"], config["providerKeyId"]))
        if config["taskConfigId"] == 1:
            raise AssistantError("AI_REQUEST_REJECTED")
        return "backup"

    with caplog.at_level(logging.INFO):
        assert run(execute_ai_task("vehicle_chatbot", runtime(), invoke)) == "backup"
    assert calls == [(1, 11), (2, 21)]
    logs = [json.loads(record.message.split("ai_task_attempt ")[1]) for record in caplog.records]
    assert logs[0]["fallback_to"] == 2
    assert [entry["attempt"] for entry in logs] == [1, 2]


def test_rejected_requests_do_not_exhaust_all_keys_of_every_config():
    invoke = AsyncMock(side_effect=AssistantError("AI_REQUEST_REJECTED"))
    with pytest.raises(AssistantError, match="AI_REQUEST_REJECTED"):
        run(execute_ai_task("vehicle_chatbot", runtime(), invoke))
    assert invoke.call_count == 2


def test_all_failed_returns_existing_safe_error():
    invoke = AsyncMock(side_effect=AssistantError("AI_INVALID_KEY"))
    with pytest.raises(AssistantError, match="AI_INVALID_KEY"):
        run(execute_ai_task("vehicle_chatbot", runtime(), invoke))
    assert invoke.call_count == 4


def test_unusable_backup_does_not_hide_primary_quota_or_its_retry_after():
    async def invoke(candidate):
        if candidate["taskConfigId"] == 1:
            raise AssistantError("AI_RATE_LIMITED", retry_after_seconds=23)
        raise AssistantError("AI_REQUEST_REJECTED")

    with pytest.raises(AssistantError, match="AI_RATE_LIMITED") as failure:
        run(execute_ai_task("vehicle_chatbot", runtime(), invoke))
    assert failure.value.retry_after_seconds == 23


def test_timeout_reserves_time_for_backup():
    calls = []
    async def invoke(c):
        calls.append(c["taskConfigId"])
        if c["taskConfigId"] == 1:
            await asyncio.sleep(1)
        return "backup"
    chain = {"configs": [config(keys=(11,)), config(2, 2, keys=(21,))]}
    assert run(execute_ai_task("vehicle_chatbot", chain, invoke, budget_seconds=0.08)) == "backup"
    assert calls == [1, 2]


def test_explicit_attempt_timeout_is_not_divided_by_the_number_of_fallback_keys(monkeypatch):
    from contextlib import asynccontextmanager
    import app.services.ai_task_executor as executor

    limits, calls = [], []

    @asynccontextmanager
    async def capture_timeout(seconds):
        limits.append(seconds)
        yield

    monkeypatch.setattr(executor.asyncio, "timeout", capture_timeout)

    async def invoke(candidate):
        calls.append(candidate["providerKeyId"])
        if len(calls) < 5:
            raise AssistantError("AI_TIMEOUT")
        return "backup"

    chain = {"configs": [config(keys=(11, 12, 13, 14), timeoutSeconds=30),
                         config(2, 2, keys=(21,), timeoutSeconds=30)]}
    assert run(execute_ai_task("vehicle_reranker", chain, invoke, budget_seconds=30,
                              attempt_timeout_seconds=10)) == "backup"
    assert calls == [11, 12, 13, 14, 21]
    assert limits == [10] * 5


def test_explicit_attempt_timeout_still_respects_admin_and_overall_limits(monkeypatch):
    from contextlib import asynccontextmanager
    import app.services.ai_task_executor as executor

    limits = []

    @asynccontextmanager
    async def capture_timeout(seconds):
        limits.append(seconds)
        yield

    monkeypatch.setattr(executor.asyncio, "timeout", capture_timeout)
    assert run(execute_ai_task("vehicle_reranker", config(timeoutSeconds=2), AsyncMock(return_value="ok"),
                              budget_seconds=30, attempt_timeout_seconds=10)) == "ok"
    assert limits == [2]
    limits.clear()
    assert run(execute_ai_task("vehicle_reranker", config(timeoutSeconds=30), AsyncMock(return_value="ok"),
                              budget_seconds=0.05, attempt_timeout_seconds=10)) == "ok"
    assert 0 < limits[0] <= 0.05 + CLOCK_TOLERANCE


@pytest.mark.parametrize("bad", [None, "", "not-json", '{"content":""}', '{"content":7}'])
def test_completion_preserves_prompt_history_evidence_and_schema_across_providers(bad):
    cfg = runtime()
    primary = cfg["configs"][1]
    primary["apiKeys"] = primary["apiKeys"][:1]
    primary["outputSchema"] = json.dumps({"type": "object", "required": ["content"],
                                          "properties": {"content": {"const": "Correct answer"}}})
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [ChatCompletionResult(bad),
        ChatCompletionResult('{"content":"Correct answer","sources":[],"suggestHandoff":false}')]
    assistant = AssistantService(provider=provider, runtime_config=cfg)
    ctx = {"history": [{"role": "user", "content": "Find a rental"}], "sources": [],
           "toolResults": [{"name": "vehicles.search", "data": {"id": 8, "pricePerDay": 500000}}]}
    assert run(assistant._generate("Rules", ctx, Completion)).content == "Correct answer"
    first, second = [c.kwargs for c in provider.chat_completion_result.call_args_list]
    assert first["messages"] == second["messages"]
    assert first["provider"] == "groq" and second["provider"] == "gemini"
    assert "Primary style" in second["messages"][0]["content"]
    assert "BACKUP MUST NOT" not in second["messages"][0]["content"]
    assert "500000" in second["messages"][1]["content"]
    assert not first["retry_rate_limit"]


def test_valid_but_unexpected_answer_does_not_fallback():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(
        '{"content":"Please clarify","sources":[],"suggestHandoff":false}')
    assistant = AssistantService(provider=provider, runtime_config=runtime())
    result = run(assistant.complete(CompletionRequest(history=[{"role": "user", "content": "Hi"}], sources=[], toolResults=[])))
    assert result.content == "Please clarify"
    assert provider.chat_completion_result.call_count == 1


def test_agent_switches_to_gemini_with_identical_context_and_tool_schema():
    bodies = []
    def handler(req):
        bodies.append(json.loads(req.content))
        if "groq" in str(req.url):
            return httpx.Response(429)
        assert str(req.url) == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        assert req.headers["Authorization"] == "Bearer secret-21"
        return response({"tool_calls": [{"id": "a", "function": {"name": "vehicles_search", "arguments": '{}'}}]})
    rt = AsyncMock()
    rt.get.return_value = runtime()
    result = run(AgentService(runtime=rt, transport=httpx.MockTransport(handler)).step(request()))
    assert result.calls[0].name == "vehicles.search"
    assert len(bodies) == 3
    assert all(b["messages"] == bodies[0]["messages"] and b["tools"] == bodies[0]["tools"] for b in bodies)
    assert rt.get.return_value == runtime()  # Never mutate the cached runtime.


def test_simulated_primary_failure_skips_all_primary_keys_and_reports_backup():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(
        '{"content":"Hello","sources":[],"suggestHandoff":false}')
    result = run(AiModelTestService(provider).test(ModelTestRequest(purpose="vehicle_chatbot",
        provider="groq", model="model-1", runtime_config=runtime(), simulate_primary_failure=True)))
    assert result.ok and result.provider == "gemini" and result.model == "model-2"
    assert "Fallback -> config 2" in result.message
    assert provider.chat_completion_result.call_count == 1


def test_gemini_invalid_key_400_is_distinct_from_an_ordinary_bad_request():
    assert response_error(httpx.Response(400, json={"error": {"details": [{"reason": "API_KEY_INVALID"}]}})) == "AI_INVALID_KEY"
    assert response_error(httpx.Response(400, json={"error": {"status": "INVALID_ARGUMENT"}})) == "AI_REQUEST_REJECTED"


def test_ties_use_fallback_order_then_id():
    chain = {"configs": [config(3, 1, keys=(31,), fallbackOrder=2),
                         config(2, 1, keys=(21,), fallbackOrder=1),
                         config(1, 1, keys=(11,), fallbackOrder=1)]}
    calls = []
    async def invoke(c):
        calls.append(c["taskConfigId"])
        if c["taskConfigId"] != 3:
            raise AssistantError("AI_UNAVAILABLE")
        return "success"
    assert run(execute_ai_task("vehicle_chatbot", chain, invoke)) == "success"
    assert calls == [1, 2, 3]


def test_rate_limited_exact_credentials_are_not_retried_by_another_config_for_the_same_model():
    first = config(keys=(11, 12))
    second = config(2, 2, keys=(11, 12), model=first["model"])
    third = config(3, 3, keys=(11,), model="different-model")
    calls = []

    async def invoke(candidate):
        calls.append((candidate["taskConfigId"], candidate["providerKeyId"]))
        if candidate["model"] == "different-model":
            return "different model"
        raise AssistantError("AI_RATE_LIMITED")

    assert run(execute_ai_task("vehicle_chatbot", {"configs": [first, second, third]}, invoke)) == "different model"
    assert calls == [(1, 11), (1, 12), (3, 11)]


def test_cooldown_reuses_healthy_fallback_across_requests_then_retries_after_expiry():
    import app.services.ai_task_executor as executor
    calls = []
    chain = {"configs": [config(keys=(11,)), config(2, 2, keys=(21,))]}

    async def invoke(candidate):
        calls.append(candidate["taskConfigId"])
        if candidate["taskConfigId"] == 1:
            raise AssistantError("AI_RATE_LIMITED", retry_after_seconds=20)
        return "backup"

    async def exercise():
        assert await execute_ai_task("vehicle_chatbot", chain, invoke) == "backup"
        # NLU uses model; the native final stage explicitly stamps executedModel.
        final_stage = {"configs": [{**candidate, "executedModel": candidate["model"]} for candidate in chain["configs"]]}
        assert await execute_ai_task("vehicle_chatbot", final_stage, invoke) == "backup"
        assert calls == [1, 2, 2]
        cache = executor._rate_limit_cooldowns[asyncio.get_running_loop()]
        assert len(cache) == 1
        assert "secret-11" not in repr(cache)
        for identity in cache:
            cache[identity] = executor.time.monotonic() - 1
        assert await execute_ai_task("vehicle_chatbot", chain, invoke) == "backup"

    run(exercise())
    assert calls == [1, 2, 2, 1, 2]


def test_cooldown_does_not_cross_credentials_endpoints_or_executed_models():
    calls = []

    async def invoke(candidate):
        calls.append(candidate)
        if len(calls) == 1:
            raise AssistantError("AI_RATE_LIMITED")
        return "ok"

    async def exercise():
        original = config(keys=(11,), baseUrl="https://provider.example/v1", executedModel="first-step-model")
        with pytest.raises(AssistantError, match="AI_RATE_LIMITED"):
            await execute_ai_task("vehicle_chatbot", original, invoke)
        for changed in [{"executedModel": "final-model"}, {"baseUrl": "https://other.example/v1"},
                        {"apiKeys": [{"id": 11, "apiKey": "rotated-credential"}]}]:
            assert await execute_ai_task("vehicle_chatbot", {**original, **changed}, invoke) == "ok"
        with pytest.raises(AssistantError, match="AI_RATE_LIMITED") as error:
            await execute_ai_task("vehicle_chatbot", original, invoke)
        assert 0 < error.value.retry_after_seconds <= 15 + CLOCK_TOLERANCE

    run(exercise())
    assert len(calls) == 4


def test_cooldown_is_bounded_and_clamps_provider_retry_after():
    import app.services.ai_task_executor as executor

    async def exercise():
        cache = executor._cooldowns()
        for key in range(executor._MAX_COOLDOWNS + 10):
            executor._remember_rate_limit(cache, ("test", key), AssistantError("AI_RATE_LIMITED", retry_after_seconds=999999))
        assert len(cache) == executor._MAX_COOLDOWNS
        assert ("test", 0) not in cache
        # Float timestamp subtraction can exceed the exact cap by a few ULPs.
        assert all(0 < expiry - executor.time.monotonic() <= 60 + CLOCK_TOLERANCE for expiry in cache.values())

    run(exercise())


@pytest.mark.parametrize("retry_after,expected", [("4.25", 4.25), ("invalid", None), ("nan", None), ("-1", None)])
def test_retry_after_is_preserved_only_when_valid(retry_after, expected):
    error = response_exception(httpx.Response(429, headers={"Retry-After": retry_after}))
    assert error.code == "AI_RATE_LIMITED"
    assert error.retry_after_seconds == expected


def test_retry_after_http_date_is_supported():
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    error = response_exception(httpx.Response(429, headers={"Retry-After": format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30))}))
    assert 28 < error.retry_after_seconds <= 30


def test_http_status_failure_carries_retry_after_into_cooldown():
    calls = []

    async def invoke(candidate):
        calls.append(candidate["providerKeyId"])
        response = httpx.Response(429, headers={"Retry-After": "12"}, request=httpx.Request("POST", "https://example.invalid"))
        response.raise_for_status()

    async def exercise():
        for _ in range(2):
            with pytest.raises(AssistantError, match="AI_RATE_LIMITED") as error:
                await execute_ai_task("vehicle_chatbot", config(keys=(11,)), invoke)
            assert 0 < error.value.retry_after_seconds <= 12 + CLOCK_TOLERANCE

    run(exercise())
    assert calls == [11]


def test_unavailable_configs_do_not_consume_attempts_or_budget_slices():
    invoke = AsyncMock(return_value="backup")
    chain = {"configs": [config(isAvailable=False), config(2, 2, keys=(21,))]}
    assert run(execute_ai_task("vehicle_chatbot", chain, invoke)) == "backup"
    assert invoke.call_count == 1
    assert invoke.call_args.args[0]["taskConfigId"] == 2


def test_all_unavailable_configs_keep_existing_safe_error_without_attempting_keys():
    invoke = AsyncMock()
    with pytest.raises(AssistantError, match="AI_UNAVAILABLE"):
        run(execute_ai_task("vehicle_chatbot", {"configs": [config(isAvailable=False)]}, invoke))
    invoke.assert_not_awaited()
