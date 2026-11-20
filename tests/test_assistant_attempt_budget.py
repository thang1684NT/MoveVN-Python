import asyncio

import pytest
import httpx
import app.services.ai_task_executor as executor

from app.services.ai_task_executor import AssistantError, execute_ai_task, response_error


def candidate(config_id=1, model="same-model", **extra):
    return {"taskConfigId": config_id, "priority": config_id, "provider": "groq", "model": model,
            "timeoutSeconds": 30, "apiKeys": [{"id": n, "apiKey": f"synthetic-key-{n}"} for n in range(4)], **extra}


def test_adding_equivalent_keys_does_not_divide_a_healthy_models_time_budget():
    async def check():
        calls = 0

        async def invoke(config):
            nonlocal calls
            calls += 1
            await asyncio.sleep(.09)
            return "healthy response"

        result = await execute_ai_task("vehicle_chatbot", {"configs": [candidate(), candidate(2)]}, invoke,
                                       budget_seconds=.4)
        assert result == "healthy response"
        assert calls == 1

    asyncio.run(check())


def test_duplicate_configs_do_not_retry_the_same_model_key_and_generation_settings():
    calls = []

    async def invoke(config):
        calls.append(config["providerKeyId"])
        raise AssistantError("AI_RATE_LIMITED")

    with pytest.raises(AssistantError, match="AI_RATE_LIMITED"):
        asyncio.run(execute_ai_task("vehicle_chatbot", {"configs": [candidate(), candidate(2)]}, invoke))
    assert calls == [0, 1, 2, 3]


def test_slow_model_cannot_spend_backup_time_on_each_of_its_extra_keys():
    async def check():
        calls = []

        async def invoke(config):
            calls.append(config["model"])
            if config["model"] == "slow":
                await asyncio.sleep(2)
            return "backup response"

        result = await execute_ai_task("vehicle_chatbot",
            {"configs": [candidate(model="slow"), candidate(2, model="backup")]}, invoke, budget_seconds=.2)
        assert result == "backup response"
        assert calls == ["slow", "backup"]

    asyncio.run(check())


def test_distinct_generation_settings_remain_distinct_fallbacks():
    calls = []

    async def invoke(config):
        calls.append(config["temperature"])
        if config["temperature"] == .1:
            raise AssistantError("AI_INVALID_RESPONSE")
        return "recovered"

    assert asyncio.run(execute_ai_task("vehicle_chatbot", {"configs": [candidate(temperature=.1),
        candidate(2, temperature=.2)]}, invoke)) == "recovered"
    assert calls == [.1] * 4 + [.2]


def test_slow_key_leaves_one_usable_retry_with_a_different_key(monkeypatch):
    monkeypatch.setattr(executor, "MIN_KEY_RETRY_SECONDS", .03, raising=False)

    async def check():
        calls = []

        async def invoke(config):
            calls.append(config["providerKeyId"])
            if config["providerKeyId"] == 0:
                await asyncio.sleep(1)
            return "recovered with another key"

        result = await execute_ai_task("vehicle_chatbot", {"configs": [candidate()]}, invoke, budget_seconds=.2)
        assert result == "recovered with another key"
        assert calls == [0, 1]

    asyncio.run(check())


def test_tiny_budget_does_not_split_into_unusable_key_retries(monkeypatch):
    monkeypatch.setattr(executor, "MIN_KEY_RETRY_SECONDS", .4)

    async def check():
        calls = []

        async def invoke(config):
            calls.append(config["providerKeyId"])
            await asyncio.sleep(.45)
            return "healthy response"

        assert await execute_ai_task("vehicle_chatbot", {"configs": [candidate()]}, invoke, budget_seconds=.6) == "healthy response"
        assert calls == [0]

    asyncio.run(check())


@pytest.mark.parametrize("code", ["json_validate_failed", "json_generation_failed"])
def test_provider_generated_invalid_json_can_use_the_configured_fallback(code):
    assert response_error(httpx.Response(400, json={"error": {"code": code}})) == "AI_INVALID_RESPONSE"
    assert response_error(httpx.Response(400, json={"error": {"code": "invalid_request_error"}})) == "AI_REQUEST_REJECTED"
