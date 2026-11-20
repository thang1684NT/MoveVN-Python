"""Execute the existing Task Config chain; credentials never enter log payloads."""
import asyncio
import copy
import json
import logging
import time

import httpx
from jsonschema.validators import validator_for
from jsonschema.exceptions import SchemaError
from referencing import Registry

logger = logging.getLogger(__name__)


class AssistantError(Exception):
    def __init__(self, code: str, *, retry_after_seconds: float | None = None):
        self.code = code
        self.retry_after_seconds = retry_after_seconds
        super().__init__(code)


FALLBACK_ERRORS = {"AI_TIMEOUT", "AI_RATE_LIMITED", "AI_PROVIDER_ERROR", "AI_UNAVAILABLE",
                   "AI_INVALID_KEY", "AI_INVALID_RESPONSE"}


def http_error(status: int) -> str:
    if status in (401, 403):
        return "AI_INVALID_KEY"
    if status == 429:
        return "AI_RATE_LIMITED"
    if status == 413:
        return "AI_INPUT_TOO_LARGE"
    if status in (408, 504):
        return "AI_TIMEOUT"
    return "AI_PROVIDER_ERROR" if status >= 500 else "AI_REQUEST_REJECTED"


def response_error(response: httpx.Response) -> str:
    # Gemini may return 400 for an unusable key. Classify known machine codes only;
    # an ordinary bad request must not trigger fallback.
    if response.status_code == 400 and len(response.content) <= 16000:
        try:
            error = response.json().get("error", {})
            if error.get("code") == "tool_use_failed":
                # Sampling-dependent hallucinated tool call; another key may generate
                # a valid call, and AgentService already recovered a usable final answer.
                return "AI_INVALID_RESPONSE"
            reasons = {d.get("reason") for d in error.get("details", []) if isinstance(d, dict)}
            if (reasons & {"API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_SERVICE_BLOCKED"}
                    or error.get("code") == "invalid_api_key" or error.get("status") == "UNAUTHENTICATED"):
                return "AI_INVALID_KEY"
        except (ValueError, TypeError, AttributeError):
            pass
    return http_error(response.status_code)


def output_validator(raw):
    if not raw:
        return None
    try:
        schema = json.loads(raw) if isinstance(raw, str) else raw
        cls = validator_for(schema)
        cls.check_schema(schema)
        return cls(schema, registry=Registry())
    except (ValueError, TypeError, SchemaError) as exc:
        raise AssistantError("AI_UNAVAILABLE") from exc


def validate_output(validator, payload):
    if validator is not None:
        try:
            validator.validate(payload)
        except Exception as exc:
            raise AssistantError("AI_INVALID_RESPONSE") from exc


def ordered_configs(runtime):
    if not runtime:
        raise AssistantError("AI_UNAVAILABLE")
    configs = runtime.get("configs") or [runtime]
    return sorted(configs, key=lambda c: (c.get("priority", 100), c.get("fallbackOrder", 1),
                                          c.get("taskConfigId", 0)))


async def execute_ai_task(task_code, runtime, invoke, *, simulate_primary_failure=False, budget_seconds=22,
                          minimum_attempt_seconds=0):
    configs = ordered_configs(runtime)
    attempts = []
    for index, config in enumerate(configs):
        keys = config.get("apiKeys") or [{"id": config.get("providerKeyId"), "apiKey": config.get("apiKey")}]
        for key in keys:
            candidate = {**config, "apiKey": key.get("apiKey"), "providerKeyId": key.get("id")}
            attempts.append((index, candidate))
    deadline = time.monotonic() + budget_seconds
    last_error = AssistantError("AI_UNAVAILABLE")
    for attempt, (index, config) in enumerate(attempts, 1):
        started = time.monotonic()
        next_config = attempts[attempt][1].get("taskConfigId") if attempt < len(attempts) else None
        error = None
        try:
            if simulate_primary_failure and index == 0:
                raise AssistantError("AI_PROVIDER_ERROR")
            if config.get("isAvailable") is False:
                raise AssistantError("AI_UNAVAILABLE")
            remaining = deadline - started
            if remaining <= 0:
                raise AssistantError("AI_TIMEOUT")
            fair_slice = remaining / (len(attempts) - attempt + 1)
            timeout = min(float(config.get("timeoutSeconds") or 30), remaining,
                          max(minimum_attempt_seconds, fair_slice))
            async with asyncio.timeout(timeout):
                result = await invoke(copy.deepcopy(config))
        except AssistantError as exc:
            error = exc
        except (TimeoutError, httpx.TimeoutException):
            error = AssistantError("AI_TIMEOUT")
        except httpx.HTTPStatusError as exc:
            error = AssistantError(response_error(exc.response))
        except httpx.HTTPError:
            error = AssistantError("AI_PROVIDER_ERROR")
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            error = AssistantError("AI_INVALID_RESPONSE")
        logger.info("ai_task_attempt %s", json.dumps({
            "task": task_code, "task_config_id": config.get("taskConfigId"), "priority": config.get("priority"),
            "provider": config.get("provider"), "model": config.get("executedModel", config.get("model")),
            "api_key_id": config.get("providerKeyId"), "attempt": attempt,
            "response_time": round((time.monotonic() - started) * 1000),
            "status": "failed" if error else "success", "error_type": error.code if error else None,
            "fallback_to": next_config if error and error.code in FALLBACK_ERRORS else None,
        }))
        if error is None:
            return result
        if error.code not in FALLBACK_ERRORS:
            raise error
        last_error = error
    raise last_error
