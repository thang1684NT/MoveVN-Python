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
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


FALLBACK_ERRORS = {"AI_TIMEOUT", "AI_RATE_LIMITED", "AI_PROVIDER_ERROR", "AI_UNAVAILABLE",
                   "AI_INVALID_KEY", "AI_INVALID_RESPONSE"}
MIN_KEY_RETRY_SECONDS = 3.0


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
            reasons = {d.get("reason") for d in error.get("details", []) if isinstance(d, dict)}
            if error.get("code") in {"json_validate_failed", "json_generation_failed"}:
                return "AI_INVALID_RESPONSE"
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
    if not isinstance(runtime, dict) or not runtime:
        raise AssistantError("AI_UNAVAILABLE")
    configs = runtime.get("configs") or [runtime]
    if not isinstance(configs, list) or any(not isinstance(config, dict) for config in configs):
        raise AssistantError("AI_UNAVAILABLE")
    try:
        return sorted(configs, key=lambda c: (int(c.get("priority") or 100), int(c.get("fallbackOrder") or 1),
                                              int(c.get("taskConfigId") or 0)))
    except (ValueError, TypeError) as exc:
        raise AssistantError("AI_UNAVAILABLE") from exc


async def execute_ai_task(task_code, runtime, invoke, *, simulate_primary_failure=False, budget_seconds=22):
    from app.services.assistant_budget import remaining_seconds
    configs = ordered_configs(runtime)
    attempts = []
    seen = set()
    generation_fields = ("temperature", "maxTokens", "topP", "topK", "stopSequences", "responseFormat",
                         "systemPrompt", "userPromptTemplate", "outputSchema", "supportsTools", "isAvailable")

    def family(config):
        return (str(config.get("provider") or "").strip().lower(), str(config.get("model") or "").strip(),
                str(config.get("baseUrl") or "").rstrip("/"))

    for index, config in enumerate(configs):
        keys = config.get("apiKeys") or [{"id": config.get("providerKeyId"), "apiKey": config.get("apiKey")}]
        for key in keys:
            candidate = {**config, "apiKey": key.get("apiKey"), "providerKeyId": key.get("id")}
            # Duplicate admin rows/keys are not independent fallback capacity.
            # The identity stays request-local and is never emitted in telemetry.
            identity = (family(candidate), candidate.get("apiKey"), json.dumps(
                {field: candidate.get(field) for field in generation_fields}, sort_keys=True, default=str))
            if identity in seen:
                continue
            seen.add(identity)
            attempts.append((index, candidate))
    deadline = time.monotonic() + remaining_seconds(budget_seconds)
    family_deadlines = {}
    key_retry_reserved = set()
    last_error = AssistantError("AI_UNAVAILABLE")
    for attempt, (index, config) in enumerate(attempts, 1):
        started = time.monotonic()
        remaining = deadline - started
        if remaining <= 0:
            last_error = AssistantError("AI_TIMEOUT")
            break
        current_family = family(config)
        if current_family not in family_deadlines:
            has_alternative = any(family(other) != current_family for _, other in attempts[attempt:])
            family_deadlines[current_family] = started + remaining * .7 if has_alternative else deadline
        available = family_deadlines[current_family] - started
        if available <= 0:
            continue
        next_config = attempts[attempt][1].get("taskConfigId") if attempt < len(attempts) else None
        error = None
        try:
            if simulate_primary_failure and index == 0:
                raise AssistantError("AI_PROVIDER_ERROR")
            if config.get("isAvailable") is False:
                raise AssistantError("AI_UNAVAILABLE")
            # Share a model's window across its keys, rather than dividing every
            # LLM call into increasingly unusable slices as more keys are added.
            # A different provider/model retains its own fallback window.
            timeout = min(float(config.get("timeoutSeconds") or 30), available)
            # With no independent model left, allow one different credential to
            # recover a stalled call. Reserve once per family, never divide by
            # the number of configured keys or start an unusably short retry.
            later = [other for _, other in attempts[attempt:]]
            if (current_family not in key_retry_reserved
                    and not any(family(other) != current_family for other in later)
                    and any(other.get("apiKey") != config.get("apiKey") for other in later)
                    and available * .3 >= MIN_KEY_RETRY_SECONDS):
                timeout = min(timeout, available * .7)
                key_retry_reserved.add(current_family)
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
