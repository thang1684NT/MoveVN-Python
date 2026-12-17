"""Execute the existing Task Config chain; credentials never enter log payloads."""
import asyncio
import copy
import hashlib
import json
import logging
from app.services.assistant_usage import remaining_chat_calls, trace_scope, trace_fields
import math
import time
from collections import OrderedDict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from weakref import WeakKeyDictionary

import httpx
from jsonschema.validators import validator_for
from jsonschema.exceptions import SchemaError
from referencing import Registry

logger = logging.getLogger(__name__)

# The API event loop owns these short-lived provider health hints. Only a hash of
# the exact credential is retained, and no generated response is cached here.
_rate_limit_cooldowns = WeakKeyDictionary()
_MAX_COOLDOWNS = 512
_DEFAULT_COOLDOWN_SECONDS = 15
_MAX_COOLDOWN_SECONDS = 60


class AssistantError(Exception):
    def __init__(self, code: str, *, retry_after_seconds: float | None = None,
                 provider_diagnostic: dict | None = None):
        self.code = code
        self.retry_after_seconds = retry_after_seconds
        self.provider_diagnostic = provider_diagnostic
        super().__init__(code)


FALLBACK_ERRORS = {"AI_TIMEOUT", "AI_RATE_LIMITED", "AI_PROVIDER_ERROR", "AI_UNAVAILABLE",
                   "AI_INVALID_KEY", "AI_INVALID_RESPONSE", "AI_REQUEST_REJECTED"}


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
        except (ValueError, TypeError, AttributeError, RecursionError):
            pass
    return http_error(response.status_code)


def response_exception(response: httpx.Response) -> AssistantError:
    code = response_error(response)
    retry_after = None
    if code == "AI_RATE_LIMITED" and (raw := response.headers.get("Retry-After")):
        try:
            retry_after = float(raw)
        except ValueError:
            try:
                instant = parsedate_to_datetime(raw)
                if instant.tzinfo is None:
                    instant = instant.replace(tzinfo=timezone.utc)
                retry_after = (instant - datetime.now(timezone.utc)).total_seconds()
            except (ValueError, TypeError, OverflowError):
                pass
        if retry_after is not None and (not math.isfinite(retry_after) or retry_after < 0):
            retry_after = None
    return AssistantError(code, retry_after_seconds=retry_after)


def _rate_limit_identity(config):
    return (str(config.get("provider") or "").lower(), str(config.get("baseUrl") or "").rstrip("/"),
            config.get("executedModel") or config.get("model"),
            hashlib.sha256(str(config.get("apiKey") or "").encode()).hexdigest())


def _cooldowns():
    loop = asyncio.get_running_loop()
    cache = _rate_limit_cooldowns.setdefault(loop, OrderedDict())
    now = time.monotonic()
    for key, expires in list(cache.items()):
        if expires <= now:
            cache.pop(key, None)
    return cache


def _remember_rate_limit(cache, identity, error):
    delay = error.retry_after_seconds
    if delay is None or not math.isfinite(delay) or delay <= 0:
        delay = _DEFAULT_COOLDOWN_SECONDS
    cache[identity] = time.monotonic() + min(_MAX_COOLDOWN_SECONDS, delay)
    cache.move_to_end(identity)
    while len(cache) > _MAX_COOLDOWNS:
        cache.popitem(last=False)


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
                          minimum_attempt_seconds=0, attempt_timeout_seconds=None, schema_fallback=False):
    configs = ordered_configs(runtime)
    cooldowns = _cooldowns()
    attempts = []
    for index, config in enumerate(configs):
        if config.get("isAvailable") is False:
            continue
        if config.get("apiKeys") == [] and not config.get("apiKey"):
            continue
        keys = config.get("apiKeys") or [{"id": config.get("providerKeyId"), "apiKey": config.get("apiKey")}]
        for key in keys:
            candidate = {**config, "apiKey": key.get("apiKey"), "providerKeyId": key.get("id")}
            candidate["providerKeyName"] = key.get("name") or (
                config.get("providerKeyName") if key.get("id") == config.get("providerKeyId") else None)
            attempts.append((index, candidate))
    deadline = time.monotonic() + budget_seconds
    last_error = AssistantError("AI_UNAVAILABLE")
    quota_error = None
    rejected_configs = set()
    rate_limited = set()
    attempted = 0

    def eligible(candidate_index, candidate):
        identity = _rate_limit_identity(candidate)
        return candidate_index not in rejected_configs and identity not in rate_limited and identity not in cooldowns

    for attempt, (index, config) in enumerate(attempts, 1):
        # A rejected payload/model does not become valid by changing credentials.
        # Keep the configured provider/model fallback, without retrying its sibling keys.
        identity = _rate_limit_identity(config)
        if index in rejected_configs or identity in rate_limited:
            continue
        if identity in cooldowns:
            last_error = AssistantError("AI_RATE_LIMITED", retry_after_seconds=max(0, cooldowns[identity] - time.monotonic()))
            quota_error = last_error
            continue
        if task_code == "vehicle_chatbot" and remaining_chat_calls() == 0:
            raise AssistantError("AI_CALL_BUDGET_EXCEEDED")
        attempted += 1
        started = time.monotonic()
        error = None
        try:
            if simulate_primary_failure and index == 0:
                raise AssistantError("AI_PROVIDER_ERROR")
            if config.get("isAvailable") is False:
                raise AssistantError("AI_UNAVAILABLE")
            remaining = deadline - started
            if remaining <= 0:
                raise AssistantError("AI_TIMEOUT")
            if attempt_timeout_seconds is not None:
                # An explicit per-request limit must not shrink as more keys are added.
                # The caller's overall deadline and a shorter Admin timeout still apply.
                timeout = min(float(config.get("timeoutSeconds") or 30), remaining, attempt_timeout_seconds)
            else:
                available = sum(eligible(i, candidate) for i, candidate in attempts[attempt - 1:])
                fair_slice = remaining / max(1, available)
                timeout = min(float(config.get("timeoutSeconds") or 30), remaining,
                              max(minimum_attempt_seconds, fair_slice))
            with trace_scope(task=task_code, task_config_id=config.get("taskConfigId"), api_key_id=config.get("providerKeyId"),
                             attempt=attempted, stage=trace_fields().get("stage", task_code),
                             reason="fallback" if attempted > 1 else trace_fields().get("reason", "initial")):
                async with asyncio.timeout(timeout):
                    options = {}
                    if schema_fallback:
                        options["has_backup"] = any(i != index and eligible(i, candidate)
                                                    for i, candidate in attempts[attempt:])
                    result = await invoke(copy.deepcopy(config), **options)
        except AssistantError as exc:
            error = exc
        except (TimeoutError, httpx.TimeoutException):
            error = AssistantError("AI_TIMEOUT")
        except httpx.HTTPStatusError as exc:
            error = response_exception(exc.response)
        except httpx.HTTPError:
            error = AssistantError("AI_PROVIDER_ERROR")
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, RecursionError):
            error = AssistantError("AI_INVALID_RESPONSE")
        if error is not None and (error.code == "AI_REQUEST_REJECTED" or
                                  (schema_fallback and error.code == "AI_INVALID_RESPONSE")):
            rejected_configs.add(index)
        if error is not None and error.code == "AI_RATE_LIMITED":
            rate_limited.add(identity)
            _remember_rate_limit(cooldowns, identity, error)
            quota_error = error
        exhausted = task_code == "vehicle_chatbot" and remaining_chat_calls() == 0
        next_config = None if exhausted else next((candidate.get("taskConfigId") for i, candidate in attempts[attempt:]
                                                   if eligible(i, candidate)), None)
        logger.info("ai_task_attempt %s", json.dumps({
            **trace_fields(), "reason": "fallback" if attempted > 1 else trace_fields().get("reason", "initial"),
            "task": task_code, "task_config_id": config.get("taskConfigId"), "priority": config.get("priority"),
            "provider": config.get("provider"), "model": config.get("executedModel", config.get("model")),
            "api_key_id": config.get("providerKeyId"), "attempt": attempted,
            "response_time": round((time.monotonic() - started) * 1000),
            "status": "failed" if error else "success", "error_type": error.code if error else None,
            "fallback_to": next_config if error and error.code in FALLBACK_ERRORS else None,
        }))
        if error is None:
            return result
        if error.code not in FALLBACK_ERRORS:
            raise error
        last_error = error
    # A broken/unsupported backup must not disguise temporary primary quota
    # exhaustion as an invalid customer request. Keep its scheduling metadata.
    if quota_error is not None and last_error.code in {"AI_REQUEST_REJECTED", "AI_UNAVAILABLE", "AI_INVALID_KEY"}:
        raise quota_error
    raise last_error
