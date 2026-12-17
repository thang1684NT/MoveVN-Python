"""Request-local LLM usage; missing provider telemetry never becomes measured zero.

Embedding usage and monetary costs are deliberately outside this token proxy.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import logging
import re
from uuid import uuid4


@dataclass
class Usage:
    tokens: int = 0
    complete: bool = True
    attempts: int = 0
    records: list[dict] = field(default_factory=list)


_usage: ContextVar[Usage | None] = ContextVar("assistant_llm_usage", default=None)
_trace: ContextVar[dict | None] = ContextVar("assistant_call_trace", default=None)
_call_budget: ContextVar[dict | None] = ContextVar("assistant_call_budget", default=None)
_call_reserve: ContextVar[int] = ContextVar("assistant_call_reserve", default=0)
logger = logging.getLogger(__name__)


@contextmanager
def call_budget_scope(limit=6):
    token = _call_budget.set({"limit": max(0, min(8, limit)), "used": 0})
    try:
        yield
    finally:
        _call_budget.reset(token)


@contextmanager
def reserve_calls(count):
    token = _call_reserve.set(count)
    try:
        yield
    finally:
        _call_reserve.reset(token)


def remaining_chat_calls() -> int | None:
    """Available physical calls, excluding any reserved for later verification."""
    budget = _call_budget.get()
    if budget is None:
        return None
    return max(0, budget["limit"] - budget["used"] - _call_reserve.get())


def before_chat_request():
    budget = _call_budget.get()
    if budget is not None:
        if remaining_chat_calls() == 0:
            from app.services.ai_task_executor import AssistantError
            raise AssistantError("AI_CALL_BUDGET_EXCEEDED")
        budget["used"] += 1


@contextmanager
def trace_scope(*, turn_id=None, stage=None, reason=None, **fields):
    trace = dict(_trace.get() or {})
    if turn_id is not None:
        trace["turn_id"] = turn_id if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", turn_id) else uuid4().hex
    if stage is not None:
        trace["stage"] = stage
    if reason is not None:
        trace["reason"] = reason
    token = _trace.set({**trace, **fields})
    try:
        yield
    finally:
        _trace.reset(token)


def trace_fields():
    return dict(_trace.get() or {})


def record_response(response, provider, model, elapsed_ms):
    """One event per physical chat request, including repairs and fallback calls."""
    try:
        payload = response.json() if len(response.content) <= 128000 else {}
    except (ValueError, TypeError):
        payload = {}
    total = extract_tokens(payload)
    note_tokens(total)
    def mapping(value):
        return value if isinstance(value, dict) else {}
    payload = mapping(payload)
    usage = mapping(payload.get("usage"))
    metadata = mapping(payload.get("usageMetadata"))
    choices = payload.get("choices")
    choices = choices if isinstance(choices, list) else []
    def count(value):
        return value if valid_tokens(value) else None
    event = {
        **trace_fields(), "provider": provider, "model": model,
        "status_code": response.status_code, "response_time": round(elapsed_ms),
        "input_tokens": count(usage.get("prompt_tokens", metadata.get("promptTokenCount"))),
        "output_tokens": count(usage.get("completion_tokens", metadata.get("candidatesTokenCount"))),
        "total_tokens": total, "usage_complete": total is not None,
        "cached_tokens": count(mapping(usage.get("prompt_tokens_details")).get("cached_tokens", metadata.get("cachedContentTokenCount"))),
        "reasoning_tokens": count(mapping(usage.get("completion_tokens_details")).get("reasoning_tokens", metadata.get("thoughtsTokenCount"))),
        "finish_reason": next((choice.get("finish_reason") for choice in choices
                               if isinstance(choice, dict)), None),
    }
    if usage_state := _usage.get():
        usage_state.records.append(event)
    logger.info("ai_model_call %s", json.dumps(event))


def record_failure(provider, model, elapsed_ms, error_type):
    note_tokens(None)
    event = {**trace_fields(), "provider": provider, "model": model,
        "response_time": round(elapsed_ms), "status_code": None, "error_type": error_type,
        "input_tokens": None, "output_tokens": None, "total_tokens": None, "usage_complete": False}
    if usage_state := _usage.get():
        usage_state.records.append(event)
    logger.info("ai_model_call %s", json.dumps(event))


@contextmanager
def usage_scope():
    usage = Usage()
    token = _usage.set(usage)
    try:
        yield usage
    finally:
        _usage.reset(token)


def valid_tokens(value) -> bool:
    return type(value) is int and 0 <= value <= 2_147_483_647


def note_tokens(value):
    usage = _usage.get()
    if usage is None:
        return
    usage.attempts += 1
    if valid_tokens(value):
        usage.tokens += value
    else:
        usage.complete = False


def usage_headers(usage: Usage) -> dict[str, str]:
    return {"X-Assistant-Tokens": str(usage.tokens), "X-Assistant-Usage-Complete": str(usage.complete).lower(),
            "X-Assistant-Model-Calls": str(usage.attempts)}


def extract_tokens(payload) -> int | None:
    if not isinstance(payload, dict):
        return None
    usage = payload.get("usage")
    value = usage.get("total_tokens") if isinstance(usage, dict) else None
    if not valid_tokens(value):
        metadata = payload.get("usageMetadata")
        value = metadata.get("totalTokenCount") if isinstance(metadata, dict) else None
    return value if valid_tokens(value) else None


def response_tokens(response) -> int | None:
    if len(response.content) > 128000:
        return None
    try:
        return extract_tokens(response.json())
    except (ValueError, TypeError):
        return None
