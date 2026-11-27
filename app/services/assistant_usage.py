"""Request-local LLM usage; missing provider telemetry never becomes measured zero.

Embedding usage and monetary costs are deliberately outside this token proxy.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class Usage:
    tokens: int = 0
    complete: bool = True
    attempts: int = 0


_usage: ContextVar[Usage | None] = ContextVar("assistant_llm_usage", default=None)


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
    return {"X-Assistant-Tokens": str(usage.tokens), "X-Assistant-Usage-Complete": str(usage.complete).lower()}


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
