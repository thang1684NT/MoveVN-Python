"""A request-local monotonic deadline shared by config, providers and repairs."""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import time
from datetime import datetime, timedelta, timezone

monotonic = time.monotonic

_deadline: ContextVar[float | None] = ContextVar("assistant_deadline", default=None)
_accepted_at: ContextVar[datetime | None] = ContextVar("assistant_accepted_at", default=None)


@contextmanager
def budget_scope(seconds: float, *, accepted_at: datetime | None = None):
    parent = _deadline.get()
    deadline = monotonic() + max(0, seconds)
    token = _deadline.set(min(parent, deadline) if parent is not None else deadline)
    accepted_token = None
    if accepted_at is not None or _accepted_at.get() is None:
        accepted_token = _accepted_at.set(accepted_at or datetime.now(timezone.utc))
    try:
        yield
    finally:
        _deadline.reset(token)
        if accepted_token is not None:
            _accepted_at.reset(accepted_token)


def accepted_at_utc() -> datetime:
    return _accepted_at.get() or datetime.now(timezone.utc)


def vietnam_reference_date() -> str:
    return accepted_at_utc().astimezone(timezone(timedelta(hours=7))).date().isoformat()


def remaining_seconds(cap: float = 60) -> float:
    from app.services.ai_task_executor import AssistantError
    deadline = _deadline.get()
    remaining = cap if deadline is None else min(cap, deadline - monotonic())
    if remaining <= 0:
        raise AssistantError("AI_TIMEOUT")
    return remaining


def within_budget(seconds: float):
    def decorate(fn):
        @wraps(fn)
        async def run(*args, **kwargs):
            from app.services.ai_task_executor import AssistantError
            with budget_scope(seconds):
                try:
                    async with asyncio.timeout(remaining_seconds(seconds)):
                        return await fn(*args, **kwargs)
                except TimeoutError as exc:
                    raise AssistantError("AI_TIMEOUT") from exc
        return run
    return decorate
