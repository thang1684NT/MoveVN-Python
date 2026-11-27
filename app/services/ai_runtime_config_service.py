from __future__ import annotations

import time
import copy
import hashlib
from typing import Any

import httpx

from app.core.config import get_settings
from app.core.ai_resources import ai_http_client, shared_ai_request


_runtime_config_cache: dict[tuple, tuple[float, dict[str, Any]]] = {}


class AiRuntimeConfigService:
    def __init__(self, settings=None):
        self.settings = settings

    async def get(self, task_code: str, *, use_cache: bool = True) -> dict[str, Any] | None:
        settings = self.settings or get_settings()
        if not settings.ai_runtime_config_base_url:
            return None

        url = f"{settings.ai_runtime_config_base_url.rstrip('/')}/api/admin/ai/runtime-config/{task_code}"
        api_key = settings.ai_runtime_config_api_key or settings.internal_api_key
        cache_key = (url, hashlib.sha256(api_key.encode()).hexdigest())
        cached = _runtime_config_cache.get(cache_key)
        now = time.monotonic()
        if use_cache and cached and now - cached[0] <= settings.ai_runtime_config_cache_seconds:
            return copy.deepcopy(cached[1])

        async def fetch():
            try:
                async with ai_http_client(timeout=settings.request_timeout_seconds) as client:
                    response = await client.get(url, headers={"X-API-Key": api_key})
                    response.raise_for_status()
                    payload = response.json()
            except (httpx.HTTPError, ValueError):
                return None
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, dict):
                return None
            if use_cache:
                _runtime_config_cache[cache_key] = (time.monotonic(), data)
            return data

        data = await shared_ai_request(("runtime-config", cache_key), fetch) if use_cache else await fetch()
        return copy.deepcopy(data)

    @staticmethod
    def format_trace(task_code: str, runtime_config: dict[str, Any] | None, fallback: str) -> str:
        if not runtime_config:
            return fallback

        provider = runtime_config.get("provider") or "unknown"
        model = runtime_config.get("model") or "unknown"
        config_id = runtime_config.get("taskConfigId") or "unknown"
        key_id = runtime_config.get("providerKeyId")
        key_name = runtime_config.get("providerKeyName")
        key_mode = "auto" if runtime_config.get("providerKeyAutoSelected") else "selected"
        key_label = key_name or key_id or "none"
        return f"{provider}:{model} task={task_code} config={config_id} key={key_label} key_mode={key_mode}"
