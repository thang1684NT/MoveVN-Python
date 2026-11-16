from __future__ import annotations

import time
import copy
from typing import Any

import httpx

from app.core.config import get_settings


_runtime_config_cache: dict[str, tuple[float, dict[str, Any]]] = {}


class AiRuntimeConfigService:
    def __init__(self, settings=None):
        self.settings = settings

    async def get(self, task_code: str, *, use_cache: bool = True) -> dict[str, Any] | None:
        settings = self.settings or get_settings()
        if not settings.ai_runtime_config_base_url:
            return None

        cached = _runtime_config_cache.get(task_code)
        now = time.time()
        if use_cache and cached and now - cached[0] <= settings.ai_runtime_config_cache_seconds:
            return copy.deepcopy(cached[1])

        url = f"{settings.ai_runtime_config_base_url.rstrip('/')}/api/admin/ai/runtime-config/{task_code}"
        api_key = settings.ai_runtime_config_api_key or settings.internal_api_key
        try:
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
                response = await client.get(url, headers={"X-API-Key": api_key})
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError):
            return None

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return None

        if use_cache:
            _runtime_config_cache[task_code] = (now, data)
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
