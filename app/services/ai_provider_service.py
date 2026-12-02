from __future__ import annotations

import asyncio
import json
import logging
import re
import time

from app.services.assistant_usage import record_response, record_failure, trace_scope, trace_fields
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import get_settings
from app.core.ai_resources import ai_http_client
from app.schemas.ai import EmbedResponse
from app.services.ai_task_executor import AssistantError, response_error, response_exception
from app.services.provider_diagnostics import gemini_embedding_diagnostic, safe_provider_message

logger = logging.getLogger(__name__)

MAX_RATE_LIMIT_DELAY_SECONDS = 15
CHAT_PROVIDERS = frozenset({"groq", "gemini", "openrouter", "orcarouter", "cerebras"})


def cerebras_request_options(model: str) -> dict[str, Any]:
    # JSON mode is non-streaming. Qwen's default high reasoning can consume the
    # structured task's token/time budget before it produces any JSON or tool call.
    options: dict[str, Any] = {"stream": False}
    if model == "qwen-3.8-27b":
        options["reasoning_effort"] = "none"
    elif model == "gpt-oss-120b":
        # Cerebras GPT OSS does not support disabling reasoning.
        options["reasoning_effort"] = "low"
    return options


def is_valid_api_base_url(value: str | None) -> bool:
    if not value:
        return False
    try:
        url = httpx.URL(value.strip())
        return url.scheme in {"http", "https"} and bool(url.host)
    except (TypeError, ValueError, httpx.InvalidURL):
        return False


async def post_chat_request(client, url, *, headers, payload, provider):
    from app.services.assistant_usage import before_chat_request
    before_chat_request()
    started = time.monotonic()
    model = payload.get("model") or url.rsplit("/models/", 1)[-1].split(":", 1)[0]
    try:
        response = await client.post(url, headers=headers, json=payload)
    except (httpx.HTTPError, asyncio.CancelledError) as exc:
        code = "AI_TIMEOUT" if isinstance(exc, (httpx.TimeoutException, asyncio.CancelledError)) else "AI_PROVIDER_ERROR"
        record_failure(provider, model, (time.monotonic() - started) * 1000, code)
        raise
    record_response(response, provider, model, (time.monotonic() - started) * 1000)
    return response


async def _post_with_rate_limit_retry(client: httpx.AsyncClient, url: str, *,
                                      headers: dict[str, str], payload: dict[str, Any],
                                      provider: str) -> httpx.Response:
    """POST once; on 429 honour Retry-After (capped) and retry a single time."""
    response = await post_chat_request(client, url, headers=headers, payload=payload, provider=provider)
    if response.status_code != 429:
        return response
    delay = 2.0
    try:
        delay = float(response.headers.get("retry-after", "2"))
    except (TypeError, ValueError):
        delay = 2.0
    delay = min(max(delay, 1.0), MAX_RATE_LIMIT_DELAY_SECONDS)
    logger.warning("%s rate limited; backing off %.0fs before one retry", provider, delay)
    await asyncio.sleep(delay)
    with trace_scope(reason="rate_limit_retry"):
        return await post_chat_request(client, url, headers=headers, payload=payload, provider=provider)


async def _post_chat(client, url, *, headers, payload, provider, retry_rate_limit):
    if retry_rate_limit:
        return await _post_with_rate_limit_retry(client, url, headers=headers, payload=payload, provider=provider)
    return await post_chat_request(client, url, headers=headers, payload=payload, provider=provider)


@dataclass
class ChatCompletionResult:
    content: str | None
    error: str | None = None
    error_code: str | None = None
    retry_after_seconds: float | None = None


def rate_limit_delay(response: httpx.Response) -> float | None:
    """Safe scheduling metadata only; never copies a provider body or credential."""
    if response.status_code != 429:
        return None
    raw = response.headers.get("retry-after") or response.headers.get("x-ratelimit-reset-tokens")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        parts = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", raw)
        return sum(float(value) * {"h": 3600, "m": 60, "s": 1, "ms": .001}[unit] for value, unit in parts) if parts else None


class AiProviderService:
    async def chat_completion(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_sequences: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> str | None:
        result = await self.chat_completion_result(
            provider,
            model,
            messages,
            temperature,
            max_tokens,
            top_p,
            top_k,
            stop_sequences,
            api_key,
            base_url,
            retry_rate_limit=not raise_on_error,
        )
        if raise_on_error and not result.content:
            raise AssistantError(result.error_code or "AI_INVALID_RESPONSE",
                                 retry_after_seconds=result.retry_after_seconds)
        return result.content

    async def chat_completion_result(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_sequences: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        retry_rate_limit: bool = True,
        reasoning_effort: str | None = None,
    ) -> ChatCompletionResult:
        settings = get_settings()
        provider_key = provider.lower()
        if provider_key == "gemini":
            return await self._gemini_chat_completion_result(
                model,
                messages,
                temperature,
                max_tokens,
                top_p,
                top_k,
                stop_sequences,
                api_key,
                base_url,
                retry_rate_limit,
            )

        if provider_key == "groq":
            selected_api_key = api_key or settings.ai_groq_api_key
            selected_base_url = base_url or settings.ai_groq_base_url
        elif provider_key == "openrouter":
            selected_api_key = api_key or settings.ai_openrouter_api_key
            selected_base_url = base_url or settings.ai_openrouter_base_url
        elif provider_key in {"orcarouter", "cerebras"}:
            # Routed entirely by the admin provider row: base URL and key come from the DB.
            if not api_key or not is_valid_api_base_url(base_url):
                return ChatCompletionResult(None, f"{provider} requires an API key and an HTTP(S) Base URL.", "AI_UNAVAILABLE")
            selected_api_key = api_key
            selected_base_url = base_url.strip()
        else:
            return ChatCompletionResult(None, f"Unsupported provider: {provider}")

        if not selected_api_key:
            return ChatCompletionResult(None, f"{provider.upper()} API key is not configured.")

        try:
            async with ai_http_client(timeout=settings.request_timeout_seconds) as client:
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "response_format": {"type": "json_object"},
                }
                if max_tokens:
                    payload["max_tokens" if provider_key in ("openrouter", "orcarouter") else "max_completion_tokens"] = max_tokens
                if top_p is not None:
                    payload["top_p"] = top_p
                if reasoning_effort is not None and provider_key == "groq" and model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
                    payload["reasoning_effort"] = reasoning_effort
                    payload["include_reasoning"] = False
                if provider_key == "cerebras":
                    payload.update(cerebras_request_options(model))
                if stop_sequences:
                    payload["stop"] = [item.strip() for item in stop_sequences.split("\n") if item.strip()]
                response = await _post_chat(
                    client,
                    f"{selected_base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {selected_api_key}"},
                    payload=payload,
                    provider=provider_key, retry_rate_limit=retry_rate_limit,
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500] if exc.response is not None else ""
            code = response_error(exc.response)
            return ChatCompletionResult(None, f"{provider} HTTP {exc.response.status_code}: {body}", code,
                                        retry_after_seconds=rate_limit_delay(exc.response))
        except httpx.TimeoutException:
            return ChatCompletionResult(None, "AI request timed out.", "AI_TIMEOUT")
        except httpx.HTTPError as exc:
            return ChatCompletionResult(None, "Provider network error.", "AI_PROVIDER_ERROR")

        choices = payload.get("choices") or []
        if not choices:
            return ChatCompletionResult(None, f"{provider} returned no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not content:
            return ChatCompletionResult(None, f"{provider} returned empty content.")
        return ChatCompletionResult(content)

    async def embed_with_gemini(
        self,
        text: str,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> EmbedResponse | None:
        settings = get_settings()
        selected_api_key = api_key or settings.ai_gemini_api_key
        selected_base_url = base_url or settings.ai_gemini_base_url
        if not selected_api_key:
            if raise_on_error:
                raise AssistantError("AI_UNAVAILABLE")
            return None

        url = f"{selected_base_url.rstrip('/')}/models/{model}:embedContent"
        try:
            async with ai_http_client(timeout=settings.request_timeout_seconds) as client:
                response = await client.post(
                    url,
                    headers={"x-goog-api-key": selected_api_key},
                    json={
                        "model": f"models/{model}",
                        "content": {"parts": [{"text": text}]},
                        "outputDimensionality": settings.ai_embedding_dimension,
                    },
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                error = response_exception(exc.response)
                diagnostic = gemini_embedding_diagnostic(exc.response, api_key=selected_api_key, input_text=text)
            else:
                code = "AI_TIMEOUT" if isinstance(exc, httpx.TimeoutException) else "AI_PROVIDER_ERROR"
                error = AssistantError(code)
                diagnostic = {"http_status": None, "google_status": None, "google_reasons": [],
                              "google_message": "Gemini request timed out." if code == "AI_TIMEOUT"
                              else "Could not connect to Gemini."}
            error.provider_diagnostic = diagnostic
            logger.warning("gemini_embedding_failed %s", json.dumps({
                **trace_fields(), "provider": "gemini",
                "model": safe_provider_message(model, api_key=selected_api_key, input_text=text, limit=128),
                "dimension": settings.ai_embedding_dimension, "error_type": error.code, **diagnostic,
            }))
            if raise_on_error:
                raise error from exc
            return None

        values = payload.get("embedding", {}).get("values")
        if not isinstance(values, list) or len(values) != settings.ai_embedding_dimension:
            if raise_on_error:
                raise AssistantError("AI_INVALID_RESPONSE")
            return None
        return EmbedResponse(model=model, dimension=len(values), embedding=[float(value) for value in values])

    async def _gemini_chat_completion_result(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_sequences: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        retry_rate_limit: bool = True,
    ) -> ChatCompletionResult:
        settings = get_settings()
        selected_api_key = api_key or settings.ai_gemini_api_key
        selected_base_url = base_url or settings.ai_gemini_base_url
        if not selected_api_key:
            return ChatCompletionResult(None, "GEMINI API key is not configured.")

        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content") or ""
            if not content:
                continue
            if role == "system":
                system_parts.append({"text": content})
                continue
            contents.append(
                {
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": content}],
                }
            )

        if not contents:
            return ChatCompletionResult(None, "Gemini request has no user content.")

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        if max_tokens:
            payload["generationConfig"]["maxOutputTokens"] = max_tokens
        if top_p is not None:
            payload["generationConfig"]["topP"] = top_p
        if top_k is not None:
            payload["generationConfig"]["topK"] = top_k
        if stop_sequences:
            payload["generationConfig"]["stopSequences"] = [
                item.strip() for item in stop_sequences.split("\n") if item.strip()
            ]
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        url = f"{selected_base_url.rstrip('/')}/models/{model}:generateContent"
        try:
            async with ai_http_client(timeout=settings.request_timeout_seconds) as client:
                response = await _post_chat(
                    client,
                    url,
                    headers={"x-goog-api-key": selected_api_key},
                    payload=payload,
                    provider="gemini", retry_rate_limit=retry_rate_limit,
                )
                response.raise_for_status()
                response_payload = response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500] if exc.response is not None else ""
            code = response_error(exc.response)
            return ChatCompletionResult(None, f"gemini HTTP {exc.response.status_code}: {body}", code,
                                        retry_after_seconds=rate_limit_delay(exc.response))
        except httpx.TimeoutException:
            return ChatCompletionResult(None, "AI request timed out.", "AI_TIMEOUT")
        except httpx.HTTPError as exc:
            return ChatCompletionResult(None, "Provider network error.", "AI_PROVIDER_ERROR")

        candidates = response_payload.get("candidates") or []
        if not candidates:
            return ChatCompletionResult(None, "gemini returned no candidates.")
        parts = ((candidates[0].get("content") or {}).get("parts") or [])
        content = "".join(str(part.get("text") or "") for part in parts).strip()
        if not content:
            return ChatCompletionResult(None, "gemini returned empty content.")
        return ChatCompletionResult(content)

    @staticmethod
    def extract_json_object(content: str) -> dict[str, Any] | None:
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not match:
                return None
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return payload if isinstance(payload, dict) else None
