from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import get_settings
from app.schemas.ai import EmbedResponse


@dataclass
class ChatCompletionResult:
    content: str | None
    error: str | None = None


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
        )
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
            )

        if provider_key == "groq":
            selected_api_key = api_key or settings.ai_groq_api_key
            selected_base_url = base_url or settings.ai_groq_base_url
        elif provider_key == "openrouter":
            selected_api_key = api_key or settings.ai_openrouter_api_key
            selected_base_url = base_url or settings.ai_openrouter_base_url
        else:
            return ChatCompletionResult(None, f"Unsupported provider: {provider}")

        if not selected_api_key:
            return ChatCompletionResult(None, f"{provider.upper()} API key is not configured.")

        try:
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "response_format": {"type": "json_object"},
                }
                if max_tokens:
                    payload["max_tokens" if provider_key == "openrouter" else "max_completion_tokens"] = max_tokens
                if top_p is not None:
                    payload["top_p"] = top_p
                if stop_sequences:
                    payload["stop"] = [item.strip() for item in stop_sequences.split("\n") if item.strip()]
                response = await client.post(
                    f"{selected_base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {selected_api_key}"},
                    json=payload,
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500] if exc.response is not None else ""
            return ChatCompletionResult(None, f"{provider} HTTP {exc.response.status_code}: {body}")
        except httpx.HTTPError as exc:
            return ChatCompletionResult(None, f"{provider} request failed: {exc}")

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
    ) -> EmbedResponse | None:
        settings = get_settings()
        selected_api_key = api_key or settings.ai_gemini_api_key
        selected_base_url = base_url or settings.ai_gemini_base_url
        if not selected_api_key:
            return None

        url = f"{selected_base_url.rstrip('/')}/models/{model}:embedContent"
        try:
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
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
        except httpx.HTTPError:
            return None

        values = payload.get("embedding", {}).get("values")
        if not isinstance(values, list) or len(values) != settings.ai_embedding_dimension:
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
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
                response = await client.post(
                    url,
                    headers={"x-goog-api-key": selected_api_key},
                    json=payload,
                )
                response.raise_for_status()
                response_payload = response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500] if exc.response is not None else ""
            return ChatCompletionResult(None, f"gemini HTTP {exc.response.status_code}: {body}")
        except httpx.HTTPError as exc:
            return ChatCompletionResult(None, f"gemini request failed: {exc}")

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
