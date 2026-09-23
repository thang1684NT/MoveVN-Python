from __future__ import annotations

import time

from app.schemas.ai import ModelTestRequest, ModelTestResponse
from app.services.ai_provider_service import AiProviderService


class AiModelTestService:
    def __init__(self, provider_service: AiProviderService | None = None) -> None:
        self._provider_service = provider_service or AiProviderService()

    async def test(self, request: ModelTestRequest) -> ModelTestResponse:
        started = time.perf_counter()
        ok = bool(request.provider and request.model and request.purpose)
        message = "Model config accepted."

        provider = request.provider.lower()
        purpose = request.purpose.lower()

        if provider in {"groq", "openrouter"} or (provider == "gemini" and "embed" not in purpose):
            result = await self._provider_service.chat_completion_result(
                provider=request.provider,
                model=request.model,
                messages=[
                    {
                        "role": "system",
                        "content": 'Return only valid JSON: {"ok": true, "message": "pong"}.',
                    },
                    {"role": "user", "content": request.prompt or "Return JSON health check."},
                ],
                temperature=request.temperature if request.temperature is not None else 0,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                top_k=request.top_k,
                stop_sequences=request.stop_sequences,
                api_key=request.api_key,
                base_url=request.base_url,
            )
            ok = result.content is not None
            message = "Provider responded." if ok else (result.error or "Provider call failed.")
        elif provider == "gemini":
            result = await self._provider_service.embed_with_gemini(
                text=request.prompt or "ping",
                model=request.model,
                api_key=request.api_key,
                base_url=request.base_url,
            )
            ok = result is not None
            message = "Gemini embedding responded." if ok else "Gemini call failed or API key is missing."

        return ModelTestResponse(
            ok=ok,
            purpose=request.purpose,
            provider=request.provider,
            model=request.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=message,
        )
