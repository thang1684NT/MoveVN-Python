from __future__ import annotations

import time

from app.schemas.ai import ModelTestRequest, ModelTestResponse
from app.services.ai_provider_service import AiProviderService
from app.services.assistant_service import AssistantError, AssistantService
from app.schemas.assistant import CompletionRequest


class AiModelTestService:
    def __init__(self, provider_service: AiProviderService | None = None) -> None:
        self._provider_service = provider_service or AiProviderService()

    async def test(self, request: ModelTestRequest) -> ModelTestResponse:
        started = time.perf_counter()
        ok = bool(request.provider and request.model and request.purpose)
        message = "Model config accepted."

        provider = request.provider.lower()
        purpose = request.purpose.lower()

        if purpose == "vehicle_chatbot":
            assistant = AssistantService(provider=self._provider_service, runtime_config=request.runtime_config or {
                "provider": request.provider, "model": request.model, "apiKey": request.api_key,
                "baseUrl": request.base_url, "temperature": request.temperature if request.temperature is not None else 0,
                "topP": request.top_p, "topK": request.top_k, "maxTokens": request.max_tokens,
                "stopSequences": request.stop_sequences, "timeoutSeconds": request.timeout_seconds,
                "systemPrompt": request.system_prompt, "userPromptTemplate": request.user_prompt_template,
                "outputSchema": request.output_schema,
            })
            assistant.simulate_primary_failure = request.simulate_primary_failure
            try:
                answer = await assistant.complete(CompletionRequest(
                    history=[{"role": "user", "content": request.prompt or "Xin chao"}], sources=[], tool_results=[]))
                ok, message = True, answer.content
                provider = assistant.last_config.get("provider", provider)
                selected_model = assistant.last_config.get("model", request.model)
                if request.simulate_primary_failure:
                    message = f"Fallback -> config {assistant.last_config.get('taskConfigId')}: {provider}/{selected_model}. {message}"
            except AssistantError as exc:
                ok, message = False, exc.code
        elif provider in {"groq", "openrouter", "orcarouter"} or (provider == "gemini" and "embed" not in purpose):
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
        else:
            ok, message = False, f"Unsupported provider: {request.provider}"

        return ModelTestResponse(
            ok=ok,
            purpose=request.purpose,
            provider=provider,
            model=selected_model if purpose == "vehicle_chatbot" and ok else request.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=message,
        )
