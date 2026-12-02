from __future__ import annotations

import time

from app.schemas.ai import ModelTestRequest, ModelTestResponse
from app.services.ai_provider_service import AiProviderService
from app.services.assistant_service import AssistantError, AssistantService
from app.schemas.assistant import CompletionRequest
from app.services.ai_task_executor import execute_ai_task
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.provider_diagnostics import embedding_failure_message


class AiModelTestService:
    def __init__(self, provider_service: AiProviderService | None = None) -> None:
        self._provider_service = provider_service or AiProviderService()

    async def test(self, request: ModelTestRequest) -> ModelTestResponse:
        started = time.perf_counter()
        ok = bool(request.provider and request.model and request.purpose)
        message = "Model config accepted."

        provider = request.provider.lower()
        purpose = request.purpose.lower()
        selected_model = request.model

        if provider == "cerebras" and "embed" in purpose:
            ok, message = False, "Use Cerebras for chatbot/query_parser/vehicle_reranker; keep a compatible embedding provider for vector search."
        elif purpose == "vehicle_chatbot":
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
        elif purpose in {"query_parser", "vehicle_reranker", "embedding"} and request.runtime_config:
            runtime = request.runtime_config
            if purpose == "embedding":
                runtime = VehicleEmbeddingService.compatible_runtime(runtime)
            used = {}

            async def invoke(config):
                selected_provider = str(config.get("provider") or "").lower()
                if purpose == "embedding":
                    if selected_provider != "gemini":
                        raise AssistantError("AI_UNAVAILABLE")
                    result = await self._provider_service.embed_with_gemini(
                        text=request.prompt or "ping", model=config["model"],
                        api_key=config.get("apiKey"), base_url=config.get("baseUrl"), raise_on_error=True)
                    if result is None:
                        raise AssistantError("AI_INVALID_RESPONSE")
                else:
                    result = await self._provider_service.chat_completion_result(
                        provider=selected_provider, model=config["model"],
                        messages=[{"role": "system", "content": 'Return valid JSON: {"ok":true}.'},
                                  {"role": "user", "content": request.prompt or "Return JSON health check."}],
                        temperature=config.get("temperature") or 0, max_tokens=config.get("maxTokens"),
                        api_key=config.get("apiKey"), base_url=config.get("baseUrl"), retry_rate_limit=False)
                    if not result.content:
                        raise AssistantError(result.error_code or "AI_INVALID_RESPONSE",
                                             retry_after_seconds=result.retry_after_seconds)
                    if self._provider_service.extract_json_object(result.content) is None:
                        raise AssistantError("AI_INVALID_RESPONSE")
                used.update(config)

            try:
                await execute_ai_task(purpose, runtime, invoke, budget_seconds=request.timeout_seconds,
                                      simulate_primary_failure=request.simulate_primary_failure)
                ok, provider, selected_model = True, used["provider"], used["model"]
                message = f"Provider responded: config {used.get('taskConfigId')}."
                if request.simulate_primary_failure:
                    message = f"Fallback -> config {used.get('taskConfigId')}: {provider}/{selected_model}."
            except AssistantError as exc:
                ok, message = False, (embedding_failure_message(exc.code, exc.provider_diagnostic)
                                      if purpose == "embedding" else exc.code)
        elif provider in {"groq", "openrouter", "orcarouter", "cerebras"} or (provider == "gemini" and "embed" not in purpose):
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
            try:
                result = await self._provider_service.embed_with_gemini(
                    text=request.prompt or "ping",
                    model=request.model,
                    api_key=request.api_key,
                    base_url=request.base_url,
                    raise_on_error=True,
                )
                ok = result is not None
                message = "Gemini embedding responded." if ok else "AI_INVALID_RESPONSE"
            except AssistantError as exc:
                ok, message = False, embedding_failure_message(exc.code, exc.provider_diagnostic)
        else:
            ok, message = False, f"Unsupported provider: {request.provider}"

        return ModelTestResponse(
            ok=ok,
            purpose=request.purpose,
            provider=provider,
            model=selected_model if ok else request.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=message,
        )
