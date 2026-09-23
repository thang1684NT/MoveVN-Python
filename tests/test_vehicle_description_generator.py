import json
from unittest.mock import AsyncMock

import pytest

from app.schemas.ai import VehicleDescriptionSuggestionRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.vehicle_description_service import (
    AiRuntimeConfigurationError,
    VehicleDescriptionService,
)


@pytest.mark.anyio
async def test_description_generator_uses_active_runtime_config(monkeypatch) -> None:
    service = VehicleDescriptionService()
    runtime_config = {
        "provider": "groq",
        "model": "test-chat-model",
        "apiKey": "secret-key",
        "baseUrl": "https://example.test/v1",
        "temperature": 0.4,
        "topP": 0.9,
        "maxTokens": 500,
        "systemPrompt": "Only use supplied vehicle facts and return JSON.",
        "userPromptTemplate": "Write a Vietnamese rental vehicle description.",
    }
    monkeypatch.setattr(service._runtime_config_service, "get", AsyncMock(return_value=runtime_config))
    completion = AsyncMock(
        return_value=ChatCompletionResult(
            '{"description":"Honda Winner X đời 2025, trang bị phanh ABS."}'
        )
    )
    monkeypatch.setattr(service._provider_service, "chat_completion_result", completion)

    result = await service.generate(
        VehicleDescriptionSuggestionRequest(
            brand_name="Honda",
            model_name="Winner X",
            variant_name="ABS",
            vehicle_type="Motorbike",
            year=2025,
            odometer_km=5000,
            features=["Phanh ABS"],
            area_name="TP.HCM - Quận 7",
        )
    )

    assert result.description == "Honda Winner X đời 2025, trang bị phanh ABS."
    call = completion.call_args.kwargs
    assert call["provider"] == "groq"
    assert call["model"] == "test-chat-model"
    assert call["api_key"] == "secret-key"
    assert call["temperature"] == 0.4
    system_content = call["messages"][0]["content"]
    assert "2 câu" in system_content
    assert "không liệt kê" in system_content
    assert "Không đưa địa chỉ nhận xe" in system_content
    user_content = call["messages"][1]["content"]
    vehicle_payload = json.loads(user_content[user_content.index("{") :])
    assert vehicle_payload["brand_name"] == "Honda"
    assert vehicle_payload["features"] == ["Phanh ABS"]
    assert "odometer_km" not in vehicle_payload
    assert "area_name" not in vehicle_payload


@pytest.mark.anyio
async def test_description_generator_requires_database_runtime_config(monkeypatch) -> None:
    service = VehicleDescriptionService()
    monkeypatch.setattr(service._runtime_config_service, "get", AsyncMock(return_value=None))

    with pytest.raises(AiRuntimeConfigurationError):
        await service.generate(
            VehicleDescriptionSuggestionRequest(
                brand_name="Honda",
                model_name="Winner X",
                vehicle_type="Motorbike",
                year=2025,
            )
        )
