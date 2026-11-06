import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from app.schemas.assistant import CompletionRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantService
from app.services.assistant_specifications import unsupported_specifications

CAR = {"id": 33, "modelName": "VF 9", "seatCount": 7, "pricePerDay": 350, "features": ["Camera 360", "ABS"]}


@pytest.mark.parametrize("content", ["Sạc đầy đi khoảng 300‑350 km.", "Xe có pin 123 kWh.", "Công suất 300 kW.", "Xe 9 chỗ."])
def test_vehicle_identity_price_and_customer_history_are_not_specification_evidence(content):
    assert unsupported_specifications(content, [{"name": "vehicles.detail", "data": CAR}])


@pytest.mark.parametrize("content", ["Xe 7 chỗ và camera 360 độ.", "Quãng đường niêm yết 450 km."])
def test_measured_values_in_current_catalog_can_be_used(content):
    assert not unsupported_specifications(content, [{"name": "vehicles.detail", "data": {**CAR, "description": "Quãng đường niêm yết 450 km"}}])


def test_empty_lookup_can_still_ask_about_the_customer_requested_seats():
    assert not unsupported_specifications("Bạn cần xe 7 chỗ đúng không?", [{"name": "vehicles.search", "data": {"items": [], "lookupStatus": "unavailable"}}])


def completion_service(contents):
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [ChatCompletionResult(json.dumps({"content": content, "sources": [], "suggestHandoff": False})) for content in contents]
    return AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "m", "apiKey": "test"}), provider


def request():
    return CompletionRequest(history=[{"role": "assistant", "content": "Xe có thể đi 350 km."}, {"role": "user", "content": "Sạc đầy đi bao xa?"}],
                             sources=[], toolResults=[{"name": "vehicles.detail", "data": CAR}])


def test_unsupported_spec_repair_is_revalidated_and_bounded_to_one_attempt():
    service, provider = completion_service(["Xe đi được 350 km.", "Xe đi được 400 km."])
    result = asyncio.run(service.complete(request()))
    assert provider.chat_completion_result.call_count == 2
    assert "chưa có thông số" in result.content
    assert "350" not in result.content and "400" not in result.content
    assert result.suggest_handoff is True


def test_a_repair_may_answer_honestly_without_another_guessed_spec():
    service, provider = completion_service(["Xe đi được 350 km.", "Dữ liệu xe hiện tại chưa có thông tin quãng đường sau mỗi lần sạc."])
    result = asyncio.run(service.complete(request()))
    assert result.content == "Dữ liệu xe hiện tại chưa có thông tin quãng đường sau mỗi lần sạc."
    assert provider.chat_completion_result.call_count == 2


def test_an_unavailable_lookup_does_not_ask_the_model_to_guess_an_empty_catalog():
    provider = AsyncMock()
    service = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "m", "apiKey": "test"})
    result = asyncio.run(service.complete(CompletionRequest(history=[{"role": "user", "content": "Còn xe 7 chỗ không?"}],
        sources=[], toolResults=[{"name": "vehicles.search", "data": {"items": [], "lookupStatus": "unavailable"}}])))
    provider.chat_completion_result.assert_not_called()
    assert "gián đoạn" in result.content
    assert "không tìm thấy" not in result.content and "không có xe" not in result.content


def test_valid_policy_evidence_does_not_allow_a_false_empty_catalog_in_a_mixed_response():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps({
        "content": "Không tìm thấy xe 7 chỗ cho ngày mai. Bạn cần giấy phép hợp lệ.", "sources": [{"id": 1, "version": 1}], "suggestHandoff": False}))
    service = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "m", "apiKey": "test"})
    result = asyncio.run(service.complete(CompletionRequest(history=[{"role": "user", "content": "Tìm xe và giấy tờ cần gì?"}],
        sources=[{"id": 1, "version": 1, "title": "Điều kiện", "slug": "dieu-kien", "excerpt": "Giấy phép hợp lệ."}],
        toolResults=[{"name": "vehicles.search", "data": {"items": [], "lookupStatus": "unavailable"}}])))
    assert provider.chat_completion_result.call_count == 2
    assert "gián đoạn" in result.content and "không tìm thấy" not in result.content
    assert [(source.id, source.version) for source in result.sources] == [(1, 1)]
