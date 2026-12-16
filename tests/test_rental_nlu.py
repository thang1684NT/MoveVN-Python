import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.assistant import nlu_service, router
from app.core.security import verify_internal_api_key
from app.schemas.rental_nlu import RentalEntities, Understanding, UnderstandingProposal, UnderstandingRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantError, AssistantService
from app.services.rental_nlu_service import RentalNluService
from app.services.rental_semantics import VEHICLE_DISCOVERY_SEMANTICS


def request(message="7 chỗ thì sao", **patch):
    return UnderstandingRequest.model_validate({
        "current_date": "2026-09-30", "history": [{"role": "user", "content": message}], **patch})


def output(req, updates=None, **patch):
    updates = updates or {}
    return {"intent": "SEARCH_CAR", "confidence": 0.95,
            "entities": req.state.model_dump() | updates, "context_updates": updates,
            "missing_required_information": [], "action": "SEARCH_CARS", "search_query": "ô tô tự lái",
            "needs_clarification": False, "clarification_question": None, **patch}


def service(payload):
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps(payload))
    assistant = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "secret-test"})
    return RentalNluService(assistant), provider


@pytest.mark.parametrize("question", [
    "tôi muốn thuê xe đi trong đô thị nhỏ",
    "tôi muốn tìm xe đi trong đô thị nhỏ",
    "I want to rent a compact car for city driving",
])
def test_use_case_discovery_keeps_semantic_preference_without_invented_vehicle_specs(question):
    req = request(question, state={"start_date": "2026-12-21", "end_date": "2026-12-23",
                                   "transmission": "automatic"})
    nlu, provider = service(output(req, {"special_request": question}, search_query=question))
    result = asyncio.run(nlu.understand(req))
    provider.chat_completion_result.assert_awaited_once()
    messages = provider.chat_completion_result.call_args.kwargs["messages"]
    assert VEHICLE_DISCOVERY_SEMANTICS in messages[0]["content"]
    assert result.action == "SEARCH_CARS" and result.search_query == question
    assert result.context_updates == {"special_request": question}
    assert result.entities.start_date == req.state.start_date
    assert result.entities.end_date == req.state.end_date
    assert result.entities.transmission == req.state.transmission
    assert result.entities.seat_count is None and result.entities.fuel_type is None
    assert result.entities.car_type is None and result.entities.car_name is None
    assert not result.needs_clarification and not result.missing_required_information


@pytest.mark.parametrize("intent", ["GET_REQUIRED_LICENSE", "VEHICLE_LICENSE"])
def test_selected_vehicle_licence_intent_uses_catalog_detail_instead_of_general_policy(intent):
    req = request("Xe này cần bằng gì?", state={"car_id": 24}, focus_car_id=24)
    result = Understanding.model_validate(output(req, intent=intent, action="SEARCH_POLICY", search_query="bằng lái"), context={"request": req})
    assert result.action == "GET_CAR_DETAILS"
    assert result.entities.car_id == 24
    assert result.context_updates == {}


def test_sparse_patch_preserves_dates_filters_and_serializes_exact_snake_case_contract():
    req = request(state={"start_date": "2026-10-06", "end_date": "2026-10-08", "seat_count": 5, "transmission": "automatic"})
    nlu, provider = service(output(req, {"seat_count": 7}))
    result = asyncio.run(nlu.understand(req)).model_dump()
    assert result["context_updates"] == {"seat_count": 7}
    assert result["entities"]["start_date"] == "2026-10-06"
    assert result["entities"]["transmission"] == "automatic"
    assert set(result) == {"intent", "confidence", "entities", "context_updates", "missing_required_information",
                           "action", "search_query", "needs_clarification", "clarification_question"}
    ctx = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert ctx["CURRENT_DATE"] == "2026-09-30"
    assert ctx["history"][-1]["content"] == "7 chỗ thì sao"
    assert "secret-test" not in json.dumps(provider.chat_completion_result.call_args.kwargs["messages"])


def test_routing_uses_low_reasoning_and_preserves_known_context_without_null_padding():
    req = request(state={"seat_count": 5, "start_date": "2026-12-06"},
                  shown_cars=[{"car_id": 7, "car_name": "Shown car"}])
    nlu, provider = service(output(req, {"seat_count": 7}))
    nlu.assistant.runtime_config["model"] = "openai/gpt-oss-20b"
    result = asyncio.run(nlu.understand(req))
    args = provider.chat_completion_result.call_args.kwargs
    assert args["reasoning_effort"] == "low"
    context = json.loads(args["messages"][1]["content"])
    assert context["state"] == {"seat_count": 5, "start_date": "2026-12-06"}
    assert context["shown_cars"] == [{"car_id": 7, "car_name": "Shown car"}]
    assert result.entities.seat_count == 7
    assert result.entities.start_date == "2026-12-06"
    assert result.entities.end_date is None


@pytest.mark.parametrize("configured,expected", [(4096, 1600), (800, 800)])
def test_sparse_routing_bounds_reserved_output_tokens_without_raising_admin_limit(configured, expected):
    req = request()
    nlu, provider = service(output(req, {"seat_count": 7}))
    nlu.assistant.runtime_config["maxTokens"] = configured
    assert asyncio.run(nlu.understand(req)).entities.seat_count == 7
    assert provider.chat_completion_result.call_args.kwargs["max_tokens"] == expected


def test_unrelated_state_reset_is_rejected_and_retried_once():
    req = request(state={"start_date": "2026-10-06", "seat_count": 5})
    payload = output(req, {"seat_count": 7})
    payload["entities"]["start_date"] = None
    nlu, provider = service(payload)
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(nlu.understand(req))
    assert provider.chat_completion_result.call_count == 2


def test_explicit_null_clears_only_the_requested_field():
    req = request("bỏ giới hạn giá", state={"max_price": 700000, "seat_count": 5})
    nlu, _ = service(output(req, {"max_price": None}))
    result = asyncio.run(nlu.understand(req))
    assert result.entities.max_price is None
    assert result.entities.seat_count == 5
    assert result.context_updates == {"max_price": None}


@pytest.mark.parametrize("key,value", [
    ("start_date", "2026-02-30"), ("end_date", "6/10"), ("start_time", "25:00"),
    ("end_time", "8:30"), ("seat_count", "7"), ("max_price", 1.2),
    ("budget", -1), ("delivery_requested", "yes"), ("transmission", "AT"), ("car_id", 0),
])
def test_invalid_entity_types_and_normalization_fail_closed(key, value):
    with pytest.raises(ValidationError):
        RentalEntities.model_validate({key: value})


@pytest.mark.parametrize("patch", [
    {"confidence": 1.1}, {"confidence": float("nan")}, {"context_updates": {"total_price": 700000}},
    {"missing_required_information": ["api_key"]}, {"action": "EXECUTE_SQL"},
    {"needs_clarification": True}, {"clarification_question": "Which?"},
    {"action": "SEARCH_POLICY", "search_query": " "},
])
def test_inconsistent_or_fact_inventing_response_is_rejected(patch):
    req = request()
    with pytest.raises(ValidationError):
        Understanding.model_validate(output(req, **patch), context={"request": req})


def test_cannot_request_information_already_known():
    req = request(state={"start_date": "2026-10-06"})
    with pytest.raises(ValidationError):
        Understanding.model_validate(output(req, missing_required_information=["start_date"]), context={"request": req})


def test_impossible_merged_range_is_rejected():
    req = request(state={"start_date": "2026-10-06", "end_date": "2026-10-08"})
    with pytest.raises(ValidationError):
        Understanding.model_validate(output(req, {"end_date": "2026-10-05"}), context={"request": req})


def test_ambiguous_date_keeps_state_and_has_one_question_without_marking_known_dates_missing():
    req = request("đổi ngày 8", state={"start_date": "2026-10-06", "end_date": "2026-10-09"})
    nlu, _ = service(output(req, intent="MODIFY_BOOKING", action="ASK_CLARIFICATION", needs_clarification=True,
                            clarification_question="Bạn muốn đổi ngày nhận hay ngày trả xe sang 8/10 ạ?"))
    result = asyncio.run(nlu.understand(req))
    assert result.entities == req.state
    assert result.context_updates == {}
    assert result.missing_required_information == []


def test_car_reference_is_resolved_from_supplied_display_order_and_unknown_id_rejected():
    req = request("chiếc thứ hai", shown_cars=[{"car_id": 11, "car_name": "Vios"}, {"car_id": 22, "car_name": "Mazda 3"}])
    valid, _ = service(output(req, {"car_id": 22, "car_name": "Mazda 3"}, action="GET_CAR_DETAILS"))
    assert asyncio.run(valid.understand(req)).entities.car_id == 22
    invalid, _ = service(output(req, {"car_id": 99}, action="GET_CAR_DETAILS"))
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(invalid.understand(req))


def test_single_date_does_not_invent_return_and_availability_is_guarded():
    req = request("mai còn xe ko")
    nlu, _ = service(output(req, {"start_date": "2026-10-01"}, intent="CHECK_AVAILABILITY", action="CHECK_AVAILABILITY"))
    result = asyncio.run(nlu.understand(req))
    assert result.entities.end_date is None
    assert result.action == "ASK_CLARIFICATION"
    assert result.missing_required_information == ["end_date"]
    assert result.clarification_question


def test_browsing_does_not_require_dates_and_booking_does_not_invent_times():
    req = request("có Mazda 3 không")
    nlu, _ = service(output(req, {"car_name": "Mazda 3"}))
    result = asyncio.run(nlu.understand(req))
    assert not result.needs_clarification
    assert result.missing_required_information == []
    req = request("đặt con đó", state={"car_id": 11, "start_date": "2026-10-06", "end_date": "2026-10-08"})
    nlu, _ = service(output(req, action="CREATE_BOOKING", intent="CREATE_BOOKING"))
    result = asyncio.run(nlu.understand(req))
    assert result.action == "ASK_CLARIFICATION"
    assert result.missing_required_information == ["start_time", "end_time"]


def test_invalid_json_retry_can_recover_without_changing_customer_context():
    req = request()
    nlu, provider = service(output(req, {"seat_count": 7}))
    provider.chat_completion_result.side_effect = [ChatCompletionResult("invalid"), ChatCompletionResult(json.dumps(output(req, {"seat_count": 7})))]
    assert asyncio.run(nlu.understand(req)).entities.seat_count == 7
    contexts = [call.kwargs["messages"][1]["content"] for call in provider.chat_completion_result.call_args_list]
    assert contexts[0] == contexts[1]


def test_oversized_latest_message_fails_before_provider_instead_of_silently_truncating():
    req = request("x" * 20000)
    nlu, provider = service(output(req))
    with pytest.raises(AssistantError, match="AI_INPUT_TOO_LARGE"):
        asyncio.run(nlu.understand(req))
    provider.chat_completion_result.assert_not_called()


def test_understand_route_uses_internal_auth_and_snake_case_response():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    req = request()
    assert client.post("/assistant/understand", json=req.model_dump()).status_code in (401, 403)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    nlu, _ = service(output(req, {"seat_count": 7}))
    app.dependency_overrides[nlu_service] = lambda: nlu
    result = client.post("/assistant/understand", json=req.model_dump())
    assert result.status_code == 200
    assert result.json()["context_updates"] == {"seat_count": 7}
    assert "contextUpdates" not in result.json()
    invalid = req.model_dump() | {"state": {"price": 1}}
    assert client.post("/assistant/understand", json=invalid).status_code == 422


def test_internal_sparse_proposal_derives_full_entities_and_advertises_no_duplicate_entities():
    req = request(state={"start_date": "2026-12-06", "end_date": "2026-12-08", "transmission": "automatic"})
    payload = output(req, {"seat_count": 7})
    payload.pop("entities")
    proposal = UnderstandingProposal.model_validate(payload, context={"request": req})
    result = proposal.understanding()
    assert result.entities.seat_count == 7
    assert result.entities.start_date == "2026-12-06"
    assert result.entities.transmission == "automatic"
    assert result.context_updates == {"seat_count": 7}
    assert "entities" not in UnderstandingProposal.model_json_schema()["properties"]
    assert "car_id" in UnderstandingProposal.model_json_schema()["properties"]["context_updates"]["properties"]


def test_real_multi_config_path_repairs_wrong_fact_source_with_trusted_focus_and_sparse_patch():
    req = request("Is that car automatic?", focus_car_id=7,
                  shown_cars=[{"car_id": 7, "car_name": "Shown sedan"}])
    wrong = output(req, intent="CAR_INFORMATION", action="SEARCH_KNOWLEDGE", search_query="shown car transmission")
    right = output(req, {"car_id": 7}, intent="CAR_INFORMATION", action="GET_CAR_DETAILS")
    wrong.pop("entities")
    right.pop("entities")
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [ChatCompletionResult(json.dumps(wrong)), ChatCompletionResult(json.dumps(right))]
    assistant = AssistantService(provider=provider, runtime_config={"configs": [
        {"provider": "groq", "model": "test", "apiKey": "first-test"},
        {"provider": "groq", "model": "test", "apiKey": "second-test"}]})
    result = asyncio.run(RentalNluService(assistant).understand(req))
    assert result.action == "GET_CAR_DETAILS"
    assert result.entities.car_id == 7
    assert provider.chat_completion_result.call_count == 2
    calls = provider.chat_completion_result.call_args_list
    assert calls[0].kwargs["api_key"] == calls[1].kwargs["api_key"]
    assert "WRONG_FACT_SOURCE" in calls[1].kwargs["messages"][-1]["content"]
