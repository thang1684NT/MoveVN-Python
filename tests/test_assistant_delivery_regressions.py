"""Replay delivery form failures with isolated provider responses and no live services."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.schemas.assistant import Plan, PlanRequest, RentalUpdate
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantService
from app.services.assistant_validation import validation_feedback


CONFIG = {"provider": "cerebras", "model": "gpt-oss-120b", "apiKey": "test-only"}


def request(text, *, mode=None, address=None, initial=False):
    state = {"focusVehicleId": 12, "selectedVehicle": {"id": 12, "name": "VinFast VF 3"}}
    if not initial:
        state["bookingProgress"] = {"vehicleId": 12, "pickupDate": "2026-12-16", "returnDate": "2026-12-18",
            "pickupTime": "20:00", "returnTime": "08:00", "pickupMode": mode, "pickupAddress": address}
    return PlanRequest(history=[{"role": "user", "content": text}], state=state, currentUtc="2026-12-16T09:00:00Z")


@pytest.mark.parametrize("mode,address,pending", [(None, None, "pickupMode"),
    ("delivery", None, "pickupAddress"), ("delivery", "private-address", None), ("self_pickup", None, None)])
def test_delivery_question_tracks_the_actual_next_form_field(mode, address, pending):
    data = AssistantService._history_context(request("43 tiểu la , hòa cường , Đà nẵng", mode=mode, address=address))
    assert data["rentalContext"]["pendingField"] == pending
    assert data["rentalContext"]["hasPickupAddress"] is bool(address)
    assert "private-address" not in json.dumps(data)


@pytest.mark.parametrize("text,slots,mode", [
    ("Tôi muốn giao xe", {"pickupMode": "delivery"}, None),
    ("43 tiểu la , hòa cường , Đà nẵng", {"pickupAddress": "43 tiểu la , hòa cường , Đà nẵng"}, "delivery"),
    ("tôi muốn giao xe ở 40tiểu la  , hòa cường , đà nẵng",
        {"pickupMode": "delivery", "pickupAddress": "40tiểu la  , hòa cường , đà nẵng"}, None),
    ("tôi muốn thuê xe ngày 16/12 vào lúc 20 giờ và trả vào 8 giờ ngày 17/12",
        {"pickupDate": "2026-12-16", "pickupTime": "20:00", "returnDate": "2026-12-17", "returnTime": "08:00"}, None),
    ("tôi muốn thuê xe từ ngày 20 giờ hôm nay , trả vào 8 giờ 18/12",
        {"pickupDate": "2026-12-16", "pickupTime": "20:00", "returnDate": "2026-12-18", "returnTime": "08:00"}, None),
])
@pytest.mark.parametrize("omit_tools", [True, False])
def test_valid_form_patch_continues_selected_vehicle_without_schema_repair(text, slots, mode, omit_tools):
    req = request(text, mode=mode, initial="thuê xe" in text)
    original = req.model_dump()
    payload = {"query": text, "intent": "BOOKING_REQUEST", "rentalUpdate": {
        key: {"value": value, "evidence": text} for key, value in slots.items()}}
    if not omit_tools:
        payload["tools"] = []
    payload["rentalUpdate"]["promoCode"] = {"value": None, "evidence": ""}
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps(payload))
    result = asyncio.run(AssistantService(provider=provider, runtime_config=CONFIG).plan(req))
    assert result.intent == "BOOKING_REQUEST" and result.policy_query is None
    assert [tool.model_dump() for tool in result.tools] == [{"name": "vehicles.detail", "arguments": {"id": 12}}]
    assert result.rental_update.model_dump(by_alias=True, exclude_unset=True) == {
        key: {"value": value, "evidence": text} for key, value in slots.items()}
    provider.chat_completion_result.assert_awaited_once()
    assert req.model_dump() == original


@pytest.mark.parametrize("placeholder", [{"value": None, "evidence": ""}, {"value": None, "evidence": "  "}, {"value": None}])
def test_unused_null_slots_are_omitted_without_clearing_existing_values(placeholder):
    payload = {"pickupMode": {"value": "delivery", "evidence": "Tôi muốn giao xe"}, "pickupAddress": placeholder}
    update = RentalUpdate.model_validate(payload)
    assert update.model_fields_set == {"pickup_mode"}
    assert payload["pickupAddress"] == placeholder


def test_explicit_clear_requires_evidence_and_remains_a_clear():
    value = RentalUpdate.model_validate({"pickupAddress": {"value": None, "evidence": "bỏ địa chỉ giao cũ"}})
    assert "pickup_address" in value.model_fields_set and value.pickup_address.value is None


@pytest.mark.parametrize("field", ["rentalUpdate", "rental_update"])
def test_camel_and_legacy_snake_case_patches_preserve_explicit_clears(field):
    text = "bỏ địa chỉ giao cũ"
    result = Plan.model_validate({"query": text, field: {
        "pickup_address": {"value": None, "evidence": text}, "promo_code": {"value": None, "evidence": ""}}},
        context={"request": request(text, mode="delivery", address="private-address")})
    assert result.intent == "BOOKING_REQUEST"
    assert result.tools[0].arguments == {"id": 12}
    assert result.rental_update.model_dump(by_alias=True, exclude_unset=True) == {
        "pickupAddress": {"value": None, "evidence": text}}


@pytest.mark.parametrize("slot", [{"value": "delivery", "evidence": ""},
    {"value": None, "evidence": "", "untrusted": True}, {"value": None, "evidence": 10}])
def test_real_edits_and_unexpected_data_still_need_valid_evidence(slot):
    with pytest.raises(ValidationError):
        RentalUpdate.model_validate({"pickupMode": slot})


@pytest.mark.parametrize("state", [{}, {"focusVehicleId": 12, "vehicleSelectionCleared": True}])
def test_a_missing_or_cleared_selection_cannot_be_restored_by_a_slot_patch(state):
    req = PlanRequest(history=[{"role": "user", "content": "Tôi muốn giao xe"}], state=state)
    with pytest.raises(ValidationError, match="selected vehicle lookup"):
        Plan.model_validate({"query": "giao xe", "intent": "BOOKING_REQUEST", "rentalUpdate": {
            "pickupMode": {"value": "delivery", "evidence": "Tôi muốn giao xe"}}}, context={"request": req})


def test_evidence_must_still_come_from_the_latest_message():
    with pytest.raises(ValidationError, match="latest customer message"):
        Plan.model_validate({"query": "giao xe", "rentalUpdate": {"pickupAddress": {
            "value": "private-address", "evidence": "an older address"}}}, context={"request": request("Tôi muốn giao xe")})


def test_missing_tools_without_a_rental_patch_remains_invalid():
    with pytest.raises(ValidationError):
        Plan.model_validate({"query": "giao xe"})


def test_plan_validation_diagnostics_expose_a_fixed_reason_without_private_content():
    with pytest.raises(ValidationError) as error:
        Plan.model_validate({"query": "private-question", "intent": "BOOKING_REQUEST", "tools": []})
    issues, feedback = validation_feedback(error.value, plan=True)
    assert issues == [{"type": "value_error", "loc": [], "reason": "BOOKING_LOOKUP_REQUIRED"}]
    assert "private-question" not in str(issues) + feedback
