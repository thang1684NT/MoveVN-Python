import pytest

from app.services.assistant_response_rules import claims_availability
from app.services.vehicle_filter_values import category_mentions
from app.schemas.assistant import Plan, PlanRequest


@pytest.mark.parametrize("text", [
    "Để kiểm tra xe còn trống, bạn cho mình biết ngày trả nhé.",
    "Mình sẽ kiểm tra xem xe còn trống không sau khi có ngày thuê.",
    "Bạn chọn ngày để kiểm tra có sẵn không nhé.",
    "I can check whether the car is available once you choose dates.",
    "Let's check which cars are available for those dates.",
])
def test_a_future_check_is_not_an_availability_claim(text):
    assert not claims_availability(text)


@pytest.mark.parametrize("text", [
    "Xe còn trống, bạn đặt luôn nhé.",
    "The car is available for your dates.",
    "Mình sẽ kiểm tra xe còn trống; chiếc khác có sẵn nhé.",
    "I can check if the car is available, and Toyota Vios is available now.",
    "Mình xác nhận xe còn trống.",
    "I confirm the car is available.",
])
def test_independent_or_confirmed_availability_still_requires_evidence(text):
    assert claims_availability(text)


@pytest.mark.parametrize("text", ["xe nhỏ gọn dễ đậu đỗ", "xe nho gon de dau do trong pho ay", "xe đầu tiên", "diễn giải rõ hơn đi"])
def test_accent_folding_cannot_turn_parking_or_ordinal_references_into_fuel_constraints(text):
    assert category_mentions(text, "fuel_type") == set()
    request = PlanRequest(history=[{"role": "user", "content": text}])
    Plan.model_validate({"query": text, "tools": [{"name": "vehicles.search", "arguments": {"type": "Car"}}]}, context={"request": request})


@pytest.mark.parametrize("text,expected", [("SUV chay dau", "Diesel"), ("xe dầu", "Diesel"), ("xe điện", "Electric"), ("chay dien", "Electric"), ("dau di", "Diesel")])
def test_explicit_fuel_evidence_still_detected_with_and_without_accents(text, expected):
    assert category_mentions(text, "fuel_type") == {expected}
