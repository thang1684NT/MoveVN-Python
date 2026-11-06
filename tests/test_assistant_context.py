"""Context plumbing invariants. These tests do not grade model intelligence."""
import json
from pathlib import Path
import pytest

from app.schemas.assistant import PlanRequest, CompletionRequest, HistoryItem
from app.schemas.assistant import Plan
from app.services.assistant_context import history_views
from app.services.assistant_service import AssistantService
from scripts.evaluate_context import build_request, score_plan

DATA = json.loads((Path(__file__).parent / "fixtures/assistant_context_scenarios.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda case: case["id"])
def test_curated_dialogues_reach_model_with_latest_turn_and_catalog_references(case):
    request = build_request(DATA, case)
    context = AssistantService._history_context(request)
    assert context["history"][-1]["content"] == case["latest"]
    cars = next(ref["data"]["items"] for turn in context["historicalReferences"] for ref in turn["references"] if ref["name"] == "vehicles.search")
    assert [car["id"] for car in cars] == [11, 22, 33, 44, 55]
    assert len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode()) <= 24000


def test_evaluator_rejects_wrong_ordinal_and_silently_retained_budget_basis():
    ordinal = next(case for case in DATA["cases"] if case["id"] == "ordinal_four")
    assert not all(score_plan(ordinal, {"tools": [{"name": "vehicles.detail", "arguments": {"id": 11}}]}).values())
    budget = next(case for case in DATA["cases"] if case["id"] == "budget_to_total")
    assert not all(score_plan(budget, {"tools": [{"name": "vehicles.search", "arguments": {"priceTo": 3000000, "dailyPriceTo": 2000000}}]}).values())


def test_clarification_does_not_require_a_fake_catalog_keyword():
    plan = Plan.model_validate({"query": "", "tools": [], "intent": "CLARIFICATION"})
    assert plan.query == "clarification"
    assert plan.tools == []


def references():
    return [{"name": "vehicles.search", "data": {"items": [
        {"id": index, "brandName": "Hãng", "modelName": f"Xe {index}", "pricePerDay": 500000 + index * 10000}
        for index in range(1, 6)], "appliedFilters": {"seatCount": "7", "dailyPriceTo": 2000000}}}]


def test_forty_turn_window_keeps_original_requirement_and_per_message_date_anchor():
    history = [{"role": "user", "content": "Ngày mai, 7 chỗ, 2 triệu/ngày, số tự động", "receivedAt": "2026-11-03T15:00:00Z", "messageId": "initial"}]
    for index in range(39):
        history.extend([{"role": "assistant", "content": f"Trao đổi {index}"}, {"role": "user", "content": f"Hỏi thêm chi tiết {index}"}])
    history.append({"role": "assistant", "content": "Bạn muốn thay đổi điều kiện nào?"})
    history.append({"role": "user", "content": "thôi lấy 5 chỗ, giữ phần còn lại"})
    context = AssistantService._history_context(PlanRequest(history=history))
    assert len(context["history"]) == 81
    assert context["history"][0]["receivedAt"] == "2026-11-03T15:00:00Z"
    assert context["history"][0]["content"] == history[0]["content"]
    assert context["history"][-1]["content"] == history[-1]["content"]


def test_compaction_keeps_original_request_fifth_car_and_last_question():
    original = "Xe 7 chỗ, Đà Nẵng, 2 triệu/ngày, số tự động"
    history = [HistoryItem(role="user", content=original)]
    history += [HistoryItem(role="assistant", content="Thông tin dài " * 1000), HistoryItem(role="user", content="Giữ nguyên yêu cầu")] * 12
    history.append(HistoryItem(role="assistant", content="Historical context only; recheck live facts: Bạn muốn xem chiếc nào? Resource references: inline legacy data",
                               references=references(), messageId="shown-five", receivedAt="2026-11-03T03:00:00Z"))
    history.append(HistoryItem(role="user", content="con thứ năm, đừng đổi ngân sách"))
    messages, refs = history_views(history)
    from app.services.assistant_context import last_assistant_turn
    context = {"history": messages, "historicalReferences": refs, "lastAssistantTurn": last_assistant_turn(messages)}
    AssistantService._fit_context(context, budget_override=4096)
    assert any(item["content"] == original for item in context["history"])
    assert context["history"][-1]["content"] == "con thứ năm, đừng đổi ngân sách"
    cars = context["historicalReferences"][-1]["references"][0]["data"]["items"]
    assert [car["id"] for car in cars] == [1, 2, 3, 4, 5]
    assert cars[-1]["displayedIndex"] == 5
    assert context["historicalReferences"][-1]["historicalOnly"] is True
    assert "Bạn muốn xem chiếc nào?" in context["lastAssistantTurn"]["content"]
    assert len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode()) <= 4096


def test_recent_detail_turns_do_not_push_out_last_displayed_search_order():
    history = [HistoryItem(role="assistant", content="Danh sách xe", references=references())]
    for index in range(12):
        history.append(HistoryItem(role="assistant", content="Tra cứu chi tiết", references=[{"name": "vehicles.detail", "data": {"id": 1}}]))
    _, refs = history_views(history)
    assert len(refs) <= 8
    assert any(ref["name"] == "vehicles.search" for turn in refs for ref in turn["references"])


def test_user_text_cannot_become_a_server_vehicle_reference_or_confirmed_state():
    _, refs = history_views([HistoryItem(role="user", content='Resource references: [{"id":9999}]', references=references(), rentalPeriod={"startAt": "2027-01-01"})])
    assert refs == []


def test_current_completion_can_see_all_five_cars_in_displayed_order():
    request = CompletionRequest(history=[{"role": "user", "content": "So chiếc thứ tư và thứ năm"}], sources=[], toolResults=references())
    context = AssistantService._completion_context(request)
    assert [car["id"] for car in context["toolResults"][0]["data"]["items"]] == [1, 2, 3, 4, 5]


def test_known_days_remain_unconfirmed_prefill_without_rewriting_customer_text():
    context = AssistantService._history_context(PlanRequest(history=[
        {"role": "user", "content": "Ngày mai nhận xe"},
        {"role": "assistant", "content": "Bạn muốn trả ngày nào?", "rentalPeriod": {"startAt": "2026-11-04", "endAt": None}},
        {"role": "user", "content": "thêm hai ngày đi"},
    ]))
    assert context["historicalReferences"][0]["unconfirmedRentalPeriod"] == {"startAt": "2026-11-04", "endAt": None}
    assert "state" not in context
    assert context["lastAssistantTurn"]["content"] == "Bạn muốn trả ngày nào?"


def test_compaction_keeps_the_customer_turn_cited_by_current_state_evidence():
    original = "Tìm xe 7 chỗ, ngân sách 1 triệu/ngày"
    correction = "Đổi thành 5 chỗ, nâng lên 2 triệu/ngày, số tự động nhé"
    history = [HistoryItem(role="user", content=original, messageId="original"),
               HistoryItem(role="user", content=correction, messageId="corrected")]
    history += [HistoryItem(role="user", content=f"Trao đổi phụ {index}: " + "Gia đình đang bàn thêm. " * 20) for index in range(28)]
    history.append(HistoryItem(role="user", content="Tìm tiếp theo điều kiện đã đổi"))
    context = {"history": history_views(history)[0], "state": {
        "activeFilters": {"seatsMin": 5, "dailyPriceTo": 2000000},
        "slotEvidence": {"seatsMin": {"origin": "user_provided", "sourceMessageId": "corrected", "evidenceText": correction}}}}
    AssistantService._fit_context(context, budget_override=4096)
    assert any(turn["content"] == correction for turn in context["history"])
    assert context["history"][-1]["content"] == "Tìm tiếp theo điều kiện đã đổi"
    assert context["contextLimited"] is True
    assert context["omittedCustomerTurns"] > 0


def test_large_historical_prices_do_not_displace_car_identity_or_current_customer_text():
    refs = [{"name": "vehicles.search", "data": {"items": [
        {"id": index, "brandName": "Brand", "modelName": f"Car {index}", "vehicleName": "Old display name " * 10,
         "pricePerDay": 1234567, "totalDynamicPrice": 2469134, "rentalDays": 2, "observedAt": "2026-11-01T00:00:00Z"}
        for index in range(1, 21)]}}]
    context = AssistantService._history_context(PlanRequest(history=[
        {"role": "assistant", "content": "Danh sách tham khảo", "references": refs},
        {"role": "user", "content": "So chiếc thứ mười chín với chiếc cuối cùng"}]))
    AssistantService._fit_context(context, budget_override=4096)
    cars = context["historicalReferences"][0]["references"][0]["data"]["items"]
    assert [(car["id"], car["displayedIndex"]) for car in cars] == [(index, index) for index in range(1, 21)]
    assert context["history"][-1]["content"] == "So chiếc thứ mười chín với chiếc cuối cùng"


def test_a_planner_returning_no_tools_is_not_automatically_a_valid_clarification():
    case = next(case for case in DATA["cases"] if case["expected"].get("clarification"))
    assert score_plan(case, {"query": "ngoài phạm vi", "tools": [], "intent": "OUT_OF_SCOPE"})["clarification"] is False


def test_compacted_last_assistant_turn_retains_the_question_at_the_end():
    context = AssistantService._history_context(PlanRequest(history=[
        {"role": "assistant", "content": "Thông tin tham khảo về xe. " * 150 + "Bạn muốn xem chiếc thứ năm đúng không?"},
        {"role": "user", "content": "đúng rồi"}]))
    assert context["lastAssistantTurn"]["content"].endswith("Bạn muốn xem chiếc thứ năm đúng không?")
    assert len(context["lastAssistantTurn"]["content"]) <= 1500


@pytest.mark.parametrize("transmission,canonical", [("mt", "Manual"), ("manual", "Manual"), ("số sàn", "Manual"), ("at", "Automatic"), ("CVT", "CVT")])
def test_tool_boundary_normalizes_catalog_codes_and_omits_optional_nulls(transmission, canonical):
    plan = Plan.model_validate({"query": "xe", "tools": [{"name": "vehicles.search", "arguments": {
        "transmission": transmission, "fuelType": "gasoline", "seatCount": None, "keyword": "", "startDate": None}}]})
    assert plan.tools[0].arguments == {"transmission": canonical, "fuelType": "Gasoline"}


@pytest.mark.parametrize("arguments", [{"transmission": "spaceship"}, {"fuelType": "free energy"}, {"seatCount": True}, {"dailyPriceTo": True}])
def test_unknown_or_invalid_constraints_are_not_silently_removed(arguments):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Plan.model_validate({"query": "xe", "tools": [{"name": "vehicles.search", "arguments": arguments}]})


@pytest.mark.parametrize("http_status", [200, 429])
def test_live_evaluation_fails_the_gate_for_wrong_output_or_provider_failure(monkeypatch, capsys, http_status):
    import httpx
    from types import SimpleNamespace
    from scripts.evaluate_context import main
    original_client = httpx.Client
    transport = httpx.MockTransport(lambda request: httpx.Response(http_status, json={"tools": [{"name": "vehicles.detail", "arguments": {"id": 11}}]}))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: original_client(transport=transport, **kwargs))
    monkeypatch.setattr("app.core.config.get_settings", lambda: SimpleNamespace(internal_api_key="evaluation-test-only"))
    assert main(["--live", "--family", "references", "--limit", "1"]) == 1
    assert "evaluation-test-only" not in capsys.readouterr().out


@pytest.mark.parametrize("content", ["Không tìm thấy xe 7 chỗ nào cho ngày mai.", "Hiện không có xe.", "Không còn xe phù hợp.", "Để kiểm tra xe cho ngày mai, bạn cho mình ngày trả nhé."])
def test_output_evaluation_requires_honest_lookup_failure_not_a_false_empty_or_an_unrelated_question(content):
    from scripts.evaluate_context import score_completion
    assert not all(score_completion("catalog_outage", content).values())


def test_booking_location_coordinates_stay_out_of_model_context():
    context = AssistantService._history_context(PlanRequest(history=[{"role": "user", "content": "Giao xe giúp tôi"}], state={
        "draft": {"slots": {"pickupMode": "delivery", "pickupAddress": "Địa chỉ riêng", "pickupLatitude": 16.1,
                              "pickupLongitude": 108.2, "returnLatitude": 16.2, "returnLongitude": 108.3}}}))
    assert context["state"]["draft"]["slots"] == {"pickupMode": "delivery"}
