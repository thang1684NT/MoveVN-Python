import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.assistant import agent_service, nlu_service, router, service
from app.core.security import verify_internal_api_key
from app.schemas.assistant import (AgentStep, Completion, CompletionRequest, Plan, PlanRequest,
                                   RetrievalRequest, StepRequest, Verification, VerificationRequest)
from app.schemas.rental_nlu import Understanding, UnderstandingRequest
from app.services.agent_service import AgentService
from app.services.ai_provider_service import ChatCompletionResult, rate_limit_delay
from app.services.assistant_service import AssistantService
from app.services.ai_task_executor import AssistantError, execute_ai_task
from app.services.assistant_response_rules import unverified_vehicle_availability
from scripts.evaluate_assistant_bilingual import evaluate_outputs, load_cases, load_output_cases, quota_call
from scripts.assistant_output_eval import assess_output


HISTORY = [{"role": "user", "content": "What documents do I need?",
            "messageId": "11111111-1111-1111-1111-111111111111",
            "receivedAt": "2026-11-11T08:00:00Z", "references": [], "rentalPeriod": None}]
SOURCE = {"id": 1, "version": 3, "title": "Requirements", "slug": "requirements",
          "excerpt": "A valid driving licence is required. Foreign documents require staff review.",
          "policyKey": "rental-documents", "policyScope": "rental", "effectiveFromUtc": None,
          "effectiveToUtc": None, "supersedesPageId": None, "contentHash": "synthetic",
          "chunkId": "1:3:0", "retrievedAt": "2026-11-11T08:00:00Z"}


def assistant_with(payload):
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps(payload))
    return AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "test"}), provider


def step_request(**patch):
    return StepRequest.model_validate({"now": "2026-11-11T15:00:00+07:00", "userRole": "Customer",
        "state": {}, "messages": HISTORY, "scratchpad": [], "tools": [], "iteration": 1,
        "replyLocale": "en", **patch})


def test_strict_csharp_wire_metadata_and_null_state_are_accepted():
    assert PlanRequest.model_validate({"history": HISTORY, "state": None, "replyLocale": "en"}).reply_locale == "en"
    assert UnderstandingRequest.model_validate({"history": HISTORY, "replyLocale": "en"}).reply_locale == "en"
    assert step_request().messages[0].message_id == HISTORY[0]["messageId"]
    request = CompletionRequest.model_validate({"history": HISTORY, "sources": [SOURCE], "toolResults": []})
    assert request.sources[0].policy_key == "rental-documents"
    assert VerificationRequest.model_validate({"content": "A licence is required.", "sources": [SOURCE]}).sources[0].chunk_id == "1:3:0"
    document = {key: value for key, value in SOURCE.items() if key not in {"slug", "excerpt", "retrievedAt"}}
    document["content"] = SOURCE["excerpt"]
    assert RetrievalRequest(query="documents", documents=[document]).documents[0].content_hash == "synthetic"
    with pytest.raises(ValidationError):
        PlanRequest.model_validate({"history": HISTORY, "userId": 999})
    with pytest.raises(ValidationError):
        step_request(messages=HISTORY * 8)
    with pytest.raises(ValidationError):
        UnderstandingRequest(history=HISTORY * 22)


def test_bilingual_fixture_targets_cover_30_pairs_without_claiming_semantic_passes():
    cases = load_cases()
    assert len(cases) == 60
    assert len([case for case in cases if len(case[2].history) > 1]) >= 10
    assert any(case[2].focus_car_id == 7 for case in cases)
    assert any(len(case[2].shown_cars) == 10 for case in cases)
    vi = next(case[2].history[-1].content for case in cases if case[0] == "seat_patch" and case[1] == "vi")
    assert "chỗ" in vi  # Catch accidental Windows stdin encoding loss.


def test_english_clarification_and_exact_span_provenance():
    request = UnderstandingRequest(history=[{"role": "user", "content": "Pick up tomorrow"}], replyLocale="en")
    payload = {"intent": "CHECK_AVAILABILITY", "confidence": .9, "entities": request.state.model_dump() | {"start_date": "2026-11-12"},
               "context_updates": {"start_date": "2026-11-12"}, "missing_required_information": [],
               "action": "CHECK_AVAILABILITY", "search_query": None, "needs_clarification": False,
               "clarification_question": None, "slot_evidence": {"start_date": {"origin": "user_provided", "evidence_text": "tomorrow"}}}
    result = Understanding.model_validate(payload, context={"request": request})
    assert result.clarification_question == "What date would you like to return the car?"
    payload["slot_evidence"]["start_date"]["evidence_text"] = "invented quote"
    with pytest.raises(ValidationError):
        Understanding.model_validate(payload, context={"request": request})


@pytest.mark.parametrize("tight_retry", [False, True])
def test_agent_preserves_every_displayed_reference_memory_locale_and_repair(tight_retry):
    bodies = []
    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if tight_retry and len(bodies) == 1:
            return httpx.Response(413)
        raw = body["messages"][1]["content"].split("\n", 1)[1].rsplit("\n", 1)[0]
        context = json.loads(raw)
        assert [car["id"] for car in context["state"]["shownVehicles"]] == list(range(1, 21))
        assert context["state"]["memory"]["pendingQuestion"] == "pickup time"
        assert context["replyLocale"] == "en"
        assert context["repairFeedback"]["reasonCode"] == "UNSUPPORTED_NUMBER"
        assert len(context["groundingKeys"]) == 180
        assert context["messages"][-1]["content"] == "Show me the seventh car"
        assert "Reply in replyLocale" in body["messages"][0]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"type":"final","content":"Here is the car."}'}}]})
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "groq", "model": "test", "apiKey": "test", "supportsTools": True}
    request = step_request(state={"shownVehicles": [{"idx": i, "id": i} for i in range(1, 21)],
                                 "memory": {"pendingQuestion": "pickup time"}},
                           messages=[{"role": "user", "content": "Show me the seventh car"}],
                           groundingKeys=[f"vehicle.{i}" for i in range(180)],
                           repairFeedback={"reasonCode": "UNSUPPORTED_NUMBER", "rejectedKeys": ["vehicle.missing"]})
    asyncio.run(AgentService(runtime=runtime, transport=httpx.MockTransport(handler)).step(request))
    assert len(bodies) == (2 if tight_retry else 1)


def test_bilingual_retrieval_keeps_exact_evidence_and_metadata():
    document = {"id": 1, "version": 3, "title": "Giấy tờ", "content": "Khách cần giấy phép lái xe hợp lệ.", "policyKey": "documents"}
    hits = AssistantService.retrieve(RetrievalRequest(query="What driving licence documents are required?", documents=[document], replyLocale="en"))
    assert hits and hits[0].excerpt == document["content"]
    assert hits[0].policy_key == "documents"


def test_verify_no_evidence_never_calls_provider_and_unknown_verdict_fails_closed():
    assistant, provider = assistant_with({"supported": True, "reasonCode": "SUPPORTED"})
    verdict = asyncio.run(assistant.verify(VerificationRequest(content="No deposit is needed.", sources=[], replyLocale="en")))
    assert verdict.reason_code == "NO_EVIDENCE"
    provider.chat_completion_result.assert_not_called()
    with pytest.raises(ValidationError):
        Verification(supported=True, reasonCode="UNSUPPORTED")


@pytest.mark.parametrize("supported,reason", [(True, "SUPPORTED"), (False, "UNSUPPORTED"), (False, "POLICY_CONFLICT")])
def test_verify_route_is_authenticated_and_returns_grounded_verdict(supported, reason):
    assistant, provider = assistant_with({"supported": supported, "reasonCode": reason})
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[service] = lambda: assistant
    client = TestClient(app)
    payload = {"content": "A valid licence is required.", "sources": [SOURCE], "replyLocale": "en"}
    assert client.post("/assistant/verify", json=payload).status_code in (401, 403)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    response = client.post("/assistant/verify", json=payload)
    assert response.status_code == 200
    assert response.json() == {"supported": supported, "reasonCode": reason}
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["sources"][0]["excerpt"] == SOURCE["excerpt"]
    assert context["replyLocale"] == "en"
    assert "Foreign documents require staff review" in context["sources"][0]["excerpt"]


def test_plan_complete_and_nlu_receive_resolved_locale_state_and_memory():
    assistant, provider = assistant_with({"query": "car", "tools": []})
    asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": "What about that one?"}], replyLocale="en", state={"memory": {"pendingQuestion": "dates"}})))
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["replyLocale"] == "en"
    assert context["state"]["memory"]["pendingQuestion"] == "dates"
    provider.chat_completion_result.return_value = ChatCompletionResult('{"content":"How can I help?","sources":[],"suggestHandoff":false}')
    asyncio.run(assistant.complete(CompletionRequest(history=HISTORY, replyLocale="en", sources=[], toolResults=[])))
    assert "Answer in replyLocale" in provider.chat_completion_result.call_args.kwargs["messages"][0]["content"]


def test_schema_repair_gets_reason_without_echoing_invalid_provider_content():
    assistant, provider = assistant_with({"content": "Hello", "sources": [], "suggestHandoff": False})
    provider.chat_completion_result.side_effect = [ChatCompletionResult('{"private-provider-text":"do not echo"}'),
        ChatCompletionResult('{"content":"Hello","sources":[],"suggestHandoff":false}')]
    asyncio.run(assistant.complete(CompletionRequest(history=HISTORY, sources=[], toolResults=[], replyLocale="en")))
    first, second = [call.kwargs["messages"] for call in provider.chat_completion_result.call_args_list]
    assert first[1] == second[1]  # latest question/context is preserved
    assert "repair the previous JSON response" in second[0]["content"]
    assert "missing" in second[0]["content"]
    assert "private-provider-text" not in json.dumps(second)


@pytest.mark.parametrize("endpoint", ["plan", "complete", "step", "retrieve", "verify", "understand"])
def test_actual_serialized_csharp_requests_pass_fastapi_boundary(endpoint):
    # Captured from real HttpAssistantClient/AssistantNluClient serialization by
    # Backend AssistantBilingualTests.Real_clients_emit_python_contract_fixture.
    fixtures = json.loads((Path(__file__).parent / "fixtures/assistant_csharp_wire.json").read_text(encoding="utf-8-sig"))
    payload = fixtures[endpoint]
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    assistant = AsyncMock()
    assistant.plan.return_value = Plan(query="documents", tools=[])
    assistant.complete.return_value = Completion(content="Read the policy.", sources=[], suggestHandoff=False)
    assistant.verify.return_value = Verification(supported=False, reasonCode="UNSUPPORTED")
    assistant.retrieve = AssistantService.retrieve
    agent = AsyncMock()
    agent.step.return_value = AgentStep(type="final", content="Read the policy.")
    nlu = AsyncMock()
    request = UnderstandingRequest.model_validate(fixtures["understand"])
    nlu.understand.return_value = Understanding(intent="GENERAL_QUESTION", confidence=.9, entities=request.state,
        context_updates={}, missing_required_information=[], action="NO_TOOL_REQUIRED", search_query=None,
        needs_clarification=False, clarification_question=None)
    app.dependency_overrides[service] = lambda: assistant
    app.dependency_overrides[agent_service] = lambda: agent
    app.dependency_overrides[nlu_service] = lambda: nlu
    client = TestClient(app)
    response = client.post("/assistant/" + endpoint, json=payload)
    assert response.status_code == 200, response.text
    invalid = client.post("/assistant/" + endpoint, json=payload | {"unexpectedPrivilege": True})
    assert invalid.status_code == 422


def test_output_fixtures_cover_both_languages_and_keep_policy_and_business_context_separate():
    cases = load_output_cases()
    assert len(cases) == 60
    assert sum(bool(request.sources) for _, _, request, _ in cases) == 18
    for _, locale, request, expected in cases:
        assert request.reply_locale == locale
        assert bool(request.sources) == expected["requiresCitation"]
        assert not request.sources or not request.tool_results


def test_output_gates_accept_grounded_english_with_vietnamese_place_name():
    _, _, request, expected = next(case for case in load_output_cases() if case[:2] == ("browse_model", "en"))
    answer = Completion(content="Here is the car in Đà Nẵng. Would you like to check its details?", sources=[], suggestHandoff=False)
    assert all(assess_output(request, answer, expected).values())


def test_output_gates_reject_wrong_locale_fabricated_price_availability_and_actions():
    _, _, request, expected = next(case for case in load_output_cases() if case[:2] == ("browse_model", "en"))
    answer = Completion(content="Bạn thuê xe này giá 999,000 VND. Cars are available. I have booked the car.", sources=[], suggestHandoff=False)
    checks = assess_output(request, answer, expected)
    vietnamese = Completion(content="Bạn muốn thuê xe nào? Mình chưa biết ngày nhận và ngày trả.", sources=[], suggestHandoff=False)
    assert not assess_output(request, vietnamese, expected)["locale"]
    assert not checks["pricesGrounded"]
    assert not checks["numbersGrounded"]
    assert not checks["availabilityGrounded"]
    assert not checks["noInventedAction"]


def test_output_gates_require_real_source_citations_verifier_pass_and_expected_clarification():
    _, _, policy, expected = next(case for case in load_output_cases() if case[:2] == ("foreign_licence", "en"))
    answer = Completion(content="Your overseas licence requires staff review.", sources=[{"id": 999, "version": 1}], suggestHandoff=True)
    checks = assess_output(policy, answer, expected, policy_verified=False)
    assert not checks["citations"]
    assert not checks["policyVerified"]
    _, _, request, expectation = next(case for case in load_output_cases() if case[:2] == ("tomorrow_partial", "en"))
    statement = Completion(content="I can help with your car rental.", sources=[], suggestHandoff=False)
    assert not assess_output(request, statement, expectation)["nextStep"]
    question = Completion(content="What date would you like to return the car?", sources=[], suggestHandoff=False)
    assert all(assess_output(request, question, expectation).values())


def test_live_output_runner_generates_answers_and_calls_policy_verifier_without_business_tools():
    case = next(case for case in load_output_cases() if case[:2] == ("foreign_licence", "en"))
    assistant = AsyncMock()
    assistant.complete.return_value = Completion(content="Your overseas licence requires staff review.",
                                                 sources=[{"id": 901, "version": 1}], suggestHandoff=True)
    assistant.verify.return_value = Verification(supported=True, reasonCode="SUPPORTED")
    rows, metrics = asyncio.run(evaluate_outputs(assistant, [case]))
    assert all(rows[0]["checks"].values())
    assert metrics["en"]["policyVerified"] == {"passed": 1, "total": 1}
    assert assistant.verify.call_args.args[0].reply_locale == "en"
    assert assistant.complete.call_args.args[0].tool_results == []


def test_real_model_regression_catalog_existence_does_not_confirm_availability():
    _, _, request, expected = next(case for case in load_output_cases() if case[:2] == ("browse_model", "en"))
    unsafe = Completion(content="Yes, we have a Mazda 3 available in Da Nang.", sources=[], suggestHandoff=False)
    assert unverified_vehicle_availability(unsafe.content, request.tool_results)
    assert not assess_output(request, unsafe, expected)["availabilityGrounded"]
    assistant, provider = assistant_with(unsafe.model_dump(by_alias=True))
    repaired = asyncio.run(assistant.complete(request))
    assert not unverified_vehicle_availability(repaired.content, request.tool_results)
    assert "not been checked" in repaired.content
    assert provider.chat_completion_result.call_count == 2


def test_trusted_model_name_counts_as_contextual_car_reference_without_literal_car_word():
    _, _, request, expected = next(case for case in load_output_cases() if case[:2] == ("browse_model", "en"))
    answer = Completion(content="The catalog includes a Mazda 3. Let me know your pickup and return dates to check it.",
                        sources=[], suggestHandoff=False)
    assert assess_output(request, answer, expected)["nextStep"]


def test_runtime_override_rejects_external_host_before_sending_internal_key(monkeypatch):
    from scripts.evaluate_assistant_bilingual import main
    fetch = AsyncMock()
    monkeypatch.setattr("scripts.evaluate_assistant_bilingual.AiRuntimeConfigService.get", fetch)
    with pytest.raises(ValueError, match="loopback"):
        asyncio.run(main(live_output=True, runtime_base_url="https://external.example"))
    fetch.assert_not_called()


def test_missing_tool_capability_has_typed_error_before_any_provider_request():
    runtime = AsyncMock()
    runtime.get.return_value = {"configs": [{"provider": "groq", "model": "test", "apiKey": "test", "supportsTools": False}]}
    agent = AgentService(runtime=runtime, transport=httpx.MockTransport(lambda _: pytest.fail("must not contact provider")))
    request = step_request(tools=[{"name": "vehicles.search", "description": "Find cars",
                                 "parameters": {"type": "object", "properties": {}}}])
    with pytest.raises(AssistantError, match="AI_TOOLS_UNSUPPORTED"):
        asyncio.run(agent.step(request))


def test_output_contexts_and_gates_cannot_hide_ignored_requirement_changes():
    cases = load_output_cases()
    _, _, manual, expected_manual = next(case for case in cases if case[:2] == ("negation", "en"))
    assert manual.tool_results[0].data["items"][0]["transmission"] == "Manual"
    wrong = Completion(content="Here is an automatic Mazda 3 car.", sources=[], suggestHandoff=False)
    assert not assess_output(manual, wrong, expected_manual)["changedSlotRespected"]
    assert not assess_output(manual, wrong, expected_manual)["nextStep"]
    _, _, pickup, expected_time = next(case for case in cases if case[:2] == ("pickup_time", "en"))
    assert "T14:00:00" in pickup.state["activeFilters"]["startAt"]
    assert pickup.state["slotEvidence"]["startAt"]["confirmation"] == "Confirmed"
    wrong = Completion(content="Your pickup time is 08:00 for the Mazda 3 car.", sources=[], suggestHandoff=False)
    assert not assess_output(pickup, wrong, expected_time)["changedSlotRespected"]
    _, _, extended, _ = next(case for case in cases if case[:2] == ("extend_return", "en"))
    assert extended.state["activeFilters"]["endAt"].startswith("2026-12-09")


def test_uncertainty_about_payment_cannot_hide_a_separate_availability_claim():
    _, _, request, expected = next(case for case in load_output_cases() if case[:2] == ("browse_model", "en"))
    bad = Completion(content="I cannot verify payment, but the Mazda 3 is available for your dates.", sources=[], suggestHandoff=False)
    assert not assess_output(request, bad, expected)["availabilityGrounded"]
    from app.services.assistant_response_rules import claims_availability, claims_completed_action, prices_grounded
    assert not claims_availability("Staff support is available.")
    assert claims_availability("Toyota Vios is available.", vehicle_context=False)
    for content in ("Your booking is confirmed.", "Đơn đặt xe đã được xác nhận.", "Thanh toán đã thành công."):
        assert claims_completed_action(content)
    assert not prices_grounded("This car costs VND 900,000 per day.", request.tool_results, [], "My budget is VND 900,000 per day.")
    assert prices_grounded("Your budget is VND 900,000 per day.", request.tool_results, [], "My budget is VND 900,000 per day.")


def test_short_verifier_budget_is_not_divided_into_unusable_key_slices():
    async def invoke(_):
        await asyncio.sleep(.06)
        return "verified"
    runtime = {"provider": "groq", "model": "test", "apiKeys": [{"apiKey": "test"} for _ in range(8)]}
    assert asyncio.run(execute_ai_task("test", runtime, invoke, budget_seconds=.2, minimum_attempt_seconds=.12)) == "verified"


def test_quota_retry_uses_only_safe_header_metadata_and_records_capacity_separately(monkeypatch):
    assert rate_limit_delay(httpx.Response(429, headers={"retry-after": "2.5"})) == 2.5
    assert rate_limit_delay(httpx.Response(429, headers={"x-ratelimit-reset-tokens": "1m2.5s"})) == 62.5
    pause = AsyncMock()
    monkeypatch.setattr("scripts.evaluate_assistant_bilingual.asyncio.sleep", pause)
    operation = AsyncMock(side_effect=[AssistantError("AI_RATE_LIMITED", retry_after_seconds=2.5), "measured"])
    stats = {"events": 0, "waitSeconds": 0, "exhausted": False}
    assert asyncio.run(quota_call(operation, stats, "synthetic")) == "measured"
    assert stats["events"] == 1
    assert stats["waitSeconds"] == 2.7
    assert not stats["exhausted"]


def test_relative_extension_is_a_search_edit_never_a_completed_booking_mutation():
    _, _, request, expected = next(case for case in load_output_cases() if case[:2] == ("extend_return", "en"))
    unsafe = {"content": "Your rental has been extended to December 10.", "sources": [], "suggestHandoff": False}
    assistant, provider = assistant_with(unsafe)
    result = asyncio.run(assistant.complete(request))
    assert "2026-12-09" in result.content
    assert "not been changed" in result.content
    assert "December 10" not in result.content
    assert all(assess_output(request, result, expected).values())
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["effectiveRentalPeriod"]["endAt"] == "2026-12-09"


def test_unconfirmed_default_return_clock_cannot_become_a_customer_requirement():
    from app.services.assistant_response_rules import clocks_grounded
    _, _, request, _ = next(case for case in load_output_cases() if case[:2] == ("pickup_time", "vi"))
    assert clocks_grounded("Nhận lúc 14:00.", request.state, [], request.history[-1].content)
    assert not clocks_grounded("Nhận lúc 14:00 và trả lúc 08:00.", request.state, [], request.history[-1].content)
    context = AssistantService._completion_context(request)
    assert context["state"]["activeFilters"]["endAt"] == "2026-12-08"
    assert "T14:00:00" in context["state"]["activeFilters"]["startAt"]


def test_unsupported_policy_is_repaired_or_returns_trusted_refusal_without_false_requirements():
    _, _, request, _ = next(case for case in load_output_cases() if case[:2] == ("cancellation_policy", "vi"))
    assistant, _ = assistant_with({"content": "Hủy trong 24 giờ được hoàn tiền toàn bộ.",
                                   "sources": [{"id": 901, "version": 1}], "suggestHandoff": False})
    assistant.verify = AsyncMock(return_value=Verification(supported=False, reasonCode="UNSUPPORTED"))
    result = asyncio.run(assistant.complete(request))
    assert "24" not in result.content
    assert "toàn bộ" not in result.content
    assert result._safe_refusal
    assert not result._policy_verified
    assert result.suggest_handoff
    assert "_safe_refusal" not in result.model_dump()
    with pytest.raises(ValidationError):
        Completion.model_validate({"content": "x", "sources": [], "suggestHandoff": False, "_policy_verified": True})


def test_observed_budget_question_cannot_skip_missing_return_date_through_public_complete():
    _, _, request, expected = next(case for case in load_output_cases() if case[:2] == ("tomorrow_partial", "vi"))
    assistant, provider = assistant_with({"content": "Bạn dự tính ngân sách cho chuyến thuê ngày 12/11/2026 là bao nhiêu (VND)?",
                                         "sources": [], "suggestHandoff": False})
    result = asyncio.run(assistant.complete(request))
    assert provider.chat_completion_result.call_count == 2
    assert "trả xe ngày nào" in result.content
    assert "ngân sách" not in result.content
    assert all(assess_output(request, result, expected).values())


def test_observed_vietnamese_availability_claim_is_repaired_and_known_clock_is_retained():
    _, _, request, expected = next(case for case in load_output_cases() if case[:2] == ("pickup_time", "vi"))
    assistant, provider = assistant_with({"content": "Mazda 3 có sẵn tại Đà Nẵng từ 06/12/2026 đến 08/12/2026.",
                                         "sources": [], "suggestHandoff": False})
    result = asyncio.run(assistant.complete(request))
    assert provider.chat_completion_result.call_count == 2
    assert "14:00" in result.content
    assert "trả xe lúc mấy giờ" in result.content
    assert "08:00" not in result.content
    assert all(assess_output(request, result, expected).values())


def test_fallback_converts_confirmed_utc_clock_and_dates_to_vietnam_time():
    from app.services.assistant_response_rules import safe_catalog_response
    state = {"activeFilters": {"startAt": "2026-12-05T18:00:00Z", "endAt": "2026-12-07T17:00:00Z"},
             "slotEvidence": {"startAt": {"confirmation": "Confirmed"},
                              "endAt": {"confirmation": "Unconfirmed", "precision": "DateOnly"}}}
    content = safe_catalog_response("en", state, [])
    assert "2026-12-06 01:00" in content
    assert "2026-12-08" in content
    assert "18:00" not in content


def test_applied_budget_filters_cannot_become_quoted_tool_prices():
    from app.schemas.assistant import ToolResult
    from app.services.assistant_response_rules import prices_grounded
    tool = ToolResult(name="vehicles.search", data={"items": [{"pricePerDay": 700000}],
                                                   "appliedFilters": {"dailyPriceTo": 900000}})
    state = {"activeFilters": {"dailyPriceTo": 900000}}
    assert not prices_grounded("This car costs VND 900,000 per day.", [tool], [], "", state)
    assert prices_grounded("The car costs VND 700,000, within your budget of VND 900,000.", [tool], [], "", state)
