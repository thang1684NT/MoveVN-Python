"""Reported conversation regressions. Provider mocks test routing/contracts, not answer quality."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from app.schemas.assistant import CompletionRequest, PlanRequest, Source, VerificationRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantService
from app.services.assistant_evidence import verification_digest
from app.services.rental_semantics import VEHICLE_DISCOVERY_SEMANTICS

RUNTIME = {"provider": "cerebras", "model": "gpt-oss-120b", "apiKey": "test-only",
           "baseUrl": "https://cerebras.test/v1", "timeoutSeconds": 30}
SOURCE = {"id": 14, "version": 8, "title": "Hướng dẫn đặt xe", "slug": "dat-xe", "contentType": "GUIDE",
          "excerpt": "Khách thuê cần xác thực CCCD và giấy phép lái xe phù hợp. Tiền cọc tối thiểu 20%."}
HISTORY = [
    {"role": "user", "content": "tôi muốn đăng xe lên cho thuê thì làm như nào"},
    {"role": "assistant", "content": "Chuẩn bị thông tin xe và gửi tin đăng chờ kiểm duyệt."},
    {"role": "user", "content": "tôi muốn tìm xe đi trong đô thị"},
    {"role": "assistant", "content": "Bạn xem các xe bên dưới nhé. Bạn muốn thuê ngày nào?"},
]
STATE = {"lastIntent": "VEHICLE_SEARCH", "activeFilters": {"type": "Car", "province": "Đà Nẵng"},
         "memory": {"blockedFields": [{"field": "dates", "reason": "weekend"}], "pendingQuestion": "Ngày thuê?"}}


@pytest.mark.parametrize("question", [
    "tôi muốn thuê xe đi trong đô thị nhỏ",
    "tôi muốn tìm xe đi trong đô thị nhỏ",
    "toi muon thue xe nho gon de di trong pho",
    "I want to rent a compact car for city driving",
])
@pytest.mark.parametrize("history,state", [([], None), (HISTORY, STATE)])
def test_use_case_discovery_reaches_shared_semantic_planner_with_existing_filters(question, history, state):
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps({
        "query": question, "intent": "VEHICLE_SEARCH",
        "tools": [{"name": "vehicles.search", "arguments": {}}]}))
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    plan = asyncio.run(assistant.plan(PlanRequest(
        history=[*history, {"role": "user", "content": question}], state=state)))
    provider.chat_completion_result.assert_awaited_once()
    messages = provider.chat_completion_result.call_args.kwargs["messages"]
    assert VEHICLE_DISCOVERY_SEMANTICS in messages[0]["content"]
    context = json.loads(messages[1]["content"])
    assert context["history"][-1]["content"] == question
    if state:
        assert context["state"]["activeFilters"] == state["activeFilters"]
    assert plan.intent == "VEHICLE_SEARCH" and plan.query == question
    assert plan.policy_query is None
    assert len(plan.tools) == 1 and plan.tools[0].name == "vehicles.search"
    assert plan.tools[0].arguments == {}


@pytest.mark.parametrize("history,state", [([], None), (HISTORY, STATE)])
def test_documents_question_uses_latest_question_despite_old_search(history, state):
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult('{"query":"documents","tools":[],"policyQuery":"giấy tờ"}')
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    request = PlanRequest(history=[*history, {"role": "user", "content": "khi thuê xe cần mang giấy tờ gì"}], state=state)
    plan = asyncio.run(assistant.plan(request))
    assert plan.tools == [] and plan.policy_query
    provider.chat_completion_result.assert_not_called()
    context = assistant._completion_context(CompletionRequest(**request.model_dump(), sources=[SOURCE], tool_results=[]))
    assert len(context["history"]) == 1
    assert context["state"] is None


@pytest.mark.parametrize("question", ["khi xe gặp tai nạn thì cần làm gì", "xe đang thuê bị chết máy thì làm sao?",
    "What should I do if my rental car breaks down?", "khi xe bị tai nạn"])
def test_general_incident_advice_is_in_scope_without_cms(question):
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult('{"query":"incident","tools":[]}')
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    plan = asyncio.run(assistant.plan(PlanRequest(history=[*HISTORY, {"role": "user", "content": question}], state=STATE)))
    assert plan.intent == "GENERAL_ADVICE" and not plan.tools and plan.policy_query is None
    provider.chat_completion_result.assert_not_called()


def test_verifier_receives_latest_question_and_sufficient_json_budget():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult('{"supported":true,"reasonCode":"SUPPORTED"}')
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    request = VerificationRequest(content="Cần CCCD và giấy phép lái xe phù hợp.", sources=[SOURCE],
                                  question="khi thuê xe cần mang giấy tờ gì")
    asyncio.run(assistant.verify(request))
    args = provider.chat_completion_result.call_args.kwargs
    assert json.loads(args["messages"][1]["content"])["question"] == request.question
    assert args["max_tokens"] >= 1024


def test_receipt_cannot_be_reused_for_another_question():
    sources = [Source.model_validate(SOURCE)]
    digest = verification_digest("Cần CCCD.", sources, "Cần giấy tờ gì?")
    assert digest != verification_digest("Cần CCCD.", sources, "Cần cọc không?")


def test_citation_and_evidence_repairs_share_one_rewrite():
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [
        ChatCompletionResult('{"content":"Cần CCCD.","sources":[{"id":999,"version":1}],"suggestHandoff":false}'),
        ChatCompletionResult('{"content":"Mình đã thanh toán cho bạn.","sources":[{"id":14,"version":8}],"suggestHandoff":false}'),
        ChatCompletionResult('{"supported":false,"reasonCode":"UNSUPPORTED"}'),
        ChatCompletionResult('{"content":"Cần CCCD.","sources":[{"id":14,"version":8}],"suggestHandoff":false}'),
        ChatCompletionResult('{"supported":true,"reasonCode":"SUPPORTED"}'),
    ]
    request = CompletionRequest(history=[{"role": "user", "content": "khi thuê xe cần mang giấy tờ gì"}],
                                sources=[SOURCE], tool_results=[])
    result = asyncio.run(AssistantService(provider=provider, runtime_config=RUNTIME).complete(request))
    generations = [call for call in provider.chat_completion_result.call_args_list
                   if "You verify" not in call.kwargs["messages"][0]["content"]]
    assert len(generations) <= 2
    assert "đã thanh toán" not in result.content


def test_general_advice_has_no_policy_verification_and_ignores_search_pending_fields():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps({"content":
        "Bạn ưu tiên an toàn, dừng ở vị trí phù hợp nếu có thể và liên hệ chủ xe hoặc cứu hộ. Xe đang gặp biểu hiện gì?",
        "sources": [], "suggestHandoff": False}))
    request = CompletionRequest(history=[*HISTORY, {"role": "user", "content": "xe bị chết máy thì làm sao"}],
        state={**STATE, "lastIntent": "GENERAL_ADVICE"}, sources=[], tool_results=[])
    result = asyncio.run(AssistantService(provider=provider, runtime_config=RUNTIME).complete(request))
    assert "Ngày thuê" not in result.content
    provider.chat_completion_result.assert_awaited_once()


def test_physical_call_budget_counts_fallback_and_preserves_usage_on_failure(monkeypatch):
    from contextlib import asynccontextmanager
    import httpx
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.api.assistant import router, service
    from app.core.security import verify_internal_api_key
    posted = []
    def handler(request):
        posted.append(request)
        return httpx.Response(500, json={"error": "test failure"})
    @asynccontextmanager
    async def client(**kwargs):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            yield transport
    monkeypatch.setattr("app.services.ai_provider_service.ai_http_client", client)
    runtime = {"configs": [{**RUNTIME, "apiKey": "key-" + str(i), "taskConfigId": i} for i in range(1, 7)]}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[service] = lambda: AssistantService(runtime_config=runtime)
    with TestClient(app) as browser:
        response = browser.post("/assistant/complete", json={"history": [{"role": "user", "content": "Explain CVT"}],
            "state": {"lastIntent": "GENERAL_ADVICE"}, "sources": [], "toolResults": []},
            headers={"X-Assistant-Calls-Remaining": "2"})
    assert len(posted) == 2
    assert response.headers["X-Assistant-Model-Calls"] == "2"
    assert response.headers["X-Assistant-Usage-Complete"] == "false"
    assert response.headers["X-Assistant-Response-Kind"] == "safe_refusal"


def test_general_advice_cannot_invent_platform_refunds():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps({"content":
        "MoveVN sẽ hoàn toàn bộ tiền và chi phí cứu hộ cho bạn.", "sources": [], "suggestHandoff": False}))
    request = CompletionRequest(history=[{"role": "user", "content": "xe chết máy thì làm sao?"}],
        state={"lastIntent": "GENERAL_ADVICE"}, sources=[], tool_results=[])
    result = asyncio.run(AssistantService(provider=provider, runtime_config=RUNTIME).complete(request))
    assert "hoàn toàn bộ" not in result.content and result._safe_refusal


def test_licence_class_check_does_not_misread_customer_service_prose():
    from app.services.assistant_response_rules import policy_quantity_issues
    source = Source.model_validate(SOURCE)
    assert policy_quantity_issues("Bạn liên hệ hỗ trợ khách hàng để được giải thích.", [source], []) == []
    assert policy_quantity_issues("Cần bằng A cho xe máy, bằng B cho ô tô.", [source], []) == [
        "unsupported_licence_class:a", "unsupported_licence_class:b"]


def test_general_incident_guidance_can_offer_staff_without_claiming_insurance_coverage():
    from app.services.assistant_scope import platform_policy_claim
    assert not platform_policy_claim("Nếu có bảo hiểm, liên hệ công ty bảo hiểm để được hướng dẫn. Bạn có thể nhờ nhân viên MoveVN hỗ trợ.")
    assert platform_policy_claim("Gọi 123456 để được cứu hộ.")
    assert platform_policy_claim("MoveVN sẽ chi trả toàn bộ phí cứu hộ.")


def test_booking_instructions_are_policy_even_when_worded_as_a_followup():
    provider = AsyncMock()
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    plan = asyncio.run(assistant.plan(PlanRequest(history=[*HISTORY,
        {"role": "user", "content": "giờ muốn đặt xe tôi cần làm những gì"}], state=STATE)))
    assert plan.intent == "KNOWLEDGE_GUIDE" and plan.policy_query
    provider.chat_completion_result.assert_not_called()


def test_general_complaint_rights_do_not_expand_a_specific_support_channel():
    from app.services.assistant_response_rules import support_channel_issues
    specific = Source.model_validate({**SOURCE, "excerpt": "Kênh ticket hiện dành cho khách thuê."})
    general = Source.model_validate({**SOURCE, "id": 16, "excerpt": "Các bên gửi yêu cầu khiếu nại kèm bằng chứng."})
    assert support_channel_issues("Ticket này dành cho khách thuê và chủ xe.", [specific, general])
    assert support_channel_issues("Ticket chỉ dành cho khách thuê, nhưng cả hai bên đều có thể sử dụng.", [specific, general])
    assert support_channel_issues("Mở ticket trong 48 giờ sau trả xe.", [specific, general])
    assert not support_channel_issues("Ticket dành cho khách thuê. Chủ xe dùng quy trình khiếu nại.", [specific, general])
    assert not support_channel_issues("Ticket chưa dành cho chủ xe.", [specific])
    updated = specific.model_copy(update={"excerpt": "Ticket dành cho khách thuê và chủ xe."})
    assert not support_channel_issues("Ticket dành cho cả chủ xe.", [updated])


def test_persistent_channel_conflation_returns_the_exact_specific_faq_instead_of_false_permissions():
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps({"content":
        "Ticket dành cho cả khách thuê và chủ xe.", "sources": [{"id": 51, "version": 1}], "suggestHandoff": False}))
    source = {**SOURCE, "id": 51, "version": 1, "title": "Khi có vấn đề", "contentType": "FAQ",
              "excerpt": "Kênh ticket hiện dành cho khách thuê. Tranh chấp dùng quy trình khiếu nại riêng."}
    request = CompletionRequest(history=[{"role": "user", "content": "khi phát sinh tranh chấp thì làm gì"}],
        sources=[source], tool_results=[])
    answer = asyncio.run(AssistantService(provider=provider, runtime_config=RUNTIME).complete(request))
    assert source["excerpt"] in answer.content and answer._source_excerpt
    assert answer._policy_verified and answer._verification_digest
    assert provider.chat_completion_result.await_count == 2


def test_cccd_acronym_is_not_expanded_as_a_different_identity_document():
    from app.schemas.assistant import Verification
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult(json.dumps({"content":
        "Cần Chứng minh nhân dân (CCCD) đã xác thực.", "sources": [{"id": 14, "version": 8}], "suggestHandoff": False}))
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    assistant.verify = AsyncMock(return_value=Verification(supported=True, reason_code="SUPPORTED"))
    answer = asyncio.run(assistant.complete(CompletionRequest(history=[{"role": "user", "content": "khi thuê xe cần mang giấy tờ gì"}],
        sources=[SOURCE], tool_results=[])))
    assert "Căn cước công dân (CCCD)" in answer.content
    assert "Chứng minh nhân dân" not in answer.content
