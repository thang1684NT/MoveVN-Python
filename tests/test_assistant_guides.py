import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.schemas.assistant import CompletionRequest, PlanRequest, RetrievalRequest, Source
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_evidence import selected_sources, source_context
from app.services.assistant_knowledge import standalone_knowledge_query
from app.services.assistant_response_rules import narrative_numbers_grounded, unverified_completed_action
from app.services.assistant_service import AssistantService
from app.services.cms_evidence import readable_excerpt


PAGES = json.loads((Path(__file__).parent / "fixtures/assistant_public_guides.json").read_text(encoding="utf-8"))
SOURCES = {page["id"]: Source(id=page["id"], version=page["version"], title=page["title"], slug=page["slug"],
    excerpt=page["content"], content_type=page["content_type"], policy_scope=page["policy_scope"]) for page in PAGES}
RUNTIME = {"provider": "cerebras", "model": "gpt-oss-120b", "apiKey": "test-only", "baseUrl": "https://test.invalid/v1"}
GUIDE = "1. Xác thực CCCD và giấy phép lái xe phù hợp.\n2. Chọn xe, ngày nhận và ngày trả; thuê ít nhất 1 ngày.\n3. Gửi yêu cầu đặt xe.\n4. Chờ chủ xe duyệt.\n5. Thanh toán cọc tối thiểu 20%, mức cụ thể tùy xe.\n6. Ký hợp đồng bằng mã OTP 6 số; cả hai bên cần ký.\n7. Nhận và trả xe theo biên bản."


@pytest.mark.parametrize("question,page_id", [
    ("hướng dẫn tôi quy trình thuê xe", 14), ("hướng dẫn đặt xe", 14),
    ("cách đăng ký làm chủ xe", 40), ("cách đăng kí làm chủ xe", 40),
    ("đăng xe gồm các bước nào", 41), ("cách đăng kí xe cho thuê trên hệ thống", 41),
    ("How do I rent a car?", 14), ("How do I become a vehicle owner?", 40),
    ("What are the steps for listing my car?", 41),
])
def test_public_guide_questions_have_a_stable_knowledge_route_without_a_planner_call(question, page_id):
    provider = AsyncMock()
    state = {"memory": {"pendingQuestion": "Ngày trả xe?", "blockedFields": [{"field": "dates"}]}}
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    plan = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": question}], state=state)))
    assert plan.intent == "KNOWLEDGE_GUIDE" and not plan.tools
    provider.chat_completion_result.assert_not_called()
    request = CompletionRequest(history=[{"role": "user", "content": question}], sources=list(SOURCES.values()), toolResults=[], state=state)
    selected = selected_sources(request)
    assert {source.id for source in selected} == {page_id}


def test_listing_paraphrases_use_the_same_retrieval_query_and_top_document():
    queries = [standalone_knowledge_query(question) for question in ("đăng xe gồm các bước nào", "cách đăng kí xe cho thuê trên hệ thống")]
    assert queries[0] == queries[1]
    for query in queries:
        hits = AssistantService.retrieve(RetrievalRequest(query=query, documents=[{
            "id": page["id"], "version": page["version"], "title": page["title"], "content": page["content"]} for page in PAGES]))
        assert hits[0].id == 41


@pytest.mark.parametrize("question", ["Hướng dẫn đặt xe rồi tìm xe 7 chỗ cho tôi", "How to list my car and find available cars?", "Đăng xe giúp tôi, xe 123", "Cho tôi xem đơn của tôi và hướng dẫn đặt xe"])
def test_mixed_live_requests_do_not_bypass_semantic_planning(question):
    assert standalone_knowledge_query(question) is None


def test_cms_rendering_keeps_the_actual_conditions_and_removes_layout_noise():
    rendered = source_context(SOURCES[14])
    assert rendered["title"] == "Hướng dẫn đặt xe" and rendered["contentType"] == "GUIDE"
    assert "20%" in rendered["excerpt"] and "OTP 6 số" in rendered["excerpt"]
    assert "Hợp đồng chỉ có hiệu lực khi cả hai bên đã ký" in rendered["excerpt"]
    assert '"sections"' not in rendered["excerpt"] and "<p>" not in rendered["excerpt"]
    assert len(rendered["excerpt"]) < len(SOURCES[14].excerpt)
    assert SOURCES[14].excerpt == PAGES[0]["content"]  # Original citation remains exact.
    unknown = '{"version":1,"sections":[{"type":"unknown","amount":200000}]}'
    assert readable_excerpt(unknown) == unknown


def test_step_numbers_are_formatting_but_unsupported_fees_durations_and_statuses_stay_rejected():
    assert narrative_numbers_grounded(GUIDE, [], [SOURCES[14]], "hướng dẫn tôi quy trình thuê xe")
    for addition in ("Phí xử lý là 999.000 VND.", "Bạn phải thuê ít nhất 99 ngày.", "Cọc bắt buộc 35%."):
        assert not narrative_numbers_grounded(GUIDE + "\n" + addition, [], [SOURCES[14]], "quy trình thuê xe")
    assert not unverified_completed_action("Sau khi thanh toán thành công, bạn ký hợp đồng.", [])
    assert not unverified_completed_action("**Sau khi thanh toán thành công**, bạn ký hợp đồng.", [])
    assert unverified_completed_action("Sau khi chọn xe, mình đã đặt xe thành công cho bạn.", [])
    assert unverified_completed_action("After I have listed your car, you can receive bookings.", [])
    assert unverified_completed_action("Your booking is confirmed.", [])


def test_double_encoded_cms_text_cannot_create_invalid_unicode():
    content = json.dumps({"version": 1, "sections": [{"type": "richtext", "content": r"\u003cp\u003eHướng dẫn \ud83d\ude80\u003c/p\u003e"}]})
    rendered = readable_excerpt(content)
    assert "Hướng dẫn" in rendered
    rendered.encode("utf-8")


@pytest.mark.parametrize("page_id,question,answer", [
    (14, "hướng dẫn tôi quy trình thuê xe", GUIDE),
    (40, "cách đăng ký làm chủ xe", "1. Tạo tài khoản MoveVN.\n2. Xác minh CCCD.\n3. Cập nhật tài khoản ngân hàng.\n4. Làm theo mục đăng ký chủ xe trên ứng dụng; một số hồ sơ cần kiểm duyệt."),
    (41, "đăng xe gồm các bước nào", "1. Nhập thông tin xe, hình ảnh, giá thuê và chính sách cọc, giao xe.\n2. Tải giấy tờ xe để kiểm chứng.\n3. Gửi tin đăng để kiểm duyệt; xe chỉ hiển thị sau khi được duyệt."),
])
def test_grounded_guides_take_only_generate_and_verify_and_never_turn_into_catalog_copy(page_id, question, answer):
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [
        ChatCompletionResult(json.dumps({"content": answer, "sources": [{"id": page_id, "version": SOURCES[page_id].version}], "suggestHandoff": False})),
        ChatCompletionResult('{"supported":true,"reasonCode":"SUPPORTED"}')]
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    request = CompletionRequest(history=[{"role": "user", "content": question}], sources=list(SOURCES.values()), toolResults=[],
        state={"memory": {"blockedFields": [{"field": "dates"}], "pendingQuestion": "Ngày trả?"}})
    result = asyncio.run(assistant.complete(request))
    assert result.content == answer and result._policy_verified
    assert provider.chat_completion_result.call_count == 2
    assert "các xe bên dưới" not in result.content
    for call in provider.chat_completion_result.call_args_list:
        context = json.loads(call.kwargs["messages"][1]["content"])
        assert {source["id"] for source in context["sources"]} == {page_id}
