import asyncio
from contextlib import asynccontextmanager
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.assistant import router, service
from app.core.security import verify_internal_api_key
from app.schemas.assistant import CompletionRequest, PlanRequest, Source, VerificationRequest
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_evidence import verification_digest
from app.services.assistant_service import AssistantService, POLICY_COMPLETION_PROMPT
from app.services.assistant_usage import record_response, trace_scope, usage_scope
from app.services.ai_task_executor import AssistantError
from scripts.evaluate_assistant_bilingual import main as evaluate_main


RUNTIME = {"provider": "cerebras", "model": "gpt-oss-120b", "apiKey": "test-only",
           "baseUrl": "https://cerebras.test/v1", "timeoutSeconds": 30}
SOURCE = {"id": 1, "version": 2, "title": "Giấy tờ", "slug": "documents",
          "excerpt": "Cần giấy phép lái xe hợp lệ. Giấy tờ nước ngoài cần nhân viên kiểm tra.",
          "policyKey": "documents", "policyScope": "rental", "contentHash": "snapshot-1",
          "effectiveFromUtc": "2026-01-01T00:00:00Z", "retrievedAt": "2026-12-02T00:00:00Z", "chunkId": "first"}


@pytest.mark.parametrize("question", [
    "Chính sách hủy xe thế nào?", "Hủy xe trước một ngày có mất phí không?",
    "What documents do I need?", "What is the cancellation policy?",
])
def test_clear_policy_question_skips_model_planning(question):
    provider = AsyncMock()
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    plan = asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": question}])))
    assert plan.tools == [] and plan.policy_query == question
    provider.chat_completion_result.assert_not_called()


@pytest.mark.parametrize("question,state", [
    ("Tìm xe 7 chỗ rồi cho biết chính sách hủy", None),
    ("Find a car and explain the cancellation policy", None),
    ("Chính sách hủy và có mã khuyến mãi nào đang dùng được không?", None),
    ("What is the refund policy and which promotions are available?", None),
    ("Chính sách hủy xe, hủy xe giúp tôi nhé?", None),
    ("How can I cancel my booking?", None),
    ("Chính sách hủy đơn 123 thế nào?", None),
    ("Cái đó thì sao?", None),
    ("Chính sách hủy xe thế nào?", {"memory": {"pendingQuestion": "Ngày trả xe?"}}),
    ("Chính sách hủy xe thế nào?", {"memory": "invalid"}),
])
def test_mixed_live_or_contextual_questions_keep_planner(question, state):
    provider = AsyncMock()
    provider.chat_completion_result.return_value = ChatCompletionResult('{"query":"rental","tools":[]}')
    assistant = AssistantService(provider=provider, runtime_config=RUNTIME)
    asyncio.run(assistant.plan(PlanRequest(history=[{"role": "user", "content": question}], state=state)))
    provider.chat_completion_result.assert_awaited_once()


def test_context_removes_unrelated_sources_duplicates_and_transport_metadata_but_keeps_exceptions():
    cancellation = {**SOURCE, "title": "Hủy xe", "policyKey": "cancellation",
        "excerpt": "Hủy trước 24 giờ được hoàn cọc. Ngoại lệ: xe khuyến mãi không hoàn cọc."}
    exception = {**cancellation, "id": 3, "excerpt": "Xe khuyến mãi không được hoàn cọc khi hủy."}
    request = CompletionRequest(history=[{"role": "assistant", "content": "old discussion", "messageId": "old"},
        {"role": "user", "content": "Chính sách hủy xe thế nào?", "messageId": "current"}],
        sources=[cancellation, cancellation, {**SOURCE, "id": 2}, exception], toolResults=[])
    context = AssistantService._completion_context(request)
    assert [s["id"] for s in context["sources"]] == [1, 3]
    assert context["sources"][0]["excerpt"] == cancellation["excerpt"]
    assert context["sources"][0]["effectiveFromUtc"] == SOURCE["effectiveFromUtc"]
    assert context["sources"][0]["policyScope"] == "rental"
    assert len(context["history"]) == 1
    assert "messageId" not in context["history"][0]
    assert not {"slug", "retrievedAt", "chunkId", "contentHash"} & context["sources"][0].keys()
    assert context["sources"][0]["title"] == "Hủy xe"
    assert len(POLICY_COMPLETION_PROMPT.encode()) < 2300


def test_same_page_qualifiers_and_unclassified_sources_are_not_filtered():
    request = CompletionRequest(history=[{"role": "user", "content": "Chính sách hủy xe thế nào?"}],
        sources=[{**SOURCE, "title": "Hủy xe", "policyKey": "cancel", "excerpt": "Quy định hủy xe."},
                 {**SOURCE, "title": "Giấy tờ", "policyKey": "cancel", "excerpt": "Ngoại lệ dành cho khách nước ngoài."},
                 {**SOURCE, "id": 2, "title": "Lưu ý", "policyKey": None, "excerpt": "Chỉ áp dụng khi được nhân viên xác nhận."}], toolResults=[])
    assert len(AssistantService._completion_context(request)["sources"]) == 3


def test_context_never_keeps_a_rule_while_silently_dropping_another_chunk_of_that_policy():
    request = CompletionRequest(history=[{"role": "user", "content": "Chính sách hủy xe thế nào?"}],
        sources=[{**SOURCE, "title": "Hủy xe", "policyKey": "cancel", "excerpt": str(i) + "x" * 3999} for i in range(3)], toolResults=[])
    with pytest.raises(AssistantError, match="AI_INPUT_TOO_LARGE"):
        AssistantService._completion_context(request)


def test_verification_receipt_is_order_independent_and_bound_to_text_and_source_snapshot():
    # Golden vector shared with AssistantTokenEfficiencyTests in the C# adapter.
    assert verification_digest("Cần giấy phép lái xe.", [Source.model_validate(SOURCE)]) == "24e31561ecb5fafbbf2a32b9868bef9762e3b4a0805a9e9c55a174451f4424cb"
    sources = [Source.model_validate(SOURCE), Source.model_validate({**SOURCE, "id": 2, "excerpt": "Điều kiện khác."})]
    digest = verification_digest("Cần giấy phép lái xe.", sources)
    assert digest == verification_digest("Cần giấy phép lái xe.", list(reversed(sources)))
    assert digest != verification_digest("Không cần giấy phép lái xe.", sources)
    for patch in ({"version": 3}, {"excerpt": "new exception"}, {"content_hash": "snapshot-2"}, {"policy_scope": "foreign"}):
        assert digest != verification_digest("Cần giấy phép lái xe.", [sources[0].model_copy(update=patch), sources[1]])


@pytest.mark.parametrize("supported", [True, False])
def test_internal_http_receipt_and_usage_only_describe_actual_verified_answer(monkeypatch, caplog, supported):
    bodies = []
    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "You verify" in body["messages"][0]["content"]:
            payload = {"supported": supported, "reasonCode": "SUPPORTED" if supported else "UNSUPPORTED"}
        else:
            payload = {"content": "Cần giấy phép lái xe hợp lệ.", "sources": [{"id": 1, "version": 2}], "suggestHandoff": False}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125}})
    @asynccontextmanager
    async def client(**kwargs):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            yield transport
    monkeypatch.setattr("app.services.ai_provider_service.ai_http_client", client)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[service] = lambda: AssistantService(runtime_config=RUNTIME)
    request = {"history": [{"role": "user", "content": "What documents do I need?"}], "sources": [SOURCE], "toolResults": []}
    with caplog.at_level("INFO"), TestClient(app) as browser:
        result = browser.post("/assistant/complete", json=request, headers={"X-Assistant-Request-Id": "turn-123"})
    assert result.status_code == 200
    assert len(bodies) == (2 if supported else 4)
    assert result.headers["X-Assistant-Tokens"] == str(125 * len(bodies))
    assert result.headers["X-Assistant-Usage-Complete"] == "true"
    assert result.headers["X-Assistant-Request-Id"] == "turn-123"
    if supported:
        assert result.headers["X-Assistant-Verified-Digest"] == verification_digest(result.json()["content"], [Source.model_validate(SOURCE)])
    else:
        assert "X-Assistant-Verified-Digest" not in result.headers
    assert "verificationDigest" not in result.json()
    calls = [json.loads(record.message.split(" ", 1)[1]) for record in caplog.records if record.message.startswith("ai_model_call ")]
    assert {call["stage"] for call in calls} == {"complete", "verify"}
    assert all(call["turn_id"] == "turn-123" and call["input_tokens"] == 100 for call in calls)
    assert "test-only" not in caplog.text and SOURCE["excerpt"] not in caplog.text


def test_verifier_keeps_all_chunks_of_a_cited_page():
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [
        ChatCompletionResult('{"content":"Cần giấy phép lái xe.","sources":[{"id":1,"version":2}],"suggestHandoff":false}'),
        ChatCompletionResult('{"supported":true,"reasonCode":"SUPPORTED"}')]
    request = CompletionRequest(history=[{"role": "user", "content": "What documents do I need?"}],
        sources=[SOURCE, {**SOURCE, "excerpt": "Ngoại lệ: giấy tờ nước ngoài cần nhân viên kiểm tra."}], toolResults=[])
    asyncio.run(AssistantService(provider=provider, runtime_config=RUNTIME).complete(request))
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert len(context["sources"]) == 2


@pytest.mark.parametrize("payload", [{}, {"usage": "invalid"}, {"usage": {"total_tokens": True}}])
def test_missing_or_malformed_usage_stays_unmeasured(payload):
    with usage_scope() as usage, trace_scope(turn_id="test", stage="verify"):
        record_response(httpx.Response(200, json=payload), "cerebras", "gpt-oss-120b", 1)
    assert usage.complete is False and usage.tokens == 0 and usage.attempts == 1


def test_comparison_reuses_identical_cases_and_admin_credentials_without_changing_saved_routing(monkeypatch, tmp_path):
    original = {"configs": [{**RUNTIME, "taskConfigId": 11, "priority": 1}], **RUNTIME}
    runtime = AsyncMock()
    runtime.get.return_value = original
    monkeypatch.setattr("scripts.evaluate_assistant_bilingual.AiRuntimeConfigService", lambda **kwargs: runtime)
    seen = []
    async def evaluate(assistant, cases, **kwargs):
        seen.append((assistant.runtime_config["model"], [request.model_dump() for _, _, request, _ in cases]))
        assert kwargs["include_plan"] is True
        return [{"checks": {"supported": True}}], {}
    monkeypatch.setattr("scripts.evaluate_assistant_bilingual.evaluate_outputs", evaluate)
    report = tmp_path / "comparison.json"
    result = asyncio.run(evaluate_main(live_output=True, compare_cerebras=True, limit=2, report=str(report)))
    assert result == 0
    assert [model for model, _ in seen] == ["qwen-3.8-27b", "gpt-oss-120b"]
    assert seen[0][1] == seen[1][1]
    assert original["configs"][0]["model"] == "gpt-oss-120b" and "stepModel" not in original["configs"][0]
    assert "test-only" not in report.read_text(encoding="utf-8")
