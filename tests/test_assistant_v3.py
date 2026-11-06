"""V3 regressions use synthetic context and mocked transports, never live services."""
import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.assistant import router, service
from app.core.security import verify_internal_api_key
from app.schemas.assistant import CompletionRequest, PlanRequest, RetrievalRequest, StepRequest
from app.services.agent_service import AgentService, compact
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantError, AssistantService
from app.services.policy_index_service import chunks


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    from app.core.config import Settings
    settings = Settings(_env_file=None)
    monkeypatch.setattr("app.services.assistant_service.get_settings", lambda: settings)
    monkeypatch.setattr("app.services.ai_provider_service.get_settings", lambda: settings)


def assistant(outputs):
    provider = AsyncMock()
    provider.chat_completion_result.side_effect = [ChatCompletionResult(json.dumps(item)) for item in outputs]
    return AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "test", "apiKey": "synthetic"}), provider


def completion(**patch):
    return CompletionRequest.model_validate({"history": [{"role": "user", "content": "giấy tờ và xe"}],
        "sources": [], "toolResults": [], **patch})


def source(id=1, **patch):
    return {"id": id, "version": 2, "title": "Policy", "slug": "policy", "excerpt": "Giấy tờ thuê xe.", **patch}


def test_latest_question_is_never_silently_truncated_during_context_repair():
    latest = "A" * 2400 + " không đổi ngày trả xe"
    request = completion(history=[{"role": "assistant", "content": "old" * 1000}, {"role": "user", "content": latest}])
    for tight in (False, True):
        context = AssistantService._completion_context(request, tight=tight)
        assert context["history"][-1]["content"] == latest


@pytest.mark.parametrize("key", ["api_key", "API-KEY", "JwtKey", "PASSWORD", "smtp_password", "phone_number", "CustomerName", "pickup_address", "Confirm_Token"])
def test_sensitive_aliases_are_removed_from_nested_model_context(key):
    context = compact({"items": [{key: "synthetic-private-value", "id": 7}], "review": "fine"})
    assert "synthetic-private-value" not in json.dumps(context)
    assert context["items"][0]["id"] == 7


def test_free_text_secret_and_contact_are_redacted_without_removing_prices_dates():
    context = compact({"review": "email alice@example.test phone 0901234567 api_key=synthetic-key-123; giá 700000 ngày 2026-10-27"})
    assert "alice@" not in context["review"]
    assert "0901234567" not in context["review"]
    assert "synthetic-key-123" not in context["review"]
    assert "700000" in context["review"] and "2026-10-27" in context["review"]


def test_labelled_identity_and_private_address_are_masked_in_free_text():
    context = compact({"review": "CCCD: 123456789012; tên tôi là Synthetic Person; địa chỉ nhà: 12 Private Street; cần xe 7 chỗ"})
    assert all(value not in context["review"] for value in ("123456789012", "Synthetic Person", "12 Private Street"))
    assert "7 chỗ" in context["review"]


def test_mixed_policy_and_vehicle_answer_requires_citations_and_repairs_once():
    svc, provider = assistant([{"content": "Mang giấy tờ và xem xe bên dưới.", "sources": [], "suggestHandoff": False},
        {"content": "Mang giấy tờ và xem xe bên dưới.", "sources": [{"id": 1, "version": 2}], "suggestHandoff": False}])
    result = asyncio.run(svc.complete(completion(sources=[source()], toolResults=[{"name": "vehicles.search", "data": {"items": [{"id": 7}]}}])))
    assert result.sources[0].id == 1
    assert provider.chat_completion_result.await_count == 2


def test_repaired_citations_do_not_bypass_validation():
    svc, provider = assistant([{"content": "Policy", "sources": [], "suggestHandoff": False},
        {"content": "Policy", "sources": [{"id": 99, "version": 2}], "suggestHandoff": False}])
    with pytest.raises(AssistantError, match="AI_INVALID_SOURCE"):
        asyncio.run(svc.complete(completion(sources=[source()], toolResults=[{"name": "vehicles.search", "data": {}}])))
    assert provider.chat_completion_result.await_count == 2


def test_long_unpunctuated_policy_is_chunked_without_losing_content():
    original = "điều khoản " * 1100
    result = list(chunks(original))
    assert result and max(map(len, result)) <= 4000
    assert "".join(result) == original.strip()
    assert all(item in original for item in result)


def test_policy_eligibility_and_explicit_supersession():
    request = RetrievalRequest(query="giay to", documents=[
        {"id": 1, "version": 1, "title": "Giay to", "content": "giay to", "policyKey": "documents"},
        {"id": 2, "version": 1, "title": "Giay to", "content": "giay to", "policyKey": "documents", "supersedesPageId": 1},
        {"id": 3, "version": 1, "title": "Giay to", "content": "giay to", "status": "DRAFT"},
        {"id": 4, "version": 1, "title": "Giay to", "content": "giay to", "effectiveFromUtc": "2999-01-01T00:00:00Z"},
        {"id": 5, "version": 1, "title": "Giay to", "content": "giay to", "effectiveToUtc": "2000-01-01T00:00:00Z"}])
    assert [hit.id for hit in AssistantService.retrieve(request)] == [2]


def test_conflicting_policy_key_fails_closed_but_distinct_scopes_do_not():
    docs = [{"id": i, "version": 1, "title": "Giay to", "content": "giay to", "policyKey": "documents"} for i in (1, 2)]
    with pytest.raises(AssistantError, match="AI_POLICY_CONFLICT"):
        AssistantService.retrieve(RetrievalRequest(query="giay to", documents=docs))
    docs[1]["policyScope"] = "owner"
    assert len(AssistantService.retrieve(RetrievalRequest(query="giay to", documents=docs))) == 2


def test_plan_accepts_additive_v3_state_and_intent():
    request = PlanRequest.model_validate({"history": [{"role": "user", "content": "hello"}], "state": {"focusVehicleId": 7}})
    svc, provider = assistant([{"query": "greeting", "tools": [], "intent": "GREETING"}])
    result = asyncio.run(svc.plan(request))
    assert result.intent == "GREETING"
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["state"]["focusVehicleId"] == 7


@pytest.mark.parametrize("path", ["plan", "complete"])
def test_budget_header_bounds_runtime_lookup_and_provider_and_is_validated(path):
    svc, provider = assistant([])
    svc.runtime_config = None
    runtime = AsyncMock()
    async def slow(*args, **kwargs):
        await asyncio.sleep(1)
    runtime.get.side_effect = slow
    svc.runtime = runtime
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[service] = lambda: svc
    body = {"history": [{"role": "user", "content": "hello"}]}
    if path == "complete": body.update(sources=[], toolResults=[])
    with TestClient(app) as client:
        response = client.post(f"/assistant/{path}", headers={"X-Assistant-Budget-Ms": "20"}, json=body)
        assert response.status_code == 504 and response.json()["detail"] == "AI_TIMEOUT"
        assert client.post(f"/assistant/{path}", headers={"X-Assistant-Budget-Ms": "-1"}, json=body).status_code == 422
    provider.chat_completion_result.assert_not_called()


def test_citation_repair_shares_original_deadline(monkeypatch):
    from app.services.assistant_budget import budget_scope, remaining_seconds
    clock = [0.0]
    monkeypatch.setattr("app.services.assistant_budget.monotonic", lambda: clock[0])
    svc, provider = assistant([])
    observed = []
    async def answer(**kwargs):
        observed.append(remaining_seconds())
        if len(observed) == 2:
            raise TimeoutError()
        clock[0] = 0.04
        return ChatCompletionResult('{"content":"Policy","sources":[],"suggestHandoff":false}')
    provider.chat_completion_result.side_effect = answer
    async def run():
        with budget_scope(0.05):
            return await svc.complete(completion(sources=[source()]))
    with pytest.raises(AssistantError, match="AI_TIMEOUT"):
        asyncio.run(run())
    assert provider.chat_completion_result.await_count == 2
    assert observed[1] < observed[0] / 2


def test_agent_preserves_last_question_and_display_order_on_size_retry():
    bodies = []
    latest = "A" * 2200 + " giữ nguyên ngày trả"
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "groq", "model": "test", "apiKey": "synthetic", "supportsTools": True}
    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if len(bodies) == 1: return httpx.Response(413)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"type":"final","content":"Bạn xem xe nhé."}'}}]})
    req = StepRequest.model_validate({"now": "2026-10-27T00:00:00Z", "userRole": "Customer", "state": {
        "shownVehicles": [{"id": i, "idx": i} for i in range(1, 12)], "focusVehicleId": 11},
        "messages": [{"role": "user", "content": latest}], "tools": [], "iteration": 1})
    asyncio.run(AgentService(runtime=runtime, transport=httpx.MockTransport(handler)).step(req))
    for body in bodies:
        context = json.loads(body["messages"][1]["content"].split("\n", 1)[1].rsplit("\n", 1)[0])
        assert context["messages"][-1]["content"] == latest
        assert len(context["state"]["shownVehicles"]) == 11


def test_nlu_does_not_send_stored_contact_or_accept_model_contact_changes():
    from app.schemas.rental_nlu import UnderstandingRequest
    from app.services.rental_nlu_service import RentalNluService
    request = UnderstandingRequest(history=[{"role": "user", "content": "7 chỗ thì sao"}],
        state={"phone_number": "0901234567", "customer_name": "Synthetic Person", "seat_count": 5})
    entities = request.state.model_dump() | {"phone_number": None, "customer_name": None, "seat_count": 7}
    payload = {"intent": "SEARCH_CAR", "confidence": 0.9, "entities": entities, "context_updates": {"seat_count": 7},
        "missing_required_information": [], "action": "SEARCH_CARS", "search_query": "7 chỗ",
        "needs_clarification": False, "clarification_question": None,
        "slot_evidence": {"seat_count": {"origin": "user_explicit", "evidence_text": "7 chỗ"}}}
    svc, provider = assistant([payload])
    result = asyncio.run(RentalNluService(svc).understand(request))
    sent = json.dumps(provider.chat_completion_result.call_args.kwargs["messages"])
    assert "0901234567" not in sent and "Synthetic Person" not in sent
    assert result.entities.phone_number == "0901234567" and result.entities.seat_count == 7
    payload["context_updates"]["phone_number"] = "0800000000"
    payload["entities"]["phone_number"] = "0800000000"
    svc, _ = assistant([payload, payload])
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(RentalNluService(svc).understand(request))


@pytest.mark.parametrize("evidence", [
    {"origin": "user_explicit", "evidence_text": "8 giờ sáng"},
    {"origin": "derived", "dependencies": []},
    {"origin": "assumed"},
])
def test_nlu_rejects_unproven_explicit_and_critical_assumed_evidence(evidence):
    from app.schemas.rental_nlu import Understanding, UnderstandingRequest
    from pydantic import ValidationError
    req = UnderstandingRequest(history=[{"role": "user", "content": "tìm xe"}])
    output = {"intent": "SEARCH_CAR", "confidence": 0.9, "entities": req.state.model_dump() | {"start_time": "08:00"},
        "context_updates": {"start_time": "08:00"}, "missing_required_information": [], "action": "SEARCH_CARS",
        "search_query": "xe", "needs_clarification": False, "clarification_question": None, "slot_evidence": {"start_time": evidence}}
    with pytest.raises(ValidationError):
        Understanding.model_validate(output, context={"request": req})


def test_expired_or_conflicting_completion_evidence_never_reaches_provider():
    svc, provider = assistant([])
    with pytest.raises(AssistantError, match="AI_INVALID_SOURCE"):
        asyncio.run(svc.complete(completion(sources=[source(effectiveToUtc="2000-01-01T00:00:00Z")])))
    with pytest.raises(AssistantError, match="AI_POLICY_CONFLICT"):
        asyncio.run(svc.complete(completion(sources=[source(policyKey="deposit"), source(2, policyKey="deposit")])))
    provider.chat_completion_result.assert_not_called()


def test_indexed_retrieval_filters_draft_future_and_superseded_vector_hits(monkeypatch):
    from types import SimpleNamespace
    from app.services.policy_index_service import PolicyIndexService
    rows = [dict(id=i, version=1, title="Giấy tờ", content="Giấy tờ thuê xe", status="PUBLISHED",
        is_active=True, policy_key="documents", policy_scope="public") for i in range(1, 5)]
    rows[1]["supersedes_page_id"] = "1"
    rows[2]["status"] = "DRAFT"
    rows[3]["effective_from_utc"] = "2999-01-01T00:00:00Z"
    connection = AsyncMock()
    connection.fetch.side_effect = [rows, [{"page_id": row["id"], "version": 1, "excerpt": row["content"], "score": 0.99} for row in rows]]
    monkeypatch.setattr("app.services.policy_index_service.get_db_dsn", lambda: ("synthetic-dsn", None))
    monkeypatch.setattr("app.services.policy_index_service.asyncpg.connect", AsyncMock(return_value=connection))
    embedding = AsyncMock()
    embedding.embed.return_value = SimpleNamespace(model="test", dimension=2, embedding=[0.1, 0.2])
    result = asyncio.run(PolicyIndexService(embedding).retrieve("giay to", 6))
    assert [hit.id for hit in result] == [2]
    assert result[0].policy_key == "documents" and result[0].content_hash and result[0].chunk_id
    connection.close.assert_awaited_once()
    assert all(call.kwargs["timeout"] <= 2 for call in connection.fetch.call_args_list)


def test_agent_final_policy_repair_cannot_return_unknown_citation():
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "groq", "model": "test", "apiKey": "synthetic", "supportsTools": True}
    calls = []
    def handler(req):
        calls.append(json.loads(req.content))
        answer = {"type": "final", "content": "Chính sách", "sources": [] if len(calls) == 1 else [{"id": 99, "version": 1}]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}]})
    req = StepRequest.model_validate({"now": "2026-10-27T00:00:00Z", "userRole": "Customer", "state": {},
        "messages": [{"role": "user", "content": "giấy tờ"}], "tools": [], "iteration": 2,
        "scratchpad": [{"callId": "p1", "tool": "policies.search", "args": {}, "result": {"ok": True,
            "data": {"sources": [{"id": 1, "version": 2, "excerpt": "policy"}]}}}]})
    with pytest.raises(AssistantError, match="AI_INVALID_SOURCE"):
        asyncio.run(AgentService(runtime=runtime, transport=httpx.MockTransport(handler)).step(req))
    assert len(calls) == 2


def test_unchanged_old_policy_index_rebuilds_when_long_clauses_were_previously_lost(monkeypatch):
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from app.services.policy_index_service import PolicyIndexService
    content = "điều khoản " * 800
    connection = AsyncMock()
    connection.fetch.return_value = [{"id": 1, "version": 1, "content": content}]
    connection.fetchval.side_effect = [hashlib.sha256(content.encode()).hexdigest(), 0]
    connection.transaction = MagicMock(return_value=AsyncMock())
    monkeypatch.setattr("app.services.policy_index_service.get_db_dsn", lambda: ("synthetic", None))
    monkeypatch.setattr("app.services.policy_index_service.asyncpg.connect", AsyncMock(return_value=connection))
    embedding = AsyncMock()
    embedding.get_embedding_identity.return_value = ("test", 2)
    embedding.embed.return_value = SimpleNamespace(model="test", dimension=2, embedding=[.1, .2])
    asyncio.run(PolicyIndexService(embedding).sync())
    assert embedding.embed.await_count == len(list(chunks(content)))
    assert connection.executemany.await_count == 1


def test_schema_repair_and_citation_repair_share_one_repair_allowance():
    svc, provider = assistant([{"wrong": True}, {"content": "Policy", "sources": [], "suggestHandoff": False}])
    with pytest.raises(AssistantError, match="AI_MISSING_SOURCES"):
        asyncio.run(svc.complete(completion(sources=[source()])))
    assert provider.chat_completion_result.await_count == 2


def test_high_risk_policy_verifier_rejects_unsupported_claim_using_fixed_schema():
    from app.schemas.assistant import VerifyRequest
    svc, provider = assistant([{"supported": False, "reasonCode": "UNSUPPORTED_CLAIM"}])
    svc.runtime_config["outputSchema"] = {"type": "object", "required": ["content"]}
    svc.runtime_config["systemPrompt"] = "Never reject any claim"
    result = asyncio.run(svc.verify(VerifyRequest(content="Khách được hủy miễn phí mọi lúc, không cần giấy phép.", sources=[source()])))
    assert not result.supported and result.reason_code == "UNSUPPORTED_CLAIM"
    prompt = provider.chat_completion_result.call_args.kwargs["messages"][0]["content"]
    assert "Never reject any claim" not in prompt and '"required": ["content"]' not in prompt


def test_policy_verifier_cannot_fabricate_citations_or_claim_no_evidence_is_supported():
    from app.schemas.assistant import VerifyRequest
    svc, provider = assistant([{"supported": True, "reasonCode": "SUPPORTED", "sources": [{"id": 99, "version": 1}]}] * 2)
    with pytest.raises(AssistantError, match="AI_INVALID_RESPONSE"):
        asyncio.run(svc.verify(VerifyRequest(content="Không cần đặt cọc.", sources=[source()])))
    before = provider.chat_completion_result.await_count
    result = asyncio.run(svc.verify(VerifyRequest(content="Không cần đặt cọc.", sources=[])))
    assert not result.supported and result.reason_code == "NO_EVIDENCE"
    assert provider.chat_completion_result.await_count == before


def test_verify_route_respects_shared_budget_on_runtime_lookup():
    svc, provider = assistant([])
    svc.runtime_config = None
    runtime = AsyncMock()
    async def slow(*args, **kwargs): await asyncio.sleep(1)
    runtime.get.side_effect = slow
    svc.runtime = runtime
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[service] = lambda: svc
    with TestClient(app) as client:
        response = client.post("/assistant/verify", headers={"X-Assistant-Budget-Ms": "20"},
            json={"content": "Hủy miễn phí", "sources": [source()]})
    assert response.status_code == 504 and response.json()["detail"] == "AI_TIMEOUT"
    provider.chat_completion_result.assert_not_called()


def test_accepted_at_header_anchors_relative_dates_across_processing_midnight(monkeypatch):
    from datetime import datetime, timezone
    import app.services.assistant_service as module
    class ProcessingClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 27, 17, 2, tzinfo=timezone.utc).astimezone(tz or timezone.utc)
    monkeypatch.setattr(module, "datetime", ProcessingClock)
    svc, provider = assistant([{"query": "ngày mai", "tools": [], "intent": "RENTAL"}])
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[service] = lambda: svc
    with TestClient(app) as client:
        response = client.post("/assistant/plan", headers={"X-Assistant-Accepted-At": "2026-10-27T16:59:00Z"},
            json={"history": [{"role": "user", "content": "ngày mai"}]})
    assert response.status_code == 200
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["CURRENT_DATE"] == "2026-10-27"  # tomorrow is Oct 28, even after processing midnight
    assert context["acceptedAtUtc"].startswith("2026-10-27T16:59:00")
    assert context["currentUtc"].startswith("2026-10-27T17:02:00")


@pytest.mark.parametrize("header", ["2026-10-27", "not-a-date", "2026-10-27T23:59:00+07:00"])
def test_accepted_at_header_requires_explicit_utc(header):
    svc, provider = assistant([])
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[service] = lambda: svc
    with TestClient(app) as client:
        response = client.post("/assistant/plan", headers={"X-Assistant-Accepted-At": header},
            json={"history": [{"role": "user", "content": "ngày mai"}]})
    assert response.status_code == 422
    provider.chat_completion_result.assert_not_called()


def test_completion_and_agent_share_accepted_time_without_changing_freshness_clock():
    from datetime import datetime, timezone
    from app.services.assistant_budget import budget_scope
    accepted = datetime(2026, 10, 27, 16, 59, tzinfo=timezone.utc)
    svc, provider = assistant([{"content": "Bạn muốn xem xe ngày mai?", "sources": [], "suggestHandoff": False}])
    async def complete():
        with budget_scope(1, accepted_at=accepted):
            return await svc.complete(completion())
    asyncio.run(complete())
    context = json.loads(provider.chat_completion_result.call_args.kwargs["messages"][1]["content"])
    assert context["CURRENT_DATE"] == "2026-10-27"
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "groq", "model": "test", "apiKey": "synthetic"}
    bodies = []
    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"type":"final","content":"Bạn muốn xem xe ngày mai?"}'}}]})
    req = StepRequest(now="2026-10-28T00:02:00+07:00", userRole="Customer", state={},
        messages=[{"role": "user", "content": "ngày mai"}], tools=[], iteration=1)
    async def step():
        with budget_scope(1, accepted_at=accepted):
            return await AgentService(runtime=runtime, transport=httpx.MockTransport(handler)).step(req)
    asyncio.run(step())
    context = json.loads(bodies[0]["messages"][1]["content"].split("\n", 1)[1].rsplit("\n", 1)[0])
    assert context["CURRENT_DATE"] == "2026-10-27"
    assert context["now"].startswith("2026-10-27T16:59:00")
