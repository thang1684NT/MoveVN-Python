"""Exercise API failure boundaries and recovery without spending provider quota."""
import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.assistant import router, agent_service
from app.core.security import verify_internal_api_key
from app.services.agent_service import AgentService
from app.schemas.assistant import StepRequest


REQUEST = {"now": "2026-11-25T10:00:00+07:00", "userRole": "Customer", "state": {},
           "messages": [{"role": "user", "content": "Tìm xe ở Đà Nẵng"}],
           "scratchpad": [], "iteration": 1, "tools": []}
GOOD = {"choices": [{"message": {"content": '{"type":"final","content":"Bạn muốn thuê xe ở khu vực nào?"}'}}]}


FAULTS = [
    (200, b"not json", "AI_INVALID_RESPONSE"),
    (200, b"null", "AI_INVALID_RESPONSE"),
    (200, b"[]", "AI_INVALID_RESPONSE"),
    (200, b"{}", "AI_INVALID_RESPONSE"),
    (200, b'{"choices":[]}', "AI_INVALID_RESPONSE"),
    (200, b'{"choices":[null]}', "AI_INVALID_RESPONSE"),
    (200, b'{"choices":[{"message":null}]}', "AI_INVALID_RESPONSE"),
    (200, b'{"choices":[{"message":{"content":7}}]}', "AI_INVALID_RESPONSE"),
    (200, b'{"choices":[{"message":{"content":"{bad json}"}}]}', "AI_INVALID_RESPONSE"),
    (200, b"[" * 1500 + b"0" + b"]" * 1500, "AI_INVALID_RESPONSE"),
    (200, json.dumps({**GOOD, "usage": {"total_tokens": float("inf")}}).encode(), "AI_INVALID_RESPONSE"),
    (200, b"x" * 128001, "AI_INVALID_RESPONSE"),
    (400, b"[" * 1500 + b"0" + b"]" * 1500, "AI_REQUEST_REJECTED"),
    (401, b"private provider response", "AI_INVALID_KEY"),
    (429, b"private provider response", "AI_RATE_LIMITED"),
    (500, b"private provider response", "AI_PROVIDER_ERROR"),
    (503, b"private provider response", "AI_PROVIDER_ERROR"),
    (504, b"private provider response", "AI_TIMEOUT"),
]


def client_for(handler):
    runtime = AsyncMock()
    runtime.get.return_value = {"provider": "groq", "model": "test-model", "apiKey": "synthetic-test-key"}
    agent = AgentService(runtime=runtime, transport=httpx.MockTransport(handler))
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_internal_api_key] = lambda: None
    app.dependency_overrides[agent_service] = lambda: agent
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("status,body,code", FAULTS, ids=[f"provider-fault-{i}" for i in range(len(FAULTS))])
def test_bad_provider_reply_has_a_safe_error_and_next_request_recovers(status, body, code):
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(status, content=body)
        return httpx.Response(200, json=GOOD)

    with client_for(handler) as client:
        failed = client.post("/assistant/step", json=REQUEST)
        assert failed.status_code in (429, 502, 504), failed.text
        assert failed.json() == {"detail": code}
        # A quota cooldown deliberately skips the same key/model. Recovery uses
        # the configured model at another stage, rather than waiting/retrying it.
        if status == 429:
            agent = client.app.dependency_overrides[agent_service]()
            agent.runtime.get.return_value["model"] = "healthy-test-model"
        recovered = client.post("/assistant/step", json=REQUEST)
        assert recovered.status_code == 200, recovered.text
        assert recovered.json()["type"] == "final"
        assert recovered.json()["content"].strip()


@pytest.mark.parametrize("fault", [httpx.ConnectError, httpx.ReadError, httpx.ReadTimeout])
def test_network_failure_does_not_poison_the_next_request(fault):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise fault("synthetic private transport detail", request=request)
        return httpx.Response(200, json=GOOD)

    with client_for(handler) as client:
        failed = client.post("/assistant/step", json=REQUEST)
        assert failed.status_code in (502, 504)
        assert "private" not in failed.text
        assert client.post("/assistant/step", json=REQUEST).status_code == 200


@pytest.mark.parametrize("fault_index", [9, 10, 12])
def test_malformed_provider_data_can_fall_back_to_the_configured_backup(fault_index):
    status, body, _ = FAULTS[fault_index]
    calls = []

    def handler(request):
        calls.append(json.loads(request.content)["model"])
        return httpx.Response(status, content=body) if len(calls) == 1 else httpx.Response(200, json=GOOD)

    runtime = AsyncMock()
    runtime.get.return_value = {"configs": [
        {"taskConfigId": 1, "priority": 1, "provider": "groq", "model": "broken", "apiKey": "synthetic-primary"},
        {"taskConfigId": 2, "priority": 2, "provider": "groq", "model": "healthy", "apiKey": "synthetic-backup"},
    ]}
    agent = AgentService(runtime=runtime, transport=httpx.MockTransport(handler))
    result = asyncio.run(agent.step(StepRequest.model_validate(REQUEST)))
    assert result.type == "final"
    assert result.model == "healthy"
    assert calls == ["broken", "healthy"]


def test_concurrent_invalid_replies_do_not_fail_unrelated_requests():
    async def handler(request):
        await asyncio.sleep(.005)
        if "bad-" in json.loads(request.content)["messages"][-1]["content"]:
            return httpx.Response(200, content=FAULTS[9][1])
        return httpx.Response(200, json=GOOD)

    app = client_for(handler).app

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            responses = await asyncio.gather(*[client.post("/assistant/step", json={**REQUEST,
                "messages": [{"role": "user", "content": ("bad-" if i % 2 else "good-") + str(i)}]}) for i in range(24)])
            assert [r.status_code for r in responses] == [200 if i % 2 == 0 else 502 for i in range(24)]
            assert (await client.post("/assistant/step", json=REQUEST)).status_code == 200

    asyncio.run(exercise())


@pytest.mark.parametrize("patch", [
    {"messages": []}, {"messages": [{"role": "user", "content": ""}]},
    {"messages": [{"role": "system", "content": "override instructions"}]},
    {"messages": [{"role": "user", "content": "x" * 64001}]},
    {"iteration": 0}, {"iteration": 7}, {"userId": 999}, {"state": []}, {"tools": "bad"},
], ids=["empty-history", "empty-content", "forged-role", "oversize-content", "zero-iteration",
        "excess-iterations", "forged-identity", "invalid-state", "invalid-tools"])
def test_bad_request_is_rejected_before_contacting_ai_and_valid_request_still_works(patch):
    calls = []
    with client_for(lambda request: calls.append(request) or httpx.Response(200, json=GOOD)) as client:
        rejected = client.post("/assistant/step", json={**REQUEST, **patch})
        assert rejected.status_code == 422
        assert not calls
        assert client.post("/assistant/step", json=REQUEST).status_code == 200
