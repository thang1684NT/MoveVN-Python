import json
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import quote_plus

import httpx
import pytest

from app.core.config import get_settings
from app.schemas.ai import ModelTestRequest
from app.services.ai_model_test_service import AiModelTestService
from app.services.ai_provider_service import AiProviderService
from app.services.ai_task_executor import AssistantError
from app.services.assistant_usage import trace_scope
from app.services.vehicle_embedding_service import VehicleEmbeddingService


KEY = "AIza" + "synthetic_primary_credential_123456789"
MODEL = "gemini-embedding-2"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
LOCATION_MESSAGE = "User location is not supported for the API use."


@pytest.fixture
def gemini_http(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_embedding_dimension", 2)
    monkeypatch.setattr(settings, "ai_embedding_cache_max_entries", 0)
    monkeypatch.setattr(settings, "ai_gemini_api_key", None)
    calls = []

    def install(*responses):
        def handler(request):
            calls.append(request)
            result = responses[len(calls) - 1]
            if isinstance(result, Exception):
                raise result
            return result

        @asynccontextmanager
        async def connection(**options):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                yield client

        monkeypatch.setattr("app.services.ai_provider_service.ai_http_client", connection)
        return calls

    return install


def request(**changes):
    return ModelTestRequest(**{
        "purpose": "embedding", "provider": "gemini", "model": MODEL,
        "prompt": "ping", "api_key": KEY, "base_url": BASE_URL, **changes,
    })


def runtime(*keys):
    return {"taskConfigId": 1, "priority": 1, "provider": "gemini", "model": MODEL,
            "baseUrl": BASE_URL, "apiKey": keys[0], "providerKeyId": 9,
            "apiKeys": [{"id": 9 + i, "apiKey": key} for i, key in enumerate(keys)]}


def failures(caplog):
    return [json.loads(record.message.split(" ", 1)[1]) for record in caplog.records
            if record.message.startswith("gemini_embedding_failed ")]


@pytest.mark.anyio
@pytest.mark.parametrize("with_runtime", [False, True])
async def test_model_test_exposes_location_error_without_retrying_or_leaking_key(gemini_http, caplog, with_runtime):
    calls = gemini_http(httpx.Response(400, json={"error": {
        "code": 400, "status": "FAILED_PRECONDITION", "message": LOCATION_MESSAGE,
    }}))
    caplog.set_level(logging.WARNING)
    result = await AiModelTestService().test(request(runtime_config=runtime(KEY) if with_runtime else None))
    assert not result.ok
    assert result.message == f"AI_REQUEST_REJECTED: Gemini HTTP 400 (FAILED_PRECONDITION): {LOCATION_MESSAGE}"
    assert len(calls) == 1
    diagnostic, = failures(caplog)
    assert diagnostic["http_status"] == 400
    assert diagnostic["google_status"] == "FAILED_PRECONDITION"
    assert diagnostic["google_message"] == LOCATION_MESSAGE
    assert diagnostic["model"] == MODEL and diagnostic["dimension"] == 2
    assert KEY not in caplog.text and KEY not in result.model_dump_json()


@pytest.mark.anyio
async def test_indexing_and_search_get_same_diagnostic_with_turn_and_config_ids(gemini_http, caplog):
    calls = gemini_http(httpx.Response(400, json={"error": {
        "status": "INVALID_ARGUMENT", "message": "outputDimensionality is invalid.",
    }}))
    service = VehicleEmbeddingService(SimpleNamespace(get=AsyncMock(return_value=runtime(KEY))))
    caplog.set_level(logging.WARNING)
    with trace_scope(turn_id="synthetic-turn", stage="policy_index"):
        with pytest.raises(RuntimeError, match="AI_EMBEDDING_UNAVAILABLE") as raised:
            await service.embed("private policy text")
    assert isinstance(raised.value.__cause__, AssistantError)
    assert raised.value.__cause__.provider_diagnostic["google_status"] == "INVALID_ARGUMENT"
    diagnostic, = failures(caplog)
    assert diagnostic["turn_id"] == "synthetic-turn"
    assert diagnostic["stage"] == "policy_index"
    assert diagnostic["task_config_id"] == 1 and diagnostic["api_key_id"] == 9
    assert len(calls) == 1
    assert "private policy text" not in caplog.text and KEY not in caplog.text


@pytest.mark.anyio
async def test_reflected_credentials_input_and_unexpected_metadata_never_reach_log_or_result(gemini_http, caplog):
    private_text = "private customer policy question"
    other_key = "AIza" + "synthetic_other_credential_123456789"
    gemini_http(httpx.Response(400, json={"error": {
        "status": "INVALID_ARGUMENT",
        "message": f'{KEY}; key={other_key}; Bearer unrelated-secret; input={private_text}',
        "details": [{"reason": "API_KEY_IP_ADDRESS_BLOCKED", "metadata": {"apiKey": KEY, "text": private_text}}],
    }}))
    caplog.set_level(logging.WARNING)
    result = await AiModelTestService().test(request(prompt=private_text))
    assert not result.ok and "[REDACTED]" in result.message
    diagnostic, = failures(caplog)
    assert diagnostic["google_reasons"] == ["API_KEY_IP_ADDRESS_BLOCKED"]
    output = caplog.text + result.model_dump_json()
    for secret in [KEY, other_key, "unrelated-secret", private_text]:
        assert secret not in output
    assert "metadata" not in diagnostic


@pytest.mark.anyio
@pytest.mark.parametrize("private_text", ["12345", "Địa chỉ khách: số 123 đường Nguyễn Văn A"])
async def test_encoded_credentials_and_escaped_input_are_redacted(gemini_http, caplog, private_text):
    key = "synthetic+credential/with spaces"
    encoded_key = quote_plus(key)
    escaped_text = json.dumps(private_text, ensure_ascii=True)[1:-1]
    gemini_http(httpx.Response(400, json={"error": {
        "message": f"Credential {encoded_key}; request text {escaped_text}",
    }}))
    caplog.set_level(logging.WARNING)
    result = await AiModelTestService().test(request(api_key=key, prompt=private_text))
    for private_value in [key, encoded_key, private_text, escaped_text]:
        assert private_value not in caplog.text + result.model_dump_json()


@pytest.mark.anyio
@pytest.mark.parametrize("payload", [[], None, {"error": []}, {"error": {"status": [], "message": {}, "details": None}}])
async def test_malformed_error_shapes_still_return_a_safe_failure(gemini_http, payload):
    gemini_http(httpx.Response(400, content=json.dumps(payload).encode(), headers={"content-type": "application/json"}))
    result = await AiModelTestService().test(request())
    assert not result.ok
    assert result.message == "AI_REQUEST_REJECTED: Gemini HTTP 400: Gemini returned an error without a message."


@pytest.mark.anyio
@pytest.mark.parametrize("body,explanation", [
    (b"<html>private-proxy-response</html>", "non-JSON"),
    (b"private-proxy-response" * 1000, "too large"),
])
async def test_raw_error_bodies_are_not_copied_to_admin_or_logs(gemini_http, caplog, body, explanation):
    gemini_http(httpx.Response(502, content=body))
    caplog.set_level(logging.WARNING)
    result = await AiModelTestService().test(request())
    assert not result.ok and explanation in result.message
    assert "private-proxy-response" not in caplog.text + result.message


@pytest.mark.anyio
async def test_long_provider_message_is_bounded_and_removes_credentials_before_truncation(gemini_http, caplog):
    gemini_http(httpx.Response(400, json={"error": {"message": "x" * 590 + KEY + "x" * 1000}}))
    caplog.set_level(logging.WARNING)
    result = await AiModelTestService().test(request())
    diagnostic, = failures(caplog)
    assert len(diagnostic["google_message"]) <= 603
    assert KEY not in caplog.text + result.message


@pytest.mark.anyio
@pytest.mark.parametrize("error,code", [
    (httpx.ReadTimeout("sensitive transport URL and credentials"), "AI_TIMEOUT"),
    (httpx.ConnectError("sensitive transport URL and credentials"), "AI_PROVIDER_ERROR"),
])
async def test_transport_failures_do_not_expose_exception_text(gemini_http, caplog, error, code):
    gemini_http(error)
    caplog.set_level(logging.WARNING)
    result = await AiModelTestService().test(request())
    assert not result.ok and result.message.startswith(code)
    diagnostic, = failures(caplog)
    assert diagnostic["http_status"] is None
    assert "sensitive transport" not in result.message + caplog.text


@pytest.mark.anyio
async def test_missing_key_is_distinguished_from_a_provider_rejection(gemini_http):
    calls = gemini_http()
    result = await AiModelTestService().test(request(api_key=None))
    assert not result.ok and result.message == "AI_UNAVAILABLE"
    assert calls == []


@pytest.mark.anyio
async def test_success_keeps_the_existing_embedding_request_and_response(gemini_http, caplog):
    calls = gemini_http(httpx.Response(200, json={"embedding": {"values": [1, 0]}}))
    result = await AiModelTestService().test(request())
    assert result.ok and result.message == "Gemini embedding responded."
    assert len(calls) == 1 and calls[0].headers["x-goog-api-key"] == KEY
    assert json.loads(calls[0].content) == {
        "model": f"models/{MODEL}", "content": {"parts": [{"text": "ping"}]}, "outputDimensionality": 2,
    }
    assert failures(caplog) == []


@pytest.mark.anyio
async def test_an_invalid_key_still_falls_back_to_the_next_key(gemini_http, caplog):
    backup = "synthetic-backup-key"
    calls = gemini_http(
        httpx.Response(400, json={"error": {"message": "API key expired.",
            "details": [{"reason": "API_KEY_EXPIRED"}]}}),
        httpx.Response(200, json={"embedding": {"values": [1, 0]}}),
    )
    caplog.set_level(logging.WARNING)
    result = await AiModelTestService().test(request(runtime_config=runtime(KEY, backup)))
    assert result.ok
    assert [call.headers["x-goog-api-key"] for call in calls] == [KEY, backup]
    diagnostic, = failures(caplog)
    assert diagnostic["error_type"] == "AI_INVALID_KEY"
    assert diagnostic["google_reasons"] == ["API_KEY_EXPIRED"]
    assert KEY not in caplog.text and backup not in caplog.text
