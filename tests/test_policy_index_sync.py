import asyncio
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services import policy_index_service as policy_module
from app.services import vehicle_embedding_service as vehicle_module


@pytest.mark.parametrize("unchanged", [True, False])
def test_policy_sync_only_embeds_changed_content(monkeypatch, unchanged):
    content = "First requirement.\n\nSecond requirement."
    digest = hashlib.sha256(content.encode()).hexdigest()
    connection = AsyncMock()
    connection.fetch.return_value = [{"id": 7, "version": 2, "content": content}]
    connection.fetchval.return_value = digest if unchanged else None
    connection.transaction = MagicMock(return_value=AsyncMock())
    monkeypatch.setattr(policy_module, "get_db_dsn", lambda: ("test", None))
    monkeypatch.setattr(policy_module.asyncpg, "connect", AsyncMock(return_value=connection))
    embedding = AsyncMock()
    embedding.get_embedding_identity.return_value = ("gemini-test", 3)
    embedding.embed.return_value = SimpleNamespace(model="gemini-test", dimension=3, embedding=[1, 0, 0])

    result = asyncio.run(policy_module.PolicyIndexService(embedding).sync())

    assert result == {"nextId": 7}
    assert connection.fetchval.call_args.args[1:] == (7, 2, "gemini-test", 3)
    if unchanged:
        embedding.embed.assert_not_awaited()
        connection.executemany.assert_not_awaited()
    else:
        assert [call.args[0] for call in embedding.embed.await_args_list] == list(policy_module.chunks(content))
        assert len(connection.executemany.call_args.args[1]) == 2
    connection.close.assert_awaited_once()


@pytest.mark.parametrize("unchanged", [True, False])
def test_manual_policy_sync_indexes_only_requested_published_page(monkeypatch, unchanged):
    content = "Rental requirements.\n\nA second section."
    digest = hashlib.sha256(content.encode()).hexdigest()
    connection = AsyncMock()
    connection.fetch.return_value = [{"id": 42, "version": 3, "content": content}]
    connection.fetchval.return_value = digest if unchanged else None
    connection.transaction = MagicMock(return_value=AsyncMock())
    acquire = AsyncMock(return_value=(None, connection))
    release = AsyncMock()
    monkeypatch.setattr(policy_module.PolicyIndexService, "_acquire_connection", acquire)
    monkeypatch.setattr(policy_module.PolicyIndexService, "_release", release)
    embedding = AsyncMock()
    embedding.get_embedding_identity.return_value = ("gemini-test", 3)
    embedding.embed.return_value = SimpleNamespace(model="gemini-test", dimension=3, embedding=[1, 0, 0])

    result = asyncio.run(policy_module.PolicyIndexService(embedding).sync_page(42))

    assert result == {"pageId": 42, "indexed": True, "updated": not unchanged}
    assert connection.fetch.call_args.args[1:] == (42, "PUBLISHED")
    if unchanged:
        embedding.embed.assert_not_awaited()
        connection.executemany.assert_not_awaited()
    else:
        assert [call.args[0] for call in embedding.embed.await_args_list] == list(policy_module.chunks(content))
        assert len(connection.executemany.call_args.args[1]) == 2
    release.assert_awaited_once_with(None, connection)


def test_manual_policy_sync_skips_and_cleans_unpublished_page(monkeypatch):
    connection = AsyncMock()
    connection.fetch.return_value = []
    acquire = AsyncMock(return_value=(None, connection))
    monkeypatch.setattr(policy_module.PolicyIndexService, "_acquire_connection", acquire)
    release = AsyncMock()
    monkeypatch.setattr(policy_module.PolicyIndexService, "_release", release)
    embedding = AsyncMock()

    result = asyncio.run(policy_module.PolicyIndexService(embedding).sync_page(42))

    assert result == {"pageId": 42, "indexed": False, "updated": False}
    connection.execute.assert_awaited_once_with(
        "DELETE FROM assistant_policy_chunks WHERE page_id=$1", 42)
    embedding.get_embedding_identity.assert_not_awaited()
    release.assert_awaited_once_with(None, connection)


@pytest.mark.parametrize("runtime,expected", [
    (None, "env-model"),
    ({"provider": "Gemini", "model": "runtime-model"}, "runtime-model"),
    ({"provider": "local", "model": "ignored"}, "local-hash-embedding-v1"),
])
def test_embedding_identity_needs_no_provider_request(monkeypatch, runtime, expected):
    monkeypatch.setattr(vehicle_module, "get_settings", lambda: SimpleNamespace(
        ai_embedding_provider="gemini", ai_embedding_model="env-model", ai_embedding_dimension=3,
    ))
    config = AsyncMock()
    config.get.return_value = runtime
    provider = AsyncMock()
    service = vehicle_module.VehicleEmbeddingService(config, provider)

    assert asyncio.run(service.get_embedding_identity()) == (expected, 3)
    provider.embed_with_gemini.assert_not_awaited()
