"""Read-only RAG diagnostics. No customer records or credentials are printed."""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asyncpg
import httpx
from app.core.config import get_settings
from app.services.vehicle_ai_utils import get_db_dsn
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.assistant_service import AssistantService
from app.schemas.assistant import PlanRequest
from app.schemas.assistant import CompletionRequest


async def main():
    dsn, error = get_db_dsn()
    if error:
        print("FAIL: database configuration missing")
        return 1
    connection = await asyncpg.connect(dsn)
    try:
        print("Database tables:", [r["tablename"] for r in await connection.fetch("SELECT tablename FROM pg_tables WHERE schemaname='public' AND tablename ILIKE '%cms%'")])
        print("Published vehicles:", await connection.fetchval('SELECT count(*) FROM "Vehicles" WHERE status=$1', "Approved"))
        print("Active policies:", await connection.fetchval('SELECT count(*) FROM "CmsPages" WHERE is_active'))
        print("Policy index exists:", bool(await connection.fetchval("SELECT to_regclass('assistant_policy_chunks')")))
    finally:
        await connection.close()
    config = await AiRuntimeConfigService().get("embedding", use_cache=False)
    print("Embedding:", json.dumps({"provider": (config or {}).get("provider"), "model": (config or {}).get("model"), "hasKey": bool((config or {}).get("apiKey"))}))
    try:
        embedded = await VehicleEmbeddingService().embed("Xe gia dinh 7 cho")
        print("Embedding call:", embedded.model, embedded.dimension)
    except Exception as exc:
        print("Embedding unavailable:", type(exc).__name__)
    plan = await AssistantService().plan(PlanRequest(history=[{"role": "user", "content": "Tim xe cho toi"}]))
    assert any(t.name == "vehicles.search" for t in plan.tools)
    print("PASS: live planner requests vehicle lookup")
    async with httpx.AsyncClient(base_url=get_settings().ai_runtime_config_base_url, timeout=60) as client:
        response = await client.post('/api/public/vehicles/ai-filter-search', json={"query": "Tim xe cho thue", "page": 1, "pageSize": 5})
        response.raise_for_status()
        search = response.json()["data"]
        items = search["result"]["items"]
        assert items, "No public vehicles returned"
        print("PASS: public search returned", len(items), "vehicles; semantic match:", search["aiMatched"])
        cards = [{key: item[key] for key in ("id", "brandName", "modelName", "pricePerDay") } for item in items]
        result = await AssistantService().complete(CompletionRequest(history=[{"role": "user", "content": "Tim xe cho thue"}],
            sources=[], toolResults=[{"name": "vehicles.search", "data": {"items": cards, "lookupStatus": "success", "availabilityChecked": False}}]))
        assert result.content.strip()
        print("PASS: real provider answered using public vehicle results")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except Exception as exc:
        print("FAIL:", type(exc).__name__)
        raise SystemExit(1)
