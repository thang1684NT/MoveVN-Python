"""Read-only search smoke test using current source, Admin config and live vectors.

Does not start/stop servers or change Admin config. --baseline adds one LLM
rerank call for comparison. This measures search only, excluding chatbot planning.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.core.ai_resources import ai_resources
from app.schemas.ai import VehicleSearchRequest
from app.services.ai_search_service import AiSearchService
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.vehicle_query_parser_service import VehicleQueryParserService


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="Tìm xe ô tô")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    original = (settings.ai_vehicle_rerank_mode, settings.ai_vehicle_rerank_timeout_seconds,
                settings.ai_embedding_cache_max_entries)
    request = VehicleSearchRequest(query=args.query,
        parsed=VehicleQueryParserService().parse_rule_based(args.query), limit=5)
    runs = [("adaptive_cold", "adaptive", 3, 256), ("adaptive_warm", "adaptive", 3, 256)]
    if args.baseline:
        runs.insert(0, ("baseline", "llm", 30, 0))
    VehicleEmbeddingService._cache.clear()
    try:
        for label, mode, timeout, cache_size in runs:
            settings.ai_vehicle_rerank_mode = mode
            settings.ai_vehicle_rerank_timeout_seconds = timeout
            settings.ai_embedding_cache_max_entries = cache_size
            started = time.perf_counter()
            result = await AiSearchService().search_vehicles(request)
            print(json.dumps({"run": label, "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "vehicle_ids": [item.vehicle_id for item in result.items],
                "trace": result.provider_trace}, ensure_ascii=False))
    finally:
        (settings.ai_vehicle_rerank_mode, settings.ai_vehicle_rerank_timeout_seconds,
         settings.ai_embedding_cache_max_entries) = original
        VehicleEmbeddingService._cache.clear()


async def pooled_main():
    # Match the API lifecycle: cold/warm runs share transports, never search results.
    async with ai_resources():
        await main()


if __name__ == "__main__":
    asyncio.run(pooled_main())
