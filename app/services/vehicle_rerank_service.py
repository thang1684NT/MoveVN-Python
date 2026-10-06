from __future__ import annotations

import json
import re
from typing import Any

from app.core.config import get_settings
from app.schemas.ai import VehicleRerankRequest, VehicleSearchItem
from app.services.ai_provider_service import AiProviderService
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.vehicle_ai_utils import motorbike_type_label, normalize_features


class VehicleRerankService:
    def __init__(
        self,
        runtime_config_service: AiRuntimeConfigService | None = None,
        provider_service: AiProviderService | None = None,
    ) -> None:
        self._runtime_config_service = runtime_config_service or AiRuntimeConfigService()
        self._provider_service = provider_service or AiProviderService()

    async def rerank(self, request: VehicleRerankRequest) -> list[VehicleSearchItem]:
        settings = get_settings()
        runtime_config = await self._runtime_config_service.get("vehicle_reranker")
        provider = str(runtime_config.get("provider") if runtime_config else settings.ai_vehicle_reranker_provider)
        if provider.lower() != "rule_based":
            reranked = await self._rerank_with_llm(request, runtime_config)
            if reranked:
                return reranked

        hard_filters = request.parsed.filters
        scored: list[VehicleSearchItem] = []

        for candidate in request.candidates:
            vehicle = candidate.get("vehicle") or {}
            vector_score = float(candidate.get("vector_score") or 0)
            penalty = self.hard_filter_penalty(vehicle, hard_filters)
            soft_bonus = self.soft_match_bonus(request.parsed.semantic_query, vehicle)
            score = max(0.0, min(1.0, vector_score + soft_bonus - penalty))

            if penalty >= 1:
                continue

            scored.append(
                VehicleSearchItem(
                    vehicle_id=int(candidate["vehicle_id"]),
                    rank=0,
                    match_score=round(score, 4),
                    vector_score=round(vector_score, 4),
                    reason=self.build_reason(vehicle, hard_filters),
                    vehicle=vehicle,
                )
            )

        scored.sort(key=lambda item: item.match_score, reverse=True)
        for index, item in enumerate(scored[: request.limit], start=1):
            item.rank = index

        return scored[: request.limit]

    async def _rerank_with_llm(
        self,
        request: VehicleRerankRequest,
        runtime_config: dict[str, Any] | None = None,
    ) -> list[VehicleSearchItem] | None:
        settings = get_settings()
        compact_candidates = [
            {
                "vehicle_id": item.get("vehicle_id"),
                "vector_score": item.get("vector_score"),
                "vehicle": {
                    key: value
                    for key, value in (item.get("vehicle") or {}).items()
                    if key not in {"featured_image", "address", "deposit_percent"}
                },
            }
            for item in request.candidates[: request.limit]
        ]
        content = await self._provider_service.chat_completion(
            provider=str(runtime_config.get("provider") if runtime_config else settings.ai_vehicle_reranker_provider),
            model=str(runtime_config.get("model") if runtime_config else settings.ai_vehicle_reranker_model),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là vehicle_reranker. Chỉ trả JSON hợp lệ dạng "
                        '{"selected":[{"vehicle_id":1,"rank":1,"match_score":0.95,"reason":"..."}]}. '
                        "Không chọn xe vi phạm filter cứng."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "query": request.query,
                            "parsed": request.parsed.model_dump(),
                            "candidates": compact_candidates,
                            "limit": request.limit,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            temperature=float(
                runtime_config.get("temperature")
                if runtime_config and runtime_config.get("temperature") is not None
                else 0
            ),
            max_tokens=runtime_config.get("maxTokens") if runtime_config else None,
            top_p=runtime_config.get("topP") if runtime_config else None,
            top_k=runtime_config.get("topK") if runtime_config else None,
            stop_sequences=runtime_config.get("stopSequences") if runtime_config else None,
            api_key=runtime_config.get("apiKey") if runtime_config else None,
            base_url=runtime_config.get("baseUrl") if runtime_config else None,
        )
        if not content:
            return None
        payload = self._provider_service.extract_json_object(content)
        selected = payload.get("selected") if payload else None
        if not isinstance(selected, list):
            return None

        by_id = {int(item["vehicle_id"]): item for item in request.candidates}
        items: list[VehicleSearchItem] = []
        for index, selected_item in enumerate(selected[: request.limit], start=1):
            vehicle_id = int(selected_item.get("vehicle_id") or 0)
            candidate = by_id.get(vehicle_id)
            if not candidate:
                continue
            items.append(
                VehicleSearchItem(
                    vehicle_id=vehicle_id,
                    rank=int(selected_item.get("rank") or index),
                    match_score=float(selected_item.get("match_score") or candidate.get("vector_score") or 0),
                    vector_score=float(candidate.get("vector_score") or 0),
                    reason=str(selected_item.get("reason") or "Xe phù hợp với nội dung tìm kiếm."),
                    vehicle=candidate.get("vehicle") or {},
                )
            )
        return items or None

    @staticmethod
    def hard_filter_penalty(vehicle: dict[str, Any], filters: dict[str, Any]) -> float:
        penalty = 0.0
        seats_min = filters.get("seats_min")
        if seats_min and vehicle.get("seat_count") and int(vehicle["seat_count"]) < int(seats_min):
            penalty += 1.0
        price_max = filters.get("price_max")
        if price_max and vehicle.get("price_per_day") and float(vehicle["price_per_day"]) > float(price_max):
            penalty += 1.0
        return penalty

    @staticmethod
    def soft_match_bonus(query: str, vehicle: dict[str, Any]) -> float:
        haystack = " ".join(
            str(vehicle.get(key) or "")
            for key in ("description", "brand_name", "model_name", "variant_name",
                        "body_type", "fuel_type", "bike_type", "engine_capacity")
        ).lower()
        haystack += " " + motorbike_type_label(vehicle.get("bike_type")).lower()
        haystack += " " + " ".join(feature.lower() for feature in normalize_features(vehicle.get("features")))
        tokens = {token for token in re.findall(r"\w+", query.lower()) if len(token) >= 3}
        if not tokens:
            return 0.0
        matches = sum(1 for token in tokens if token in haystack)
        return min(0.15, matches / max(len(tokens), 1) * 0.15)

    @staticmethod
    def build_reason(vehicle: dict[str, Any], filters: dict[str, Any]) -> str:
        parts: list[str] = []
        if seats_min := filters.get("seats_min"):
            parts.append(f"đáp ứng yêu cầu từ {seats_min} chỗ")
        if price_max := filters.get("price_max"):
            parts.append(f"giá không vượt {price_max:,} VND/ngày")
        if features := normalize_features(vehicle.get("features")):
            parts.append("có tiện ích " + ", ".join(str(feature) for feature in features[:3]))
        return "Xe phù hợp vì " + "; ".join(parts) + "." if parts else "Xe phù hợp với nội dung tìm kiếm."
