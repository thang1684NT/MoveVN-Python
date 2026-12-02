from __future__ import annotations

import json
import re
import logging
from typing import Any

from unidecode import unidecode

from app.core.config import get_settings
from app.schemas.ai import VehicleRerankRequest, VehicleSearchItem
from app.services.ai_provider_service import AiProviderService
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.ai_task_executor import AssistantError, execute_ai_task
from app.services.vehicle_ai_utils import motorbike_type_label, normalize_features
from app.services.vehicle_filter_values import normalize_filters, VOCABULARY, key

logger = logging.getLogger(__name__)


class VehicleRerankService:
    def __init__(
        self,
        runtime_config_service: AiRuntimeConfigService | None = None,
        provider_service: AiProviderService | None = None,
    ) -> None:
        self._runtime_config_service = runtime_config_service or AiRuntimeConfigService()
        self.last_runtime_config = None
        self._provider_service = provider_service or AiProviderService()
        self.last_mode = "not_run"

    @staticmethod
    def is_simple_request(request: VehicleRerankRequest) -> bool:
        """Only bypass the LLM when every word is a known filter/name or request filler.

        Unknown preferences, comparisons and negations stay on the LLM path.
        Both the original and parsed query are checked to retain user intent.
        """
        known = set("""tim kiem cho toi minh muon can thue xe oto o to may hang loai
            gia duoi toi da tam khoang tr trieu k ngan nghin vnd dong mot moi ngay
            cho ghe so tu dong san xang dau dien tai o thanh pho tinh quan huyen
            tp hcm sai gon saigon ha noi da nang ho chi minh
            tay ga con cc cm3 car cars motorbike motorcycle scooter manual automatic
            gasoline diesel electric hybrid petrol seats seat under max price per day
            find search show me i want need rent rental a an the in at with please
            from to cho thang nam ngay den tu va and of for budget transmission fuel
            type city province district pickup""".split())
        for candidate in request.candidates:
            vehicle = candidate.get("vehicle") or {}
            for field in ("brand_name", "model_name", "variant_name", "province", "district"):
                known.update(re.findall(r"[a-z]+", unidecode(str(vehicle.get(field) or "")).lower()))
        for field in ("province", "district", "brand", "model", "brand_name", "model_name"):
            known.update(re.findall(r"[a-z]+", unidecode(str(request.parsed.filters.get(field) or "")).lower()))
        text = unidecode(request.query + " " + request.parsed.semantic_query).lower()
        return bool(text.strip()) and set(re.findall(r"[a-z]+", text)) <= known

    async def rerank(self, request: VehicleRerankRequest) -> list[VehicleSearchItem]:
        settings = get_settings()
        filters = normalize_filters(request.parsed.filters)
        request = request.model_copy(update={
            "parsed": request.parsed.model_copy(update={"filters": filters}),
            "candidates": [candidate for candidate in request.candidates
                           if self.hard_filter_penalty(candidate.get("vehicle") or {}, filters) < 1],
        })
        if not request.candidates:
            self.last_runtime_config = None
            self.last_mode = "empty"
            return []
        runtime_config = await self._runtime_config_service.get("vehicle_reranker")
        self.last_runtime_config = runtime_config
        provider = str(runtime_config.get("provider") if runtime_config else settings.ai_vehicle_reranker_provider)
        mode = settings.ai_vehicle_rerank_mode
        use_llm = provider.lower() != "rule_based" and mode != "rule_based"
        if mode == "adaptive" and self.is_simple_request(request):
            use_llm = False
        self.last_mode = "rule_based"
        if use_llm:
            async def invoke(config):
                reranked = await self._rerank_with_llm(request, config)
                if not reranked:
                    raise AssistantError("AI_INVALID_RESPONSE")
                self.last_runtime_config = config
                return reranked

            try:
                reranked = await execute_ai_task("vehicle_reranker", runtime_config or {
                    "provider": provider, "model": settings.ai_vehicle_reranker_model,
                }, invoke, budget_seconds=settings.request_timeout_seconds,
                    attempt_timeout_seconds=settings.ai_vehicle_rerank_timeout_seconds)
                self.last_mode = "llm"
                return reranked
            except AssistantError as exc:
                self.last_mode = "rule_based_timeout" if exc.code == "AI_TIMEOUT" else "rule_based_fallback"
                self.last_runtime_config = {"provider": "rule_based", "model": "rule-based-reranker"}
                logger.info("Vehicle LLM rerank exhausted its fallback chain: %s", exc.code)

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
            raise_on_error=True,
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
        exact = filters.get("seat_count")
        if exact is not None and vehicle.get("seat_count") != exact:
            return 1.0
        seats_min = filters.get("seats_min")
        if seats_min and (vehicle.get("seat_count") is None or int(vehicle["seat_count"]) < int(seats_min)):
            penalty += 1.0
        price_max = filters.get("price_max")
        if price_max is not None and (vehicle.get("price_per_day") is None or float(vehicle["price_per_day"]) > float(price_max)):
            penalty += 1.0
        price_min = filters.get("price_min")
        if price_min is not None and (vehicle.get("price_per_day") is None or float(vehicle["price_per_day"]) < float(price_min)):
            penalty += 1.0
        for field in VOCABULARY:
            if wanted := filters.get(field):
                actual = VOCABULARY[field].get(key(vehicle.get(field) or ""))
                if actual not in wanted.split(","):
                    return 1.0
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
