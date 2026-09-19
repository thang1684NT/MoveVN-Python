from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import date, datetime
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from urllib.parse import quote_plus

try:
    import asyncpg
except ModuleNotFoundError:  # pragma: no cover - keeps the service bootable before dependency install.
    asyncpg = None

import httpx
from unidecode import unidecode

from app.core.config import get_settings
from app.schemas.ai import (
    EmbedResponse,
    ModelTestRequest,
    ModelTestResponse,
    ParsedVehicleQuery,
    VehicleBatchReindexRequest,
    VehicleBatchReindexResponse,
    VehicleReindexResponse,
    VehicleRerankRequest,
    VehicleSearchItem,
    VehicleSearchRequest,
    VehicleSearchResponse,
)


@dataclass
class SearchCandidate:
    vehicle_id: int
    vector_score: float
    vehicle: dict[str, Any]


@dataclass
class ChatCompletionResult:
    content: str | None
    error: str | None = None


_runtime_config_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def _get_db_dsn() -> tuple[str | None, str | None]:
    raw_value = get_settings().ai_search_db_connection
    if not raw_value or raw_value.strip().strip("'\"") == "":
        return None, "AI_SEARCH_DB_CONNECTION is not configured."

    value = raw_value.strip().strip("'\"")
    if value.startswith(("postgresql://", "postgres://")):
        return value, None

    if ";" in value and "=" in value:
        parts: dict[str, str] = {}
        for segment in value.split(";"):
            if "=" not in segment:
                continue
            key, segment_value = segment.split("=", 1)
            parts[key.strip().lower()] = segment_value.strip()

        host = parts.get("host") or parts.get("server")
        port = parts.get("port") or "5432"
        database = parts.get("database") or parts.get("db")
        username = parts.get("username") or parts.get("user id") or parts.get("user")
        password = parts.get("password")
        if host and database and username and password is not None:
            return (
                f"postgresql://{quote_plus(username)}:{quote_plus(password)}"
                f"@{host}:{port}/{quote_plus(database)}",
                None,
            )

    return None, "AI_SEARCH_DB_CONNECTION must be a postgres/postgresql URL or a Host=...;Database=... connection string."


def _json_safe(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    return value


class AiSearchService:
    @staticmethod
    def _format_runtime_trace(task_code: str, runtime_config: dict[str, Any] | None, fallback: str) -> str:
        if not runtime_config:
            return fallback

        provider = runtime_config.get("provider") or "unknown"
        model = runtime_config.get("model") or "unknown"
        config_id = runtime_config.get("taskConfigId") or "unknown"
        key_id = runtime_config.get("providerKeyId")
        key_name = runtime_config.get("providerKeyName")
        key_mode = "auto" if runtime_config.get("providerKeyAutoSelected") else "selected"
        key_label = f"{key_name or key_id or 'none'}"
        return f"{provider}:{model} task={task_code} config={config_id} key={key_label} key_mode={key_mode}"

    async def _get_runtime_config(self, task_code: str) -> dict[str, Any] | None:
        settings = get_settings()
        if not settings.ai_runtime_config_base_url:
            return None

        cached = _runtime_config_cache.get(task_code)
        now = time.time()
        if cached and now - cached[0] <= settings.ai_runtime_config_cache_seconds:
            return cached[1]

        url = f"{settings.ai_runtime_config_base_url.rstrip('/')}/api/admin/ai/runtime-config/{task_code}"
        api_key = settings.ai_runtime_config_api_key or settings.internal_api_key
        try:
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
                response = await client.get(url, headers={"X-API-Key": api_key})
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPError:
            return None

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return None

        _runtime_config_cache[task_code] = (now, data)
        return data

    async def search_vehicles(self, request: VehicleSearchRequest) -> VehicleSearchResponse:
        settings = get_settings()
        parsed = request.parsed or await self.parse_query(request.query)
        embedding = await self.embed(parsed.semantic_query)
        candidates, search_trace = await self._search_candidates(request, parsed, embedding.embedding, embedding.model)
        reranked = await self.rerank(
            VehicleRerankRequest(
                query=request.query,
                parsed=parsed,
                candidates=[
                    {
                        "vehicle_id": candidate.vehicle_id,
                        "vector_score": candidate.vector_score,
                        "vehicle": candidate.vehicle,
                    }
                    for candidate in candidates
                ],
                limit=request.limit,
            )
        )
        query_parser_config = None if request.parsed else await self._get_runtime_config("query_parser")
        embedding_config = await self._get_runtime_config("embedding")
        reranker_config = await self._get_runtime_config("vehicle_reranker")

        return VehicleSearchResponse(
            parsed=parsed,
            items=reranked,
            provider_trace={
                "query_parser": "provided" if request.parsed else self._format_runtime_trace("query_parser", query_parser_config, f"{settings.ai_query_parser_provider}:{settings.ai_query_parser_model}"),
                "embedding": self._format_runtime_trace("embedding", embedding_config, f"{settings.ai_embedding_provider}:{embedding.model}"),
                "vehicle_search": search_trace,
                "vehicle_reranker": self._format_runtime_trace("vehicle_reranker", reranker_config, f"{settings.ai_vehicle_reranker_provider}:{settings.ai_vehicle_reranker_model}"),
            },
        )

    async def parse_query(self, query: str) -> ParsedVehicleQuery:
        settings = get_settings()
        runtime_config = await self._get_runtime_config("query_parser")
        provider = str(runtime_config.get("provider") if runtime_config else settings.ai_query_parser_provider)
        if provider.lower() != "rule_based":
            parsed = await self._parse_query_with_llm(query, runtime_config)
            if parsed is not None:
                return parsed

        return self._parse_query_rule_based(query)

    def _parse_query_rule_based(self, query: str) -> ParsedVehicleQuery:
        normalized = query.strip()
        lowered = normalized.lower()
        ascii_query = unidecode(lowered)
        filters: dict[str, Any] = {}

        filters.update(self._parse_location_filters(ascii_query))

        ascii_seat_match = re.search(r"(\d+)\s*(cho|seats?|ghe)", ascii_query)
        if ascii_seat_match:
            filters["seats_min"] = int(ascii_seat_match.group(1))

        ascii_price_match = re.search(
            r"(?:duoi|khoang|tam|toi da|max|<=|gia)\s*(\d+)\s*(?:trieu|tr)\s*(\d+)?",
            ascii_query,
        )
        if ascii_price_match:
            filters["price_max"] = int(ascii_price_match.group(1)) * 1_000_000
            if ascii_price_match.group(2):
                filters["price_max"] += int(ascii_price_match.group(2)) * 100_000

        parsed_dates = self._parse_date_range(ascii_query)
        if parsed_dates:
            filters["start_date"] = parsed_dates[0]
            filters["end_date"] = parsed_dates[1]

        seat_match = re.search(r"(\d+)\s*(ch[oỗ]|seats?|gh[eế])", lowered)
        if seat_match and "seats_min" not in filters:
            filters["seats_min"] = int(seat_match.group(1))

        compact_price_match = re.search(r"(?:d[uư][oớ]i|<=|t[oố]i đa|max)\s*(\d+)\s*tr\s*(\d+)", lowered)
        if compact_price_match and "price_max" not in filters:
            filters["price_max"] = int(compact_price_match.group(1)) * 1_000_000 + int(compact_price_match.group(2)) * 100_000
        price_match = re.search(r"(?:d[uư][oớ]i|<=|t[oố]i đa|max)\s*(\d+(?:[,.]\d+)?)\s*(tr|tri[eệ]u|k|ng[aà]n)?", lowered)
        if price_match and "price_max" not in filters:
            number = float(price_match.group(1).replace(",", "."))
            unit = price_match.group(2) or ""
            if unit in {"tr", "triệu", "trieu"}:
                number *= 1_000_000
            elif unit in {"k", "ngàn", "ngan"}:
                number *= 1_000
            filters["price_max"] = int(number)

        vehicle_type = self._detect_vehicle_type(lowered)
        if vehicle_type:
            filters["vehicle_type"] = vehicle_type

        for fuel_type in ("xăng", "dầu", "điện", "hybrid"):
            if fuel_type in lowered:
                filters["fuel_type"] = fuel_type

        if "số tự động" in lowered or "tu dong" in lowered or "automatic" in lowered:
            filters["transmission"] = "Automatic"
        elif "số sàn" in lowered or "so san" in lowered or "manual" in lowered:
            filters["transmission"] = "Manual"

        semantic_query = normalized
        for phrase in ("dưới", "duoi", "tối đa", "toi da", "không quá", "khong qua"):
            semantic_query = semantic_query.replace(phrase, " ")
        semantic_query = re.sub(r"\s+", " ", semantic_query).strip()

        return ParsedVehicleQuery(filters=filters, semantic_query=semantic_query or normalized)

    @staticmethod
    def _parse_location_filters(ascii_query: str) -> dict[str, Any]:
        location_aliases = [
            (("sai gon", "saigon", "tp hcm", "tphcm", "hcm", "ho chi minh"), "Thành phố Hồ Chí Minh"),
            (("da nang", "danang"), "Thành phố Đà Nẵng"),
            (("ha noi", "hanoi"), "Thành phố Hà Nội"),
            (("hai phong", "haiphong"), "Thành phố Hải Phòng"),
            (("hue", "thua thien hue"), "Thành phố Huế"),
            (("can tho", "cantho"), "Thành phố Cần Thơ"),
        ]

        filters: dict[str, Any] = {}
        for aliases, province in location_aliases:
            if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", ascii_query) for alias in aliases):
                filters["province"] = province
                break

        district_aliases = [
            (("quan 1", "q1", "district 1"), "Quận 1"),
            (("quan 3", "q3", "district 3"), "Quận 3"),
            (("quan 7", "q7", "district 7"), "Quận 7"),
            (("thu duc", "tp thu duc"), "Thủ Đức"),
            (("hai chau",), "Hải Châu"),
            (("son tra",), "Sơn Trà"),
        ]
        for aliases, district in district_aliases:
            if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", ascii_query) for alias in aliases):
                filters["district"] = district
                break

        return filters

    @staticmethod
    def _parse_date_range(ascii_query: str) -> tuple[str, str] | None:
        if not any(token in ascii_query for token in ("tu", "den", "toi", "ngay")):
            return None

        matches = list(
            re.finditer(
                r"(?<!\d)(\d{1,2})\s*(?:/|-|thang\s+)\s*(\d{1,2})(?:\s*(?:/|-|nam\s+)\s*(\d{4}))?",
                ascii_query,
            )
        )
        if len(matches) < 2:
            return None

        current_year = datetime.now().year

        def build(match: re.Match[str]) -> date | None:
            day = int(match.group(1))
            month = int(match.group(2))
            year = int(match.group(3) or current_year)
            try:
                return date(year, month, day)
            except ValueError:
                return None

        start = build(matches[0])
        end = build(matches[1])
        if not start or not end:
            return None
        if end < start and not matches[1].group(3):
            try:
                end = date(start.year + 1, end.month, end.day)
            except ValueError:
                return None
        return start.isoformat(), end.isoformat()

    async def embed(self, text: str, model: str | None = None) -> EmbedResponse:
        settings = get_settings()
        runtime_config = await self._get_runtime_config("embedding")
        selected_model = model or (runtime_config.get("model") if runtime_config else None) or settings.ai_embedding_model
        provider = str(runtime_config.get("provider") if runtime_config else settings.ai_embedding_provider)
        api_key = runtime_config.get("apiKey") if runtime_config else settings.ai_gemini_api_key
        base_url = runtime_config.get("baseUrl") if runtime_config else settings.ai_gemini_base_url
        if provider.lower() == "gemini" and api_key:
            provider_embedding = await self._embed_with_gemini(text, selected_model, str(api_key), str(base_url))
            if provider_embedding is not None:
                return provider_embedding

        dimension = settings.ai_embedding_dimension

        # Deterministic local embedding lets the full API flow run before real provider keys are configured.
        values = [0.0] * dimension
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimension
            sign = 1 if digest[4] % 2 == 0 else -1
            values[index] += sign

        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return EmbedResponse(
            model=selected_model,
            dimension=dimension,
            embedding=[round(value / norm, 6) for value in values],
        )

    async def rerank(self, request: VehicleRerankRequest) -> list[VehicleSearchItem]:
        settings = get_settings()
        runtime_config = await self._get_runtime_config("vehicle_reranker")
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
            penalty = self._hard_filter_penalty(vehicle, hard_filters)
            soft_bonus = self._soft_match_bonus(request.parsed.semantic_query, vehicle)
            score = max(0.0, min(1.0, vector_score + soft_bonus - penalty))

            if penalty >= 1:
                continue

            scored.append(
                VehicleSearchItem(
                    vehicle_id=int(candidate["vehicle_id"]),
                    rank=0,
                    match_score=round(score, 4),
                    vector_score=round(vector_score, 4),
                    reason=self._build_reason(vehicle, hard_filters),
                    vehicle=vehicle,
                )
            )

        scored.sort(key=lambda item: item.match_score, reverse=True)
        for index, item in enumerate(scored[: request.limit], start=1):
            item.rank = index

        return scored[: request.limit]

    async def test_model(self, request: ModelTestRequest) -> ModelTestResponse:
        started = time.perf_counter()
        ok = bool(request.provider and request.model and request.purpose)
        message = "Model config accepted."

        provider = request.provider.lower()
        purpose = request.purpose.lower()

        if provider in {"groq", "openrouter"} or (provider == "gemini" and "embed" not in purpose):
            result = await self._chat_completion_result(
                provider=request.provider,
                model=request.model,
                messages=[
                    {
                        "role": "system",
                        "content": 'Return only valid JSON: {"ok": true, "message": "pong"}.',
                    },
                    {"role": "user", "content": request.prompt or "Return JSON health check."},
                ],
                temperature=request.temperature if request.temperature is not None else 0,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                top_k=request.top_k,
                stop_sequences=request.stop_sequences,
                api_key=request.api_key,
                base_url=request.base_url,
            )
            ok = result.content is not None
            message = "Provider responded." if ok else (result.error or "Provider call failed.")
        elif provider == "gemini":
            result = await self._embed_with_gemini(request.prompt or "ping", request.model, request.api_key, request.base_url)
            ok = result is not None
            message = "Gemini embedding responded." if ok else "Gemini call failed or API key is missing."

        return ModelTestResponse(
            ok=ok,
            purpose=request.purpose,
            provider=request.provider,
            model=request.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=message,
        )

    async def reindex_vehicle(self, vehicle_id: int) -> VehicleReindexResponse:
        settings = get_settings()
        if asyncpg is None:
            return VehicleReindexResponse(
                ok=False,
                vehicle_id=vehicle_id,
                embedding_model=settings.ai_embedding_model,
                message="asyncpg is not installed.",
            )
        db_dsn, db_error = _get_db_dsn()
        if db_error:
            return VehicleReindexResponse(
                ok=False,
                vehicle_id=vehicle_id,
                embedding_model=settings.ai_embedding_model,
                message=db_error,
            )

        connection = await asyncpg.connect(db_dsn)
        try:
            vehicle = await connection.fetchrow(
                """
SELECT
    v.id,
    v.vehicle_type,
    v.year,
    v.description,
    v.address,
    v.price_per_day,
    vb.name AS brand_name,
    vm.name AS model_name,
    vmv.name AS variant_name,
    vmv.seat_count,
    vmv.transmission,
    vmv.fuel_type,
    vmv.body_type,
    a.province,
    a.district,
    COALESCE(json_agg(DISTINCT vf.name) FILTER (WHERE vf.name IS NOT NULL), '[]') AS features
FROM "Vehicles" v
JOIN "VehicleBrand" vb ON vb.id = v.brand_id
JOIN "VehicleModel" vm ON vm.id = v.model_id
LEFT JOIN "VehicleModelVariant" vmv ON vmv.id = v.variant_id
LEFT JOIN "Area" a ON a.id = v.area_id
LEFT JOIN "VehicleFeatureMapping" vfm ON vfm.vehicle_id = v.id
LEFT JOIN "VehicleFeature" vf ON vf.id = vfm.feature_id
WHERE v.id = $1
GROUP BY
    v.id, vb.name, vm.name, vmv.name, vmv.seat_count, vmv.transmission,
    vmv.fuel_type, vmv.body_type, a.province, a.district;
""",
                vehicle_id,
            )
            if vehicle is None:
                return VehicleReindexResponse(
                    ok=False,
                    vehicle_id=vehicle_id,
                    embedding_model=settings.ai_embedding_model,
                    message="Vehicle was not found.",
                )

            embedding_text = self._build_embedding_text(dict(vehicle))
            content_hash = hashlib.sha256(embedding_text.encode("utf-8")).hexdigest()
            embedding = await self.embed(embedding_text)
            vector_literal = "[" + ",".join(str(value) for value in embedding.embedding) + "]"

            await connection.execute(
                """
INSERT INTO vehicle_embeddings (
    vehicle_id,
    embedding_model,
    embedding_dimension,
    embedding_text,
    embedding,
    content_hash,
    created_at,
    updated_at
)
VALUES ($1, $2, $3, $4, $5::vector, $6, NOW(), NOW())
ON CONFLICT (vehicle_id, embedding_model)
DO UPDATE SET
    embedding_dimension = EXCLUDED.embedding_dimension,
    embedding_text = EXCLUDED.embedding_text,
    embedding = EXCLUDED.embedding,
    content_hash = EXCLUDED.content_hash,
    updated_at = NOW();
""",
                vehicle_id,
                embedding.model,
                embedding.dimension,
                embedding_text,
                vector_literal,
                content_hash,
            )
        finally:
            await connection.close()

        return VehicleReindexResponse(
            ok=True,
            vehicle_id=vehicle_id,
            embedding_model=embedding.model,
            content_hash=content_hash,
            message="Vehicle embedding indexed.",
        )

    async def reindex_vehicles(self, request: VehicleBatchReindexRequest) -> VehicleBatchReindexResponse:
        vehicle_ids = request.vehicle_ids[: request.limit]
        if not vehicle_ids:
            vehicle_ids = await self._load_vehicle_ids_for_reindex(
                request.limit,
                include_all_statuses=request.include_all_statuses,
                status=request.status,
            )

        items: list[VehicleReindexResponse] = []
        for vehicle_id in vehicle_ids:
            items.append(await self.reindex_vehicle(vehicle_id))

        indexed = sum(1 for item in items if item.ok)
        return VehicleBatchReindexResponse(
            total=len(items),
            indexed=indexed,
            failed=len(items) - indexed,
            items=items,
        )

    async def _load_vehicle_ids_for_reindex(
        self,
        limit: int,
        include_all_statuses: bool,
        status: str | None,
    ) -> list[int]:
        db_dsn, _ = _get_db_dsn()
        if asyncpg is None or not db_dsn:
            return []
        connection = await asyncpg.connect(db_dsn)
        try:
            if include_all_statuses:
                rows = await connection.fetch(
                    'SELECT id FROM "Vehicles" ORDER BY created_at DESC LIMIT $1;',
                    limit,
                )
            else:
                rows = await connection.fetch(
                    'SELECT id FROM "Vehicles" WHERE status = $1 ORDER BY created_at DESC LIMIT $2;',
                    status or "Approved",
                    limit,
                )
        finally:
            await connection.close()
        return [int(row["id"]) for row in rows]

    async def _parse_query_with_llm(self, query: str, runtime_config: dict[str, Any] | None = None) -> ParsedVehicleQuery | None:
        settings = get_settings()
        content = await self._chat_completion(
            provider=str(runtime_config.get("provider") if runtime_config else settings.ai_query_parser_provider),
            model=str(runtime_config.get("model") if runtime_config else settings.ai_query_parser_model),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là query parser cho search thuê xe. Chỉ trả JSON hợp lệ với keys: "
                        "filters và semantic_query. filters chỉ được gồm seats_min, price_max, "
                        "vehicle_type, fuel_type, transmission, province, district, start_date, end_date. "
                        "Map Sai Gon, Saigon, HCM, TP HCM to province='Thành phố Hồ Chí Minh'."
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=float(runtime_config.get("temperature") if runtime_config and runtime_config.get("temperature") is not None else 0),
            max_tokens=runtime_config.get("maxTokens") if runtime_config else None,
            top_p=runtime_config.get("topP") if runtime_config else None,
            top_k=runtime_config.get("topK") if runtime_config else None,
            stop_sequences=runtime_config.get("stopSequences") if runtime_config else None,
            api_key=runtime_config.get("apiKey") if runtime_config else None,
            base_url=runtime_config.get("baseUrl") if runtime_config else None,
        )
        if not content:
            return None
        payload = self._extract_json_object(content)
        if not payload:
            return None
        return ParsedVehicleQuery(
            filters=dict(payload.get("filters") or {}),
            semantic_query=str(payload.get("semantic_query") or query),
        )

    async def _embed_with_gemini(
        self,
        text: str,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> EmbedResponse | None:
        settings = get_settings()
        selected_api_key = api_key or settings.ai_gemini_api_key
        selected_base_url = base_url or settings.ai_gemini_base_url
        if not selected_api_key:
            return None

        url = f"{selected_base_url.rstrip('/')}/models/{model}:embedContent"
        try:
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
                response = await client.post(
                    url,
                    headers={"x-goog-api-key": selected_api_key},
                    json={
                        "model": f"models/{model}",
                        "content": {"parts": [{"text": text}]},
                        "outputDimensionality": settings.ai_embedding_dimension,
                    },
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPError:
            return None

        values = payload.get("embedding", {}).get("values")
        if not isinstance(values, list):
            return None
        if len(values) != settings.ai_embedding_dimension:
            return None
        return EmbedResponse(model=model, dimension=len(values), embedding=[float(value) for value in values])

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
            for item in request.candidates[:request.limit]
        ]
        content = await self._chat_completion(
            provider=str(runtime_config.get("provider") if runtime_config else settings.ai_vehicle_reranker_provider),
            model=str(runtime_config.get("model") if runtime_config else settings.ai_vehicle_reranker_model),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là vehicle_reranker. Chỉ trả JSON hợp lệ dạng "
                        "{\"selected\":[{\"vehicle_id\":1,\"rank\":1,\"match_score\":0.95,\"reason\":\"...\"}]}. "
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
            temperature=float(runtime_config.get("temperature") if runtime_config and runtime_config.get("temperature") is not None else 0),
            max_tokens=runtime_config.get("maxTokens") if runtime_config else None,
            top_p=runtime_config.get("topP") if runtime_config else None,
            top_k=runtime_config.get("topK") if runtime_config else None,
            stop_sequences=runtime_config.get("stopSequences") if runtime_config else None,
            api_key=runtime_config.get("apiKey") if runtime_config else None,
            base_url=runtime_config.get("baseUrl") if runtime_config else None,
        )
        if not content:
            return None

        payload = self._extract_json_object(content)
        selected = payload.get("selected") if payload else None
        if not isinstance(selected, list):
            return None

        by_id = {int(candidate["vehicle_id"]): candidate for candidate in request.candidates}
        items: list[VehicleSearchItem] = []
        for index, selected_item in enumerate(selected[: request.limit], start=1):
            vehicle_id = int(selected_item.get("vehicle_id"))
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

    async def _chat_completion(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_sequences: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> str | None:
        result = await self._chat_completion_result(
            provider,
            model,
            messages,
            temperature,
            max_tokens,
            top_p,
            top_k,
            stop_sequences,
            api_key,
            base_url,
        )
        return result.content

    async def _chat_completion_result(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_sequences: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> ChatCompletionResult:
        settings = get_settings()
        provider_key = provider.lower()
        if provider_key == "gemini":
            return await self._gemini_chat_completion_result(model, messages, temperature, max_tokens, top_p, top_k, stop_sequences, api_key, base_url)

        if provider_key == "groq":
            selected_api_key = api_key or settings.ai_groq_api_key
            selected_base_url = base_url or settings.ai_groq_base_url
        elif provider_key == "openrouter":
            selected_api_key = api_key or settings.ai_openrouter_api_key
            selected_base_url = base_url or settings.ai_openrouter_base_url
        else:
            return ChatCompletionResult(None, f"Unsupported provider: {provider}")

        if not selected_api_key:
            return ChatCompletionResult(None, f"{provider.upper()} API key is not configured.")

        try:
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "response_format": {"type": "json_object"},
                }
                if max_tokens:
                    payload["max_tokens" if provider_key == "openrouter" else "max_completion_tokens"] = max_tokens
                if top_p is not None:
                    payload["top_p"] = top_p
                if stop_sequences:
                    payload["stop"] = [item.strip() for item in stop_sequences.split("\n") if item.strip()]
                response = await client.post(
                    f"{selected_base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {selected_api_key}"},
                    json=payload,
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500] if exc.response is not None else ""
            return ChatCompletionResult(None, f"{provider} HTTP {exc.response.status_code}: {body}")
        except httpx.HTTPError as exc:
            return ChatCompletionResult(None, f"{provider} request failed: {exc}")

        choices = payload.get("choices") or []
        if not choices:
            return ChatCompletionResult(None, f"{provider} returned no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not content:
            return ChatCompletionResult(None, f"{provider} returned empty content.")
        return ChatCompletionResult(content)

    async def _gemini_chat_completion_result(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_sequences: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> ChatCompletionResult:
        settings = get_settings()
        selected_api_key = api_key or settings.ai_gemini_api_key
        selected_base_url = base_url or settings.ai_gemini_base_url
        if not selected_api_key:
            return ChatCompletionResult(None, "GEMINI API key is not configured.")

        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content") or ""
            if not content:
                continue
            if role == "system":
                system_parts.append({"text": content})
                continue

            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                {
                    "role": gemini_role,
                    "parts": [{"text": content}],
                }
            )

        if not contents:
            return ChatCompletionResult(None, "Gemini request has no user content.")

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        if max_tokens:
            payload["generationConfig"]["maxOutputTokens"] = max_tokens
        if top_p is not None:
            payload["generationConfig"]["topP"] = top_p
        if top_k is not None:
            payload["generationConfig"]["topK"] = top_k
        if stop_sequences:
            payload["generationConfig"]["stopSequences"] = [item.strip() for item in stop_sequences.split("\n") if item.strip()]
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        url = f"{selected_base_url.rstrip('/')}/models/{model}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
                response = await client.post(
                    url,
                    headers={"x-goog-api-key": selected_api_key},
                    json=payload,
                )
                response.raise_for_status()
                response_payload = response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500] if exc.response is not None else ""
            return ChatCompletionResult(None, f"gemini HTTP {exc.response.status_code}: {body}")
        except httpx.HTTPError as exc:
            return ChatCompletionResult(None, f"gemini request failed: {exc}")

        candidates = response_payload.get("candidates") or []
        if not candidates:
            return ChatCompletionResult(None, "gemini returned no candidates.")

        parts = ((candidates[0].get("content") or {}).get("parts") or [])
        content = "".join(str(part.get("text") or "") for part in parts).strip()
        if not content:
            return ChatCompletionResult(None, "gemini returned empty content.")
        return ChatCompletionResult(content)

    @staticmethod
    def _extract_json_object(content: str) -> dict[str, Any] | None:
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not match:
                return None
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return payload if isinstance(payload, dict) else None

    async def _search_candidates(
        self,
        request: VehicleSearchRequest,
        parsed: ParsedVehicleQuery,
        embedding: list[float],
        embedding_model: str,
    ) -> tuple[list[SearchCandidate], str]:
        settings = get_settings()
        if asyncpg is None:
            return [], "asyncpg_missing"
        db_dsn, db_error = _get_db_dsn()
        if db_error:
            return [], db_error

        vector_literal = "[" + ",".join(str(value) for value in embedding) + "]"
        clauses = ['v.status = \'Approved\'']
        args: list[Any] = [vector_literal, embedding_model]

        def add_arg(value: Any) -> str:
            args.append(value)
            return f"${len(args)}"

        filters = parsed.filters
        if seats_min := filters.get("seats_min"):
            clauses.append(f"vmv.seat_count >= {add_arg(int(seats_min))}")
        if price_max := filters.get("price_max"):
            clauses.append(f"v.price_per_day <= {add_arg(float(price_max))}")
        if vehicle_type := filters.get("vehicle_type"):
            clauses.append(f"LOWER(v.vehicle_type) = LOWER({add_arg(vehicle_type)})")
        if transmission := filters.get("transmission"):
            clauses.append(f"LOWER(vmv.transmission) = LOWER({add_arg(transmission)})")
        if request.filters.province:
            clauses.append(f"LOWER(a.province) LIKE LOWER({add_arg('%' + request.filters.province + '%')})")
        if request.filters.district:
            clauses.append(f"LOWER(a.district) LIKE LOWER({add_arg('%' + request.filters.district + '%')})")
        if settings.ai_vector_similarity_threshold is not None:
            clauses.append(f"(1 - (ve.embedding <=> $1::vector)) >= {add_arg(settings.ai_vector_similarity_threshold)}")

        where_sql = " AND ".join(clauses)
        limit_placeholder = add_arg(max(request.limit * 5, 30))

        sql = f"""
SELECT
    v.id,
    v.vehicle_type,
    v.year,
    v.description,
    v.address,
    v.price_per_day,
    v.deposit_percent,
    vb.name AS brand_name,
    vm.name AS model_name,
    vmv.name AS variant_name,
    vmv.seat_count,
    vmv.transmission,
    vmv.fuel_type,
    vmv.body_type,
    a.province,
    a.district,
    img.image_url AS featured_image,
    COALESCE(json_agg(DISTINCT vf.name) FILTER (WHERE vf.name IS NOT NULL), '[]') AS features,
    1 - (ve.embedding <=> $1::vector) AS vector_score
FROM vehicle_embeddings ve
JOIN "Vehicles" v ON v.id = ve.vehicle_id
JOIN "VehicleBrand" vb ON vb.id = v.brand_id
JOIN "VehicleModel" vm ON vm.id = v.model_id
LEFT JOIN "VehicleModelVariant" vmv ON vmv.id = v.variant_id
LEFT JOIN "Area" a ON a.id = v.area_id
LEFT JOIN "VehicleImages" img ON img.vehicle_id = v.id AND img.is_primary = true
LEFT JOIN "VehicleFeatureMapping" vfm ON vfm.vehicle_id = v.id
LEFT JOIN "VehicleFeature" vf ON vf.id = vfm.feature_id
WHERE ve.embedding_model = $2 AND {where_sql}
GROUP BY
    v.id, vb.name, vm.name, vmv.name, vmv.seat_count, vmv.transmission,
    vmv.fuel_type, vmv.body_type, a.province, a.district, img.image_url,
    ve.embedding
ORDER BY ve.embedding <=> $1::vector
LIMIT {limit_placeholder};
"""

        connection = await asyncpg.connect(db_dsn)
        try:
            rows = await connection.fetch(sql, *args)
        finally:
            await connection.close()

        candidates: list[SearchCandidate] = []
        for row in rows:
            vehicle = _json_safe(dict(row))
            vector_score = float(vehicle.pop("vector_score") or 0)
            vehicle_id = int(vehicle.pop("id"))
            vehicle["features"] = self._normalize_features(vehicle.get("features"))
            candidates.append(
                SearchCandidate(
                    vehicle_id=vehicle_id,
                    vector_score=vector_score,
                    vehicle=vehicle,
                )
            )

        return candidates, "pgvector"

    @staticmethod
    def _detect_vehicle_type(query: str) -> str | None:
        if any(token in query for token in ("ô tô", "oto", "xe hơi", "car")):
            return "Car"
        if any(token in query for token in ("xe máy", "motorbike", "motor")):
            return "Motorbike"
        return None

    @staticmethod
    def _normalize_features(value: Any) -> list[str]:
        if value is None:
            return []

        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            try:
                return AiSearchService._normalize_features(json.loads(text))
            except json.JSONDecodeError:
                return [text]

        if not isinstance(value, (list, tuple, set)):
            return []

        features: list[str] = []
        seen: set[str] = set()
        for item in value:
            if item is None:
                continue
            if isinstance(item, dict):
                raw = item.get("name") or item.get("Name") or item.get("title") or item.get("value")
            else:
                raw = item

            text = str(raw or "").strip()
            if not text or text in {"[", "]", ",", '"'}:
                continue

            key = text.lower()
            if key not in seen:
                seen.add(key)
                features.append(text)

        return features

    @staticmethod
    def _build_embedding_text(vehicle: dict[str, Any]) -> str:
        features = AiSearchService._normalize_features(vehicle.get("features"))
        return " ".join(
            value
            for value in [
                f"{vehicle.get('brand_name') or ''} {vehicle.get('model_name') or ''} {vehicle.get('variant_name') or ''}".strip(),
                f"Loại xe: {vehicle.get('vehicle_type') or ''}",
                f"Năm sản xuất: {vehicle.get('year') or ''}",
                f"Số chỗ: {vehicle.get('seat_count') or ''}",
                f"Hộp số: {vehicle.get('transmission') or ''}",
                f"Nhiên liệu: {vehicle.get('fuel_type') or ''}",
                f"Kiểu dáng: {vehicle.get('body_type') or ''}",
                f"Mô tả: {vehicle.get('description') or ''}",
                f"Tiện ích: {', '.join(str(feature) for feature in features)}",
                f"Khu vực: {vehicle.get('district') or ''}, {vehicle.get('province') or ''}",
                f"Địa chỉ nhận xe: {vehicle.get('address') or ''}",
            ]
            if value.strip()
        )

    @staticmethod
    def _hard_filter_penalty(vehicle: dict[str, Any], filters: dict[str, Any]) -> float:
        penalty = 0.0
        seats_min = filters.get("seats_min")
        if seats_min and vehicle.get("seat_count") and int(vehicle["seat_count"]) < int(seats_min):
            penalty += 1.0
        price_max = filters.get("price_max")
        if price_max and vehicle.get("price_per_day") and float(vehicle["price_per_day"]) > float(price_max):
            penalty += 1.0
        return penalty

    @staticmethod
    def _soft_match_bonus(query: str, vehicle: dict[str, Any]) -> float:
        haystack = " ".join(
            str(vehicle.get(key) or "")
            for key in ("description", "brand_name", "model_name", "variant_name", "body_type", "fuel_type")
        ).lower()
        haystack += " " + " ".join(feature.lower() for feature in AiSearchService._normalize_features(vehicle.get("features")))
        tokens = {token for token in re.findall(r"\w+", query.lower()) if len(token) >= 3}
        if not tokens:
            return 0.0
        matches = sum(1 for token in tokens if token in haystack)
        return min(0.15, matches / max(len(tokens), 1) * 0.15)

    @staticmethod
    def _build_reason(vehicle: dict[str, Any], filters: dict[str, Any]) -> str:
        parts: list[str] = []
        if seats_min := filters.get("seats_min"):
            parts.append(f"đáp ứng yêu cầu từ {seats_min} chỗ")
        if price_max := filters.get("price_max"):
            parts.append(f"giá không vượt {price_max:,} VND/ngày")
        if features := AiSearchService._normalize_features(vehicle.get("features")):
            parts.append("có tiện ích " + ", ".join(str(feature) for feature in features[:3]))
        return "Xe phù hợp vì " + "; ".join(parts) + "." if parts else "Xe phù hợp với nội dung tìm kiếm."
