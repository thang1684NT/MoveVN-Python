from __future__ import annotations

import hashlib
import math
import re
import time
from collections import OrderedDict
from typing import Any, ClassVar

try:
    import asyncpg
except ModuleNotFoundError:  # pragma: no cover - keeps the service bootable before dependency install.
    asyncpg = None

from app.core.config import get_settings
from app.core.ai_resources import shared_ai_request
from app.schemas.ai import (
    EmbedResponse,
    VehicleBatchReindexRequest,
    VehicleBatchReindexResponse,
    VehicleReindexResponse,
)
from app.services.ai_provider_service import AiProviderService
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.ai_task_executor import AssistantError, execute_ai_task, ordered_configs
from app.services.vehicle_ai_utils import get_db_dsn, motorbike_type_label, normalize_features


class VehicleEmbeddingService:
    # Shared across request-scoped service instances. Only vectors and hashes are
    # retained; vehicle availability/prices are never cached here.
    _cache: ClassVar[OrderedDict[tuple, tuple[float, EmbedResponse]]] = OrderedDict()
    def __init__(
        self,
        runtime_config_service: AiRuntimeConfigService | None = None,
        provider_service: AiProviderService | None = None,
    ) -> None:
        self._runtime_config_service = runtime_config_service or AiRuntimeConfigService()
        self.last_runtime_config = None
        self._provider_service = provider_service or AiProviderService()
        self.last_cache_status = "disabled"

    async def get_embedding_identity(self) -> tuple[str, int]:
        """Resolve the configured vector identity without calling the embedding API."""
        settings = get_settings()
        config = await self._runtime_config_service.get("embedding")
        provider = str(config.get("provider") if config else settings.ai_embedding_provider)
        model = (config.get("model") if config else None) or settings.ai_embedding_model
        if provider.lower() == "local":
            model = "local-hash-embedding-v1"
        return model, settings.ai_embedding_dimension

    async def embed(self, text: str, model: str | None = None) -> EmbedResponse:
        settings = get_settings()
        runtime = await self._runtime_config_service.get("embedding") or {
            "provider": settings.ai_embedding_provider, "model": settings.ai_embedding_model,
            "apiKey": settings.ai_gemini_api_key, "baseUrl": settings.ai_gemini_base_url,
        }
        compatible = self.compatible_runtime(runtime, model)

        async def invoke(config):
            return await self._embed_with_config(text, model, config)

        try:
            return await execute_ai_task("embedding", compatible, invoke,
                budget_seconds=settings.request_timeout_seconds)
        except AssistantError as exc:
            # Never silently substitute a different vector space or a local hash vector.
            raise RuntimeError("AI_EMBEDDING_UNAVAILABLE") from exc

    @staticmethod
    def compatible_runtime(runtime: dict[str, Any], model: str | None = None) -> dict[str, Any]:
        configs = ordered_configs(runtime)
        primary = configs[0]
        provider = str(runtime.get("provider") or primary.get("provider")).lower()
        configured_model = runtime.get("model") or primary.get("model")
        selected_model = model or configured_model
        return {**runtime, "configs": [
            {**config, "model": selected_model} for config in configs
            if str(config.get("provider")).lower() == provider
            and (config.get("model") == selected_model or (model and config.get("model") == configured_model))
        ]}

    async def _embed_with_config(self, text: str, model: str | None, runtime_config: dict[str, Any]) -> EmbedResponse:
        self.last_cache_status = "disabled"
        settings = get_settings()
        self.last_runtime_config = runtime_config
        selected_model = (
            model
            or (runtime_config.get("model") if runtime_config else None)
            or settings.ai_embedding_model
        )
        provider = str(runtime_config.get("provider") if runtime_config else settings.ai_embedding_provider)
        api_key = runtime_config.get("apiKey") if runtime_config else settings.ai_gemini_api_key
        base_url = runtime_config.get("baseUrl") if runtime_config else settings.ai_gemini_base_url
        if provider.lower() == "gemini" and api_key:
            cache_enabled = settings.ai_embedding_cache_max_entries > 0 and settings.ai_embedding_cache_ttl_seconds > 0
            self.last_cache_status = "miss" if cache_enabled else "disabled"
            cache_key = (provider.lower(), selected_model, settings.ai_embedding_dimension, base_url,
                         hashlib.sha256(str(api_key).encode()).hexdigest(),
                         hashlib.sha256(text.encode()).hexdigest())
            now = time.monotonic()
            # Settings can change between requests; honor disabled/reduced limits.
            for key, (created, _) in list(self._cache.items()):
                if now - created >= settings.ai_embedding_cache_ttl_seconds:
                    self._cache.pop(key, None)
            while len(self._cache) > settings.ai_embedding_cache_max_entries:
                self._cache.popitem(last=False)
            cached = self._cache.get(cache_key) if cache_enabled else None
            if cached:
                self._cache.move_to_end(cache_key)
                self.last_cache_status = "hit"
                return cached[1].model_copy(deep=True)
            async def generate():
                provider_embedding = await self._provider_service.embed_with_gemini(
                    text=text, model=selected_model, api_key=str(api_key), base_url=base_url,
                    raise_on_error=True)
                if provider_embedding is None:
                    raise AssistantError("AI_INVALID_RESPONSE")
                if cache_enabled:
                    self._cache[cache_key] = (time.monotonic(), provider_embedding.model_copy(deep=True))
                    self._cache.move_to_end(cache_key)
                    while len(self._cache) > settings.ai_embedding_cache_max_entries:
                        self._cache.popitem(last=False)
                return provider_embedding

            generated = await shared_ai_request(("embedding", cache_key), generate) if cache_enabled else await generate()
            return generated.model_copy(deep=True)

        if provider.lower() != "local":
            raise AssistantError("AI_UNAVAILABLE")

        dimension = settings.ai_embedding_dimension

        # Keeps local development and fallback search deterministic without provider credentials.
        values = [0.0] * dimension
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimension
            sign = 1 if digest[4] % 2 == 0 else -1
            values[index] += sign

        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return EmbedResponse(
            model="local-hash-embedding-v1",
            dimension=dimension,
            embedding=[round(value / norm, 6) for value in values],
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
        db_dsn, db_error = get_db_dsn()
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
    vmv.drivetrain,
    vmv.bike_type,
    vmv.engine_capacity,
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
    vmv.fuel_type, vmv.body_type, vmv.drivetrain, vmv.bike_type,
    vmv.engine_capacity, a.province, a.district;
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

            embedding_text = self.build_embedding_text(dict(vehicle))
            content_hash = hashlib.sha256(embedding_text.encode("utf-8")).hexdigest()
            identity, dimension = await self.get_embedding_identity()
            stored = await connection.fetchval('SELECT content_hash FROM vehicle_embeddings WHERE vehicle_id=$1 AND embedding_model=$2 AND embedding_dimension=$3', vehicle_id, identity, dimension)
            if stored == content_hash:
                return VehicleReindexResponse(ok=True, vehicle_id=vehicle_id, embedding_model=identity, content_hash=content_hash, message="Unchanged")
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

    async def reindex_vehicles(
        self,
        request: VehicleBatchReindexRequest,
    ) -> VehicleBatchReindexResponse:
        vehicle_ids = request.vehicle_ids[: request.limit]
        if not vehicle_ids:
            vehicle_ids = await self._load_vehicle_ids_for_reindex(
                request.limit,
                request.offset,
                include_all_statuses=request.include_all_statuses,
                status=request.status,
            )

        items = [await self.reindex_vehicle(vehicle_id) for vehicle_id in vehicle_ids]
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
        offset: int,
        include_all_statuses: bool,
        status: str | None,
    ) -> list[int]:
        db_dsn, _ = get_db_dsn()
        if asyncpg is None or not db_dsn:
            return []
        connection = await asyncpg.connect(db_dsn)
        try:
            if include_all_statuses:
                rows = await connection.fetch(
                    'SELECT id FROM "Vehicles" ORDER BY id LIMIT $1 OFFSET $2;',
                    limit, offset,
                )
            else:
                rows = await connection.fetch(
                    'SELECT id FROM "Vehicles" WHERE status = $1 ORDER BY id LIMIT $2 OFFSET $3;',
                    status or "Approved", limit, offset,
                )
        finally:
            await connection.close()
        return [int(row["id"]) for row in rows]

    @staticmethod
    def build_embedding_text(vehicle: dict[str, Any]) -> str:
        def add(parts: list[str], label: str, value: Any) -> None:
            if value is not None and str(value).strip():
                parts.append(f"{label}: {str(value).strip()}")

        vehicle_type = str(vehicle.get("vehicle_type") or "").strip().lower()
        name = " ".join(
            str(vehicle.get(key) or "").strip()
            for key in ("brand_name", "model_name", "variant_name")
            if str(vehicle.get(key) or "").strip()
        )
        parts = [name] if name else []
        type_label = {"car": "ô tô (Car)", "motorbike": "xe máy (Motorbike)",
                      "motorcycle": "xe máy (Motorbike)"}.get(vehicle_type, vehicle.get("vehicle_type"))
        add(parts, "Loại xe", type_label)
        add(parts, "Năm sản xuất", vehicle.get("year"))
        add(parts, "Số chỗ", vehicle.get("seat_count"))

        if vehicle_type in {"motorbike", "motorcycle"}:
            bike_type = vehicle.get("bike_type")
            if bike_type:
                label = motorbike_type_label(bike_type)
                add(parts, "Loại xe máy", f"{label} ({bike_type})" if label != bike_type else label)
            add(parts, "Dung tích động cơ", vehicle.get("engine_capacity"))
        else:
            transmission = vehicle.get("transmission")
            transmission_label = {"Automatic": "số tự động", "Manual": "số sàn",
                                  "CVT": "hộp số vô cấp", "DCT": "hộp số ly hợp kép"}.get(transmission)
            add(parts, "Hộp số", f"{transmission_label} ({transmission})" if transmission_label else transmission)
            add(parts, "Kiểu thân xe", vehicle.get("body_type"))
            drivetrain = vehicle.get("drivetrain")
            drivetrain_label = {"FWD": "cầu trước", "RWD": "cầu sau",
                                "AWD": "bốn bánh toàn thời gian", "4WD": "bốn bánh"}.get(drivetrain)
            add(parts, "Dẫn động", f"{drivetrain_label} ({drivetrain})" if drivetrain_label else drivetrain)

        fuel_type = vehicle.get("fuel_type")
        fuel_label = {"Gasoline": "xăng", "Diesel": "dầu", "Electric": "điện",
                      "Hybrid": "hybrid", "Plug-in Hybrid": "hybrid sạc ngoài"}.get(fuel_type)
        add(parts, "Nhiên liệu", f"{fuel_label} ({fuel_type})" if fuel_label else fuel_type)
        add(parts, "Mô tả", vehicle.get("description"))
        features = sorted(normalize_features(vehicle.get("features")), key=str.casefold)
        add(parts, "Tiện ích", ", ".join(features))
        area = ", ".join(
            str(vehicle.get(key) or "").strip()
            for key in ("district", "province")
            if str(vehicle.get(key) or "").strip()
        )
        add(parts, "Khu vực", area)
        add(parts, "Địa chỉ nhận xe", vehicle.get("address"))
        return " ".join(parts)
