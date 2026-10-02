from __future__ import annotations

import hashlib
import math
import re
from typing import Any

try:
    import asyncpg
except ModuleNotFoundError:  # pragma: no cover - keeps the service bootable before dependency install.
    asyncpg = None

from app.core.config import get_settings
from app.schemas.ai import (
    EmbedResponse,
    VehicleBatchReindexRequest,
    VehicleBatchReindexResponse,
    VehicleReindexResponse,
)
from app.services.ai_provider_service import AiProviderService
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.vehicle_ai_utils import get_db_dsn, normalize_features


class VehicleEmbeddingService:
    def __init__(
        self,
        runtime_config_service: AiRuntimeConfigService | None = None,
        provider_service: AiProviderService | None = None,
    ) -> None:
        self._runtime_config_service = runtime_config_service or AiRuntimeConfigService()
        self._provider_service = provider_service or AiProviderService()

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
        runtime_config = await self._runtime_config_service.get("embedding")
        selected_model = (
            model
            or (runtime_config.get("model") if runtime_config else None)
            or settings.ai_embedding_model
        )
        provider = str(runtime_config.get("provider") if runtime_config else settings.ai_embedding_provider)
        api_key = runtime_config.get("apiKey") if runtime_config else settings.ai_gemini_api_key
        base_url = runtime_config.get("baseUrl") if runtime_config else settings.ai_gemini_base_url
        if provider.lower() == "gemini" and api_key:
            provider_embedding = await self._provider_service.embed_with_gemini(
                text=text,
                model=selected_model,
                api_key=str(api_key),
                base_url=str(base_url),
            )
            if provider_embedding is not None:
                return provider_embedding

        if provider.lower() != "local":
            raise RuntimeError("AI_EMBEDDING_UNAVAILABLE")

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

    @staticmethod
    def build_embedding_text(vehicle: dict[str, Any]) -> str:
        features = normalize_features(vehicle.get("features"))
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
