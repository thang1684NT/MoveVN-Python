from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    import asyncpg
except ModuleNotFoundError:  # pragma: no cover - keeps the service bootable before dependency install.
    asyncpg = None

from app.core.config import get_settings
from app.schemas.ai import ParsedVehicleQuery, VehicleSearchRequest
from app.services.vehicle_ai_utils import get_db_dsn, json_safe, normalize_features


@dataclass
class SearchCandidate:
    vehicle_id: int
    vector_score: float
    vehicle: dict[str, Any]


class VehicleSearchRepository:
    async def search_candidates(
        self,
        request: VehicleSearchRequest,
        parsed: ParsedVehicleQuery,
        embedding: list[float],
        embedding_model: str,
    ) -> tuple[list[SearchCandidate], str]:
        settings = get_settings()
        if asyncpg is None:
            return [], "asyncpg_missing"
        db_dsn, db_error = get_db_dsn()
        if db_error:
            return [], db_error

        vector_literal = "[" + ",".join(str(value) for value in embedding) + "]"
        clauses = ["v.status = 'Approved'", f"ve.embedding_dimension = {len(embedding)}"]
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
            clauses.append(
                f"(1 - (ve.embedding <=> $1::vector)) >= "
                f"{add_arg(settings.ai_vector_similarity_threshold)}"
            )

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
            vehicle = json_safe(dict(row))
            vector_score = float(vehicle.pop("vector_score") or 0)
            vehicle_id = int(vehicle.pop("id"))
            vehicle["features"] = normalize_features(vehicle.get("features"))
            candidates.append(
                SearchCandidate(
                    vehicle_id=vehicle_id,
                    vector_score=vector_score,
                    vehicle=vehicle,
                )
            )

        return candidates, "pgvector"
