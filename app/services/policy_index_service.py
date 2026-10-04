import asyncio
import hashlib
import logging
import re

import asyncpg

from app.schemas.assistant import RetrievalHit
from app.services.vehicle_ai_utils import get_db_dsn
from app.services.vehicle_embedding_service import VehicleEmbeddingService

logger = logging.getLogger(__name__)


def chunks(content):
    # Exact substrings remain verifiable by the C# source validator.
    for paragraph in re.split(r"(?<=\n)\s*\n", content):
        paragraph = paragraph.strip()
        if not paragraph.strip():
            continue
        if len(paragraph) <= 4000:
            yield paragraph
        else:
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
                if sentence.strip() and len(sentence) <= 4000:
                    yield sentence


class PolicyIndexService:
    def __init__(self, embedding=None):
        self.embedding = embedding or VehicleEmbeddingService()

    async def retrieve(self, query, limit):
        dsn, error = get_db_dsn()
        if error:
            raise RuntimeError("AI_RETRIEVAL_UNAVAILABLE")
        connection = await asyncpg.connect(dsn)
        try:
            terms = [word for word in re.findall(r"\w+", query.lower()) if len(word) > 1][:20]
            rows = await connection.fetch('SELECT id, version, title, content FROM "CmsPages" WHERE is_active = true')
            from app.services.assistant_service import AssistantService
            normalize = AssistantService._normalize
            terms = [normalize(t) for t in terms if normalize(t) not in {"toi", "ban", "can", "gi", "co", "va", "la", "cho"}]
            candidates = {}
            for row in rows:
                for excerpt in chunks(row["content"]):
                    score = sum(term in normalize(excerpt + " " + row["title"]) for term in terms)
                    if score:
                        candidates[(row["id"], row["version"], excerpt)] = float(score)
            mode = "keyword"
            try:
                async with asyncio.timeout(5):
                    embedded = await self.embedding.embed(query)
                    if embedded.model.startswith("local-hash"):
                        raise RuntimeError("AI_EMBEDDING_UNAVAILABLE")
                    vector = "[" + ",".join(map(str, embedded.embedding)) + "]"
                    matches = await connection.fetch('''
                        WITH compatible AS MATERIALIZED (
                          SELECT c.* FROM assistant_policy_chunks c JOIN "CmsPages" p ON p.id=c.page_id
                          WHERE p.is_active AND p.version=c.version AND c.embedding_model=$1
                            AND c.embedding_dimension=$2 AND position(c.excerpt in p.content)>0)
                        SELECT page_id,version,excerpt,1-(embedding <=> $3::vector) AS score
                        FROM compatible ORDER BY embedding <=> $3::vector LIMIT 12
                        ''', embedded.model, embedded.dimension, vector)
                    for row in matches:
                        if row["score"] > 0.3:
                            key = (row["page_id"], row["version"], row["excerpt"])
                            candidates[key] = candidates.get(key, 0) + row["score"] * 3
                    mode = "hybrid" if matches else "keyword"
            except Exception as exc:
                logger.info("Policy semantic retrieval unavailable type=%s", type(exc).__name__)
            selected = sorted(candidates, key=candidates.get, reverse=True)[:limit]
            logger.info("Policy retrieval mode=%s hits=%d", mode, len(selected))
            return [RetrievalHit(id=k[0], version=k[1], excerpt=k[2]) for k in selected]
        finally:
            await connection.close()

    async def sync(self, after_id=0):
        dsn, error = get_db_dsn()
        if error:
            raise RuntimeError("AI_RETRIEVAL_UNAVAILABLE")
        connection = await asyncpg.connect(dsn)
        try:
            rows = await connection.fetch('SELECT id,version,content FROM "CmsPages" WHERE id>$1 AND is_active ORDER BY id LIMIT 1', after_id)
            for row in rows:
                digest = hashlib.sha256(row["content"].encode()).hexdigest()
                model, dimension = await self.embedding.get_embedding_identity()
                if model.startswith("local-hash"):
                    raise RuntimeError("AI_EMBEDDING_UNAVAILABLE")
                stored = await connection.fetchval('SELECT content_hash FROM assistant_policy_chunks WHERE page_id=$1 AND version=$2 AND embedding_model=$3 AND embedding_dimension=$4 LIMIT 1', row["id"], row["version"], model, dimension)
                if stored != digest:
                    values = []
                    for number, excerpt in enumerate(chunks(row["content"])):
                        embedded = await self.embedding.embed(excerpt)
                        if embedded.model != model or embedded.dimension != dimension:
                            raise RuntimeError("AI_EMBEDDING_CHANGED")
                        values.append((row["id"], row["version"], number, digest, excerpt, embedded.model, embedded.dimension,
                                       "[" + ",".join(map(str, embedded.embedding)) + "]"))
                    async with connection.transaction():
                        await connection.execute('DELETE FROM assistant_policy_chunks WHERE page_id=$1 AND embedding_model=$2', row["id"], model)
                        await connection.executemany('INSERT INTO assistant_policy_chunks VALUES ($1,$2,$3,$4,$5,$6,$7,$8::vector)', values)
            await connection.execute('DELETE FROM assistant_policy_chunks c WHERE NOT EXISTS (SELECT 1 FROM "CmsPages" p WHERE p.id=c.page_id AND p.is_active AND p.version=c.version)')
            return {"nextId": rows[-1]["id"] if rows else None}
        finally:
            await connection.close()
