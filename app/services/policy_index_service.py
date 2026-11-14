import asyncio
import hashlib
import logging
import re

import asyncpg

from app.schemas.assistant import RetrievalHit
from app.services.vehicle_ai_utils import get_db_dsn
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.assistant_budget import remaining_seconds, within_budget
from app.services.assistant_policy import eligible_policies, assert_no_policy_conflicts, hit_metadata
from app.services.ai_task_executor import AssistantError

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
                # Tables/unpunctuated clauses must never disappear from the knowledge base.
                for start in range(0, len(sentence), 4000):
                    excerpt = sentence[start:start + 4000]
                    if excerpt.strip():
                        yield excerpt


async def close_connection(connection):
    try:
        async with asyncio.timeout(remaining_seconds(0.25)):
            await connection.close()
    except (AssistantError, TimeoutError):
        connection.terminate()


class PolicyIndexService:
    def __init__(self, embedding=None):
        self.embedding = embedding or VehicleEmbeddingService()

    @within_budget(6)
    async def retrieve(self, query, limit):
        dsn, error = get_db_dsn()
        if error:
            raise RuntimeError("AI_RETRIEVAL_UNAVAILABLE")
        connection = await asyncpg.connect(dsn, timeout=remaining_seconds(1))
        try:
            terms = [word for word in re.findall(r"\w+", query.lower()) if len(word) > 1][:20]
            # JSON access permits a reader-first rollout before optional V3 columns exist.
            rows = await connection.fetch('''SELECT p.id, p.version, p.title, p.content, p.is_active,
                COALESCE(to_jsonb(p)->>'status', 'PUBLISHED') AS status,
                to_jsonb(p)->>'policy_key' AS policy_key, to_jsonb(p)->>'policy_scope' AS policy_scope,
                to_jsonb(p)->>'effective_from_utc' AS effective_from_utc,
                to_jsonb(p)->>'effective_to_utc' AS effective_to_utc,
                to_jsonb(p)->>'supersedes_page_id' AS supersedes_page_id,
                to_jsonb(p)->>'content_hash' AS content_hash
                FROM "CmsPages" p WHERE p.is_active''', timeout=remaining_seconds(2))
            documents = []
            for row in rows:
                doc = dict(row)
                if doc.get("supersedes_page_id") is not None:
                    doc["supersedes_page_id"] = int(doc["supersedes_page_id"])
                documents.append(doc)
            documents = eligible_policies(documents)
            by_id = {doc["id"]: doc for doc in documents}
            ordinals = {doc["id"]: {excerpt: number for number, excerpt in enumerate(chunks(doc["content"]))} for doc in documents}
            from app.services.assistant_service import AssistantService
            normalize = AssistantService._normalize
            terms = [normalize(t) for t in terms if normalize(t) not in {"toi", "ban", "can", "gi", "co", "va", "la", "cho"}]
            candidates = {}
            for row in documents:
                for excerpt in chunks(row["content"]):
                    score = sum(term in normalize(excerpt + " " + row["title"]) for term in terms)
                    if score:
                        candidates[(row["id"], row["version"], excerpt)] = float(score)
            mode = "keyword"
            try:
                async with asyncio.timeout(remaining_seconds(3)):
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
                        ''', embedded.model, embedded.dimension, vector, timeout=remaining_seconds(2))
                    for row in matches:
                        doc = by_id.get(row["page_id"])
                        if doc and doc["version"] == row["version"] and row["excerpt"] in doc["content"] and row["score"] > 0.3:
                            key = (row["page_id"], row["version"], row["excerpt"])
                            candidates[key] = candidates.get(key, 0) + row["score"] * 3
                    mode = "hybrid" if matches else "keyword"
            except Exception as exc:
                logger.info("Policy semantic retrieval unavailable type=%s", type(exc).__name__)
            assert_no_policy_conflicts(documents, {key[0] for key in candidates})
            selected = sorted(candidates, key=candidates.get, reverse=True)[:limit]
            logger.info("Policy retrieval mode=%s hits=%d", mode, len(selected))
            return [RetrievalHit(id=k[0], version=k[1], excerpt=k[2], **hit_metadata(by_id[k[0]], k[2], ordinals[k[0]].get(k[2], 0))) for k in selected]
        finally:
            await close_connection(connection)

    @within_budget(60)
    async def sync(self, after_id=0):
        dsn, error = get_db_dsn()
        if error:
            raise RuntimeError("AI_RETRIEVAL_UNAVAILABLE")
        connection = await asyncpg.connect(dsn, timeout=remaining_seconds(1))
        try:
            rows = await connection.fetch('''SELECT p.id,p.version,p.content FROM "CmsPages" p
                WHERE p.id>$1 AND p.is_active AND COALESCE(to_jsonb(p)->>'status','PUBLISHED')='PUBLISHED'
                ORDER BY p.id LIMIT 1''', after_id, timeout=remaining_seconds(2))
            for row in rows:
                digest = hashlib.sha256(row["content"].encode()).hexdigest()
                model, dimension = await self.embedding.get_embedding_identity()
                if model.startswith("local-hash"):
                    raise RuntimeError("AI_EMBEDDING_UNAVAILABLE")
                stored = await connection.fetchval('SELECT content_hash FROM assistant_policy_chunks WHERE page_id=$1 AND version=$2 AND embedding_model=$3 AND embedding_dimension=$4 LIMIT 1', row["id"], row["version"], model, dimension)
                excerpts = list(chunks(row["content"]))
                rebuild = stored != digest
                if not rebuild and any(len(clause) > 4000 for clause in re.split(r"(?<=[.!?])\s+", row["content"])):
                    # An old index may have the same page hash while omitting long clauses.
                    count = await connection.fetchval('''SELECT count(*) FROM assistant_policy_chunks
                        WHERE page_id=$1 AND version=$2 AND embedding_model=$3 AND embedding_dimension=$4''',
                        row["id"], row["version"], model, dimension, timeout=remaining_seconds(2))
                    rebuild = count != len(excerpts)
                if rebuild:
                    values = []
                    for number, excerpt in enumerate(excerpts):
                        embedded = await self.embedding.embed(excerpt)
                        if embedded.model != model or embedded.dimension != dimension:
                            raise RuntimeError("AI_EMBEDDING_CHANGED")
                        values.append((row["id"], row["version"], number, digest, excerpt, embedded.model, embedded.dimension,
                                       "[" + ",".join(map(str, embedded.embedding)) + "]"))
                    async with connection.transaction():
                        await connection.execute('DELETE FROM assistant_policy_chunks WHERE page_id=$1 AND embedding_model=$2', row["id"], model)
                        await connection.executemany('INSERT INTO assistant_policy_chunks VALUES ($1,$2,$3,$4,$5,$6,$7,$8::vector)', values)
            await connection.execute('''DELETE FROM assistant_policy_chunks c WHERE NOT EXISTS
                (SELECT 1 FROM "CmsPages" p WHERE p.id=c.page_id AND p.is_active AND p.version=c.version
                AND COALESCE(to_jsonb(p)->>'status','PUBLISHED')='PUBLISHED')''')
            return {"nextId": rows[-1]["id"] if rows else None}
        finally:
            await close_connection(connection)
