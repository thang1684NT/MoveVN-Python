import asyncio
import hashlib
import logging
import re
import time

import asyncpg

from app.schemas.assistant import RetrievalHit
from app.services.vehicle_ai_utils import get_db_dsn
from app.services.vehicle_embedding_service import VehicleEmbeddingService
from app.services.policy_query import policy_terms
from app.services.assistant_knowledge import knowledge_topic

logger = logging.getLogger(__name__)

EMBED_CACHE_MAX = 256
EMBED_CACHE_TTL_SECONDS = 6 * 3600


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
    # Class-level state: the API constructs one instance per request, so any cache
    # must live on the class. Embeddings are deterministic per query, so caching
    # them skips the external embedding API for repeated policy questions while
    # the DB vector search still runs against current chunks on every call.
    _embedding_cache: dict = {}
    _pool = None
    _pool_lock: asyncio.Lock | None = None

    def __init__(self, embedding=None):
        self.embedding = embedding or VehicleEmbeddingService()

    async def _embed_cached(self, query):
        key = hashlib.sha256(re.sub(r"\s+", " ", query.strip().lower()).encode()).hexdigest()
        cached = self._embedding_cache.get(key)
        if cached and time.monotonic() - cached[1] < EMBED_CACHE_TTL_SECONDS:
            # Touch the entry so the dict insertion order acts as an LRU queue.
            self._embedding_cache.pop(key, None)
            self._embedding_cache[key] = cached
            return cached[0]
        embedded = await self.embedding.embed(query)
        self._embedding_cache[key] = (embedded, time.monotonic())
        while len(self._embedding_cache) > EMBED_CACHE_MAX:
            self._embedding_cache.pop(next(iter(self._embedding_cache)), None)
        return embedded

    @classmethod
    async def _acquire_connection(cls):
        dsn, error = get_db_dsn()
        if error:
            raise RuntimeError("AI_RETRIEVAL_UNAVAILABLE")
        try:
            if cls._pool_lock is None:
                cls._pool_lock = asyncio.Lock()
            async with cls._pool_lock:
                if cls._pool is None or cls._pool.is_closing():
                    cls._pool = await asyncpg.create_pool(
                        dsn, min_size=1, max_size=4, timeout=5,
                        max_inactive_connection_lifetime=120)
                pool = cls._pool
            try:
                connection = await asyncio.wait_for(pool.acquire(), timeout=5)
            except asyncio.TimeoutError:
                connection = await asyncpg.connect(dsn)
                return None, connection
            return pool, connection
        except Exception as exc:
            logger.info("Policy DB pool unavailable type=%s", type(exc).__name__)
            return None, await asyncpg.connect(dsn)

    @staticmethod
    async def _release(pool, connection):
        if pool is None:
            await connection.close()
        else:
            await pool.release(connection)

    async def retrieve(self, query, limit):
        pool, connection = await self._acquire_connection()
        try:
            terms = policy_terms(query)
            rows = await connection.fetch('SELECT id, version, title, content FROM "CmsPages" WHERE is_active = true AND status = $1', "PUBLISHED")
            from app.services.assistant_service import AssistantService
            normalize = AssistantService._normalize
            candidates = {}
            requested_topic = knowledge_topic(query)
            for row in rows:
                for excerpt in chunks(row["content"]):
                    score = sum(term in normalize(excerpt + " " + row["title"]) for term in terms)
                    if requested_topic and knowledge_topic(row["title"]) == requested_topic:
                        score += 20
                    if score:
                        candidates[(row["id"], row["version"], excerpt)] = float(score)
            mode = "keyword"
            try:
                async with asyncio.timeout(5):
                    embedded = await self._embed_cached(query)
                    if embedded.model.startswith("local-hash"):
                        raise RuntimeError("AI_EMBEDDING_UNAVAILABLE")
                    vector = "[" + ",".join(map(str, embedded.embedding)) + "]"
                    matches = await connection.fetch('''
                        WITH compatible AS MATERIALIZED (
                          SELECT c.* FROM assistant_policy_chunks c JOIN "CmsPages" p ON p.id=c.page_id
                           WHERE p.is_active AND p.status='PUBLISHED' AND p.version=c.version AND c.embedding_model=$1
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
            await self._release(pool, connection)

    async def sync(self, after_id=0):
        pool, connection = await self._acquire_connection()
        try:
            rows = await connection.fetch('SELECT id,version,content FROM "CmsPages" WHERE id>$1 AND is_active AND status=$2 ORDER BY id LIMIT 1', after_id, "PUBLISHED")
            for row in rows:
                await self._index_page_row(connection, row)
            await connection.execute("DELETE FROM assistant_policy_chunks c WHERE NOT EXISTS (SELECT 1 FROM \"CmsPages\" p WHERE p.id=c.page_id AND p.is_active AND p.status='PUBLISHED' AND p.version=c.version)")
            return {"nextId": rows[-1]["id"] if rows else None}
        finally:
            await self._release(pool, connection)

    async def sync_page(self, page_id):
        """Index one active, published CMS page for the manual admin action."""
        pool, connection = await self._acquire_connection()
        try:
            rows = await connection.fetch(
                'SELECT id,version,content FROM "CmsPages" WHERE id=$1 AND is_active AND status=$2',
                page_id, "PUBLISHED")
            if not rows:
                # A page may have been unpublished after the admin queued the job.
                await connection.execute('DELETE FROM assistant_policy_chunks WHERE page_id=$1', page_id)
                return {"pageId": page_id, "indexed": False, "updated": False}
            updated = await self._index_page_row(connection, rows[0])
            return {"pageId": page_id, "indexed": True, "updated": updated}
        finally:
            await self._release(pool, connection)

    async def _index_page_row(self, connection, row):
        digest = hashlib.sha256(row["content"].encode()).hexdigest()
        model, dimension = await self.embedding.get_embedding_identity()
        if model.startswith("local-hash"):
            raise RuntimeError("AI_EMBEDDING_UNAVAILABLE")
        stored = await connection.fetchval(
            'SELECT content_hash FROM assistant_policy_chunks WHERE page_id=$1 AND version=$2 AND embedding_model=$3 AND embedding_dimension=$4 LIMIT 1',
            row["id"], row["version"], model, dimension)
        if stored == digest:
            return False
        values = []
        for number, excerpt in enumerate(chunks(row["content"])):
            embedded = await self.embedding.embed(excerpt)
            if embedded.model != model or embedded.dimension != dimension:
                raise RuntimeError("AI_EMBEDDING_CHANGED")
            values.append((row["id"], row["version"], number, digest, excerpt, embedded.model, embedded.dimension,
                           "[" + ",".join(map(str, embedded.embedding)) + "]"))
        async with connection.transaction():
            await connection.execute('DELETE FROM assistant_policy_chunks WHERE page_id=$1 AND embedding_model=$2', row["id"], model)
            if values:
                await connection.executemany('INSERT INTO assistant_policy_chunks VALUES ($1,$2,$3,$4,$5,$6,$7,$8::vector)', values)
        return True
