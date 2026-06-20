import hashlib
import json

import structlog

from app.schemas import EstimationRequest, EstimationResult

log = structlog.get_logger()


def build_bucket_key(request: EstimationRequest, version: str) -> str:
    return ":".join([
        version,
        request.project_type.value,
        request.detail_level.value,
        request.output_format.value,
    ])


def embed_description(text: str, openai_api_key: str) -> list[float]:
    from openai import OpenAI
    resp = OpenAI(api_key=openai_api_key).embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return resp.data[0].embedding


def _make_passthrough_vectorizer():
    """Build a minimal redisvl vectorizer that never calls an embedding API.

    SemanticCache requires a BaseVectorizer for schema initialization (to know
    vector dims). We compute embeddings ourselves and pass them via vector=
    to check() and store(), so this stub is only used to supply dims=1536.
    """
    from redisvl.utils.vectorize.base import BaseVectorizer

    class _PassthroughVectorizer(BaseVectorizer):
        model: str = "text-embedding-3-small"
        dims: int = 1536

        def _embed(self, text="", content="", **kwargs) -> list[float]:
            raise NotImplementedError("Use pre-computed vectors via vector= parameter")

        def _embed_many(self, contents=None, texts=None, **kwargs) -> list[list[float]]:
            raise NotImplementedError("Use pre-computed vectors via vector= parameter")

    return _PassthroughVectorizer()


class ExactMatchCache:
    """L1 — SHA-256 of (description + bucket) → Redis. Stores EstimationResult JSON."""

    def __init__(self, redis_url: str, ttl: int):
        import redis
        self._r = redis.from_url(redis_url, decode_responses=True)
        self._ttl = ttl

    def _key(self, description: str, bucket: str) -> str:
        raw = json.dumps({"description": description, "bucket": bucket}, sort_keys=True)
        return f"estimator:l1:{hashlib.sha256(raw.encode()).hexdigest()}"

    def get(self, description: str, bucket: str) -> EstimationResult | None:
        try:
            data = self._r.get(self._key(description, bucket))
            if data:
                return EstimationResult.model_validate_json(data)
        except Exception as e:
            log.warning("redis_get_failed", error=str(e))
        return None

    def set(self, description: str, bucket: str, result: EstimationResult) -> None:
        try:
            self._r.setex(
                self._key(description, bucket),
                self._ttl,
                result.model_dump_json(),
            )
        except Exception as e:
            log.warning("redis_set_failed", error=str(e))


class RedisVLSemanticCache:
    """L2 — cosine similarity via redisvl SemanticCache, backed by Redis Stack.

    Embeddings are computed once externally and passed as pre-computed vectors
    to both check() and store() to avoid double-embedding on a cache miss.

    SemanticCache is built lazily on first use so that app startup succeeds
    even when Redis Stack is not yet available.
    """

    def __init__(self, redis_url: str, ttl: int, threshold: float):
        self._redis_url = redis_url
        self._ttl = ttl
        self._distance_threshold = round(1.0 - threshold, 4)
        self._cache = None  # built lazily on first use

    def _get_cache(self):
        if self._cache is None:
            from redisvl.extensions.cache.llm import SemanticCache

            self._cache = SemanticCache(
                name="estimator_semantic",
                redis_url=self._redis_url,
                distance_threshold=self._distance_threshold,
                ttl=self._ttl,
                vectorizer=_make_passthrough_vectorizer(),
                filterable_fields=[{"name": "bucket", "type": "tag"}],
            )
        return self._cache

    def lookup(
        self, embedding: list[float], bucket: str
    ) -> tuple[EstimationResult | None, float]:
        try:
            from redisvl.query.filter import Tag

            hits = self._get_cache().check(
                vector=embedding,
                filter_expression=Tag("bucket") == bucket,
                num_results=1,
            )
            if hits:
                score = round(1.0 - float(hits[0].get("vector_distance", 1.0)), 4)
                log.debug("semantic_cache_lookup", bucket=bucket, score=score, hit=True)
                return EstimationResult.model_validate_json(hits[0]["response"]), score
            log.debug("semantic_cache_lookup", bucket=bucket, hit=False)
        except Exception as e:
            log.warning("semantic_cache_lookup_failed", error=str(e))
        return None, 0.0

    def store(
        self, description: str, embedding: list[float], bucket: str, result: EstimationResult
    ) -> None:
        try:
            self._get_cache().store(
                prompt=description,
                response=result.model_dump_json(),
                vector=embedding,
                filters={"bucket": bucket},
            )
        except Exception as e:
            log.warning("semantic_cache_store_failed", error=str(e))


class MultiLevelCache:
    """L1 (exact Redis) → L2 (redisvl semantic) → LLM.

    get() returns (result, level, embedding) where embedding is:
    - None on an L1 hit (no embedding was needed)
    - The computed vector on an L2 hit or full miss (caller reuses it for set())
    """

    def __init__(
        self, redis_url: str, ttl: int, threshold: float, openai_api_key: str
    ):
        self._l1 = ExactMatchCache(redis_url, ttl)
        self._l2 = RedisVLSemanticCache(redis_url, ttl, threshold)
        self._openai_api_key = openai_api_key

    def get(
        self, description: str, bucket: str
    ) -> tuple[EstimationResult | None, str, list[float] | None]:
        # L1 — no embedding needed
        result = self._l1.get(description, bucket)
        if result:
            return result, "exact", None

        # L2 — embed once, return vector for reuse in set()
        try:
            embedding = embed_description(description, self._openai_api_key)
        except Exception as e:
            log.warning("embed_failed", error=str(e))
            return None, "", None

        result, score = self._l2.lookup(embedding, bucket)
        if result:
            log.info("cache_hit", level="semantic", bucket=bucket, score=score)
            self._l1.set(description, bucket, result)
            return result, "semantic", embedding

        return None, "", embedding

    def set(
        self,
        description: str,
        bucket: str,
        result: EstimationResult,
        embedding: list[float] | None,
    ) -> None:
        self._l1.set(description, bucket, result)

        if embedding is None:
            # L1 hit path: embedding was never computed, compute now for L2
            try:
                embedding = embed_description(description, self._openai_api_key)
            except Exception as e:
                log.warning("embed_failed_on_store", error=str(e))
                return

        self._l2.store(description, embedding, bucket, result)


def build_cache(
    redis_url: str, ttl: int, threshold: float, openai_api_key: str
) -> MultiLevelCache:
    return MultiLevelCache(
        redis_url=redis_url,
        ttl=ttl,
        threshold=threshold,
        openai_api_key=openai_api_key,
    )
