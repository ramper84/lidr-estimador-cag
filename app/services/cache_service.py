import hashlib
import json
from dataclasses import dataclass

import structlog

log = structlog.get_logger()


@dataclass
class CacheEntry:
    content: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class ExactMatchCache:
    """L1 — SHA-256 hash of (transcription + model + system_prompt) → Redis."""

    def __init__(self, redis_url: str, ttl: int):
        import redis

        self._r = redis.from_url(redis_url, decode_responses=True)
        self._ttl = ttl

    def _key(
        self,
        transcription: str,
        model: str,
        system_prompt: str,
        max_tokens: int,
        thinking_budget: int | None,
    ) -> str:
        raw = json.dumps(
            {
                "transcription": transcription,
                "model": model,
                "system_prompt": system_prompt,
                "max_tokens": max_tokens,
                "thinking_budget": thinking_budget,
            },
            sort_keys=True,
        )
        return f"estimator:{hashlib.sha256(raw.encode()).hexdigest()}"

    def get(
        self,
        transcription: str,
        model: str,
        system_prompt: str,
        max_tokens: int,
        thinking_budget: int | None,
    ) -> CacheEntry | None:
        try:
            data = self._r.get(self._key(transcription, model, system_prompt, max_tokens, thinking_budget))
            if data:
                return CacheEntry(**json.loads(data))
        except Exception as e:
            log.warning("redis_get_failed", error=str(e))
        return None

    def set(
        self,
        transcription: str,
        model: str,
        system_prompt: str,
        max_tokens: int,
        thinking_budget: int | None,
        entry: CacheEntry,
    ) -> None:
        try:
            self._r.setex(
                self._key(transcription, model, system_prompt, max_tokens, thinking_budget),
                self._ttl,
                json.dumps(entry.__dict__),
            )
        except Exception as e:
            log.warning("redis_set_failed", error=str(e))


def _context_key(model: str, system_prompt: str, max_tokens: int, thinking_budget: int | None) -> str:
    """Hash of the generation context (everything but the user text itself)."""
    raw = json.dumps(
        {
            "model": model,
            "system_prompt": system_prompt,
            "max_tokens": max_tokens,
            "thinking_budget": thinking_budget,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


class SemanticCache:
    """L2 — cosine similarity over OpenAI embeddings, stored in memory.

    Entries are bucketed by generation context (model, system prompt, max_tokens,
    thinking_budget) so a semantic match can never cross prompt versions or
    generation params — only rephrasings of the same request under the same
    context are considered.
    """

    def __init__(self, threshold: float, openai_api_key: str):
        self._threshold = threshold
        self._api_key = openai_api_key
        self._entries: list[tuple[str, list[float], CacheEntry]] = []

    def _embed(self, text: str) -> list[float]:
        from openai import OpenAI

        resp = OpenAI(api_key=self._api_key).embeddings.create(
            model="text-embedding-3-small",
            input=text,
        )
        return resp.data[0].embedding

    @staticmethod
    def _cosine_sim(a: list[float], b: list[float]) -> float:
        import numpy as np

        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def lookup(
        self,
        transcription: str,
        model: str,
        system_prompt: str,
        max_tokens: int,
        thinking_budget: int | None,
    ) -> CacheEntry | None:
        context_key = _context_key(model, system_prompt, max_tokens, thinking_budget)
        candidates = [(vec, entry) for key, vec, entry in self._entries if key == context_key]
        if not candidates:
            return None
        try:
            vec = self._embed(transcription)
            best_score, best_entry = 0.0, None
            for stored_vec, entry in candidates:
                score = self._cosine_sim(vec, stored_vec)
                if score > best_score:
                    best_score, best_entry = score, entry
            if best_score >= self._threshold:
                return best_entry
        except Exception:
            pass
        return None

    def store(
        self,
        transcription: str,
        model: str,
        system_prompt: str,
        max_tokens: int,
        thinking_budget: int | None,
        entry: CacheEntry,
    ) -> None:
        try:
            context_key = _context_key(model, system_prompt, max_tokens, thinking_budget)
            self._entries.append((context_key, self._embed(transcription), entry))
        except Exception:
            pass


class MultiLevelCache:
    """L1 (exact) → L2 (semantic) → LLM.

    On a semantic hit the entry is promoted to L1 so the next identical
    query resolves without an embedding round-trip.
    """

    def __init__(self, redis_url: str, ttl: int, threshold: float, openai_api_key: str):
        self._l1 = ExactMatchCache(redis_url, ttl)
        self._l2 = SemanticCache(threshold, openai_api_key)

    def get(
        self,
        transcription: str,
        model: str,
        system_prompt: str,
        max_tokens: int,
        thinking_budget: int | None,
    ) -> tuple[CacheEntry | None, str]:
        """Return ``(entry, level)`` where level is ``'exact'``, ``'semantic'``, or ``''``."""
        entry = self._l1.get(transcription, model, system_prompt, max_tokens, thinking_budget)
        if entry:
            return entry, "exact"

        entry = self._l2.lookup(transcription, model, system_prompt, max_tokens, thinking_budget)
        if entry:
            self._l1.set(transcription, model, system_prompt, max_tokens, thinking_budget, entry)
            return entry, "semantic"

        return None, ""

    def set(
        self,
        transcription: str,
        model: str,
        system_prompt: str,
        max_tokens: int,
        thinking_budget: int | None,
        entry: CacheEntry,
    ) -> None:
        """Store in both L1 and L2."""
        self._l1.set(transcription, model, system_prompt, max_tokens, thinking_budget, entry)
        self._l2.store(transcription, model, system_prompt, max_tokens, thinking_budget, entry)
