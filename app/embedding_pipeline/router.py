"""HTTP layer for the embedding pipeline.

Thin router: orchestrates chunker -> embedder -> response assembly and maps
failures to status codes. No business logic lives here.

Chunker and embedder are built once as module-level singletons (same pattern
as the LiteLLM Router in services/llm_service.py) rather than via FastAPI's
Depends() DI system, which this codebase doesn't otherwise use.
"""

import structlog
from fastapi import APIRouter, HTTPException
from openai import OpenAI

from app.config import settings
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder, estimated_cost_usd
from app.embedding_pipeline.schemas import IngestRequest, IngestResponse, IngestStats

log = structlog.get_logger()

router = APIRouter(prefix="/embeddings", tags=["embeddings"])

_chunker = JSONStructuralChunker()


def _build_embedder() -> OpenAIEmbedder | None:
    """None when no OPENAI_API_KEY is configured — this app can run with only
    an Anthropic key for the main estimation flow, but embeddings always need
    OpenAI. The endpoint maps that to a 500 rather than failing app startup.
    """
    if not settings.openai_api_key:
        return None
    return OpenAIEmbedder(client=OpenAI(api_key=settings.openai_api_key))


_embedder = _build_embedder()


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    """Chunk the budgets, embed every chunk, and return vectors + stats."""
    if _embedder is None:
        log.error("embeddings_ingest_failed", reason="embedder_unavailable")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")

    chunks = _chunker.chunk(request.budgets)
    log.info(
        "embeddings_ingest_received",
        total_budgets=len(request.budgets),
        total_chunks=len(chunks),
    )

    try:
        embedded = _embedder.embed_many(chunks)
    except Exception as exc:  # noqa: BLE001 — any embedding-API failure becomes a 500.
        log.error(
            "embeddings_ingest_failed",
            reason="embedding_api_error",
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise HTTPException(status_code=500, detail="Failed to generate embeddings.") from exc

    total_tokens = sum(chunk.token_count for chunk in embedded)
    stats = IngestStats(
        total_budgets=len(request.budgets),
        total_chunks=len(embedded),
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd(total_tokens),
    )
    log.info("embeddings_ingest_done", **stats.model_dump())
    return IngestResponse(chunks=embedded, stats=stats)
