import uuid
from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.llm_service import estimate

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])


class EstimationRequest(BaseModel):
    transcription: str = Field(..., min_length=10, description="Meeting transcript to estimate")


class EstimationResponse(BaseModel):
    estimation: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    timestamp: str
    cache_hit: bool
    cache_level: str


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(request: EstimationRequest):
    if not request.transcription.strip():
        raise HTTPException(status_code=400, detail="Transcription cannot be empty")

    req_log = log.bind(request_id=str(uuid.uuid4()), endpoint="/api/v1/estimate")
    req_log.info("estimation_request_received", chars=len(request.transcription))

    result = await estimate(request.transcription)

    req_log.info(
        "estimation_request_completed",
        model=result.model,
        provider=result.provider,
        cache_hit=result.cache_hit,
        cache_level=result.cache_level,
        latency_ms=result.latency_ms,
    )

    return EstimationResponse(
        estimation=result.estimation,
        model=result.model,
        provider=result.provider,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        latency_ms=result.latency_ms,
        timestamp=datetime.now(timezone.utc).isoformat(),
        cache_hit=result.cache_hit,
        cache_level=result.cache_level,
    )
