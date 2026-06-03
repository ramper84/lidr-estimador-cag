from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.llm_service import estimate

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


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(request: EstimationRequest):
    if not request.transcription.strip():
        raise HTTPException(status_code=400, detail="Transcription cannot be empty")

    result = await estimate(request.transcription)

    return EstimationResponse(
        estimation=result.estimation,
        model=result.model,
        provider=result.provider,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        latency_ms=result.latency_ms,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
