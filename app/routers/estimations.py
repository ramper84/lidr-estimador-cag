import asyncio
import json
import uuid
from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.services.llm_service import StreamResult, estimate, stream_estimate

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


@router.post("/estimate/stream")
async def stream_estimation(request: EstimationRequest):
    if not request.transcription.strip():
        raise HTTPException(status_code=400, detail="Transcription cannot be empty")

    req_log = log.bind(request_id=str(uuid.uuid4()), endpoint="/api/v1/estimate/stream")
    req_log.info("stream_request_received", chars=len(request.transcription))

    async def event_generator():
        stream_result = StreamResult()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _produce():
            try:
                for chunk in stream_estimate(request.transcription, stream_result):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, f"\x00ERROR:{e}")
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, _produce)

        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            if isinstance(chunk, str) and chunk.startswith("\x00ERROR:"):
                yield {"event": "error", "data": chunk[7:]}
                return
            yield {"data": chunk}

        meta = {
            "model": stream_result.model,
            "provider": stream_result.provider,
            "input_tokens": stream_result.input_tokens,
            "output_tokens": stream_result.output_tokens,
            "estimated_cost_usd": stream_result.estimated_cost_usd,
            "latency_ms": stream_result.latency_ms,
            "cache_hit": stream_result.cache_hit,
            "cache_level": stream_result.cache_level,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        req_log.info("stream_request_completed", **{k: v for k, v in meta.items() if k != "timestamp"})
        yield {"event": "meta", "data": json.dumps(meta)}

    return EventSourceResponse(event_generator())
