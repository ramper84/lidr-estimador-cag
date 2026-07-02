import asyncio
import json
import uuid
from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, HTTPException, Query
from jinja2 import TemplateNotFound
from sse_starlette.sse import EventSourceResponse

from app.config import settings
from app.guardrails import GuardrailsError, check_input
from app.guardrails import output as output_guardrails
from app.routers._common import _parse_result
from app.schemas import EstimationRequest, EstimationResponse, _OUT_OF_SCOPE_PREFIX
from app.services.cache_service import MultiLevelCache, build_bucket_key, build_cache
from app.services.llm_service import StreamResult, estimate, stream_estimate

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])

_cache: MultiLevelCache | None = (
    build_cache(
        redis_url=settings.redis_url,
        ttl=settings.cache_ttl,
        threshold=settings.semantic_threshold,
        openai_api_key=settings.openai_api_key,
    )
    if settings.cache_enabled
    else None
)



@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(
    request: EstimationRequest,
    prompt_version: str = Query(default="v1", description="Prompt template version, e.g. 'v1' or 'v2'"),
):
    req_log = log.bind(request_id=str(uuid.uuid4()), endpoint="/api/v1/estimate")
    req_log.info(
        "estimation_request_received",
        chars=len(request.description),
        project_type=request.project_type.value,
        detail_level=request.detail_level.value,
        output_format=request.output_format.value,
        prompt_version=prompt_version,
    )

    try:
        await asyncio.to_thread(check_input, request.description)
    except GuardrailsError as e:
        req_log.warning("input_blocked", reasons=e.reasons)
        raise HTTPException(status_code=400, detail={"error": "input_blocked", "reasons": e.reasons})

    # Cache lookup — after guardrails, before LLM
    cache_result: EstimationResult | None = None
    cache_level = ""
    embedding: list[float] | None = None
    bucket = ""

    if _cache:
        bucket = build_bucket_key(request, prompt_version)
        cache_result, cache_level, embedding = await asyncio.to_thread(
            _cache.get, request.description, bucket
        )

    if cache_result is not None:
        req_log.info(
            "estimation_request_completed",
            cache_hit=True,
            cache_level=cache_level,
        )
        return EstimationResponse(
            result=cache_result,
            prompt_version=prompt_version,
            cached=True,
        )

    # LLM call
    try:
        llm_result = await estimate(request, version=prompt_version)
    except TemplateNotFound:
        raise HTTPException(status_code=400, detail=f"Unknown prompt_version: {prompt_version}")

    try:
        parsed = _parse_result(llm_result.estimation)
    except (ValueError, Exception) as e:
        req_log.error("estimation_parse_failed", error=str(e))
        raise HTTPException(status_code=502, detail=f"LLM returned invalid estimation JSON: {e}")

    # Confidence-based premium fallback — only for valid, complex estimates
    premium_fallback_used = False
    premium_model_used: str | None = None
    _is_out_of_scope = (
        parsed.confidence_pct == 0
        or parsed.summary.startswith(_OUT_OF_SCOPE_PREFIX)
    )
    _is_complex = parsed.total_cost_usd >= settings.llm_premium_min_cost_usd
    if (
        settings.llm_premium_fallback_enabled
        and parsed.confidence_pct < settings.llm_confidence_threshold
        and not _is_out_of_scope
        and _is_complex
    ):
        _premium = (
            settings.llm_premium_model_anthropic
            if llm_result.provider == "anthropic"
            else settings.llm_premium_model_openai
        )
        req_log.warning(
            "confidence_fallback_triggered",
            confidence_pct=parsed.confidence_pct,
            threshold=settings.llm_confidence_threshold,
            premium_model=_premium,
            estimated_cost_usd=parsed.total_cost_usd,
        )
        try:
            premium_llm = await estimate(
                request, version=prompt_version, model_override=_premium
            )
            parsed = _parse_result(premium_llm.estimation)
            premium_fallback_used = True
            premium_model_used = _premium
        except Exception as e:
            req_log.warning("confidence_fallback_failed", error=str(e))
    elif parsed.confidence_pct < settings.llm_confidence_threshold:
        req_log.debug(
            "confidence_fallback_skipped",
            reason="out_of_scope" if _is_out_of_scope else "low_cost",
            confidence_pct=parsed.confidence_pct,
            estimated_cost_usd=parsed.total_cost_usd,
        )

    warnings = output_guardrails.check(parsed, request)

    # Cache write — only after successful parse and output guardrails
    if _cache:
        await asyncio.to_thread(_cache.set, request.description, bucket, parsed, embedding)

    req_log.info(
        "estimation_request_completed",
        model=llm_result.model,
        provider=llm_result.provider,
        cache_hit=False,
        latency_ms=llm_result.latency_ms,
        phases=len(parsed.phases),
        warnings=len(warnings),
        fallback_used=llm_result.fallback_used,
        premium_fallback_used=premium_fallback_used,
    )

    return EstimationResponse(
        result=parsed,
        prompt_version=prompt_version,
        warnings=warnings,
        cached=False,
        premium_fallback_used=premium_fallback_used,
        premium_model_used=premium_model_used,
    )


@router.post("/estimate/stream")
async def stream_estimation(
    request: EstimationRequest,
    prompt_version: str = Query(default="v1", description="Prompt template version, e.g. 'v1' or 'v2'"),
):
    req_log = log.bind(request_id=str(uuid.uuid4()), endpoint="/api/v1/estimate/stream")
    req_log.info(
        "stream_request_received", chars=len(request.description), prompt_version=prompt_version
    )

    async def event_generator():
        try:
            await asyncio.to_thread(check_input, request.description)
        except GuardrailsError as e:
            req_log.warning("input_blocked", reasons=e.reasons)
            yield {"event": "error", "data": json.dumps({"error": "input_blocked", "reasons": e.reasons})}
            return

        # Cache lookup — after guardrails, before LLM
        cache_result: EstimationResult | None = None
        cache_level = ""
        embedding: list[float] | None = None
        bucket = ""

        if _cache:
            bucket = build_bucket_key(request, prompt_version)
            cache_result, cache_level, embedding = await asyncio.to_thread(
                _cache.get, request.description, bucket
            )

        if cache_result is not None:
            req_log.info("stream_request_completed", cache_hit=True, cache_level=cache_level)
            meta = {
                "prompt_version": prompt_version,
                "result": cache_result.model_dump(),
                "warnings": [],
                "cache_hit": True,
                "cache_level": cache_level,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            yield {"data": cache_result.model_dump_json()}
            yield {"event": "meta", "data": json.dumps(meta)}
            return

        # LLM stream
        stream_result = StreamResult()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _produce():
            try:
                for chunk in stream_estimate(request, stream_result, version=prompt_version):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, f"\x00ERROR:{e}")
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, _produce)

        accumulated = ""
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            if isinstance(chunk, str) and chunk.startswith("\x00ERROR:"):
                yield {"event": "error", "data": chunk[7:]}
                return
            accumulated += chunk
            yield {"data": chunk}

        try:
            parsed = _parse_result(accumulated)
        except Exception as e:
            req_log.error("stream_parse_failed", error=str(e))
            yield {"event": "error", "data": f"LLM returned invalid estimation JSON: {e}"}
            return

        warnings = output_guardrails.check(parsed, request)

        # Cache write — only after successful parse and output guardrails
        if _cache and bucket:
            await asyncio.to_thread(_cache.set, request.description, bucket, parsed, embedding)

        meta = {
            "prompt_version": prompt_version,
            "result": parsed.model_dump(),
            "warnings": warnings,
            "model": stream_result.model,
            "provider": stream_result.provider,
            "input_tokens": stream_result.input_tokens,
            "output_tokens": stream_result.output_tokens,
            "estimated_cost_usd": stream_result.estimated_cost_usd,
            "latency_ms": stream_result.latency_ms,
            "cache_hit": False,
            "cache_level": "",
            "fallback_used": stream_result.fallback_used,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        req_log.info(
            "stream_request_completed",
            **{k: v for k, v in meta.items() if k not in ("timestamp", "result", "warnings")},
        )
        yield {"event": "meta", "data": json.dumps(meta)}

    return EventSourceResponse(event_generator())
