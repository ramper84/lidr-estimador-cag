import asyncio
import time
from dataclasses import dataclass, field

import litellm
import structlog
from litellm import Router

from app.config import settings
from app.context.examples import ESTIMATION_EXAMPLES
from app.prompts.loader import render_estimation_prompt
from app.schemas import EstimationRequest
from app.services.cache_service import CacheEntry, MultiLevelCache

log = structlog.get_logger()

litellm.drop_params = True  # silently drop params unsupported by a provider


def _api_key_for(model: str) -> str:
    return settings.anthropic_api_key if "claude" in model.lower() else settings.openai_api_key


def _build_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "estimator",
                "litellm_params": {
                    "model": settings.llm_model,
                    "api_key": _api_key_for(settings.llm_model),
                    "timeout": settings.llm_timeout,
                },
            },
            {
                "model_name": "estimator-fallback",
                "litellm_params": {
                    "model": settings.llm_fallback_model,
                    "api_key": _api_key_for(settings.llm_fallback_model),
                    "timeout": settings.llm_timeout,
                },
            },
        ],
        fallbacks=[{"estimator": ["estimator-fallback"]}],
        num_retries=settings.llm_num_retries,
    )


def _build_cache() -> MultiLevelCache | None:
    if not settings.cache_enabled:
        return None
    return MultiLevelCache(
        redis_url=settings.redis_url,
        ttl=settings.cache_ttl,
        threshold=settings.semantic_threshold,
        openai_api_key=settings.openai_api_key,
    )


_router = _build_router()
_cache: MultiLevelCache | None = _build_cache()

_PRIMARY_MODEL = settings.llm_model


@dataclass
class StreamResult:
    model: str = ""
    provider: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    cache_level: str = ""
    fallback_used: bool = False


@dataclass
class LLMResult:
    estimation: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    cache_hit: bool = field(default=False)
    cache_level: str = field(default="")


def _format_examples() -> str:
    parts = []
    for i, example in enumerate(ESTIMATION_EXAMPLES, start=1):
        parts.append(
            f"### Example {i}\n"
            f"**Meeting summary:** {example['meeting_summary']}\n"
            f"**Estimation:**{example['estimation']}"
        )
    return "\n---\n".join(parts)


# CAG: the full context (role + examples) is built once and travels in every call.
SYSTEM_PROMPT = """\
You are an expert software estimator with over 10 years of experience leading \
development teams. Your job is to analyze transcripts from requirements meetings \
and produce accurate, structured development estimations.

Use the following past estimations as calibration reference — they represent the \
team's historical velocity and breakdown style:

{examples}

Instructions for every estimation you produce:
- Break down the work by area (UI/UX, backend, frontend, integrations, testing, etc.)
- Assign hours to each task
- Sum a total in hours
- Recommend a team composition
- Provide an estimated calendar duration in weeks
- Flag any assumptions or risks that could affect the estimate

Respond in clear English using markdown formatting.\
""".format(examples=_format_examples())


def _build_messages(transcription: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Please estimate the following requirements meeting transcript:\n\n"
                f"{transcription}"
            ),
        },
    ]


def _provider_from_model(model: str) -> str:
    return "anthropic" if "claude" in model.lower() else "openai"


def _safe_cost(response) -> float:
    try:
        return round(litellm.completion_cost(completion_response=response), 6)
    except Exception:
        return 0.0


async def estimate(request: EstimationRequest, version: str = "v1") -> LLMResult:
    system, user = render_estimation_prompt(request, version=version)

    # L1 → L2 cache lookup
    if _cache:
        start = time.perf_counter()
        entry, level = await asyncio.to_thread(
            _cache.get, request.description, _PRIMARY_MODEL, system,
            settings.llm_max_tokens, settings.llm_thinking_budget,
        )
        if entry:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            log.info(
                "llm_call_resolved",
                cache_hit=True,
                cache_level=level,
                model=entry.model,
                latency_ms=latency_ms,
            )
            return LLMResult(
                estimation=entry.content,
                model=entry.model,
                provider=entry.provider,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=latency_ms,
                cache_hit=True,
                cache_level=level,
            )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    log.info("llm_call_started", model=_PRIMARY_MODEL)
    start = time.perf_counter()
    try:
        response = await _router.acompletion(
            model="estimator",
            messages=messages,
            temperature=0.2,
            max_tokens=settings.llm_max_tokens,
        )
    except Exception as e:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        log.error(
            "llm_call_failed",
            error_type=type(e).__name__,
            error_msg=str(e),
            latency_ms=latency_ms,
        )
        raise

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    model = response.model or "unknown"
    provider = _provider_from_model(model)
    cost = _safe_cost(response)

    if provider != _provider_from_model(_PRIMARY_MODEL):
        log.warning(
            "llm_fallback_used",
            primary_model=_PRIMARY_MODEL,
            fallback_model=model,
            fallback_provider=provider,
        )

    log.info(
        "llm_call_completed",
        model=model,
        provider=provider,
        tokens_in=response.usage.prompt_tokens,
        tokens_out=response.usage.completion_tokens,
        cost_usd=cost,
        latency_ms=latency_ms,
        cache_hit=False,
    )

    result = LLMResult(
        estimation=response.choices[0].message.content,
        model=model,
        provider=provider,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        estimated_cost_usd=cost,
        latency_ms=latency_ms,
    )

    if _cache:
        entry = CacheEntry(
            content=result.estimation,
            model=result.model,
            provider=result.provider,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
        )
        await asyncio.to_thread(
            _cache.set, request.description, _PRIMARY_MODEL, system,
            settings.llm_max_tokens, settings.llm_thinking_budget, entry,
        )

    return result


def stream_estimate(request: EstimationRequest, result: StreamResult, version: str = "v1"):
    """Synchronous generator — yields text chunks, populates *result* when done."""
    system, user = render_estimation_prompt(request, version=version)

    # L1 → L2 cache lookup
    if _cache:
        start = time.perf_counter()
        entry, level = _cache.get(
            request.description, _PRIMARY_MODEL, system,
            settings.llm_max_tokens, settings.llm_thinking_budget,
        )
        if entry:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            log.info(
                "llm_stream_resolved",
                cache_hit=True,
                cache_level=level,
                model=entry.model,
                latency_ms=latency_ms,
            )
            result.model = entry.model
            result.provider = entry.provider
            result.input_tokens = 0
            result.output_tokens = 0
            result.estimated_cost_usd = 0.0
            result.latency_ms = latency_ms
            result.cache_hit = True
            result.cache_level = level
            yield entry.content
            return

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    chunks = []
    full_text = ""

    log.info("llm_stream_started", model=_PRIMARY_MODEL)
    start = time.perf_counter()
    try:
        stream = _router.completion(
            model="estimator",
            messages=messages,
            temperature=0.2,
            max_tokens=settings.llm_max_tokens,
            stream=True,
        )
        for chunk in stream:
            chunks.append(chunk)
            if chunk.choices and chunk.choices[0].delta.content:
                delta = chunk.choices[0].delta.content
                full_text += delta
                yield delta
    except Exception as e:
        log.error(
            "llm_stream_failed",
            error_type=type(e).__name__,
            error_msg=str(e),
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
        raise

    result.latency_ms = round((time.perf_counter() - start) * 1000, 2)

    full = litellm.stream_chunk_builder(chunks, messages=messages)
    result.model = full.model or "unknown"
    result.provider = _provider_from_model(result.model)
    result.input_tokens = full.usage.prompt_tokens if full.usage else 0
    result.output_tokens = full.usage.completion_tokens if full.usage else 0
    result.estimated_cost_usd = _safe_cost(full)

    if result.provider != _provider_from_model(_PRIMARY_MODEL):
        result.fallback_used = True
        log.warning(
            "llm_fallback_used",
            primary_model=_PRIMARY_MODEL,
            fallback_model=result.model,
            fallback_provider=result.provider,
        )

    log.info(
        "llm_stream_completed",
        model=result.model,
        provider=result.provider,
        tokens_in=result.input_tokens,
        tokens_out=result.output_tokens,
        cost_usd=result.estimated_cost_usd,
        latency_ms=result.latency_ms,
        cache_hit=False,
    )

    if _cache:
        _cache.set(
            request.description,
            _PRIMARY_MODEL,
            system,
            settings.llm_max_tokens,
            settings.llm_thinking_budget,
            CacheEntry(
                content=full_text,
                model=result.model,
                provider=result.provider,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                estimated_cost_usd=result.estimated_cost_usd,
            ),
        )
