import time
from dataclasses import dataclass

import litellm
import structlog
from litellm import Router

from app.config import settings
from app.prompts.loader import render_estimation_prompt
from app.schemas import EstimationRequest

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


_router = _build_router()
_PRIMARY_MODEL = settings.llm_model


@dataclass
class LLMResult:
    estimation: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    fallback_used: bool = False


@dataclass
class StreamResult:
    model: str = ""
    provider: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    fallback_used: bool = False


def _provider_from_model(model: str) -> str:
    return "anthropic" if "claude" in model.lower() else "openai"


def _safe_cost(response) -> float:
    try:
        return round(litellm.completion_cost(completion_response=response), 6)
    except Exception:
        return 0.0


async def complete_messages(messages: list[dict], model: str | None = None) -> str:
    """Minimal LLM call for internal tasks (compression, summarization).

    Uses a direct litellm call — not the router — because compression is
    best-effort: if it fails the summarizer keeps the previous summary rather
    than crashing the request.
    """
    target = model or _PRIMARY_MODEL
    response = await litellm.acompletion(
        model=target,
        messages=messages,
        api_key=_api_key_for(target),
        temperature=0.1,
        max_tokens=1000,
    )
    return response.choices[0].message.content


async def estimate_with_messages(
    messages: list[dict], model_override: str | None = None
) -> LLMResult:
    """Call the LLM with a pre-built messages array.

    Used by the session-based endpoint where the caller has already assembled
    the full message chain (system prompt + prior turns + new user message).
    Skips prompt rendering so the router owns that responsibility entirely.

    When *model_override* is set the Router is bypassed and that specific model
    is called directly — used for the confidence-based premium fallback.
    """
    target = model_override or _PRIMARY_MODEL
    turn_count = sum(1 for m in messages if m["role"] == "user")
    log.info("llm_call_started", model=target, turns=turn_count, premium=bool(model_override))
    start = time.perf_counter()
    try:
        if model_override:
            response = await litellm.acompletion(
                model=model_override,
                messages=messages,
                api_key=_api_key_for(model_override),
                temperature=0.2,
                max_tokens=settings.llm_max_tokens,
            )
        else:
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
    fallback_used = not model_override and provider != _provider_from_model(_PRIMARY_MODEL)

    if fallback_used:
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
    )

    return LLMResult(
        estimation=response.choices[0].message.content,
        model=model,
        provider=provider,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        estimated_cost_usd=cost,
        latency_ms=latency_ms,
        fallback_used=fallback_used,
    )


async def estimate(
    request: EstimationRequest, version: str = "v1", model_override: str | None = None
) -> LLMResult:
    system, user = render_estimation_prompt(request, version=version)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    target = model_override or _PRIMARY_MODEL
    log.info("llm_call_started", model=target, premium=bool(model_override))
    start = time.perf_counter()
    try:
        if model_override:
            response = await litellm.acompletion(
                model=model_override,
                messages=messages,
                api_key=_api_key_for(model_override),
                temperature=0.2,
                max_tokens=settings.llm_max_tokens,
            )
        else:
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
    fallback_used = not model_override and provider != _provider_from_model(_PRIMARY_MODEL)

    if fallback_used:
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
    )

    return LLMResult(
        estimation=response.choices[0].message.content,
        model=model,
        provider=provider,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        estimated_cost_usd=cost,
        latency_ms=latency_ms,
        fallback_used=fallback_used,
    )


def stream_estimate(request: EstimationRequest, result: StreamResult, version: str = "v1"):
    """Synchronous generator — yields text chunks, populates *result* when done."""
    system, user = render_estimation_prompt(request, version=version)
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
    result.fallback_used = result.provider != _provider_from_model(_PRIMARY_MODEL)

    if result.fallback_used:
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
    )
