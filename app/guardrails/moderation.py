import structlog

from app.config import settings

log = structlog.get_logger()


def check(text: str) -> list[str]:
    """Call the OpenAI Moderation API. Returns [] on failure (fail-open)."""
    if not settings.moderation_enabled:
        log.debug("guardrail_skipped", guardrail="moderation", reason="disabled")
        return []
    if not settings.openai_api_key:
        log.debug("guardrail_skipped", guardrail="moderation", reason="no_openai_key")
        return []
    try:
        from openai import OpenAI

        response = OpenAI(api_key=settings.openai_api_key).moderations.create(
            model="text-moderation-latest",
            input=text,
        )
        result = response.results[0]
        if result.flagged:
            triggered = [k for k, v in result.categories.model_dump().items() if v]
            log.debug("guardrail_executed", guardrail="moderation", blocked=True, categories=triggered)
            return [f"Content moderation flagged: {', '.join(triggered)}"]
        log.debug("guardrail_executed", guardrail="moderation", blocked=False)
    except Exception as e:
        log.warning("moderation_api_failed", error=str(e))
    return []
