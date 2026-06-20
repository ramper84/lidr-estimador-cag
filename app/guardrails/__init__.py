import structlog

from app.config import settings
from app.guardrails import injection, moderation, pii

log = structlog.get_logger()


class GuardrailsError(Exception):
    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__("; ".join(reasons))


def check_input(description: str) -> None:
    """Run all input guardrails. Raises GuardrailsError if the input is blocked."""
    reasons: list[str] = []

    if settings.injection_check_enabled:
        hits = injection.check(description)
        log.debug("guardrail_executed", guardrail="injection", blocked=bool(hits))
        reasons.extend(hits)
    else:
        log.debug("guardrail_skipped", guardrail="injection")

    if settings.pii_check_enabled:
        hits = pii.check(description)
        log.debug("guardrail_executed", guardrail="pii", blocked=bool(hits))
        reasons.extend(hits)
    else:
        log.debug("guardrail_skipped", guardrail="pii")

    hits = moderation.check(description)
    reasons.extend(hits)

    if reasons:
        log.warning("input_guardrails_blocked", reasons=reasons, chars=len(description))
        raise GuardrailsError(reasons)

    log.info("input_guardrails_passed", chars=len(description))
