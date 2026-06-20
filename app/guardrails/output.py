import structlog

from app.config import settings
from app.guardrails import pii

log = structlog.get_logger()


def check(result, request) -> list[str]:
    """Return warning strings for soft semantic issues in the output (does not raise)."""
    warnings: list[str] = []

    from app.schemas import _OUT_OF_SCOPE_PREFIX
    is_explicit_out_of_scope = result.summary.startswith(_OUT_OF_SCOPE_PREFIX)

    if result.confidence_pct < settings.min_confidence_threshold and not is_explicit_out_of_scope:
        warnings.append(
            f"Low overall confidence ({result.confidence_pct}%) — the description may be too vague "
            "or unrelated to software development. Consider adding more detail."
        )

    for phase in result.phases:
        if phase.confidence_pct < 20:
            warnings.append(
                f"Phase '{phase.name}' has very low confidence ({phase.confidence_pct}%) — "
                "this phase may be under-specified or at high risk of variance."
            )

    output_text = " ".join(
        [result.summary] + [a for p in result.phases for a in p.assumptions]
    )
    pii_hits = pii.check(output_text)
    if pii_hits:
        log.warning("output_pii_detected", hits=pii_hits)
        warnings.append(f"Output may contain PII: {'; '.join(pii_hits)}")

    if warnings:
        log.warning("output_guardrails_warnings", count=len(warnings))
    else:
        log.debug("output_guardrails_passed")

    return warnings
