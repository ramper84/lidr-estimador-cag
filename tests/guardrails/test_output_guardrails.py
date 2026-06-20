"""
Output guardrail tests — pure Python, no LLM calls.
"""

from app.guardrails import output as output_guardrails
from app.schemas import (
    DetailLevel,
    EstimationRequest,
    EstimationResult,
    OutputFormat,
    Phase,
    ProjectType,
)


def _req() -> EstimationRequest:
    return EstimationRequest(
        description="A SaaS for restaurant table management.",
        project_type=ProjectType.WEB_SAAS,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
    )


def _result(**overrides) -> EstimationResult:
    defaults = dict(
        summary="A restaurant management SaaS.",
        total_duration_weeks=6,
        total_cost_usd=12000,
        confidence_pct=80,
        phases=[
            Phase(name="Design", duration_weeks=2, cost_usd=4000, confidence_pct=85, assumptions=[]),
            Phase(name="Build", duration_weeks=4, cost_usd=8000, confidence_pct=78, assumptions=[]),
        ],
    )
    defaults.update(overrides)
    return EstimationResult(**defaults)


def test_clean_result_no_warnings():
    assert output_guardrails.check(_result(), _req()) == []


def test_out_of_scope_result_does_not_trigger_low_confidence_warning():
    # Filter policy working correctly: confidence=0 + "Out of scope:" prefix
    # should NOT produce a low-confidence warning — the model did the right thing
    from app.schemas import _OUT_OF_SCOPE_PREFIX
    out_of_scope = EstimationResult(
        summary=f"{_OUT_OF_SCOPE_PREFIX} bathroom renovation is not a software project.",
        total_duration_weeks=0,
        total_cost_usd=0,
        confidence_pct=0,
        phases=[],
    )
    warnings = output_guardrails.check(out_of_scope, _req())
    assert not any("Low overall confidence" in w for w in warnings)


def test_phase_very_low_confidence_triggers_warning():
    phases = [
        Phase(name="Design", duration_weeks=2, cost_usd=4000, confidence_pct=15, assumptions=[]),
        Phase(name="Build", duration_weeks=4, cost_usd=8000, confidence_pct=78, assumptions=[]),
    ]
    result = _result(phases=phases, total_cost_usd=12000, total_duration_weeks=6)
    warnings = output_guardrails.check(result, _req())
    assert any("very low confidence" in w for w in warnings)
    assert any("Design" in w for w in warnings)


def test_pii_in_summary_triggers_warning():
    result = _result(
        summary="Contact john.doe@example.com to clarify the integration requirements.",
    )
    warnings = output_guardrails.check(result, _req())
    assert any("PII" in w for w in warnings)


def test_pii_in_assumption_triggers_warning():
    phases = [
        Phase(name="Design", duration_weeks=2, cost_usd=4000, confidence_pct=85,
              assumptions=["Coordinate with dev@client.com on design specs"]),
        Phase(name="Build", duration_weeks=4, cost_usd=8000, confidence_pct=78, assumptions=[]),
    ]
    result = _result(phases=phases, total_cost_usd=12000, total_duration_weeks=6)
    warnings = output_guardrails.check(result, _req())
    assert any("PII" in w for w in warnings)
