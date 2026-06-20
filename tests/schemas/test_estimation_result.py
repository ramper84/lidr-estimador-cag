"""
Schema contract tests for EstimationResult.
These tests do not call the LLM — they test the Pydantic model and its validators.
"""

import pytest
from pydantic import ValidationError

from app.schemas import EstimationResult, Phase, _OUT_OF_SCOPE_PREFIX


def _valid_result(**overrides) -> EstimationResult:
    defaults = dict(
        summary="A web platform with invoicing and time tracking.",
        total_duration_weeks=10,
        total_cost_usd=12000,
        confidence_pct=80,
        phases=[
            Phase(name="Design", duration_weeks=4, cost_usd=4000, confidence_pct=90, assumptions=["Design system provided"]),
            Phase(name="Build", duration_weeks=6, cost_usd=8000, confidence_pct=70, assumptions=["No third-party API auth"]),
        ],
    )
    defaults.update(overrides)
    return EstimationResult(**defaults)


# ── totals coherence ──────────────────────────────────────────────────────────

def test_valid_result_passes():
    result = _valid_result()
    assert result.total_cost_usd == 12000
    assert len(result.phases) == 2


def test_total_cost_mismatch_raises():
    with pytest.raises(ValidationError, match="total_cost_usd"):
        _valid_result(total_cost_usd=10000)


def test_total_duration_mismatch_raises():
    with pytest.raises(ValidationError, match="total_duration_weeks"):
        _valid_result(total_duration_weeks=5)


def test_total_duration_off_by_one_passes():
    result = _valid_result(total_duration_weeks=11)
    assert result.total_duration_weeks == 11


def test_total_cost_within_five_pct_passes():
    result = _valid_result(total_cost_usd=12480)
    assert result.total_cost_usd == 12480


# ── field constraints ─────────────────────────────────────────────────────────

def test_confidence_out_of_range_raises():
    with pytest.raises(ValidationError):
        Phase(name="X", duration_weeks=1, cost_usd=1000, confidence_pct=101, assumptions=[])


def test_negative_cost_raises():
    with pytest.raises(ValidationError):
        Phase(name="X", duration_weeks=1, cost_usd=-500, confidence_pct=80, assumptions=[])


# ── Filter policy: out-of-scope result with zero values ──────────────────────

def test_out_of_scope_result_passes():
    # Filter policy: model returns all-zero values with an explicit prefix
    result = EstimationResult(
        summary=f"{_OUT_OF_SCOPE_PREFIX} bathroom renovation is not a software project.",
        total_duration_weeks=0,
        total_cost_usd=0,
        confidence_pct=0,
        phases=[],
    )
    assert result.confidence_pct == 0
    assert result.phases == []
    assert result.total_duration_weeks == 0


# ── Fix-with-retry policy: low confidence must be declared ────────────────────

def test_low_confidence_without_out_of_scope_prefix_raises():
    # The model returned confidence=20 but didn't mark it as out of scope
    # → contract violation → Fix-with-retry (validator forces a retry)
    with pytest.raises(ValidationError, match="confidence_pct"):
        _valid_result(confidence_pct=20)


def test_low_confidence_with_out_of_scope_prefix_passes():
    # confidence=0 is valid when the model explicitly declares out-of-scope
    result = EstimationResult(
        summary=f"{_OUT_OF_SCOPE_PREFIX} insufficient information to estimate.",
        total_duration_weeks=0,
        total_cost_usd=0,
        confidence_pct=0,
        phases=[],
    )
    assert result.confidence_pct == 0


def test_confidence_at_threshold_passes():
    # confidence=30 is exactly at the boundary — should not raise
    result = _valid_result(confidence_pct=30)
    assert result.confidence_pct == 30
