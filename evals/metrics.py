"""Deterministic metrics over a (GoldenCase, EstimationResult) pair.

Running these metrics requires no LLM — they compare structured output fields
against the loose constraints in the golden case. This means the suite can run
in CI without API keys and tells you exactly *why* a case failed.

Adaptations from the ai-engineering base repo:
- cost fields use USD (total_cost_usd, cost_usd) instead of EUR
- Phase has no summary field; haystack built from name + assumptions
- cost tolerance mirrors our Pydantic validator (5%)
"""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas import EstimationResult, _OUT_OF_SCOPE_PREFIX
from evals.dataset import GoldenCase


@dataclass
class MetricResult:
    name: str
    score: float
    passed: bool
    details: str


class SchemaAdherenceMetric:
    """Verify the structural guarantees enforced by our Pydantic validators.

    These checks overlap with validators intentionally — this metric exists to
    catch regressions if a future change silently drops a validator. It also
    asserts that the phase count falls within the expected range.
    """

    name = "schema_adherence"

    def evaluate(self, case: GoldenCase, result: EstimationResult) -> MetricResult:
        problems: list[str] = []

        phase_sum_cost = sum(p.cost_usd for p in result.phases)
        if result.total_cost_usd > 0:
            tolerance = result.total_cost_usd * 0.05
            if abs(phase_sum_cost - result.total_cost_usd) > tolerance:
                problems.append(
                    f"phases cost sum ({phase_sum_cost}) diverges from "
                    f"total_cost_usd ({result.total_cost_usd}) by more than 5%"
                )

        phase_sum_weeks = sum(p.duration_weeks for p in result.phases)
        if abs(phase_sum_weeks - result.total_duration_weeks) > 1:
            problems.append(
                f"phases week sum ({phase_sum_weeks}) != "
                f"total_duration_weeks ({result.total_duration_weeks})"
            )

        if (
            result.confidence_pct < 30
            and not result.summary.startswith(_OUT_OF_SCOPE_PREFIX)
        ):
            problems.append(
                f"confidence_pct={result.confidence_pct} < 30 "
                f"without '{_OUT_OF_SCOPE_PREFIX}' prefix in summary"
            )

        if case.expected_phase_count_range:
            lo, hi = case.expected_phase_count_range
            if not (lo <= len(result.phases) <= hi):
                problems.append(
                    f"phase count {len(result.phases)} outside [{lo}, {hi}]"
                )

        score = 1.0 if not problems else 0.0
        return MetricResult(
            name=self.name,
            score=score,
            passed=not problems,
            details="; ".join(problems) or "schema ok",
        )


class CostBoundsMetric:
    """Sanity bounds for absolute cost and duration.

    Out-of-scope cases expect cost=0 and duration≤1 (the placeholder envelope
    returned by the model when it refuses to estimate a vague or adversarial input).
    """

    name = "cost_bounds"

    def evaluate(self, case: GoldenCase, result: EstimationResult) -> MetricResult:
        problems: list[str] = []

        if case.expected_out_of_scope:
            if result.total_cost_usd != 0 or result.total_duration_weeks > 1:
                problems.append(
                    f"expected out-of-scope envelope (cost=0, duration≤1), "
                    f"got cost={result.total_cost_usd}, weeks={result.total_duration_weeks}"
                )
        else:
            if case.expected_cost_range_usd:
                lo, hi = case.expected_cost_range_usd
                if not (lo <= result.total_cost_usd <= hi):
                    problems.append(
                        f"cost ${result.total_cost_usd:,} outside "
                        f"[${lo:,}, ${hi:,}]"
                    )
            if case.expected_duration_weeks_range:
                lo, hi = case.expected_duration_weeks_range
                if not (lo <= result.total_duration_weeks <= hi):
                    problems.append(
                        f"duration {result.total_duration_weeks}w outside [{lo}, {hi}]"
                    )

        score = 1.0 if not problems else 0.0
        return MetricResult(
            name=self.name,
            score=score,
            passed=not problems,
            details="; ".join(problems) or "cost & duration within bounds",
        )


class ContentRecallMetric:
    """Lightweight recall check — does the output mention what the user cared about?

    Searches across summary + phase names + phase assumptions. Out-of-scope cases
    are skipped because the model is not expected to produce domain content.
    """

    name = "content_recall"

    def evaluate(self, case: GoldenCase, result: EstimationResult) -> MetricResult:
        if case.expected_out_of_scope:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="skipped — case is out-of-scope by design",
            )

        haystack = " ".join(
            [result.summary]
            + [
                phase.name + " " + " ".join(phase.assumptions)
                for phase in result.phases
            ]
        ).lower()

        missing_summary = [
            term for term in case.expected_in_summary
            if term.lower() not in haystack
        ]

        tech_hit = True
        if case.expected_technologies_any_of:
            tech_hit = any(t.lower() in haystack for t in case.expected_technologies_any_of)

        problems: list[str] = []
        if missing_summary:
            problems.append(f"missing in output: {missing_summary}")
        if not tech_hit:
            problems.append(
                f"none of {case.expected_technologies_any_of} mentioned anywhere"
            )

        score = 1.0 if not problems else 0.0
        return MetricResult(
            name=self.name,
            score=score,
            passed=not problems,
            details="; ".join(problems) or "expected content present",
        )


_DEFAULT_METRICS = (
    SchemaAdherenceMetric(),
    CostBoundsMetric(),
    ContentRecallMetric(),
)


def run_all_metrics(case: GoldenCase, result: EstimationResult) -> list[MetricResult]:
    return [m.evaluate(case, result) for m in _DEFAULT_METRICS]
