"""Three new metrics for the Session 6 stress exercise.

These live apart from ``evals.metrics`` because they operate over a
``turn_observed`` dict (per-turn telemetry) and a session snapshot dict
(the JSON shape of ``GET /api/v1/sessions/{id}``), not over a
``(GoldenCase, EstimationResult)`` pair. The signature mismatch is the only
reason for the separate module — ``MetricResult`` is reused verbatim from
``evals.metrics`` to keep the report shape uniform.

Design choice: deterministic checks only, no embeddings or LLM-as-judge.
``MemoryDriftMetric`` does a case-insensitive substring match against the
session snapshot. That's enough to answer the question the exercise asks
("does the fact introduced at turn k still survive at turn N > k?") and it
has no failure modes of its own — when it says the fact is gone, it's gone.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from evals.metrics import MetricResult

FactField = Literal["project_name", "technologies", "scope", "any"]


class LatencyBudgetMetric:
    """1.0 if a turn's latency_ms is within budget; 0.0 otherwise."""

    name = "latency_budget"

    def __init__(self, budget_ms: int) -> None:
        if budget_ms <= 0:
            raise ValueError("budget_ms must be positive")
        self.budget_ms = budget_ms

    def evaluate(self, observation: dict[str, Any]) -> MetricResult:
        latency_ms = observation["latency_ms"]
        passed = latency_ms <= self.budget_ms
        return MetricResult(
            name=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            details=f"{latency_ms} ms vs budget {self.budget_ms} ms",
        )


class CostBudgetMetric:
    """1.0 if a turn's cost_usd is within budget; 0.0 otherwise.

    Tests the cost of a *single* turn, not cumulative session spend — the
    runner aggregates that separately from the per-turn observations.
    """

    name = "cost_budget"

    def __init__(self, budget_usd: float) -> None:
        if budget_usd <= 0:
            raise ValueError("budget_usd must be positive")
        self.budget_usd = budget_usd

    def evaluate(self, observation: dict[str, Any]) -> MetricResult:
        cost_usd = observation["cost_usd"]
        passed = cost_usd <= self.budget_usd
        return MetricResult(
            name=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            details=f"${cost_usd:.6f} vs budget ${self.budget_usd:.6f}",
        )


class MemoryDriftMetric:
    """Does a fact introduced in an earlier turn still appear in the session?

    ``fact_field`` narrows where to look:
    - "project_name"  — only metadata.project_name
    - "technologies"  — only metadata.mentioned_technologies
    - "scope"         — only metadata.agreed_scope
    - "any"           — anywhere in the snapshot's JSON serialisation
                         (metadata + anchors_count + summary_chars + counts)

    Matching is case-insensitive substring. Good enough for the exercise and
    avoids the "is 'Flutter' the same as 'Flutter SDK'?" rabbit hole.
    """

    name = "memory_drift"

    def __init__(self, fact: str, fact_field: FactField = "any") -> None:
        if not fact:
            raise ValueError("fact must be a non-empty string")
        self.fact = fact
        self.needle = fact.lower()
        self.fact_field = fact_field

    def evaluate(self, snapshot: dict[str, Any]) -> MetricResult:
        haystack = self._haystack(snapshot)
        found = self.needle in haystack.lower()
        return MetricResult(
            name=self.name,
            score=1.0 if found else 0.0,
            passed=found,
            details=(
                f"fact={self.fact!r} field={self.fact_field} "
                f"{'present' if found else 'missing'}"
            ),
        )

    def _haystack(self, snapshot: dict[str, Any]) -> str:
        metadata = snapshot.get("metadata") or {}
        if self.fact_field == "project_name":
            return str(metadata.get("project_name") or "")
        if self.fact_field == "technologies":
            return " ".join(metadata.get("mentioned_technologies") or [])
        if self.fact_field == "scope":
            return str(metadata.get("agreed_scope") or "")
        # "any": serialise the whole snapshot once; substring search is O(n).
        return json.dumps(snapshot, default=str)
