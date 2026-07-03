import pytest

from evals.stress.metrics import CostBudgetMetric, LatencyBudgetMetric, MemoryDriftMetric


# ── LatencyBudgetMetric ──────────────────────────────────────────────────────

def test_latency_budget_passes_under_budget():
    metric = LatencyBudgetMetric(budget_ms=4000)
    result = metric.evaluate({"latency_ms": 1500})
    assert result.passed is True
    assert result.score == 1.0


def test_latency_budget_fails_over_budget():
    metric = LatencyBudgetMetric(budget_ms=4000)
    result = metric.evaluate({"latency_ms": 8000})
    assert result.passed is False
    assert result.score == 0.0


def test_latency_budget_edge_case_exact_boundary():
    """latency_ms == budget_ms is a pass (<=), not a fail."""
    metric = LatencyBudgetMetric(budget_ms=4000)
    result = metric.evaluate({"latency_ms": 4000})
    assert result.passed is True


def test_latency_budget_rejects_non_positive_budget():
    with pytest.raises(ValueError):
        LatencyBudgetMetric(budget_ms=0)


# ── CostBudgetMetric ─────────────────────────────────────────────────────────

def test_cost_budget_passes_under_budget():
    metric = CostBudgetMetric(budget_usd=0.02)
    result = metric.evaluate({"cost_usd": 0.005})
    assert result.passed is True
    assert result.score == 1.0


def test_cost_budget_fails_over_budget():
    metric = CostBudgetMetric(budget_usd=0.02)
    result = metric.evaluate({"cost_usd": 0.5})
    assert result.passed is False
    assert result.score == 0.0


def test_cost_budget_edge_case_exact_boundary():
    metric = CostBudgetMetric(budget_usd=0.02)
    result = metric.evaluate({"cost_usd": 0.02})
    assert result.passed is True


def test_cost_budget_rejects_non_positive_budget():
    with pytest.raises(ValueError):
        CostBudgetMetric(budget_usd=-1.0)


# ── MemoryDriftMetric ────────────────────────────────────────────────────────

def test_memory_drift_passes_when_fact_present_in_metadata():
    metric = MemoryDriftMetric(fact="Nimbus", fact_field="project_name")
    snapshot = {"metadata": {"project_name": "Nimbus"}}
    result = metric.evaluate(snapshot)
    assert result.passed is True
    assert result.score == 1.0


def test_memory_drift_fails_when_fact_missing():
    metric = MemoryDriftMetric(fact="Nimbus", fact_field="project_name")
    snapshot = {"metadata": {"project_name": "SomethingElse"}}
    result = metric.evaluate(snapshot)
    assert result.passed is False
    assert result.score == 0.0


def test_memory_drift_edge_case_case_insensitive_and_any_field():
    """'any' scope searches the whole snapshot, case-insensitively."""
    metric = MemoryDriftMetric(fact="flutter", fact_field="any")
    snapshot = {
        "metadata": {"mentioned_technologies": ["Flutter", "Node.js"]},
        "anchors_count": 2,
        "summary_chars": 480,
    }
    result = metric.evaluate(snapshot)
    assert result.passed is True


def test_memory_drift_rejects_empty_fact():
    with pytest.raises(ValueError):
        MemoryDriftMetric(fact="")
