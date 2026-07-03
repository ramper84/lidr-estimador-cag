"""Session 6 stress test runner — empirically map where the conversational
CAG starts to break.

Orchestrates ``scenarios x attachment_sizes x repeats`` against a running
estimator (``--http``) or an in-process ``TestClient`` (smoke mode). For
each turn:

1. POSTs ``/api/v1/sessions/{id}/estimate`` with the turn's transcript,
   form fields, and the pre-built PDF attachment (or none, for size 0).
2. Reads ``response["observation"]`` (added in Bloque 1 / Task 1) directly
   off the JSON body — no log parsing needed.
3. GETs ``/api/v1/sessions/{id}`` for the post-turn snapshot, used by
   MemoryDriftMetric.
4. Writes one CSV row with the full observation + wall-clock time + the
   three metric verdicts.

This script produces the CSV only. evals/stress/REPORT.md is written by hand
from the results, after a real run against a live server with Redis up.

Usage::

    uv run python -m evals.stress.run \\
        --http http://localhost:8000 \\
        --scenarios growing,pivot,contradiction \\
        --attachment-sizes 0,5,20,50,100 \\
        --repeats 3 \\
        --output evals/stress/results.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

from evals.stress.metrics import CostBudgetMetric, LatencyBudgetMetric, MemoryDriftMetric
from evals.stress.scenarios import Scenario, ScenarioTurn, get_scenario

_FIXTURES_DIR = Path(__file__).parent / "fixtures"
_API_PREFIX = "/api/v1"


# ── transport ────────────────────────────────────────────────────────────────

@contextmanager
def _open_client(http_base_url: str | None) -> Iterator[httpx.Client | Any]:
    """Yield a sync client. ``--http`` -> real httpx; otherwise ``TestClient``.

    TestClient is imported lazily so the smoke path is the only one paying
    the fastapi import cost, and an in-process run needs no external
    services beyond whatever llm_service/cache_service need at import time.
    """
    if http_base_url:
        with httpx.Client(base_url=http_base_url, timeout=180.0) as client:
            yield client
        return

    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        yield client


# ── per-turn execution ───────────────────────────────────────────────────────

def _form_body(scenario: Scenario, turn: ScenarioTurn) -> dict[str, str]:
    return {
        "transcript": turn.transcript,
        "project_type": scenario.project_type.value,
        "detail_level": scenario.detail_level.value,
        "output_format": scenario.output_format.value,
    }


def _attachment_files(size_kb: int) -> list[tuple[str, tuple[str, bytes, str]]] | None:
    if size_kb == 0:
        return None
    path = _FIXTURES_DIR / f"attach_{size_kb}kb.pdf"
    if not path.exists():
        raise FileNotFoundError(
            f"Fixture {path} missing — run "
            "`uv run python -m evals.stress.fixtures.build_pdfs` first."
        )
    return [("attachments", (path.name, path.read_bytes(), "application/pdf"))]


def _execute_turn(
    client: httpx.Client,
    session_id: str,
    scenario: Scenario,
    turn: ScenarioTurn,
    files: list | None,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """One POST estimate + one GET snapshot.

    Returns ``(observation, snapshot, wall_clock_ms)``. wall_clock_ms
    includes the full round trip (attachment extraction + guardrails +
    LLM call + metadata refresh + compression); observation["latency_ms"]
    is the LLM-call latency alone. The gap between the two is everything
    else the endpoint does per turn.
    """
    t0 = time.perf_counter()
    response = client.post(
        f"{_API_PREFIX}/sessions/{session_id}/estimate",
        data=_form_body(scenario, turn),
        files=files,
    )
    wall_ms = int((time.perf_counter() - t0) * 1000)
    response.raise_for_status()
    payload = response.json()

    observation = payload.get("observation")
    if observation is None:
        raise RuntimeError(
            "response['observation'] is missing — did Bloque 1 land in "
            "app/routers/sessions.py::session_estimate()?"
        )

    snapshot_response = client.get(f"{_API_PREFIX}/sessions/{session_id}")
    snapshot_response.raise_for_status()
    snapshot = snapshot_response.json()

    return observation, snapshot, wall_ms


# ── main loop ────────────────────────────────────────────────────────────────

_CSV_COLUMNS = [
    "scenario",
    "attachment_size_kb",
    "repeat",
    "turn_index",
    "session_id",
    "enriched_transcript_chars",
    "attachments_total_chars",
    "messages_in_window",
    "anchors_count",
    "summary_chars",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "latency_ms",
    "wall_clock_ms",
    "cache_hit_kind",
    "last_resolved_tier",
    "latency_budget_passed",
    "cost_budget_passed",
    "memory_drift_passed",
    "tracked_fact",
    "error",
]


def _run_one_session(
    client: httpx.Client,
    scenario: Scenario,
    size_kb: int,
    repeat: int,
    latency_metric: LatencyBudgetMetric,
    cost_metric: CostBudgetMetric,
    writer: csv.DictWriter,
) -> int:
    """Walk the full scenario once against a fresh session. Returns rows written."""
    files = _attachment_files(size_kb)

    create_resp = client.post(f"{_API_PREFIX}/sessions")
    create_resp.raise_for_status()
    session_id = create_resp.json()["session_id"]

    # Track the turn-1 fact across the whole session: "is the project_name
    # (or first pivot/contradiction fact) from turn 1 still alive at turn N?"
    tracked_fact = scenario.turns[0].fact_introduced
    tracked_field = scenario.turns[0].fact_field
    drift_metric = (
        MemoryDriftMetric(fact=tracked_fact, fact_field=tracked_field)
        if tracked_fact
        else None
    )

    rows_written = 0
    for turn_num, turn in enumerate(scenario.turns, start=1):
        row: dict[str, Any] = {
            "scenario": scenario.name,
            "attachment_size_kb": size_kb,
            "repeat": repeat,
            "tracked_fact": tracked_fact or "",
        }
        try:
            observation, snapshot, wall_ms = _execute_turn(
                client, session_id, scenario, turn, files
            )
        except Exception as exc:  # noqa: BLE001
            row.update({"turn_index": turn_num, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
            writer.writerow(row)
            rows_written += 1
            # Abort the rest of this session — a mid-conversation failure
            # would skew memory drift for the remaining turns.
            break

        latency_pass = latency_metric.evaluate(observation).passed
        cost_pass = cost_metric.evaluate(observation).passed
        if drift_metric is None or observation["turn_index"] == 1:
            # Turn 1 trivially "remembers" itself — skip the metric for that row.
            drift_pass = ""
        else:
            drift_pass = bool(drift_metric.evaluate(snapshot).passed)

        row.update({
            **observation,
            "wall_clock_ms": wall_ms,
            "latency_budget_passed": latency_pass,
            "cost_budget_passed": cost_pass,
            "memory_drift_passed": drift_pass,
            "error": "",
        })
        writer.writerow(row)
        rows_written += 1

    return rows_written


def _print_summary(csv_path: Path) -> None:
    by_group: dict[tuple[str, str], list[dict[str, str]]] = {}
    with csv_path.open() as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("error"):
                continue
            key = (row["scenario"], row["attachment_size_kb"])
            by_group.setdefault(key, []).append(row)

    print("\nSummary (per scenario x attachment size)")
    header = f"{'scenario':<14} {'kb':>4} {'n':>4} {'P50 ms':>8} {'P95 ms':>8} {'tot $':>10} {'drift%':>7}"
    print(header)
    print("-" * len(header))
    for (scenario, size_kb), rows in sorted(by_group.items()):
        latencies = sorted(int(float(r["latency_ms"])) for r in rows)
        costs = [float(r["cost_usd"]) for r in rows]
        drifts = [r["memory_drift_passed"] for r in rows if r["memory_drift_passed"] != ""]
        p50 = latencies[len(latencies) // 2] if latencies else 0
        p95_idx = max(0, int(len(latencies) * 0.95) - 1)
        p95 = latencies[p95_idx] if latencies else 0
        total_cost = sum(costs)
        drift_pct = (
            100.0 * sum(1 for d in drifts if d == "True") / len(drifts) if drifts else 0.0
        )
        print(
            f"{scenario:<14} {size_kb:>4} {len(rows):>4} "
            f"{p50:>8} {p95:>8} {total_cost:>10.4f} {drift_pct:>6.1f}%"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--http", default=None,
        help="Base URL of a running estimator (e.g. http://localhost:8000). "
             "If omitted, runs in-process via TestClient (smoke only).",
    )
    parser.add_argument("--scenarios", default="growing,pivot,contradiction")
    parser.add_argument("--attachment-sizes", default="0,5,20,50,100")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--latency-budget-ms", type=int, default=8000)
    parser.add_argument("--cost-budget-usd", type=float, default=0.02)
    parser.add_argument("--output", type=Path, default=Path("evals/stress/results.csv"))
    args = parser.parse_args()

    scenarios = [get_scenario(name.strip()) for name in args.scenarios.split(",")]
    sizes = [int(s) for s in args.attachment_sizes.split(",")]

    # Fail early if a fixture is missing — cheaper than discovering it after
    # a long LLM run.
    for kb in sizes:
        if kb != 0:
            _attachment_files(kb)

    latency_metric = LatencyBudgetMetric(budget_ms=args.latency_budget_ms)
    cost_metric = CostBudgetMetric(budget_usd=args.cost_budget_usd)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    transport = f"HTTP -> {args.http}" if args.http else "in-process (TestClient)"
    print(
        f"Stress run: {len(scenarios)} scenarios x {len(sizes)} sizes x "
        f"{args.repeats} repeats x 20 turns each  |  transport: {transport}"
    )
    total_rows = 0
    t_start = time.perf_counter()
    with args.output.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        with _open_client(args.http) as client:
            for scenario in scenarios:
                for size_kb in sizes:
                    for repeat in range(args.repeats):
                        print(
                            f"  -> {scenario.name:<14} kb={size_kb:>3} "
                            f"repeat={repeat + 1}/{args.repeats}"
                        )
                        rows = _run_one_session(
                            client, scenario, size_kb, repeat,
                            latency_metric, cost_metric, writer,
                        )
                        total_rows += rows
                        fh.flush()

    elapsed_s = int(time.perf_counter() - t_start)
    print(f"\nWrote {total_rows} rows to {args.output} in {elapsed_s}s")
    _print_summary(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
