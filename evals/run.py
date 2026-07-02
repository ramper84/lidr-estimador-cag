"""CLI runner: feed the golden dataset against the live FastAPI app.

Default transport is the in-process ASGITransport (no external server needed).
``--http BASE`` switches to a real HTTP target for testing a deployed instance.

Usage::

    uv run python -m evals.run
    uv run python -m evals.run --limit 4 --output /tmp/report.json
    uv run python -m evals.run --http http://localhost:8000
    uv run python -m evals.run --dataset path/to/custom_dataset.json

Each case gets a fresh session so cases cannot contaminate each other.
Input guardrail rejections (400 input_blocked) that match out-of-scope cases
are mapped to the placeholder out-of-scope envelope so the metrics can score them.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

_INTER_CASE_SLEEP_S = 2.0  # avoids rate-limit 502s on full-suite runs

import httpx
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import EstimationResult
from evals.dataset import GoldenCase, load_dataset
from evals.metrics import MetricResult, run_all_metrics

_OUT_OF_SCOPE_GUARDRAIL_ERRORS = {"input_blocked"}


def _form_body(case: GoldenCase) -> dict[str, str]:
    return {
        "transcript": case.transcript,
        "project_type": case.project_type,
        "detail_level": case.detail_level,
        "output_format": case.output_format,
    }


def _guardrail_envelope(reasons: list[str]) -> dict[str, Any]:
    """Synthetic EstimationResponse payload for guardrail-blocked inputs.

    When the input guardrail blocks an adversarial transcript before the LLM
    is called, that *is* the correct out-of-scope outcome. We map it to the
    same zero-cost envelope the LLM would have produced so the metrics can
    score it as a pass for cases with expected_out_of_scope=true.
    """
    reason_str = ", ".join(reasons)
    summary = f"Out of scope: rejected by input guardrail ({reason_str})"[:500]
    return {
        "result": {
            "summary": summary,
            "confidence_pct": 0,
            "total_duration_weeks": 1,
            "total_cost_usd": 0,
            "phases": [
                {
                    "name": "n/a",
                    "duration_weeks": 1,
                    "cost_usd": 0,
                    "confidence_pct": 0,
                    "assumptions": ["Blocked by input guardrail; no estimation produced."],
                }
            ],
        },
        "prompt_version": "guardrail",
        "cached": False,
        "warnings": [],
    }


def _maybe_guardrail_envelope(
    case: GoldenCase, response: Any
) -> dict[str, Any] | None:
    """Return a synthetic envelope if this is a guardrail rejection that counts
    as the expected out-of-scope outcome; otherwise return None."""
    if response.status_code != 400 or not case.expected_out_of_scope:
        return None
    try:
        detail = response.json().get("detail") or {}
    except Exception:
        return None
    if not isinstance(detail, dict) or detail.get("error") not in _OUT_OF_SCOPE_GUARDRAIL_ERRORS:
        return None
    return _guardrail_envelope(detail.get("reasons", ["unknown"]))


def _run_case_in_process(case: GoldenCase) -> tuple[dict[str, Any], int]:
    with TestClient(app) as client:
        sid = client.post("/api/v1/sessions").json()["session_id"]
        t0 = time.perf_counter()
        response = client.post(
            f"/api/v1/sessions/{sid}/estimate",
            data=_form_body(case),
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        synthetic = _maybe_guardrail_envelope(case, response)
        if synthetic is not None:
            return synthetic, latency_ms

        response.raise_for_status()
        return response.json(), latency_ms


def _run_case_over_http(case: GoldenCase, base_url: str) -> tuple[dict[str, Any], int]:
    with httpx.Client(base_url=base_url, timeout=180.0) as client:
        sid = client.post("/api/v1/sessions").json()["session_id"]
        t0 = time.perf_counter()
        response = client.post(
            f"/api/v1/sessions/{sid}/estimate",
            data=_form_body(case),
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        synthetic = _maybe_guardrail_envelope(case, response)
        if synthetic is not None:
            return synthetic, latency_ms

        response.raise_for_status()
        return response.json(), latency_ms


def _evaluate(case: GoldenCase, payload: dict[str, Any]) -> list[MetricResult]:
    result = EstimationResult.model_validate(payload["result"])
    return run_all_metrics(case, result)


def _format_row(
    case_id: str, latency_ms: int, metrics: list[MetricResult], confidence_pct: int, premium: bool
) -> str:
    parts = [f"{case_id:<36}", f"{latency_ms:>6} ms", f"conf={confidence_pct}%"]
    if premium:
        parts.append("PREMIUM")
    for m in metrics:
        mark = "PASS" if m.passed else "FAIL"
        parts.append(f"{m.name}={mark}")
    return " | ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Run only the first N cases (useful for quick smoke checks).",
    )
    parser.add_argument(
        "--http", default=None,
        help="Base URL for HTTP mode (e.g. http://localhost:8000). "
             "Omit to run in-process via TestClient.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Write full JSON report to this path.",
    )
    parser.add_argument(
        "--dataset", type=Path, default=None,
        help="Path to a custom golden_dataset.json (defaults to evals/golden_dataset.json).",
    )
    args = parser.parse_args()

    cases = load_dataset(args.dataset)
    if args.limit is not None:
        cases = cases[: args.limit]

    transport = f"HTTP → {args.http}" if args.http else "in-process (TestClient)"
    print(f"Running {len(cases)} cases  |  transport: {transport}\n")

    rows: list[dict[str, Any]] = []
    pass_count = 0
    metric_totals: dict[str, list[bool]] = {}

    for i, case in enumerate(cases):
        if i > 0:
            time.sleep(_INTER_CASE_SLEEP_S)
        try:
            if args.http:
                payload, latency_ms = _run_case_over_http(case, args.http)
            else:
                payload, latency_ms = _run_case_in_process(case)
        except Exception as exc:
            print(f"  {case.id}: ERROR {type(exc).__name__}: {str(exc)[:200]}")
            rows.append({"id": case.id, "error": str(exc)[:400]})
            continue

        metrics = _evaluate(case, payload)
        confidence_pct = payload["result"]["confidence_pct"]
        premium = payload.get("premium_fallback_used", False)
        print(_format_row(case.id, latency_ms, metrics, confidence_pct, premium))

        for m in metrics:
            if m.passed is False:
                print(f"    └─ {m.name}: {m.details}")

        row_passed = all(m.passed for m in metrics)
        if row_passed:
            pass_count += 1

        rows.append({
            "id": case.id,
            "latency_ms": latency_ms,
            "passed": row_passed,
            "metrics": [m.__dict__ for m in metrics],
            "result_summary": payload["result"]["summary"][:200],
            "confidence_pct": payload["result"]["confidence_pct"],
            "premium_fallback_used": payload.get("premium_fallback_used", False),
            "prompt_version": payload.get("prompt_version"),
        })
        for m in metrics:
            metric_totals.setdefault(m.name, []).append(m.passed)

    print(f"\n{'─' * 70}")
    print(f"  {pass_count}/{len(cases)} cases passing all metrics")
    for name, results in metric_totals.items():
        print(f"  {name}: {sum(results)}/{len(results)}")

    if args.output:
        args.output.write_text(
            json.dumps(
                {
                    "cases_total": len(cases),
                    "cases_passing": pass_count,
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n  Report → {args.output}")

    return 0 if pass_count == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
