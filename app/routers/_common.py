import json
import re

import structlog
from pydantic import ValidationError

from app.schemas import EstimationResult

log = structlog.get_logger()


def _extract_json(text: str) -> str:
    """Strip a markdown code fence if the LLM wrapped the JSON in one."""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    return text


def _parse_result(raw: str) -> EstimationResult:
    extracted = _extract_json(raw)
    try:
        return EstimationResult.model_validate_json(extracted)
    except ValidationError:
        # LLMs frequently state totals that don't match the sum of their own
        # phases due to rounding.  Auto-correct those two fields from the
        # phase sums and retry validation.  Structural errors (missing fields,
        # wrong types) will raise again on the second attempt.
        data = json.loads(extracted)
        phases = data.get("phases", [])
        sum_weeks = sum(p.get("duration_weeks", 0) for p in phases)
        sum_cost = sum(p.get("cost_usd", 0) for p in phases)
        log.warning(
            "estimation_totals_corrected",
            llm_weeks=data.get("total_duration_weeks"),
            llm_cost=data.get("total_cost_usd"),
            corrected_weeks=sum_weeks or data.get("total_duration_weeks", 1),
            corrected_cost=sum_cost,
        )
        data["total_duration_weeks"] = sum_weeks or data.get("total_duration_weeks", 1)
        data["total_cost_usd"] = sum_cost
        return EstimationResult.model_validate(data)
