"""LLM-based metadata extraction — updates ProjectMetadata after each session turn.

Approach: a second, cheap LLM call (`METADATA_EXTRACTOR_MODEL`) reads the latest
transcript + assistant estimation + metadata accumulated so far, and returns a
*partial* ProjectMetadata (nulls mean "unchanged this turn"). The result is
merged onto the previous metadata via `ProjectMetadata.merge_with` — scalar
overwrite-if-non-null for project_name/assumed_team_size/agreed_scope, union
for mentioned_technologies.

Why an LLM extractor over regex: the earlier heuristic (keyword lists + set-once
locking) could never correct a wrong project_name/team_size once set, and
couldn't distinguish "user restated the same tech stack" from "user pivoted to
a new one" — a pivot just accreted both. Trusting the LLM to return null when
unsure, and to overwrite when it has grounds to, lets metadata track the
project's *current* state rather than only ever growing.

If extraction fails for any reason (LLM timeout, malformed JSON), we log the
failure and return the previous metadata unchanged. Losing one turn of
metadata refresh is acceptable — the conversation keeps working.
"""

import re

import structlog

from app.config import settings
from app.prompts.loader import render_metadata_extraction_prompt
from app.schemas import EstimationResult, ProjectMetadata
from app.services.llm_service import complete_messages

log = structlog.get_logger()


def _extract_json(text: str) -> str:
    """Strip a markdown code fence if the LLM wrapped the JSON in one."""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    return text


async def update_metadata(
    previous: ProjectMetadata,
    transcript: str,
    result: EstimationResult,
) -> ProjectMetadata:
    """Run the extractor and return `previous.merge_with(extracted)`.

    On failure: log + return `previous` so a single bad extraction doesn't
    cascade or freeze the session.
    """
    system, user = render_metadata_extraction_prompt(
        transcript=transcript,
        result=result,
        previous=previous,
    )

    try:
        raw = await complete_messages(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            model=settings.metadata_extractor_model,
        )
        extracted = ProjectMetadata.model_validate_json(_extract_json(raw))
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "metadata_extraction_failed",
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )
        return previous

    merged = previous.merge_with(extracted)
    log.info(
        "metadata_extraction_completed",
        model=settings.metadata_extractor_model,
        project_name=merged.project_name,
        team_size=merged.assumed_team_size,
        tech_count=len(merged.mentioned_technologies),
    )
    return merged
