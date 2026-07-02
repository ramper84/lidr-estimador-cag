import hashlib
import json
from functools import lru_cache
from pathlib import Path

import structlog
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas import EstimationRequest, EstimationResult, ProjectMetadata

log = structlog.get_logger()

_PROMPTS_DIR = Path(__file__).parent / "estimation"
_SUMMARY_DIR = Path(__file__).parent / "conversation_summary"


@lru_cache
def _environment(version: str) -> Environment:
    return Environment(
        loader=FileSystemLoader(_PROMPTS_DIR / version),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


@lru_cache
def _summary_environment(version: str) -> Environment:
    return Environment(
        loader=FileSystemLoader(_SUMMARY_DIR / version),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = "v1",
    metadata: ProjectMetadata | None = None,
) -> tuple[str, str]:
    """Render (system, user) prompts for the estimation task at the given template version.

    When *metadata* is provided (session-based calls), the system prompt includes
    a <project_metadata> block with the known project facts so the model can
    maintain consistency across turns without re-reading the full history.
    """
    env = _environment(version)
    context = {
        "description": request.description,
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
        "reference_projects": request.reference_projects,
        "json_schema": json.dumps(EstimationResult.model_json_schema(), indent=2),
        "project_metadata": metadata or ProjectMetadata(),
    }
    system = env.get_template("system.j2").render(**context)
    user = env.get_template("user.j2").render(**context)

    prompt_hash = hashlib.sha256(f"{system}\n{user}".encode()).hexdigest()
    log.info(
        "prompt_rendered",
        prompt_version=version,
        prompt_hash=prompt_hash,
        system_chars=len(system),
        user_chars=len(user),
        has_metadata=metadata is not None and metadata.has_content(),
    )

    return system, user


def render_conversation_summary_prompt(
    previous_summary: str,
    evicted_messages: list[dict],
    version: str = "v1",
) -> tuple[str, str]:
    """Render (system, user) prompts for the cumulative compression summarizer."""
    env = _summary_environment(version)
    context = {
        "previous_summary": previous_summary,
        "evicted_messages": evicted_messages,
    }
    system = env.get_template("system.j2").render(**context)
    user = env.get_template("user.j2").render(**context)
    return system, user
