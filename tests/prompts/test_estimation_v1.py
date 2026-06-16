"""
Template tests for the estimation v1 prompts — verify rendering logic only.
No LLM calls: these check the Jinja output, not the model's response.
"""

from app.prompts.loader import render_estimation_prompt
from app.schemas import DetailLevel, EstimationRequest, OutputFormat, ProjectType


def _request(**overrides) -> EstimationRequest:
    defaults = dict(
        description=(
            "A web platform for freelancers to track time across clients "
            "and generate invoices automatically."
        ),
        project_type=ProjectType.WEB_SAAS,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
    )
    defaults.update(overrides)
    return EstimationRequest(**defaults)


def test_description_appears_inside_project_description_block():
    description = "UNIQUE_MARKER_8f3c: a logistics dispatch tool for regional couriers."
    _, user = render_estimation_prompt(_request(description=description))

    assert "## Project Description" in user
    block = user.split("## Project Description", 1)[1]
    assert description in block


def test_phases_table_keyword_present_only_for_that_format():
    system_phases, _ = render_estimation_prompt(_request(output_format=OutputFormat.PHASES_TABLE))
    system_narrative, _ = render_estimation_prompt(_request(output_format=OutputFormat.NARRATIVE))

    assert "phases_table" in system_phases
    assert "phases_table" not in system_narrative


def test_detailed_adds_per_phase_assumptions_instruction_summary_does_not():
    system_detailed, _ = render_estimation_prompt(_request(detail_level=DetailLevel.DETAILED))
    system_summary, _ = render_estimation_prompt(_request(detail_level=DetailLevel.SUMMARY))

    assert "broken down by individual phase" in system_detailed
    assert "broken down by individual phase" not in system_summary
