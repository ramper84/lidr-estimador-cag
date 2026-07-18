from enum import Enum

from pydantic import BaseModel, Field, model_validator


class ProjectMetadata(BaseModel):
    """Known facts about a project, accumulated across session turns.

    Injected into the system prompt on every turn so the LLM maintains
    consistency without the caller re-stating facts that were already
    established earlier in the conversation.

    Populated by the LLM-based extractor in `services/metadata_extractor.py`,
    one partial (nulls = "unchanged") extraction per turn, merged onto the
    running metadata via `merge_with`.
    """

    project_name: str | None = None
    assumed_team_size: int | None = None
    mentioned_technologies: list[str] = Field(default_factory=list)
    agreed_scope: str | None = None

    def has_content(self) -> bool:
        return bool(
            self.project_name
            or self.assumed_team_size
            or self.mentioned_technologies
            or self.agreed_scope
        )

    def merge_with(self, update: "ProjectMetadata") -> "ProjectMetadata":
        """Return a new metadata where non-null fields from `update` win,
        and `mentioned_technologies` is the case-insensitive union.

        Scalar overwrite + list union: the extractor is allowed to refine or
        correct the project name, team size, and scope as the conversation
        clarifies or contradicts them, while technologies only ever accumulate.
        """
        merged_tech = list(self.mentioned_technologies)
        seen = {t.lower() for t in merged_tech}
        for tech in update.mentioned_technologies:
            if tech.lower() not in seen:
                merged_tech.append(tech)
                seen.add(tech.lower())

        return ProjectMetadata(
            project_name=update.project_name or self.project_name,
            assumed_team_size=update.assumed_team_size or self.assumed_team_size,
            mentioned_technologies=merged_tech,
            agreed_scope=update.agreed_scope or self.agreed_scope,
        )


class ProjectType(str, Enum):
    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"


class DetailLevel(str, Enum):
    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"


class OutputFormat(str, Enum):
    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"


class ReferenceProject(BaseModel):
    name: str
    summary: str
    actual_hours: int


class Phase(BaseModel):
    name: str
    duration_weeks: int = Field(ge=1, le=52)
    cost_usd: int = Field(ge=0)
    confidence_pct: int = Field(ge=0, le=100)
    assumptions: list[str]


_OUT_OF_SCOPE_PREFIX = "Out of scope:"


class EstimationResult(BaseModel):
    summary: str
    total_duration_weeks: int = Field(ge=0)  # 0 is valid for Filter policy (out-of-scope)
    total_cost_usd: int = Field(ge=0)
    confidence_pct: int = Field(ge=0, le=100)
    phases: list[Phase]

    @model_validator(mode="after")
    def low_confidence_must_be_explicit(self) -> "EstimationResult":
        """Fix-with-retry policy: confidence 1–29 without an explicit out-of-scope marker
        is a contract violation — the model silently returned a low estimate without saying why.

        confidence=0 is exempt: it means a full refusal (Filter policy) and the model
        may express that in any wording, not necessarily starting with _OUT_OF_SCOPE_PREFIX.
        """
        if 0 < self.confidence_pct < 30 and not self.summary.startswith(_OUT_OF_SCOPE_PREFIX):
            raise ValueError(
                f"confidence_pct={self.confidence_pct} is below 30 but summary does not start "
                f"with {_OUT_OF_SCOPE_PREFIX!r}. Either raise confidence or mark as out of scope."
            )
        return self

    @model_validator(mode="after")
    def total_must_match_sum_of_phases(self) -> "EstimationResult":
        sum_weeks = sum(p.duration_weeks for p in self.phases)
        sum_cost = sum(p.cost_usd for p in self.phases)

        if abs(sum_weeks - self.total_duration_weeks) > 1:
            raise ValueError(
                f"total_duration_weeks ({self.total_duration_weeks}) "
                f"does not match sum of phases ({sum_weeks})"
            )

        if self.total_cost_usd > 0:
            if abs(sum_cost - self.total_cost_usd) / self.total_cost_usd > 0.05:
                raise ValueError(
                    f"total_cost_usd ({self.total_cost_usd}) "
                    f"does not match sum of phases ({sum_cost})"
                )
        elif sum_cost != 0:
            raise ValueError(
                f"total_cost_usd is 0 but phases sum to {sum_cost}"
            )

        return self


class EstimationRequest(BaseModel):
    description: str = Field(min_length=20, max_length=2000)
    project_type: ProjectType
    detail_level: DetailLevel
    output_format: OutputFormat
    reference_projects: list[ReferenceProject] | None = None


class TurnObservation(BaseModel):
    """Unified per-turn telemetry for the conversational estimation endpoint.

    Session 6 (stress exercise): consolidates what used to be five scattered
    log lines (cache_hit, llm_call_completed, history_compressed,
    summarizer_completed, session_estimation_received) into a single event,
    so a CSV can be built from one pass without reconciling timestamps.

    ``cache_hit_kind`` is always "none" — the conversational endpoint bypasses
    both caches by design (see session_estimate() docstring). ``last_resolved_tier``
    is always None — this repo never implemented a dynamic audience-tier
    resolver; the field is kept for parity with the exercise's schema.
    """

    turn_index: int = Field(ge=1)
    session_id: str
    enriched_transcript_chars: int = Field(ge=0)
    attachments_total_chars: int = Field(ge=0)
    messages_in_window: int = Field(ge=0)
    anchors_count: int = Field(ge=0)
    summary_chars: int = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    cache_hit_kind: str = "none"
    last_resolved_tier: str | None = None


class EstimationResponse(BaseModel):
    result: EstimationResult
    prompt_version: str
    warnings: list[str] = []
    cached: bool = False
    premium_fallback_used: bool = False
    premium_model_used: str | None = None  # set when premium fallback fired
    project_metadata: "ProjectMetadata | None" = None  # populated by session endpoints only
    observation: TurnObservation | None = None  # populated by session endpoints only


class SessionCreatedResponse(BaseModel):
    session_id: str


class SessionInfoResponse(BaseModel):
    """Debug snapshot of a session's state, used by the stress eval runner
    (MemoryDriftMetric) to check whether facts introduced in earlier turns
    still survive in project metadata / anchors / summary."""

    session_id: str
    message_count: int
    max_turns: int
    metadata: ProjectMetadata
    anchors_count: int
    summary_chars: int
