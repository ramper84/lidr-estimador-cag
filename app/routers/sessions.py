import asyncio
import uuid

import structlog
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from jinja2 import TemplateNotFound

from app.config import settings
from app.guardrails import GuardrailsError, check_input
from app.guardrails import output as output_guardrails
from app.prompts.loader import render_estimation_prompt
from app.routers._common import _parse_result
from app.schemas import (
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
    SessionCreatedResponse,
    SessionInfoResponse,
    TurnObservation,
    _OUT_OF_SCOPE_PREFIX,
)
from app.services.attachment_service import extract_and_build_blocks
from app.services.compression import apply_compression
from app.services.llm_service import LLMResult, estimate_with_messages
from app.services.metadata_extractor import update_metadata
from app.services.sessions import create_session, get_session

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["sessions"])


# ── endpoints ────────────────────────────────────────────────────────────────

@router.post("/sessions", response_model=SessionCreatedResponse, status_code=201)
async def new_session() -> SessionCreatedResponse:
    """Create a new conversational session.

    Returns a session_id (UUID v4) that the client includes in every
    subsequent estimate call so the service can maintain sliding-window
    history and project metadata across turns.

    Sessions are in-process only — a service restart clears all state.
    """
    session = create_session(window_size=settings.conversation_window_size)
    log.info("session_created", session_id=session.session_id)
    return SessionCreatedResponse(session_id=session.session_id)


@router.post(
    "/sessions/{session_id}/estimate",
    response_model=EstimationResponse,
    status_code=200,
)
async def session_estimate(
    session_id: str,
    transcript: str = Form(default="", max_length=10000),
    attachments: list[UploadFile] | None = File(default=None),
    project_type: ProjectType = Form(default=ProjectType.WEB_SAAS),
    detail_level: DetailLevel = Form(default=DetailLevel.MEDIUM),
    output_format: OutputFormat = Form(default=OutputFormat.PHASES_TABLE),
    prompt_version: str = Query(default="v1"),
) -> EstimationResponse:
    """Submit a turn in a conversational estimation session.

    Accepts a meeting transcript and/or file attachments (PDF, DOCX).
    At least one of the two must provide ≥20 characters of content.

    When attachments are present and extracted successfully, the document
    content is the primary estimation input — the transcript (if provided)
    is prepended as an instruction or context note.  When there are no
    attachments, the transcript is the sole input.

    The session's sliding-window history is prepended to every LLM call so the
    model can refine its estimate as the client adds new information. The cache
    is intentionally bypassed: the conversation history changes the effective
    context on every turn, so a transcript-level key would produce wrong hits.
    """
    session = get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found. It may have expired or the service restarted.",
        )

    req_log = log.bind(
        request_id=str(uuid.uuid4()),
        session_id=session_id,
        turn=session.history.turn_count + 1,
        endpoint=f"/api/v1/sessions/{session_id}/estimate",
    )
    req_log.info(
        "session_estimation_received",
        chars=len(transcript),
        has_attachments=bool(attachments),
        project_type=project_type.value,
        prompt_version=prompt_version,
    )

    # ── attachment extraction (Path B: local, provider-agnostic) ─────────────
    # When attachments are provided, the document IS the estimation input.
    # The transcript (if non-empty) becomes an instruction prefix so the LLM
    # understands what the user wants to do with the document.
    # When no attachments are present, the transcript is the sole input.
    attachment_blocks = ""
    if attachments:
        attachment_blocks = await extract_and_build_blocks(attachments)

    if attachment_blocks:
        user_content = (
            (transcript.strip() + "\n" if transcript.strip() else "")
            + attachment_blocks.lstrip()
        )
    else:
        user_content = transcript

    if len(user_content.strip()) < 20:
        raise HTTPException(
            status_code=422,
            detail=(
                "Provide at least 20 characters in the transcript "
                "or attach a readable PDF/DOCX document."
            ),
        )

    # ── input guardrails ──────────────────────────────────────────────────────
    try:
        await asyncio.to_thread(check_input, user_content)
    except GuardrailsError as e:
        req_log.warning("input_blocked", reasons=e.reasons)
        raise HTTPException(
            status_code=400,
            detail={"error": "input_blocked", "reasons": e.reasons},
        )

    # ── render system prompt from current session context ─────────────────────
    # Build a minimal EstimationRequest so render_estimation_prompt() can
    # apply the correct output_format / detail_level conditionals from the
    # Jinja2 template.  The rendered *user* message is discarded — the actual
    # user content is the enriched transcript, not the template's user.j2.
    prompt_request = EstimationRequest(
        # description is used only for system-prompt rendering (output_format /
        # detail_level conditionals).  The actual user content is user_content.
        description=transcript.strip() or "Project specification provided as attachment.",
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
    )
    try:
        system, _ = render_estimation_prompt(
            prompt_request,
            version=prompt_version,
            metadata=session.metadata,
        )
    except TemplateNotFound:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown prompt_version: {prompt_version}",
        )

    # ── build full messages array: history + new user turn ────────────────────
    messages = session.history.to_messages_list(system)
    messages.append({"role": "user", "content": user_content})

    # ── LLM call (cache bypassed — see docstring) ─────────────────────────────
    try:
        llm_result: LLMResult = await estimate_with_messages(messages)
    except Exception as e:
        req_log.error("llm_call_failed", error=str(e))
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")

    # ── parse and validate ────────────────────────────────────────────────────
    try:
        parsed = _parse_result(llm_result.estimation)
    except Exception as e:
        req_log.error("estimation_parse_failed", error=str(e))
        raise HTTPException(
            status_code=502,
            detail=f"LLM returned invalid estimation JSON: {e}",
        )

    # ── confidence-based premium fallback ─────────────────────────────────────
    # Guardrail: only escalate when the result is a genuine (not vague/out-of-
    # scope) estimate for a complex project. Out-of-scope and cheap projects
    # would waste premium tokens without improving quality.
    premium_fallback_used = False
    raw_for_history = llm_result.estimation
    final_llm_result = llm_result
    _is_out_of_scope = (
        parsed.confidence_pct == 0
        or parsed.summary.startswith(_OUT_OF_SCOPE_PREFIX)
    )
    _is_complex = parsed.total_cost_usd >= settings.llm_premium_min_cost_usd
    premium_model_used: str | None = None
    if (
        settings.llm_premium_fallback_enabled
        and parsed.confidence_pct < settings.llm_confidence_threshold
        and not _is_out_of_scope
        and _is_complex
    ):
        # Escalate within the same provider that answered: Anthropic → opus, OpenAI → gpt-4o
        _premium = (
            settings.llm_premium_model_anthropic
            if llm_result.provider == "anthropic"
            else settings.llm_premium_model_openai
        )
        req_log.warning(
            "confidence_fallback_triggered",
            confidence_pct=parsed.confidence_pct,
            threshold=settings.llm_confidence_threshold,
            premium_model=_premium,
            estimated_cost_usd=parsed.total_cost_usd,
        )
        try:
            premium_result = await estimate_with_messages(messages, model_override=_premium)
            parsed = _parse_result(premium_result.estimation)
            raw_for_history = premium_result.estimation
            premium_fallback_used = True
            premium_model_used = _premium
            final_llm_result = premium_result
        except Exception as e:
            req_log.warning("confidence_fallback_failed", error=str(e))
    elif parsed.confidence_pct < settings.llm_confidence_threshold:
        req_log.debug(
            "confidence_fallback_skipped",
            reason="out_of_scope" if _is_out_of_scope else "low_cost",
            confidence_pct=parsed.confidence_pct,
            estimated_cost_usd=parsed.total_cost_usd,
        )

    warnings = output_guardrails.check(parsed, prompt_request)

    # ── update session state ──────────────────────────────────────────────────
    session.metadata = await update_metadata(session.metadata, user_content, parsed)
    session.history.append(user_content, raw_for_history)
    session.total_turns_seen += 1
    # turn_count is a live buffer size, bounded by the window — it plateaus
    # once compression starts evicting. total_turns_seen is a plain counter
    # that never resets, so it keeps reflecting the true turn number.
    turn_index = session.total_turns_seen
    await apply_compression(
        session.history,
        compression_model=settings.compression_model,
        anchor_detection_mode=settings.anchor_detection_mode,
    )
    session.touch()

    # ── unified per-turn observation (Session 6 stress exercise) ─────────────
    # One aggregated event instead of five scattered log lines — trivial to
    # turn into a CSV row without reconciling timestamps across events.
    observation = TurnObservation(
        turn_index=turn_index,
        session_id=session.session_id,
        enriched_transcript_chars=len(user_content),
        attachments_total_chars=len(attachment_blocks),
        messages_in_window=2 * session.history.turn_count
        + (1 if session.history.summary else 0),
        anchors_count=len(session.history.anchors),
        summary_chars=len(session.history.summary or ""),
        tokens_in=final_llm_result.input_tokens,
        tokens_out=final_llm_result.output_tokens,
        cost_usd=final_llm_result.estimated_cost_usd,
        latency_ms=final_llm_result.latency_ms,
        cache_hit_kind="none",
        last_resolved_tier=None,
    )
    req_log.info("turn_observed", **observation.model_dump())

    req_log.debug(
        "session_metadata_updated",
        project_name=session.metadata.project_name,
        team_size=session.metadata.assumed_team_size,
        technologies=session.metadata.mentioned_technologies,
    )

    req_log.info(
        "session_estimation_completed",
        turn=session.history.turn_count,
        model=llm_result.model,
        provider=llm_result.provider,
        tokens_in=llm_result.input_tokens,
        tokens_out=llm_result.output_tokens,
        latency_ms=llm_result.latency_ms,
        warnings=len(warnings),
        fallback_used=llm_result.fallback_used,
    )

    return EstimationResponse(
        result=parsed,
        prompt_version=prompt_version,
        warnings=warnings,
        cached=False,
        premium_fallback_used=premium_fallback_used,
        premium_model_used=premium_model_used,
        project_metadata=session.metadata,
        observation=observation,
    )


@router.get("/sessions/{session_id}", response_model=SessionInfoResponse)
async def session_info(session_id: str) -> SessionInfoResponse:
    """Debug snapshot of a session's current state.

    Added for the Session 6 stress exercise: the stress runner GETs this
    after every turn to check whether facts introduced earlier in the
    conversation still survive in project metadata (MemoryDriftMetric).
    """
    session = get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found. It may have expired or the service restarted.",
        )
    return SessionInfoResponse(
        session_id=session.session_id,
        message_count=2 * session.history.turn_count
        + (1 if session.history.summary else 0),
        max_turns=session.history.window_size,
        metadata=session.metadata,
        anchors_count=len(session.history.anchors),
        summary_chars=len(session.history.summary or ""),
    )
