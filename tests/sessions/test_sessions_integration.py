"""
Integration tests for the conversational session endpoints.

These tests mock estimate_with_messages (main estimation call) and
complete_messages (the metadata extractor's second LLM call) so they run
without API keys or network access, but exercise the real FastAPI routing,
guardrail, session store, history window, metadata extractor, and attachment
extraction layers.
"""

import io
import json
from unittest.mock import AsyncMock, patch

import docx
import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.services.llm_service import LLMResult
from app.services.sessions import MAX_TURNS

# ── shared fixtures ───────────────────────────────────────────────────────────

_ESTIMATION_JSON = json.dumps({
    "summary": "A standard web SaaS platform.",
    "total_duration_weeks": 12,
    "total_cost_usd": 60000,
    "confidence_pct": 75,
    "phases": [
        {
            "name": "Planning",
            "duration_weeks": 2,
            "cost_usd": 10000,
            "confidence_pct": 90,
            "assumptions": ["Requirements signed off"],
        },
        {
            "name": "Backend",
            "duration_weeks": 5,
            "cost_usd": 25000,
            "confidence_pct": 72,
            "assumptions": ["API-first approach"],
        },
        {
            "name": "Frontend",
            "duration_weeks": 3,
            "cost_usd": 18000,
            "confidence_pct": 70,
            "assumptions": ["Design system provided"],
        },
        {
            "name": "QA & Deploy",
            "duration_weeks": 2,
            "cost_usd": 7000,
            "confidence_pct": 80,
            "assumptions": ["CI/CD ready"],
        },
    ],
})


_EMPTY_METADATA_JSON = json.dumps({
    "project_name": None,
    "assumed_team_size": None,
    "mentioned_technologies": [],
    "agreed_scope": None,
})


def _llm_result(text: str = _ESTIMATION_JSON) -> LLMResult:
    return LLMResult(
        estimation=text,
        model="gpt-4o-mini",
        provider="openai",
        input_tokens=500,
        output_tokens=200,
        estimated_cost_usd=0.001,
        latency_ms=900.0,
        fallback_used=False,
    )


@pytest.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


@pytest.fixture
def mock_llm():
    """Patch estimate_with_messages and the metadata extractor's LLM call.

    complete_messages defaults to returning empty metadata (all null) —
    tests that care about extracted content override it locally.
    """
    with patch(
        "app.routers.sessions.estimate_with_messages",
        new_callable=AsyncMock,
        return_value=_llm_result(),
    ) as m, patch(
        "app.services.metadata_extractor.complete_messages",
        new_callable=AsyncMock,
        return_value=_EMPTY_METADATA_JSON,
    ):
        yield m


@pytest.fixture
def capture_llm():
    """Patch estimate_with_messages; expose captured messages arrays per call.

    Also patches the metadata extractor's LLM call (empty metadata) so these
    tests stay hermetic — they don't assert on project_metadata content.
    """
    captured: list[list[dict]] = []

    async def _fake(messages: list[dict]) -> LLMResult:
        captured.append([dict(m) for m in messages])  # snapshot
        return _llm_result()

    with patch("app.routers.sessions.estimate_with_messages", side_effect=_fake), patch(
        "app.services.metadata_extractor.complete_messages",
        new_callable=AsyncMock,
        return_value=_EMPTY_METADATA_JSON,
    ):
        yield captured


# ── helpers ───────────────────────────────────────────────────────────────────

async def _new_session(client) -> str:
    r = await client.post("/api/v1/sessions")
    assert r.status_code == 201, r.json()
    return r.json()["session_id"]


async def _estimate(client, sid: str, transcript: str, files=None) -> dict:
    data = {
        "transcript": transcript,
        "project_type": "web_saas",
        "detail_level": "medium",
        "output_format": "phases_table",
    }
    r = await client.post(
        f"/api/v1/sessions/{sid}/estimate",
        data=data,
        **({"files": files} if files else {}),
    )
    assert r.status_code == 200, r.text
    return r.json()


def _make_docx(text: str) -> bytes:
    """Build an in-memory DOCX with *text* as the first paragraph."""
    buf = io.BytesIO()
    d = docx.Document()
    d.add_paragraph(text)
    d.save(buf)
    return buf.getvalue()


# ── test 1: project_metadata accumulates across turns ────────────────────────

async def test_project_metadata_accumulates_across_turns(client, mock_llm):
    """Turn 1 mentions React + PostgreSQL; turn 2 adds AWS + Redis but stays
    silent on project_name/team_size.

    Simulates the metadata extractor's two calls directly (it's an LLM call,
    not deterministic regex) to verify the wiring: merge_with is applied,
    technologies accumulate, and scalars extracted as null on turn 2 don't
    clobber the values turn 1 already established.
    """
    sid = await _new_session(client)

    turn1_metadata = json.dumps({
        "project_name": "TalentBoard",
        "assumed_team_size": 2,
        "mentioned_technologies": ["React", "PostgreSQL"],
        "agreed_scope": "Build TalentBoard, a web platform with a React frontend and PostgreSQL database.",
    })
    turn2_metadata = json.dumps({
        "project_name": None,
        "assumed_team_size": None,
        "mentioned_technologies": ["AWS", "Redis"],
        "agreed_scope": "Build TalentBoard, hosted on AWS S3 with Redis caching.",
    })

    with patch(
        "app.services.metadata_extractor.complete_messages",
        new_callable=AsyncMock,
        side_effect=[turn1_metadata, turn2_metadata],
    ):
        body1 = await _estimate(
            client, sid,
            "We are building a platform called TalentBoard with a React frontend "
            "and PostgreSQL database. Team of 2 developers.",
        )
        pm1 = body1.get("project_metadata") or {}
        techs1 = {t.lower() for t in pm1.get("mentioned_technologies", [])}

        assert "react" in techs1, f"expected 'react' after turn 1, got {techs1}"
        assert "postgresql" in techs1, f"expected 'postgresql' after turn 1, got {techs1}"

        # Team size and project name extracted from turn 1
        assert pm1.get("assumed_team_size") == 2, (
            f"expected team_size=2, got {pm1.get('assumed_team_size')}"
        )
        assert pm1.get("project_name") == "TalentBoard", (
            f"expected 'TalentBoard', got {pm1.get('project_name')}"
        )

        body2 = await _estimate(
            client, sid,
            "We will also host the service on AWS S3 and use Redis for caching.",
        )
        pm2 = body2.get("project_metadata") or {}
        techs2 = {t.lower() for t in pm2.get("mentioned_technologies", [])}

        # New techs from turn 2 must appear
        assert "aws" in techs2, f"expected 'aws' after turn 2, got {techs2}"
        assert "redis" in techs2, f"expected 'redis' after turn 2, got {techs2}"

        # Techs from turn 1 must be preserved (merge, not replace)
        assert "react" in techs2, f"'react' lost after turn 2, got {techs2}"
        assert "postgresql" in techs2, f"'postgresql' lost after turn 2, got {techs2}"

        # Turn 2 extracted null for these — prior values must survive (merge_with)
        assert pm2.get("project_name") == "TalentBoard", "project_name lost on null turn"
        assert pm2.get("assumed_team_size") == 2, "assumed_team_size lost on null turn"

        # agreed_scope is always the latest non-null extraction
        assert pm2.get("agreed_scope") == (
            "Build TalentBoard, hosted on AWS S3 with Redis caching."
        )


# ── test 2: attachment content reaches the LLM ───────────────────────────────

async def test_attachment_content_reaches_llm(client, capture_llm):
    """Attach a DOCX containing a specific keyword ('Kubernetes').

    The user message sent to the LLM must contain:
      - the extracted document text (Path B: local extraction)
      - the attachment separator that identifies the file

    Both PDF and DOCX are supported by the attachment_service; this test
    uses DOCX because it is the most deterministic to construct in-memory.
    """
    keyword = "Kubernetes orchestration layer"
    docx_bytes = _make_docx(keyword)

    files = [("attachments", ("infra-spec.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))]

    sid = await _new_session(client)
    await _estimate(
        client, sid,
        "We need container orchestration for our microservices backend.",
        files=files,
    )

    assert len(capture_llm) == 1, f"expected 1 LLM call, got {len(capture_llm)}"
    messages = capture_llm[0]

    # The last message in the array is the current user turn
    user_content = messages[-1]["content"]

    assert keyword in user_content, (
        f"Attachment text not found in LLM user message.\n"
        f"Expected: {keyword!r}\n"
        f"Got (first 300 chars): {user_content[:300]!r}"
    )
    assert "--- attachment: infra-spec.docx ---" in user_content, (
        "Attachment separator missing from LLM user message"
    )


# ── test 3: sliding window never exceeds MAX_TURNS ───────────────────────────

async def test_sliding_window_respects_max_turns(client, capture_llm):
    """Send MAX_TURNS + 2 turns; verify the prior-turn pairs in the messages
    array passed to the LLM never exceed MAX_TURNS.

    Structure of the messages array at each call:
        [system, user_1, assistant_1, ..., user_k, assistant_k, user_NEW]
    where k = min(turn_index - 1, MAX_TURNS).

    Prior pairs counted as (len(messages) - 2) // 2:
        -2 removes system and the new user message; //2 divides into pairs.
    """
    sid = await _new_session(client)
    n_turns = MAX_TURNS + 2

    for i in range(n_turns):
        await _estimate(
            client, sid,
            f"Turn {i + 1}: implement feature {i + 1} using React and FastAPI. "
            "The project scope grows with each turn.",
        )

    assert len(capture_llm) == n_turns, (
        f"expected {n_turns} LLM calls, captured {len(capture_llm)}"
    )

    for call_idx, messages in enumerate(capture_llm):
        # System prompt is always first
        assert messages[0]["role"] == "system", (
            f"Call {call_idx + 1}: expected system first, got {messages[0]['role']}"
        )

        # Count prior user/assistant pairs (exclude system + new user at the end)
        prior_pair_count = (len(messages) - 2) // 2
        assert prior_pair_count <= MAX_TURNS, (
            f"Call {call_idx + 1}: {prior_pair_count} prior pairs exceeds "
            f"MAX_TURNS={MAX_TURNS}. messages count={len(messages)}"
        )

    # After enough turns the window is full: the final calls must have exactly MAX_TURNS pairs
    for call_idx in range(MAX_TURNS, n_turns):
        messages = capture_llm[call_idx]
        prior_pair_count = (len(messages) - 2) // 2
        assert prior_pair_count == MAX_TURNS, (
            f"Call {call_idx + 1}: expected exactly {MAX_TURNS} prior pairs "
            f"(window full), got {prior_pair_count}"
        )
