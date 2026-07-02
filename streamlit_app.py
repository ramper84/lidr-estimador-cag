"""
Streamlit client — conversational estimation sessions.

Each page load creates a session (POST /api/v1/sessions).  Subsequent
submissions call POST /api/v1/sessions/{session_id}/estimate as
multipart/form-data (transcript + optional PDF/DOCX attachments).

Session state keys
------------------
session_id         str | None   — current API session id
conversation       list[dict]   — turns: {transcript, result, warnings, output_format_value}
project_metadata   dict | None  — last known ProjectMetadata from the API
last_meta          dict | None  — latency/model info from the last turn
"""

from pathlib import Path

import httpx
import streamlit as st

from app.config import settings
from app.logging_config import configure_logging

configure_logging()
from app.schemas import DetailLevel, OutputFormat, ProjectType
from app.services.sessions import MAX_TURNS

st.set_page_config(page_title="Estimador CAG", page_icon="📊", layout="wide")

_API = settings.api_base_url

_LABELS = {
    ProjectType.MOBILE_APP: "Mobile App",
    ProjectType.WEB_SAAS: "Web SaaS",
    ProjectType.INTERNAL_TOOL: "Internal Tool",
    ProjectType.DATA_PIPELINE: "Data Pipeline",
    DetailLevel.SUMMARY: "Summary",
    DetailLevel.MEDIUM: "Medium",
    DetailLevel.DETAILED: "Detailed",
    OutputFormat.PHASES_TABLE: "Phases Table",
    OutputFormat.LINE_ITEMS: "Line Items",
    OutputFormat.NARRATIVE: "Narrative",
}


# ── session management ────────────────────────────────────────────────────────

def _create_session() -> str | None:
    try:
        r = httpx.post(f"{_API}/api/v1/sessions", timeout=10)
        r.raise_for_status()
        return r.json()["session_id"]
    except Exception as exc:
        st.error(f"Cannot reach API server ({_API}): {exc}")
        return None


def _init_session() -> None:
    sid = _create_session()
    st.session_state.session_id = sid
    st.session_state.conversation = []
    st.session_state.project_metadata = None
    st.session_state.last_meta = None
    st.session_state.submit_error = None


def _reset_session() -> None:
    for key in ("session_id", "conversation", "project_metadata", "last_meta", "submit_error"):
        st.session_state.pop(key, None)
    # Reset the file uploader by cycling its key
    st.session_state.upload_key = st.session_state.get("upload_key", 0) + 1
    _init_session()


if "session_id" not in st.session_state:
    _init_session()
elif "submit_error" not in st.session_state:
    st.session_state.submit_error = None


# ── result renderer ───────────────────────────────────────────────────────────

def _render_estimation(result: dict, output_format_value: str) -> None:
    st.markdown(result["summary"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Duration", f"{result['total_duration_weeks']} weeks")
    c2.metric("Cost", f"${result['total_cost_usd']:,}")
    c3.metric("Confidence", f"{result['confidence_pct']}%")

    phases = result["phases"]

    if output_format_value == OutputFormat.PHASES_TABLE.value:
        st.table([
            {
                "Phase": p["name"],
                "Weeks": p["duration_weeks"],
                "Cost (USD)": f"${p['cost_usd']:,}",
                "Confidence": f"{p['confidence_pct']}%",
            }
            for p in phases
        ])
        for p in phases:
            if p.get("assumptions"):
                with st.expander(f"{p['name']} — assumptions"):
                    for a in p["assumptions"]:
                        st.markdown(f"- {a}")

    elif output_format_value == OutputFormat.LINE_ITEMS.value:
        for p in phases:
            st.markdown(
                f"- **{p['name']}** — {p['duration_weeks']}w · "
                f"${p['cost_usd']:,} · {p['confidence_pct']}% confidence"
            )
            for a in p.get("assumptions", []):
                st.markdown(f"  - *{a}*")

    elif output_format_value == OutputFormat.NARRATIVE.value:
        with st.expander("Phase breakdown", expanded=True):
            for p in phases:
                st.markdown(
                    f"**{p['name']}** — {p['duration_weeks']} weeks · "
                    f"${p['cost_usd']:,} · {p['confidence_pct']}% confidence"
                )
                for a in p.get("assumptions", []):
                    st.caption(f"↳ {a}")


# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    sid = st.session_state.get("session_id")
    turn_count = len(st.session_state.get("conversation", []))
    window_size = settings.conversation_window_size or MAX_TURNS

    if st.button("Nueva conversación", use_container_width=True, type="primary"):
        _reset_session()
        st.rerun()

    st.caption(
        f"Session `{sid[:8]}…`" if sid else "No session"
    )
    st.caption(f"Turn **{turn_count}** / window {window_size}")

    st.divider()

    # ── Project memory ─────────────────────────────────────────────────────
    st.subheader("Project Memory")
    st.caption("Extracted from conversation — injected into every system prompt.")

    pm = st.session_state.get("project_metadata")
    if pm:
        if pm.get("project_name"):
            st.metric("Project", pm["project_name"])
        if pm.get("assumed_team_size"):
            st.metric("Team size", f"{pm['assumed_team_size']} dev(s)")
        if pm.get("mentioned_technologies"):
            techs = pm["mentioned_technologies"]
            st.markdown("**Stack:** " + " · ".join(f"`{t}`" for t in techs))
        if pm.get("agreed_scope"):
            with st.expander("Agreed scope (latest)", expanded=False):
                st.caption(pm["agreed_scope"])
    else:
        st.caption("Empty — will populate after the first turn.")

    st.divider()

    # ── Generation settings ────────────────────────────────────────────────
    st.subheader("Generation Settings")
    prompt_version = st.selectbox("Prompt version", ["v1", "v2"])

    _tpl = Path("app/prompts/estimation") / prompt_version / "system.j2"
    _src = _tpl.read_text() if _tpl.exists() else "Template not found."
    with st.expander("System Prompt Template", expanded=False):
        st.text_area(
            label="_tpl",
            value=_src,
            height=300,
            disabled=True,
            label_visibility="collapsed",
        )

    # ── Last turn metrics ──────────────────────────────────────────────────
    if lm := st.session_state.get("last_meta"):
        st.divider()
        st.subheader("Last Turn")
        model_label = lm.get("model", settings.llm_model)
        if lm.get("premium_fallback_used"):
            model_label = settings.llm_premium_model
        col_m, col_c = st.columns(2)
        col_m.metric("Model", model_label)
        if lm.get("confidence_pct") is not None:
            col_c.metric("Confidence", f"{lm['confidence_pct']}%")
        if lm.get("latency_ms"):
            st.metric("Latency", f"{lm['latency_ms']:.0f} ms")
        if lm.get("premium_fallback_used"):
            st.info(
                f"**Premium model used** — low confidence triggered upgrade "
                f"to `{lm.get('premium_model_used', 'premium')}`."
            )
        if lm.get("warnings"):
            st.warning(f"{len(lm['warnings'])} output warning(s)")


# ── page title ────────────────────────────────────────────────────────────────

st.title("Estimador CAG")
st.caption(f"Provider: **{settings.llm_provider}** | Model: **{settings.llm_model}**")

if not st.session_state.get("session_id"):
    st.warning("No active session. Make sure the API server is running and refresh the page.")
    st.stop()


# ── conversation history ──────────────────────────────────────────────────────

conversation = st.session_state.get("conversation", [])
if conversation:
    st.subheader("Conversation")
    for i, turn in enumerate(conversation):
        preview = turn["transcript"][:70] + ("…" if len(turn["transcript"]) > 70 else "")
        is_latest = i == len(conversation) - 1
        with st.expander(f"Turn {i + 1} — {preview}", expanded=is_latest):
            for w in turn.get("warnings", []):
                st.warning(w)
            result = turn.get("result")
            if result:
                if result.get("confidence_pct") == 0:
                    st.info(result.get("summary", "Could not estimate."))
                else:
                    _render_estimation(result, turn.get("output_format_value", "phases_table"))
            else:
                st.warning("Result not available.")
    st.divider()


# ── input form ────────────────────────────────────────────────────────────────

st.subheader("New turn" if conversation else "Start estimation")

# st.file_uploader must live OUTSIDE the form: Streamlit resets form widgets
# with clear_on_submit=True before Python reads them, so files would always
# appear as an empty list inside the form on submit.
# Clearing is handled manually via an incrementing key stored in session_state.
if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0

uploaded_files = st.file_uploader(
    "Attachments — PDF or DOCX (optional)",
    type=["pdf", "docx"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.upload_key}",
)

with st.form("turn_form", clear_on_submit=True):
    transcript = st.text_area(
        "Transcript / description",
        height=160,
        placeholder=(
            "Paste the meeting transcript or describe the project. "
            "Each submission is one turn — the model remembers prior context."
        ),
    )
    col1, col2, col3 = st.columns(3)
    project_type = col1.selectbox(
        "Project type", list(ProjectType), format_func=lambda v: _LABELS[v]
    )
    detail_level = col2.selectbox(
        "Detail level", list(DetailLevel), format_func=lambda v: _LABELS[v], index=1
    )
    output_format = col3.selectbox(
        "Output format", list(OutputFormat), format_func=lambda v: _LABELS[v]
    )
    submitted = st.form_submit_button("Generate estimation", use_container_width=True)


# ── submission handler ────────────────────────────────────────────────────────

if submitted:
    # Clear any error from the previous attempt on every new submission.
    st.session_state.submit_error = None
    st.session_state.last_meta = None  # clear sidebar warnings too

    has_files = bool(uploaded_files)
    if not has_files and len(transcript.strip()) < 20:
        st.session_state.submit_error = (
            "Transcript must be at least 20 characters, or attach a PDF/DOCX document."
        )
    else:
        sid = st.session_state.session_id
        url = f"{_API}/api/v1/sessions/{sid}/estimate?prompt_version={prompt_version}"

        form_data = {
            "transcript": transcript.strip(),
            "project_type": project_type.value,
            "detail_level": detail_level.value,
            "output_format": output_format.value,
        }
        files = [
            ("attachments", (f.name, f.getvalue(), f.type))
            for f in (uploaded_files or [])
        ]

        body: dict | None = None
        with st.spinner("Generating estimation…"):
            try:
                resp = httpx.post(
                    url,
                    data=form_data,
                    files=files or None,
                    timeout=120,
                )
                resp.raise_for_status()
                body = resp.json()
            except httpx.HTTPStatusError as exc:
                detail = exc.response.json().get("detail", str(exc))
                if isinstance(detail, dict) and "reasons" in detail:
                    st.session_state.submit_error = (
                        "Request blocked: " + " · ".join(detail["reasons"])
                    )
                else:
                    st.session_state.submit_error = (
                        f"API error {exc.response.status_code}: {detail}"
                    )
            except Exception as exc:
                st.session_state.submit_error = f"Connection error: {exc}"

        if body is not None:
            if pm := body.get("project_metadata"):
                st.session_state.project_metadata = pm

            st.session_state.last_meta = {
                "model": body.get("premium_model_used") or settings.llm_model,
                "latency_ms": None,
                "warnings": body.get("warnings", []),
                "premium_fallback_used": body.get("premium_fallback_used", False),
                "premium_model_used": body.get("premium_model_used"),
                "confidence_pct": body.get("result", {}).get("confidence_pct"),
            }

            # Derive a display label for the conversation history
            transcript_label = (
                transcript.strip()
                if transcript.strip()
                else f"[{len(files)} attachment(s)]"
            )
            st.session_state.conversation.append({
                "transcript": transcript_label,
                "result": body.get("result"),
                "warnings": body.get("warnings", []),
                "output_format_value": output_format.value,
                "prompt_version": body.get("prompt_version", prompt_version),
            })
            # Cycle the upload key so the file uploader renders empty next run
            st.session_state.upload_key = st.session_state.get("upload_key", 0) + 1
            st.rerun()

# Render any error below the form — persists until the next submit or reset.
if st.session_state.get("submit_error"):
    st.error(st.session_state.submit_error)
