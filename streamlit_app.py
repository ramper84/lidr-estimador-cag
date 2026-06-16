import json

import httpx
import streamlit as st
from pydantic import ValidationError

from app.config import settings
from app.context.examples import ESTIMATION_EXAMPLES
from app.logging_config import configure_logging

configure_logging()
from app.schemas import DetailLevel, EstimationRequest, OutputFormat, ProjectType
from app.services.llm_service import SYSTEM_PROMPT

st.set_page_config(page_title="Estimador CAG", page_icon="📊", layout="wide")
st.title("Estimador CAG")
st.caption(f"Provider: **{settings.llm_provider}** | Model: **{settings.llm_model}**")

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

with st.sidebar:
    st.header("Model Context")

    with st.expander("System Prompt", expanded=False):
        st.text_area(
            label="system_prompt",
            value=SYSTEM_PROMPT,
            height=300,
            disabled=True,
            label_visibility="collapsed",
        )

    with st.expander("CAG Examples", expanded=False):
        for i, example in enumerate(ESTIMATION_EXAMPLES, start=1):
            st.subheader(f"Example {i}")
            st.markdown(f"**Meeting summary:** {example['meeting_summary']}")
            st.markdown(example["estimation"])
            if i < len(ESTIMATION_EXAMPLES):
                st.divider()

    st.header("Generation Settings")
    prompt_version = st.selectbox("Prompt version", ["v1", "v2"])

    st.header("Last Estimation")
    if "last_meta" in st.session_state:
        m = st.session_state.last_meta
        st.caption(
            f"{m['project_type']} · {m['detail_level']} · "
            f"{m['output_format']} · prompt {m['prompt_version']}"
        )
        st.metric("Model", m["model"])
        col1, col2 = st.columns(2)
        col1.metric("Cost", f"${m['cost']:.6f}")
        col2.metric("Latency", f"{m['latency_ms']:.0f} ms")
        if m.get("cache_hit"):
            st.success(f"Cache hit: {m['cache_level']}")
        else:
            st.caption("Cache miss")
        if m.get("fallback_used"):
            st.warning("Fallback model was used")
    else:
        st.caption("No estimations yet.")

if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.form("estimation_form"):
    description = st.text_area(
        "Project description",
        max_chars=2000,
        height=150,
        placeholder="Describe the project: goals, key features, constraints… (min. 20 characters)",
    )
    col1, col2, col3 = st.columns(3)
    project_type = col1.selectbox("Project type", list(ProjectType), format_func=lambda v: _LABELS[v])
    detail_level = col2.selectbox("Detail level", list(DetailLevel), format_func=lambda v: _LABELS[v])
    output_format = col3.selectbox("Output format", list(OutputFormat), format_func=lambda v: _LABELS[v])
    submitted = st.form_submit_button("Generate estimation")

if submitted:
    try:
        request = EstimationRequest(
            description=description,
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
        )
    except ValidationError as e:
        st.error(f"Invalid input: {e.errors()[0]['msg']}")
        st.stop()

    meta: dict = {}

    def _sse_stream():
        url = f"{settings.api_base_url}/api/v1/estimate/stream?prompt_version={prompt_version}"
        with httpx.stream("POST", url, json=request.model_dump(mode="json"), timeout=120) as r:
            event_type = "message"
            data_lines: list[str] = []

            for line in r.iter_lines():
                if line == "":
                    # blank line = end of SSE event; dispatch it
                    if data_lines:
                        data = "\n".join(data_lines)
                        if event_type == "meta":
                            meta.update(json.loads(data))
                        elif event_type == "error":
                            raise RuntimeError(data)
                        else:
                            yield data
                    event_type = "message"
                    data_lines = []
                elif line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:"):
                    raw = line[5:]
                    data_lines.append(raw[1:] if raw.startswith(" ") else raw)

    st.caption(f"{_LABELS[project_type]} · {_LABELS[detail_level]} · {_LABELS[output_format]}")
    placeholder = st.empty()
    estimation_text = ""
    try:
        for chunk in _sse_stream():
            estimation_text += chunk
            placeholder.markdown(estimation_text + "▌")
        placeholder.markdown(estimation_text)
    except Exception as e:
        placeholder.empty()
        st.error(f"Error: {e}")
        st.stop()

    result_meta = {
        "prompt_version": meta.get("prompt_version", prompt_version),
        "project_type": _LABELS[project_type],
        "detail_level": _LABELS[detail_level],
        "output_format": _LABELS[output_format],
        "model": meta.get("model", ""),
        "cost": meta.get("estimated_cost_usd", 0),
        "latency_ms": meta.get("latency_ms", 0),
        "cache_hit": meta.get("cache_hit", False),
        "cache_level": meta.get("cache_level", ""),
        "fallback_used": meta.get("fallback_used", False),
    }
    st.session_state.last_meta = result_meta
    st.session_state.last_result = {"text": estimation_text, **result_meta}
    st.rerun()

if st.session_state.last_result:
    r = st.session_state.last_result
    with st.container(border=True):
        st.caption(
            f"{r['project_type']} · {r['detail_level']} · "
            f"{r['output_format']} · prompt {r['prompt_version']}"
        )
        st.markdown(r["text"])
