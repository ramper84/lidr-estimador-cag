import json
from pathlib import Path

import httpx
import streamlit as st
from pydantic import ValidationError

from app.config import settings
from app.logging_config import configure_logging

configure_logging()
from app.schemas import DetailLevel, EstimationRequest, OutputFormat, ProjectType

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


def _render_estimation(result: dict, output_format_value: str) -> None:
    """Render an EstimationResult dict based on the requested output_format."""
    st.markdown(result["summary"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Duration", f"{result['total_duration_weeks']} weeks")
    c2.metric("Cost", f"${result['total_cost_usd']:,}")
    c3.metric("Confidence", f"{result['confidence_pct']}%")

    phases = result["phases"]

    if output_format_value == OutputFormat.PHASES_TABLE.value:
        st.table(
            [
                {
                    "Phase": p["name"],
                    "Weeks": p["duration_weeks"],
                    "Cost (USD)": f"${p['cost_usd']:,}",
                    "Confidence": f"{p['confidence_pct']}%",
                }
                for p in phases
            ]
        )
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


with st.sidebar:
    st.header("Generation Settings")
    prompt_version = st.selectbox("Prompt version", ["v1", "v2"])

    _template_path = Path("app/prompts/estimation") / prompt_version / "system.j2"
    _template_source = _template_path.read_text() if _template_path.exists() else "Template not found."

    with st.expander("System Prompt Template", expanded=False):
        st.text_area(
            label="system_template",
            value=_template_source,
            height=300,
            disabled=True,
            label_visibility="collapsed",
        )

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
    placeholder = st.empty()
    placeholder.info("Generating estimation…")

    def _sse_stream():
        url = f"{settings.api_base_url}/api/v1/estimate/stream?prompt_version={prompt_version}"
        with httpx.stream("POST", url, json=request.model_dump(mode="json"), timeout=120) as r:
            event_type = "message"
            data_lines: list[str] = []

            for line in r.iter_lines():
                if line == "":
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

    try:
        # consume the stream (tokens are not rendered — result comes via meta)
        for _ in _sse_stream():
            pass
    except Exception as e:
        placeholder.empty()
        st.error(f"Error: {e}")
        st.stop()

    placeholder.empty()

    result_meta = {
        "prompt_version": meta.get("prompt_version", prompt_version),
        "project_type": _LABELS[project_type],
        "detail_level": _LABELS[detail_level],
        "output_format": _LABELS[output_format],
        "output_format_value": output_format.value,
        "model": meta.get("model", ""),
        "cost": meta.get("estimated_cost_usd", 0),
        "latency_ms": meta.get("latency_ms", 0),
        "cache_hit": meta.get("cache_hit", False),
        "cache_level": meta.get("cache_level", ""),
        "fallback_used": meta.get("fallback_used", False),
        "result": meta.get("result"),
        "warnings": meta.get("warnings", []),
    }
    st.session_state.last_meta = result_meta
    st.session_state.last_result = result_meta
    st.rerun()

if st.session_state.last_result:
    r = st.session_state.last_result
    with st.container(border=True):
        st.caption(
            f"{r['project_type']} · {r['detail_level']} · "
            f"{r['output_format']} · prompt {r['prompt_version']}"
        )
        for w in r.get("warnings", []):
            st.warning(w)
        if r.get("result"):
            result = r["result"]
            if result.get("confidence_pct", 100) == 0:
                # Filter policy: model couldn't estimate — show the explanation clearly
                st.info(result.get("summary", "This project could not be estimated."))
            else:
                _render_estimation(result, r.get("output_format_value", "phases_table"))
        else:
            st.warning("Result not available — the LLM may have returned invalid JSON.")
