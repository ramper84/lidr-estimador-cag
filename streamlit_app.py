import json

import httpx
import streamlit as st

from app.config import settings
from app.context.examples import ESTIMATION_EXAMPLES
from app.logging_config import configure_logging

configure_logging()
from app.services.llm_service import SYSTEM_PROMPT

st.set_page_config(page_title="Estimador CAG", page_icon="📊", layout="wide")
st.title("Estimador CAG")
st.caption(f"Provider: **{settings.llm_provider}** | Model: **{settings.llm_model}**")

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

    st.header("Last Call Metrics")
    if "last_meta" in st.session_state:
        m = st.session_state.last_meta
        st.metric("Model", m["model"])
        col1, col2 = st.columns(2)
        col1.metric("Input tokens", m["input_tokens"])
        col2.metric("Output tokens", m["output_tokens"])
        st.metric("Latency", f"{m['latency_ms']:.0f} ms")
        if m.get("cache_hit"):
            st.success(f"Cache: {m['cache_level']}")
    else:
        st.caption("No calls yet.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "meta" in msg:
            m = msg["meta"]
            cache_tag = f" · Cache: {m['cache_level']}" if m.get("cache_hit") else ""
            st.caption(
                f"Model: {m['model']} | "
                f"Tokens: {m['input_tokens']}↑ {m['output_tokens']}↓ | "
                f"Cost: ${m['cost']:.6f} | "
                f"Latency: {m['latency_ms']:.0f} ms{cache_tag}"
            )

if transcript := st.chat_input("Paste a meeting transcript here…"):
    st.session_state.messages.append({"role": "user", "content": transcript})
    with st.chat_message("user"):
        st.markdown(transcript)

    with st.chat_message("assistant"):
        meta: dict = {}

        def _sse_stream():
            url = f"{settings.api_base_url}/api/v1/estimate/stream"
            with httpx.stream("POST", url, json={"transcription": transcript}, timeout=120) as r:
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

        cache_tag = f" · Cache: {meta.get('cache_level', '')}" if meta.get("cache_hit") else ""
        st.caption(
            f"Model: {meta.get('model', '')} | "
            f"Tokens: {meta.get('input_tokens', 0)}↑ {meta.get('output_tokens', 0)}↓ | "
            f"Cost: ${meta.get('estimated_cost_usd', 0):.6f} | "
            f"Latency: {meta.get('latency_ms', 0):.0f} ms{cache_tag}"
        )

    sidebar_meta = {
        "model": meta.get("model", ""),
        "input_tokens": meta.get("input_tokens", 0),
        "output_tokens": meta.get("output_tokens", 0),
        "cost": meta.get("estimated_cost_usd", 0),
        "latency_ms": meta.get("latency_ms", 0),
        "cache_hit": meta.get("cache_hit", False),
        "cache_level": meta.get("cache_level", ""),
    }
    st.session_state.last_meta = sidebar_meta
    st.session_state.messages.append(
        {"role": "assistant", "content": estimation_text, "meta": sidebar_meta}
    )
