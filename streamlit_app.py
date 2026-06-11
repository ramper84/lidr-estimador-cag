import streamlit as st

from app.config import settings
from app.logging_config import configure_logging

configure_logging()
from app.services.llm_service import StreamResult, stream_estimate

st.set_page_config(page_title="Estimador CAG", page_icon="📊", layout="wide")
st.title("Estimador CAG")
st.caption(f"Provider: **{settings.llm_provider}** | Model: **{settings.llm_model}**")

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
        stream_result = StreamResult()
        estimation_text = st.write_stream(stream_estimate(transcript, stream_result))
        meta = {
            "model": stream_result.model,
            "input_tokens": stream_result.input_tokens,
            "output_tokens": stream_result.output_tokens,
            "cost": stream_result.estimated_cost_usd,
            "latency_ms": stream_result.latency_ms,
            "cache_hit": stream_result.cache_hit,
            "cache_level": stream_result.cache_level,
        }
        cache_tag = f" · Cache: {stream_result.cache_level}" if stream_result.cache_hit else ""
        st.caption(
            f"Model: {stream_result.model} | "
            f"Tokens: {stream_result.input_tokens}↑ {stream_result.output_tokens}↓ | "
            f"Cost: ${stream_result.estimated_cost_usd:.6f} | "
            f"Latency: {stream_result.latency_ms:.0f} ms{cache_tag}"
        )

    st.session_state.messages.append(
        {"role": "assistant", "content": estimation_text, "meta": meta}
    )
