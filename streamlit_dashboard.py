import json
from datetime import datetime

import streamlit as st

from pipeline1_llm_only import run_pipeline1


st.set_page_config(page_title="Pipeline 1 Dashboard", page_icon="📊", layout="wide")

st.title("Pipeline 1 - LLM-Only Dashboard")
st.caption("Prompt -> Groq API -> Answer + Token/Latency/Cost metrics")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Settings")
    system_prompt = st.text_area(
        "System Prompt",
        value=(
            "You are a helpful assistant. Answer concisely in under 200 words "
            "using bullet points where appropriate."
        ),
        height=130,
    )
    show_raw_json = st.checkbox("Show raw JSON output", value=False)
    clear = st.button("Clear history")
    if clear:
        st.session_state.history = []
        st.success("History cleared.")

query = st.text_area("Your Prompt", placeholder="Ask anything...", height=120)
run = st.button("Run Pipeline 1", type="primary", use_container_width=True)

if run:
    if not query.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Calling Groq..."):
            try:
                result = run_pipeline1(query=query.strip(), system_prompt=system_prompt.strip())
                result["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state.history.insert(0, result)
            except Exception as e:
                st.error(f"Request failed: {e}")

if st.session_state.history:
    latest = st.session_state.history[0]
    metrics = latest["metrics"]

    st.subheader("Latest Answer")
    st.markdown(latest["answer"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Prompt Tokens", metrics["prompt_tokens"])
    c2.metric("Completion Tokens", metrics["completion_tokens"])
    c3.metric("Total Tokens", metrics["total_tokens"])
    c4.metric("Latency (ms)", metrics["latency_ms"])
    c5.metric("Cost (USD)", f"{metrics['cost_usd']:.10f}")

    if show_raw_json:
        st.subheader("Raw JSON")
        st.json(latest)

    st.subheader("Run History")
    rows = []
    for item in st.session_state.history:
        m = item["metrics"]
        rows.append(
            {
                "timestamp": item.get("timestamp", ""),
                "query": item["query"],
                "model": m["model"],
                "prompt_tokens": m["prompt_tokens"],
                "completion_tokens": m["completion_tokens"],
                "total_tokens": m["total_tokens"],
                "latency_ms": m["latency_ms"],
                "cost_usd": m["cost_usd"],
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    history_json = json.dumps(st.session_state.history, indent=2)
    st.download_button(
        "Download session history JSON",
        data=history_json,
        file_name="pipeline1_streamlit_history.json",
        mime="application/json",
        use_container_width=True,
    )
else:
    st.info("Run your first prompt to see answer + metrics.")

