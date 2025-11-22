import os
import uuid
import json
import tempfile
from dotenv import load_dotenv

load_dotenv()

import streamlit as st
import pandas as pd

from data_manager import load_csv, preprocess_df, extract_top_keywords, clean_caption
from analytics_engine import compute_analytics, plot_engagement_distribution, plot_mean_by_day
from strategy_llm import GeminiAdapter, StrategyAgentLLM

# -----------------------------
# Simple in-memory session
# -----------------------------
class InMemorySession:
    def __init__(self):
        self.store = {}
    def set(self, sid, key, value):
        self.store.setdefault(sid, {})[key] = value
    def get(self, sid, key, default=None):
        return self.store.get(sid, {}).get(key, default)


st.set_page_config(page_title="Content Compass", layout="wide")
st.title("Content Compass — Social Content Analyzer + AI Calendar")

# --------------------------------
# Sidebar — no API key here now
# --------------------------------
st.sidebar.header("Config")
default_path = "sample_data.csv"
uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=['csv'])
use_default = st.sidebar.checkbox("Use sample_data.csv (if no upload)", value=True)

# ---------------------------
# Brand information
# ---------------------------
st.header("Brand Information")

brand_desc = st.text_area(
    "Brand description (values, tone, goals, audience)",
    height=180,
    placeholder="Describe your brand in detail..."
)

tone = st.text_input("Tone (optional)")
audience = st.text_input("Audience (optional)")
niche = st.text_input("Niche (optional)")
goals = st.text_input("Goals (optional)")

# ===============================================
# Main Pipeline Button
# ===============================================
if st.button("Run full pipeline (clean → analytics → strategy)"):

    # ----------------------
    # Session Setup
    # ----------------------
    session = InMemorySession()
    session_id = str(uuid.uuid4())[:8]

    full_brand = "\n".join(filter(None, [
        brand_desc,
        f"Tone: {tone}" if tone else "",
        f"Audience: {audience}" if audience else "",
        f"Niche: {niche}" if niche else "",
        f"Goals: {goals}" if goals else ""
    ]))
    session.set(session_id, "brand_description", full_brand)

    # ----------------------
    # Dataset Handling
    # ----------------------
    if uploaded is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        tmp.write(uploaded.getvalue())
        tmp.flush()
        data_path = tmp.name
    elif use_default and os.path.exists(default_path):
        data_path = default_path
    else:
        st.error("No dataset provided. Upload a CSV or place `sample_data.csv` in the folder.")
        st.stop()

    try:
        raw = load_csv(data_path)
    except Exception as e:
        st.error(f"Failed to read dataset: {e}")
        st.stop()

    df = preprocess_df(raw)
    session.set(session_id, 'clean_df', df)

    st.subheader("Cleaned Data (sample)")
    st.dataframe(df.head(50))

    # ----------------------
    # Analytics
    # ----------------------
    analytics = compute_analytics(df)
    analytics['top_keywords'] = extract_top_keywords(df, top_n=30).head(10).to_dict(orient='records')

    session.set(session_id, 'analytics', analytics)

    st.subheader("Analytics Summary")
    st.json(analytics)

    # ----------------------
    # Plots
    # ----------------------
    st.subheader("Visuals")

    fig1 = plot_engagement_distribution(df)
    st.pyplot(fig1)

    fig2 = plot_mean_by_day(df)
    if fig2:
        st.pyplot(fig2)

    # ============================================
    # Strategy Step — only using st.secrets now
    # ============================================

    if "GEMINI_API_KEY" not in st.secrets:
        st.warning("Add GEMINI_API_KEY inside .streamlit/secrets.toml")
        st.stop()

    try:
        adapter = GeminiAdapter(api_key=st.secrets["GEMINI_API_KEY"])
    except Exception as e:
        st.error(f"Could not initialize GeminiAdapter: {e}")
        st.stop()

    strategy_agent = StrategyAgentLLM(session, adapter)

    with st.spinner("Generating content strategy using Gemini..."):
        result = strategy_agent.run(session_id)

    # -------------------------
    # Diagnostic
    # -------------------------
    st.subheader("LLM Diagnostic")
    st.write({k: type(v).__name__ if v is not None else None for k, v in result.items()})

    # Raw Output
    if result.get("raw_llm_output"):
        st.subheader("Raw LLM Output (first 4000 chars)")
        st.text(result["raw_llm_output"][:4000])

    # Errors
    if result.get("parse_error"):
        st.error("Parsing error: " + str(result["parse_error"]))
        st.stop()

    # Calendar Display
    parsed = result.get("parsed_json", {})
    calendar = parsed.get("calendar", [])

    st.subheader("Generated Content Calendar")

    if calendar:
        df_cal = pd.DataFrame(calendar)
        st.dataframe(df_cal)

        st.download_button(
            "Download calendar CSV",
            data=df_cal.to_csv(index=False).encode("utf-8"),
            file_name="content_calendar.csv"
        )

        st.download_button(
            "Download full JSON",
            data=json.dumps(parsed, indent=2).encode("utf-8"),
            file_name="strategy.json"
        )

    else:
        st.warning("No calendar returned. Check raw output above.")
