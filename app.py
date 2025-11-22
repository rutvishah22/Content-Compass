
import os
import uuid
import json
import tempfile
from dotenv import load_dotenv

load_dotenv()  # loads GEMINI_API_KEY from .env if present

import streamlit as st
import pandas as pd

from data_manager import load_csv, preprocess_df, extract_top_keywords
from analytics_engine import compute_analytics, plot_engagement_distribution, plot_mean_by_day
from strategy_llm import GeminiAdapter, StrategyAgentLLM
from data_manager import clean_caption

# Simple in-memory session
class InMemorySession:
    def __init__(self):
        self.store = {}
    def set(self, sid, key, value):
        self.store.setdefault(sid, {})[key] = value
    def get(self, sid, key, default=None):
        return self.store.get(sid, {}).get(key, default)

st.set_page_config(page_title="Content Compass", layout="wide")
st.title("Content Compass — Social Content Analyzer + AI Calendar")

# Sidebar config
st.sidebar.header("Config")
default_path = "sample_data.csv"
uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=['csv'])
use_default = st.sidebar.checkbox("Use sample_data.csv (if no upload)", value=True)
# api_key_hint = st.sidebar.text_input("GEMINI_API_KEY (optional; loaded from .env if present)", value=os.getenv("GEMINI_API_KEY") or "")

# Main inputs
st.header("Brand information")
brand_desc = st.text_area("Brand description (values, tone, goals, audience)", height=180, placeholder="Describe your brand in detail...")
tone = st.text_input("Tone (optional)")
audience = st.text_input("Audience (optional)")
niche = st.text_input("Niche (optional)")
goals = st.text_input("Goals (optional)")

if st.button("Run full pipeline (clean → analytics → strategy)"):
    # bootstrap session
    session = InMemorySession()
    session_id = str(uuid.uuid4())[:8]
    # compose full brand text
    full_brand = "\n".join(filter(None, [brand_desc, f"Tone: {tone}" if tone else "", f"Audience: {audience}" if audience else "", f"Niche: {niche}" if niche else "", f"Goals: {goals}" if goals else ""]))
    session.set(session_id, "brand_description", full_brand)

    # Prepare data path
    if uploaded is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        tmp.write(uploaded.getvalue())
        tmp.flush()
        data_path = tmp.name
    elif use_default and os.path.exists(default_path):
        data_path = default_path
    else:
        st.error("No dataset provided. Upload a CSV or place `sample_data.csv` in the app folder.")
        st.stop()

    # Load & preprocess
    try:
        raw = load_csv(data_path)
    except Exception as e:
        st.error(f"Failed to read dataset: {e}")
        st.stop()

    df = preprocess_df(raw)
    session.set(session_id, 'clean_df', df)

    st.subheader("Cleaned data (sample)")
    st.dataframe(df.head(50))

    # Analytics
    analytics = compute_analytics(df)
    # attach top keywords
    kws = extract_top_keywords(df, top_n=30)
    analytics['top_keywords'] = kws.head(10).to_dict(orient='records')
    session.set(session_id, 'analytics', analytics)

    st.subheader("Analytics summary")
    st.json(analytics)

    # Plots
    st.subheader("Visuals")
    fig1 = plot_engagement_distribution(df)
    st.pyplot(fig1)
    fig2 = plot_mean_by_day(df)
    if fig2 is not None:
        st.pyplot(fig2)

    # Strategy step (Gemini)
    if os.getenv("GEMINI_API_KEY") is None:
        st.warning("GEMINI_API_KEY not found in environment or sidebar. Strategy generation requires a valid key.")
    else:
        # if provided in sidebar, set env var for adapter
        # if api_key_hint:
        #     os.environ["GEMINI_API_KEY"] = api_key_hint

        try:
            adapter = GeminiAdapter(api_key_env="GEMINI_API_KEY")
        except Exception as e:
            st.error(f"LLM adapter init failed: {e}")
            st.stop()

        strategy_agent = StrategyAgentLLM(session, adapter)
        with st.spinner("Calling Gemini to generate content calendar..."):
            result = strategy_agent.run(session_id)

        st.subheader("LLM Diagnostic")
        st.write({k: (type(v).__name__ if v is not None else None) for k,v in result.items()})

        if result.get('raw_llm_output'):
            st.subheader("Raw LLM output (truncated)")
            st.text(result['raw_llm_output'][:4000])

        if result.get('parse_error'):
            st.error("Parsing error: " + str(result['parse_error']))
        elif result.get('parsed_json'):
            parsed = result['parsed_json']
            cal = parsed.get('calendar', [])
            st.subheader("Generated Content Calendar")
            if cal:
                st.dataframe(pd.DataFrame(cal))
                st.download_button("Download calendar CSV", data=pd.DataFrame(cal).to_csv(index=False).encode('utf-8'), file_name="content_calendar.csv")
                st.download_button("Download full JSON", data=json.dumps(parsed, indent=2).encode('utf-8'), file_name="strategy.json")
            else:
                st.warning("No calendar array found in parsed JSON. Inspect raw output above.")
