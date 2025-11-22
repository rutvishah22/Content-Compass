import os
import re
import json
import logging
from typing import Dict, Any, Optional
import streamlit as st

# Try both Google SDKs
try:
    from google import genai as genai_sdk
    SDK_VARIANT = "google.genai"
except Exception:
    try:
        import google.generativeai as genai_sdk
        SDK_VARIANT = "google.generativeai"
    except Exception:
        genai_sdk = None
        SDK_VARIANT = None

logger = logging.getLogger("strategy_llm")


# -----------------------------
# GEMINI ADAPTER
# -----------------------------
class GeminiAdapter:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.logger = logger

        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not set in environment.")

        if SDK_VARIANT is None:
            raise RuntimeError(
                "No compatible Google generative SDK found. Install google-genai or google-generativeai."
            )

        # Configure client
        api_key = st.secrets["GEMINI_API_KEY"]

        if SDK_VARIANT == "google.genai":
            self.client = genai_sdk.Client(api_key=api_key)
        else:
            genai_sdk.configure(api_key=api_key)
            self.client = genai_sdk

        self.logger.info(f"GeminiAdapter initialized using: {SDK_VARIANT}")

    def generate(self, prompt: str, model: str = "gemini-2.5-flash"):
        try:
            if not hasattr(self.client, "models"):
                return "[gemini_error] client.models missing — wrong SDK"

            if not hasattr(self.client.models, "generate_content"):
                return "[gemini_error] generate_content missing — wrong SDK version"

            response = self.client.models.generate_content(
                model=model,
                contents=[
                    {
                        "role": "user",
                        "parts": [{"text": prompt}]
                    }
                ]
            )

            print("\n------ RAW GEMINI RESPONSE ------")
            print(repr(response))
            print("------ END RAW GEMINI RESPONSE ------\n")

            # Handle empty response
            if response is None:
                return "[gemini_error] API returned None"

            # Extract main text
            if hasattr(response, "text") and response.text:
                return response.text

            if hasattr(response, "candidates") and response.candidates:
                cand = response.candidates[0]
                if hasattr(cand, "content") and cand.content:
                    return cand.content[0].text

            return "⚠ No response text returned."

        except Exception as e:
            error = f"[gemini_error] {repr(e)}"
            self.logger.error(error)
            print(error)
            return error


# -----------------------------
# JSON Extraction
# -----------------------------
def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    # Look for ```json ... ```
    m = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", text, re.S)
    if m:
        block = m.group(1)
    else:
        # fallback to first JSON block
        m2 = re.search(r"(\{[\s\S]*\})", text, re.S)
        block = m2.group(1) if m2 else None

    if not block:
        return None

    # Try raw JSON
    try:
        return json.loads(block)
    except Exception:
        # Try cleanup
        try:
            cleaned = block.replace("\n", " ")
            cleaned = re.sub(r",\s*}", "}", cleaned)
            cleaned = re.sub(r",\s*\]", "]", cleaned)
            return json.loads(cleaned)
        except Exception:
            return None


# -----------------------------
# STRATEGY AGENT CLASS
# -----------------------------
class StrategyAgentLLM:
    def __init__(self, session, llm_adapter: GeminiAdapter):
        self.session = session
        self.llm = llm_adapter

    # -------------------------
    # Build prompt using analytics + brand desc
    # -------------------------
    def _build_prompt(self, analytics, brand_description):

        engagement_mean = analytics.get("engagement_mean", "N/A")
        best_day = analytics.get("best_day", "N/A")

        # Top keywords
        raw_kw = analytics.get("top_keywords") or []
        top_keywords = []
        if isinstance(raw_kw, list):
            for item in raw_kw:
                if isinstance(item, dict) and "keyword" in item:
                    top_keywords.append(item["keyword"])
                else:
                    top_keywords.append(str(item))
        top_keywords = top_keywords[:8]

        # Top posts
        raw_posts = analytics.get("top_posts") or []
        top_posts = raw_posts[:6] if isinstance(raw_posts, list) else []

        # Build prompt
        prompt = f"""
You are an expert Instagram strategist.

BRAND DESCRIPTION:
\"\"\" 
{brand_description}
\"\"\"

Analytics summary:
- Mean engagement rate: {engagement_mean}
- Historically best posting day: {best_day}
- Top keywords/themes: {', '.join(top_keywords) if top_keywords else 'none'}

Top posts:
"""

        for p in top_posts:
            snippet = (p.get("caption") or "")[:140].replace("\n", " ")
            prompt += f"- {p.get('date')}: \"{snippet}\" (engagement_rate={p.get('engagement_rate')})\n"

        prompt += """
TASKS:
1) BRAND VOICE SUMMARY (2 lines)
2) PERFORMANCE INSIGHTS (2–4 bullets)
3) 7-DAY CONTENT CALENDAR

Each post must include:
- day
- post_title
- post_time
- content_brief
- caption
- hashtags (8–12)

RETURN ONLY JSON IN TRIPLE BACKTICKS:

```json
{
  "calendar": [
    {
      "day": "Saturday",
      "post_title": "...",
      "post_time": "18:00",
      "content_brief": "...",
      "caption": "...",
      "hashtags": ["#..."]
    }
  ],
  "notes": "short summary"
}
```"""

        return prompt

    # -------------------------
    # MAIN RUN FUNCTION
    # -------------------------
    def run(self, session_id: str):
        analytics = self.session.get(session_id, "analytics")
        if analytics is None:
            return {"success": False, "error": "analytics not found"}

        brand_description = self.session.get(session_id, "brand_description")
        if not brand_description:
            return {"success": False, "error": "brand_description not found"}

        prompt = self._build_prompt(analytics, brand_description)

        print("DEBUG ANALYTICS:", analytics)
        print("DEBUG BRAND DESCRIPTION:", brand_description)

        raw = self.llm.generate(prompt)
        parsed = extract_json_from_text(raw)

        parse_error = None
        if parsed is None:
            parse_error = "Could not parse JSON from LLM output."

        strategy = {
            "success": True,
            "raw_llm_output": raw,
            "parsed_json": parsed,
            "parse_error": parse_error
        }

        self.session.set(session_id, "strategy", strategy)
        return strategy
