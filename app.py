import os
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="MarketPulse AI | Launch Intelligence",
    page_icon="🚀",
    layout="wide",
)


def get_default_api_key() -> str:
    """Safely retrieves GEMINI_API_KEY from Streamlit secrets or environment variables."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


# --- Sidebar Configuration ---
with st.sidebar:
    st.header("🔑 API Configuration")
    gemini_api_key = st.text_input(
        "Google Gemini API Key",
        value=get_default_api_key(),
        type="password",
        help="Get a free API key from Google AI Studio (aistudio.google.com).",
    )
    model_id = st.selectbox(
        "Model",
        options=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        index=0,
    )
    st.divider()
    st.caption(
        "Powered by **Google Gemini** with live **Google Search Grounding**—no external web scraper API required."
    )

# --- Agent Definitions ---
AGENTS = {
    "analyst": {
        "name": "Product Launch Analyst",
        "role": (
            "You are a senior Go-To-Market (GTM) Product Launch Analyst. "
            "Research the target company's most recent product launches, announcements, and feature releases. "
            "Structure your report with Markdown headings and tables covering:\n"
            "1. **Recent Launches & Timeline** (product names, release dates, core capabilities)\n"
            "2. **Positioning & Target Audience** (value proposition, ICP, messaging angle)\n"
            "3. **Pricing & Packaging Shifts** (tiers, free vs. paid boundaries, enterprise motion)\n"
            "4. **Strategic Takeaways** (3 actionable recommendations for a competing product team)"
        ),
    },
    "sentiment": {
        "name": "Market Sentiment Specialist",
        "role": (
            "You are a Market Sentiment & Voice-of-Customer Specialist. "
            "Analyze public discussions, developer forums, Reddit/Hacker News threads, and product reviews "
            "around the target company's recent launches. Structure your report with:\n"
            "1. **Overall Sentiment Pulse** (Positive / Mixed / Negative summary with rationale)\n"
            "2. **Top Praise Drivers** (what users love most, with concrete examples)\n"
            "3. **Recurring Friction & Complaints** (bugs, pricing backlash, missing features)\n"
            "4. **Unmet Needs Opportunity** (gaps a competitor can immediately exploit)"
        ),
    },
    "metrics": {
        "name": "Launch Metrics & Traction Specialist",
        "role": (
            "You are a Growth & Launch Metrics Intelligence Specialist. "
            "Investigate publicly available traction signals, adoption indicators, and performance benchmarks "
            "for the target company's recent launches. Structure your report with:\n"
            "1. **Adoption & Scale Signals** (user milestones, GitHub stars, waitlist numbers, customer logos)\n"
            "2. **Release Velocity & Cadence** (frequency of updates, changelog momentum)\n"
            "3. **Channel & Distribution Strategy** (Product Hunt, developer advocacy, partnerships)\n"
            "4. **KPI Summary Table** (Metric | Observed Signal | Source Context)"
        ),
    },
}


def run_grounded_agent(
    api_key: str, model: str, system_instruction: str, prompt: str
) -> tuple[str, list[str]]:
    """Executes a Gemini agent grounded with live Google Search."""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[{"google_search": {}}],
            temperature=0.3,
        ),
    )

    sources = []
    candidate = response.candidates[0] if response.candidates else None
    if (
        candidate
        and candidate.grounding_metadata
        and candidate.grounding_metadata.grounding_chunks
    ):
        for chunk in candidate.grounding_metadata.grounding_chunks:
            if chunk.web and chunk.web.uri:
                title = chunk.web.title or chunk.web.uri
                entry = f"- [{title}]({chunk.web.uri})"
                if entry not in sources:
                    sources.append(entry)

    return response.text or "No analysis returned.", sources


def render_sources(sources: list[str]) -> None:
    if sources:
        with st.expander(f"🔗 Verified Web Sources ({len(sources)})", expanded=False):
            st.markdown("\n".join(sources))


# --- Main UI ---
st.title("🚀 MarketPulse AI: Multi-Agent Launch Intelligence")
st.markdown(
    "*Real-time competitor launch teardowns, sentiment analysis, and traction tracking*"
)

if "reports" not in st.session_state:
    st.session_state.reports = {}

col1, col2 = st.columns([3, 1])
with col1:
    company = st.text_input(
        "Target Company or Product",
        placeholder="e.g., Cursor, Linear, Supabase, Notion, Vercel",
    )
with col2:
    focus_area = st.text_input(
        "Optional Focus Area",
        placeholder="e.g., AI features, Enterprise pricing",
    )

if not gemini_api_key:
    st.warning("Enter your Google Gemini API key in the sidebar to activate the agents.")
    st.stop()

if not company.strip():
    st.info("Enter a target company name above to begin intelligence gathering.")
    st.stop()

query_context = f"Target Company: {company.strip()}."
if focus_area.strip():
    query_context += f" Focus specifically on: {focus_area.strip()}."

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Launch Analyst",
        "💬 Market Sentiment",
        "📈 Launch Metrics",
        "🧠 Executive Synthesis",
    ]
)

with tab1:
    st.subheader(f"GTM & Launch Teardown: {company}")
    if st.button("Run Launch Analyst", key="btn_analyst", type="primary"):
        with st.spinner("Researching recent launches, positioning, and pricing..."):
            report, sources = run_grounded_agent(
                gemini_api_key,
                model_id,
                AGENTS["analyst"]["role"],
                f"Perform a comprehensive product launch intelligence analysis for {query_context}",
            )
            st.session_state.reports["analyst"] = (report, sources)

    if "analyst" in st.session_state.reports:
        rep, src = st.session_state.reports["analyst"]
        st.markdown(rep)
        render_sources(src)

with tab2:
    st.subheader(f"Voice of Customer & Sentiment: {company}")
    if st.button("Run Sentiment Specialist", key="btn_sentiment", type="primary"):
        with st.spinner("Scanning reviews, forums, and developer chatter..."):
            report, sources = run_grounded_agent(
                gemini_api_key,
                model_id,
                AGENTS["sentiment"]["role"],
                f"Analyze public market sentiment and user feedback for {query_context}",
            )
            st.session_state.reports["sentiment"] = (report, sources)

    if "sentiment" in st.session_state.reports:
        rep, src = st.session_state.reports["sentiment"]
        st.markdown(rep)
        render_sources(src)

with tab3:
    st.subheader(f"Adoption & Traction Signals: {company}")
    if st.button("Run Metrics Specialist", key="btn_metrics", type="primary"):
        with st.spinner("Gathering adoption KPIs, release velocity, and traction signals..."):
            report, sources = run_grounded_agent(
                gemini_api_key,
                model_id,
                AGENTS["metrics"]["role"],
                f"Research launch traction metrics, adoption numbers, and growth signals for {query_context}",
            )
            st.session_state.reports["metrics"] = (report, sources)

    if "metrics" in st.session_state.reports:
        rep, src = st.session_state.reports["metrics"]
        st.markdown(rep)
        render_sources(src)

with tab4:
    st.subheader(f"Executive Battlecard: {company}")
    st.caption(
        "Synthesizes findings from all three specialist agents into a single competitive battlecard."
    )
    if st.button(
        "Generate Full Battlecard (Runs All Agents)", key="btn_all", type="primary"
    ):
        for key in ["analyst", "sentiment", "metrics"]:
            if key not in st.session_state.reports:
                with st.spinner(f"Running {AGENTS[key]['name']}..."):
                    rep, src = run_grounded_agent(
                        gemini_api_key,
                        model_id,
                        AGENTS[key]["role"],
                        f"Provide your specialized intelligence report for {query_context}",
                    )
                    st.session_state.reports[key] = (rep, src)

        with st.spinner("Synthesizing executive battlecard..."):
            combined_notes = "\n\n---\n\n".join(
                f"### {AGENTS[k]['name']}\n{st.session_state.reports[k][0]}"
                for k in ["analyst", "sentiment", "metrics"]
            )
            client = genai.Client(api_key=gemini_api_key)
            synthesis = client.models.generate_content(
                model=model_id,
                contents=(
                    f"Create a concise Executive Competitive Battlecard for {company} based on these three "
                    f"intelligence reports:\n\n{combined_notes}\n\n"
                    "Include: **Executive Summary**, **SWOT Matrix**, **How to Win Against Them**, and **90-Day Action Plan**."
                ),
            )
            st.session_state.reports["synthesis"] = synthesis.text

    if "synthesis" in st.session_state.reports:
        st.markdown(st.session_state.reports["synthesis"])
        st.download_button(
            label="📥 Download Battlecard (Markdown)",
            data=st.session_state.reports["synthesis"],
            file_name=f"{company.lower().replace(' ', '_')}_battlecard.md",
            mime="text/markdown",
        )