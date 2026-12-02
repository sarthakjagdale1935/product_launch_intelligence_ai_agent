# MarketPulse AI — Multi-Agent Launch Intelligence

A multi-agent competitor intelligence web app built with **Streamlit** and **Google Gemini** (`google-genai`) with live **Google Search Grounding**.

live link - https://appuctlaunchintelligenceaiagent-jqwafehzvaak3kkrrk62al.streamlit.app/

## Specialist Agents
1. **Product Launch Analyst:** Tracks recent launches, positioning, and pricing shifts.
2. **Market Sentiment Specialist:** Analyzes developer discussions, reviews, and user friction points.
3. **Launch Metrics Specialist:** Surfaces adoption signals, release velocity, and public KPIs.
4. **Executive Synthesis:** Combines all three reports into a downloadable competitive battlecard.

## Quickstart (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
