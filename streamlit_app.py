"""Streamlit entry point for the RupeeVision research workspace."""

import streamlit as st

from rupeevision.dashboard.data import DASHBOARD_ERRORS, UNITS, currency_pair, market_history
from rupeevision.dashboard.integrations import show_analyst, show_graph
from rupeevision.dashboard.market import show_analytics, show_overview, show_scenario
from rupeevision.dashboard.research import show_forecast, show_history, show_performance

st.set_page_config(page_title="RupeeVision · FX intelligence", layout="wide")
st.session_state["cloud_mode"] = bool(globals().get("CLOUD_MODE", False))
st.html("""
<style>
.block-container { max-width: 85rem; padding-top: 2.25rem; padding-bottom: 3rem; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
[data-testid="stSidebar"] { border-right: 1px solid #304154; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #304154; }
.st-key-overview_intro {
  background: linear-gradient(115deg, #172b32 0%, #17243b 80%);
  border-radius: .65rem;
}
.st-key-overview_intro h2 { letter-spacing: -.04em; font-size: clamp(2rem, 4vw, 3rem); }
@media (max-width: 640px) {
  .block-container { padding-inline: 1rem; padding-top: 2.5rem; }
  .st-key-market_cards [data-testid="stHorizontalBlock"] {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .65rem;
  }
  .st-key-market_cards [data-testid="stColumn"] { min-width: 0; width: 100% !important; }
  .st-key-market_cards [data-testid="stMetricValue"] { font-size: 1.25rem; }
}
</style>
""")
with st.sidebar:
    st.title("RupeeVision")
    st.caption("FX research workspace")
    view = st.radio("Workspace", [
        "Overview", "Forecast Lab", "Market Analytics", "Model Intelligence",
        "Scenario Lab", "Knowledge Graph", "AI Analyst", "Data Explorer",
    ], label_visibility="collapsed", key="workspace")
    code = st.selectbox("Currency pair", list(UNITS), format_func=currency_pair, key="currency_pair")
    st.caption("RBI / FBIL reference rates")

standalone = {
    "Forecast Lab": show_forecast,
    "Model Intelligence": show_performance,
    "Data Explorer": show_history,
    "Knowledge Graph": show_graph,
    "AI Analyst": show_analyst,
}
if view in standalone:
    standalone[view](code)
else:
    try:
        with st.spinner("Loading published observations…"):
            market, metadata = market_history()
    except DASHBOARD_ERRORS:
        st.error("The fixing history could not be loaded. Try refreshing the page.")
    else:
        if market.empty:
            st.info("No published fixings are available.")
        elif view == "Overview":
            show_overview(market, metadata)
        elif view == "Market Analytics":
            show_analytics(market)
        else:
            show_scenario(market)
