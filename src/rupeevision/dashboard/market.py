"""Market overview, comparative analytics and exchange-rate scenarios."""

import altair as alt
import pandas as pd
import streamlit as st

from rupeevision.dashboard import analytics
from rupeevision.dashboard.charts import trend
from rupeevision.dashboard.data import UNITS

PAIR_NAMES = {"USD": "US dollar", "EUR": "Euro", "JPY": "Japanese yen", "GBP": "Pound sterling"}
PERIODS = {"1 month": 31, "3 months": 93, "1 year": 365}


def show_overview(frame, meta):
    with st.container(border=True, key="overview_intro"):
        st.caption("RBI / FBIL  ·  FX INTELLIGENCE")
        st.header("Market overview")
        st.caption("Published reference rates, relative moves and a traceable snapshot.")
    codes = list(frame)
    with st.container(key="market_cards"):
        cards = st.columns(len(codes))
        for card, code in zip(cards, codes, strict=True):
            rates = frame[code].dropna()
            if rates.empty:
                continue
            latest = rates.iloc[-1]
            change = (latest / rates.iloc[-2] - 1) * 100 if len(rates) > 1 else None
            with card.container(border=True):
                st.caption(PAIR_NAMES[code])
                st.metric(f"{code} / INR", f"₹{latest:,.4f}", f"{change:+.2f}%" if change is not None else None,
                          chart_data=rates.tail(24).tolist(), chart_type="line")
                st.caption(f"{UNITS[code]} · {rates.index[-1]:%d %b %Y}")
    left, right = st.columns([2, 1])
    with left.container(border=True):
        st.subheader("Quarter in review")
        window = frame.loc[frame.index.max() - pd.Timedelta(days=93):]
        st.altair_chart(trend(analytics.indexed(window), "Index · first common fixing = 100"),
                        width="stretch")
    with right.container(border=True):
        st.subheader("Data status")
        for code in codes:
            item = meta[code]
            st.caption(f"{code} · {item['as_of']} · {item.get('snapshot_source', 'Flask snapshot')}")
        st.caption("Reference fixings are published observations.")


def show_analytics(frame):
    st.header("Market Analytics")
    period = st.radio("Lookback", ["1 month", "3 months", "1 year", "All"], index=2, horizontal=True)
    window = frame if period == "All" else frame.loc[
        frame.index.max() - pd.Timedelta(days=PERIODS[period]):
    ]
    daily = analytics.returns(window)
    normalized = analytics.indexed(window)
    if normalized.empty:
        st.info("There are no common observations in the selected period.")
        return
    chart_tab, correlation_tab, volatility_tab = st.tabs(["Indexed returns", "Correlations", "Volatility"])
    with chart_tab:
        st.altair_chart(trend(normalized, "Index · first common fixing = 100"), width="stretch")
        summary = pd.DataFrame({
            "Period change (%)": (normalized.iloc[-1] / 100 - 1) * 100,
            "Period high": window.max(),
            "Period low": window.min(),
            "Quote unit": pd.Series(UNITS),
        }).dropna()
        st.dataframe(summary.round(4), width="stretch")
    with correlation_tab:
        corr = daily.corr(min_periods=15)
        counts = daily.notna().astype(int).T.dot(daily.notna().astype(int))
        grid = corr.rename_axis("Base").reset_index().melt("Base", var_name="Quote", value_name="Correlation")
        grid["Paired fixings"] = [counts.loc[a, b] for a, b in zip(grid["Base"], grid["Quote"], strict=True)]
        plot = alt.Chart(grid).mark_rect(cornerRadius=4).encode(
            x="Quote:N", y="Base:N", tooltip=["Base", "Quote", "Correlation", "Paired fixings"],
            color=alt.Color("Correlation:Q", scale=alt.Scale(domain=[-1, 1], scheme="redblue")),
        ).properties(height=260)
        st.altair_chart(plot, width="stretch")
        st.caption("Pearson correlation of fixing-to-fixing returns, with at least 15 paired observations.")
    with volatility_tab:
        window_size = st.select_slider("Rolling sessions", options=[10, 20, 30, 60], value=20)
        vol = analytics.volatility(daily, window_size)
        if vol.dropna(how="all").empty:
            st.info("Select a longer lookback for this volatility window.")
        else:
            st.altair_chart(trend(vol, "Annualized volatility (%)"), width="stretch")
        st.caption("Annualization assumes 252 fixing sessions per year.")
    st.download_button("Download historical returns CSV", (daily * 100).to_csv(index_label="date"),
                       "rupeevision-returns-percent.csv", "text/csv")


def show_scenario(frame):
    st.header("Scenario Lab")
    st.caption("Explore a hypothetical change in the source currency’s INR quote at one fixing.")
    choices = ["INR", *frame.columns]
    left, right = st.columns(2)
    amount = left.number_input("Amount", min_value=0.0, value=1000.0, step=100.0)
    source = left.selectbox("From", choices, index=1)
    target = right.selectbox("To", choices)
    shock = right.slider("Source rate shock (%)", -25.0, 25.0, 0.0, step=0.5)
    if source == target:
        st.info("Choose two different currencies.")
        return
    if source == "INR" and shock:
        st.info("Set the shock to zero when converting from INR, or choose a foreign source currency.")
        return
    foreign = [name for name in (source, target) if name != "INR"]
    common = frame[foreign].dropna()
    if common.empty:
        st.info("No shared fixing is available for those currencies.")
        return
    quote = common.iloc[-1].to_dict()
    quote["INR"] = 1.0
    if "JPY" in quote:
        quote["JPY"] /= 100
    base = analytics.convert(amount, quote[source], quote[target])
    simulated = analytics.convert(amount, quote[source], quote[target], shock)
    a, b = st.columns(2)
    a.metric("At the reference fixing", f"{base:,.2f} {target}", border=True)
    b.metric("Scenario result", f"{simulated:,.2f} {target}", f"{simulated-base:+,.2f} {target}", border=True)
    if source != "INR":
        sensitivity = pd.DataFrame({
            "Shock (%)": range(-25, 26),
            "Converted": [analytics.convert(amount, quote[source], quote[target], step)
                          for step in range(-25, 26)],
        })
        st.altair_chart(alt.Chart(sensitivity).mark_line(color="#52E3AD", strokeWidth=2.5).encode(
            x="Shock (%):Q", y=alt.Y("Converted:Q", title=f"Amount in {target}", scale=alt.Scale(zero=False)),
            tooltip=["Shock (%):Q", alt.Tooltip("Converted:Q", format=",.2f")],
        ).properties(height=245), width="stretch")
    st.caption(f"Common fixing date: {common.index[-1]:%d %b %Y}. Excludes fees and retail spreads.")
