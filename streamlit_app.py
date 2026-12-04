"""Streamlit dashboard for RBI/FBIL observations, forecasts and evaluation."""

import os
from datetime import timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from rupeevision.core.constants import CURRENCY_CODES

CLOUD_MODE = globals().get("CLOUD_MODE", False)
ROOT = Path(__file__).resolve().parent
API = os.environ.get("RUPEEVISION_API_URL", "http://127.0.0.1:5000").rstrip("/")
PHASE3 = ROOT / "artifacts" / "session_20261204"
ARCHIVE = "https://github.com/the-solipsist/rbi-forex-reference-rates"
UNITS = {code: f"INR per {100 if code == 'JPY' else 1} {code}" for code in CURRENCY_CODES.values()}
MODEL_LABELS = {
    "Last rate": "Last rate", "Ridge100": "Ridge α=100",
    "Ridge10000": "Ridge α=10,000", "LSTM": "LSTM",
}
DASHBOARD_ERRORS = (requests.RequestException, ValueError, KeyError, TypeError)
GREEN, BLUE, SLATE, GOLD = "#17664E", "#315BC0", "#647770", "#A36328"

alt.data_transformers.disable_max_rows()


def api_json(path, params=None):
    """Fetch JSON from the configured Flask service."""
    if CLOUD_MODE:
        from rupeevision.cloud_dashboard import request_data

        return request_data(path, params)
    response = requests.get(f"{API}{path}", params=params, timeout=(5, 120))
    response.raise_for_status()
    return response.json()


def request_forecast(sessions, latest):
    """Load forecast and recent observations from the same snapshot."""
    params = {"days": sessions, "history": 1}
    if latest:
        params["latest"] = 1
    payload = api_json("/predict", params)
    dates = pd.to_datetime(payload["dates"], errors="raise")
    rates = pd.DataFrame(
        {code: payload["predictions"][name]["values"] for name, code in CURRENCY_CODES.items()},
        index=pd.Index(dates, name="Date"),
    )
    if len(rates) != sessions or not np.isfinite(rates.to_numpy()).all() or (rates <= 0).any().any():
        raise ValueError("Incomplete forecast")
    return payload, rates


@st.cache_data(show_spinner=False)
def phase3_scores():
    """Read the checked-in Phase 3 comparison."""
    return pd.read_csv(PHASE3 / "scorecard.csv")


def currency_pair(code):
    return f"{code} / INR"


def model_label(model):
    return MODEL_LABELS.get(model, model)


def rate_chart(rows, code, *, forecast=False):
    """Draw an observed time series, with a dashed forecast when supplied."""
    chart = alt.Chart(rows).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b %y", tickCount=6)),
        y=alt.Y("rate:Q", title=UNITS[code], scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                 alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("rate:Q", title=UNITS[code], format=".4f")],
    )
    if forecast:
        series = ["Observed", "Forecast"]
        chart = chart.encode(
            color=alt.Color("series:N", title=None, scale=alt.Scale(domain=series, range=[GREEN, BLUE]),
                            legend=alt.Legend(orient="top")),
            strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=series, range=[[1, 0], [7, 4]]),
                                      legend=None),
        )
    else:
        chart = chart.encode(color=alt.value(GREEN))
    return chart.mark_line(point=alt.OverlayMarkDef(size=27) if len(rows) <= 100 else False,
                           strokeWidth=2.4).properties(height=295)


def show_forecast(code):
    st.header("Forecast")
    with st.form("forecast", border=False):
        settings, action = st.columns([3, 1], vertical_alignment="bottom")
        with settings:
            sessions = st.slider("Sessions ahead", 1, 30, 7)
            latest = st.checkbox("Check the latest RBI/FBIL observations")
        with action:
            submit = st.form_submit_button("Run forecast", type="primary", width="stretch")
    if submit or "forecast_result" not in st.session_state:
        try:
            with st.spinner("Loading forecast…"):
                st.session_state.forecast_result = request_forecast(sessions, latest)
        except DASHBOARD_ERRORS:
            st.error("Forecast unavailable. Check the Flask API connection and run the forecast again.")
            return

    payload, rates = st.session_state.forecast_result
    observed = pd.DataFrame(payload.get("recent_observations", {}).get(code, []))
    model = model_label(payload.get("models", {}).get(code, "Legacy LSTM"))
    if payload.get("archive_status") == "unavailable":
        st.warning("Archive refresh failed. The forecast uses the last available snapshot.")

    with st.container(key="forecast_metrics"):
        current, projected, method = st.columns(3)
    with current:
        last = observed["rate"].iloc[-1] if not observed.empty else None
        st.metric("Latest observed", f"₹{last:,.4f}" if last is not None else "—", border=True)
    with projected:
        st.metric(f"Session {len(rates)} forecast", f"₹{rates[code].iloc[-1]:,.4f}", border=True)
    with method:
        st.metric("Served model", model, border=True)

    with st.container(border=True):
        st.subheader(f"{currency_pair(code)} outlook")
        detail = f"{UNITS[code]} · Observed through {payload['as_of']}"
        if trained := payload.get("trained_through"):
            detail += f" · Model trained through {trained}"
        st.caption(detail)
        projection = pd.DataFrame({"date": rates.index, "rate": rates[code].to_numpy()})
        if not observed.empty:
            observed["date"] = pd.to_datetime(observed["date"])
            projection = pd.concat([observed.tail(1), projection], ignore_index=True)
        series = pd.concat([observed.assign(series="Observed"), projection.assign(series="Forecast")],
                           ignore_index=True)
        st.altair_chart(rate_chart(series, code, forecast=True), width="stretch")
        if payload.get("date_basis") == "estimated_weekdays":
            st.caption("Forecast dates are estimated weekdays. Market holidays may shift the actual fixing.")
        if model == "Last rate":
            st.caption("Last rate carries the latest observation forward at every horizon.")
        try:
            scores = phase3_scores()
            audit = scores[
                scores["period"].eq("historical_audit") & scores["currency"].eq(code)
                & scores["horizon"].eq(len(rates)) & scores["model"].map(model_label).eq(model)
            ]
        except (OSError, ValueError, KeyError):
            audit = pd.DataFrame()
        if not audit.empty:
            mae = audit["mae"].iloc[0]
            st.caption(f"Phase 3 audit for {model} at this horizon · MAE ₹{mae:.4f} per quoted unit")

    with st.expander("Forecast values and export"):
        display = rates.rename(columns=UNITS).copy()
        display.index = display.index.strftime("%Y-%m-%d")
        st.dataframe(display, width="stretch")
        st.download_button("Download forecast CSV", display.to_csv(), "rupeevision-forecast.csv", "text/csv")


def show_performance(code):
    st.header("Model performance")
    st.caption("Phase 3 · December 4, 2026 training snapshot")
    try:
        results = phase3_scores()
    except (OSError, ValueError):
        st.error("The Phase 3 scorecard is unavailable.")
        return

    period_label = st.radio("Evaluation period", ["Historical audit", "Earlier validation"], horizontal=True)
    period = {"Historical audit": "historical_audit", "Earlier validation": "historical_validation"}[period_label]
    rows = results.loc[results["currency"].eq(code) & results["period"].eq(period)].copy()
    rows["model"] = rows["model"].map(model_label)
    rows["Horizon"] = rows["horizon"].map(lambda n: f"{n} sessions" if n > 1 else "1 session")
    winners = rows.loc[rows.groupby("horizon")["mae"].idxmin()].sort_values("horizon")
    if len(winners) != 3:
        st.info("The scorecard has incomplete results for this selection.")
        return
    st.caption(
        f"{winners['samples'].iloc[0]} paired forecast dates per horizon · "
        f"{rows['first_origin'].min()} to {rows['last_origin'].max()} · {UNITS[code]}"
    )
    with st.container(key="performance_metrics"):
        for card, (_, winner) in zip(st.columns(3), winners.iterrows(), strict=True):
            with card.container(border=True):
                st.metric(f"Lowest error · {winner['Horizon']}", f"₹{winner['mae']:.4f}")
                st.caption(winner["model"])

    with st.container(border=True):
        st.subheader(f"{currency_pair(code)} · Forecast error")
        st.caption("Mean absolute error (MAE) is the average size of a miss. Lower is better.")
        order = list(MODEL_LABELS.values())
        chart = alt.Chart(rows).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Horizon:N", sort=["1 session", "7 sessions", "30 sessions"], title=None,
                    axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("model:N", sort=order),
            y=alt.Y("mae:Q", title=f"MAE · {UNITS[code]}"),
            color=alt.Color("model:N", title=None, scale=alt.Scale(domain=order, range=[SLATE, GOLD, GREEN, BLUE]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("Horizon:N"), alt.Tooltip("model:N", title="Model"),
                     alt.Tooltip("mae:Q", title="MAE", format=".4f"),
                     alt.Tooltip("gain_pct:Q", title="Improvement vs last rate (%)", format="+.2f"),
                     alt.Tooltip("samples:Q", title="Forecast dates")],
        ).properties(height=270)
        st.altair_chart(chart, width="stretch")

    table = rows[["horizon", "model", "mae", "baseline_mae", "gain_pct", "samples"]].sort_values(["horizon", "mae"])
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "horizon": "Sessions", "model": "Model", "samples": "Forecast dates",
            "mae": st.column_config.NumberColumn("MAE", format="%.4f"),
            "baseline_mae": st.column_config.NumberColumn("Last rate MAE", format="%.4f"),
            "gain_pct": st.column_config.NumberColumn("vs last rate (%)", format="%+.2f"),
        },
    )
    st.caption("These are backtest results from models fitted within each historical period.")
    st.download_button("Download comparison CSV", rows.to_csv(index=False),
                       f"rupeevision-{code.lower()}-{period}.csv", "text/csv")
    if st.toggle("Show results from issued forecasts"):
        show_live_performance(code)


def show_live_performance(code):
    st.subheader("Issued forecasts")
    if CLOUD_MODE:
        st.caption("Daily forecasts recorded by the scheduled evaluator.")
    try:
        entries = api_json("/performance/live")["results"]
    except DASHBOARD_ERRORS:
        st.warning("The live scorecard is unavailable.")
        return
    rows = pd.DataFrame([row for row in entries if row["currency"] == code])
    if rows.empty:
        st.info("The app has no recorded forecasts for this currency yet.")
        return
    if not rows["scored_count"].any():
        st.info("Recorded forecasts are awaiting outcomes that can be scored.")
    rows["model"] = rows["model"].map(model_label)
    rows["model_version"] = rows["model_version"].str[:10]
    st.dataframe(
        rows[["horizon", "model", "model_version", "scored_count", "pending_count",
              "excluded_count", "mae", "baseline_mae"]],
        hide_index=True, width="stretch",
        column_config={
            "horizon": "Sessions", "model": "Served model", "model_version": "Model version",
            "scored_count": "Scored", "pending_count": "Pending", "excluded_count": "Excluded",
            "mae": st.column_config.NumberColumn("MAE", format="%.4f"),
            "baseline_mae": st.column_config.NumberColumn("Last rate MAE", format="%.4f"),
        },
    )


def show_history(code):
    st.header("Data history")
    st.caption(f"Published RBI/FBIL reference rates · [Source archive]({ARCHIVE})")
    refresh = st.button("Check for new observations")
    key = f"history_{code}"
    if refresh or key not in st.session_state:
        try:
            with st.spinner("Loading observations…"):
                st.session_state[key] = api_json(f"/history/{code}", {"latest": 1} if refresh else None)
        except DASHBOARD_ERRORS:
            st.error("Observations unavailable. Check the Flask API connection and try again.")
            return
    payload = st.session_state[key]
    if payload.get("archive_status") == "unavailable":
        st.warning("Archive refresh failed. Showing the last available snapshot.")
    observed = pd.DataFrame(payload["observations"])
    if observed.empty:
        st.info("This snapshot contains no observations for the selected currency.")
        return
    observed["date"] = pd.to_datetime(observed["date"])
    first, last = observed["date"].min().date(), observed["date"].max().date()
    chosen = st.date_input(
        "Observation dates", (max(first, last - timedelta(days=365)), last), min_value=first,
        max_value=last, key=f"dates_{code}",
    )
    detail = f"Snapshot through {payload['as_of']} · {UNITS[code]}"
    if timestamp := payload.get("last_verified_at"):
        checked = pd.Timestamp(timestamp).tz_convert("Asia/Kolkata")
        detail += f" · Archive checked {checked:%d %b %Y, %H:%M} IST"
    st.caption(detail)
    if len(chosen) != 2:
        st.info("Select a start and end date.")
        return
    visible = observed[observed["date"].between(pd.Timestamp(chosen[0]), pd.Timestamp(chosen[1]))].copy()
    if visible.empty:
        st.info("There are no published fixings in this date range.")
        return
    with st.container(border=True):
        st.subheader(f"{currency_pair(code)} history")
        st.caption(f"{len(visible):,} published fixing{'s' if len(visible) != 1 else ''} in this range")
        st.altair_chart(rate_chart(visible.assign(series="Observed"), code), width="stretch")
    visible["date"] = visible["date"].dt.strftime("%Y-%m-%d")
    visible = visible.rename(columns={"date": "Date", "rate": UNITS[code]}).sort_values("Date", ascending=False)
    st.dataframe(visible, hide_index=True, width="stretch", height=250)
    st.download_button("Download history CSV", visible.to_csv(index=False),
                       f"rupeevision-{code.lower()}-history.csv", "text/csv")


st.set_page_config(page_title="RupeeVision", layout="wide")
st.html("""
<style>
.block-container { max-width: 74rem; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
@media (max-width: 640px) {
    .block-container { padding-inline: 1rem; padding-top: 2rem; }
    :is(.st-key-forecast_metrics, .st-key-performance_metrics) [data-testid="stHorizontalBlock"] {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: .55rem;
    }
    :is(.st-key-forecast_metrics, .st-key-performance_metrics) [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0;
    }
    :is(.st-key-forecast_metrics, .st-key-performance_metrics) [data-testid="stColumn"]:last-child {
        grid-column: 1 / -1;
    }
    :is(.st-key-forecast_metrics, .st-key-performance_metrics) [data-testid="stMetricValue"] {
        font-size: 1.3rem;
    }
    :is(.st-key-forecast_metrics, .st-key-performance_metrics) [data-testid="stMetricLabel"] p {
        font-size: .78rem;
    }
}
</style>
""")
st.title("RupeeVision")
st.caption("Indian rupee reference rates and forecasts")
navigation, currency = st.columns([3, 1], vertical_alignment="bottom")
with navigation:
    view = st.radio("View", ["Forecast", "Model performance", "Data history"],
                    horizontal=True, label_visibility="collapsed")
with currency:
    code = st.selectbox("Currency pair", list(UNITS), format_func=currency_pair)

{"Forecast": show_forecast, "Model performance": show_performance, "Data history": show_history}[view](code)
