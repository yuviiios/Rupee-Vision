"""Performance charts and empirical intervals from matched ledger outcomes."""

import math

import altair as alt
import pandas as pd
import streamlit as st

from rupeevision.dashboard.charts import trend
from rupeevision.dashboard.data import DASHBOARD_ERRORS, UNITS, api_json, model_label

HEADLINES = (1, 7, 30)
MIN_CALIBRATION = 30
MIN_VALIDATION = 20


@st.cache_data(ttl=300, show_spinner=False)
def outcomes(cloud):
    return pd.DataFrame(api_json("/performance/observations")["results"])


def calibrate(errors, *, origins=None, targets=None):
    """Fit a 90% empirical absolute-error range, then measure later coverage."""
    ordered = pd.Series(errors).dropna().abs().reset_index(drop=True)
    split = len(ordered) - max(MIN_VALIDATION, len(ordered) // 3)
    if split < MIN_CALIBRATION:
        return None
    fit, validation = ordered.iloc[:split], ordered.iloc[split:]
    if origins is not None and targets is not None:
        # The calibration outcomes must have been known at the first validation origin.
        cutoff = origins.iloc[split]
        fit = fit[targets.iloc[:split].lt(cutoff).to_numpy()]
        if len(fit) < MIN_CALIBRATION:
            return None
    rank = math.ceil((len(fit) + 1) * .9)
    radius = fit.sort_values().iloc[rank - 1]
    return radius, (validation <= radius).mean(), len(validation)


def forecast_ranges(payload, projection, dates, code):
    version = payload.get("model_version")
    if not version:
        return None
    try:
        rows = outcomes(bool(st.session_state.get("cloud_mode")))
    except DASHBOARD_ERRORS:
        return None
    if rows.empty:
        return None
    rows = rows[rows["currency"].eq(code) & rows["model_version"].eq(version)
                & rows["target_date"].lt(payload["as_of"])].sort_values("origin")
    bounds, coverages, counts = [], [], []
    for h in HEADLINES:
        if h > len(dates):
            continue
        series = rows[rows["horizon"].eq(h)]
        fit = calibrate(series["prediction"] - series["observed"],
                        origins=series["origin"], targets=series["target_date"])
        if fit is None:
            continue
        radius, coverage, count = fit
        date = dates[h - 1]
        estimate = projection.loc[projection["date"].eq(date), "rate"].iloc[-1]
        bounds.append(dict(date=date, lower=max(0, estimate - radius), upper=estimate + radius))
        coverages.append(coverage)
        counts.append(count)
    if not bounds:
        return None
    # Marks show only measured horizons; intermediate bounds would be invented.
    return pd.DataFrame(bounds), sum(coverages) / len(coverages), min(counts)


def show_heatmap(results, period):
    st.subheader("Skill by currency and horizon")
    model = st.selectbox("Candidate for heatmap", ["LSTM", "Ridge10000", "Ridge100", "Last rate"],
                         format_func=model_label)
    picked = results[results["period"].eq(period) & results["model"].eq(model)]
    chart = alt.Chart(picked).mark_rect(cornerRadius=4).encode(
        x=alt.X("horizon:O", title="Fixing sessions ahead", sort=list(HEADLINES)),
        y=alt.Y("currency:N", title=None),
        color=alt.Color("gain_pct:Q", title="MAE improvement (%)",
                        scale=alt.Scale(domainMid=0, scheme="redblue")),
        tooltip=[alt.Tooltip("currency:N"), alt.Tooltip("horizon:O"),
                 alt.Tooltip("gain_pct:Q", format="+.2f"), alt.Tooltip("samples:Q")],
    ).properties(height=220)
    st.altair_chart(chart, width="stretch")


def show_monitoring(code):
    st.subheader("Prospective monitoring")
    try:
        rows = outcomes(bool(st.session_state.get("cloud_mode")))
    except DASHBOARD_ERRORS:
        st.warning("Scored forecast details could not be loaded.")
        return
    if rows.empty:
        st.info("Monitoring starts when issued forecasts have matured and been scored.")
        return
    rows = rows[rows["currency"].eq(code)]
    if rows.empty:
        st.info("This currency has no scored outcomes yet.")
        return
    h = st.selectbox("Monitoring horizon", HEADLINES, format_func=lambda n: f"{n} fixing sessions")
    rows = rows[rows["horizon"].eq(h)]
    if rows.empty:
        st.info("This horizon has no scored outcomes yet.")
        return
    version = st.selectbox("Model version", rows["model_version"].drop_duplicates().tolist(),
                           format_func=lambda x: x[:12])
    rows = rows[rows["model_version"].eq(version)].copy()
    rows["target_date"] = pd.to_datetime(rows["target_date"])
    rows = rows.sort_values("target_date").set_index("target_date")
    st.altair_chart(trend(rows[["observed", "prediction", "baseline"]], UNITS[code]),
                    width="stretch")
    errors = (rows["prediction"] - rows["observed"]).abs()
    if len(errors) >= 20:
        rolling = pd.DataFrame({"Model": errors.rolling(20).mean(),
            "Last rate": (rows["baseline"] - rows["observed"]).abs().rolling(20).mean()})
        st.altair_chart(trend(rolling, f"20-outcome MAE · {UNITS[code]}"), width="stretch")
    if len(errors) >= 40:
        previous, recent = errors.iloc[-40:-20].mean(), errors.tail(20).mean()
        st.metric("Recent 20-outcome MAE", f"{recent:.4f}", f"{recent - previous:+.4f} vs prior 20",
                  delta_color="inverse")
        st.caption("Observed error change, without a statistical drift or causality claim.")
    else:
        st.caption(f"{len(errors)} scored outcomes. Two windows of 20 are needed for the drift comparison.")
    st.download_button("Download paired forecasts CSV", rows.to_csv(), "rupeevision-paired-forecasts.csv", "text/csv")
