"""Forecast, model intelligence and data exploration views."""
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

from rupeevision.dashboard.charts import BLUE, GOLD, GREEN, SLATE, rate_chart
from rupeevision.dashboard.data import (
    ARCHIVE, DASHBOARD_ERRORS, MODEL_LABELS, UNITS, api_json,
    currency_pair, model_label, phase3_scores, request_forecast,
)
from rupeevision.dashboard.monitoring import forecast_ranges, show_heatmap, show_monitoring

def show_forecast(code):
    st.header("Forecast Lab")
    quick = st.radio("Horizon shortcut", ["Custom", "1 session", "7 sessions", "30 sessions"],
                     horizontal=True, key="forecast_shortcut")
    compare = st.checkbox("Show last-rate baseline", value=True)
    overlay = st.selectbox("Historical overlay", [20, 40, 60], index=2,
                          format_func=lambda n: f"Last {n} published fixings")
    interval = st.checkbox("Show empirical range", value=True)
    with st.form("forecast", border=False):
        settings, action = st.columns([3, 1], vertical_alignment="bottom")
        with settings:
            sessions = (st.slider("Sessions ahead", 1, 30, 7) if quick == "Custom"
                        else int(quick.split()[0]))
            latest = st.checkbox("Check the latest RBI/FBIL observations")
        with action:
            submit = st.form_submit_button("Run forecast", type="primary", width="stretch")
    if submit or "forecast_result" not in st.session_state or (quick != "Custom" and len(st.session_state.forecast_result[1]) != sessions):
        try:
            with st.spinner("Loading forecast…"):
                st.session_state.forecast_result = request_forecast(sessions, latest)
        except DASHBOARD_ERRORS:
            st.error("Forecast unavailable. Check the Flask API connection and run the forecast again.")
            return

    payload, rates = st.session_state.forecast_result
    observed = pd.DataFrame(payload.get("recent_observations", {}).get(code, [])).tail(overlay)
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
        st.caption(detail + f" · {payload.get('snapshot_source', 'Flask snapshot')}")
        projection = pd.DataFrame({"date": rates.index, "rate": rates[code].to_numpy()})
        if not observed.empty:
            observed["date"] = pd.to_datetime(observed["date"])
            projection = pd.concat([observed.tail(1), projection], ignore_index=True)
        series = pd.concat([observed.assign(series="Observed"), projection.assign(series="Forecast")],
                           ignore_index=True)
        chart = rate_chart(series, code, forecast=True)
        if not observed.empty:
            origin = observed["date"].iloc[-1]
            marker = alt.Chart(pd.DataFrame({"date": [origin]})).mark_rule(
                strokeDash=[3, 4], color=SLATE
            ).encode(x="date:T")
            if compare:
                baseline = projection.assign(rate=observed["rate"].iloc[-1], series="Last rate")
                chart = rate_chart(pd.concat([series, baseline]), code, forecast=True)
            chart = marker + chart
        if interval:
            bands = forecast_ranges(payload, projection, rates.index, code)
            if bands is not None:
                bounds, coverage, n = bands
                band = alt.Chart(bounds).mark_rule(opacity=.55, color=BLUE, strokeWidth=5).encode(
                    x=alt.X("date:T", title=None), y=alt.Y("lower:Q", scale=alt.Scale(zero=False)),
                    y2="upper:Q",
                )
                chart = band + chart
                st.caption(f"90% empirical target at marked horizons · {coverage:.0%} average later-sample coverage (at least {n} outcomes per horizon).")
            else:
                st.caption("Empirical range unavailable until the active release has enough matured forecasts.")
        st.altair_chart(chart.interactive(bind_y=False), width="stretch")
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
    st.header("Model Intelligence")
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
    show_heatmap(results, period)
    st.markdown("**How these models forecast**")
    st.caption("Last rate carries the origin fixing forward. Ridge uses recent return and volatility features to estimate future returns. LSTM uses the sequence of recent returns. The comparison measures forecast errors; it does not identify economic causes.")
    st.download_button("Download comparison CSV", rows.to_csv(index=False),
                       f"rupeevision-{code.lower()}-{period}.csv", "text/csv")
    if st.toggle("Show results from issued forecasts"):
        show_live_performance(code)
        show_monitoring(code)
    if st.toggle("Explain a served prediction"):
        horizon = st.selectbox("Explanation horizon", [1, 7, 30], index=1)
        try:
            why = api_json(f"/models/explain/{code}", {"horizon": horizon})
        except DASHBOARD_ERRORS:
            st.warning("A model explanation could not be loaded.")
        else:
            if "contributions" in why:
                features = pd.DataFrame(why["contributions"])
                plot = alt.Chart(features).mark_bar(color=BLUE).encode(
                    y=alt.Y("feature:N", sort="-x", title=None),
                    x=alt.X("contribution:Q", title="Contribution to forecast log return (%)"),
                    tooltip=["feature", alt.Tooltip("contribution:Q", format="+.5f")],
                ).properties(height=230)
                st.altair_chart(plot, width="stretch")
                st.caption(f"{why['as_of']} · Intercept {why['intercept']:+.5f}% · "
                           f"Total log return {why['estimated_log_return_pct']:+.5f}%. "
                           "These contributions describe the fitted model.")
            elif why["model"] == "Last rate":
                st.info("The active baseline repeats the latest observed fixing for every horizon.")
            else:
                st.info("Local feature attribution is available for Ridge; the active model is "
                        f"{model_label(why['model'])}.")


def show_live_performance(code):
    st.subheader("Issued forecasts")
    if st.session_state.get('cloud_mode'):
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
    st.header("Data Explorer")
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
    preset = st.radio("Range", ["Custom", "1M", "3M", "1Y", "All"], horizontal=True, key="history_range")
    offsets = {"1M": 31, "3M": 93, "1Y": 365}
    chosen = (first, last) if preset == "All" else (
        (max(first, last - timedelta(days=offsets[preset])), last)
        if preset in offsets else st.date_input(
        "Observation dates", (max(first, last - timedelta(days=365)), last), min_value=first,
        max_value=last, key=f"dates_{code}",
    ))
    detail = f"Snapshot through {payload['as_of']} · {UNITS[code]} · {payload.get('snapshot_source', 'Flask snapshot')}"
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
    from rupeevision.dashboard.reports import research_pdf

    st.download_button("Download fixing report PDF", research_pdf(code, visible, {"as_of": payload["as_of"]}),
                       f"rupeevision-{code.lower()}-research.pdf", "application/pdf")
    visible["date"] = visible["date"].dt.strftime("%Y-%m-%d")
    visible = visible.rename(columns={"date": "Date", "rate": UNITS[code]}).sort_values("Date", ascending=False)
    st.dataframe(visible, hide_index=True, width="stretch", height=250)
    st.download_button("Download history CSV", visible.to_csv(index=False),
                       f"rupeevision-{code.lower()}-history.csv", "text/csv")
