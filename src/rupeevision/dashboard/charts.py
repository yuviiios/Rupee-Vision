"""Reusable interactive charts and FX palette."""
import altair as alt

from rupeevision.dashboard.data import UNITS

GREEN, BLUE, SLATE, GOLD = "#52E3AD", "#82A8FF", "#9CAFC3", "#F5C87C"

alt.data_transformers.disable_max_rows()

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
        series = ["Observed", "Forecast", "Last rate"]
        chart = chart.encode(
            color=alt.Color("series:N", title=None, scale=alt.Scale(domain=series, range=[GREEN, BLUE, GOLD]),
                            legend=alt.Legend(orient="top")),
            strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=series, range=[[1, 0], [7, 4], [2, 4]]),
                                      legend=None),
        )
    else:
        chart = chart.encode(color=alt.value(GREEN))
    line = chart.mark_line(point=alt.OverlayMarkDef(size=27) if len(rows) <= 100 else False,
                           strokeWidth=2.4).properties(height=295)


    if forecast:
        return line
    return line.interactive(bind_y=False)


def trend(frame, unit, *, height=310):
    """Plot aligned series with a shared date axis and hover values."""
    rows = frame.rename_axis("date").reset_index().melt("date", var_name="series", value_name="value").dropna()
    return alt.Chart(rows).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("value:Q", title=unit, scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("date:T", title="Fixing", format="%d %b %Y"),
                 alt.Tooltip("series:N", title="Series"), alt.Tooltip("value:Q", title=unit, format=".4f")],
    ).properties(height=height).interactive(bind_y=False)
