# RupeeVision

An FX research dashboard for USD, EUR, GBP, and JPY against the Indian rupee.
Explore published RBI/FBIL reference rates, generate forecasts for 1–30 fixing
sessions, and compare the selected forecasting models against the last observed rate.

[Open the Streamlit app](https://yuviiios-rupee-vision-cloudapp-xkxjtr.streamlit.app/)
· [Analytics methods and integrations](docs/analytics.md)
· [Release and rollback runbook](docs/release.md)
· [Daily data and scorecard](https://github.com/yuviiios/Rupee-Vision/tree/rbi-live-data)

## Dashboard
<img width="1440" height="1050" alt="image" src="https://github.com/user-attachments/assets/b7a29280-0254-4bd0-9cd4-8dfdb8d34963" />


| View | What you can do |
| --- | --- |
| **Overview** | Check the latest reference fixings, changes since the previous fixing, sparklines, and data provenance. |
| **Forecast Lab** | Explore an interactive forecast, overlay recent observations, and compare with the last-rate baseline. Empirical ranges appear when the active model has enough scored forecasts for calibration and a later coverage check. |
| **Market Analytics** | Compare currencies on a common index, explore correlations and historical returns, and chart rolling volatility. |
| **Model Intelligence** | Compare LSTM, Ridge, and last rate at 1, 7, and 30 sessions. Review historical scores separately from issued forecasts, track rolling MAE, and inspect additive Ridge contributions. |
| **Scenario Lab** | Convert amounts at a common fixing and see how a hypothetical exchange-rate move changes the result. |
| **Knowledge Graph** | Browse sourced currency, indicator, and central bank event relationships from an optional read-only Neo4j connection. |
| **AI Analyst** | Ask about supported fixings, forecasts, and model comparisons. Answers use RupeeVision data. An optional language provider can help interpret questions. |
| **Data Explorer** | Filter the fixing history and export CSV data or a PDF research report. |

Rates use INR per quoted unit. JPY is quoted **per 100 yen**. Forecast dates
are estimated fixing dates; market holidays can shift them.

## Run locally

From the repository root with Python 3.11 in an activated virtual environment:

```bash
python -m pip install -e .
rupeevision-serve
```

Start the dashboard in a second terminal:

```bash
python -m streamlit run streamlit_app.py
```

Open the dashboard at `http://localhost:8501`. The Flask API runs at
`http://127.0.0.1:5000` by default. Set `RUPEEVISION_API_URL` to connect to a
different API. Useful endpoints include `/currencies`, `/history/USD`,
`/predict?days=7&history=1`, and `/ready`.

For **Streamlit Community Cloud**, use the `master` branch, `cloud/app.py` as
the entry point, and **Python 3.11**. The Cloud app runs the forecast engine in
process and needs no separate Flask deployment. Neo4j and the language
provider are optional. See [configuration details](docs/analytics.md).

## Data and evaluation

GitHub Actions checks the [RBI/FBIL reference-rate archive](https://github.com/the-solipsist/rbi-forex-reference-rates)
daily at **16:45 IST**, with later checks on weekdays. It validates the latest
snapshot, scores previously issued forecasts when observed outcomes arrive,
and publishes the snapshot, ledger, and scorecards on the
[`rbi-live-data` tag](https://github.com/yuviiios/Rupee-Vision/tree/rbi-live-data).
During an outage, the app can use a saved snapshot or the bundled fallback.
The dashboard identifies the source it used.

The [December 4 release](artifacts/session_20261204/README.md) was trained on
6,638 shared fixing sessions. Walk-forward evaluation selected **Ridge for
USD** and **last rate for EUR, GBP, and JPY**. The
[historical scorecard](artifacts/session_20261204/scorecard.csv) reports MAE
and sample sizes at 1, 7, and 30 sessions. The dashboard’s issued-forecast
panel reports prospective results as targets mature.

## Reproduce or retrain

```bash
rupeevision-refresh
python retrain_release.py --output reports/candidate-release
```

The trainer uses the latest validated local snapshot by default. Use
`--snapshot PATH` to train on an exact archive file or `--pinned` to use the
original November benchmark data. The candidate gets its own output
directory, diagnostics, and release manifest. See the
[runbook](docs/release.md) for release selection and rollback.

Run checks with `python -m pytest` after installing the development extras
with `python -m pip install -e ".[dev]"`.

## Intended use

RupeeVision is a research and education project. Published fixings are
reference observations, and forecasts and scenarios are estimates.
