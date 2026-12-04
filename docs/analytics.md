# FX research workspace

## Data and calculations

- Overview uses the latest published fixing and its change from the previous
  available fixing. Source labels distinguish the Git tag, saved archive,
  bundled fallback, and separately hosted Flask state.
- Comparative series start at 100 at the first common observation. Correlations
  use fixing-to-fixing percentage returns with at least 15 paired returns.
  Volatility is rolling return standard deviation annualized at 252 sessions.
  Missing fixings are left missing.
- Scenario Lab uses the latest common fixing for both conversion legs. Yen
  quotes are divided by 100 before conversion. Shocks change the source
  currency's INR quote, keeping the target leg fixed.
- Data Explorer exports the selected published fixings as CSV or a one-page
  PDF. The PDF includes the period, quote units, source date, and a fixing
  chart with observations equally spaced by session.

## Forecast and model evidence

Forecast Lab reuses the deployed model selection and depicts the last-rate
baseline. Ranges are shown at the 1-, 7-, and 30-session points only, and only
for the same currency and model version. An empirical absolute-error quantile
uses at least 30 calibration outcomes, with at least 20 later outcomes to
measure coverage. Calibration includes only outcomes known before the later
evaluation begins. Overlapping fixing horizons are dependent, so the 90%
target is descriptive and carries no coverage guarantee.

Model Intelligence keeps historical leaderboards separate from prospective
outcomes. Live monitoring uses the first issued prediction per origin, version,
currency, and horizon. It shows rolling 20-outcome MAE and compares the latest
20 errors with the prior 20 when available. This is a descriptive error shift.
For the served Ridge model, the explanation is the exact intercept plus
standardized feature contributions in percentage log-return units. Explanations
describe the model's arithmetic and do not assign economic causes.

The existing GitHub schedule and evaluation ledger remain in place. Each run
also publishes `scored-forecasts.csv` to the same data tag, with up to 250
scored rows per currency, version, and headline horizon. Before the first
publication or with insufficient maturities, the UI shows an empty state.

## Optional providers

Knowledge Graph uses a fixed, parameterized read query in Neo4j. Configure
`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, and optionally `NEO4J_DATABASE`.
Use a read-only credential. Load verified `Currency` nodes with a `code`
property and `Currency`, `EconomicIndicator`, or `CentralBankEvent` neighbors
with `name` or `code`. Each relationship must have an HTTPS `source_url`.
The app displays those sources. Without a database it shows only the
real, documented INR quote relationship from RBI/FBIL.

AI Analyst answers supported queries about fixings, forecasts, and model
MAE from RupeeVision data. Local query matching needs no provider. Optional
HTTPS chat-completions classification uses `RUPEEVISION_ANALYST_ENDPOINT`
(the full endpoint), `RUPEEVISION_ANALYST_MODEL`, and
`RUPEEVISION_ANALYST_KEY`. The viewer must enable the provider before their
question is sent. The response can select only an allowlisted query; the app
computes and writes the answer from actual data. It does not ask the provider
to generate market facts. Use environment variables locally or top-level
Streamlit secrets in Community Cloud.
