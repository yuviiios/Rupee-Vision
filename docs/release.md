# RupeeVision release runbook

This stack runs Flask, Streamlit, and a daily evaluation worker on one Linux
host with Docker Compose v2. It stages the December 4 model set from the
reviewed Phase 3 results. The November 25 model set ships in the same image
for rollback. The historical scorecard and exact training snapshot are
linked from the [candidate release notes](../artifacts/session_20261204/README.md).

## Streamlit Community Cloud

Use [Community Cloud](https://share.streamlit.io/) with the GitHub repository
`yuviiios/Rupee-Vision`, branch `master`, entry point `cloud/app.py`, and
Python 3.11. The entry point has its own dependency file for the selected
Ridge and last-rate models. The app and published scores require no secrets.

The [daily evaluation workflow](../.github/workflows/daily-evaluation.yml)
starts at 16:45 IST and rechecks on weekdays at 18:00, 20:00, and 21:00 IST.
GitHub runs the schedule from the default branch. The workflow stores its
validated rates, scheduled forecast ledger, and aggregate scorecard in
the moving `rbi-live-data` tag. The tagged state contains public rates and scheduled forecasts
without dashboard visitor data. The Cloud app reads it on startup and checks
for updates every five minutes on requests. When tagged data is
unreachable, the app uses its last valid local snapshot or the bundled
December snapshot after a cold start. The refresh control can check the
upstream archive directly.

To roll back Cloud forecasts and the daily evaluator together, change
[`cloud/release.txt`](../cloud/release.txt) to `session_20261125` on `master`.
Confirm the training cutoff shown in Forecast. The tagged state remains
the source of the snapshot and evaluation history. Restore
`session_20261204` to re-enable the December release.

## Stage and check with Docker Compose

On the intended host, copy `.env.release.example` to `.env.release`. The
dashboard is published on loopback port 8501. The API is reachable only
inside the Compose network. Use the host's HTTPS reverse proxy to expose the
dashboard when ready.

```sh
docker compose --env-file .env.release config --quiet
docker compose --env-file .env.release up -d --build --wait
docker compose --env-file .env.release run --rm daily python -m rupeevision.daily --once
docker compose --env-file .env.release logs --tail=30 daily
```

Check `http://127.0.0.1:8501`. Run a seven-session USD forecast and check the
model training date, latest fixing, and observed-to-forecast chart. Open the
Phase 3 comparison at 1, 7, and 30 sessions. In Data History, select JPY
and confirm the label and CSV use INR per 100 yen.

Verify readiness and the served release from inside the stack:

```sh
docker compose --env-file .env.release exec -T api python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:5000/ready').read().decode()); print(u.urlopen('http://127.0.0.1:5000/predict?days=1').read().decode())"
```

`/health` measures liveness. `/ready` also checks model loading and data
freshness. If the bundled snapshot is older than the freshness limit,
the first successful daily refresh must complete before readiness passes.

## Daily refresh and scoring

The daily worker starts at **16:45 IST**, after the archive's published
[16:00 IST backstop](https://github.com/the-solipsist/rbi-forex-reference-rates/blob/main/.github/workflows/update.yml).
On weekdays it retries a failed check or a still-unpublished fixing every
30 minutes through 21:45 IST. Weekends remain a single check. If a fixing
is unavailable, previously recorded forecasts remain eligible for scoring
against validated data and the worker skips issuing a forecast from the
older fixing. A failed download or invalid CSV leaves the last valid
snapshot intact. The API continues serving from that snapshot.

Flask and the worker share the named `state` volume for the validated
snapshots and SQLite forecast ledger. Keep that volume across upgrades
and model switches. Archive refreshes and daily scoring are safe to rerun.
Use the worker logs to track refresh failures and find the last confirmed
snapshot. View pending and scored outcomes in the dashboard or export them:

```sh
docker compose --env-file .env.release exec -T daily rupeevision-evaluate --report-only > live-scorecard.csv
```

## Roll back or restore

Set `RUPEEVISION_RELEASE_ID=session_20261125` in `.env.release`, then recreate
the API and worker using the same state volume:

```sh
docker compose --env-file .env.release up -d --no-deps --force-recreate --wait api daily
```

Rerun the readiness and forecast probes. Check that `trained_through` is
`2026-11-25`, the `model_version` changed, and the `snapshot_sha256` still
identifies the latest validated data. Issued forecasts remain associated
with their original model version. Restore the candidate by setting
`RUPEEVISION_RELEASE_ID=session_20261204` and rerunning the same command.
The dashboard's Phase 3 backtest remains labeled independently of the
model selected for serving.
