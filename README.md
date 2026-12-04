# RupeeVision: Currency Exchange Rate Predictor

RupeeVision is a web application that predicts future currency exchange rates for several major currencies against the Indian Rupee (INR). It forecasts the next 1 to 30 fixing sessions using the model selected for each currency during walk-forward evaluation.

## Features

*   Predicts exchange rates for:
    *   US Dollar (USD)
    *   Euro (EUR)
    *   Japanese Yen (JPY)
    *   Pound Sterling (GBP)
*   User-friendly interface to select the number of sessions for prediction.
*   Visualizes the predicted rates using interactive line charts.
*   RESTful API backend built with Flask.
*   Streamlit frontend for a responsive user experience.

## Technologies Used

### Backend

*   **Flask**: A micro web framework for Python.
*   **TensorFlow/Keras**: For building and training the LSTM model.
*   **Pandas**: For data manipulation and analysis.
*   **scikit-learn**: For data preprocessing (scaling).
*   **Joblib**: For saving and loading the scaler.

### Frontend

*   **Streamlit** renders the forecast controls, charts and downloadable table.

## Setup and Usage

### Streamlit Community Cloud

Deploy **`cloud/app.py`** from **`yuviiios/Rupee-Vision`**, branch **`master`**,
using Python 3.11. The Cloud app runs the forecast engine in the same process,
so it needs only its checked-in dependencies and no API URL or secrets.
The daily GitHub Actions workflow persists the validated fixing snapshot and
forecast ledger on the [`rbi-live-state` data branch](https://github.com/yuviiios/Rupee-Vision/tree/rbi-live-state).
The dashboard displays the published scorecard under **Show results from
issued forecasts**.

See the [release runbook](docs/release.md#streamlit-community-cloud) for
hosting, daily scoring, fallback, and rollback.

### Backend (Flask)

From the cloned repository root, activate a Python 3.11 virtual environment and run:

```bash
python -m pip install -e .
rupeevision-serve
```

The API listens on `http://127.0.0.1:5000`. Open `/currencies` to see the latest observation date, or `/predict?days=7` to request a forecast. Forecast dates start after the last observation in the dataset. The `/ready` endpoint reports stale data when it exceeds the configured age limit.

### Streamlit dashboard

Start the API with `rupeevision-serve`. From a second terminal in the same
Python environment and repository root, run:

```bash
python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501` and select a currency pair. The dashboard has
three views:

- **Forecast** joins recent observed rates and the projected path at the latest
  fixing. It shows the served model, the data date, the training cutoff, and an
  export. Enable **Check the latest RBI/FBIL observations** before running a
  forecast to request an archive refresh.
- **Model performance** compares last rate, Ridge, and LSTM at 1, 7, and 30
  fixing sessions using the [Phase 3 scorecard](artifacts/session_20261204/scorecard.csv).
  The historical audit and validation results are labeled separately from
  scores for forecasts issued by the app.
- **Data history** charts and exports observed rates for a date range. The
  source, snapshot date, and quote unit appear with the series.

Set `RUPEEVISION_API_URL` to point Streamlit at a deployed Flask API. The
dashboard reads forecast observations from `/predict?history=1`, the selected
series from `/history/<currency>`, and issued scores from `/performance/live`.

## Release and daily refresh

Use the [release runbook](docs/release.md) to start the Compose stack,
verify all three dashboard views, and roll back the model while preserving
the shared snapshots and forecast ledger. The stack includes a worker for
daily RBI/FBIL refresh and scoring at 16:45 IST.

## Disclaimer

This project is for educational purposes only. The predicted exchange rates are not guaranteed to be accurate and should not be used for making financial decisions.

## Forecast with the latest observations

Enable **Check the latest RBI/FBIL observations** in Streamlit and select **Run forecast**, or request
`GET /predict?days=7&latest=1`. The API checks the [RBI/FBIL historical archive](https://github.com/the-solipsist/rbi-forex-reference-rates),
validates its dates, rates and units, and uses the existing trained models with
the refreshed observations. Yen forecasts are INR per 100 JPY.

The response includes the dataset date in `as_of`. An `archive_status` of
`verified` means the archive was checked successfully. If the archive is
unavailable or invalid, `unavailable` accompanies the forecast from the last
usable snapshot. A successful check is reused for five minutes. Validated snapshots are saved to
`data/snapshots` by default. Set `RUPEEVISION_SNAPSHOT_DIR` to the same persistent
directory for Flask and training. On startup, Flask loads the latest valid saved
snapshot, falling back to the configured CSV. Ordinary forecasts require no
network access.

Run `rupeevision-refresh` to fetch and validate the archive from a daily job.
A running API checks for saved updates on forecast requests, at most once every
30 seconds per worker.
The refresh command leaves the last usable snapshot in place if the download
or validation fails.

The release trainer defaults to the latest valid saved snapshot, with the
original pinned snapshot as a fallback. Use `--pinned` to reproduce the original
experiment or `--snapshot PATH` to select an exact archive CSV. New release
manifests record the snapshot SHA-256 and Git revision type.
## Retraining and release selection

The November 2026 release uses 6,631 jointly observed sessions through November
25. The [pinned input](data/rbi_fbil_13f8f41.csv) is the long-format CSV from
[archive revision 13f8f41](https://github.com/the-solipsist/rbi-forex-reference-rates/tree/13f8f41326c3677c8ebd715fc458a8b7dfb21f0c).
Use the installed project environment from the repository root:

```bash
python benchmark_sessions.py
python retrain_release.py --output reports/new-session-release
```

The first command compares monthly Ridge and boosting refits, the legacy frozen
LSTM and last rate at 1, 7 and 30 sessions. The second fits fresh 30-output LSTMs
and two Ridge regularization strengths for each currency. It creates a new
output directory and leaves the active release usable during fitting. To serve
a reviewed release, point `RUPEEVISION_MODEL_DIR` at that directory and restart
the API. The active model names are included in forecast responses.

For the release experiment, each fold trains on labels fully observed before
the evaluation period. LSTM epoch selection uses a chronological inner split,
a 30-session gap, early stopping and L2 regularization. Final fits start from
scratch. The evaluation uses four consecutive six-month validation periods
starting June 2024, followed by the previously examined June–November 2026
period. Only origins with all 30 outcomes observed inside each block are scored.
This yields 91 paired origins in the last block. The monthly comparison uses
all available origins separately at each horizon.

Candidates must beat last rate by at least 2% on average across validation
folds and improve in at least three folds. Confirmation requires positive
average gain and no horizon worse by more than 2% in the final block. Scores
weight the 1-, 7- and 30-session relative MAE gains equally.

| Currency | Selected model | 1-session MAE | 7-session MAE | 30-session MAE |
|---|---|---:|---:|---:|
| USD | Ridge, alpha 10000 | 0.177 | 0.672 | 0.921 |
| EUR | Last rate | 0.303 | 1.095 | 2.375 |
| GBP | Last rate | 0.390 | 1.409 | 2.001 |
| JPY (100 yen) | Last rate | 0.205 | 0.730 | 1.222 |

All errors are in INR. EUR's fresh LSTM gained 3.76% in-sample and lost 2.28%
on the final evaluation. JPY's fresh LSTM stayed within 0.1% of last rate on
both samples. The latter is consistent with weak signal or underfitting.
The more flexible candidate did not establish an advantage. USD Ridge gained
1.33% overall on the final block, including a 0.46% loss at seven sessions.
Subsequent published observations provide the next prospective evaluation.

[Fit diagnostics](artifacts/session_20261125/diagnostics.csv) ·
[November release](artifacts/session_20261125/release.json) ·
[Monthly comparison](artifacts/session_20261125/monthly_scorecard.csv)

## Measuring forecast accuracy

Run `python november_scorecard.py` to rebuild the November comparison in
`reports/november-scorecard.csv`. It independently recalculates the last-rate
baseline on the pinned archive and verifies the sample counts against the
committed model diagnostics. To check a fresh training run, pass its
`diagnostics.csv` with `--diagnostics` after retraining with `--pinned`.
MAE is in INR per quoted unit, and gain is the percentage reduction in MAE
against the last observed rate. New training runs also save the individual
forecasts and paired outcomes in `evaluation_forecasts.csv.gz`. The previously
examined audit block is labeled
separately from the four historical validation folds.

For the prospective record, run the following after new fixings are published:

```bash
rupeevision-evaluate --refresh --output reports/live-scorecard.csv
```

This scores previously issued forecasts and issues a 30-session forecast from
the configured release. Flask also records session forecasts served by
`/predict` and scores outcomes when it picks up a validated archive snapshot. Both use `RUPEEVISION_EVALUATION_DB` (default
`data/evaluation.sqlite3`), which should be on persistent storage accessible
to both processes. Use the same snapshot and model directories for the job and
the app. `rupeevision-evaluate --report-only` reads the existing scores.

The ledger saves issue time, data SHA-256, model version, forecast, and
last-rate baseline. Targets follow actual jointly observed fixing sessions.
The report counts the earliest issue per origin, model release, currency, and
horizon, even if an archive correction leads to another forecast. Pending
targets stay out of MAE, and targets on or before the issue date in India
are excluded because the archive does not prove their publication time.
Prospective MAE and paired baseline MAE appear as the 1-, 7-, and 30-session
outcomes become available.
