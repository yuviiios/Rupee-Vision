"""Score issued fixing-session forecasts against subsequently published observations."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING

import pandas as pd

from rupeevision.core.constants import CURRENCY_CODES

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from rupeevision.ml.data import RateHistory
    from rupeevision.ml.forecaster import Forecast

IST = timezone(timedelta(hours=5, minutes=30), "IST")
HEADLINE_HORIZONS = (1, 7, 30)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    origin TEXT NOT NULL,
    currency TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    snapshot_sha256 TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    issued_on TEXT NOT NULL,
    prediction REAL NOT NULL,
    baseline REAL NOT NULL,
    target_date TEXT,
    observed REAL,
    outcome_sha256 TEXT,
    PRIMARY KEY (origin, currency, horizon, model_version, snapshot_sha256)
)
"""


@contextmanager
def _database(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=5)
    try:
        with connection:
            connection.execute(_SCHEMA)
            yield connection
    finally:
        connection.close()


def record_forecast(
    path: Path,
    forecast: Forecast,
    history: RateHistory,
    *,
    model_version: str,
    snapshot_sha256: str,
    issued_at: datetime | None = None,
) -> None:
    """Save the quoted forecast and its paired last-rate baseline once."""
    now = issued_at or datetime.now(UTC)
    issued_on = now.astimezone(IST).date()
    if forecast.as_of != history.as_of or forecast.as_of > issued_on:
        raise ValueError("Forecast origin is inconsistent with the issue date or snapshot")
    models = forecast.models
    if models is None:
        raise ValueError("Forecast must identify its session models")
    rows = []
    for name, values in forecast.series.items():
        code = CURRENCY_CODES[name]
        baseline = round(history.latest(name), 4)
        rows.extend(
            (forecast.as_of.isoformat(), code, horizon, models[code], model_version,
             snapshot_sha256, now.astimezone(UTC).isoformat(), issued_on.isoformat(),
             round(value, 4), baseline)
            for horizon, value in enumerate(values, start=1)
        )
    with _database(path) as connection:
        connection.executemany(
            """INSERT INTO forecasts
               (origin, currency, horizon, model, model_version, snapshot_sha256,
                issued_at, issued_on, prediction, baseline)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT DO NOTHING""",
            rows,
        )


def score_matured(path: Path, history: RateHistory, snapshot_sha256: str) -> None:
    """Resolve targets by observed sessions, preserving the first recorded outcome."""
    frame = history.frame.dropna()
    names = {code: name for name, code in CURRENCY_CODES.items()}
    with _database(path) as connection:
        pending = connection.execute(
            """SELECT rowid, origin, currency, horizon, issued_on FROM forecasts
               WHERE target_date IS NULL AND origin < ?""",
            (history.as_of.isoformat(),),
        ).fetchall()
        updates = []
        for row_id, origin, currency, horizon, issued_on in pending:
            position = frame.index.get_indexer([pd.Timestamp(origin)])[0]
            target = position + horizon
            if position < 0 or target >= len(frame):
                continue
            target_date = frame.index[target].date().isoformat()
            # The archive gives fixing dates without publication timestamps.
            # A fixing from the issue day or earlier cannot be proven prospective.
            observed = float(frame.iloc[target][names[currency]]) if target_date > issued_on else None
            updates.append((target_date, observed, snapshot_sha256, row_id))
        connection.executemany(
            """UPDATE forecasts SET target_date = ?, observed = ?, outcome_sha256 = ?
               WHERE rowid = ? AND target_date IS NULL""",
            updates,
        )


def scorecard(path: Path) -> pd.DataFrame:
    """Report paired errors for the first issue per origin and model version."""
    with _database(path) as connection:
        result = pd.read_sql_query(
            """
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY origin, currency, horizon, model_version
                    ORDER BY issued_at, rowid
                ) AS issue_number
                FROM forecasts
                WHERE horizon IN (?, ?, ?)
            )
            SELECT currency, horizon, model, model_version,
                   MIN(CASE WHEN observed IS NOT NULL THEN origin END) AS first_scored_origin,
                   MAX(CASE WHEN observed IS NOT NULL THEN origin END) AS last_scored_origin,
                   COUNT(observed) AS scored_count,
                   SUM(target_date IS NULL) AS pending_count,
                   SUM(target_date IS NOT NULL AND observed IS NULL) AS excluded_count,
                   AVG(ABS(prediction - observed)) AS mae,
                   AVG(ABS(baseline - observed)) AS baseline_mae
            FROM ranked WHERE issue_number = 1
            GROUP BY currency, horizon, model, model_version
            ORDER BY currency, horizon, model, model_version
            """,
            connection,
            params=HEADLINE_HORIZONS,
        )
    baseline = result["baseline_mae"].where(result["baseline_mae"] > 0)
    result["gain_pct"] = 100 * (1 - result["mae"] / baseline)
    result["evaluation"] = "issued_forecasts"
    return result


def scored_forecasts(path: Path) -> pd.DataFrame:
    """Export recent paired outcomes, using the scorecard's first-issue rule."""
    columns = ["origin", "currency", "horizon", "model", "model_version",
               "target_date", "prediction", "baseline", "observed"]
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    with _database(path) as connection:
        return pd.read_sql_query(
            """
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY origin, currency, horizon, model_version
                    ORDER BY issued_at, rowid
                ) AS issue_number
                FROM forecasts
                WHERE horizon IN (?, ?, ?)
            ), recent AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY currency, horizon, model_version ORDER BY origin DESC
                ) AS age
                FROM ranked WHERE issue_number = 1 AND observed IS NOT NULL
            )
            SELECT origin, currency, horizon, model, model_version,
                   target_date, prediction, baseline, observed
            FROM recent WHERE age <= 250
            ORDER BY target_date, origin
            """,
            connection,
            params=HEADLINE_HORIZONS,
        )
