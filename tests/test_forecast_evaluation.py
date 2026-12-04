"""Exercise prospective scoring with an actual gap between fixing dates."""

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from rupeevision.ml.data import RateHistory
from rupeevision.ml.forecast_evaluation import record_forecast, score_matured, scorecard
from rupeevision.ml.forecaster import Forecast


def test_scorecard_uses_actual_sessions_and_counts_origins_once(tmp_path: Path) -> None:
    """An estimated Monday target resolves to the next published fixing on Tuesday."""
    path = tmp_path / "evaluation.sqlite3"
    origin = date(2026, 11, 20)
    frame = pd.DataFrame(
        {"US Dollar": [80.0, 82.0]}, index=pd.to_datetime([origin, date(2026, 11, 24)])
    )
    issue_history = RateHistory(frame.iloc[:1], origin)
    forecast = Forecast(
        (date(2026, 11, 23),), {"US Dollar": (81.0,)}, origin,
        "estimated_weekdays", {"USD": "Ridge10000"},
    )
    provenance = {"model_version": "release-a", "snapshot_sha256": "issue-snapshot"}
    # The UTC timestamp is November 21 in India, still before the actual fixing.
    issued = datetime(2026, 11, 20, 20, tzinfo=UTC)
    record_forecast(path, forecast, issue_history, **provenance, issued_at=issued)
    record_forecast(path, forecast, issue_history, **provenance, issued_at=issued)
    assert scorecard(path).iloc[0]["pending_count"] == 1

    outcome_history = RateHistory(frame, date(2026, 11, 24))
    score_matured(path, outcome_history, "outcome-snapshot")
    # A later correction cannot rewrite the original outcome.
    score_matured(path, RateHistory(frame * 2, outcome_history.as_of), "corrected")
    row = scorecard(path).iloc[0]
    assert row["scored_count"] == 1
    assert row["mae"] == pytest.approx(1)
    assert row["baseline_mae"] == pytest.approx(2)
    assert row["gain_pct"] == pytest.approx(50)

    # A forecast issued on the target fixing date cannot be verified as prospective.
    record_forecast(
        path, forecast, issue_history, model_version="release-b", snapshot_sha256="old",
        issued_at=datetime(2026, 11, 23, 20, tzinfo=UTC),
    )
    score_matured(path, outcome_history, "outcome-snapshot")
    stale = scorecard(path).query("model_version == 'release-b'").iloc[0]
    assert stale["scored_count"] == 0
    assert stale["pending_count"] == 0
    assert stale["excluded_count"] == 1
    assert pd.isna(stale["gain_pct"])
