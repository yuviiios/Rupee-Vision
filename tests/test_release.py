"""Verify the daily job and model rollback on one shared snapshot and ledger."""

from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import requests

from rupeevision.api.app import create_app
from rupeevision.core.config import Settings
from rupeevision.daily import next_run, refresh_and_score
from rupeevision.external import rate_archive
from rupeevision.ml.forecast_evaluation import IST, scorecard, scored_forecasts

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / "artifacts" / "session_20261204"
PREVIOUS = ROOT / "artifacts" / "session_20261125"


def test_schedule_stays_in_indian_fixing_window() -> None:
    friday = datetime(2026, 12, 4, 16, 45, tzinfo=IST)
    assert next_run(friday, retry=True) == friday.replace(hour=17, minute=15)
    saturday = datetime(2026, 12, 5, 16, 45, tzinfo=IST)
    assert next_run(friday.replace(hour=21, minute=45), retry=True) == saturday
    assert next_run(friday, retry=False) == saturday
    assert next_run(saturday, retry=True) == saturday.replace(day=6)


def test_daily_scoring_archive_fallback_and_release_rollback(tmp_path, monkeypatch) -> None:
    pinned = ROOT / "data" / "rbi_fbil_f14bbb0.csv"
    content = pinned.read_bytes()
    previous_day = b"\n".join(
        row for row in content.splitlines() if not row.startswith(b"2026-12-04,")
    ) + b"\n"
    seed = tmp_path / "dec03.csv"
    seed.write_bytes(previous_day)
    common = {
        "data_path": seed,
        "snapshot_dir": tmp_path / "snapshots",
        "evaluation_db": tmp_path / "evaluation.sqlite3",
        "max_data_staleness_days": 10_000,
    }
    candidate = Settings(model_dir=CURRENT, **common)
    prior = Settings(model_dir=PREVIOUS, **common)
    response = Mock(content=previous_day)
    get = Mock(return_value=response)
    monkeypatch.setattr(rate_archive.requests, "get", get)
    issue_yesterday = datetime(2026, 12, 3, 16, 45, tzinfo=IST)
    issue_today = issue_yesterday.replace(day=4)
    # The active November model issues on the 3rd and can be scored on the 4th.
    assert refresh_and_score(prior, issued_at=issue_yesterday)
    response.content = content
    assert refresh_and_score(candidate, issued_at=issue_today)
    assert refresh_and_score(candidate, issued_at=issue_today)
    report = scorecard(candidate.evaluation_db)
    assert report["scored_count"].sum() == 4
    paired = scored_forecasts(candidate.evaluation_db)
    assert len(paired) == 4 and paired["horizon"].eq(1).all()
    assert paired["target_date"].eq("2026-12-04").all()
    assert report["pending_count"].sum() == 20
    assert not refresh_and_score(candidate, issued_at=issue_today.replace(day=5))
    assert scorecard(candidate.evaluation_db).equals(report)

    app = create_app(candidate)
    candidate_client = app.test_client()
    assert candidate_client.get("/ready").status_code == 200
    fresh = candidate_client.get("/predict?days=7&history=1").get_json()
    assert fresh["trained_through"] == "2026-12-04"
    assert fresh["as_of"] == "2026-12-04"
    assert fresh["recent_observations"]["JPY"][-1]["rate"] == 57.86

    # A corrupt incoming CSV and an offline restart keep the persisted snapshot.
    response.content = b"date,currency,rate,unit\n2026-12-04,JPY,57,1\n"
    fallback = candidate_client.get("/predict?days=7&latest=1").get_json()
    assert fallback["archive_status"] == "unavailable"
    assert fallback["predictions"] == fresh["predictions"]
    get.side_effect = requests.Timeout
    rolled_back = create_app(prior).test_client().get("/predict?days=7&latest=1").get_json()
    assert rolled_back["archive_status"] == "unavailable"
    assert rolled_back["trained_through"] == "2026-11-25"
    assert rolled_back["model_version"] != fresh["model_version"]
    assert rolled_back["snapshot_sha256"] == fresh["snapshot_sha256"]
    assert scorecard(prior.evaluation_db)["scored_count"].sum() == 4

    restored = create_app(candidate).test_client().get("/predict?days=7").get_json()
    assert restored["predictions"] == fresh["predictions"]
    assert restored["model_version"] == fresh["model_version"]
    assert restored["snapshot_sha256"] == fresh["snapshot_sha256"]
