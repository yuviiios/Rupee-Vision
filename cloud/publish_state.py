"""Publish the daily fixing and public evaluation scores to the tagged data store."""

import shutil
from pathlib import Path

from rupeevision.core.config import get_settings
from rupeevision.daily import refresh_and_score
from rupeevision.external.rate_archive import latest_snapshot, snapshot_filename
from rupeevision.ml.forecast_evaluation import scorecard, scored_forecasts


def main() -> None:
    settings = get_settings()
    refresh_and_score(settings)
    snapshot = latest_snapshot(settings.snapshot_dir)
    if snapshot is None:
        raise RuntimeError("Daily run did not produce a validated snapshot")
    state = settings.evaluation_db.parent
    shutil.copyfile(
        settings.snapshot_dir / snapshot_filename(snapshot), state / "snapshot.csv"
    )
    scorecard(settings.evaluation_db).to_csv(state / "live-scorecard.csv", index=False)
    scored_forecasts(settings.evaluation_db).to_csv(state / "scored-forecasts.csv", index=False)


if __name__ == "__main__":
    main()
