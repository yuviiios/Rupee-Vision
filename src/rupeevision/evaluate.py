"""Issue daily evaluation forecasts and score previous forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path

from rupeevision.api.app import build_services
from rupeevision.core.config import get_settings
from rupeevision.core.constants import MAX_FORECAST_DAYS
from rupeevision.external.rate_archive import latest_snapshot, refresh_snapshot
from rupeevision.ml.forecast_evaluation import record_forecast, score_matured, scorecard


def main() -> None:
    """Run the prospective evaluator using the app's configured release."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refresh", action="store_true", help="Fetch and validate the current archive")
    mode.add_argument("--report-only", action="store_true", help="Read saved scores without issuing")
    parser.add_argument("--output", type=Path, help="Write the scorecard to a CSV file")
    args = parser.parse_args()
    settings = get_settings()
    if not args.report_only:
        snapshot = (
            refresh_snapshot(settings.snapshot_dir) if args.refresh
            else latest_snapshot(settings.snapshot_dir)
        )
        if snapshot is None:
            parser.error("No validated archive snapshot found. Use --refresh.")
        services = build_services(settings, snapshot=snapshot)
        if not services.model_version:
            parser.error("Prospective evaluation requires a session model release")
        score_matured(settings.evaluation_db, snapshot.history, snapshot.sha256)
        record_forecast(
            settings.evaluation_db,
            services.forecaster.forecast(MAX_FORECAST_DAYS),
            snapshot.history,
            model_version=services.model_version,
            snapshot_sha256=snapshot.sha256,
        )
    report = scorecard(settings.evaluation_db).to_csv(index=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
