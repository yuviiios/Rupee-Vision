"""Issue daily evaluation forecasts and score previous forecasts."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from rupeevision.api.app import build_services
from rupeevision.core.config import Settings, get_settings
from rupeevision.core.constants import MAX_FORECAST_DAYS
from rupeevision.external.rate_archive import Snapshot, latest_snapshot, refresh_snapshot
from rupeevision.ml.forecast_evaluation import IST, record_forecast, score_matured, scorecard


def evaluate_snapshot(
    settings: Settings,
    snapshot: Snapshot,
    *,
    current_fixing_only: bool = False,
    issued_at: datetime | None = None,
) -> bool:
    """Score known outcomes and issue a forecast, optionally for today's fixing only."""
    score_matured(settings.evaluation_db, snapshot.history, snapshot.sha256)
    timestamp = issued_at or datetime.now(IST)
    if current_fixing_only and snapshot.history.as_of != timestamp.astimezone(IST).date():
        return False
    services = build_services(settings, snapshot=snapshot)
    if not services.model_version:
        raise ValueError("Prospective evaluation requires a session model release")
    record_forecast(
        settings.evaluation_db,
        services.forecaster.forecast(MAX_FORECAST_DAYS),
        snapshot.history,
        model_version=services.model_version,
        snapshot_sha256=snapshot.sha256,
        issued_at=issued_at,
    )
    return True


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
        try:
            evaluate_snapshot(settings, snapshot)
        except ValueError as exc:
            parser.error(str(exc))
    report = scorecard(settings.evaluation_db).to_csv(index=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
