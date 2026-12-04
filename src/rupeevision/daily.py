"""Run the daily archive refresh and prospective evaluation in the release stack."""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, time, timedelta
from time import sleep

from rupeevision.core.config import Settings, get_settings
from rupeevision.core.logging import configure_logging, get_logger
from rupeevision.evaluate import evaluate_snapshot
from rupeevision.external.rate_archive import refresh_snapshot
from rupeevision.ml.data import load_rate_history
from rupeevision.ml.forecast_evaluation import IST

START = time(16, 45)
CUTOFF = time(21, 45)
RETRY = timedelta(minutes=30)
logger = get_logger(__name__)


def next_run(now: datetime, retry: bool) -> datetime:
    """Schedule a retry during the fixing window, or tomorrow's daily run."""
    local = now.astimezone(IST)
    retry_at = local + RETRY
    if retry and local.weekday() < 5 and retry_at <= datetime.combine(local.date(), CUTOFF, IST):
        return retry_at
    return datetime.combine(local.date() + timedelta(days=1), START, IST)


def refresh_and_score(settings: Settings, *, issued_at: datetime | None = None) -> bool:
    """Validate the archive and score it, issuing only from today's fixing."""
    floor = load_rate_history(settings.data_path).as_of
    snapshot = refresh_snapshot(settings.snapshot_dir, floor)
    issued = evaluate_snapshot(settings, snapshot, current_fixing_only=True, issued_at=issued_at)
    logger.info(
        "daily_evaluation_complete",
        as_of=snapshot.history.as_of.isoformat(),
        snapshot_sha256=snapshot.sha256,
        current_fixing=issued,
    )
    return issued


def main() -> None:
    """Start the daily worker or run one cycle for release verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Run one cycle immediately")
    args = parser.parse_args()
    settings = get_settings()
    configure_logging(level=settings.log_level, json_output=settings.log_json)
    if args.once:
        refresh_and_score(settings)
        return
    now = datetime.now(IST)
    run_at = max(now, datetime.combine(now.date(), START, IST))
    while True:
        logger.info("daily_evaluation_scheduled", run_at=run_at.isoformat())
        while (seconds := (run_at - datetime.now(IST)).total_seconds()) > 0:
            sleep(min(seconds, 60))
        try:
            retry = not refresh_and_score(settings)
        except (OSError, ValueError, TypeError, sqlite3.Error):
            logger.exception("daily_evaluation_failed")
            retry = True
        run_at = next_run(datetime.now(IST), retry)


if __name__ == "__main__":
    main()
