"""On-demand snapshots of the published RBI/FBIL reference-rate archive."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

import pandas as pd
import requests

from rupeevision.core.logging import get_logger
from rupeevision.ml.data import RateHistory, archive_history
from rupeevision.ml.features import CorrelationAnalyzer
from rupeevision.ml.forecast_evaluation import score_matured
from rupeevision.ml.session_models import build_forecaster

if TYPE_CHECKING:
    from flask import Flask

    from rupeevision.api.app import Services

ARCHIVE_URL = (
    "https://raw.githubusercontent.com/the-solipsist/rbi-forex-reference-rates/"
    "main/rbi_forex_reference_rates_long.csv"
)
logger = get_logger(__name__)


@dataclass(frozen=True)
class Snapshot:
    history: RateHistory
    sha256: str
    source_revision: str


def read_snapshot(content: bytes) -> Snapshot:
    """Validate CSV bytes and derive their reproducible Git blob revision."""
    rows = pd.read_csv(BytesIO(content), usecols=["date", "currency", "rate", "unit"])
    blob = f"blob {len(content)}\0".encode() + content
    return Snapshot(archive_history(rows), hashlib.sha256(content).hexdigest(),
                    hashlib.sha1(blob, usedforsecurity=False).hexdigest())


def latest_snapshot(directory: Path) -> Snapshot | None:
    """Load the newest valid saved snapshot, falling back past damaged files."""
    paths = sorted(directory.glob("*.csv"),
                   key=lambda p: (p.name[:10], p.stat().st_mtime_ns, p.name),
                   reverse=True)
    for path in paths:
        try:
            snapshot = read_snapshot(path.read_bytes())
            if path.name != snapshot_filename(snapshot):
                raise ValueError("Snapshot checksum or date mismatch")
            return snapshot
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("saved_snapshot_invalid", path=path.name, reason=str(exc))
    return None


def snapshot_filename(snapshot: Snapshot) -> str:
    return f"{snapshot.history.as_of}-{snapshot.sha256}.csv"


def refresh_snapshot(directory: Path, minimum_date: date | None = None) -> Snapshot:
    """Fetch and validate the archive before atomically publishing its bytes."""
    response = requests.get(ARCHIVE_URL, timeout=(4, 12))
    response.raise_for_status()
    return save_snapshot(directory, response.content, minimum_date)


def save_snapshot(directory: Path, content: bytes, minimum_date: date | None = None) -> Snapshot:
    """Validate and atomically save received archive bytes."""
    snapshot = read_snapshot(content)
    previous = latest_snapshot(directory)
    for floor in (minimum_date, previous.history.as_of if previous else None):
        if floor is not None and snapshot.history.as_of < floor:
            raise ValueError("Archive is behind the active dataset")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / snapshot_filename(snapshot)
    if previous and previous.sha256 == snapshot.sha256:
        return previous
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return latest_snapshot(directory) or snapshot


def main() -> None:
    """Refresh the shared snapshot for the API and training jobs."""
    from rupeevision.core.config import get_settings

    snapshot = refresh_snapshot(get_settings().snapshot_dir)
    print(f"RBI/FBIL through {snapshot.history.as_of}; SHA-256 {snapshot.sha256}")


class ArchiveRefresh:
    """Serialize refreshes per worker while ordinary forecasts keep their snapshot."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.next_check = 0.0
        self.next_disk_check = 0.0
        self.status = "unavailable"
        self.last_verified_at: datetime | None = None
        self.scored_snapshot: str | None = None

    def check(self, app: Flask, *, refresh: bool = True) -> tuple[Services, str]:
        """Reload saved data periodically and fetch upstream on explicit requests."""
        with self.lock:
            services = app.extensions["rupeevision"]
            directory = services.settings.snapshot_dir
            now = monotonic()
            snapshot = None
            if refresh and now >= self.next_check:
                try:
                    snapshot = refresh_snapshot(directory, services.history.as_of)
                    self.status = "verified"
                    self.last_verified_at = datetime.now(UTC)
                    self.next_check = now + 300
                except (OSError, ValueError, TypeError) as exc:
                    logger.warning("archive_refresh_failed", reason=str(exc))
                    self.status = "unavailable"
                    self.next_check = now + 30
            if now >= self.next_disk_check:
                if snapshot is None:
                    snapshot = latest_snapshot(directory)
                self.next_disk_check = now + 30
            if snapshot is not None:
                history = snapshot.history
                if (
                    history.as_of >= services.history.as_of
                    and snapshot.sha256 != services.snapshot_sha256
                ):
                    correlation = services.correlation_analyzer
                    if correlation is not None:
                        correlation = CorrelationAnalyzer(
                            services.finnhub_client, history,
                            cache_ttl=services.settings.feature_cache_ttl_seconds,
                        )
                    services = replace(
                        services, history=history, correlation_analyzer=correlation,
                        snapshot_sha256=snapshot.sha256,
                        forecaster=build_forecaster(
                            services.registry, history,
                            cache_enabled=services.settings.forecast_cache_size > 0,
                        ),
                    )
                    app.extensions["rupeevision"] = services
                if (
                    services.settings.record_issued_forecasts
                    and services.model_version
                    and snapshot.sha256 == services.snapshot_sha256
                    and snapshot.sha256 != self.scored_snapshot
                ):
                    try:
                        score_matured(services.settings.evaluation_db, history, snapshot.sha256)
                    except (OSError, sqlite3.Error):
                        logger.exception("forecast_evaluation_score_failed")
                    else:
                        self.scored_snapshot = snapshot.sha256
            return services, self.status
