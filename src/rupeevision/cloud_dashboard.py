"""Serve Community Cloud from the same Flask routes, without a network listener."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
import requests
import streamlit as st

from rupeevision.api.app import create_app
from rupeevision.core.config import Settings
from rupeevision.core.logging import get_logger
from rupeevision.external.rate_archive import save_snapshot
from rupeevision.ml.data import load_rate_history

ROOT = Path(__file__).resolve().parents[2]
STATE = "https://raw.githubusercontent.com/yuviiios/Rupee-Vision/refs/tags/rbi-live-data"
logger = get_logger(__name__)


@st.cache_resource
def _runtime_dir() -> TemporaryDirectory:
    return TemporaryDirectory(prefix="rupeevision-")


@st.cache_resource(ttl=300)
def _application(release: str) -> Any:
    folder = Path(_runtime_dir().name)
    settings = Settings(
        data_path=ROOT / "data" / "rbi_fbil_f14bbb0.csv",
        snapshot_dir=folder / "snapshots",
        evaluation_db=folder / "evaluation.sqlite3",
        model_dir=ROOT / "artifacts" / release,
        record_issued_forecasts=False,
    )
    try:
        response = requests.get(f"{STATE}/snapshot.csv", timeout=(3, 8))
        response.raise_for_status()
        save_snapshot(settings.snapshot_dir, response.content, load_rate_history(settings.data_path).as_of)
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("cloud_snapshot_unavailable", reason=str(exc))
    return create_app(settings)


@st.cache_data(ttl=300, show_spinner=False)
def _published_scorecard() -> dict[str, Any]:
    response = requests.get(f"{STATE}/live-scorecard.csv", timeout=(3, 8))
    if response.status_code == 404:
        return {"results": []}
    response.raise_for_status()
    frame = pd.read_csv(BytesIO(response.content))
    return {"results": json.loads(frame.to_json(orient="records"))}


def request_data(path: str, params: dict[str, object] | None) -> dict[str, Any]:
    """Use the hosted forecast engine or the scheduled public performance report."""
    if path == "/performance/live":
        return _published_scorecard()

    release = (ROOT / "cloud" / "release.txt").read_text().strip()
    app = _application(release)
    response = app.test_client().get(path, query_string=params)
    if response.status_code >= 400:
        raise requests.HTTPError(f"Dashboard request failed with HTTP {response.status_code}")
    return response.get_json()
