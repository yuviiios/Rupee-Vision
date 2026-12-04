"""Serve Community Cloud from the same Flask routes, without a network listener."""

from __future__ import annotations

import hashlib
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


def _tag_file(filename: str) -> requests.Response:
    """Fall back to the immutable tagged commit if the raw tag URL returns 404."""
    response = requests.get(f"{STATE}/{filename}", timeout=(3, 8))
    if response.status_code != 404:
        return response
    ref = requests.get(
        "https://api.github.com/repos/yuviiios/Rupee-Vision/git/ref/tags/rbi-live-data",
        timeout=(3, 8),
    )
    ref.raise_for_status()
    target = ref.json()["object"]
    sha = target["sha"]
    if target["type"] != "commit" or len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Unexpected live data ref")
    return requests.get(
        f"https://raw.githubusercontent.com/yuviiios/Rupee-Vision/{sha}/{filename}", timeout=(3, 8)
    )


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
    tagged_hash = None
    try:
        response = _tag_file("snapshot.csv")
        response.raise_for_status()
        save_snapshot(settings.snapshot_dir, response.content, load_rate_history(settings.data_path).as_of)
        tagged_hash = hashlib.sha256(response.content).hexdigest()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.warning("cloud_snapshot_unavailable", reason=str(exc))
    return create_app(settings), tagged_hash, hashlib.sha256(settings.data_path.read_bytes()).hexdigest()


@st.cache_data(ttl=300, show_spinner=False)
def _published_data(filename: str) -> dict[str, Any]:
    response = _tag_file(filename)
    if response.status_code == 404 and filename == "scored-forecasts.csv":
        return {"results": []}
    response.raise_for_status()
    frame = pd.read_csv(BytesIO(response.content))
    return {"results": json.loads(frame.to_json(orient="records"))}


def request_data(path: str, params: dict[str, object] | None) -> dict[str, Any]:
    """Use the hosted forecast engine or the scheduled public performance report."""
    if path == "/performance/live":
        return _published_data("live-scorecard.csv")
    if path == "/performance/observations":
        return _published_data("scored-forecasts.csv")

    release = (ROOT / "cloud" / "release.txt").read_text().strip()
    app, tagged_hash, bundled_hash = _application(release)
    response = app.test_client().get(path, query_string=params)
    if response.status_code >= 400:
        raise requests.HTTPError(f"Dashboard request failed with HTTP {response.status_code}")
    payload = response.get_json()
    if sha := payload.get("snapshot_sha256"):
        payload["snapshot_source"] = (
            "Published Git tag" if sha == tagged_hash else
            "Bundled fallback" if sha == bundled_hash else "Saved archive snapshot"
        )
    return payload
