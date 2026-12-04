"""Dashboard API adapter and cached release data."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

from rupeevision.core.constants import CURRENCY_CODES

ROOT = Path(__file__).resolve().parents[3]
API = os.environ.get("RUPEEVISION_API_URL", "http://127.0.0.1:5000").rstrip("/")
PHASE3 = ROOT / "artifacts" / "session_20261204"
ARCHIVE = "https://github.com/the-solipsist/rbi-forex-reference-rates"
UNITS = {code: f"INR per {100 if code == 'JPY' else 1} {code}" for code in CURRENCY_CODES.values()}
MODEL_LABELS = {"Last rate": "Last rate", "Ridge100": "Ridge α=100", "Ridge10000": "Ridge α=10,000", "LSTM": "LSTM"}
DASHBOARD_ERRORS = (requests.RequestException, ValueError, KeyError, TypeError, OSError)

def api_json(path, params=None):
    """Fetch JSON from the configured Flask service."""
    if st.session_state.get('cloud_mode'):
        from rupeevision.cloud_dashboard import request_data

        return request_data(path, params)
    response = requests.get(f"{API}{path}", params=params, timeout=(5, 120))
    response.raise_for_status()
    return response.json()


def request_forecast(sessions, latest):
    """Load forecast and recent observations from the same snapshot."""
    params = {"days": sessions, "history": 1}
    if latest:
        params["latest"] = 1
    payload = api_json("/predict", params)
    dates = pd.to_datetime(payload["dates"], errors="raise")
    rates = pd.DataFrame(
        {code: payload["predictions"][name]["values"] for name, code in CURRENCY_CODES.items()},
        index=pd.Index(dates, name="Date"),
    )
    if len(rates) != sessions or not np.isfinite(rates.to_numpy()).all() or (rates <= 0).any().any():
        raise ValueError("Incomplete forecast")
    return payload, rates


@st.cache_data(show_spinner=False)
def phase3_scores():
    """Read the checked-in Phase 3 comparison."""
    return pd.read_csv(PHASE3 / "scorecard.csv")


def currency_pair(code):
    return f"{code} / INR"


def model_label(model):
    return MODEL_LABELS.get(model, model)



@st.cache_data(ttl=300, show_spinner=False)
def history_snapshot(code, cloud):
    """Cache by pair and backend for the archive refresh polling window."""
    return api_json(f"/history/{code}")


def market_history():
    """Load histories without filling missing sessions."""
    series, metadata = {}, {}
    for code in UNITS:
        payload = history_snapshot(code, bool(st.session_state.get("cloud_mode")))
        frame = pd.DataFrame(payload["observations"])
        if not frame.empty:
            series[code] = frame.set_index(pd.to_datetime(frame["date"]))["rate"]
        metadata[code] = payload
    return pd.DataFrame(series).sort_index(), metadata
