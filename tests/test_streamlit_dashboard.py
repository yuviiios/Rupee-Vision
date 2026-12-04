"""Exercise all three dashboard views against the Flask release API."""

from datetime import date
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import requests
from streamlit.testing.v1 import AppTest

from rupeevision.api.app import create_app
from rupeevision.core.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_views_and_refresh_fallback(monkeypatch, tmp_path: Path) -> None:
    """The chart, forecast export, historical metrics and history use matching data."""
    settings = Settings(
        snapshot_dir=tmp_path / "snapshots",
        evaluation_db=tmp_path / "evaluation.sqlite3",
        data_path=ROOT / "data" / "rbi_fbil_f14bbb0.csv",
        model_dir=ROOT / "artifacts" / "session_20261204",
    )
    client = create_app(settings).test_client()
    calls = []

    def local_get(url, params=None, timeout=None):
        path = url.removeprefix("http://127.0.0.1:5000")
        calls.append((path, params))
        response = client.get(path, query_string=params)
        assert response.status_code == 200
        return Mock(json=response.get_json)

    monkeypatch.setenv("RUPEEVISION_API_URL", "http://127.0.0.1:5000")
    monkeypatch.setattr(requests, "get", local_get)
    monkeypatch.setattr(
        "rupeevision.external.rate_archive.refresh_snapshot",
        Mock(side_effect=requests.Timeout),
    )
    app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=30)
    assert not app.exception and len(app.metric) == 4
    app.radio(key="workspace").set_value("Forecast Lab").run()
    assert not app.exception and len(app.metric) == 3
    app.slider[0].set_value(30)
    next(box for box in app.checkbox if box.label == "Check the latest RBI/FBIL observations").check()
    app.button[0].click().run()
    assert calls[-1] == ("/predict", {"days": 30, "history": 1, "latest": 1})
    assert not app.exception and len(app.warning) == 1
    rates = app.dataframe[0].value
    assert rates.shape == (30, 4)
    assert np.isfinite(rates.to_numpy()).all() and "INR per 100 JPY" in rates
    app.selectbox(key="currency_pair").select("JPY").run()
    assert any(metric.value == "Last rate" for metric in app.metric)

    app.radio(key="workspace").set_value("Model Intelligence").run()
    assert not app.exception
    scorecard = app.dataframe[0].value
    assert set(scorecard["horizon"]) == {1, 7, 30}
    assert set(scorecard["model"]) == {"Last rate", "LSTM", "Ridge α=100", "Ridge α=10,000"}
    assert set(scorecard["samples"]) == {98}
    assert abs(scorecard.query("horizon == 1 and model == 'LSTM'").iloc[0]["mae"] - 0.202701) < 1e-6
    next(radio for radio in app.radio if radio.label == "Evaluation period").set_value("Earlier validation").run()
    assert not app.exception and set(app.dataframe[0].value["samples"]) == {361}
    app.toggle[0].set_value(True).run()
    assert any(path == "/performance/live" for path, _ in calls)
    assert not app.exception and app.info

    app.radio(key="workspace").set_value("Data Explorer").run()
    assert not app.exception and calls[-1][0] == "/history/JPY"
    assert list(app.dataframe[0].value.columns) == ["Date", "INR per 100 JPY"]
    app.date_input[0].set_value((date(2026, 12, 3), date(2026, 12, 4))).run()
    assert list(app.dataframe[0].value["Date"]) == ["2026-12-04", "2026-12-03"]
    app.button[0].click().run()
    assert not app.exception and len(app.warning) == 1

    monkeypatch.setenv("NEO4J_URI", "neo4j+s://example.com")
    monkeypatch.setenv("NEO4J_USER", "readonly")
    monkeypatch.setenv("NEO4J_PASSWORD", "test-only")
    monkeypatch.setattr("rupeevision.dashboard.integrations.graph_rows", Mock(return_value=[
        {"origin": "JPY", "relationship": "QUOTED_AGAINST", "entity": "INR",
         "source": "https://github.com/the-solipsist/rbi-forex-reference-rates"},
    ]))
    for view in ("Market Analytics", "Scenario Lab", "Knowledge Graph", "AI Analyst"):
        app.radio(key="workspace").set_value(view).run()
        assert not app.exception and not app.error, view
        if view == "Knowledge Graph":
            assert app.dataframe[0].value.iloc[0]["entity"] == "INR"
    app.chat_input[0].set_value("Compare 7-session models for JPY").run()
    assert any("audit MAE" in item.value for item in app.markdown)

    def disconnected(*args, **kwargs):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "get", disconnected)
    app.radio(key="workspace").set_value("Forecast Lab").run()
    app.button[0].click().run()
    assert not app.exception and len(app.error) == 1 and not app.metric
