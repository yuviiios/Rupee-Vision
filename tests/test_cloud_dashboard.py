"""Verify the Cloud entry point uses the local engine and published scorecard."""

from pathlib import Path
from unittest.mock import Mock

import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_community_cloud_uses_bundled_data_when_state_is_offline(monkeypatch):
    get = Mock(side_effect=requests.ConnectionError)
    monkeypatch.setattr(requests, "get", get)
    app = AppTest.from_file(str(ROOT / "cloud" / "app.py")).run(timeout=30)

    app.radio(key="workspace").set_value("Forecast Lab").run()
    assert not app.exception and not app.error
    assert any(metric.value == "Ridge α=10,000" for metric in app.metric)
    assert any("Observed through 2026-12-04" in item.value for item in app.caption)
    assert any(call.args[0].endswith("/refs/tags/rbi-live-data/snapshot.csv") for call in get.call_args_list)
