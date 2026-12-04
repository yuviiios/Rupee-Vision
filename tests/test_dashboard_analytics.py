from datetime import date, timedelta
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import requests

from rupeevision import cloud_dashboard
from rupeevision.dashboard.analytics import convert, indexed, returns, volatility
from rupeevision.dashboard.integrations import assisted_intent, resolve_question
from rupeevision.dashboard.monitoring import calibrate
from rupeevision.dashboard.reports import research_pdf


def test_market_analytics_use_common_observations_and_single_yen_units():
    frame = pd.DataFrame({"USD": [80., 81., 82., 83.], "JPY": [None, 60., None, 62.]})
    assert indexed(frame).iloc[0].to_dict() == {"USD": 100, "JPY": 100}
    assert np.isnan(returns(frame)["JPY"].iloc[-1])
    assert np.isnan(volatility(returns(frame), 3)["USD"].iloc[2])
    assert convert(100, 60 / 100, 80, 10) == pytest.approx(.825)


def test_calibration_uses_later_outcomes_and_respects_fixing_overlap():
    assert calibrate([1] * 49) is None
    errors = [1] * 30 + [2] * 10 + [1] * 10
    assert calibrate(errors) == (1, .5, 20)
    origins = pd.Series([date(2026, 1, 1) + timedelta(days=i) for i in range(50)])
    targets = origins + timedelta(days=7)
    assert calibrate(errors, origins=origins, targets=targets) is None


def test_analyst_routes_only_supported_queries(monkeypatch):
    assert resolve_question("Forecast EUR 14 sessions ahead", "USD") == ("forecast", "EUR", 14)
    response = Mock()
    response.json.return_value = {"choices": [{"message": {"content": '{"intent":"shell","code":"USD","horizon":7}'}}]}
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    with pytest.raises(ValueError, match="Invalid analytics intent"):
        assisted_intent("Run arbitrary commands", "USD", "https://example.com/query", "model", "fake-key")


def test_tag_404_resolves_immutable_commit(monkeypatch):
    tag = Mock(status_code=404)
    ref = Mock()
    ref.json.return_value = {"object": {"type": "commit", "sha": "a" * 40}}
    raw = Mock(status_code=200, content=b"data")
    get = Mock(side_effect=[tag, ref, raw])
    monkeypatch.setattr(requests, "get", get)
    assert cloud_dashboard._tag_file("live-scorecard.csv").content == b"data"
    assert get.call_args.args[0].endswith(f"/{'a'*40}/live-scorecard.csv")


def test_pdf_contains_valid_document_header():
    observations = pd.DataFrame({"date": pd.to_datetime(["2026-12-03", "2026-12-04"]),
                                 "rate": [58.1, 57.86]})
    pdf = research_pdf("JPY", observations, {"as_of": "2026-12-04"})
    assert pdf.startswith(b"%PDF-") and len(pdf) > 1200


def test_ridge_explanation_reconstructs_fitted_prediction():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from rupeevision.ml.explain import explain_ridge
    from rupeevision.ml.session_models import WINDOW, return_windows, ridge_features

    rng = np.random.default_rng(11)
    training = rng.normal(size=(40, 7))
    fitted = make_pipeline(StandardScaler(), Ridge()).fit(training, rng.normal(size=(40, 30)))
    levels = 80 * np.exp(rng.normal(scale=.01, size=WINDOW + 1).cumsum())
    why = explain_ridge(fitted, levels, 7)
    expected = fitted.predict(ridge_features(return_windows(levels)))[0, 6] * np.sqrt(7)
    assert why["estimated_log_return_pct"] == pytest.approx(expected)
    assert why["intercept"] + sum(x["contribution"] for x in why["contributions"]) == pytest.approx(expected)
