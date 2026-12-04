"""Local additive explanations for the fitted session Ridge estimators."""

import numpy as np

from rupeevision.ml.session_models import WINDOW, return_windows, ridge_features

RIDGE_FEATURES = (
    "1-session return", "2-session return", "5-session return",
    "10-session return", "20-session return", "5-session volatility",
    "20-session volatility",
)


def explain_ridge(estimator, levels, horizon):
    """Return the exact fitted intercept and contributions in log-return %."""
    features = ridge_features(return_windows(levels[-WINDOW - 1:]))
    scaler, ridge = (step for _, step in estimator.steps)
    multiplier = np.sqrt(horizon)
    contributions = scaler.transform(features)[0] * ridge.coef_[horizon - 1] * multiplier
    intercept = float(ridge.intercept_[horizon - 1] * multiplier)
    return {
        "intercept": intercept,
        "contributions": [
            {"feature": name, "contribution": float(value)}
            for name, value in zip(RIDGE_FEATURES, contributions, strict=True)
        ],
        "estimated_log_return_pct": intercept + float(contributions.sum()),
    }
