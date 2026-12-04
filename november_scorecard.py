"""Verify the pinned November backtest baseline and export its paired scorecard."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_sessions import ROOT, load_prices
from rupeevision.ml.forecast_evaluation import HEADLINE_HORIZONS
from rupeevision.ml.session_models import STEPS, WINDOW

DIAGNOSTICS = ROOT / "artifacts" / "session_20261125" / "diagnostics.csv"


def build_scorecard(diagnostics: Path) -> pd.DataFrame:
    """Recompute last-rate errors from exact origins and pair model diagnostics."""
    prices = load_prices()
    rows = pd.read_csv(diagnostics, parse_dates=["start"]).query("split == 'evaluation'").copy()
    rows = rows[rows["horizon"].isin(HEADLINE_HORIZONS)]
    keys = ["currency", "start", "horizon"]
    if rows.empty or rows.duplicated([*keys, "model"]).any():
        raise ValueError("Missing or duplicate model diagnostics")
    folds = sorted(rows["start"].unique())
    origins = np.arange(WINDOW, len(prices) - STEPS[-1])
    baseline = []
    for i, start in enumerate(folds):
        cut = prices.index.searchsorted(start)
        end = prices.index.searchsorted(folds[i + 1]) if i + 1 < len(folds) else len(prices)
        paired = origins[(origins >= cut) & (origins + STEPS[-1] < end)]
        for currency in prices:
            values = prices[currency].to_numpy()
            for horizon in HEADLINE_HORIZONS:
                error = abs(values[paired + horizon] - values[paired])
                baseline.append({
                    "currency": currency, "start": start, "horizon": horizon,
                    "baseline_mae": error.mean(), "paired_count": len(error),
                    "first_origin": prices.index[paired[0]].date(),
                    "last_origin": prices.index[paired[-1]].date(),
                })
    report = rows.merge(pd.DataFrame(baseline), how="outer", on=keys, validate="many_to_one")
    expected_models = {"Last rate", "Ridge100", "Ridge10000", "LSTM"}
    if (
        report["model"].isna().any()
        or not report.groupby(keys)["model"].agg(set).map(lambda models: models == expected_models).all()
        or not report["count"].eq(report["paired_count"]).all()
    ):
        raise ValueError("Models must have one result on each shared fold and horizon")
    reference = report["model"].eq("Last rate")
    np.testing.assert_allclose(report.loc[reference, "mae"], report.loc[reference, "baseline_mae"])
    report["gain_pct"] = 100 * (1 - report["mae"] / report["baseline_mae"])
    report["evaluation"] = np.where(
        report["start"].eq(folds[-1]), "historical_audit", "historical_validation"
    )
    return report[[
        "evaluation", *keys, "first_origin", "last_origin", "model", "paired_count",
        "mae", "baseline_mae", "gain_pct",
    ]].sort_values([*keys, "model"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, default=DIAGNOSTICS)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "november-scorecard.csv")
    args = parser.parse_args()
    report = build_scorecard(args.diagnostics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)
    print(f"Wrote {len(report)} historical scorecard rows to {args.output}")
